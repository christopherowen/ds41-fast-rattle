//! Tries on one GPU, without the other ranks, whether each kernel that sends rings its bells. It needs no weights:
//!
//! `bells FOLDER [--rank N] [--layer N] [--times N] [--patience SECONDS] [--limit SECONDS] [--only-bells] [CASE]...`
//!
//! FOLDER gets a pack with made-up weights, which takes 200 MB on the disk and 2.2 GB on the GPU, and loses it again.
//!
//! The mover itself loads the pack and launches the kernels, with the same arguments as on four computers. `others` is
//! a thread that stands for the other ranks. It looks at each bell, and gives the answer that the next kernels wait
//! for. `made` knows what each row has to be, by plain sums on the CPU.
//!
//! A case is a kind of pass, how many rows it has, and of how many slots: `decode:9/3`. If the rows are of several
//! slots, then these have different experts.
//! - `decode` and `prompt` run layer 0 (`--layer`) four times (`--times`) without a pause, so that each slot of the
//!   ring's memory is used, and the first one again. Only the sends of that layer may come.
//! - `whole-decode` and `whole-prompt` are orders for all layers and the head, and `draft` one for the drafter.
//!
//! `--only-bells` doesn't look at the numbers. That is for stand-ins that leave out most kernels.
//!
//! It ends with 0 if all went well, and with 1 if a bell is missing, came too early, or something else is wrong. A line
//! names the kernel, its rows and the wave. Then it loads all anew and goes on with the next case, for 180 seconds in
//! all at the most.

mod made;
mod others;

use made::{Made, TOKENS};
use mover::check;
use mover::cluster::Cluster;
use mover::device::Device;
use mover::engram::fours::Four;
use mover::engram::store::Store;
use mover::error::{Error, Result};
use mover::kernels::{Kernels, On};
use mover::layers::plan::{self, FEW};
use mover::layers::{Form, Halves};
use mover::long::plan::{Bands, Batch};
use mover::memory::{Buffer, Write};
use mover::model::{HEAD_WIDTH, HIDDEN, LAYERS, PAGE, QUERY, RANKS};
use mover::mover::{Connect, Loaded, Mover};
use mover::orders::{Answer, Asked, Drafting, Order, Sample};
use mover::pipe::Obey;
use mover::ring::Ring;
use mover::slab::finish_all;
use mover::work::{Kind, Rows, SLOTS, Tables, Work};
use mover::{branches, passes};
use mover_ring::layout::PEERS;
use mover_ring::rounds::partner;
use mover_ring::slab::Slab;
use others::{Came, Dealt, Due, Others, What};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const USAGE: &str =
    "bells FOLDER [--rank N] [--layer N] [--times N] [--patience SECONDS] [--limit SECONDS] [--only-bells] [CASE]...";
/// What it tries if nobody says something else. Each kernel that sends has the fewest rows and the most that it is for,
/// and those of one slot and of many, for which the experts' work is cut in different ways.
const CASES: &str = "decode:1 decode:3 decode:4 decode:8 decode:8/1 decode:9 decode:12 decode:13 decode:16 decode:17 \
    decode:32 decode:32/2 decode:33 decode:48 decode:49 decode:64 decode:64/8 decode:65 decode:128 decode:192 \
    decode:192/1 \
    prompt:1 prompt:2 prompt:3 prompt:4 prompt:8 prompt:9 prompt:12 prompt:13 prompt:32 prompt:33 prompt:33/11 \
    prompt:48 prompt:49 prompt:100 prompt:128 prompt:128/16 prompt:129 prompt:160 prompt:192 prompt:192/32 \
    prompt:193 prompt:600 \
    whole-prompt:33 whole-prompt:100 whole-prompt:192/12 whole-prompt:300 whole-prompt:639 whole-prompt:640 \
    whole-prompt:1000 whole-prompt:1000/8 \
    whole-decode:1 whole-decode:8 whole-decode:12 whole-decode:16 whole-decode:32 whole-decode:48 whole-decode:64 \
    whole-decode:192 \
    draft:1 draft:2 draft:4 draft:16";
/// The most rows of a pass here, and the pages: as many for each slot and source as these need.
const ROWS: usize = 1024;
const IN_A_SLOT: usize = ROWS / PAGE;
const SLAB: usize = 2048;
const PAGES: usize = SLOTS * 4 * IN_A_SLOT;
const SAMPLE: Sample = Sample { seed: 42, temperature: 0.6_f32.to_bits(), top_p: 0.95_f32.to_bits(), top_k: 0 };
/// The numbers are whole ones, or a quarter of one apart.
const NEAR: f32 = 0.01;
/// The heads read keys that were turned by their positions and then rounded to 8 bits. So from a slot's second row on
/// their results are only about right: in `PART` columns, the squares of the errors have to be less than this part of
/// those of the numbers. The interpreter's are below 0.0001. A single number that is missing gives 0.006.
const ROUGH: f32 = 0.001;
const PART: usize = 160;

#[derive(Clone, Debug, PartialEq)]
struct Case {
    name: String,
    /// `None` is the drafter.
    kind: Option<Kind>,
    whole: bool,
    rows: usize,
    slots: usize,
}

impl Case {
    fn read(name: &str) -> Result<Self> {
        let wrong = || Error::new(format!("`{name}` is no case, such as `decode:9/3`"));
        let (what, size) = name.split_once(':').ok_or_else(wrong)?;
        let (rows, slots) = size.split_once('/').map_or((size, None), |(rows, slots)| (rows, Some(slots)));
        let rows: usize = rows.parse().map_err(|_| wrong())?;
        let (kind, whole, most) = match what {
            "decode" => (Some(Kind::Decode), false, FEW),
            "whole-decode" => (Some(Kind::Decode), true, FEW),
            "prompt" => (Some(Kind::PromptEnd), false, plan::SHARED - 1),
            "whole-prompt" => (Some(Kind::PromptEnd), true, ROWS),
            "draft" => (None, true, SLOTS),
            _ => return Err(wrong()),
        };
        let usual = if kind == Some(Kind::PromptEnd) { 1 } else { rows.min(SLOTS) };
        let slots = slots.map_or(Ok(usual), str::parse).map_err(|_| wrong())?;
        check!((1..=most).contains(&rows) && (1..=rows.min(SLOTS)).contains(&slots), "`{name}` doesn't fit");
        Ok(Self { name: name.into(), kind, whole, rows, slots })
    }

    /// Whether each rank has only some of the rows.
    fn is_shared(&self) -> bool {
        self.kind == Some(Kind::PromptEnd) && self.rows >= plan::SHARED
    }

    /// How many rows each slot has.
    fn dealt(&self) -> Vec<usize> {
        (0..self.slots).map(|slot| (self.rows + slot) / self.slots).collect()
    }

    /// The token of each row, which is the same for all of a slot, and its position there.
    fn tokens(&self) -> Vec<(usize, usize)> {
        let its = |(slot, rows)| (0..rows).map(move |position| (token(slot), position));
        self.dealt().into_iter().enumerate().flat_map(its).collect()
    }

    fn work(&self, kind: Kind) -> Work {
        let part = |(slot, rows): (usize, usize)| {
            let pages = |source: usize| {
                let entries = if source == 3 { rows } else { rows / 2 };
                let first = (slot * 4 + source) * IN_A_SLOT;
                (first..first + entries.div_ceil(PAGE)).map(|page| page as u32).collect()
            };
            Rows {
                slot: slot as u32,
                from: 0,
                tokens: vec![token(slot) as u32; rows],
                drafts: Vec::new(),
                tables: std::array::from_fn(pages),
                same: [0; 4],
            }
        };
        let parts = self.dealt().into_iter().enumerate().map(part).collect();
        Work { copies: Vec::new(), kind: kind as u32, from: 0, to: LAYERS as u32, parts }
    }
}

fn token(slot: usize) -> usize {
    slot % TOKENS
}

/// What each rank sends in the layers whose rows the ranks share, and how many rows are in it.
fn dealt(halves: &[Halves], me: usize) -> Vec<Dealt> {
    /// The bytes of a row in the gathers: a key, a query with its key, the entries that a row has chosen, what the
    /// experts get, and all streams.
    const GATHERED: [usize; 5] = [528, 1856, 2064, 5328, STREAMS];
    /// And in the swaps, in which each rank gives the others what its heads have made of their rows.
    const SWAPPED: usize = 2112;
    const STREAMS: usize = 40976;
    let mut all = Vec::new();
    for half in halves.iter().filter(|half| matches!(half.form, Form::Blocks | Form::Fourths)) {
        for first in [half.from, half.first] {
            let rows: [usize; RANKS] = std::array::from_fn(|rank| half.own(rank, first).len());
            let most = rows.into_iter().max().unwrap_or(0);
            all.extend(GATHERED.map(|width| Dealt { op: 8, most, width, rows: [rows[me]; RANKS] }));
            all.push(Dealt { op: 4, most, width: SWAPPED, rows });
        }
    }
    // Where fourths follow blocks, each rank gives the others their rows of its block.
    let turn = halves.windows(2).find(|two| two[0].form == Form::Blocks && two[1].form == Form::Fourths);
    if let Some([before, next]) = turn {
        let of = |from: usize| {
            let block = before.own(from, before.from);
            let rows = block.start.max(next.from)..block.end.max(next.from);
            std::array::from_fn(|to| plan::own(next.form, to, rows.start, rows.end).len())
        };
        let most = (0..RANKS).flat_map(of).max().unwrap_or(0);
        all.push(Dealt { op: 4, most, width: STREAMS, rows: of(me) });
    }
    all
}

/// The sends of half a layer, in their order, as far as they are known.
fn sends(half: &Halves, ring: &dyn Ring) -> Result<Vec<Due>> {
    let (rows, layer) = (half.kept(), half.layer);
    if rows == 0 {
        return Ok(Vec::new());
    }
    let due = |kernels: &str, op: u32, items: usize, what| Due {
        kernels: kernels.into(), layer, rows, op, items: items as u64, what,
    };
    let at_once = ring.way(rows * HIDDEN)?.op;
    const IN_FOUR_WAVES: u32 = ds41_ring::state::op::FOUR_WAVES_SCATTER;
    let (attended, made) = (What::Attended(half.first), What::Made(half.first));
    let experts = match rows {
        ..=8 => due("up_early_8 and down_early_8", at_once, rows * HIDDEN, made),
        ..=12 => due("up_early and down_early_16", ds41_ring::state::op::TWO_WAVES, rows * HIDDEN, made),
        _ if rows <= if half.form == Form::Few { 64 } else { 32 } => {
            due("up_early and down_early_32", ds41_ring::state::op::TWO_WAVES, rows * HIDDEN, made)
        }
        ..=48 => due("begin_waves and last_16_waves", IN_FOUR_WAVES, rows * HIDDEN, made),
        _ => due("begin_waves and last_32_waves", IN_FOUR_WAVES, rows * HIDDEN, made),
    };
    let of_ring = match rows {
        ..=2 => "send_floats_512",
        3 => "send_floats_1024",
        _ => "stage_floats and signal",
    };
    match half.form {
        Form::Few => {
            let asks = if rows <= 8 { "project_share and project_queries_8_wide_early" } else { asks(rows) };
            // The mixes of up to eight rows go with the queries.
            let each = (QUERY + HEAD_WIDTH) / RANKS + if rows <= 8 { 144 } else { 0 };
            let (last, op) = match rows {
                ..=8 => ("few_8_early", at_once),
                ..=16 => ("begin_waves and many_16_early", IN_FOUR_WAVES),
                ..=32 => ("begin_waves and many_32", IN_FOUR_WAVES),
                ..=48 => ("begin_waves and many_48", IN_FOUR_WAVES),
                _ => ("begin_waves and sent_64", IN_FOUR_WAVES),
            };
            let queries = due(asks, ds41_ring::state::op::GATHER_BF16, rows * each, What::Queries);
            Ok(vec![queries, due(last, op, rows * HIDDEN, attended), experts])
        }
        // From here on a sum takes two slots.
        Form::Many if rows > 614 => Ok(Vec::new()),
        Form::Many => Ok(vec![
            due(of_ring, at_once, rows * HIDDEN, attended),
            if (4..=192).contains(&rows) { experts } else { due(of_ring, at_once, rows * HIDDEN, made) },
        ]),
        Form::Blocks | Form::Fourths => {
            // Those of blocks go at once if they are few, and all others in bands.
            const AT_ONCE: usize = 768;
            let (count, columns, each) = match half.form {
                Form::Blocks if rows <= AT_ONCE => (1, HIDDEN, rows.div_ceil(RANKS)),
                Form::Blocks => shape(Bands::of(&Batch::one(rows, 0)?)),
                _ => shape(Bands::of_turns(half.first..half.end)),
            };
            let kernels = match (count, half.form) {
                (1, _) => "stage_quarters and signal",
                (_, Form::Blocks) => "down and signal",
                _ => "down_32_by_64 and signal",
            };
            let band = |band| {
                let what = What::Band(*half, band * columns, columns);
                due(kernels, ds41_ring::state::op::PREFILL_SCATTER, each * columns, what)
            };
            Ok((0..count).map(band).collect())
        }
        Form::Two => Ok(Vec::new()),
    }
}

/// How many bands there are, the columns of each, and how many rows a rank gets.
fn shape(bands: Bands) -> (usize, usize, usize) {
    (bands.count, bands.columns, bands.rows)
}


/// The first sends of the drafter for so many slots, if each gets five drafts. After these it sends its choices.
fn sends_of_drafter(slots: usize) -> Vec<Due> {
    let due = |kernels: &str, layer, rows| {
        Due { kernels: kernels.into(), layer, rows, op: 0, items: 0, what: What::Drafted }
    };
    let rows = 5 * slots;
    if rows > 128 {
        // Then each rank makes all numbers itself.
        return Vec::new();
    }
    let attended = match rows {
        ..=8 => "few_8_early",
        ..=16 => "begin_waves and many_16_early",
        ..=32 => "begin_waves and many_32",
        ..=48 => "begin_waves and many_48",
        _ => "begin_waves and sent_64",
    };
    let made = match rows {
        ..=8 => "all_last_layers_8_to_ring_early",
        ..=16 => "all_last_layers_16_to_ring_early",
        ..=48 => "last_layers_16_to_ring",
        _ => "last_layers_32_to_ring",
    };
    // All guesses of a slot but the first one are the same before the first layer.
    let of_layer = |layer| {
        let asked = if layer == 0 { slots + 1 } else { rows };
        [due(asks(asked), layer, asked), due(attended, layer, rows), due(made, layer, rows)]
    };
    (0..3).flat_map(of_layer).collect()
}

/// The kernel that sends the queries of so many rows.
fn asks(rows: usize) -> &'static str {
    match rows {
        ..=8 => "project_queries_8_wide_early",
        ..=16 => "project_queries_16_wide_early",
        ..=32 => "project_queries_32_wide_early",
        ..=48 => "project_queries_48_wide_early",
        ..=64 => "project_queries_64_wide_early",
        _ => "project_queries_32",
    }
}

/// What the rows of each token have to be.
struct Right {
    made: Made,
    /// Whether these weights are for rows that the ranks share.
    shared: bool,
    known: HashMap<(usize, u8), Vec<f32>>,
}

impl Right {
    fn of(&mut self, token: usize, what: What, gathered: bool) -> &[f32] {
        let kind = match what {
            What::Queries => 0,
            What::Attended(_) => 1 + u8::from(gathered),
            What::Made(_) | What::Band(..) => 3,
            What::Drafted => unreachable!("nobody knows the drafter's numbers"),
        };
        let made = &self.made;
        self.known.entry((token, kind)).or_insert_with(|| match kind {
            0 => { let (queries, keys) = made.asks(token); [queries, keys].concat() }
            3 => made.made(token),
            _ => made.attended(token, gathered),
        })
    }

    /// Compares what a kernel has sent with what it should be.
    fn compare(&mut self, came: &Came, tokens: &[(usize, usize)], gathered: bool) -> std::result::Result<(), String> {
        use ds41_moe::wire::{place_in_four, place_in_waves};
        use ds41_ring::state::op;
        let Came { due: Some(Due { kernels, layer, rows, what, .. }), op, bytes } = came else { return Ok(()) };
        let rows = *rows;
        let float = |at: usize| f32::from_le_bytes(bytes[4 * at..][..4].try_into().expect("four bytes"));
        let first = match what {
            What::Attended(first) | What::Made(first) => *first,
            What::Queries => 0,
            What::Band(half, from, columns) => {
                let band = (*from, *columns, bytes.len() / (4 * PEERS * columns));
                return self.compare_band(half, band, float, tokens).map_err(|what| format!("{kernels}, {what}"));
            }
            What::Drafted => return Ok(()),
        };
        let half = |at: usize| f32::from_bits(u32::from(u16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]])) << 16);
        let (mut wrong, mut example) = (0, None);
        for row in 0..rows {
            let (token, position) = tokens[first + row];
            let right = self.of(token, *what, gathered);
            let rough = matches!(what, What::Attended(_)) && position > 0;
            let sent = |column: usize| match (what, *op) {
                (What::Queries, _) => {
                    let (queries, keys) = (QUERY / RANKS, HEAD_WIDTH / RANKS);
                    match column.checked_sub(queries) {
                        None => half(row * queries + column),
                        Some(key) => half(rows * queries + row * keys + key),
                    }
                }
                (_, op::FOUR_WAVES_SUM) => float(place_in_four(false, rows, row, column)),
                (_, op::FOUR_WAVES_SCATTER) => float(place_in_four(true, rows, row, column)),
                (_, op::TWO_WAVES) => float(place_in_waves(rows, row, column, HIDDEN / 2)),
                _ => float(row * HIDDEN + column),
            };
            let both: Vec<_> = right.iter().enumerate().map(|(column, &right)| (column, sent(column), right)).collect();
            // A number that is none is never near.
            let far = |&&(_, sent, right): &&(usize, f32, f32)| !((sent - right).abs() <= NEAR);
            for part in both.chunks(PART) {
                let square = |of: fn(f32, f32) -> f32| part.iter().map(|&(_, a, b)| of(a, b).powi(2)).sum::<f32>();
                if rough && square(|sent, right| sent - right) < ROUGH * square(|_, right| right) {
                    continue;
                }
                wrong += part.iter().filter(far).count();
                example = example.or(part.iter().find(far).map(|&(column, sent, right)| (row, column, sent, right)));
            }
        }
        let Some((row, column, sent, right)) = example else { return Ok(()) };
        let wave = match *op {
            op::FOUR_WAVES_SUM | op::FOUR_WAVES_SCATTER => format!(", in wave {}", column / (HIDDEN / 4)),
            op::TWO_WAVES => format!(", in wave {}", column / (HIDDEN / 2)),
            _ => String::new(),
        };
        Err(format!(
            "{kernels}, {rows} rows, layer {layer}: {wrong} numbers are wrong at the bell. The first is column \
             {column} of row {row}{wave}: {sent} for {right}",
        ))
    }

    /// The same for a band: its first column, how many it has, and the rows for which each rank has room.
    fn compare_band(
        &mut self, half: &Halves, (from, columns, each): (usize, usize, usize), float: impl Fn(usize) -> f32,
        tokens: &[(usize, usize)],
    ) -> std::result::Result<(), String> {
        let (mut wrong, mut example) = (0, None);
        let me = self.made.rank;
        let own = half.own(me, half.first);
        // The others have sent this rank's own rows for theirs, and the last one again if they have one more.
        let row_of = |at: usize| {
            let row = own.start + at.min(own.len() - 1);
            if half.form == Form::Fourths { row * RANKS + me } else { row }
        };
        for area in 0..PEERS {
            let rank = partner(me as u32, area as u32) as usize;
            let there = half.own(rank, half.first).len();
            for at in 0..each {
                // Where a rank has a row less, there are zeros.
                let token = (at < there).then(|| tokens[row_of(at)].0);
                let right = token.map(|token| &self.of(token, What::Made(0), false)[from..from + columns]);
                for column in 0..columns {
                    let sent = float((area * each + at) * columns + column);
                    let right = right.map_or(0.0, |right| right[column]);
                    if !((sent - right).abs() <= NEAR) {
                        wrong += 1;
                        example.get_or_insert((rank, at, from + column, sent, right));
                    }
                }
            }
        }
        let Some((rank, at, column, sent, right)) = example else { return Ok(()) };
        Err(format!(
            "columns {from} to {} of {} rows, layer {}: {wrong} numbers are wrong at the bell. The first is column \
             {column} of row {at} of rank {rank}: {sent} for {right}",
            from + columns, half.kept(), half.layer,
        ))
    }
}

/// The Engram without tables. All its rows are zeros.
struct NoTables {
    zeros: Buffer<u16>,
}

impl Store for NoTables {
    fn keep(&self, _: u64) -> Result<()> {
        Ok(())
    }

    fn agree(&self) -> Result<()> {
        Ok(())
    }

    fn ahead(&self, _: &[Four]) -> Result<()> {
        Ok(())
    }

    fn begin(&self, _: &[Four], _: Option<usize>, _: bool) -> Result<()> {
        Ok(())
    }

    fn fetch(&self, on: On<'_>, _: usize, _: &[Four], to: &mut Write<'_, u16>) -> Result<()> {
        let stream = on.stream;
        for from in (0..to.len()).step_by(self.zeros.len()) {
            let end = to.len().min(from + self.zeros.len());
            stream.copy(to.part(from..end)?, stream.read(&self.zeros, ..end - from)?)?;
        }
        Ok(())
    }

    fn end(&self) -> Result<()> {
        Ok(())
    }
}

/// The mover with made-up weights, and the thread for the other ranks.
struct Bench {
    mover: Mover,
    others: Others,
    /// The pages that the mover has for each slot.
    known: Tables,
    rank: usize,
    layer: usize,
    times: usize,
    numbers: bool,
}

struct Given {
    folder: PathBuf,
    rank: u32,
    patience: Duration,
    limit: Duration,
    layer: usize,
    times: usize,
    numbers: bool,
    cases: Vec<Case>,
}

impl Given {
    fn read() -> Result<Self> {
        let mut given = Self {
            folder: PathBuf::new(),
            rank: 0,
            patience: Duration::from_secs(2),
            limit: Duration::from_secs(180),
            layer: 0,
            times: 4,
            numbers: true,
            cases: Vec::new(),
        };
        let mut arguments = std::env::args().skip(1);
        while let Some(argument) = arguments.next() {
            let mut number = || {
                let next = arguments.next().and_then(|next| next.parse::<u32>().ok());
                next.ok_or_else(|| Error::new(format!("{argument} needs a number")))
            };
            match argument.as_str() {
                "--rank" => given.rank = number()?,
                "--only-bells" => given.numbers = false,
                "--layer" => given.layer = number()? as usize,
                "--times" => given.times = number()? as usize,
                "--patience" => given.patience = Duration::from_secs(number()?.into()),
                "--limit" => given.limit = Duration::from_secs(number()?.into()),
                _ if given.folder.as_os_str().is_empty() => given.folder = argument.into(),
                case => given.cases.push(Case::read(case)?),
            }
        }
        check!(!given.folder.as_os_str().is_empty(), "{USAGE}");
        check!(given.layer < LAYERS, "there is no layer {}", given.layer);
        check!((given.rank as usize) < RANKS, "there is no rank {}", given.rank);
        let rank = given.rank as usize;
        if given.cases.is_empty() {
            given.cases = CASES.split_whitespace().map(Case::read).collect::<Result<_>>()?;
        }
        for case in &given.cases {
            // The others answer with what this rank has. If it lacked more than a row, nobody would know theirs.
            let fits = !case.is_shared() || case.slots > 1 || case.rows % RANKS == 0 || (case.rows - 1) % RANKS == rank;
            check!(fits, "`{}` works for rank {}, or with rows in fours", case.name, (case.rows - 1) % RANKS);
        }
        Ok(given)
    }
}

impl Bench {
    fn new(given: &Given, pack: &str) -> Result<Self> {
        let slab: Rc<RefCell<Option<Arc<Slab>>>> = Rc::default();
        let its = Rc::clone(&slab);
        let connect = move |device: &Device, kernels: &Rc<Kernels>, rank: u32, _: usize| {
            let ring = Cluster::new(device, kernels, rank)?;
            *its.borrow_mut() = Some(ring.alone());
            let zeros = device.zeros("no rows", 1 << 20)?;
            let (ring, store): (Rc<dyn Ring>, Rc<dyn Store>) = (Rc::new(ring), Rc::new(NoTables { zeros }));
            Ok((ring, store))
        };
        let mut mover = Mover::new(None, Ok(Connect { world: RANKS as u8, keep: None, now: Box::new(connect) }));
        let (rows, pages, rank) = (ROWS as u32, PAGES as u32, given.rank);
        mover.obey(Order::Load { rank, rows, pages, slab: SLAB as u32, checks: false, pack: pack.into() })?;
        let slabs = (0..PAGES.div_ceil(SLAB) as u32).collect();
        check!(mover.obey(Order::Map { slabs })? == Answer::Done, "there is no memory for pages");
        let slab = slab.borrow_mut().take().ok_or_else(|| Error::new("the mover has no ring"))?;
        let others = Others::start(slab, rank, given.patience, given.numbers).map_err(Error::new)?;
        others.expect(Vec::new(), Vec::new(), false, "warm");
        mover.obey(Order::Warm)?;
        others.settle().map_err(Error::new)?;
        let known = Tables::new(pages, ROWS);
        let Given { layer, times, numbers, .. } = *given;
        Ok(Self { mover, others, known, rank: rank as usize, layer, times, numbers })
    }

    fn all(&mut self) -> Result<&mut Loaded> {
        match &mut self.mover {
            Mover::Has(all) => Ok(all),
            Mover::Paged(_) => Err(Error::new("bells requires fully resident weights")),
            Mover::Waits(_) => Err(Error::new("the mover hasn't loaded")),
        }
    }

    /// Runs a case. How many sends came, and of how many the numbers are known, or what is wrong.
    fn run(&mut self, case: &Case, right: &mut Right) -> std::result::Result<(usize, usize), String> {
        let done = self.launch(case);
        let ended = self.all().and_then(|all| finish_all(&all.gpu.device));
        // What the thread has seen says more than the error that comes from it.
        let came = self.others.settle()?;
        done.map_err(|error| error.to_string())?;
        ended.map_err(|error| error.to_string())?;
        self.all().and_then(|all| all.gpu.ring.check()).map_err(|error| error.to_string())?;
        let tokens = case.tokens();
        if self.numbers {
            came.iter().try_for_each(|one| right.compare(one, &tokens, case.kind == Some(Kind::Decode)))?;
        }
        let slots: Vec<u32> = (0..case.slots as u32).collect();
        self.all().and_then(|all| branches::reset(all, &slots)).map_err(|error| error.to_string())?;
        let is_known = |one: &&Came| one.due.as_ref().is_some_and(|due| !self.numbers || due.what != What::Drafted);
        Ok((came.len(), came.iter().filter(is_known).count()))
    }

    fn launch(&mut self, case: &Case) -> Result<()> {
        let asked = Asked { prompt: 0, sample: SAMPLE };
        let Some(kind) = case.kind else {
            // The drafter goes on after a token of each slot.
            let ready = Case { kind: Some(Kind::Decode), ..case.clone() };
            self.launch(&ready)?;
            self.others.settle().map_err(Error::new)?;
            self.others.expect(sends_of_drafter(case.slots), Vec::new(), false, &case.name);
            let drafts = |slot: usize| Drafting {
                slot: slot as u32, token: token(slot) as u32, position: 1, depth: 5, sample: SAMPLE,
            };
            self.mover.obey(Order::Draft { count: 5, slots: (0..case.slots).map(drafts).collect() })?;
            return Ok(());
        };
        let (work, alone) = (case.work(kind), kind == Kind::PromptEnd && case.slots == 1);
        let halves = plan::plan(kind, case.rows, alone.then_some(0))?;
        let asked = vec![Asked { prompt: if alone { case.rows as u32 } else { 0 }, ..asked }; case.slots];
        if case.whole {
            let ring = Rc::clone(&self.all()?.gpu.ring);
            let due = halves.iter().map(|half| sends(half, &*ring)).collect::<Result<Vec<_>>>()?.concat();
            self.others.expect(due, dealt(&halves, self.rank), false, &case.name);
            let words = self.known.write(&work);
            self.known.follow(&words)?;
            self.mover.obey(Order::Run { as_many: false, as_shown: false, asked, work: words })?;
            return Ok(());
        }
        let half = Halves { layer: self.layer, starts: true, goes_on: false, ..halves[0] };
        let halves = vec![half; self.times];
        let ring = Rc::clone(&self.all()?.gpu.ring);
        let due = halves.iter().map(|half| sends(half, &*ring)).collect::<Result<Vec<_>>>()?.concat();
        self.others.expect(due, Vec::new(), true, &case.name);
        let Loaded { gpu, weights, slots, pass, layers, engram, .. } = self.all()?;
        let on = gpu.on();
        slots.save(on, &work)?;
        slots.send(on.stream, &work)?;
        pass.send(on.stream, &work, &asked, slots, Vec::new(), false)?;
        passes::embed(on, weights, pass, layers)?;
        for half in halves {
            layers.run(on, half, weights, slots, pass, engram)?;
        }
        on.side.join(on.stream)?;
        on.stream.finish()
    }
}

/// What it does now, for whoever ends it.
type Now = Arc<Mutex<String>>;

fn say(now: &Now, what: String) {
    *now.lock().unwrap_or_else(|error| error.into_inner()) = what;
}

fn run(given: &Given, now: &Now) -> Result<bool> {
    let start = Instant::now();
    let path = given.folder.join("bells.ds41");
    let pack = path.to_str().ok_or_else(|| Error::new("the folder's name isn't text"))?.to_owned();
    let (mut bench, mut wrong, mut bells) = (None, 0, 0);
    for case in &given.cases {
        // Rows that the ranks share need other weights.
        let fits = |(_, right): &(Bench, Right)| right.shared == case.is_shared();
        let (mut its, mut right) = match bench.take().filter(fits) {
            Some(both) => both,
            None => {
                let (began, shared) = (Instant::now(), case.is_shared());
                say(now, "it loads the made-up weights".into());
                let made = Made::new(given.rank as usize, shared);
                made.write(&path)?;
                let its = Bench::new(given, &pack)?;
                println!("loaded in {:.1} s", began.elapsed().as_secs_f32());
                (its, Right { made, shared, known: HashMap::new() })
            }
        };
        say(now, format!("{} runs", case.name));
        let began = Instant::now();
        match its.run(case, &mut right) {
            Ok((count, known)) => {
                bells += count;
                let took = began.elapsed().as_secs_f32();
                let what = if given.numbers { "with the right numbers in" } else { "of which it expected" };
                println!("{}: {count} sends, {what} {known}, {took:.3} s", case.name);
                bench = Some((its, right));
            }
            Err(what) => {
                wrong += 1;
                // Nothing on the GPU can be relied on now, so all of it is made again.
                println!("{}: WRONG: {what}", case.name);
            }
        }
    }
    drop(bench);
    let (count, took) = (given.cases.len(), start.elapsed().as_secs_f32());
    println!("{} of {count} cases are right, with {bells} sends, in {took:.1} s", count - wrong);
    Ok(wrong == 0)
}

fn main() -> ExitCode {
    let given = match Given::read() {
        Ok(given) => given,
        Err(error) => {
            eprintln!("bells: {error}");
            return ExitCode::FAILURE;
        }
    };
    let (now, path) = (Now::default(), given.folder.join("bells.ds41"));
    let (limit, its, file) = (given.limit, Arc::clone(&now), path.clone());
    // A kernel that never ends can't be stopped from here. The driver ends it when the process is gone.
    std::thread::spawn(move || {
        std::thread::sleep(limit);
        let what = its.lock().map(|what| what.clone()).unwrap_or_default();
        println!("WRONG: {} s are over, and {what} still", limit.as_secs());
        if let Some(first) = others::NOTED.lock().unwrap_or_else(|error| error.into_inner()).as_ref() {
            println!("What was wrong first: {first}");
        }
        let _ = std::fs::remove_file(file);
        // SAFETY: nothing of this process is needed any more.
        unsafe { libc::_exit(1) }
    });
    let done = run(&given, &now);
    let _ = std::fs::remove_file(path);
    match done {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            println!("WRONG: {error}");
            ExitCode::FAILURE
        }
    }
}
