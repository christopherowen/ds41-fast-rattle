//! How a source layer makes compressed entries, which it and the layers after it read once they are older than the
//! window. In layers 2, 8 and 14 an entry stands for two tokens, whose keys are added up by a weight that each token
//! has. In layer 20 it stands for one. `run_kv_source_write` of `src/runtime/24_engram_kv_write.cuh`.

use super::Attention;
use crate::check;
use crate::device::Event;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::{EPSILON, Rows};
use crate::memory::Read;
use crate::model::{HEAD_WIDTH, HIDDEN, RANKS, SOURCES, halves};
use crate::pass::{Alike, Drafts, Part, Pass, Text};
use crate::products;
use crate::slots::{Slots, TABLE};
use crate::weights::{Compressor, Layer};
use ds41_draft_body::forks::Forks;
use std::ops::Range;

/// The most rows of a prompt's pass whose entries keep the sign of a zero, as those of a decode pass do.
const EXACT: usize = 2048;
/// From so many rows of a longer pass on, a block of the kernel writes eight entries, and codes their keys twice.
const EIGHT: usize = 129;
/// The bytes of an entry on its way to the other ranks.
const ENTRY: usize = 356;
/// The entries of a page.
const PAGE: usize = 64;

/// Where the keys of the rows are in `Rows::shared`, with their weights and what is made of both. `d_comp_ckv`,
/// `d_comp_cscore` and `d_comp_latent`: each has 512 numbers for each row that there is room for.
struct Places {
    keys: usize,
    weights: usize,
    pooled: usize,
}

impl Places {
    fn of(rows: &Rows) -> Self {
        let most = rows.scale.len();
        let keys = most * crate::layers::SHARED_SEARCH;
        let weights = keys + most * HEAD_WIDTH * 4;
        Self { keys, weights, pooled: weights + most * HEAD_WIDTH * 4 }
    }

    /// `rows` of the keys in f32.
    fn keys(&self, rows: Range<usize>) -> Range<usize> {
        self.keys + rows.start * HEAD_WIDTH * 4..self.keys + rows.end * HEAD_WIDTH * 4
    }

    fn weights(&self, rows: Range<usize>, width: usize) -> Range<usize> {
        self.weights + rows.start * width * 4..self.weights + rows.end * width * 4
    }

    /// `rows` of what becomes entries, in bf16.
    fn pooled(&self, rows: Range<usize>) -> Range<usize> {
        self.pooled + rows.start * HEAD_WIDTH * 2..self.pooled + rows.end * HEAD_WIDTH * 2
    }
}

/// The number of a source layer among the four.
pub fn source_of(layer: usize) -> Result<usize> {
    let source = SOURCES.iter().position(|&source| source == layer);
    source.ok_or_else(|| Error::new(format!("layer {layer} has no entries of its own")))
}

/// Rows of a pass that become entries.
struct Making<'a> {
    on: On<'a>,
    compressor: &'a Compressor,
    /// Scores per row before pooling, one or one per key dimension. Unpooled layers have none.
    width: usize,
    layer: usize,
    source: usize,
    /// Which rows of the pass.
    rows: Range<usize>,
    speeds: Read<'a, f32>,
}

impl Attention {
    /// The entries of all rows of a pass, of which every rank has all in `rows.input`, from `input` on. Decode passes
    /// have kernels for a few rows. While drafts of theirs may be taken back, the slot also keeps the first token of
    /// each pair, and what branches have in common goes to the pages of each.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compress_whole<E>(
        &self, on: On<'_>, layer: &Layer<E>, number: usize, which: Range<usize>, input: usize, slots: &mut Slots,
        pass: &mut Pass, rows: &mut Rows,
    ) -> Result<()> {
        let making = Making::new(on, layer, number, which, self.speeds_of(on.stream, number)?)?;
        making.multiply(input, 0..making.rows.len(), pass.alike().is_ok(), rows)?;
        making.pool(slots, pass, rows)?;
        making.write(slots, pass, rows)?;
        match pass.alike() {
            Ok(Alike { drafts: Drafts::Branches, .. }) => making.share_with_branches(slots, pass),
            _ => Ok(()),
        }
    }

    /// The same if each rank has a block of the rows in `rows.input`, from `input` on (TP4 default).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compress_shared<E>(
        &self, on: On<'_>, layer: &Layer<E>, number: usize, which: Range<usize>, rank: usize, input: usize, beside: bool,
        slots: &mut Slots, pass: &mut Pass, rows: &mut Rows,
    ) -> Result<()> {
        self.compress_shared_for_world(on, layer, number, which, rank, RANKS, input, beside, slots, pass, rows)
    }

    /// World-size-aware (`ranks in 2..=4`) sequence-parallel KV entry compression.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compress_shared_for_world<E>(
        &self, on: On<'_>, layer: &Layer<E>, number: usize, which: Range<usize>, rank: usize, ranks: usize,
        input: usize, beside: bool, slots: &mut Slots, pass: &mut Pass, rows: &mut Rows,
    ) -> Result<()> {
        let making = Making::new(on, layer, number, which, self.speeds_of(on.stream, number)?)?;
        let m = making.rows.len();
        let each = crate::layers::plan::sp_stride_for_world(ranks, m);
        let own = (rank * each).min(m)..((rank + 1) * each).min(m);
        let ways = Ways { rank, ranks, each, own: own.clone(), beside: beside.then_some((&self.ready, &self.arrived)) };
        making.multiply(input, own, false, rows)?;
        let texts = pass.texts(making.rows.clone());
        match &texts[..] {
            [text] if !halves(number) => making.share_rows(&ways, text, slots, pass, rows),
            [text] if text.from % 2 == 0 => making.share_pairs(&ways, text, slots, pass, rows),
            _ => making.share_plain(&ways, slots, pass, rows),
        }
    }
}

/// How the ranks share the rows.
struct Ways<'a> {
    rank: usize,
    ranks: usize,
    /// How many rows each has at most, and which ones this one has.
    each: usize,
    own: Range<usize>,
    /// When its part is ready and when it has those of all, if the ring works beside the kernels.
    beside: Option<(&'a Event, &'a Event)>,
}

/// Which pairs of a text's rows each rank has, if the first row is the first of a pair. If a block has an odd number of
/// rows, the last row of rank 0 and the first one of rank 1 are a pair, and so are those of ranks 2 and 3. And if the
/// text has an odd number, its last row has to wait for the next one. Each rank sends such a row as it is, after its
/// entries. `LocalPairAnyMPlan`.
struct Pairs {
    /// The pairs of each rank: which row of its own is the first one's, how many there are, and their numbers.
    starts: [usize; RANKS],
    counts: [usize; RANKS],
    firsts: [usize; RANKS],
    /// The row of each rank that has its other one elsewhere, and the numbers of the two pairs that are apart.
    edges: Option<([usize; RANKS], [usize; RANKS / 2])>,
    /// The last row of the last rank, if it has to wait.
    waits: Option<usize>,
    /// The most entries of a rank, and where the rows as they are follow in what it sends, whose bytes end after them.
    most: usize,
    plain: usize,
    bytes: usize,
}

fn row_stride(width: usize) -> usize {
    ((HEAD_WIDTH + width) * 4).next_multiple_of(16)
}

#[test]
fn scalar_and_channel_scores() {
    let places = Places { keys: 0, weights: 16384, pooled: 32768 };
    assert_eq!(places.weights(2..5, 1), 16392..16404);
    assert_eq!(places.weights(2..5, 512), 20480..26624);
    assert_eq!(places.weights(8..8, 512), 32768..32768);
    for (width, bytes) in [(1, 2064), (512, 4096)] {
        let stride = row_stride(width);
        assert_eq!(stride, bytes);
        // At 641 rows each rank has up to 161. Two pairs cross ranks and the final row waits.
        let pairs = Pairs::new(641, 161, stride).unwrap();
        assert_eq!(pairs.counts, [80, 80, 80, 78]);
        assert_eq!(pairs.waits, Some(157));
        assert_eq!(pairs.bytes, 28480 + 2 * bytes);
        assert_eq!(pairs.edges.unwrap(), ([160, 0, 160, 0], [80, 241]));
        // At 645 rows only the pending row travels after the padded entries.
        let pending = Pairs::new(645, 162, stride).unwrap();
        assert_eq!(pending.edges, None);
        assert_eq!(pending.waits, Some(158));
        assert_eq!(pending.bytes, 28848 + bytes);
        let even = Pairs::new(640, 160, stride).unwrap();
        assert_eq!(even.bytes, 80 * ENTRY);
    }
}

impl Pairs {
    fn new(m: usize, each: usize, stride: usize) -> Result<Self> {
        Self::new_for_world(RANKS, m, each, stride)
    }

    fn new_for_world(ranks: usize, m: usize, each: usize, stride: usize) -> Result<Self> {
        check!((2..=RANKS).contains(&ranks), "unsupported SP world size {ranks}");
        let last = m.checked_sub((ranks - 1) * each).filter(|&last| last >= 1 + each % 2 * (m % 2));
        let last = last.ok_or_else(|| Error::new(format!("the last rank has no row of a pair among {m}")))?;
        let (split, odd) = (each % 2 == 1, m % 2 == 1);
        check!(!split || ranks == RANKS, "odd SP stride {each} on world_size={ranks} would split 2:1 pairs");
        let of = |rank: usize| {
            if rank >= ranks {
                0
            } else if rank == ranks - 1 {
                last - odd as usize
            } else {
                each
            }
        };
        let starts: [usize; RANKS] = std::array::from_fn(|rank| (rank < ranks && split && rank % 2 == 1) as usize);
        let counts: [usize; RANKS] =
            std::array::from_fn(|rank| if rank < ranks { (of(rank) - starts[rank]) / 2 } else { 0 });
        let firsts = std::array::from_fn(|rank| if rank < ranks { (rank * each + starts[rank]) / 2 } else { 0 });
        let edges = std::array::from_fn(|rank| if rank % 2 == 0 { each - 1 } else { 0 });
        let apart = [(each - 1) / 2, (3 * each - 1) / 2];
        check!(counts.iter().sum::<usize>() + 2 * split as usize == m / 2, "some of {m} rows have no pair");
        let (most, extra) = (each / 2, split as usize + odd as usize);
        let plain = if extra == 0 { most * ENTRY } else { (most * ENTRY).next_multiple_of(16) };
        Ok(Self {
            starts,
            counts,
            firsts,
            edges: split.then_some((edges, apart)),
            waits: odd.then(|| last - 1),
            most,
            plain,
            bytes: plain + extra * stride,
        })
    }
}

impl<'a> Making<'a> {
    fn new<E>(
        on: On<'a>, layer: &'a Layer<E>, number: usize, rows: Range<usize>, speeds: Read<'a, f32>,
    ) -> Result<Self> {
        let compressor = layer.compressor.as_ref();
        let compressor = compressor.ok_or_else(|| Error::new(format!("layer {number} makes no entries")))?;
        let width = compressor.gate.as_ref().map_or(0, |gate| gate.len() / HIDDEN);
        Ok(Self { on, compressor, width, layer: number, source: source_of(number)?, rows, speeds })
    }

    /// Makes the keys of some rows, counted from the first one here, and the weights if there are any. Just these rows
    /// are in `rows.input`, from `input` on.
    fn multiply(&self, input: usize, own: Range<usize>, few: bool, rows: &mut Rows) -> Result<()> {
        let (on, places) = (self.on, Places::of(rows));
        let stream = on.stream;
        let x = input * HIDDEN..(input + own.len()) * HIDDEN;
        let keys = stream.read(&rows.input, x.clone())?;
        let Some(gate) = &self.compressor.gate else {
            let to = stream.write(&mut rows.shared, places.pooled(own))?;
            return if few {
                products::plain_few_rounded(on, &mut rows.large, keys, &self.compressor.keys, to)
            } else {
                products::plain_rounded(on, &mut rows.large, keys, &self.compressor.keys, to)
            };
        };
        let to = stream.write(&mut rows.shared, places.keys(own.clone()))?;
        if few {
            products::plain_few(on, &mut rows.large, keys, &self.compressor.keys, to)?;
        } else {
            products::plain(on, &mut rows.large, keys, &self.compressor.keys, to)?;
        }
        let x = stream.read(&rows.input, x)?;
        let to = stream.write(&mut rows.shared, places.weights(own, self.width))?;
        if few {
            products::plain_few(on, &mut rows.large, x, gate, to)
        } else {
            products::plain(on, &mut rows.large, x, gate, to)
        }
    }

    /// Makes what becomes entries from the keys of all rows here.
    fn pool(&self, slots: &mut Slots, pass: &mut Pass, rows: &mut Rows) -> Result<()> {
        let On { kernels, stream, .. } = self.on;
        let (m, places, few) = (self.rows.len(), Places::of(rows), pass.alike().is_ok());
        let (count, pooled) = (m as u32, places.pooled(0..m));
        if !halves(self.layer) {
            return self.norm(slots, pass, rows, pooled, Some(self.rows.clone()));
        }
        if pass.alike().is_err() {
            pair(self.on, pass, self.rows.clone())?;
        }
        let part = |part| pass.read_rows(stream, part, self.rows.clone());
        // Partners are counted from the first row here on, and stand at the front. A decode pass has all its rows here.
        let partners = |part| pass.read_rows(stream, part, 0..m);
        let (keys, weights) = (places.keys(0..m), places.weights(0..m, self.width));
        let blocks = [2, m];
        let program = &kernels.attention.pool_with_carry;
        {
            let ([keys, weights], [pooled]) =
                stream.parts(&mut rows.shared, [keys.clone(), weights.clone()], [pooled.clone()])?;
            program.pool_with_carry(
                stream,
                &*kernels.two(blocks, [256, 1], |shape| program.prepare_pool_with_carry(shape))?,
                &*keys.of()?,
                &*weights.of()?,
                &*part(Part::Slots)?,
                &*part(Part::Positions)?.of()?,
                &*partners(Part::First)?,
                &*stream.read(&slots.carry, ..)?,
                &*stream.read(&slots.carry_weight, ..)?,
                &mut *stream.write(&mut slots.carry_at, ..)?,
                &mut *pooled.of()?,
                count,
                self.source as u32,
                self.width as u32,
            )?;
        }
        {
            let (keys, weights) = (stream.read(&rows.shared, keys)?, stream.read(&rows.shared, weights)?);
            let (keys, weights) = (keys.of::<f32>()?, weights.of::<f32>()?);
            let (told, program) = (slots.faults.read()?, &kernels.draft_body.taps);
            program.check_carry(
                stream,
                &*kernels.one(m, 256, |shape| program.prepare_check_carry(shape))?,
                &*keys,
                &*weights,
                &*part(Part::Slots)?,
                &*part(Part::Positions)?.of()?,
                count,
                self.width as u32,
                &*told.bad,
                &*told.from,
                // A graph runs in many passes, so its kernels read the number of the one that runs.
                &*if few { told.pass } else { stream.nothing()? },
                slots.faults.pass(),
                u32::MAX,
                -1,
            )?;
            let program = &kernels.attention.keep_even;
            program.keep_even(
                stream,
                &*kernels.two(blocks, [256, 1], |shape| program.prepare_keep_even(shape))?,
                &*keys,
                &*weights,
                &*part(Part::Slots)?,
                &*part(Part::Positions)?.of()?,
                &*partners(Part::Waits)?,
                &mut *stream.write(&mut slots.carry, ..)?,
                &mut *stream.write(&mut slots.carry_weight, ..)?,
                &mut *stream.write(&mut slots.carry_at, ..)?,
                count,
                self.source as u32,
                self.width as u32,
            )?;
        }
        if pass.alike().is_ok_and(|alike| alike.drafts != Drafts::No) {
            self.keep_pairs(slots, pass, rows)?;
        }
        self.norm(slots, pass, rows, pooled, Some(self.rows.clone()))
    }

    /// Keeps the key and the weight of each row that is the first token of a pair, for when drafts are taken back.
    /// `rt_csa2_record_spec_even_kernel`.
    fn keep_pairs(&self, slots: &mut Slots, pass: &Pass, rows: &Rows) -> Result<()> {
        let On { kernels, stream, .. } = self.on;
        let (m, places, unsure) = (self.rows.len(), Places::of(rows), &mut slots.unsure);
        let program = &kernels.draft_body.taps;
        program.record_evens(
            stream,
            &*kernels.two([2, m], [256, 1], |shape| program.prepare_record_evens(shape))?,
            &*stream.read(&rows.shared, places.keys(0..m))?.of()?,
            &*stream.read(&rows.shared, places.weights(0..m, self.width))?.of()?,
            &*pass.read(stream, Part::Slots)?,
            &*pass.read(stream, Part::Positions)?.of()?,
            &*stream.read(&unsure.base, ..)?,
            &mut *stream.write(&mut unsure.pairs, ..)?,
            &mut *stream.write(&mut unsure.pairs_weight, ..)?,
            &mut *stream.write(&mut unsure.pairs_at, ..)?,
            m as u32,
            self.source as u32,
            self.width as u32,
        )?;
        Ok(())
    }

    /// Copies the entries that branches have in common with the main draft to the pages of their own slots.
    /// `rt_fork_sync_prefix_comp_kv_kernel`.
    fn share_with_branches(&self, slots: &mut Slots, pass: &Pass) -> Result<()> {
        let On { kernels, stream, .. } = self.on;
        let program = &kernels.draft_body.forks;
        program.share_entries(
            stream,
            &*kernels.one(8, 256, |shape| program.prepare_share_entries(shape))?,
            &*pass.read(stream, Part::Branches)?.of::<Forks>()?,
            &*stream.read(&slots.tables, ..)?,
            &mut *stream.nothing_mut()?,
            &mut *stream.write(&mut slots.entries, ..)?.of()?,
            &mut *stream.nothing_mut()?,
            &mut *stream.write(&mut slots.keys, ..)?.of()?,
            self.source as u32,
            self.ratio(),
            TABLE as u32,
        )?;
        Ok(())
    }

    /// Puts what becomes entries where the slots' pages say. Rows of a long pass are coded in another way than those of
    /// a short one, or of one that a rank has shared: a zero loses its sign, and keys are coded twice. As this rounds
    /// them twice too, the keys before in the same page have to follow. Decode passes write entries as a long one does,
    /// but one at a time and with keys that are coded once.
    fn write(&self, slots: &mut Slots, pass: &Pass, rows: &Rows) -> Result<()> {
        let On { kernels, stream, .. } = self.on;
        let (m, few) = (self.rows.len(), pass.alike().is_ok());
        let exact = !few && pass.rows() <= EXACT && pass.images().is_none();
        let texts = pass.texts(self.rows.clone());
        let part = |part| pass.read_rows(stream, part, self.rows.clone());
        let pooled = stream.read(&rows.shared, Places::of(rows).pooled(0..m))?;
        slots.hide(stream, self.source)?;
        if let ([text], true) = (&texts[..], m >= EIGHT && !exact && !few) {
            let ratio = self.ratio() as usize;
            let (first, count) = (text.from / ratio, (m + text.from % ratio) / ratio);
            if first % PAGE != 0 {
                let page = self.table(text.slot) + first / PAGE;
                let program = &kernels.attention.repack_keys;
                program.repack_keys(
                    stream,
                    &*kernels.one(first % PAGE, 128, |shape| program.prepare_repack_keys(shape))?,
                    &*stream.read(&slots.tables, page..page + 1)?,
                    &mut *stream.write(&mut slots.keys, ..)?,
                )?;
            }
            let program = &kernels.prefill.write_eight_entries;
            program.write_eight_entries(
                stream,
                &*kernels.one(count.div_ceil(8), 128, |shape| program.prepare_write_eight_entries(shape))?,
                &*pooled.of()?,
                &*stream.read(&self.compressor.index_keys, ..)?.of()?,
                &*stream.nothing()?,
                &*stream.read(&self.compressor.index_norm, ..)?,
                &*part(Part::Slots)?,
                &*part(Part::Positions)?.of()?,
                &*stream.read(&slots.tables, ..)?,
                &*self.speeds,
                &mut *stream.nothing_mut()?,
                &mut *stream.write(&mut slots.entries, ..)?,
                &mut *stream.nothing_mut()?,
                &mut *stream.write(&mut slots.keys, ..)?,
                m as u32,
                self.source as u32,
                self.ratio(),
                TABLE as u32,
                EPSILON,
            )?;
            return slots.show(stream, self.source);
        }
        let program = &kernels.attention.write_entries;
        program.write_entries(
            stream,
            &*kernels.one(m, 256, |shape| program.prepare_write_entries(shape))?,
            &*pooled.of()?,
            &*stream.nothing()?,
            &*stream.read(&self.compressor.index_keys, ..)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&self.compressor.index_norm, ..)?,
            &*part(Part::Slots)?,
            &*part(Part::Positions)?.of()?,
            &*stream.read(&slots.tables, ..)?,
            &*self.speeds,
            &mut *stream.nothing_mut()?,
            &mut *stream.write(&mut slots.entries, ..)?,
            &mut *stream.nothing_mut()?,
            m as u32,
            self.source as u32,
            self.ratio(),
            TABLE as u32,
            EPSILON,
            &mut *stream.write(&mut slots.keys, ..)?,
            exact as u32,
        )?;
        slots.show(stream, self.source)
    }

    /// Where the pages of a slot start for these entries.
    fn table(&self, slot: usize) -> usize {
        (slot * SOURCES.len() + self.source) * TABLE
    }

    /// Gives all ranks some bytes of `Rows::shared`, of which each has a part. Each of `all` is where they start, and
    /// how many a rank has.
    fn share<const N: usize>(&self, ways: &Ways<'_>, rows: &mut Rows, all: [(usize, usize); N]) -> Result<()> {
        let On { stream, side, ring, .. } = self.on;
        let on = if ways.beside.is_some() { &side.comm } else { stream };
        if let Some((ready, _)) = ways.beside {
            stream.record(ready)?;
            on.wait_for(ready)?;
        }
        for (start, each) in all {
            ring.gather(on, &mut on.write(&mut rows.shared, start..start + ways.ranks * each)?)?;
        }
        if let Some((_, arrived)) = ways.beside {
            on.record(arrived)?;
            stream.wait_for(arrived)?;
        }
        Ok(())
    }

    /// Each row is an entry: the ranks make those of their own rows, and tell each other.
    fn share_rows(
        &self, ways: &Ways<'_>, text: &Text, slots: &mut Slots, pass: &Pass, rows: &mut Rows,
    ) -> Result<()> {
        let (places, own, each) = (Places::of(rows), &ways.own, ways.each * ENTRY);
        let pass_rows = self.rows.start + own.start..self.rows.start + own.end;
        self.norm(slots, pass, rows, places.pooled(own.clone()), Some(pass_rows))?;
        let sent = places.keys + ways.rank * each;
        self.pack(rows, places.pooled(own.clone()), sent, text.from + own.start)?;
        self.share(ways, rows, [(places.keys, each)])?;
        let m = self.rows.len();
        self.place(text.slot, slots, rows, places.keys..places.keys + m * ENTRY, 0, [m, 0, 0, 0], [text.from, 0, 0, 0])
    }

    /// Each two rows are one, and the first row is the first of two.
    fn share_pairs(
        &self, ways: &Ways<'_>, text: &Text, slots: &mut Slots, pass: &Pass, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = self.on;
        let (places, m, rank) = (Places::of(rows), self.rows.len(), ways.rank);
        // Each unpaired row has 512 key values and one or 512 scores. Only the wire stride includes padding.
        let raw = HEAD_WIDTH + self.width;
        let stride = row_stride(self.width);
        let (pairs, first) = (Pairs::new_for_world(ways.ranks, m, ways.each, stride)?, text.from / 2);
        let (keys, weights) = (places.keys(ways.own.clone()), places.weights(ways.own.clone(), self.width));
        let own = rank * pairs.most..rank * pairs.most + pairs.counts[rank];
        let pool = |on: &mut Rows, from: [Range<usize>; 2], to: Range<usize>, places: [usize; 4]| -> Result<()> {
            let count = to.len() / (HEAD_WIDTH * 2);
            let ([keys, weights], [to]) = stream.parts(&mut on.shared, from, [to])?;
            let (program, [at, step, weight_at, weight_step]) = (&kernels.prefill.encode_rows, places);
            program.pool_pairs(
                stream,
                &*kernels.one(2 * count, 256, |shape| program.prepare_pool_pairs(shape))?,
                &*keys.of()?,
                &*weights.of()?,
                &mut *to.of()?,
                at as u32,
                step as u32,
                weight_at as u32,
                weight_step as u32,
                self.width as u32,
            )?;
            Ok(())
        };
        if !own.is_empty() {
            let start = pairs.starts[rank];
            let steps = [start * HEAD_WIDTH, HEAD_WIDTH, start * self.width, self.width];
            pool(rows, [keys.clone(), weights.clone()], places.pooled(own.clone()), steps)?;
        }
        // The rows that are sent as they are wait behind the pairs, because the entries take the place of all rows.
        let aside = places.pooled(ways.ranks * pairs.most..ways.ranks * pairs.most).start;
        let edge = pairs.edges.map(|(edges, _)| Some(edges[rank]));
        let waits = pairs.waits.map(|row| (rank == ways.ranks - 1).then_some(row));
        let mut extra = 0;
        for row in [edge, waits].into_iter().flatten() {
            let to = aside + extra..aside + extra + raw * 4;
            let ([keys, weights], [to]) =
                stream.parts(&mut rows.shared, [keys.clone(), weights.clone()], [to])?;
            let program = &kernels.prefill.encode_rows;
            program.pack_row(
                stream,
                &*kernels.one(raw.div_ceil(256), 256, |shape| program.prepare_pack_row(shape))?,
                &*keys.of()?,
                &*weights.of()?,
                &mut *to.of()?,
                row.map_or(-1, |row| row as i32),
                self.width as u32,
            )?;
            extra += stride;
        }
        let sent = places.keys + rank * pairs.bytes;
        if !own.is_empty() {
            self.norm(slots, pass, rows, places.pooled(own.clone()), None)?;
            self.pack(rows, places.pooled(own), sent, first + pairs.firsts[rank])?;
        }
        if extra > 0 {
            let to = sent + pairs.plain..sent + pairs.plain + extra;
            let ([from], [to]) = stream.parts(&mut rows.shared, [aside..aside + extra], [to])?;
            stream.copy(to, from)?;
        }
        self.share(ways, rows, [(places.keys, pairs.bytes)])?;
        let all = places.keys..places.keys + ways.ranks * pairs.bytes;
        if extra == 0 {
            // Then the entries of all ranks follow each other.
            let all = all.start..all.start + m / 2 * ENTRY;
            return self.place(text.slot, slots, rows, all, 0, [m / 2, 0, 0, 0], [first, 0, 0, 0]);
        }
        let firsts = pairs.firsts.map(|pair| first + pair);
        self.place(text.slot, slots, rows, all.clone(), pairs.bytes, pairs.counts, firsts)?;
        if let Some((_, apart)) = pairs.edges {
            let pooled = places.pooled(0..apart.len());
            let (at, step) = (pairs.plain / 4, pairs.bytes / 4);
            pool(rows, [all.clone(), all.clone()], pooled.clone(), [at, step, at + HEAD_WIDTH, step])?;
            self.norm(slots, pass, rows, pooled.clone(), None)?;
            for (i, pair) in apart.into_iter().enumerate() {
                let sent = pooled.end + i * ENTRY;
                self.pack(rows, places.pooled(i..i + 1), sent, first + pair)?;
                self.place(text.slot, slots, rows, sent..sent + ENTRY, 0, [1, 0, 0, 0], [first + pair, 0, 0, 0])?;
            }
        }
        if pairs.waits.is_some() {
            let at = all.end - stride;
            self.keep(text.slot, slots, rows, at..at + raw * 4, text.from + m - 1)?;
        }
        Ok(())
    }

    /// Several texts, or one that starts with the second row of a pair: then all ranks get the numbers of all rows, and
    /// go on as if they had made them.
    fn share_plain(&self, ways: &Ways<'_>, slots: &mut Slots, pass: &mut Pass, rows: &mut Rows) -> Result<()> {
        let (places, own) = (Places::of(rows), &ways.own);
        if halves(self.layer) {
            let parts = [(places.keys, ways.each * HEAD_WIDTH * 4), (places.weights, ways.each * self.width * 4)];
            self.share(ways, rows, parts)?;
            self.pool(slots, pass, rows)?;
        } else {
            let of_pass = self.rows.start + own.start..self.rows.start + own.end;
            self.norm(slots, pass, rows, places.pooled(own.clone()), Some(of_pass))?;
            self.share(ways, rows, [(places.pooled, ways.each * HEAD_WIDTH * 2)])?;
        }
        self.write(slots, pass, rows)
    }

    /// Codes some entries for the way to the other ranks: to `sent` in `rows.shared`, for those from `first` on.
    fn pack(&self, rows: &mut Rows, pooled: Range<usize>, sent: usize, first: usize) -> Result<()> {
        let On { kernels, stream, .. } = self.on;
        let (count, program) = (pooled.len() / (HEAD_WIDTH * 2), &kernels.prefill.encode);
        let ([pooled], [mut to]) = stream.parts(&mut rows.shared, [pooled], [sent..sent + count * ENTRY])?;
        program.pack_entries(
            stream,
            &*kernels.one(count.div_ceil(8), 128, |shape| program.prepare_pack_entries(shape))?,
            &*pooled.of()?,
            &*stream.read(&self.compressor.index_keys, ..)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&self.compressor.index_norm, ..)?,
            &*self.speeds,
            &mut *to,
            count as u32,
            first as i32,
            EPSILON,
            self.ratio(),
        )?;
        Ok(())
    }

    /// Puts entries where the slot's pages say. Those of each rank start `each` bytes after those of the one before.
    #[allow(clippy::too_many_arguments)]
    fn place(
        &self, slot: usize, slots: &mut Slots, rows: &Rows, sent: Range<usize>, each: usize, counts: [usize; RANKS],
        firsts: [usize; RANKS],
    ) -> Result<()> {
        let On { kernels, stream, .. } = self.on;
        let (count, program) = (counts.iter().sum::<usize>(), &kernels.prefill.encode);
        slots.hide(stream, self.source)?;
        program.place_entries(
            stream,
            &*kernels.one(count.div_ceil(8), 256, |shape| program.prepare_place_entries(shape))?,
            &*stream.read(&rows.shared, sent)?.of()?,
            &*stream.read(&slots.tables, ..)?,
            &mut *stream.nothing_mut()?,
            &mut *stream.write(&mut slots.entries, ..)?,
            &mut *stream.nothing_mut()?,
            &mut *stream.write(&mut slots.keys, ..)?,
            self.table(slot) as u32,
            (each / 4) as u32,
            counts.map(|count| count as u32),
            firsts.map(|first| first as i32),
        )?;
        slots.show(stream, self.source)
    }

    /// Keeps the last row, which waits for the next one of its slot. Its numbers are at `from` in `rows.shared`.
    fn keep(&self, slot: usize, slots: &mut Slots, rows: &Rows, from: Range<usize>, position: usize) -> Result<()> {
        let On { kernels, stream, .. } = self.on;
        let row = stream.read(&rows.shared, from.clone())?.of::<f32>()?;
        {
            let key = stream.read(&rows.shared, from.start..from.start + HEAD_WIDTH * 4)?.of::<f32>()?;
            let weight = stream.read(&rows.shared, from.start + HEAD_WIDTH * 4..from.end)?.of::<f32>()?;
            let (told, program) = (slots.faults.read()?, &kernels.draft_body.taps);
            program.check_carry(
                stream,
                &*kernels.one(1, 256, |shape| program.prepare_check_carry(shape))?,
                &*key,
                &*weight,
                &*stream.nothing()?,
                &*stream.nothing()?,
                1,
                self.width as u32,
                &*told.bad,
                &*told.from,
                &*stream.nothing()?,
                slots.faults.pass(),
                slot as u32,
                position as i32,
            )?;
        }
        let at = slot * crate::slots::HALVED + self.source;
        let numbers = at * HEAD_WIDTH..(at + 1) * HEAD_WIDTH;
        let program = &kernels.prefill.encode_rows;
        program.keep_row(
            stream,
            &*kernels.one(HEAD_WIDTH.div_ceil(256), 256, |shape| program.prepare_keep_row(shape))?,
            &*row,
            &mut *stream.write(&mut slots.carry, numbers.clone())?,
            &mut *stream.write(&mut slots.carry_weight, numbers.start..numbers.start + self.width)?,
            &mut *stream.write(&mut slots.carry_at, at..at + 1)?,
            position as i32,
        )?;
        Ok(())
    }

    fn ratio(&self) -> u32 {
        if halves(self.layer) { 2 } else { 1 }
    }

    /// Norms what becomes entries, and says which slots get numbers that aren't any. `of` are the rows of the pass that
    /// these are, if there is one for each.
    fn norm(
        &self, slots: &Slots, pass: &Pass, rows: &mut Rows, pooled: Range<usize>, of: Option<Range<usize>>,
    ) -> Result<()> {
        let On { kernels, stream, .. } = self.on;
        let m = pooled.len() / (HEAD_WIDTH * 2);
        let (texts, few) = (pass.texts(self.rows.clone()), pass.alike().is_ok());
        let alone = !few && texts.iter().all(|text| text.slot == texts[0].slot);
        let part = |part, wanted: bool| match &of {
            Some(of) if wanted => pass.read_rows(stream, part, of.clone()),
            _ => stream.nothing(),
        };
        let (told, program) = (slots.faults.read()?, &kernels.attention.norm_in_place);
        program.norm_in_place(
            stream,
            &*kernels.one(m, 256, |shape| program.prepare_norm_in_place(shape))?,
            &mut *stream.write(&mut rows.shared, pooled)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&self.compressor.norm, ..)?,
            m as u32,
            HEAD_WIDTH as u32,
            EPSILON,
            &*told.bad,
            &*part(Part::Slots, !alone)?,
            if alone { texts[0].slot as u32 } else { u32::MAX },
            &*part(Part::Positions, halves(self.layer))?.of()?,
            slots.faults.pass(),
            &*told.from,
            &*part(Part::Positions, true)?.of()?,
            // Graphs run in many passes.
            &*if few { told.pass } else { stream.nothing()? },
        )?;
        Ok(())
    }
}

/// Finds for each of these rows of a prompt the one before it that it shares an entry with, and which rows wait for the
/// next one. A long pass goes in two batches, and each is on its own here: a row whose other one is in the batch before
/// finds it where rows wait. A decode pass has got both from the host.
fn pair(on: On<'_>, pass: &mut Pass, rows: Range<usize>) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let (program, blocks) = (&kernels.attention.pair_tokens, rows.len().div_ceil(256));
    let ([slots, positions], [first, waits]) =
        pass.parts(stream, [Part::Slots, Part::Positions], rows, [Part::First, Part::Waits])?;
    program.pair_tokens(
        stream,
        &*kernels.one(blocks, 256, |shape| program.prepare_pair_tokens(shape))?,
        &*slots,
        &*positions.of()?,
        &mut *first.of()?,
        &mut *waits.of()?,
    )?;
    Ok(())
}
