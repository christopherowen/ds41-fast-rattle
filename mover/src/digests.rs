//! Digests of the rows that each layer passes on, to find the first layer where two programs differ. The program
//! `digests` is the mover and says them, and so does `traced` if it is asked to. In `mover` itself `Rows::digests` is
//! always empty, and nothing is launched or copied for it.
//!
//! The patch in `tests/digests` makes ds41-fast write the same lines, and `tests/digests/first.py` compares them:
//!
//! - `digest test HASH`: of the numbers from 0 to 20479, so that both have the same digest.
//! - `digest pass N FROM ROWS HASH`: a pass begins, with so many rows from position FROM on. HASH is of its tokens.
//! - `digest rows N PLACE FROM STEP HASH...`: of the rows at the positions FROM, FROM + STEP and so on. PLACE is 0 after
//!   the embedding, the number of the layer plus 1 after that layer, and 41 for the rows that go into the head.
//! - `digest token N TOKEN`: the token of its last row, or `none`.
//!
//! Only passes of one slot have lines. A rank says the last 128 of its own rows. Of those that no later layer needs it
//! says nothing: what is left of them in the buffer means nothing.

use crate::check;
use crate::device::Device;
use crate::error::{During, Result};
use crate::kernels::On;
use crate::layers::{Form, Halves, Rows};
use crate::memory::Buffer;
use crate::model::{HIDDEN, LAYERS, RANKS};
use crate::mover::{Loaded, Mover};
use crate::orders::{Answer, Order};
use crate::pipe::Obey;
use crate::work::{Kind, Work};
use std::fmt::Write as _;
use std::io::Write as _;
use std::ops::Range;

/// How many rows of a pass are kept at each place.
const KEPT: usize = 128;
/// The numbers of a row in its four streams.
const STREAMS: usize = 4 * HIDDEN;
const EMBEDDED: usize = 0;
const HEAD: usize = LAYERS + 1;

/// The rows of a pass that are kept at a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Taken {
    place: usize,
    first: usize,
    step: usize,
    count: usize,
}

/// A pass with lines.
struct About {
    from: usize,
    rows: usize,
    tokens: u64,
}

pub struct Digests {
    /// The four streams of `KEPT` rows after the embedding and after each layer, and the rows that go into the head.
    streams: Buffer<u16>,
    heads: Buffer<u16>,
    taken: Vec<Taken>,
    /// Whether the pass runs in graphs. What `take` notes while a graph is recorded isn't there when it runs again, so
    /// `begin` has noted it already.
    graphs: bool,
    about: Option<About>,
    passes: usize,
}

fn mix(hash: u64, word: u64) -> u64 {
    let mixed = (hash ^ word).wrapping_mul(0x100_0000_01b3);
    mixed ^ mixed >> 32
}

fn digest(words: impl Iterator<Item = u64>) -> u64 {
    words.fold(0xcbf2_9ce4_8422_2325, mix)
}

/// The digest of a row, eight bytes at a time.
fn digest_of(row: &[u16]) -> u64 {
    digest(row.chunks_exact(4).map(|four| four.iter().rev().fold(0, |word, &value| word << 16 | u64::from(value))))
}

/// The last `KEPT` of some rows.
fn last(rows: Range<usize>) -> Range<usize> {
    rows.end - rows.len().min(KEPT)..rows.end
}

impl Digests {
    fn new(device: &Device) -> Result<Self> {
        let streams = device.zeros("d_digest_rows", HEAD * KEPT * STREAMS)?;
        let heads = device.zeros("d_digest_heads", KEPT * HIDDEN)?;
        device.settle()?;
        Ok(Self { streams, heads, taken: Vec::new(), graphs: false, about: None, passes: 0 })
    }

    /// A pass begins, or goes on after a pause. Then it has no lines.
    pub fn begin(&mut self, work: &Work) -> Result<()> {
        self.taken.clear();
        self.graphs = work.kind()? == Kind::Decode;
        dump::pass(if self.graphs { 0 } else { work.rows() });
        if self.graphs {
            let rows = last(0..work.rows());
            let at = |place| Taken { place, first: rows.start, step: 1, count: rows.len() };
            self.taken.extend((EMBEDDED..=HEAD).map(at));
        }
        self.about = match &work.parts[..] {
            [part] if (work.from, work.to) == (0, LAYERS as u32) => Some(About {
                from: part.from as usize,
                rows: part.len(),
                tokens: digest(part.tokens.iter().chain(&part.drafts).map(|&token| u64::from(token))),
            }),
            _ => None,
        };
        Ok(())
    }

    /// Keeps the last ones of the rows `own` of a buffer. The first of `own` is row `first` of the pass, and the next
    /// one is `step` rows after it.
    fn take(
        &mut self, on: On<'_>, place: usize, all: &Buffer<u16>, own: Range<usize>, first: usize, step: usize,
    ) -> Result<()> {
        let kept = last(own.clone());
        let (count, first) = (kept.len(), first + (kept.start - own.start) * step);
        let (width, to) = if place == HEAD { (HIDDEN, &mut self.heads) } else { (STREAMS, &mut self.streams) };
        let at = if place == HEAD { 0 } else { place * KEPT * STREAMS };
        let to = on.stream.write(to, at..at + count * width)?;
        on.stream.copy(to, on.stream.read(all, kept.start * width..kept.end * width)?)?;
        if !self.graphs && count > 0 {
            self.taken.push(Taken { place, first, step, count });
        }
        Ok(())
    }

    /// The lines of the last pass, which has ended.
    fn lines(&mut self, device: &Device, answer: &Answer) -> Result<String> {
        let mut lines = String::new();
        let Some(About { from, rows, tokens }) = self.about.take() else { return Ok(lines) };
        self.passes += 1;
        let pass = self.passes;
        if pass == 1 {
            let _ = writeln!(lines, "digest test {:016x}", digest_of(&(0..STREAMS as u16).collect::<Vec<_>>()));
        }
        let _ = writeln!(lines, "digest pass {pass} {from} {rows} {tokens:016x}");
        for Taken { place, first, step, count } in &self.taken {
            let (width, all) = if *place == HEAD { (HIDDEN, &self.heads) } else { (STREAMS, &self.streams) };
            let at = if *place == HEAD { 0 } else { place * KEPT * STREAMS };
            let _ = write!(lines, "digest rows {pass} {place} {} {step}", from + first);
            for row in device.get_now(all, at..at + count * width)?.chunks_exact(width) {
                let _ = write!(lines, " {:016x}", digest_of(row));
            }
            lines.push('\n');
        }
        if let Answer::Tokens(tokens) = answer
            && let Some(token) = tokens.last()
        {
            let token = token.map_or("none".into(), |token| token.to_string());
            let _ = writeln!(lines, "digest token {pass} {token}");
        }
        Ok(lines)
    }
}

impl Rows {
    /// Keeps the rows of a pass after the embedding, if somebody wants their digests.
    pub fn show_embedded(&mut self, on: On<'_>, rows: usize) -> Result<()> {
        let Some(digests) = &mut self.digests else { return Ok(()) };
        digests.take(on, EMBEDDED, &self.streams, 0..rows, 0, 1)
    }

    /// The same for the rows that come out of a layer.
    pub fn show(&mut self, on: On<'_>, half: &Halves, rank: usize) -> Result<()> {
        let Some(digests) = &mut self.digests else { return Ok(()) };
        check!(half.form != Form::Two, "one layer of a prompt in two batches");
        let own = half.own(rank, half.first);
        let (first, step) = if half.form == Form::Fourths { (own.start * RANKS + rank, RANKS) } else { (own.start, 1) };
        digests.take(on, half.layer + 1, &self.streams, own, first, step)
    }

    /// The same for the rows that go into the head. They are the first ones in `input`, and `rows` of the pass.
    pub fn show_heads(&mut self, on: On<'_>, rows: Range<usize>) -> Result<()> {
        let Some(digests) = &mut self.digests else { return Ok(()) };
        digests.take(on, HEAD, &self.input, 0..rows.len(), rows.start, 1)
    }
}

/// Whole buffers of some layers of one pass, as files, to see how far two programs are apart. The first line of
/// `ds41-start/dump.txt` in the home folder has the number of rows of the pass, and then the layers. The files are
/// `ds41-start/dump/ours/ROWS.LAYER.NAME.N`, and N counts those of a name in a layer. A pass of one that writes isn't
/// among them. Only the program `digests` does this.
pub mod dump {
    use crate::device::Stream;
    use crate::error::{During, Error, Result};
    use cuda_core::{DeviceBuffer, IntoResult, sys};
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::fs;

    #[derive(Default)]
    struct State {
        folder: String,
        rows: usize,
        layers: Vec<usize>,
        layer: usize,
        counts: HashMap<String, usize>,
    }

    thread_local! {
        static STATE: RefCell<State> = RefCell::default();
    }

    pub(super) fn pass(rows: usize) {
        let home = std::env::var("HOME").unwrap_or_default();
        let said = fs::read_to_string(format!("{home}/ds41-start/dump.txt")).unwrap_or_default();
        let mut numbers = said.split_whitespace().filter_map(|word| word.parse::<usize>().ok());
        let wanted = numbers.next() == Some(rows);
        let layers = if wanted { numbers.collect() } else { Vec::new() };
        let folder = format!("{home}/ds41-start/dump/ours");
        STATE.set(State { folder, rows, layers, ..State::default() });
    }

    pub fn layer(number: usize) {
        STATE.with_borrow_mut(|all| {
            all.layer = number;
            all.counts.clear();
        });
    }

    pub fn dump<T>(on: &Stream, name: &str, from: &DeviceBuffer<T>) -> Result<()> {
        let path = STATE.with_borrow_mut(|all| {
            if from.num_bytes() == 0 || !all.layers.contains(&all.layer) {
                return None;
            }
            let count = all.counts.entry(name.to_string()).or_default();
            *count += 1;
            Some(format!("{}/{}.{}.{name}.{}", all.folder, all.rows, all.layer, *count - 1))
        });
        let Some(path) = path else { return Ok(()) };
        on.finish()?;
        let mut bytes = vec![0u8; from.num_bytes()];
        // SAFETY: both have room for these bytes, and the call returns when they have been written.
        unsafe { sys::cuMemcpyDtoH_v2(bytes.as_mut_ptr().cast(), from.cu_deviceptr(), bytes.len()) }
            .result()
            .during("copy a dump")?;
        fs::write(&path, bytes).map_err(|error| Error::new(format!("{path}: {error}")))
    }
}

/// A mover that writes the lines to the standard error, which `launch/start.sh` keeps as the log of a rank.
pub struct Shows(pub Mover);

/// Asks for digests when the mover has loaded, and writes those of a pass when it has ended.
fn after(all: &mut Loaded, loads: bool, answer: &Answer) -> Result<()> {
    if loads {
        all.layers.rows.digests = Some(Digests::new(&all.gpu.device)?);
        return Ok(());
    }
    let Some(digests) = &mut all.layers.rows.digests else { return Ok(()) };
    if digests.about.is_none() {
        return Ok(());
    }
    all.gpu.stream.finish()?;
    // In one piece, since the engine writes to the same log.
    let lines = digests.lines(&all.gpu.device, answer)?;
    std::io::stderr().write_all(lines.as_bytes()).during("write digests")
}

impl Obey for Shows {
    fn obey(&mut self, order: Order) -> Result<Answer> {
        let loads = matches!(order, Order::Load { .. });
        let answer = self.0.obey(order)?;
        if let Mover::Has(all) = &mut self.0 {
            after(all, loads, &answer)?;
        }
        Ok(answer)
    }

    fn meet(&mut self, order: crate::cards::Order) -> Result<crate::cards::Answer> {
        self.0.meet(order)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_digest_has_every_number_in_its_place() {
        let row: Vec<u16> = (0..STREAMS as u16).collect();
        // `tests/digests/first.py` has this number too.
        assert_eq!(format!("{:016x}", digest_of(&row)), "438e11eba74531f3");
        for at in [0, 1, 4, STREAMS - 1] {
            let mut other = row.clone();
            other[at] ^= 1;
            assert_ne!(digest_of(&other), digest_of(&row));
        }
        let mut other = row.clone();
        other.swap(0, 4);
        assert_ne!(digest_of(&other), digest_of(&row));
    }

    #[test]
    fn the_last_rows_are_kept() {
        assert_eq!([last(0..4), last(0..128), last(250..500), last(7..7)], [0..4, 0..128, 372..500, 7..7]);
    }
}
