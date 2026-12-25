//! The file with a rank's weights, `rank{r}.ds41`: `src/pack_vmm_loader.cpp` and `include/ds41_pack.h`.
//!
//! It starts with a header and a table of the tensors. The rest goes to the GPU as it is, 64 MiB at a time, while the
//! checksum of each tensor is taken. Nothing in the file is believed before it has been checked.

use crate::check;
use crate::device::Device;
use crate::error::{During, Error, Result};
use crate::memory::{Fixed, Plain};
use crate::sha256::Sha256;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::Mutex;

/// The file is read past the cache of the system, which needs addresses and lengths that are multiples of this.
const ALIGNED: usize = 65536;
/// How much is read at once.
const WINDOW: usize = 64 << 20;
const HEADER: usize = 112;
const ENTRY: usize = 232;

/// What a tensor's numbers are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    Bf16,
    /// Eight bits, e4m3.
    Fp8,
    /// A power of two for each 32 numbers, in ue8m0.
    Scale,
    /// Two numbers of four bits, e2m1, in each byte.
    Fp4,
    /// Scales whose rows are coded, each by itself. `rows` decodes them.
    Coded,
}

impl Kind {
    fn of(code: u32) -> Result<Self> {
        let kinds = [Self::F32, Self::Bf16, Self::Fp8, Self::Scale, Self::Fp4, Self::Coded];
        kinds.get(code as usize).copied().ok_or_else(|| Error(format!("a tensor of an unknown kind {code}")))
    }

    fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
            _ => 1,
        }
    }
}

/// A tensor in the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub kind: Kind,
    pub shape: Vec<usize>,
    /// Where its bytes are, counted from the first tensor on.
    pub start: usize,
    pub bytes: usize,
    sum: [u8; 32],
}

/// What stands in front of the tensors.
#[derive(Debug)]
struct Header {
    rank: usize,
    ranks: usize,
    entries: usize,
    table: usize,
    data: usize,
    end: usize,
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(std::array::from_fn(|i| bytes[at + i]))
}

fn u64_at(bytes: &[u8], at: usize) -> Result<usize> {
    let value = u64::from_le_bytes(std::array::from_fn(|i| bytes[at + i]));
    usize::try_from(value).ok().filter(|&value| value <= isize::MAX as usize).ok_or_else(|| Error::new("a huge number"))
}

fn header(bytes: &[u8]) -> Result<Header> {
    check!(bytes.len() >= HEADER && &bytes[..8] == b"DS41PACK", "this is no pack");
    check!(u32_at(bytes, 8) == 1, "version {} of packs is unknown", u32_at(bytes, 8));
    let (rank, ranks) = (u32_at(bytes, 12) as usize, u32_at(bytes, 16) as usize);
    let (entries, table) = (u64_at(bytes, 24)?, u64_at(bytes, 32)?);
    let (data, end) = (u64_at(bytes, 40)?, u64_at(bytes, 48)?);
    check!(rank < ranks, "rank {rank} of {ranks}");
    check!(data > 0 && data.is_multiple_of(ALIGNED) && end.is_multiple_of(ALIGNED), "the parts aren't aligned");
    check!(HEADER <= table && table <= data && data <= end, "the parts are in the wrong order");
    check!(entries <= (data - table) / ENTRY, "the table has no room for {entries} tensors");
    Ok(Header { rank, ranks, entries, table, data, end })
}

fn entry(bytes: &[u8], header: &Header) -> Result<Entry> {
    let name = bytes[..128].split(|&byte| byte == 0).next().unwrap_or_default();
    let name = std::str::from_utf8(name).map_err(|_| Error::new("a name that isn't text"))?.to_owned();
    let kind = Kind::of(u32_at(bytes, 128)).during(format_args!("`{name}`"))?;
    let dimensions = u32_at(bytes, 136) as usize;
    check!(dimensions <= 4, "`{name}` has {dimensions} dimensions");
    let shape = (0..dimensions).map(|i| u64_at(bytes, 144 + 8 * i)).collect::<Result<Vec<_>>>()?;
    let (start, stored, logical) = (u64_at(bytes, 176)?, u64_at(bytes, 184)?, u64_at(bytes, 192)?);
    let inside = start >= header.data && start <= header.end && stored <= header.end - start;
    check!(inside, "`{name}` isn't inside of the file");
    let size = shape.iter().try_fold(kind.bytes(), |size, &n| size.checked_mul(n));
    if kind == Kind::Coded {
        check!(dimensions == 2, "`{name}` has coded rows, but not two dimensions");
    } else {
        check!(stored == logical, "`{name}` has {stored} bytes for {logical}");
    }
    // The original takes any size if there are no dimensions. No pack has such a tensor.
    check!(size == Some(logical), "`{name}` has {logical} bytes, which isn't what {shape:?} needs");
    let sum = std::array::from_fn(|i| bytes[200 + i]);
    Ok(Entry { name, kind, shape, start: start - header.data, bytes: stored, sum })
}

/// The scales of coded rows. A row starts with how it is coded: 1 for one bit for each scale, 2 for two bits, both
/// after the row's least scale, and 0 for the scales themselves. `decode_scale_hybrid_host`, but strict: a sum over 255
/// is an error, as it is in `verify_scale_hybrid_sha256`.
pub fn rows(coded: &[u8], rows: usize, columns: usize) -> Result<Vec<u8>> {
    let mut scales = Vec::new();
    each_row(coded, rows, columns, |_, mode, row| {
        if mode == 0 {
            scales.extend_from_slice(row);
            return true;
        }
        let (least, bits) = (row[0], &row[1..]);
        let width = usize::from(mode);
        (0..columns).all(|i| {
            let more = bits[i * width / 8] >> (i * width % 8) & ((1 << width) - 1);
            least.checked_add(more).inspect(|&scale| scales.push(scale)).is_some()
        })
    })?;
    Ok(scales)
}

/// Where each coded row starts. `build_scale_hybrid_row_offsets`.
pub fn row_starts(coded: &[u8], rows: usize, columns: usize) -> Result<Vec<u32>> {
    let mut starts = Vec::new();
    each_row(coded, rows, columns, |start, _, _| u32::try_from(start).map(|start| starts.push(start)).is_ok())?;
    Ok(starts)
}

fn each_row(coded: &[u8], rows: usize, columns: usize, mut take: impl FnMut(usize, u8, &[u8]) -> bool) -> Result<()> {
    let mut at = 0;
    for row in 0..rows {
        let wrong = || Error(format!("row {row} of coded scales is broken"));
        let &mode = coded.get(at).ok_or_else(wrong)?;
        let columns = u32::try_from(columns).map_err(|_| wrong())?;
        let size = mover_disk::rules::scale_row(mode.into(), columns, (coded.len() - at) as u64).ok_or_else(wrong)?;
        let end = at + size as usize;
        if !take(at, mode, &coded[at + 1..end]) {
            return Err(wrong());
        }
        at = end;
    }
    check!(at == coded.len(), "{} bytes are left after the last coded row", coded.len() - at);
    Ok(())
}

/// The checksum of a tensor of which only a part has been read.
struct Sum<'a> {
    of: &'a Entry,
    seen: usize,
    sha: Sha256,
    /// The checksum is that of the scales, not of the bytes in the file. So coded rows wait here until all are there.
    coded: Vec<u8>,
}

impl<'a> Sum<'a> {
    fn new(of: &'a Entry) -> Self {
        Self { of, seen: 0, sha: Sha256::default(), coded: Vec::new() }
    }

    fn add(&mut self, bytes: &[u8]) {
        self.seen += bytes.len();
        if self.of.kind == Kind::Coded { self.coded.extend_from_slice(bytes) } else { self.sha.add(bytes) }
    }

    /// Compares it if the tensor is complete, and gives it back if it isn't.
    fn end(mut self) -> Result<Option<Self>> {
        if self.seen < self.of.bytes {
            return Ok(Some(self));
        }
        if self.of.kind == Kind::Coded {
            let scales = rows(&self.coded, self.of.shape[0], self.of.shape[1]).during(&self.of.name)?;
            self.sha.add(&scales);
        }
        check!(self.sha.end() == self.of.sum, "the checksum of `{}` is wrong", self.of.name);
        Ok(None)
    }
}

/// Checks the tensors, or parts of them, that lie in some bytes of the file. `open` are those that began before.
fn check_window<'a>(
    window: &[u8], at: usize, new: &'a [Entry], open: Vec<Sum<'a>>, threads: usize,
) -> Result<Vec<Sum<'a>>> {
    let work = Mutex::new(open.into_iter().chain(new.iter().map(Sum::new)));
    let left = Mutex::new(Ok(Vec::new()));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let next = work.lock().expect("no thread panics here").next();
                    let Some(mut sum) = next else { break };
                    let from = sum.of.start + sum.seen - at;
                    let to = (sum.of.start + sum.of.bytes - at).min(window.len());
                    sum.add(&window[from..to]);
                    let ended = sum.end();
                    let mut left = left.lock().expect("no thread panics here");
                    match (&mut *left, ended) {
                        (Ok(left), Ok(more)) => left.extend(more),
                        (Ok(_), Err(wrong)) => *left = Err(wrong),
                        (Err(_), _) => break,
                    }
                }
            });
        }
    });
    left.into_inner().expect("no thread panics here")
}

/// The weights on the GPU, and what is where.
pub struct Pack {
    pub rank: usize,
    pub ranks: usize,
    entries: HashMap<String, Entry>,
    bytes: Fixed<u8>,
    device: Device,
}

/// Opens the file so that reads go past the system's cache, or as usual if the disk can't do that.
fn open(path: &Path) -> std::io::Result<File> {
    let direct = OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path);
    direct.or_else(|_| File::open(path))
}

/// Room for `len` bytes that starts at a multiple of `ALIGNED`.
fn aligned(room: &mut Vec<u8>, len: usize) -> &mut [u8] {
    room.resize(len + ALIGNED, 0);
    let skip = room.as_ptr().align_offset(ALIGNED);
    &mut room[skip..][..len]
}

fn directory(file: &File, room: &mut Vec<u8>) -> Result<(Header, Vec<Entry>)> {
    file.read_exact_at(aligned(room, ALIGNED), 0).during("read the header")?;
    let header = header(aligned(room, ALIGNED))?;
    let length = file.metadata().during("ask for the length")?.len();
    check!(length >= header.end as u64, "the file ends after {length} of {} bytes", header.end);
    let front = aligned(room, header.data);
    file.read_exact_at(front, 0).during("read the table")?;
    let table = front[header.table..].chunks_exact(ENTRY).take(header.entries);
    let entries = table.map(|bytes| entry(bytes, &header)).collect::<Result<Vec<_>>>()?;
    Ok((header, entries))
}

fn by_name(entries: Vec<Entry>) -> Result<HashMap<String, Entry>> {
    let mut names = HashMap::with_capacity(entries.len());
    for entry in entries {
        if let Some(twice) = names.insert(entry.name.clone(), entry) {
            return Err(Error(format!("`{}` is there twice", twice.name)));
        }
    }
    Ok(names)
}

/// The rank pack kept open for routed FP4 weights. Only the directory and one read buffer stay here.
/// Scales, row offsets and device pointers are separate. This does not load a model.
pub struct ExpertFile {
    file: File,
    header: Header,
    entries: HashMap<String, Entry>,
    room: Vec<u8>,
    inner: usize,
}

/// Scales in W1, W3, W2 order, kept as the kernels use them. Only coded matrices need a row index.
pub struct ExpertScales {
    pub bytes: [Vec<u8>; 3],
    pub starts: Option<[Vec<u32>; 3]>,
}

// One matrix and the aligned part of the pack containing its bytes.
struct MatrixRead<'a> {
    tensor: &'a Entry,
    first: u64,
    skip: usize,
    len: usize,
}

impl<'a> MatrixRead<'a> {
    fn plan(
        entries: &'a HashMap<String, Entry>, header: &Header, inner: usize,
        layer: usize, expert: usize, which: usize, kind: Kind,
    ) -> Result<Self> {
        use crate::model::{HIDDEN, SCALED};
        let (part, group) = if kind == Kind::Fp4 { ("weight", 2) } else { ("scale", SCALED) };
        let name = format!("layers.{layer}.ffn.experts.{expert}.w{which}.{part}");
        let tensor = entries.get(&name).ok_or_else(|| Error(format!("no `{name}` in the pack")))?;
        let shape = if which == 2 { [HIDDEN, inner / group] } else { [inner, HIDDEN / group] };
        check!(tensor.kind == kind && tensor.shape == shape, "wrong type or shape for `{name}`");
        check!(tensor.start.is_multiple_of(16), "unaligned tensor `{name}`");
        if kind == Kind::Coded {
            // A raw row is longest except at one column, where a tag, base and bits take three bytes.
            check!(tensor.bytes <= shape[0] * (1 + shape[1]).max(3), "too many bytes for `{name}`");
        }
        let start = (header.data + tensor.start) as u64;
        let bytes = u32::try_from(tensor.bytes).map_err(|_| Error(format!("`{name}` is too long")))?;
        let (first, len) = mover_disk::rules::covering(start, bytes, header.end as u64)
            .ok_or_else(|| Error(format!("bad range for `{name}`")))?;
        Ok(Self { tensor, first, skip: (start - first) as usize, len: len as usize })
    }

    fn read(self, file: &File, room: &mut [u8]) -> Result<Vec<u8>> {
        let Self { tensor, first, skip, len } = self;
        let buffer = &mut room[..len];
        file.read_exact_at(buffer, first).during(&tensor.name)?;
        let data = &buffer[skip..][..tensor.bytes];
        let name = &tensor.name;
        let mut sum = Sum::new(tensor);
        sum.add(data);
        check!(sum.end()?.is_none(), "short tensor `{name}`");
        Ok(data.to_vec())
    }
}

impl ExpertFile {
    /// Check the requested rank and the partition before any weight is read.
    pub fn open(path: &Path, rank: usize, ranks: usize) -> Result<Self> {
        let file = open(path).during(path.display())?;
        let (header, entries) = directory(&file, &mut Vec::new())?;
        check!(rank == header.rank && ranks == header.ranks, "wrong rank or number of ranks in the pack");
        let whole = crate::model::INNER * crate::model::RANKS;
        check!(whole.is_multiple_of(ranks) && (whole / ranks).is_multiple_of(32), "uneven expert partition");
        Ok(Self { file, header, entries: by_name(entries)?, room: Vec::new(), inner: whole / ranks })
    }

    /// Read one main layer's expert in the order of `bind_experts`. Return nothing on a short read
    /// or a wrong checksum, even if the earlier matrices were good.
    pub fn read(&mut self, layer: usize, expert: usize) -> Result<[Vec<u8>; 3]> {
        self.three(layer, expert, Kind::Fp4)
    }

    /// Read the scales independently so they can stay resident when the weights are evicted.
    /// The checksum is over the decoded rows. The C++ can mix raw and coded matrices. The packer
    /// uses one encoding for all three and the Rust mover requires that here and in `bind_experts`.
    pub fn scales(&mut self, layer: usize, expert: usize) -> Result<ExpertScales> {
        use crate::model::{HIDDEN, SCALED};
        let name = format!("layers.{layer}.ffn.experts.{expert}.w1.scale");
        let coded = self.entries.get(&name).is_some_and(|t| t.kind == Kind::Coded);
        let bytes = self.three(layer, expert, if coded { Kind::Coded } else { Kind::Scale })?;
        let starts = if coded {
            Some([
                row_starts(&bytes[0], self.inner, HIDDEN / SCALED)?,
                row_starts(&bytes[1], self.inner, HIDDEN / SCALED)?,
                row_starts(&bytes[2], HIDDEN, self.inner / SCALED)?,
            ])
        } else {
            None
        };
        Ok(ExpertScales { bytes, starts })
    }

    fn three(&mut self, layer: usize, expert: usize, kind: Kind) -> Result<[Vec<u8>; 3]> {
        use crate::model::{EXPERTS, LAYERS};
        check!(layer < LAYERS && expert < EXPERTS, "no expert {expert} in layer {layer}");
        let mut matrices = [Vec::new(), Vec::new(), Vec::new()];
        for (out, which) in matrices.iter_mut().zip([1, 3, 2]) {
            let plan = MatrixRead::plan(&self.entries, &self.header, self.inner, layer, expert, which, kind)?;
            let room = aligned(&mut self.room, plan.len);
            *out = plan.read(&self.file, room)?;
        }
        Ok(matrices)
    }

    /// Stripe W1, W3, W2 over at most six readers, including the caller.
    /// Coverings may overlap in the file. Each worker has its own aligned buffer.
    /// Join before admission, then deliver errors in the same order as the serial reader.
    #[cfg(feature = "parallel-expert-reads")]
    pub(crate) fn read_parallel(&mut self, layer: usize, ids: &[usize]) -> Result<Vec<Result<[Vec<u8>; 3]>>> {
        use crate::model::{EXPERTS, LAYERS};
        const LANES: usize = 6;
        check!(layer < LAYERS && ids.iter().all(|&id| id < EXPERTS), "bad expert index");
        check!((1..=LANES).contains(&ids.len()), "bad expert read width");
        let mut results = ids.iter().map(|_| [const { None }; 3]).collect::<Vec<_>>();
        let mut lanes: [Vec<_>; LANES] = std::array::from_fn(|_| Vec::new());
        let mut stride = ALIGNED;
        for (i, (&id, slots)) in ids.iter().zip(&mut results).enumerate() {
            for (j, (which, slot)) in [1, 3, 2].into_iter().zip(slots).enumerate() {
                match MatrixRead::plan(&self.entries, &self.header, self.inner, layer, id, which, Kind::Fp4) {
                    Ok(plan) => {
                        stride = stride.max(plan.len);
                        lanes[(3 * i + j) % LANES].push((plan, slot));
                    }
                    Err(error) => *slot = Some(Err(error)),
                }
            }
        }
        let file = &self.file;
        let count = (3 * ids.len()).min(LANES);
        let buffers = aligned(&mut self.room, count * stride).chunks_exact_mut(stride);
        std::thread::scope(|scope| -> Result<()> {
            let mut tasks = lanes.into_iter().zip(buffers).map(|(lane, room)| move || {
                for (plan, value) in lane {
                    *value = Some(plan.read(file, room));
                }
            });
            let caller = tasks.next().ok_or_else(|| Error::new("no FP4 readers"))?;
            let mut workers = Vec::with_capacity(count - 1);
            for task in tasks {
                workers.push(std::thread::Builder::new().spawn_scoped(scope, task).during("start FP4 reader")?);
            }
            caller();
            let mut failed = false;
            for worker in workers {
                failed |= worker.join().is_err();
            }
            check!(!failed, "FP4 reader panicked");
            Ok(())
        })?;
        Ok(results.into_iter().map(|triple| {
            let [left, gate, down] = triple.map(|value| value.unwrap_or_else(|| Err(Error::new("missing FP4 read"))));
            Ok([left?, gate?, down?])
        }).collect())
    }

    // A partial pack is enough for individual reads. For a model, find every matrix before
    // allocating the resident pack, including experts that the first pass might never select.
    pub(crate) fn whole(&self) -> Result<()> {
        use crate::model::{EXPERTS, LAYERS};
        let mut kinds = Vec::with_capacity(3 * EXPERTS);
        for layer in 0..LAYERS {
            kinds.clear();
            for expert in 0..EXPERTS {
                self.check_expert(layer, expert, &mut kinds)?;
            }
            check!(
                mover_disk::rules::expert_scales(&kinds, EXPERTS as u32).is_some(),
                "mixed expert scale encodings in layer {layer}"
            );
        }
        Ok(())
    }

    fn check_expert(&self, layer: usize, expert: usize, kinds: &mut Vec<u32>) -> Result<()> {
        use crate::model::{HIDDEN, SCALED};
        for which in [1, 3, 2] {
            let (rows, columns) = if which == 2 { (HIDDEN, self.inner) } else { (self.inner, HIDDEN) };
            let find = |part: &str| {
                let name = format!("layers.{layer}.ffn.experts.{expert}.w{which}.{part}");
                self.entries.get(&name).ok_or_else(|| Error(format!("no `{name}` in the pack")))
            };
            let weight = find("weight")?;
            let right = weight.kind == Kind::Fp4 && weight.shape == [rows, columns / 2];
            check!(right && weight.bytes == rows * (columns / 2), "bad weight `{}`", weight.name);
            check!(weight.start.is_multiple_of(16), "unaligned tensor `{}`", weight.name);
            let scale = find("scale")?;
            let n = columns / SCALED;
            check!(scale.shape == [rows, n], "wrong shape for `{}`", scale.name);
            // The exact row boundaries and logical checksum are checked during the copy.
            let shortest = (1 + n).min(2 + n.div_ceil(8));
            let sizes = rows * shortest..=rows * (1 + n).max(3);
            kinds.push(match scale.kind {
                Kind::Scale if scale.bytes == rows * n => 3,
                Kind::Coded if sizes.contains(&scale.bytes) => 5,
                _ => return Err(Error(format!("bad scales `{}`", scale.name))),
            });
        }
        Ok(())
    }

    // The writer also puts draft weights in the experts section. Remove only the triples
    // that read() can fetch. Keep file offsets intact in self for later cache misses.
    fn resident(&self) -> Result<(Vec<Entry>, usize)> {
        use crate::model::{EXPERTS, HIDDEN, LAYERS};
        let mut tensors = self.entries.values().collect::<Vec<_>>();
        tensors.sort_by_key(|entry| entry.start);
        let mut deferred = std::collections::HashSet::new();
        for layer in 0..LAYERS {
            for expert in 0..EXPERTS {
                let mut count = 0;
                for which in [1, 3, 2] {
                    let name = format!("layers.{layer}.ffn.experts.{expert}.w{which}.weight");
                    if let Some(tensor) = self.entries.get(&name) {
                        let shape = if which == 2 { [HIDDEN, self.inner / 2] } else { [self.inner, HIDDEN / 2] };
                        check!(tensor.kind == Kind::Fp4 && tensor.shape == shape, "wrong type or shape for `{name}`");
                        check!(tensor.start.is_multiple_of(16), "unaligned tensor `{name}`");
                        deferred.insert(tensor.name.as_str());
                        count += 1;
                    }
                }
                check!(count == 0 || count == 3, "incomplete expert {expert} in layer {layer}");
            }
        }
        let room = (self.header.end - self.header.data) as u64;
        let mut size = 0;
        let mut kept = Vec::new();
        let mut previous: Option<(&Entry, usize)> = None;
        for tensor in tensors {
            if deferred.contains(tensor.name.as_str()) {
                continue;
            }
            if tensor.bytes == 0 {
                check!(Sum::new(tensor).end()?.is_none(), "short tensor `{}`", tensor.name);
                kept.push(Entry { start: 0, ..tensor.clone() });
                continue;
            }
            // Two names can stand for the same bytes. Share only an identical representation
            // and checksum, so checking the first suffices for both.
            if let Some((other, at)) = previous {
                if tensor.start == other.start && tensor.bytes == other.bytes {
                    let same = tensor.kind == other.kind && tensor.shape == other.shape && tensor.sum == other.sum;
                    check!(same, "conflicting tensors at `{}`", tensor.name);
                    kept.push(Entry { start: at, ..tensor.clone() });
                    continue;
                }
                check!(tensor.start >= other.start + other.bytes, "overlapping tensor `{}`", tensor.name);
            }
            let (at, after) = mover_disk::rules::place(size, tensor.bytes as u64, room)
                .ok_or_else(|| Error(format!("cannot place `{}`", tensor.name)))?;
            kept.push(Entry { start: at as usize, ..tensor.clone() });
            previous = Some((tensor, at as usize));
            size = after;
        }
        // A last coded row can be read a whole word at a time.
        Ok((kept, (size as usize).next_multiple_of(256)))
    }

    fn copy_resident(&mut self, kept: &[Entry], mut put: impl FnMut(usize, &[u8]) -> Result<()>) -> Result<()> {
        let mut previous = None;
        for target in kept {
            if target.bytes == 0 || previous == Some(target.start) {
                continue;
            }
            previous = Some(target.start);
            let source = &self.entries[&target.name];
            let mut sum = Sum::new(source);
            for offset in (0..source.bytes).step_by(WINDOW) {
                let start = (self.header.data + source.start + offset) as u64;
                let bytes = WINDOW.min(source.bytes - offset);
                let (first, len) = mover_disk::rules::covering(start, bytes as u32, self.header.end as u64)
                    .ok_or_else(|| Error(format!("bad range for `{}`", source.name)))?;
                let buffer = aligned(&mut self.room, len as usize);
                self.file.read_exact_at(buffer, first).during(&source.name)?;
                let data = &buffer[(start - first) as usize..][..bytes];
                sum.add(data);
                put(target.start + offset, data)?;
            }
            check!(sum.end()?.is_none(), "short tensor `{}`", source.name);
        }
        Ok(())
    }
}

impl Pack {
    /// Keep scales, shared experts and all other resident tensors on the device. Leave main
    /// routed FP4 weights in the same open file for ExpertPool, which checks them on demand.
    /// Requires checksums and a paged expert binder.
    pub fn load_resident(device: &Device, path: &Path, rank: usize, ranks: usize) -> Result<(Self, ExpertFile)> {
        Self::resident_from(device, ExpertFile::open(path, rank, ranks)?)
    }

    pub(crate) fn resident_from(device: &Device, mut file: ExpertFile) -> Result<(Self, ExpertFile)> {
        let (rank, ranks) = (file.header.rank, file.header.ranks);
        let (kept, size) = file.resident()?;
        let mut bytes = device.zeros::<u8>("pack", size)?;
        file.copy_resident(&kept, |at, data| device.put_now(&mut bytes, at, data))?;
        // The staging window can be much larger than a single expert read.
        file.room = Vec::new();
        device.settle()?;
        let bytes = bytes.fix()?;
        check!(bytes.address().is_multiple_of(256), "unaligned resident pack");
        let pack = Self { rank, ranks, entries: by_name(kept)?, bytes, device: device.clone() };
        Ok((pack, file))
    }

    /// Puts the file on the GPU. `check` says whether the checksums are taken, which costs more than reading.
    /// `PackVmmLoader::load_file`.
    pub fn load(device: &Device, path: &Path, check: bool) -> Result<Self> {
        Self::load_from(device, path, check).during(path.display())
    }

    fn load_from(device: &Device, path: &Path, check: bool) -> Result<Self> {
        let file = open(path).during("open")?;
        let mut room = Vec::new();
        let (header, mut entries) = directory(&file, &mut room)?;
        entries.sort_by_key(|entry| entry.start);

        let size = header.end - header.data;
        let mut bytes = device.unwritten::<u8>("pack", size)?;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let (mut open, mut next) = (Vec::new(), 0);
        for at in (0..size).step_by(WINDOW) {
            let window = aligned(&mut room, WINDOW.min(size - at));
            file.read_exact_at(window, (header.data + at) as u64).during("read the tensors")?;
            device.put_now(&mut bytes, at, window)?;
            if check {
                let end = next + entries[next..].partition_point(|entry| entry.start < at + window.len());
                open = check_window(window, at, &entries[next..end], open, threads)?;
                next = end;
            }
        }
        if check {
            // What is left is empty, and stands at the very end.
            check!(open.is_empty(), "a tensor goes on after the end");
            entries[next..].iter().try_for_each(|entry| Sum::new(entry).end().map(drop))?;
        }
        // SAFETY: the file is open, and this only says that its pages needn't stay in memory.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        device.settle()?;
        let names = by_name(entries)?;
        Ok(Self { rank: header.rank, ranks: header.ranks, entries: names, bytes: bytes.fix()?, device: device.clone() })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries.get(name).ok_or_else(|| Error(format!("there is no `{name}` in the pack")))
    }

    pub(crate) fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.entry(name)?.shape)
    }

    /// A tensor of a kind and a shape that are known before.
    pub fn tensor<T: Plain>(&self, name: &str, kind: Kind, shape: &[usize]) -> Result<Fixed<T>> {
        let entry = self.entry(name)?;
        let (its, of) = (entry.kind, &entry.shape);
        check!(its == kind && of == shape, "`{name}` is {its:?} of {of:?}, and has to be {kind:?} of {shape:?}");
        self.bytes.part(name, entry.start..entry.start + entry.bytes)
    }

    /// Scales, and whether their rows are coded.
    pub fn scales(&self, name: &str, shape: [usize; 2]) -> Result<(Fixed<u8>, bool)> {
        let coded = self.entry(name)?.kind == Kind::Coded;
        Ok((self.tensor(name, if coded { Kind::Coded } else { Kind::Scale }, &shape)?, coded))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(bytes: &[u8]) -> [u8; 32] {
        let mut sha = Sha256::default();
        sha.add(bytes);
        sha.end()
    }

    fn front(change: impl Fn(&mut Vec<u8>)) -> Vec<u8> {
        let mut bytes = b"DS41PACK".to_vec();
        for word in [1u32, 2, 4, 0] {
            bytes.extend(word.to_le_bytes());
        }
        for word in [1u64, 112, 65536, 131072] {
            bytes.extend(word.to_le_bytes());
        }
        bytes.resize(112, 0);
        bytes.extend(b"x.weight");
        bytes.resize(112 + 128, 0);
        for word in [1u32, 0, 2, 0] {
            bytes.extend(word.to_le_bytes());
        }
        for word in [3u64, 5, 0, 0, 65536 + 256, 30, 30] {
            bytes.extend(word.to_le_bytes());
        }
        bytes.extend(sum(b"x"));
        change(&mut bytes);
        bytes
    }

    fn read(bytes: &[u8]) -> Result<Entry> {
        let header = header(bytes)?;
        entry(&bytes[header.table..], &header)
    }

    // A narrow test-only matrix keeps this fixture small. The eighteen
    // non-overlapping payloads have overlapping 64 KiB read coverings.
    #[cfg(feature = "parallel-expert-reads")]
    #[test]
    fn parallel_reads_preserve_bytes_and_admission_order() {
        use crate::experts::ExpertPool;
        use crate::model::HIDDEN;
        let path = std::env::temp_dir().join(format!("pair-io-{}", std::process::id()));
        let out = File::options().create_new(true).read(true).write(true).open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        const INNER: usize = 32;
        let bytes = INNER * HIDDEN / 2;
        let mut entries = HashMap::new();
        let mut start = 16;
        for id in 0..6 {
            for w in [1, 3, 2] {
                let name = format!("layers.7.ffn.experts.{id}.w{w}.weight");
                let shape = if w == 2 { vec![HIDDEN, INNER / 2] } else { vec![INNER, HIDDEN / 2] };
                let data = vec![(id * 10 + w) as u8; bytes];
                out.write_all_at(&data, (ALIGNED + start) as u64).unwrap();
                let entry = Entry { name: name.clone(), kind: Kind::Fp4, shape, start, bytes, sum: sum(&data) };
                entries.insert(name, entry);
                start += bytes;
            }
        }
        let end = (ALIGNED + start).next_multiple_of(ALIGNED);
        out.set_len(end as u64).unwrap();
        let header = Header { rank: 0, ranks: 72, entries: entries.len(), table: HEADER, data: ALIGNED, end };
        let mut file = ExpertFile { file: out.try_clone().unwrap(), header, entries, room: Vec::new(), inner: INNER };
        let ids = [0, 1, 2, 3, 4, 5];
        for width in 1..=6 {
            let got = file.read_parallel(7, &ids[..width]).unwrap();
            assert_eq!(got.len(), width);
            for (id, payload) in got.into_iter().enumerate() {
                let values = payload.unwrap();
                assert_eq!(values, file.read(7, id).unwrap());
                for (matrix, w) in values.iter().zip([1, 3, 2]) {
                    assert!(matrix.iter().all(|&b| b == (id * 10 + w) as u8));
                }
            }
        }
        out.set_len((end - 1) as u64).unwrap();
        let mut short = file.read_parallel(7, &[0, 5]).unwrap().into_iter();
        assert!(short.next().unwrap().is_ok());
        assert!(short.next().unwrap().is_err());
        out.set_len(end as u64).unwrap();
        let corrupt = ALIGNED + file.entries["layers.7.ffn.experts.4.w2.weight"].start + bytes - 1;
        // Start with no scratch left from the direct reader checks above.
        file.room.clear();
        let mut pool = ExpertPool::new(file, 3).unwrap();
        assert!(pool.load(7, &[0, 1, 2, 3]).is_err());
        assert!(pool.load(7, &[0, 384]).is_err());
        assert!(pool.is_empty());
        pool.load(7, &[0, 1, 2]).unwrap();
        // A single matrix covers at most three blocks here. Six disjoint read
        // buffers distinguish the pool's parallel path from serial fallback.
        assert!(pool.file_for_test().room.len() >= 6 * ALIGNED);
        out.write_all_at(&[0xff], corrupt as u64).unwrap();
        let err = pool.load(7, &[3, 4, 5]).unwrap_err();
        assert!(err.0.contains("4.w2.weight") && err.0.contains("checksum"));
        out.set_len(0).unwrap();
        // Expert 3 displaced 0. The failed read of 4 did not evict 1, and
        // 5 was not admitted even though its own checksum was correct.
        assert_eq!(pool.load(7, &[1, 2, 3]).unwrap().len(), 3);
        assert!(pool.load(7, &[0, 5]).is_err());
        assert!(pool.load(7, &[5]).is_err());
        assert!(pool.load(7, &[0]).is_err());
    }

    // Only the directory matters here. Like bells, give equal matrices the same bytes.
    #[test]
    fn a_model_needs_every_expert_and_one_encoding_per_layer() {
        use crate::model::{EXPERTS, HIDDEN, INNER, LAYERS, SCALED};
        let mut entries = HashMap::new();
        for layer in 0..LAYERS {
            for expert in 0..EXPERTS {
                for w in [1, 3, 2] {
                    let (rows, columns) = if w == 2 { (HIDDEN, INNER) } else { (INNER, HIDDEN) };
                    for (part, kind, group) in [("weight", Kind::Fp4, 2), ("scale", Kind::Scale, SCALED)] {
                        let name = format!("layers.{layer}.ffn.experts.{expert}.w{w}.{part}");
                        let shape = vec![rows, columns / group];
                        let bytes = rows * (columns / group);
                        entries.insert(name.clone(), Entry { name, kind, shape, start: 0, bytes, sum: [0; 32] });
                    }
                }
            }
        }
        let mut file = ExpertFile {
            file: File::open("/dev/null").unwrap(),
            header: header(&front(|_| {})).unwrap(),
            entries, room: Vec::new(), inner: INNER,
        };
        file.whole().unwrap();
        let name = "layers.0.ffn.experts.1.w2.scale";
        file.entries.get_mut(name).unwrap().kind = Kind::Coded;
        assert!(file.whole().is_err());
        file.entries.get_mut(name).unwrap().kind = Kind::Scale;
        for w in [1, 3, 2] {
            file.entries.remove(&format!("layers.39.ffn.experts.383.w{w}.weight")).unwrap();
        }
        assert!(file.whole().is_err());
    }

    #[test]
    fn one_expert_from_a_two_rank_pack() {
        check_one_expert(2);
    }

    #[test]
    fn one_expert_from_a_four_rank_pack() {
        check_one_expert(4);
    }

    fn check_one_expert(ranks: usize) {
        let inner = 2304 / ranks;
        let bytes = inner * 2560;
        let end = (ALIGNED + 3 * (bytes + 256)).next_multiple_of(ALIGNED);
        let mut pack = front(|_| {});
        pack[12..16].copy_from_slice(&1u32.to_le_bytes());
        pack[16..20].copy_from_slice(&(ranks as u32).to_le_bytes());
        pack[24..32].copy_from_slice(&3u64.to_le_bytes());
        pack[48..56].copy_from_slice(&(end as u64).to_le_bytes());
        pack.truncate(HEADER);
        pack.resize(end, 0);
        for (i, which) in [2, 3, 1].into_iter().enumerate() {
            let start = ALIGNED + 256 + i * (bytes + 256);
            let data = &mut pack[start..start + bytes];
            data.fill(which);
            let digest = sum(data);
            let at = HEADER + i * ENTRY;
            let tensor = &mut pack[at..at + ENTRY];
            let name = format!("layers.0.ffn.experts.1.w{which}.weight");
            tensor[..name.len()].copy_from_slice(name.as_bytes());
            tensor[128] = 4; // MXFP4
            tensor[136] = 2;
            let (rows, columns) = if which == 2 { (5120, inner / 2) } else { (inner, 2560) };
            for (at, value) in [(144, rows), (152, columns), (176, start), (184, bytes), (192, bytes)] {
                tensor[at..at + 8].copy_from_slice(&(value as u64).to_le_bytes());
            }
            tensor[200..232].copy_from_slice(&digest);
        }
        let path = std::env::temp_dir().join(format!("expert-{ranks}-{}.ds41", std::process::id()));
        let file = File::create_new(&path).unwrap();
        file.write_all_at(&pack, 0).unwrap();
        let opened = ExpertFile::open(&path, 1, ranks);
        std::fs::remove_file(path).unwrap();
        let mut reader = opened.unwrap();
        assert!(reader.read(0, 2).is_err());
        let weights = reader.read(0, 1).unwrap();
        for (matrix, which) in weights.iter().zip([1, 3, 2]) {
            assert_eq!(matrix.len(), bytes);
            assert!(matrix.iter().all(|&byte| byte == which));
        }
        #[cfg(feature = "parallel-expert-reads")]
        {
            let got = reader.read_parallel(0, &[1]).unwrap().pop().unwrap().unwrap();
            assert_eq!(got, weights);
        }
        // The same file bytes may be needed by the draft and omitted for main routing.
        let routed = "layers.0.ffn.experts.1.w2.weight";
        let mut draft = reader.entries[routed].clone();
        draft.name = "mtp.0.ffn.experts.1.w2.weight".into();
        reader.entries.insert(draft.name.clone(), draft.clone());
        let mut alias = draft.clone();
        alias.name = "mtp.1.ffn.experts.1.w2.weight".into();
        reader.entries.insert(alias.name.clone(), alias.clone());
        let (kept, size) = reader.resident().unwrap();
        assert_eq!((kept.len(), size), (2, bytes));
        assert!(kept.iter().all(|t| t.start == 0 && t.name.starts_with("mtp.")));
        let mut copied = Vec::new();
        reader.copy_resident(&kept, |at, data| {
            assert_eq!(at, copied.len());
            copied.extend_from_slice(data);
            Ok(())
        }).unwrap();
        assert_eq!(copied, weights[2]);
        assert_eq!(reader.entries[routed].start, 256);
        reader.entries.get_mut(&alias.name).unwrap().sum[0] ^= 1;
        assert!(reader.resident().is_err());
        reader.entries.get_mut(&alias.name).unwrap().start += 256;
        assert!(reader.resident().is_err());
        reader.entries.remove(&alias.name);
        let removed = reader.entries.remove(routed).unwrap();
        assert!(reader.resident().is_err());
        reader.entries.insert(removed.name.clone(), removed);
        file.write_all_at(&[0], (ALIGNED + 256) as u64).unwrap();
        assert!(reader.read(0, 1).is_err());
        #[cfg(feature = "parallel-expert-reads")]
        {
            let bad = reader.read_parallel(0, &[1]).unwrap().pop().unwrap().unwrap_err();
            assert!(bad.0.contains("w2.weight") && bad.0.contains("checksum"));
            // A later missing descriptor must not mask an earlier bad payload.
            let w1 = &reader.entries["layers.0.ffn.experts.1.w1.weight"];
            file.write_all_at(&[0], (ALIGNED + w1.start) as u64).unwrap();
            reader.entries.remove("layers.0.ffn.experts.1.w3.weight").unwrap();
            let error = reader.read(0, 1).unwrap_err();
            assert!(error.0.contains("w1.weight") && error.0.contains("checksum"));
            assert_eq!(reader.read_parallel(0, &[1]).unwrap().pop().unwrap().unwrap_err(), error);
        }
    }

    #[test]
    fn an_experts_coded_scales_and_starts_stay_together() {
        // Rank 1 of 2. Each row here has one bit per scale, so all its values can be the same.
        let mut pack = front(|_| {});
        pack.truncate(HEADER);
        pack[12..16].copy_from_slice(&1u32.to_le_bytes());
        pack[16..20].copy_from_slice(&2u32.to_le_bytes());
        pack[24..32].copy_from_slice(&3u64.to_le_bytes());
        pack.resize(ALIGNED, 0);
        for (i, which) in [2, 3, 1].into_iter().enumerate() {
            let (rows, columns): (usize, usize) = if which == 2 { (5120, 36) } else { (1152, 160) };
            let mut row = vec![1, which];
            row.resize(2 + columns.div_ceil(8), 0);
            let start = pack.len().next_multiple_of(256);
            pack.resize(start, 0);
            pack.extend(row.repeat(rows));
            let at = HEADER + i * ENTRY;
            let tensor = &mut pack[at..at + ENTRY];
            let name = format!("layers.0.ffn.experts.1.w{which}.scale");
            tensor[..name.len()].copy_from_slice(name.as_bytes());
            tensor[128] = 5;
            tensor[136] = 2;
            for (at, value) in [(144, rows), (152, columns), (176, start), (184, rows * row.len()), (192, rows * columns)] {
                tensor[at..at + 8].copy_from_slice(&(value as u64).to_le_bytes());
            }
            tensor[200..232].copy_from_slice(&sum(&vec![which; rows * columns]));
        }
        let end = pack.len().next_multiple_of(ALIGNED);
        pack.resize(end, 0);
        pack[48..56].copy_from_slice(&(end as u64).to_le_bytes());
        let path = std::env::temp_dir().join(format!("scales-{}.ds41", std::process::id()));
        let file = File::create_new(&path).unwrap();
        file.write_all_at(&pack, 0).unwrap();
        let opened = ExpertFile::open(&path, 1, 2);
        std::fs::remove_file(path).unwrap();
        let mut reader = opened.unwrap();
        let scales = reader.scales(0, 1).unwrap();
        let starts = scales.starts.unwrap();
        for (i, which) in [1, 3, 2].into_iter().enumerate() {
            let (count, size) = if which == 2 { (5120, 7) } else { (1152, 22) };
            assert_eq!(starts[i].len(), count);
            assert_eq!(scales.bytes[i].len(), count * size);
            for (row, &at) in starts[i].iter().enumerate() {
                assert_eq!(at as usize, row * size);
                assert_eq!(scales.bytes[i][row * size + 1], which);
            }
        }
        file.write_all_at(&[7], (ALIGNED + 1) as u64).unwrap();
        assert!(reader.scales(0, 1).is_err());
    }

    #[test]
    fn a_table_is_read() {
        let entry = read(&front(|_| {})).unwrap();
        assert_eq!((entry.name.as_str(), entry.kind, entry.shape.as_slice()), ("x.weight", Kind::Bf16, &[3, 5][..]));
        assert_eq!((entry.start, entry.bytes, entry.sum), (256, 30, sum(b"x")));
    }

    #[test]
    fn what_makes_no_sense_is_refused() {
        let set = |at: usize, value: u64, bytes: usize| {
            front(move |front| front[at..at + bytes].copy_from_slice(&value.to_le_bytes()[..bytes]))
        };
        let wrong = [
            (0, 0, 1), (8, 2, 4), (12, 4, 4), (24, 1 << 40, 8), (32, 100, 8), (32, 65537, 8), (40, 0, 8),
            (40, 65537, 8), (48, 0, 8), (48, u64::MAX, 8), (240, 6, 4), (248, 5, 4), (248, 1, 4), (256, 4, 8),
            (256, u64::MAX / 2, 8), (288, 65535, 8), (288, 131072 - 20, 8), (296, 28, 8), (304, 28, 8),
        ];
        for (at, value, bytes) in wrong {
            assert!(read(&set(at, value, bytes)).is_err(), "{value} at {at}");
        }
    }

    #[test]
    fn coded_rows_are_decoded() {
        // Ten columns: a row as it is, one with a bit for each scale, and one with two.
        let mut coded = vec![0, 9, 8, 7, 6, 5, 4, 3, 2, 1, 255];
        coded.extend([1, 100, 0b1000_0001, 0b10]);
        coded.extend([2, 200, 0b1110_0100, 0, 0b0011]);
        let scales = rows(&coded, 3, 10).unwrap();
        assert_eq!(scales[..10], [9, 8, 7, 6, 5, 4, 3, 2, 1, 255]);
        assert_eq!(scales[10..20], [101, 100, 100, 100, 100, 100, 100, 101, 100, 101]);
        assert_eq!(scales[20..], [200, 201, 202, 203, 200, 200, 200, 200, 203, 200]);
        assert_eq!(row_starts(&coded, 3, 10).unwrap(), [0, 11, 15]);
        assert!(rows(&coded, 2, 10).is_err() && rows(&coded, 4, 10).is_err() && row_starts(&coded, 3, 11).is_err());
        assert!(rows(&coded[..19], 3, 10).is_err());
        assert!(rows(&[3, 0, 0, 0, 0], 1, 10).is_err());
        assert!(rows(&[1, 255, 1, 0], 1, 10).is_err(), "255 and one more");
        assert_eq!(rows(&[], 0, 10).unwrap(), []);
    }

    #[test]
    fn a_tensor_may_lie_in_several_windows() {
        let bytes: Vec<u8> = (0..100u8).collect();
        let entry = |name: &str, start: usize, bytes_: &[u8], kind, shape: &[usize], sum| Entry {
            name: name.into(), kind, shape: shape.into(), start, bytes: bytes_.len(), sum,
        };
        let entries = [
            entry("a", 0, &bytes[..10], Kind::Fp8, &[10], sum(&bytes[..10])),
            entry("b", 12, &bytes[12..75], Kind::Fp8, &[63], sum(&bytes[12..75])),
            entry("none", 80, &[], Kind::Fp8, &[0], sum(&[])),
            entry("c", 80, &bytes[80..100], Kind::Fp8, &[20], sum(&bytes[80..100])),
        ];
        let run = |entries: &[Entry]| -> Result<()> {
            let (mut open, mut next) = (Vec::new(), 0);
            for (i, window) in bytes.chunks(25).enumerate() {
                let end = next + entries[next..].partition_point(|entry| entry.start < i * 25 + window.len());
                open = check_window(window, i * 25, &entries[next..end], open, 3)?;
                next = end;
            }
            assert!(open.is_empty() && next == entries.len());
            Ok(())
        };
        run(&entries).unwrap();
        for wrong in 0..entries.len() {
            let mut entries = entries.clone();
            entries[wrong].sum[31] ^= 1;
            let error = run(&entries).unwrap_err().0;
            assert_eq!(error, format!("the checksum of `{}` is wrong", entries[wrong].name));
        }
    }
}
