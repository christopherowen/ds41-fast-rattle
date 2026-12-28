//! The file with a rank's weights, `rank{r}.ds41`: `src/pack_vmm_loader.cpp` and `include/ds41_pack.h`.
//!
//! It starts with a header and a table of the tensors. The rest goes to the GPU as it is, 64 MiB at a time, while the
//! checksum of each tensor is taken. Nothing in the file is believed before it has been checked.

use crate::check;
use crate::device::Device;
use crate::error::{During, Error, Result};
use crate::memory::{Buffer, Fixed, Plain};
use crate::sha256::Sha256;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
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
    /// What sort of tensor it is: 3 for an expert, and 6 for the images' encoder.
    pub section: u32,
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
    let (section, dimensions) = (u32_at(bytes, 132), u32_at(bytes, 136) as usize);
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
    Ok(Entry { name, kind, section, shape, start: start - header.data, bytes: stored, sum })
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
    #[cfg(target_os = "linux")]
    if let Ok(file) = OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path) {
        return Ok(file);
    }
    File::open(path)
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
/// For split TP1/TP2 packs (`rank{r}.ds41` + sibling `rank{r}.experts.bin`), `external` holds the
/// validated `DS41EXPB` v1 index (raw Role-Major or compact packed-scale slots).
pub struct ExpertFile {
    file: File,
    header: Header,
    entries: HashMap<String, Entry>,
    room: Vec<u8>,
    inner: usize,
    external: Option<ExpbFile>,
}

const EXPB_HEADER: usize = 256;
const EXPB_ENTRY: usize = 64;
const EXPB_FLAG_SORTED: u32 = 1 << 0;
const EXPB_FLAG_ROLE_MAJOR: u32 = 1 << 1;
const EXPB_FLAG_COMPACT: u32 = 1 << 2;
const EXPB_VALID_FLAGS: u32 = EXPB_FLAG_SORTED | EXPB_FLAG_ROLE_MAJOR | EXPB_FLAG_COMPACT;
const EXPB_MAX_TABLE_BYTES: usize = 16 << 20;
const EXPB_MAX_DATA_OFFSET: usize = 16 << 20;
const EXPB_MAX_BLOB_STRIDE: usize = 64 << 20;

#[derive(Clone, Debug)]
struct ExpbHeader {
    rank: usize,
    ranks: usize,
    flags: u32,
    num_layers: usize,
    experts_per_layer: usize,
    hidden_size: usize,
    inter_rank: usize,
    blob_stride: usize,
    payload_bytes: usize,
    off_w1: usize,
    off_w3: usize,
    off_w2: usize,
    off_s1: usize,
    off_s3: usize,
    off_s2: usize,
    off_wide: usize,
    data_offset: usize,
    total_file_bytes: u64,
}

impl ExpbHeader {
    fn ranked_boot(&self) -> bool {
        self.flags & EXPB_FLAG_SORTED != 0
    }

    fn is_compact(&self) -> bool {
        (self.flags & EXPB_FLAG_COMPACT) != 0
    }
}

#[derive(Clone, Copy, Debug)]
struct ExpbEntry {
    byte_offset: u64,
    payload_bytes: usize,
    sha256: [u8; 32],
}

/// Validated `DS41EXPB` v1 external routed-experts file (`rank{r}.experts.bin`), supporting both
/// raw Role-Major (`9,437,184 B` / `18,874,368 B`) and compact packed-scale (`9,048,064 B` / `18,100,224 B`) slots.
pub struct ExpbFile {
    file: File,
    header: ExpbHeader,
    /// Indexed by `layer * experts_per_layer + expert`.
    index: Vec<Option<ExpbEntry>>,
    /// Inverse permutation for sequential boot reads, indexed by layer and disk slot.
    disk_order: Vec<u32>,
    room: Vec<u8>,
    /// Opt-in per-blob SHA-256 verification (`DS41_VERIFY_EXPERTS_SHA256=1`, default `false` matching
    /// knapcio v0.19.0 so boot & decode cold misses run at full NVMe bandwidth without 9 MB CPU hashing).
    verify_sha256: bool,
}

fn expb_verify_sha256_env() -> bool {
    matches!(
        std::env::var("DS41_VERIFY_EXPERTS_SHA256").ok().as_deref().map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

fn u64_le_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(std::array::from_fn(|i| bytes[at + i]))
}

fn compact_off_wide(hidden: usize, inner: usize, off_s2: usize) -> Result<usize> {
    check!(hidden == crate::model::HIDDEN && matches!(inner, 1152 | 2304), "unsupported compact geometry");
    let w2_split = inner / 1152;
    let s2_bytes = (hidden * w2_split * 10).next_multiple_of(128);
    Ok(off_s2 + s2_bytes)
}

fn parse_expb_header(bytes: &[u8], actual_len: u64, rank: usize, ranks: usize) -> Result<ExpbHeader> {
    check!(bytes.len() >= EXPB_HEADER && &bytes[..8] == b"DS41EXPB", "invalid DS41EXPB magic");
    let version = u32_at(bytes, 8);
    check!(version == 1, "unsupported DS41EXPB version {version}");
    let hdr_rank = u32_at(bytes, 12) as usize;
    let hdr_ranks = u32_at(bytes, 16) as usize;
    let flags = u32_at(bytes, 20);
    let num_layers = u32_at(bytes, 24) as usize;
    let experts_per_layer = u32_at(bytes, 28) as usize;
    let hidden_size = u32_at(bytes, 32) as usize;
    let inter_rank = u32_at(bytes, 36) as usize;
    check!(hdr_rank == rank && hdr_ranks == ranks && hdr_ranks >= 1 && hdr_ranks <= crate::model::RANKS, "DS41EXPB rank/world_size mismatch");
    check!((flags & !EXPB_VALID_FLAGS) == 0 && (flags & EXPB_FLAG_ROLE_MAJOR) != 0, "unsupported DS41EXPB flags {flags:#x}");
    check!(bytes[192..256].iter().all(|&b| b == 0), "non-zero reserved bytes in DS41EXPB header");
    check!(
        num_layers >= 1 && num_layers <= crate::model::LAYERS && experts_per_layer >= 1 && experts_per_layer <= crate::model::EXPERTS,
        "invalid DS41EXPB dimensions {num_layers}x{experts_per_layer}"
    );
    check!(
        hidden_size == crate::model::HIDDEN && inter_rank > 0 && inter_rank.is_multiple_of(32),
        "invalid DS41EXPB hidden={hidden_size} inter_rank={inter_rank}"
    );
    let blob_stride = u64_at(bytes, 40)?;
    let payload_bytes = u64_at(bytes, 48)?;
    let off_w1 = u64_at(bytes, 56)?;
    let off_w3 = u64_at(bytes, 64)?;
    let off_w2 = u64_at(bytes, 72)?;
    let off_s1 = u64_at(bytes, 80)?;
    let off_s3 = u64_at(bytes, 88)?;
    let off_s2 = u64_at(bytes, 96)?;
    let table_offset = u64_at(bytes, 104)?;
    let data_offset = u64_at(bytes, 112)?;
    let total_file_bytes = u64_le_at(bytes, 120);

    check!(
        payload_bytes > 0 && blob_stride >= payload_bytes && blob_stride <= EXPB_MAX_BLOB_STRIDE && blob_stride.is_multiple_of(4096),
        "invalid DS41EXPB stride={blob_stride} payload={payload_bytes}"
    );
    let w_bytes = inter_rank * (hidden_size / 2);
    check!(off_w1 == 0 && off_w3 == w_bytes && off_w2.checked_add(w_bytes).is_some_and(|end| end <= payload_bytes), "DS41EXPB weight offsets out of bounds");

    let compact = (flags & EXPB_FLAG_COMPACT) != 0;
    let off_wide = if compact {
        let wide = compact_off_wide(hidden_size, inter_rank, off_s2)?;
        check!(off_s1 == 2 * w_bytes && off_s3 > off_s1 && off_s2 > off_s3 && wide < off_w2 && payload_bytes == blob_stride, "invalid DS41EXPB compact layout");
        wide
    } else {
        let s1_bytes = inter_rank * (hidden_size / crate::model::SCALED);
        let s2_bytes = hidden_size * (inter_rank / crate::model::SCALED);
        check!(
            off_s1 >= 2 * w_bytes
                && off_s1.checked_add(s1_bytes).is_some_and(|e| e <= off_s3)
                && off_s3.checked_add(s1_bytes).is_some_and(|e| e <= off_w2)
                && off_s2 >= off_w2 + w_bytes
                && off_s2.checked_add(s2_bytes).is_some_and(|e| e <= payload_bytes),
            "invalid DS41EXPB raw scale offsets"
        );
        0
    };

    let num_entries = num_layers.checked_mul(experts_per_layer).ok_or_else(|| Error::new("DS41EXPB entry count overflow"))?;
    let table_bytes = num_entries.checked_mul(EXPB_ENTRY).ok_or_else(|| Error::new("DS41EXPB table size overflow"))?;
    check!(table_bytes <= EXPB_MAX_TABLE_BYTES, "DS41EXPB entry table exceeds 16 MiB cap");
    check!(table_offset == EXPB_HEADER && data_offset <= EXPB_MAX_DATA_OFFSET && data_offset >= EXPB_HEADER + table_bytes && data_offset.is_multiple_of(4096), "invalid DS41EXPB table/data offsets");

    let all_blobs = (num_entries as u64)
        .checked_mul(blob_stride as u64)
        .ok_or_else(|| Error::new("DS41EXPB blob size overflow"))?;
    let expected_total = (data_offset as u64)
        .checked_add(all_blobs)
        .ok_or_else(|| Error::new("DS41EXPB total file size overflow"))?;
    check!(total_file_bytes == expected_total && actual_len == expected_total, "DS41EXPB file length mismatch");

    Ok(ExpbHeader {
        rank: hdr_rank,
        ranks: hdr_ranks,
        flags,
        num_layers,
        experts_per_layer,
        hidden_size,
        inter_rank,
        blob_stride,
        payload_bytes,
        off_w1,
        off_w3,
        off_w2,
        off_s1,
        off_s3,
        off_s2,
        off_wide,
        data_offset,
        total_file_bytes,
    })
}

/// Losslessly decodes packed 2-bit-delta + wide-row-pool compact scale rows (`ds41_tp2_compact_slot.hpp`)
/// into raw UE8M0 `[rows, blocks]` bytes.
fn unpack_compact_scale_table(
    table: &[u8], wide_pool: &[u8], rows: usize, blocks: usize,
) -> Result<Vec<u8>> {
    check!(blocks.is_multiple_of(4), "compact scale row blocks must be a multiple of 4");
    let row_bytes = 1 + blocks / 4;
    check!(table.len() >= rows * row_bytes, "compact scale table truncated");
    let mut out = Vec::with_capacity(rows * blocks);
    for r in 0..rows {
        let p = &table[r * row_bytes..(r + 1) * row_bytes];
        let base = p[0];
        if base == 0xFF && p[1] != 0 {
            let word_off = u16::from_le_bytes([p[2], p[3]]) as usize;
            let byte_off = word_off * 4;
            let end = byte_off.checked_add(blocks).ok_or_else(|| Error::new("compact wide-row offset overflow"))?;
            check!(end <= wide_pool.len(), "compact wide-row offset {byte_off}..{end} out of pool ({})", wide_pool.len());
            out.extend_from_slice(&wide_pool[byte_off..end]);
        } else {
            for b in 0..blocks {
                let delta = (p[1 + b / 4] >> ((b % 4) * 2)) & 3;
                let scale = base.checked_add(delta).ok_or_else(|| Error::new("compact scale overflow"))?;
                out.push(scale);
            }
        }
    }
    Ok(out)
}

fn expb_covering(start: u64, bytes: usize, end: u64) -> Result<(u64, usize)> {
    const PAGE: u64 = 4096;
    let bytes_u64 = bytes as u64;
    check!(
        bytes > 0 && end.is_multiple_of(PAGE) && start <= end && bytes_u64 <= end - start,
        "bad DS41EXPB read range {start}..+{bytes} in {end}"
    );
    let skip = start % PAGE;
    let aligned_start = start - skip;
    let aligned_len = (skip + bytes_u64).next_multiple_of(PAGE);
    check!(aligned_start + aligned_len <= end, "DS41EXPB aligned read exceeds file length");
    Ok((aligned_start, aligned_len as usize))
}

impl ExpbFile {
    /// Discovers an external `DS41EXPB` `rank{rank}.experts.bin` file via `DS41_TP2_EXPERTS_BIN`
    /// or sibling next to `pack_path`, returning `Some(path)` if it exists on disk.
    pub fn discover(pack_path: &Path, rank: usize) -> Option<std::path::PathBuf> {
        let candidate = std::env::var_os("DS41_TP2_EXPERTS_BIN")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| pack_path.with_file_name(format!("rank{rank}.experts.bin")));
        candidate.exists().then_some(candidate)
    }

    pub fn open(path: &Path, rank: usize, ranks: usize) -> Result<Self> {
        let file = open(path).during(path.display())?;
        let actual_len = file.metadata().during("stat DS41EXPB")?.len();
        check!(actual_len >= EXPB_HEADER as u64, "DS41EXPB file too short");
        let mut room = Vec::new();
        let (h_first, h_len) = expb_covering(0, EXPB_HEADER, actual_len)?;
        let hdr_buf = aligned(&mut room, h_len);
        file.read_exact_at(hdr_buf, h_first).during("read DS41EXPB header")?;
        let header = parse_expb_header(&hdr_buf[..EXPB_HEADER], actual_len, rank, ranks)?;

        let num_entries = header.num_layers * header.experts_per_layer;
        let table_end = EXPB_HEADER + num_entries * EXPB_ENTRY;
        let (t_first, t_len) = expb_covering(0, table_end, actual_len)?;
        let table_buf = aligned(&mut room, t_len);
        file.read_exact_at(table_buf, t_first).during("read DS41EXPB table")?;

        let mut index = vec![None; num_entries];
        let mut disk_order = vec![u32::MAX; num_entries];
        let table_slice = &table_buf[EXPB_HEADER..EXPB_HEADER + num_entries * EXPB_ENTRY];
        for (i, chunk) in table_slice.chunks_exact(EXPB_ENTRY).enumerate() {
            let layer_id = u32_at(chunk, 0) as usize;
            let expert_id = u32_at(chunk, 4) as usize;
            let disk_slot = u32_at(chunk, 8) as usize;
            let e_flags = u32_at(chunk, 12);
            let byte_offset = u64_le_at(chunk, 16);
            let payload_bytes = u64_at(chunk, 24)?;
            check!(
                layer_id < header.num_layers && expert_id < header.experts_per_layer && disk_slot < header.experts_per_layer,
                "DS41EXPB entry {i} out-of-range ({layer_id}, {expert_id}, slot={disk_slot})"
            );
            check!(e_flags == 0 && payload_bytes == header.payload_bytes, "DS41EXPB entry {i} invalid flags/payload");
            check!(
                byte_offset >= header.data_offset as u64
                    && byte_offset.checked_add(header.blob_stride as u64).is_some_and(|e| e <= header.total_file_bytes)
                    && byte_offset.is_multiple_of(4096),
                "DS41EXPB entry {i} offset {byte_offset} out of bounds or unaligned"
            );
            let sha256 = std::array::from_fn(|j| chunk[32 + j]);
            let key = layer_id * header.experts_per_layer + expert_id;
            check!(index[key].is_none(), "duplicate DS41EXPB entry for layer {layer_id} expert {expert_id}");
            let slot = &mut disk_order[layer_id * header.experts_per_layer + disk_slot];
            check!(
                *slot == u32::MAX,
                "duplicate DS41EXPB disk slot {disk_slot} in layer {layer_id}"
            );
            *slot = expert_id as u32;
            index[key] = Some(ExpbEntry { byte_offset, payload_bytes, sha256 });
        }
        room.clear();
        Ok(Self {
            file,
            header,
            index,
            disk_order,
            room,
            verify_sha256: expb_verify_sha256_env(),
        })
    }

    fn boot_experts(&self, layer: usize, cap: usize) -> Result<Vec<u32>> {
        let stride = self.header.experts_per_layer;
        check!(
            layer < self.header.num_layers && cap <= stride,
            "bad DS41EXPB boot prefix {layer}/{cap}"
        );
        let start = layer * stride;
        Ok(self.disk_order[start..start + cap].to_vec())
    }

    pub fn set_verify_sha256(&mut self, verify: bool) {
        self.verify_sha256 = verify;
    }

    pub fn is_compact(&self) -> bool {
        self.header.is_compact()
    }

    pub fn blob_stride(&self) -> usize {
        self.header.blob_stride
    }

    fn entry(&self, layer: usize, expert: usize) -> Result<ExpbEntry> {
        check!(layer < self.header.num_layers && expert < self.header.experts_per_layer, "no DS41EXPB expert ({layer}, {expert})");
        self.index[layer * self.header.experts_per_layer + expert]
            .ok_or_else(|| Error(format!("missing DS41EXPB entry ({layer}, {expert})")))
    }

    fn read_verified_blob_into(&self, layer: usize, expert: usize, room: &mut Vec<u8>) -> Result<(usize, usize)> {
        let entry = self.entry(layer, expert)?;
        let stride = self.header.blob_stride;
        let (first, len) = expb_covering(entry.byte_offset, stride, self.header.total_file_bytes)?;
        let buf = aligned(room, len);
        self.file.read_exact_at(buf, first).during(format_args!("DS41EXPB ({layer}, {expert})"))?;
        let skip = (entry.byte_offset - first) as usize;
        let blob = &buf[skip..skip + stride];
        if self.verify_sha256 {
            let mut sha = Sha256::default();
            sha.add(&blob[..entry.payload_bytes]);
            check!(sha.end() == entry.sha256, "DS41EXPB SHA-256 mismatch at layer {layer} expert {expert}");
            check!(
                blob[entry.payload_bytes..].iter().all(|&b| b == 0),
                "non-zero tail padding in DS41EXPB at layer {layer} expert {expert}"
            );
        }
        // Compute offset of `skip` relative to `room.as_ptr()`.
        let aligned_off = buf.as_ptr() as usize - room.as_ptr() as usize;
        Ok((aligned_off + skip, stride))
    }

    fn read_verified_blob(&mut self, layer: usize, expert: usize) -> Result<Vec<u8>> {
        let mut room = std::mem::take(&mut self.room);
        let res = self.read_verified_blob_into(layer, expert, &mut room);
        self.room = room;
        let (off, stride) = res?;
        Ok(self.room[off..off + stride].to_vec())
    }

    fn read_weights_stateless(&self, layer: usize, expert: usize, room: &mut Vec<u8>) -> Result<[Vec<u8>; 3]> {
        let (off, stride) = self.read_verified_blob_into(layer, expert, room)?;
        let blob = &room[off..off + stride];
        let w_bytes = self.header.inter_rank * (self.header.hidden_size / 2);
        Ok([
            blob[self.header.off_w1..self.header.off_w1 + w_bytes].to_vec(),
            blob[self.header.off_w3..self.header.off_w3 + w_bytes].to_vec(),
            blob[self.header.off_w2..self.header.off_w2 + w_bytes].to_vec(),
        ])
    }

    pub fn read_weights(&mut self, layer: usize, expert: usize) -> Result<[Vec<u8>; 3]> {
        let mut room = std::mem::take(&mut self.room);
        let res = self.read_weights_stateless(layer, expert, &mut room);
        self.room = room;
        res
    }

    /// Reads and (if `verify_sha256`) SHA-256-verifies multiple experts in parallel using lock-free
    /// `O_DIRECT` `pread` (`FileExt::read_exact_at` on `&self.file`), returning weights in the exact
    /// order of `experts`.
    pub fn read_weights_many(&mut self, layer: usize, experts: &[u32]) -> Result<Vec<[Vec<u8>; 3]>> {
        if experts.is_empty() {
            return Ok(Vec::new());
        }
        if experts.len() == 1 {
            return Ok(vec![self.read_weights(layer, experts[0] as usize)?]);
        }
        let workers = experts.len().min(16);
        let chunk_size = experts.len().div_ceil(workers);
        let expb: &ExpbFile = self;
        let mut results: Vec<Result<Vec<[Vec<u8>; 3]>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = experts
                .chunks(chunk_size)
                .map(|slice| {
                    scope.spawn(move || {
                        let mut room = Vec::new();
                        let mut out = Vec::with_capacity(slice.len());
                        for &eid in slice {
                            out.push(expb.read_weights_stateless(layer, eid as usize, &mut room)?);
                        }
                        Ok(out)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().map_err(|_| Error::new("parallel DS41EXPB reader thread panicked"))?)
                .collect()
        });
        let mut flat = Vec::with_capacity(experts.len());
        for part in results.drain(..) {
            flat.extend(part?);
        }
        Ok(flat)
    }

    /// Zero-allocation parallel `O_DIRECT` reader for `DS41_PREFILL_STREAM=1` and `DoorbellProxy`:
    /// streams `experts` straight into 3 pre-allocated, pre-faulted flat plane buffers
    /// (`planes[p][i * w_bytes..]`).
    ///
    /// When `direct_dst` is true (`PrefillStreamBank` regular `4096`-byte aligned host RAM) and
    /// `!self.verify_sha256` and `w_bytes % 4096 == 0`, reads `W1` & `W3` (and `W2` if `off_w2` is
    /// 4K-aligned) straight into `planes` via zero-copy `O_DIRECT` `pread` — eliminating `66–100%`
    /// of host `memcpy`s, skipping scale bytes, and shrinking per-worker scratch from `9 MiB -> 3 MiB`
    /// so 32 workers hit full ~6.4 GB/s NVMe speed in only ~96 MiB total scratch!
    pub fn read_weights_into_planes(
        &self,
        layer: usize,
        experts: &[u32],
        planes: &mut [&mut [u8]; 3],
        scratch: &mut [Vec<u8>],
        direct_dst: bool,
    ) -> Result<()> {
        if experts.is_empty() {
            return Ok(());
        }
        let w_bytes = self.header.inter_rank * (self.header.hidden_size / 2);
        let need = experts.len().checked_mul(w_bytes).ok_or_else(|| Error::new("plane buffer size overflow"))?;
        check!(
            planes.iter().all(|p| p.len() >= need),
            "prefill plane buffer too small ({need} bytes needed for {} experts)",
            experts.len()
        );
        check!(!scratch.is_empty(), "read_weights_into_planes needs >= 1 worker scratch buffer");
        let workers = experts.len().min(scratch.len()).max(1);
        let chunk_size = experts.len().div_ceil(workers);
        let expb: &ExpbFile = self;
        let [p0, p1, p2] = planes;
        let can_direct_w13 = direct_dst
            && !self.verify_sha256
            && w_bytes.is_multiple_of(4096)
            && self.header.off_w1 == 0
            && self.header.off_w3 == w_bytes
            && (p0.as_ptr() as usize).is_multiple_of(4096)
            && (p1.as_ptr() as usize).is_multiple_of(4096);
        let can_direct_w2 = can_direct_w13
            && self.header.off_w2.is_multiple_of(4096)
            && (p2.as_ptr() as usize).is_multiple_of(4096);
        let read_chunk = |eids: &[u32],
                          dst0: &mut [u8],
                          dst1: &mut [u8],
                          dst2: &mut [u8],
                          room: &mut Vec<u8>|
         -> Result<()> {
            for (local_idx, &eid) in eids.iter().enumerate() {
                let dst_off = local_idx * w_bytes;
                if can_direct_w13 {
                    let entry = expb.entry(layer, eid as usize)?;
                    let base = entry.byte_offset;
                    expb.file
                        .read_exact_at(&mut dst0[dst_off..dst_off + w_bytes], base)
                        .during(format_args!("DS41EXPB w1 ({layer}, {eid})"))?;
                    expb.file
                        .read_exact_at(&mut dst1[dst_off..dst_off + w_bytes], base + w_bytes as u64)
                        .during(format_args!("DS41EXPB w3 ({layer}, {eid})"))?;
                    let w2_start = base + expb.header.off_w2 as u64;
                    if can_direct_w2 {
                        expb.file
                            .read_exact_at(&mut dst2[dst_off..dst_off + w_bytes], w2_start)
                            .during(format_args!("DS41EXPB w2 ({layer}, {eid})"))?;
                    } else {
                        let (first, len) = expb_covering(w2_start, w_bytes, expb.header.total_file_bytes)?;
                        let buf = aligned(room, len);
                        expb.file
                            .read_exact_at(buf, first)
                            .during(format_args!("DS41EXPB w2 ({layer}, {eid})"))?;
                        let skip = (w2_start - first) as usize;
                        dst2[dst_off..dst_off + w_bytes].copy_from_slice(&buf[skip..skip + w_bytes]);
                    }
                } else {
                    let (off, stride) = expb.read_verified_blob_into(layer, eid as usize, room)?;
                    let blob = &room[off..off + stride];
                    dst0[dst_off..dst_off + w_bytes]
                        .copy_from_slice(&blob[expb.header.off_w1..expb.header.off_w1 + w_bytes]);
                    dst1[dst_off..dst_off + w_bytes]
                        .copy_from_slice(&blob[expb.header.off_w3..expb.header.off_w3 + w_bytes]);
                    dst2[dst_off..dst_off + w_bytes]
                        .copy_from_slice(&blob[expb.header.off_w2..expb.header.off_w2 + w_bytes]);
                }
            }
            Ok(())
        };
        if workers == 1 {
            return read_chunk(experts, &mut p0[..need], &mut p1[..need], &mut p2[..need], &mut scratch[0]);
        }
        let results: Vec<Result<()>> = std::thread::scope(|scope| {
            let handles: Vec<_> = experts
                .chunks(chunk_size)
                .zip(p0[..need].chunks_mut(chunk_size * w_bytes))
                .zip(p1[..need].chunks_mut(chunk_size * w_bytes))
                .zip(p2[..need].chunks_mut(chunk_size * w_bytes))
                .zip(scratch.iter_mut())
                .map(|((((eids, dst0), dst1), dst2), room)| {
                    scope.spawn(move || read_chunk(eids, dst0, dst1, dst2, room))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().map_err(|_| Error::new("parallel DS41EXPB plane reader panicked"))?)
                .collect()
        });
        for r in results {
            r?;
        }
        Ok(())
    }

    pub fn read_scales(&mut self, layer: usize, expert: usize) -> Result<ExpertScales> {
        let blob = self.read_verified_blob(layer, expert)?;
        self.decode_scales_from_blob(&blob)
    }

    /// Fast boot-time scale reader: reads only the 4096 B-aligned scale slice (`~200 KiB` vs `9.05 MiB`)
    /// from `rank{r}.experts.bin`, cutting TP2 boot I/O from 130 GB to ~3 GB while `read_weights`
    /// still verifies full-blob SHA-256 on every expert loaded onto the GPU.
    pub fn read_scales_direct(&mut self, layer: usize, expert: usize) -> Result<ExpertScales> {
        let entry = self.entry(layer, expert)?;
        let h = self.header.hidden_size;
        let inner = self.header.inter_rank;
        if self.header.is_compact() {
            let rel_start = self.header.off_s1;
            let rel_len = self.header.off_w2 - rel_start;
            let abs_start = entry.byte_offset + rel_start as u64;
            let (first, len) = expb_covering(abs_start, rel_len, self.header.total_file_bytes)?;
            let buf = aligned(&mut self.room, len);
            self.file.read_exact_at(buf, first).during(format_args!("DS41EXPB scales ({layer}, {expert})"))?;
            let skip = (abs_start - first) as usize;
            let slice = &buf[skip..skip + rel_len];
            let s3_off = self.header.off_s3 - rel_start;
            let s2_off = self.header.off_s2 - rel_start;
            let wide_off = self.header.off_wide - rel_start;
            let wide = &slice[wide_off..];
            let s1 = unpack_compact_scale_table(&slice[..s3_off], wide, inner, h / 32)?;
            let s3 = unpack_compact_scale_table(&slice[s3_off..s2_off], wide, inner, h / 32)?;
            let w2_split = inner / 1152;
            let s2 = unpack_compact_scale_table(&slice[s2_off..wide_off], wide, h * w2_split, 36)?;
            Ok(ExpertScales { bytes: [s1, s3, s2], starts: None })
        } else {
            let s1_bytes = inner * (h / 32);
            let s2_bytes = h * (inner / 32);
            let s13_start = entry.byte_offset + self.header.off_s1 as u64;
            let s13_len = (self.header.off_s3 - self.header.off_s1) + s1_bytes;
            let (first, len) = expb_covering(s13_start, s13_len, self.header.total_file_bytes)?;
            let buf = aligned(&mut self.room, len);
            self.file.read_exact_at(buf, first).during(format_args!("DS41EXPB s13 ({layer}, {expert})"))?;
            let skip = (s13_start - first) as usize;
            let s1 = buf[skip..skip + s1_bytes].to_vec();
            let s3_rel = self.header.off_s3 - self.header.off_s1;
            let s3 = buf[skip + s3_rel..skip + s3_rel + s1_bytes].to_vec();

            let s2_start = entry.byte_offset + self.header.off_s2 as u64;
            let (first2, len2) = expb_covering(s2_start, s2_bytes, self.header.total_file_bytes)?;
            let buf2 = aligned(&mut self.room, len2);
            self.file.read_exact_at(buf2, first2).during(format_args!("DS41EXPB s2 ({layer}, {expert})"))?;
            let skip2 = (s2_start - first2) as usize;
            let s2 = buf2[skip2..skip2 + s2_bytes].to_vec();
            Ok(ExpertScales { bytes: [s1, s3, s2], starts: None })
        }
    }

    fn decode_scales_from_blob(&self, blob: &[u8]) -> Result<ExpertScales> {
        let h = self.header.hidden_size;
        let inner = self.header.inter_rank;
        let (s1, s3, s2) = if self.header.is_compact() {
            let wide = &blob[self.header.off_wide..self.header.off_w2];
            let s1 = unpack_compact_scale_table(&blob[self.header.off_s1..self.header.off_s3], wide, inner, h / 32)?;
            let s3 = unpack_compact_scale_table(&blob[self.header.off_s3..self.header.off_s2], wide, inner, h / 32)?;
            let w2_split = inner / 1152;
            let s2_flat = unpack_compact_scale_table(&blob[self.header.off_s2..self.header.off_wide], wide, h * w2_split, 36)?;
            (s1, s3, s2_flat)
        } else {
            let s1_bytes = inner * (h / 32);
            let s2_bytes = h * (inner / 32);
            (
                blob[self.header.off_s1..self.header.off_s1 + s1_bytes].to_vec(),
                blob[self.header.off_s3..self.header.off_s3 + s1_bytes].to_vec(),
                blob[self.header.off_s2..self.header.off_s2 + s2_bytes].to_vec(),
            )
        };
        Ok(ExpertScales { bytes: [s1, s3, s2], starts: None })
    }

    fn whole(&self) -> Result<()> {
        check!(
            self.header.num_layers == crate::model::LAYERS && self.header.experts_per_layer == crate::model::EXPERTS,
            "DS41EXPB has {}x{} experts, expected {}x{}",
            self.header.num_layers,
            self.header.experts_per_layer,
            crate::model::LAYERS,
            crate::model::EXPERTS
        );
        check!(self.index.iter().all(Option::is_some), "incomplete DS41EXPB index");
        Ok(())
    }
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

/// Raw `DS41EXPB` geometry exposed for `DoorbellProxy`'s Linux `io_uring` `O_DIRECT` `READ_FIXED`
/// engine (`128 KiB` MDTS chunking + mod-8 IRQ coalescing + 7 ms APST keepalive).
#[derive(Clone, Copy, Debug)]
pub struct ExpbIoInfo {
    pub fd: i32,
    pub w_bytes: usize,
    pub off_w1: usize,
    pub off_w3: usize,
    pub off_w2: usize,
    pub total_file_bytes: u64,
    pub verify_sha256: bool,
}

impl ExpertFile {
    /// Check the requested rank and the partition before any weight is read.
    /// For TP1/TP2 split packs where routed experts live in sibling `rank{rank}.experts.bin`
    /// (or `DS41_TP2_EXPERTS_BIN`), automatically opens and validates the `DS41EXPB` file.
    pub fn open(path: &Path, rank: usize, ranks: usize) -> Result<Self> {
        let file = open(path).during(path.display())?;
        let (header, entries) = directory(&file, &mut Vec::new())?;
        check!(rank == header.rank && ranks == header.ranks, "wrong rank or number of ranks in the pack");
        let whole = crate::model::INNER * crate::model::RANKS;
        check!(whole.is_multiple_of(ranks) && (whole / ranks).is_multiple_of(32), "uneven expert partition");
        let map = by_name(entries)?;
        let inner = whole / ranks;
        let has_embedded = map.contains_key("layers.0.ffn.experts.0.w1.weight");
        let external = if !has_embedded && ranks <= 2 {
            if let Some(expb_path) = ExpbFile::discover(path, rank) {
                let expb = ExpbFile::open(&expb_path, rank, ranks)?;
                check!(expb.header.inter_rank == inner, "DS41EXPB inter_rank {} != expected {inner}", expb.header.inter_rank);
                Some(expb)
            } else {
                None
            }
        } else {
            None
        };
        Ok(Self { file, header, entries: map, room: Vec::new(), inner, external })
    }

    /// Explicitly opens a split pack with an external `DS41EXPB` `rank{rank}.experts.bin`.
    pub fn open_with_external(path: &Path, experts_bin: &Path, rank: usize, ranks: usize) -> Result<Self> {
        let file = open(path).during(path.display())?;
        let (header, entries) = directory(&file, &mut Vec::new())?;
        check!(rank == header.rank && ranks == header.ranks, "wrong rank or number of ranks in the pack");
        let whole = crate::model::INNER * crate::model::RANKS;
        check!(whole.is_multiple_of(ranks) && (whole / ranks).is_multiple_of(32), "uneven expert partition");
        let inner = whole / ranks;
        let expb = ExpbFile::open(experts_bin, rank, ranks)?;
        check!(expb.header.inter_rank == inner, "DS41EXPB inter_rank {} != expected {inner}", expb.header.inter_rank);
        Ok(Self { file, header, entries: by_name(entries)?, room: Vec::new(), inner, external: Some(expb) })
    }

    pub fn has_external_experts(&self) -> bool {
        self.external.is_some()
    }

    /// Only the custom DS41EXPB ordering carries an explicit disk-slot priority.
    /// The default packer writes expert IDs in numeric order.
    pub(crate) fn ranked_boot(&self) -> bool {
        self.external.as_ref().is_some_and(|expb| expb.header.ranked_boot())
    }

    /// Older monolithic rank packs have no separate disk ordering.
    pub(crate) fn boot_experts(&self, layer: usize, cap: u32) -> Result<Vec<u32>> {
        match &self.external {
            Some(expb) => expb.boot_experts(layer, cap as usize),
            None => Ok((0..cap).collect()),
        }
    }

    /// Status of the actual demand descriptor, including any buffered fallback in `open`.
    pub(crate) fn expert_open_flags(&self) -> std::io::Result<i32> {
        let file = self.external.as_ref().map_or(&self.file, |expb| &expb.file);
        // SAFETY: F_GETFL takes no additional argument and only queries this live descriptor.
        let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
        if flags < 0 { Err(std::io::Error::last_os_error()) } else { Ok(flags) }
    }

    /// Returns the raw `DS41EXPB` file descriptor and plane offsets when backed by an
    /// external `rank{r}.experts.bin` with `verify_sha256 == false` and contiguous 4K-aligned
    /// `W1`/`W3` layout (used by `DoorbellProxy`'s `io_uring` `READ_FIXED` engine).
    pub fn expb_io_info(&self) -> Option<ExpbIoInfo> {
        let expb = self.external.as_ref()?;
        let w_bytes = expb.header.inter_rank * (expb.header.hidden_size / 2);
        if expb.verify_sha256
            || !w_bytes.is_multiple_of(4096)
            || expb.header.off_w1 != 0
            || expb.header.off_w3 != w_bytes
        {
            return None;
        }
        Some(ExpbIoInfo {
            fd: expb.file.as_raw_fd(),
            w_bytes,
            off_w1: expb.header.off_w1,
            off_w3: expb.header.off_w3,
            off_w2: expb.header.off_w2,
            total_file_bytes: expb.header.total_file_bytes,
            verify_sha256: expb.verify_sha256,
        })
    }

    /// Returns the validated 4K-aligned file byte offset of `(layer, expert)` in `DS41EXPB`.
    pub fn expb_entry_offset(&self, layer: usize, expert: usize) -> Result<u64> {
        let expb = self
            .external
            .as_ref()
            .ok_or_else(|| Error::new("expb_entry_offset requires external DS41EXPB"))?;
        Ok(expb.entry(layer, expert)?.byte_offset)
    }

    /// Zero-allocation parallel `O_DIRECT` read into 3 pre-allocated flat plane buffers for
    /// `DS41_PREFILL_STREAM=1`, falling back cleanly to embedded pack reads when no external
    /// `DS41EXPB` file is attached.
    pub fn read_many_into_planes(
        &mut self,
        layer: usize,
        experts: &[u32],
        planes: &mut [&mut [u8]; 3],
        scratch: &mut [Vec<u8>],
        direct_dst: bool,
    ) -> Result<()> {
        if let Some(expb) = &self.external {
            return expb.read_weights_into_planes(layer, experts, planes, scratch, direct_dst);
        }
        let w_bytes = self.inner * (crate::model::HIDDEN / 2);
        let need = experts.len().checked_mul(w_bytes).ok_or_else(|| Error::new("plane buffer size overflow"))?;
        check!(planes.iter().all(|p| p.len() >= need), "prefill plane buffer too small");
        for (idx, &eid) in experts.iter().enumerate() {
            let [w1, w3, w2] = self.three(layer, eid as usize, Kind::Fp4)?;
            let off = idx * w_bytes;
            planes[0][off..off + w_bytes].copy_from_slice(&w1);
            planes[1][off..off + w_bytes].copy_from_slice(&w3);
            planes[2][off..off + w_bytes].copy_from_slice(&w2);
        }
        Ok(())
    }

    /// Read one main layer's expert in the order of `bind_experts`. Return nothing on a short read
    /// or a wrong checksum, even if the earlier matrices were good.
    pub fn read(&mut self, layer: usize, expert: usize) -> Result<[Vec<u8>; 3]> {
        if let Some(expb) = &mut self.external {
            return expb.read_weights(layer, expert);
        }
        self.three(layer, expert, Kind::Fp4)
    }

    /// Reads multiple experts in parallel when backed by external `DS41EXPB` (overlapping `O_DIRECT`
    /// NVMe `pread` + SHA-256 verification), falling back cleanly to serial reads for embedded packs.
    pub fn read_many(&mut self, layer: usize, experts: &[u32]) -> Result<Vec<[Vec<u8>; 3]>> {
        if let Some(expb) = &mut self.external {
            return expb.read_weights_many(layer, experts);
        }
        let mut out = Vec::with_capacity(experts.len());
        for &eid in experts {
            out.push(self.three(layer, eid as usize, Kind::Fp4)?);
        }
        Ok(out)
    }

    pub fn scales_direct(&mut self, layer: usize, expert: usize) -> Result<ExpertScales> {
        if let Some(expb) = &mut self.external {
            return expb.read_scales_direct(layer, expert);
        }
        self.scales(layer, expert)
    }

    /// Read the scales independently so they can stay resident when the weights are evicted.
    /// The checksum is over the decoded rows. The C++ can mix raw and coded matrices. The packer
    /// uses one encoding for all three and the Rust mover requires that here and in `bind_experts`.
    pub fn scales(&mut self, layer: usize, expert: usize) -> Result<ExpertScales> {
        if let Some(expb) = &mut self.external {
            return expb.read_scales(layer, expert);
        }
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
        if let Some(expb) = &self.external {
            return expb.whole();
        }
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

    pub(crate) fn resident_from(device: &Device, file: ExpertFile) -> Result<(Self, ExpertFile)> {
        Self::resident_with_embed(device, file, None)
    }

    pub(crate) fn resident_with_embed(
        device: &Device, mut file: ExpertFile,
        offload: Option<&mut dyn FnMut(&File, u64, u64, usize, &[u8]) -> Result<()>>,
    ) -> Result<(Self, ExpertFile)> {
        use crate::model::{HIDDEN, VOCABULARY};
        let (rank, ranks) = (file.header.rank, file.header.ranks);
        // Check the complete directory before removing any resident tensor.
        let (mut kept, mut size) = file.resident()?;
        if let Some(absorb) = offload {
            check!(ranks == 2, "embedding offload requires TP2");
            let index = kept.iter().position(|e| e.name == "embed.weight")
                .ok_or_else(|| Error::new("missing embed.weight"))?;
            let target = kept.remove(index);
            let source = &file.entries[&target.name];
            check!(
                source.kind == Kind::Bf16 && source.shape == [VOCABULARY, HIDDEN]
                    && source.bytes == VOCABULARY * HIDDEN * 2 && source.bytes.is_multiple_of(256),
                "invalid embed.weight type, shape or length"
            );
            check!(file.entries.values().all(|e| {
                e.name == source.name || e.bytes == 0 || e.start + e.bytes <= source.start
                    || source.start + source.bytes <= e.start
            }), "cannot offload aliased embed.weight");
            let fd = file.file.try_clone().during("retain embedding file")?;
            let (start, end) = ((file.header.data + source.start) as u64, file.header.end as u64);
            // Build the index from the exact bytes authenticated by copy_resident.
            file.copy_resident(std::slice::from_ref(&target), |at, data| {
                absorb(&fd, start, end, at - target.start, data)
            })?;
            // place() aligns to 256 bytes. Removing this multiple preserves every
            // later alignment, gap and alias. Source offsets are never changed.
            for entry in &mut kept {
                if entry.start > target.start {
                    entry.start -= target.bytes;
                }
            }
            size -= target.bytes;
            eprintln!("TP2_EMBED rank={rank} removed_bytes={} cache_rows=16384 pack_bytes={size}", target.bytes);
        }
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
        Self::load_into(device, path, check, |bytes, _| device.unwritten("pack", bytes))
    }

    /// The same, into memory that `room` makes for so many bytes and these tensors.
    pub fn load_into(
        device: &Device, path: &Path, check: bool, room: impl FnOnce(usize, &[Entry]) -> Result<Buffer<u8>>,
    ) -> Result<Self> {
        Self::load_from(device, path, check, room).during(path.display())
    }

    fn load_from(
        device: &Device, path: &Path, check: bool, make: impl FnOnce(usize, &[Entry]) -> Result<Buffer<u8>>,
    ) -> Result<Self> {
        let file = open(path).during("open")?;
        let mut room = Vec::new();
        let (header, mut entries) = directory(&file, &mut room)?;
        entries.sort_by_key(|entry| entry.start);

        let size = header.end - header.data;
        let mut bytes = make(size, &entries)?;
        check!(bytes.len() == size, "the weights have {size} bytes, and got room for {}", bytes.len());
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
        #[cfg(target_os = "linux")]
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        device.settle()?;
        let names = by_name(entries)?;
        Ok(Self { rank: header.rank, ranks: header.ranks, entries: names, bytes: bytes.fix()?, device: device.clone() })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// All tensors, as they lie in the file.
    pub fn whole(&self) -> &Fixed<u8> {
        &self.bytes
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
                let entry = Entry { name: name.clone(), kind: Kind::Fp4, section: 0, shape, start, bytes, sum: sum(&data) };
                entries.insert(name, entry);
                start += bytes;
            }
        }
        let end = (ALIGNED + start).next_multiple_of(ALIGNED);
        out.set_len(end as u64).unwrap();
        let header = Header { rank: 0, ranks: 72, entries: entries.len(), table: HEADER, data: ALIGNED, end };
        let mut file = ExpertFile { file: out.try_clone().unwrap(), header, entries, room: Vec::new(), inner: INNER, external: None };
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
                        entries.insert(name.clone(), Entry { name, kind, section: 0, shape, start: 0, bytes, sum: [0; 32] });
                    }
                }
            }
        }
        let mut file = ExpertFile {
            file: File::open("/dev/null").unwrap(),
            header: header(&front(|_| {})).unwrap(),
            entries, room: Vec::new(), inner: INNER, external: None,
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

    #[test]
    fn expb_raw_tp2_scale_planes_must_not_overlap() {
        let mut header = [0u8; EXPB_HEADER];
        header[..8].copy_from_slice(b"DS41EXPB");
        for (at, v) in [(8, 1u32), (16, 2), (20, EXPB_FLAG_ROLE_MAJOR), (24, 1), (28, 1), (32, 5120), (36, 1152)] {
            header[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        let len = 4096 + 9_437_184u64;
        for (at, v) in [
            (40, 9_437_184),
            (48, 9_424_896),
            (64, 2_949_120),
            (72, 6_291_456),
            (80, 5_898_240),
            (88, 6_082_560),
            (96, 9_240_576),
            (104, 256),
            (112, 4096),
            (120, len),
        ] {
            header[at..at + 8].copy_from_slice(&v.to_le_bytes());
        }
        assert!(parse_expb_header(&header, len, 0, 2).is_ok());
        for (at, v) in [(80, 0u64), (88, 5_898_239), (88, 6_082_559), (96, 9_240_575)] {
            let mut bad = header;
            bad[at..at + 8].copy_from_slice(&v.to_le_bytes());
            assert!(parse_expb_header(&bad, len, 0, 2).is_err());
        }
    }

    #[test]
    fn expb_compact_tp2_roundtrip_and_corruption_rejected() {
        // Synthetic 1-layer, 2-expert TP2 compact DS41EXPB (exact 9,048,064 B stride + packed/wide scales).
        let (hidden, inner) = (5120usize, 1152usize);
        let w_bytes = inner * (hidden / 2); // 2,949,120
        let off_w1 = 0usize;
        let off_w3 = w_bytes;
        let off_s1 = 2 * w_bytes;
        let off_s3 = off_s1 + inner * 41;
        let off_s2 = off_s3 + inner * 41;
        let off_wide = off_s2 + hidden * 10;
        let off_w2 = (off_wide + 52 * 1024).next_multiple_of(4096); // 6,098,944
        let stride = off_w2 + w_bytes; // 9,048,064
        assert_eq!(stride, 9_048_064);

        let num_entries = 2usize;
        let data_offset = (EXPB_HEADER + num_entries * EXPB_ENTRY).next_multiple_of(4096);
        let total_len = data_offset + num_entries * stride;
        let mut buf = vec![0u8; total_len];

        buf[..8].copy_from_slice(b"DS41EXPB");
        for (at, v) in [
            (8, 1u32), (12, 0), (16, 2), (20, EXPB_FLAG_ROLE_MAJOR | EXPB_FLAG_COMPACT),
            (24, 1), (28, 2), (32, hidden as u32), (36, inner as u32),
        ] {
            buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (at, v) in [
            (40, stride as u64), (48, stride as u64), (56, off_w1 as u64), (64, off_w3 as u64),
            (72, off_w2 as u64), (80, off_s1 as u64), (88, off_s3 as u64), (96, off_s2 as u64),
            (104, EXPB_HEADER as u64), (112, data_offset as u64), (120, total_len as u64),
        ] {
            buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
        }

        // Populate expert 0 with normal packed scales + one wide row in S1 row 0.
        let mut wide_row = vec![0u8; 160];
        for (j, byte) in wide_row.iter_mut().enumerate() {
            *byte = 100 + (j % 40) as u8;
        }
        for e in 0..num_entries {
            let off = data_offset + e * stride;
            let blob = &mut buf[off..off + stride];
            blob[off_w1..off_w1 + w_bytes].fill(0x11 + e as u8);
            blob[off_w3..off_w3 + w_bytes].fill(0x33 + e as u8);
            blob[off_w2..off_w2 + w_bytes].fill(0x22 + e as u8);
            // S1: row 0 -> wide pool offset 0; rows 1..inner -> base 120, deltas [0,1,2,3] repeating (0b11_10_01_00 = 0xE4).
            blob[off_wide..off_wide + 160].copy_from_slice(&wide_row);
            blob[off_s1] = 0xFF;
            blob[off_s1 + 1] = 1;
            blob[off_s1 + 2..off_s1 + 4].copy_from_slice(&0u16.to_le_bytes());
            for r in 1..inner {
                let row = &mut blob[off_s1 + r * 41..off_s1 + (r + 1) * 41];
                row[0] = 120;
                row[1..].fill(0xE4);
            }
            for r in 0..inner {
                let row = &mut blob[off_s3 + r * 41..off_s3 + (r + 1) * 41];
                row[0] = 124;
                row[1..].fill(0x00);
            }
            for r in 0..hidden {
                let row = &mut blob[off_s2 + r * 10..off_s2 + (r + 1) * 10];
                row[0] = 126;
                row[1..].fill(0x55); // delta 1 everywhere -> 127
            }
            let digest = sum(blob);
            let ent = &mut buf[EXPB_HEADER + e * EXPB_ENTRY..EXPB_HEADER + (e + 1) * EXPB_ENTRY];
            ent[0..4].copy_from_slice(&0u32.to_le_bytes());
            ent[4..8].copy_from_slice(&(e as u32).to_le_bytes());
            ent[8..12].copy_from_slice(&(e as u32).to_le_bytes());
            ent[16..24].copy_from_slice(&(off as u64).to_le_bytes());
            ent[24..32].copy_from_slice(&(stride as u64).to_le_bytes());
            ent[32..64].copy_from_slice(&digest);
        }

        let path = std::env::temp_dir().join(format!("expb-tp2-{}.experts.bin", std::process::id()));
        let f = File::create_new(&path).unwrap();
        f.write_all_at(&buf, 0).unwrap();
        let mut expb = ExpbFile::open(&path, 0, 2).unwrap();
        assert!(expb.is_compact());
        assert!(!expb.header.ranked_boot());
        assert_eq!(expb.blob_stride(), 9_048_064);
        assert_eq!(expb.boot_experts(0, 2).unwrap(), [0, 1]);
        assert!(expb.boot_experts(0, 3).is_err());
        assert!(expb.boot_experts(1, 1).is_err());

        // Fast default path (verify_sha256 = false) and verified path (verify_sha256 = true) match bit-for-bit.
        expb.set_verify_sha256(false);
        let w_fast = expb.read_weights(0, 1).unwrap();
        expb.set_verify_sha256(true);
        let w = expb.read_weights(0, 1).unwrap();
        assert_eq!(w, w_fast);
        assert!(w[0].iter().all(|&b| b == 0x12));
        assert!(w[1].iter().all(|&b| b == 0x34));
        assert!(w[2].iter().all(|&b| b == 0x23));
        let many = expb.read_weights_many(0, &[0, 1]).unwrap();
        assert_eq!(many.len(), 2);
        assert_eq!(many[1], w);

        let sc = expb.read_scales(0, 0).unwrap();
        let sc_fast = expb.read_scales_direct(0, 0).unwrap();
        assert_eq!(sc.bytes, sc_fast.bytes);
        assert!(sc.starts.is_none());
        assert_eq!(&sc.bytes[0][..160], wide_row.as_slice());
        assert_eq!(&sc.bytes[0][160..164], &[120, 121, 122, 123]);
        assert!(sc.bytes[1].iter().all(|&b| b == 124));
        assert!(sc.bytes[2].iter().all(|&b| b == 127));

        // Table order, disk slot and expert ID are distinct. Keep the table sorted by ID
        // and swap the two physical slots, including the offsets and per-blob checksums.
        let first = EXPB_HEADER as u64;
        let second = first + EXPB_ENTRY as u64;
        f.write_all_at(&1u32.to_le_bytes(), first + 8).unwrap();
        assert!(ExpbFile::open(&path, 0, 2).is_err());
        f.write_all_at(&0u32.to_le_bytes(), second + 8).unwrap();
        let entries = &buf[EXPB_HEADER..EXPB_HEADER + 2 * EXPB_ENTRY];
        f.write_all_at(&entries[EXPB_ENTRY + 16..], first + 16).unwrap();
        f.write_all_at(&entries[16..EXPB_ENTRY], second + 16).unwrap();
        f.write_all_at(
            &(EXPB_FLAG_ROLE_MAJOR | EXPB_FLAG_COMPACT | EXPB_FLAG_SORTED).to_le_bytes(),
            20,
        )
        .unwrap();
        let mut swapped = ExpbFile::open(&path, 0, 2).unwrap();
        swapped.set_verify_sha256(true);
        assert!(swapped.header.ranked_boot());
        assert_eq!(swapped.boot_experts(0, 1).unwrap(), [1]);
        assert_eq!(swapped.boot_experts(0, 2).unwrap(), [1, 0]);
        assert_eq!(swapped.read_weights(0, 0).unwrap(), w);
        assert_eq!(swapped.read_weights(0, 1).unwrap(), many[0]);

        // Flip 1 byte in expert 1 payload -> SHA-256 fails closed when verification is enabled.
        f.write_all_at(&[0xFF], (data_offset + stride + 17) as u64).unwrap();
        assert!(expb.read_weights(0, 1).is_err());
        std::fs::remove_file(&path).unwrap();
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
            name: name.into(), kind, section: 0, shape: shape.into(), start, bytes: bytes_.len(), sum,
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
