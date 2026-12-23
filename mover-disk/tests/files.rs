//! The disk's parts that no script of `tests/trace/disk` uses, and what they refuse.
//!
//! In a container that refuses `io_uring` these run without it. With the stand-in `libdisk.so` before them they run
//! with it, and `DISK_FAIL` breaks one read, which then has to show.

use mover_disk::crc::{BLOCK, block_crc};
use mover_disk::engram::Balanced;
use mover_disk::keep_awake::KeepAwake;
use mover_disk::kv::{BLOCKS_AT, BlockReaders, KvFile, SECTOR, Sectors};
use mover_disk::memory::{Memory, Pages, bytes};
use mover_disk::reader::{READERS, Reader, Readers};
use mover_disk::rules::Read;
use std::fs::Permissions;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const LEN: u64 = BLOCKS_AT + 8 * BLOCK as u64;

/// A folder that nobody else uses, and that is gone in the end.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let top = std::env::var("DISK_ROOT").map_or(std::env::temp_dir(), PathBuf::from);
        let folder = top.join(format!("disk-{}-{name}", std::process::id()));
        std::fs::create_dir(&folder).unwrap();
        Self(folder)
    }

    /// A file of so many pages, each full of its number.
    fn file(&self, pages: u32) -> PathBuf {
        let words = (0..pages).flat_map(|page| page.to_ne_bytes().repeat(1024));
        std::fs::write(self.0.join("file"), words.collect::<Vec<u8>>()).unwrap();
        self.0.join("file")
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn room(len: usize) -> Arc<dyn Memory> {
    Arc::new(Pages::new(len, 0xEE).unwrap())
}

fn sectors(len: usize, byte: u8) -> Sectors {
    let mut sectors = Sectors::new(len).unwrap();
    sectors.fill(byte);
    sectors
}

#[test]
fn a_file_is_private() {
    let folder = Folder::new("private");
    let directory = folder.0.join("a/b");
    let open = |directory: &Path| KvFile::open(directory, 3, LEN, 0).map(|_| ());
    let file = KvFile::open(&directory, 3, LEN, 0).unwrap();
    assert_eq!(file.path(), directory.join("rank3.kv"));
    assert_eq!(std::fs::metadata(&directory).unwrap().mode() & 0o777, 0o700);
    assert_eq!(std::fs::metadata(file.path()).unwrap().mode() & 0o777, 0o600);
    assert!(open(&directory).unwrap_err().0.contains("in use"));
    KvFile::open(&directory, 2, LEN, 0).unwrap();
    drop(file);
    open(&directory).unwrap();

    std::fs::set_permissions(directory.join("rank3.kv"), Permissions::from_mode(0o644)).unwrap();
    open(&directory).unwrap();
    assert_eq!(std::fs::metadata(directory.join("rank3.kv")).unwrap().mode() & 0o777, 0o600);

    std::fs::hard_link(directory.join("rank3.kv"), folder.0.join("other")).unwrap();
    assert!(open(&directory).is_err());
    std::fs::remove_file(directory.join("rank3.kv")).unwrap();
    symlink(folder.0.join("other"), directory.join("rank3.kv")).unwrap();
    assert!(open(&directory).is_err());

    std::fs::set_permissions(&directory, Permissions::from_mode(0o750)).unwrap();
    assert!(open(&directory).unwrap_err().0.contains("others can enter"));
    symlink(folder.0.join("a"), folder.0.join("link")).unwrap();
    assert!(open(&folder.0.join("link")).is_err());
    assert!(open(Path::new("a")).is_err());
    assert!(open(&directory.join("../b")).is_err());
}

#[test]
fn a_file_has_room() {
    let folder = Folder::new("room");
    assert!(KvFile::open(&folder.0.join("kv"), 0, LEN, 1 << 60).map(|_| ()).unwrap_err().0.contains("GiB free"));
    assert!(KvFile::open(&folder.0.join("kv"), 0, u64::MAX / BLOCK as u64 * BLOCK as u64, 1 << 60).is_err());
    assert!(KvFile::open(&folder.0.join("kv"), 0, LEN + 4096, 0).is_err());
    assert!(KvFile::open(&folder.0.join("kv"), 0, BLOCKS_AT, 0).is_err());
    let file = KvFile::open(&folder.0.join("kv"), 0, LEN, 0).unwrap();
    assert_eq!((file.found().unwrap(), file.blocks()), (0, 8));
    file.empty().unwrap();
    assert_eq!(file.found().unwrap(), LEN);
}

#[test]
fn bytes_come_back() {
    let folder = Folder::new("back");
    let file = KvFile::open(&folder.0.join("kv"), 0, LEN, 0).unwrap();
    file.empty().unwrap();
    file.write(4096, &sectors(8192, 7)).unwrap();
    file.write_block(7, BLOCK - SECTOR, &sectors(SECTOR, 8)).unwrap();
    file.write_block(6, 0, &sectors(BLOCK, 9)).unwrap();
    file.erase(6, SECTOR, 2 * SECTOR).unwrap();
    file.sync().unwrap();
    drop(file);
    let file = KvFile::open(&folder.0.join("kv"), 0, LEN, 0).unwrap();
    assert_eq!(file.found().unwrap(), LEN);
    let mut found = sectors(4 * SECTOR, 1);
    file.read(0, &mut found).unwrap();
    assert!(found.chunks(SECTOR).map(|sector| sector[0]).eq([0, 7, 7, 0]));
    assert!(found.chunks(SECTOR).all(|sector| sector.iter().all(|&byte| byte == sector[0])));
    file.read(LEN - SECTOR as u64, &mut sectors(SECTOR, 1)).unwrap();
    file.read(BLOCKS_AT + 6 * BLOCK as u64, &mut found).unwrap();
    assert!(found.chunks(SECTOR).map(|sector| sector[4095]).eq([9, 0, 0, 9]));

    // Nothing outside of the file or of a block, and only whole sectors.
    assert!(file.read(LEN, &mut found).is_err());
    assert!(file.read(u64::MAX - 4095, &mut found).is_err());
    assert!(file.read(512, &mut found).is_err());
    assert!(file.write(0, &found[1..4097]).is_err());
    assert!(file.write(0, &found[..100]).is_err());
    assert!(file.write_block(8, 0, &found).is_err());
    assert!(file.write_block(0, BLOCK - SECTOR, &found).is_err());
    assert!(file.write_block(0, usize::MAX, &found).is_err());
    assert!(file.erase(0, SECTOR, BLOCK).is_err());
}

#[test]
fn blocks_are_checked() {
    let folder = Folder::new("blocks");
    let file = Arc::new(KvFile::open(&folder.0.join("kv"), 0, LEN, 0).unwrap());
    file.empty().unwrap();
    let mut blocks = Vec::new();
    for block in 0..8 {
        let full = sectors(BLOCK, block as u8 + 1);
        file.write_block(block, 0, &full).unwrap();
        blocks.push((block, block_crc((&*full).try_into().unwrap())));
    }
    let to = room(9 * BLOCK);
    let mut readers = BlockReaders::new().unwrap();
    let soon = || Instant::now() + Duration::from_secs(20);
    readers.start(&file, &blocks, &to, BLOCK).unwrap();
    assert!(readers.start(&file, &blocks, &to, BLOCK).is_err() || readers.is_over());
    readers.wait(soon()).unwrap();
    // SAFETY: the reads are over.
    let found = unsafe { bytes(&*to, 0..9 * BLOCK) };
    assert!(found.chunks(BLOCK).map(|block| block[17]).eq([0xEE, 1, 2, 3, 4, 5, 6, 7, 8]));

    // One bit in one block is wrong, or its sum is.
    let mut other = sectors(SECTOR, 4);
    other[99] ^= 16;
    file.write_block(3, 512 * 1024, &other).unwrap();
    readers.start(&file, &blocks, &to, 0).unwrap();
    assert!(readers.wait(soon()).unwrap_err().0.contains("block 3"));
    file.write_block(3, 512 * 1024, &sectors(SECTOR, 4)).unwrap();
    readers.start(&file, &blocks, &to, 0).unwrap();
    readers.wait(soon()).unwrap();
    blocks[5].1[2] ^= 1;
    readers.start(&file, &blocks, &to, 0).unwrap();
    assert!(readers.wait(soon()).unwrap_err().0.contains("block 5"));
    readers.start(&file, &[(8, [0; 4])], &to, 0).unwrap();
    assert!(readers.wait(soon()).is_err());
    // Nobody waits for these, so the next ones don't fail because of them.
    readers.start(&file, &[(8, [0; 4])], &to, 0).unwrap();
    while !readers.is_over() {
        std::thread::yield_now();
    }
    readers.start(&file, &blocks[..5], &to, 0).unwrap();
    readers.wait(soon()).unwrap();

    assert!(readers.start(&file, &blocks, &to, 2 * BLOCK).is_err());
    assert!(readers.start(&file, &blocks, &to, 100).is_err());
    assert!(readers.start(&file, &blocks, &to, usize::MAX).is_err());
    readers.start(&file, &[], &to, 0).unwrap();
    readers.wait(Instant::now()).unwrap();
    // Who can't wait gives the threads up.
    readers.start(&file, &blocks[..5], &to, 0).unwrap();
    if readers.wait(Instant::now()).is_err() {
        while !readers.is_over() {
            std::thread::yield_now();
        }
        assert!(readers.start(&file, &blocks[..5], &to, 0).is_err());
    }
}

#[test]
fn a_disk_stays_awake() {
    let folder = Folder::new("awake");
    assert!(KeepAwake::start(&folder.0.join("file")).is_err());
    std::fs::write(folder.0.join("file"), [0; 100]).unwrap();
    assert!(KeepAwake::start(&folder.0.join("file")).is_err());
    let awake = KeepAwake::start(&folder.file(1)).unwrap();
    let start = Instant::now();
    while awake.counts().0 < 5 {
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(awake.counts().1, 0);
    let end = Instant::now();
    drop(awake);
    assert!(end.elapsed() < Duration::from_secs(1));
}

/// Four readers share a buffer. `DISK_FAIL` may break one of the reads.
#[test]
fn readers_share_the_work() {
    let folder = Folder::new("share");
    let file = folder.file(4096);
    let to = room(16 << 20);
    let mut readers = Readers::open(&file, &to).unwrap();
    assert_eq!(readers.count(), READERS);
    let read = |page: u64| Read { from: 4096 * (page * 1237 % 4096), to: 4096 * page, len: 4096 };
    let reads: Vec<_> = (0..4096).map(read).collect();
    let parts: Vec<_> = reads.chunks(1024).collect();
    let is_well = readers.read(&parts, &to);
    let fails = std::env::var("DISK_FAIL").unwrap_or_default();
    println!("quick: {}, fails: {fails}, lost: {}, {is_well:?}", readers.first().is_quick(), readers.has_lost());
    if readers.has_lost() {
        assert!(fails.starts_with("dead") && is_well.is_err());
        assert!(readers.read(&parts, &to).is_err());
        return;
    }
    // If a reader fails, then the first one reads everything again, unless it is the one that failed.
    assert!(is_well.is_ok() || !fails.is_empty());
    if is_well.is_ok() {
        // SAFETY: the reads are over.
        let found = unsafe { bytes(&*to, 0..to.len()) };
        for (page, read) in found.chunks(4096).zip(&reads) {
            assert!(page.chunks(4).all(|word| word == ((read.from / 4096) as u32).to_ne_bytes()));
        }
    }
    if !fails.is_empty() {
        return;
    }
    assert!(readers.read(&parts.repeat(2), &to).is_err());
    let odd = [Read { from: 0, to: 0, len: 100 }];
    assert!(readers.read(&[parts[0], &odd], &to).is_err());
    readers.read(&[], &to).unwrap();
    readers.read(&parts[1..], &to).unwrap();
}

/// The kernel doesn't know this buffer. If a read into it never ends, then it must not be freed: the stand-in looks.
/// But if the kernel is only too busy to take all reads, then those that it has can be cancelled, and the others never
/// begin.
#[test]
fn another_buffer() {
    let folder = Folder::new("another");
    let (room, other) = (room(1 << 20), room(4 << 20));
    let mut reader = Reader::open(&folder.file(1024), &room).unwrap();
    let reads: Vec<_> = (0..1024).map(|page| Read { from: 4096 * (1023 - page), to: 4096 * page, len: 4096 }).collect();
    let is_well = reader.read(&reads, &other);
    let fails = std::env::var("DISK_FAIL").unwrap_or_default();
    // The failure may have hit the probe, and then the reader begins again.
    println!("lost: {}, {}", reader.has_lost(), if is_well.is_ok() { "Ok" } else { "Err" });
    assert!(is_well.is_ok() || !fails.is_empty());
    assert_eq!(reader.has_lost(), fails.starts_with("dead"));
    if is_well.is_ok() {
        // SAFETY: the reads are over.
        let found = unsafe { bytes(&*other, 0..other.len()) };
        assert!(
            found.chunks(4096).zip(&reads).all(|(page, read)| page[..4] == ((read.from / 4096) as u32).to_ne_bytes())
        );
    }
}

/// Cancelling has to reach the fillers too.
#[test]
fn many_small_batches() {
    let folder = Folder::new("small");
    let room = room(1 << 20);
    let mut reader = Reader::open(&folder.file(64), &room).unwrap();
    let reads: Vec<_> = (0..9).map(|page| Read { from: 4096 * page, to: 4096 * page, len: 4096 }).collect();
    let all_well = (0..4).all(|_| reader.read(&reads, &room).is_ok());
    assert_eq!(all_well, std::env::var("DISK_FAIL").is_err());
    assert!(!reader.has_lost());
}

#[test]
fn a_file_that_ends_early() {
    let folder = Folder::new("early");
    let to = room(1 << 20);
    let mut reader = Reader::open(&folder.file(8), &to).unwrap();
    assert_eq!((reader.len(), reader.is_empty()), (8 * 4096, false));
    let read = |from: u64, len: u32| [Read { from: 4096 * from, to: 0, len: 4096 * len }];
    reader.read(&read(0, 8), &to).unwrap();
    // Neither bytes that aren't there nor half a read count.
    assert!(reader.read(&read(4, 8), &to).is_err());
    assert!(reader.read(&read(8, 1), &to).is_err());
    reader.read(&read(7, 1), &to).unwrap();
    assert!(!reader.has_lost());
    assert!(Reader::open(&folder.0.join("nothing"), &to).is_err());
}

/// A small balanced v2 file. Each row repeats its global number, and padding and the extra page after the header
/// are poison. The heads have different lengths and need not begin on page boundaries.
fn shard(path: &Path, rank: usize, counts: &[u32; 24]) {
    let mut header = b"DS41ENG2".to_vec();
    for word in [2, 1, 14, rank as u32, 4, 24] {
        header.extend(word.to_le_bytes());
    }
    let mut global = 0u64;
    let mut rows = Vec::new();
    let mut first = Vec::new();
    let mut start = Vec::new();
    for (head, &count) in counts.iter().enumerate() {
        first.push(global);
        if head % 4 == rank {
            start.push(rows.len() as u64);
            rows.extend(global..global + u64::from(count));
        } else {
            start.push(u64::MAX);
        }
        global += u64::from(count);
    }
    for word in [global, rows.len() as u64, 8192] {
        header.extend(word.to_le_bytes());
    }
    header.extend((0..24).map(|head| head % 4));
    for word in first.into_iter().chain(counts.iter().copied().map(u64::from)).chain(start) {
        header.extend(word.to_le_bytes());
    }
    let sum = header.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3));
    header.extend(sum.to_le_bytes());
    header.resize(8192, 0xaa);
    for page in rows.chunks(15) {
        let end = header.len() + 4096;
        for row in page {
            header.extend(row.to_le_bytes().repeat(33));
        }
        header.resize(end, 0xaa);
    }
    std::fs::write(path, header).unwrap();
}

#[test]
fn packed_rows_reach_their_positions() {
    let folder = Folder::new("engram");
    let file = folder.0.join("shard");
    let counts = std::array::from_fn(|head| 17 + head as u32);
    // More than one batch. Visit every row, both sides of each page break, then the same rows again.
    let ids: Vec<[u64; 24]> = (0..100)
        .map(|token| {
            std::array::from_fn(|head| counts[..head].iter().sum::<u32>() as u64 + token % u64::from(counts[head]))
        })
        .collect();
    for rank in 0..4 {
        shard(&file, rank, &counts);
        let mut reader = Balanced::open(&file, 14, rank, &counts).unwrap();
        let entries = reader.compact(&ids).unwrap();
        let expected = ids.as_flattened().iter().enumerate().skip(rank).step_by(4);
        assert_eq!(entries.len(), expected.len() * 268);
        for (entry, (position, row)) in entries.chunks_exact(268).zip(expected) {
            assert_eq!(&entry[..4], &(position as u32).to_le_bytes());
            assert_eq!(&entry[4..], row.to_le_bytes().repeat(33));
        }
        assert!(reader.compact(&[]).unwrap().is_empty());
        assert!(reader.compact(&[[u64::MAX; 24]]).is_err());

        // The buffer still holds good pages. A short read must not return their old bytes.
        std::fs::File::options().write(true).open(&file).unwrap().set_len(8192).unwrap();
        assert!(reader.compact(&ids[..1]).is_err());
    }
}

#[test]
fn wrong_engram_shards_are_refused() {
    let folder = Folder::new("bad-engram");
    let file = folder.0.join("shard");
    let counts = [17; 24];
    shard(&file, 0, &counts);
    assert!(Balanced::open(&file, 1, 0, &counts).is_err());
    assert!(Balanced::open(&file, 14, 1, &counts).is_err());
    let mut other = counts;
    other[1] -= 1;
    other[2] += 1;
    assert!(Balanced::open(&file, 14, 0, &other).is_err());
    let mut data = std::fs::read(&file).unwrap();
    data[656] ^= 1;
    std::fs::write(&file, &data).unwrap();
    assert!(Balanced::open(&file, 14, 0, &counts).is_err());
    data[656] ^= 1;
    std::fs::write(&file, &data[..data.len() - 1]).unwrap();
    assert!(Balanced::open(&file, 14, 0, &counts).is_err());
}
