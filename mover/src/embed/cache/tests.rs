use super::*;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicU32, Ordering};

const START: usize = 65536 + 256;

struct Fixture {
    source: Vec<u8>,
    file: File,
    disk: Disk,
    cache: Cache,
    table: Vec<u8>,
}

impl Fixture {
    fn new(n: usize, rows: usize) -> Self {
        static KEY: AtomicU32 = AtomicU32::new(0);
        let key = KEY.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("embed-test-{}-{key}", std::process::id()));
        let file = File::options()
            .create_new(true)
            .write(true)
            .read(true)
            .open(&path)
            .unwrap();
        let source: Vec<_> = (0..ROW * n)
            .map(|i| ((i / ROW * 71 + i / 347 + i) % 251) as u8)
            .collect();
        let end = (START + source.len()).next_multiple_of(65536) as u64;
        file.set_len(end).unwrap();
        file.write_all_at(&source, START as u64).unwrap();
        file.sync_data().unwrap();
        let disk = Disk::new(&file, START as u64, end).unwrap();
        std::fs::remove_file(path).unwrap();
        let mut table = vec![0; ROW * rows];
        let mut cache = Cache::new(n, rows);
        for (i, window) in source.chunks(65536).enumerate() {
            cache.absorb(&mut table, i * 65536, window).unwrap();
        }
        Self {
            source,
            file,
            disk,
            cache,
            table,
        }
    }

    fn exact(&mut self, tokens: &[u32]) -> u64 {
        let before = self.cache.cold;
        let mut ids = tokens.to_vec();
        self.cache
            .stage(&mut self.disk, &mut self.table, &mut ids)
            .unwrap();
        for (&id, &token) in ids.iter().zip(tokens) {
            let t = if (token as usize) < self.cache.row.len() {
                token as usize
            } else {
                0
            };
            assert_eq!(
                &self.table[id as usize * ROW..][..ROW],
                &self.source[t * ROW..][..ROW]
            );
        }
        self.cache.cold - before
    }
}

#[test]
fn paired_output_order_is_independent_of_rank() {
    let (a, b) = ([10, 11, 12, 13], [20, 21, 22, 23]);
    let mut out = [0; 4];
    paired(&mut out, &a, &b, 0..2);
    assert_eq!(out, [10, 11, 20, 21]);
    paired(&mut out, &a, &b, 2..4);
    assert_eq!(out, [12, 13, 22, 23]);
}

#[test]
fn split_windows_protect_later_hits_and_collapse_repeats() {
    let mut f = Fixture::new(17, 5);
    assert_eq!(f.exact(&[5, 0, 2, 3, 4]), 1);
    assert_eq!(f.exact(&[5, 5, u32::MAX, 5, 2]), 0);
    assert_eq!(f.exact(&[8, 9, 10, 11, 12]), 5);
    assert_eq!(f.exact(&[8, 13, 13, 9, 10]), 1);
    assert_eq!(f.exact(&[12, 13, 10, 9, 8]), 0);
    for i in 0..300 {
        f.exact(&std::array::from_fn::<_, 5, _>(|j| {
            ((i * 7 + j * 3) % 19) as u32
        }));
    }
    let mut single = Fixture::new(2, 1);
    assert_eq!(single.exact(&[1]), 1);
    assert_eq!(single.exact(&[1]), 0);
    assert_eq!(single.exact(&[0]), 1);
}

#[test]
fn cold_rows_are_coalesced_and_warm_replay_does_no_io() {
    let mut f = Fixture::new(1024, 512);
    let ids: Vec<u32> = (512..1024).rev().collect();
    assert_eq!(f.exact(&ids), 512);
    let io = f.disk.reader.counts();
    assert_eq!(io.batches, 2);
    assert_eq!(io.pieces, 42);
    assert_eq!(io.bytes, 512 * ROW as u64 + 2 * 4096);
    eprintln!("512 contiguous cold rows: {io:?}");
    assert_eq!(f.exact(&ids), 0);
    assert_eq!(f.disk.reader.counts(), io);
}

#[test]
fn scattered_rows_are_batched_and_cover_unaligned_windows() {
    let mut f = Fixture::new(1024, 256);
    let ids: Vec<u32> = (256..1024).step_by(3).rev().collect();
    assert_eq!(f.exact(&ids), 256);
    let io = f.disk.reader.counts();
    assert_eq!(io.batches, 1);
    assert_eq!(io.pieces, 256);
    assert_eq!(io.bytes, 128 * (3 + 4) * 4096);
    eprintln!("256 scattered cold rows: {io:?}");
}

#[test]
fn corrupted_batch_never_installs_bad_rows() {
    let mut f = Fixture::new(9, 3);
    f.file
        .write_all_at(&[f.source[5 * ROW] ^ 1], (START + 5 * ROW) as u64)
        .unwrap();
    f.file.sync_data().unwrap();
    assert!(
        f.cache
            .stage(&mut f.disk, &mut f.table, &mut [6, 5, 4])
            .is_err()
    );
    assert_eq!(f.cache.row[5], ABSENT);
    assert_eq!(f.cache.row[6], ABSENT);
    assert_eq!(f.exact(&[4]), 0);
    assert!(f.cache.stage(&mut f.disk, &mut f.table, &mut [5]).is_err());
    assert!(
        f.cache
            .stage(&mut f.disk, &mut f.table, &mut [2, 3, 5, 6])
            .is_err()
    );
}

#[test]
fn truncated_pack_and_incomplete_index_are_rejected() {
    let mut f = Fixture::new(9, 3);
    f.file.set_len((START + 9 * ROW - 1) as u64).unwrap();
    assert!(f.cache.stage(&mut f.disk, &mut f.table, &mut [8]).is_err());
    assert_eq!(f.cache.row[8], ABSENT);
    let mut new = Cache::new(9, 3);
    assert!(new.absorb(&mut f.table, 1, b"ab").is_err());
    new.absorb(&mut f.table, 0, b"ab").unwrap();
    assert!(new.stage(&mut f.disk, &mut f.table, &mut [0]).is_err());
}
