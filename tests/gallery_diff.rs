//! Compares the module `key` of `gallery` with the original's vision_cache.rs: PROGRAM SEED SESSIONS.
#![allow(dead_code)]
mod sha256;
mod vision_cache;

use vision_cache::FeatureCache;

/// For `vision_cache`: no setting is made.
fn env_u32(_: &str, default: u32) -> u32 {
    default
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (z ^ (z >> 31)) % n
    }
    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }
}

fn put(input: &mut Vec<u8>, bytes: &[u8]) {
    input.extend((bytes.len() as u32).to_le_bytes());
    input.extend(bytes);
    input.resize(input.len().next_multiple_of(4), 0);
}

/// The keys of files of all lengths, with the names of other weights.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut random = Random(args[2].parse().unwrap());
    let (mut input, mut want) = (Vec::new(), Vec::new());
    for _ in 0..args[3].parse().unwrap() {
        let weights: Vec<u8> = (0..random.below(400)).map(|_| random.below(256) as u8).collect();
        let cache = FeatureCache::new(0, 0, false, Box::new(|| None));
        cache.activate(&weights);
        for _ in 0..4 {
            let most = if random.one_in(8) { 20000 } else { 300 };
            let file: Vec<u8> = (0..random.below(most)).map(|_| random.below(256) as u8).collect();
            input.extend(0u32.to_le_bytes());
            put(&mut input, &weights);
            put(&mut input, &file);
            want.push(cache.source_id(&file));
        }
    }
    let name = format!("gallery_diff.{}", args[2]);
    std::fs::write(&name, &input).unwrap();
    let ran = std::process::Command::new(&args[1]).stdin(std::fs::File::open(&name).unwrap()).output().unwrap();
    assert!(ran.status.success());
    let got: Vec<&[u8]> = ran.stdout.chunks(32).collect();
    if let Some(at) = (0..got.len().max(want.len())).find(|&at| got.get(at).copied() != want.get(at).map(|key| &key[..])) {
        println!("key {at} is {:?}, and the original has {:?}", got.get(at), want.get(at));
        std::process::exit(1);
    }
    println!("All {} keys agree.", want.len());
}
