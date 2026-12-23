//! Compares the module `cache` of `gallery` with the original's vision_cache.rs: PROGRAM SEED SESSIONS.
//!
//! Two differences are meant. The bytes that are held go down to the target also when new features aren't kept, and
//! when an image of a request comes without any. The original waits up to two seconds for that. So it trims here at
//! once. In the first case the mover still has the new features, and the memory that is available doesn't count them.
#![allow(dead_code)]
mod sha256;
mod vision_cache;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use vision_cache::{FeatureBuf, FeatureCache, Grid, Lookup, SourceId};

const ROW: u64 = 10240;
const UNKNOWN: u64 = u64::MAX;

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

/// The questions, and the answers of the original.
#[derive(Default)]
struct Talk {
    input: Vec<u32>,
    want: Vec<u32>,
    /// How many words of questions and of answers there are after each question.
    ends: Vec<(usize, usize)>,
}

impl Talk {
    fn end(&mut self) {
        self.ends.push((self.input.len(), self.want.len()));
    }
    fn long(&mut self, value: u64) {
        self.input.extend([value as u32, (value >> 32) as u32]);
    }
    fn memory(&mut self, value: u64) {
        self.input.push((value != UNKNOWN) as u32);
        self.long(value);
    }
    fn bytes(&mut self, bytes: &[u8]) {
        self.input.push(bytes.len() as u32);
        for word in bytes.chunks(4) {
            let mut whole = [0; 4];
            whole[..word.len()].copy_from_slice(word);
            self.input.push(u32::from_le_bytes(whole));
        }
    }
}

#[derive(Default, Debug)]
struct Counts {
    keys: usize,
    unknown: usize,
    known: usize,
    hits: usize,
    kept: usize,
    not_kept: usize,
    without: usize,
    evicted: usize,
    left_out: usize,
    /// Calls after which only the trim here has forgotten features.
    by_difference: usize,
    rooms: usize,
    no_rooms: usize,
}

type State = BTreeMap<SourceId, (u64, Option<usize>)>;

fn state(cache: &FeatureCache) -> State {
    cache.all().into_iter().map(|(id, used, at)| (id, (used, at))).collect()
}

fn held(cache: &FeatureCache) -> u64 {
    let text = cache.prometheus();
    let line = text.lines().find(|line| line.starts_with("ds41_vision_cache_bytes ")).unwrap();
    line.split(' ').nth(1).unwrap().parse().unwrap()
}

/// The features that are gone, those that weren't used for the longest time first. An image that came again counts as
/// used now, and the one that left for a new image was the oldest.
fn gone(before: &State, after: &State) -> Vec<usize> {
    let mut gone: Vec<(u64, usize)> = before
        .iter()
        .filter(|(id, one)| one.1.is_some() && after.get(*id).is_none_or(|now| now.1 != one.1))
        .map(|(id, one)| (after.get(id).map_or(one.0, |now| now.0), one.1.unwrap()))
        .collect();
    gone.sort();
    gone.into_iter().map(|one| one.1).collect()
}

fn session(random: &mut Random, talk: &mut Talk, counts: &mut Counts) {
    let many = random.one_in(40);
    let images = if many { 4100 + random.below(400) } else { 1 + random.below(40) };
    let tokens: Vec<u32> = (0..images).map(|_| 1 + random.below(if many { 3 } else { 1024 }) as u32).collect();
    let most = random.below(if many { 2000 } else { 9000 }) * ROW + random.below(3) - 1;
    let most = if most == UNKNOWN { 0 } else { most };
    let reserve = random.below(3) * random.below(4000) * ROW;
    let memory = Arc::new(AtomicU64::new(UNKNOWN));
    let probe = memory.clone();
    let probe = Box::new(move || Some(probe.load(Ordering::Relaxed)).filter(|&memory| memory != UNKNOWN));
    let cache = FeatureCache::new(most, reserve, false, probe);
    cache.activate(b"w1");
    talk.input.push(0);
    talk.long(most);
    talk.long(reserve);
    talk.end();
    let mut numbers = BTreeMap::new();
    let mut next = 0;
    let steps = if many { 9000 } else { 20 + random.below(200) };
    let mut available = UNKNOWN;
    for step in 0..steps {
        if random.one_in(3) {
            available = match random.below(6) {
                0 => UNKNOWN,
                1 => random.below(20) * ROW,
                2 => (reserve + random.below(5) * ROW + random.below(3)).saturating_sub(held(&cache) + 1),
                _ => reserve + random.below(9000) * ROW + random.below(3),
            };
        }
        memory.store(available, Ordering::Relaxed);
        // First each image once, so that there are too many.
        let image = if many && step < images { step as usize } else { random.below(images) as usize };
        let kind = if many && step < images { 3 } else { [2, 2, 3, 3, 3, 4, 5][random.below(7) as usize] };
        let id = cache.source_id(&(image as u32).to_le_bytes());
        talk.input.push(kind);
        match kind {
            2 => {
                talk.input.push(image as u32);
                match cache.lookup(&id) {
                    Lookup::Unknown => {
                        counts.unknown += 1;
                        talk.want.push(0);
                    }
                    Lookup::Known(grid) => {
                        counts.known += 1;
                        talk.want.extend([1, grid.span_tokens]);
                    }
                    Lookup::Hit(grid, features) => {
                        counts.hits += 1;
                        talk.want.extend([2, grid.span_tokens, numbers[&(features.as_ptr() as usize)]]);
                    }
                }
            }
            5 => {
                let tokens = if random.one_in(2) { 1 + random.below(1024) as u32 } else { image as u32 * 300 + 1 };
                talk.input.push(tokens);
                talk.memory(available);
                let room = cache.output_buffer(tokens).is_some();
                counts.rooms += room as usize;
                counts.no_rooms += !room as usize;
                talk.want.push(room as u32);
            }
            _ => {
                let before = state(&cache);
                if kind == 3 {
                    let features = random.below(5) > 0;
                    talk.input.extend([image as u32, tokens[image], features as u32]);
                    let grid = Grid { n_vit_h: 39, n_vit_w: 39, n_llm_h: 13, n_llm_w: 13, span_tokens: tokens[image] };
                    let bytes = tokens[image] as u64 * ROW;
                    let features = features.then(|| FeatureBuf::zeroed(bytes as usize / 2).unwrap());
                    let at = features.as_ref().map(|features| features.as_ptr() as usize);
                    cache.admit(id, grid, features);
                    let after = state(&cache);
                    let kept = at.is_some() && after[&id].1 == at && before.get(&id).is_none_or(|one| one.1.is_none());
                    if kept {
                        numbers.insert(at.unwrap(), next);
                        talk.want.extend([1, next]);
                        next += 1;
                    } else {
                        // The difference that is meant.
                        if at.is_some() && available != UNKNOWN {
                            memory.store(available + bytes, Ordering::Relaxed);
                        }
                        let count = gone(&before, &after).len();
                        cache.trim();
                        counts.by_difference += (gone(&before, &state(&cache)).len() > count) as usize;
                        talk.want.push(0);
                    }
                    counts.kept += kept as usize;
                    counts.not_kept += (at.is_some() && !kept) as usize;
                    counts.without += at.is_none() as usize;
                } else {
                    cache.trim();
                }
                talk.memory(available);
                let after = state(&cache);
                counts.left_out += before.keys().filter(|id| !after.contains_key(*id)).count();
                let gone = gone(&before, &after);
                counts.evicted += gone.len();
                talk.want.push(gone.len() as u32);
                talk.want.extend(gone.iter().map(|at| numbers[at]));
                let held = held(&cache);
                talk.want.extend([held as u32, (held >> 32) as u32]);
            }
        }
        talk.end();
    }
}

/// The keys of files of all lengths, with other weights.
fn keys(random: &mut Random, talk: &mut Talk, counts: &mut Counts) {
    let weights: Vec<u8> = (0..random.below(200)).map(|_| random.below(256) as u8).collect();
    let cache = FeatureCache::new(0, 0, false, Box::new(|| None));
    cache.activate(&weights);
    for _ in 0..4 {
        let most = if random.one_in(8) { 20000 } else { 300 };
        let file: Vec<u8> = (0..random.below(most)).map(|_| random.below(256) as u8).collect();
        talk.input.push(1);
        talk.bytes(&weights);
        talk.bytes(&file);
        talk.want.extend(cache.source_id(&file).chunks(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())));
        talk.end();
        counts.keys += 1;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut random = Random(args[2].parse().unwrap());
    let (mut talk, mut counts) = (Talk::default(), Counts::default());
    for _ in 0..args[3].parse().unwrap() {
        keys(&mut random, &mut talk, &mut counts);
        session(&mut random, &mut talk, &mut counts);
    }
    let name = format!("gallery_diff.{}", args[2]);
    std::fs::write(&name, talk.input.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let ran = std::process::Command::new(&args[1]).stdin(std::fs::File::open(&name).unwrap()).output().unwrap();
    assert!(ran.status.success());
    let got: Vec<u32> = ran.stdout.chunks(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
    if let Some(at) = (0..got.len().max(talk.want.len())).find(|&at| got.get(at) != talk.want.get(at)) {
        let question = talk.ends.partition_point(|&(_, end)| end <= at);
        for asked in question.saturating_sub(5)..=question {
            let from = if asked == 0 { (0, 0) } else { talk.ends[asked - 1] };
            let to = talk.ends[asked];
            println!("{:?} has the answer {:?}", &talk.input[from.0..to.0], &talk.want[from.1..to.1]);
        }
        println!("word {at} is {:?}, and the original has {:?}", got.get(at), talk.want.get(at));
        std::process::exit(1);
    }
    println!("All {} answers agree. {counts:?}", talk.ends.len());
}
