//! Adds up the parts of four ranks and rounds the sums to BF16: `ds41_ring_add4_f32_to_bf16_rn` and `RsagPool`.

use crate::topology::{WorldSize, canonical_sum_bf16, canonical_sum_f32};
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Sums of this many numbers or more are shared out: `DS41_RING_RSAG_PAR_MIN_ELEMS`.
pub const SHARED_OUT: usize = 16_384;
const HELPERS: usize = 3;
/// How long a helper spins before it sleeps: `kGpuDirectRingRsagHelperSpinNs`.
const SPIN: Duration = Duration::from_millis(50);
/// Numbers in a cache line of sums.
const LINE: usize = 32;

/// Four lists of `count` numbers, by rank, and where their sums go.
#[derive(Clone, Copy, Debug)]
pub struct Sum {
    pub parts: [*const f32; 4],
    pub to: *mut u16,
    pub count: usize,
}

/// `(0 + 1) + (2 + 3)`, rounded to the nearest BF16, and to the even one of two. All ranks add in this order, so all
/// get the same.
#[inline(always)]
fn add(parts: [f32; 4]) -> u16 {
    let sum = (parts[0] + parts[1]) + (parts[2] + parts[3]);
    let bits = sum.to_bits();
    let rounded = (bits.wrapping_add(0x7FFF).wrapping_add(bits >> 16 & 1) >> 16) as u16;
    if sum.is_nan() { 0x7FFF } else { rounded }
}

/// Canonical TP2 (`r0 + r1`) -> RNE BF16, branchless for ARM64 NEON auto-vectorization.
#[inline(always)]
fn add2(a: f32, b: f32) -> u16 {
    let sum = a + b;
    let bits = sum.to_bits();
    let rounded = (bits.wrapping_add(0x7FFF).wrapping_add(bits >> 16 & 1) >> 16) as u16;
    if sum.is_nan() { 0x7FFF } else { rounded }
}

/// Canonical TP3 (`(r0 + r1) + r2`) -> RNE BF16, branchless for ARM64 NEON auto-vectorization.
#[inline(always)]
fn add3(a: f32, b: f32, c: f32) -> u16 {
    let sum = (a + b) + c;
    let bits = sum.to_bits();
    let rounded = (bits.wrapping_add(0x7FFF).wrapping_add(bits >> 16 & 1) >> 16) as u16;
    if sum.is_nan() { 0x7FFF } else { rounded }
}

/// Canonical rank-ordered FP32 sum across `world in {1, 2, 3, 4}`, matching `ds41_ring_add_ranks_f32_to_bf16_rn`:
/// - `TP1`: `r0`
/// - `TP2`: `r0 + r1`
/// - `TP3`: `(r0 + r1) + r2`
/// - `TP4`: `(r0 + r1) + (r2 + r3)`
pub fn add_world_f32_slice(world: WorldSize, parts: &[&[f32]], out: &mut [f32]) {
    let w = world.as_usize();
    assert!(parts.len() == w, "expected {w} rank slices, got {}", parts.len());
    let n = out.len();
    for p in parts {
        assert!(p.len() >= n, "rank slice too short: {} < {n}", p.len());
    }
    match world {
        WorldSize::Tp1 => out.copy_from_slice(&parts[0][..n]),
        WorldSize::Tp2 => {
            let (r0, r1) = (parts[0], parts[1]);
            for i in 0..n {
                out[i] = canonical_sum_f32(WorldSize::Tp2, &[r0[i], r1[i]]);
            }
        }
        WorldSize::Tp3 => {
            let (r0, r1, r2) = (parts[0], parts[1], parts[2]);
            for i in 0..n {
                out[i] = canonical_sum_f32(WorldSize::Tp3, &[r0[i], r1[i], r2[i]]);
            }
        }
        WorldSize::Tp4 => {
            let (r0, r1, r2, r3) = (parts[0], parts[1], parts[2], parts[3]);
            for i in 0..n {
                out[i] = canonical_sum_f32(WorldSize::Tp4, &[r0[i], r1[i], r2[i], r3[i]]);
            }
        }
    }
}

/// Canonical rank-ordered FP32 sum -> single RNE BF16 pack across `world in {1, 2, 3, 4}`.
pub fn add_world_bf16_slice(world: WorldSize, parts: &[&[f32]], out: &mut [u16]) {
    let w = world.as_usize();
    assert!(parts.len() == w, "expected {w} rank slices, got {}", parts.len());
    let n = out.len();
    for p in parts {
        assert!(p.len() >= n, "rank slice too short: {} < {n}", p.len());
    }
    match world {
        WorldSize::Tp1 => {
            let r0 = parts[0];
            for i in 0..n {
                out[i] = canonical_sum_bf16(WorldSize::Tp1, &[r0[i]]);
            }
        }
        WorldSize::Tp2 => {
            let (r0, r1) = (parts[0], parts[1]);
            for i in 0..n {
                out[i] = canonical_sum_bf16(WorldSize::Tp2, &[r0[i], r1[i]]);
            }
        }
        WorldSize::Tp3 => {
            let (r0, r1, r2) = (parts[0], parts[1], parts[2]);
            for i in 0..n {
                out[i] = canonical_sum_bf16(WorldSize::Tp3, &[r0[i], r1[i], r2[i]]);
            }
        }
        WorldSize::Tp4 => {
            let (r0, r1, r2, r3) = (parts[0], parts[1], parts[2], parts[3]);
            for i in 0..n {
                out[i] = canonical_sum_bf16(WorldSize::Tp4, &[r0[i], r1[i], r2[i], r3[i]]);
            }
        }
    }
}

/// Adds up numbers `from..to` of a sum for any `world in {1, 2, 3, 4}` in exact canonical rank order.
///
/// # Safety
///
/// The first `world` parts are valid for reads and aligned, and nobody writes to them. The place for the sums is valid
/// for writes and aligned, and nobody else uses it. All that holds until this returns.
unsafe fn add_range_world(world: WorldSize, sum: &Sum, from: usize, to: usize) {
    if matches!(world, WorldSize::Tp4) {
        // SAFETY: caller upholds `add_range` preconditions for all 4 parts.
        return unsafe { add_range(sum, from, to) };
    }
    let to = to.min(sum.count);
    if from >= to {
        return;
    }
    let len = to - from;
    // SAFETY: the range is inside the active rank lists, and the caller promises the rest.
    let sums = unsafe { std::slice::from_raw_parts_mut(sum.to.add(from), len) };
    match world {
        WorldSize::Tp1 => {
            // SAFETY: rank 0 slice is valid for `len` floats.
            let a = unsafe { std::slice::from_raw_parts(sum.parts[0].add(from), len) };
            for (i, dst) in sums.iter_mut().enumerate() {
                *dst = canonical_sum_bf16(WorldSize::Tp1, &[a[i]]);
            }
        }
        WorldSize::Tp2 => {
            // SAFETY: rank 0..2 slices are valid for `len` floats.
            let (a, b) = unsafe {
                (
                    std::slice::from_raw_parts(sum.parts[0].add(from), len),
                    std::slice::from_raw_parts(sum.parts[1].add(from), len),
                )
            };
            // Branchless inline RNE BF16 enables ARM64 NEON SIMD auto-vectorization on GB10.
            for (i, dst) in sums.iter_mut().enumerate() {
                *dst = add2(a[i], b[i]);
            }
        }
        WorldSize::Tp3 => {
            // SAFETY: rank 0..3 slices are valid for `len` floats.
            let (a, b, c) = unsafe {
                (
                    std::slice::from_raw_parts(sum.parts[0].add(from), len),
                    std::slice::from_raw_parts(sum.parts[1].add(from), len),
                    std::slice::from_raw_parts(sum.parts[2].add(from), len),
                )
            };
            for (i, dst) in sums.iter_mut().enumerate() {
                *dst = add3(a[i], b[i], c[i]);
            }
        }
        WorldSize::Tp4 => unreachable!(),
    }
}

/// Adds up numbers `from..to` of a sum.
///
/// # Safety
///
/// The parts are valid for reads and aligned, and nobody writes to them. The place for the sums is valid for writes and
/// aligned, and nobody else uses it. All that holds until this returns.
unsafe fn add_range(sum: &Sum, from: usize, to: usize) {
    let to = to.min(sum.count);
    if from >= to {
        return;
    }
    let len = to - from;
    // SAFETY: the range is inside the lists, and the caller promises the rest.
    let (parts, sums) = unsafe {
        (
            sum.parts.map(|part| std::slice::from_raw_parts(part.add(from), len)),
            std::slice::from_raw_parts_mut(sum.to.add(from), len),
        )
    };
    let [a, b, c, d] = parts;
    // The compiler makes vectors of this.
    for (i, sum) in sums.iter_mut().enumerate() {
        *sum = add([a[i], b[i], c[i], d[i]]);
    }
}

/// What the helpers work on. The addresses are plain numbers, which `round` publishes.
#[derive(Default)]
struct Shared {
    /// Counts the sums. A helper that sees a new number finds the sum below.
    round: Aligned<AtomicU64>,
    done: [Aligned<AtomicU64>; HELPERS],
    parts: [AtomicUsize; 4],
    world: AtomicU32,
    to: AtomicUsize,
    count: AtomicUsize,
    cuts: [AtomicUsize; HELPERS + 2],
    asleep: AtomicU32,
    lock: Mutex<()>,
    wake: Condvar,
}

/// Keeps what several threads write apart from each other.
#[derive(Default)]
#[repr(align(128))]
struct Aligned<T>(T);

const STOP: u64 = u64::MAX;

/// Adds up, with the help of three more threads if there is much to do.
pub struct Summer {
    shared: Arc<Shared>,
    helpers: Vec<JoinHandle<()>>,
}

impl Summer {
    /// Without helpers.
    pub fn alone() -> Self {
        Self { shared: Arc::default(), helpers: Vec::new() }
    }

    /// Starts the helpers, each on its CPU if they are named. If that fails, then this thread works alone.
    pub fn with_helpers(cpus: Option<[usize; HELPERS]>) -> Self {
        let mut summer = Self::alone();
        let (tell, hear) = std::sync::mpsc::channel();
        for i in 0..HELPERS {
            let (shared, tell) = (summer.shared.clone(), tell.clone());
            let run = move || {
                let placed = cpus.is_none_or(|cpus| crate::cpu::stay_on(cpus[i]).is_ok());
                let _ = tell.send(placed);
                help(&shared, i);
            };
            match std::thread::Builder::new().name(format!("ring-sum-{i}")).spawn(run) {
                Ok(helper) => summer.helpers.push(helper),
                Err(_) => return Self::alone(),
            }
        }
        drop(tell);
        if hear.iter().take(HELPERS).all(|placed| placed) { summer } else { Self::alone() }
    }

    /// Adds up four ranks' parts (TP4).
    ///
    /// # Safety
    ///
    /// As for `add_range`.
    pub unsafe fn add(&mut self, sum: &Sum) {
        // SAFETY: caller promises all 4 parts are valid.
        unsafe { self.add_world(WorldSize::Tp4, sum) }
    }

    /// Adds up `world` ranks' parts in exact canonical rank order (`TP1..TP4`).
    ///
    /// # Safety
    ///
    /// As for `add_range_world`.
    pub unsafe fn add_world(&mut self, world: WorldSize, sum: &Sum) {
        if self.helpers.is_empty() || sum.count < SHARED_OUT {
            // SAFETY: the caller promises it.
            return unsafe { add_range_world(world, sum, 0, sum.count) };
        }
        let shared = &*self.shared;
        let cuts = cuts(sum.to as usize / 2 % LINE, sum.count);
        for (place, part) in shared.parts.iter().zip(sum.parts) {
            place.store(part as usize, Relaxed);
        }
        shared.world.store(world.as_u32(), Relaxed);
        shared.to.store(sum.to as usize, Relaxed);
        shared.count.store(sum.count, Relaxed);
        for (place, cut) in shared.cuts.iter().zip(cuts) {
            place.store(cut, Relaxed);
        }
        let round = shared.round.0.load(Relaxed) + 1;
        // Either this sees that a helper sleeps, or the helper sees the new round before it does. That needs one order
        // of both.
        shared.round.0.store(round, SeqCst);
        if shared.asleep.load(SeqCst) != 0 {
            drop(shared.lock.lock());
            shared.wake.notify_all();
        }
        // SAFETY: the caller promises it, and the helpers write to other parts of the sums.
        unsafe { add_range_world(world, sum, 0, cuts[1]) };
        for done in &shared.done {
            // Nothing of the sum may be used by a helper once this returns, so there is no way out of here but the end.
            while done.0.load(Acquire) != round {
                crate::cpu::pause();
            }
        }
    }
}

impl Drop for Summer {
    fn drop(&mut self) {
        self.shared.round.0.store(STOP, SeqCst);
        drop(self.shared.lock.lock());
        self.shared.wake.notify_all();
        for helper in self.helpers.drain(..) {
            let _ = helper.join();
        }
    }
}

fn help(shared: &Shared, i: usize) {
    let (mut seen, mut busy_until, mut looks) = (0, Instant::now() + SPIN, 0u32);
    loop {
        let mut round = shared.round.0.load(Acquire);
        if round == seen {
            looks = looks.wrapping_add(1);
            if looks % 256 != 0 || Instant::now() < busy_until {
                crate::cpu::pause();
                continue;
            }
            let mut guard = shared.lock.lock().unwrap_or_else(|error| error.into_inner());
            shared.asleep.fetch_add(1, SeqCst);
            loop {
                round = shared.round.0.load(SeqCst);
                if round != seen {
                    break;
                }
                guard = shared.wake.wait(guard).unwrap_or_else(|error| error.into_inner());
            }
            shared.asleep.fetch_sub(1, SeqCst);
        }
        if round == STOP {
            return;
        }
        let sum = Sum {
            parts: std::array::from_fn(|rank| shared.parts[rank].load(Relaxed) as *const f32),
            to: shared.to.load(Relaxed) as *mut u16,
            count: shared.count.load(Relaxed),
        };
        let world = match shared.world.load(Relaxed) {
            1 => WorldSize::Tp1,
            2 => WorldSize::Tp2,
            3 => WorldSize::Tp3,
            _ => WorldSize::Tp4,
        };
        // SAFETY: `add_world` waits until this has raised `done`, and its caller promises the rest until then. The cuts
        // grow, so no other thread has this part of the sums.
        unsafe { add_range_world(world, &sum, shared.cuts[i + 1].load(Relaxed), shared.cuts[i + 2].load(Relaxed)) };
        shared.done[i].0.store(round, Release);
        (seen, busy_until) = (round, Instant::now() + SPIN);
    }
}

/// Where each thread's part of a sum begins, and where the last one ends. The first sum lies `shift` numbers behind the
/// start of a cache line. No two threads write to the same line.
fn cuts(shift: usize, count: usize) -> [usize; HELPERS + 2] {
    std::array::from_fn(|i| match i {
        0 => 0,
        _ if i > HELPERS => count,
        _ => ((shift + count * i / (HELPERS + 1) + LINE / 2) / LINE * LINE).saturating_sub(shift).min(count),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nobody_shares_a_cache_line() {
        for (shift, count) in
            (0..LINE).flat_map(|shift| (SHARED_OUT..SHARED_OUT + 200).map(move |count| (shift, count)))
        {
            let cuts = cuts(shift, count);
            assert!(cuts[0] == 0 && cuts[HELPERS + 1] == count);
            assert!(cuts.is_sorted_by(|a, b| b - a.min(b) > count / 5));
            assert!(cuts[1..=HELPERS].iter().all(|cut| (shift + cut).is_multiple_of(LINE)));
        }
    }

    fn numbers(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            f32::from_bits((state >> 33) as u32 | (state >> 31 & 1 << 31) as u32)
        };
        (0..count).map(|_| next()).collect()
    }

    #[test]
    fn rounds_to_the_nearest() {
        for (bits, rounded) in [
            (0x3F80_7FFF, 0x3F80),
            (0x3F80_8000, 0x3F80),
            (0x3F81_8000, 0x3F82),
            (0x3F80_8001, 0x3F81),
            (0x7F7F_FFFF, 0x7F80),
            (0xFF80_0000, 0xFF80),
            (0x0000_8001, 0x0001),
            (0x8000_0000, 0x8000),
        ] {
            assert_eq!(add([f32::from_bits(bits), -0.0, -0.0, -0.0]), rounded, "{bits:x}");
        }
        assert_eq!(add([f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.0]), 0x7FFF);
    }

    /// With helpers, from any place in a cache line, all sums are what one thread gets.
    #[test]
    fn helpers_change_nothing() {
        let mut summer = Summer::with_helpers(None);
        for (round, count) in
            [1, 31, SHARED_OUT - 1, SHARED_OUT, SHARED_OUT + 1, 20_000, 245_760, 786_432].into_iter().enumerate()
        {
            let parts: [Vec<f32>; 4] = std::array::from_fn(|rank| numbers((round * 4 + rank) as u64, count));
            let shift = round * 5;
            let mut sums = vec![0u16; count + shift + 1];
            let sum =
                Sum { parts: std::array::from_fn(|rank| parts[rank].as_ptr()), to: sums[shift..].as_mut_ptr(), count };
            // SAFETY: all lists have `count` numbers and live until the end of the loop.
            unsafe { summer.add(&sum) };
            for i in 0..count {
                assert_eq!(sums[shift + i], add([parts[0][i], parts[1][i], parts[2][i], parts[3][i]]));
            }
            assert_eq!(sums[shift + count], 0);
            if round == 4 {
                // Long enough for the helpers to fall asleep.
                std::thread::sleep(Duration::from_millis(120));
            }
        }
    }

    #[test]
    fn helpers_change_nothing_tp2_and_tp3() {
        let mut summer = Summer::with_helpers(None);
        for world in [WorldSize::Tp2, WorldSize::Tp3] {
            let w = world.as_usize();
            for count in [17, SHARED_OUT - 1, SHARED_OUT + 128] {
                let parts: Vec<Vec<f32>> = (0..w).map(|r| numbers((w * 10 + r) as u64, count)).collect();
                let mut sums = vec![0u16; count + 5];
                let sum = Sum {
                    parts: std::array::from_fn(|r| parts[if r < w { r } else { 0 }].as_ptr()),
                    to: sums[3..].as_mut_ptr(),
                    count,
                };
                // SAFETY: all active rank slices have `count` floats and `sums[3..]` has `count` slots.
                unsafe { summer.add_world(world, &sum) };
                for i in 0..count {
                    let vals: Vec<f32> = (0..w).map(|r| parts[r][i]).collect();
                    assert_eq!(sums[3 + i], canonical_sum_bf16(world, &vals));
                }
                assert_eq!(sums[3 + count], 0);
            }
        }
    }
}
