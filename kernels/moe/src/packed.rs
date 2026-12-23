//! Layers whose weights are packed e4m3 codes with block scales. See include/ds41_z2b_mxfp8.hpp of ds41-fast.
//!
//! Eight outputs make a row of panels, each with 64 inputs in 96 words. Lane 4g+t has 16 of an output's weights: their
//! signs and mantissas in two words, and in a third one two bits for each exponent. These choose one of the three most
//! frequent exponents, or say that it is among the `extra` ones, which follow each other in four bits. A row has four
//! groups of panels, whose first words among the `extra` ones are in `starts`. If the panels are `paired`, two of them
//! have their words side by side, so that one load gets both. `kind` says how the scales are stored.

use crate::ring::{Control, State};
use crate::span::Word;
use crate::tools::*;
use crate::each;
use crate::wire::{Out, Waves};
use cuda_device::async_copy::{cp_async_ca_16, cp_async_cg_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::wmma::ldmatrix_x4;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, convert, cuda_module, fence, kernel, launch_bounds, launch_contract,
    thread, warp,
};
use ds41_common::{inverse, put};

/// The words of a panel, and where its exponents' bits begin.
const PANEL: usize = 96;
const EXPONENTS: usize = 64;

/// How the scales of the weights are stored: one for 32 x 32 weights, one for 32 inputs of each output, or four bits for
/// these that are added to the output's base.
const BLOCKS: u32 = 1;
const STEPS: u32 = 3;

/// Four scales of 1, for rows that aren't there.
const ONES: u32 = 0x7F7F_7F7F;

/// Packed weights: `Z2bView` (ds41_z2b_mxfp8.hpp:118).
#[derive(Clone, Copy)]
pub struct Weights<'a> {
    pub panels: &'a [u32],
    pub extra: &'a [u32],
    pub starts: &'a [u32],
    pub bases: &'a [u8],
    pub scales: &'a [u8],
    /// The three frequent exponents, in a byte each.
    pub frequent: u32,
    /// The panels of a row.
    pub count: usize,
    pub kind: u32,
    pub paired: bool,
}

/// A lane's words of two panels.
#[derive(Clone, Copy)]
pub struct Two {
    near: [[u32; 2]; 2],
    exponents: [u32; 2],
}

impl Two {
    pub const NONE: Self = Self { near: [[0; 2]; 2], exponents: [0; 2] };
}

/// The panels of a row's group `which`.
#[inline(always)]
pub fn group(count: usize, which: usize) -> (usize, usize) {
    let pairs = count / 2;
    (pairs * which / 4 * 2, if which == 3 { count } else { pairs * (which + 1) / 4 * 2 })
}

impl Weights<'_> {
    /// Loads a lane's words of panel `p` and the next one, as far as they are before `end`. The row begins at `row`. With
    /// `FAST` both are there and paired.
    #[inline(always)]
    pub fn load<const FAST: bool>(&self, row: usize, p: usize, end: usize, lane: usize, policy: u64) -> Two {
        let at = row + p * PANEL;
        if FAST || self.paired && p + 1 < end && p + 1 < self.count {
            let [a, b, c, d] = four_passing(self.panels, at + 4 * lane, policy);
            let exponents = two_passing(self.panels, at + 2 * EXPONENTS + 2 * lane, policy);
            return Two { near: [[a, b], [c, d]], exponents };
        }
        let mut it = Two::NONE;
        if p < end {
            it.near[0] = two_passing(self.panels, at + 2 * lane, policy);
            it.exponents[0] = word_passing(self.panels, at + EXPONENTS + lane, policy)[0];
        }
        if p + 1 < end {
            it.near[1] = two_passing(self.panels, at + PANEL + 2 * lane, policy);
            it.exponents[1] = word_passing(self.panels, at + PANEL + EXPONENTS + lane, policy)[0];
        }
        it
    }

    /// Where the scales of an output begin, and what is added to each. `lane` / 4 is the output's place in the row.
    #[inline(always)]
    pub fn scales_of(&self, output: usize, lane: usize) -> (usize, u32) {
        if self.kind == BLOCKS {
            (output / 32 * self.count * 2, 0)
        } else if self.kind == STEPS {
            ((output + lane / 4) * self.count, self.bases[output + lane / 4] as u32)
        } else {
            ((output + lane / 4) * self.count * 2, 0)
        }
    }

    /// The four scales of the weights of panel `p` and the next one, or two of them unless `both`.
    #[inline(always)]
    fn four_scales(&self, (from, base): (usize, u32), p: usize, both: bool) -> u32 {
        if self.kind == STEPS {
            let two = |it: u8| base + (it as u32 & 15) | base + (it as u32 >> 4) << 8;
            let low = two(self.scales[from + p]);
            return if both { low | two(self.scales[from + p + 1]) << 16 } else { low };
        }
        if both { four_bytes(self.scales, from + 2 * p) } else { two_bytes(self.scales, from + 2 * p) }
    }
}

/// Two bytes at an even address.
#[inline(always)]
fn two_bytes(from: &[u8], at: usize) -> u32 {
    let two = &from[at..at + 2];
    assert!(two.as_ptr() as usize % 2 == 0);
    // SAFETY: checked above.
    unsafe { *(two.as_ptr() as *const u16) as u32 }
}

/// Four bytes at an even address.
#[inline(always)]
fn four_bytes(from: &[u8], at: usize) -> u32 {
    let four = &from[at..at + 4];
    if four.as_ptr() as usize % 4 == 0 {
        // SAFETY: checked above.
        unsafe { *(four.as_ptr() as *const u32) }
    } else {
        two_bytes(from, at) | two_bytes(from, at + 2) << 16
    }
}

/// Bytes as words. They have to begin at a multiple of 4.
#[inline(always)]
pub fn as_words(it: &[u8]) -> &[u32] {
    assert!(it.as_ptr() as usize % 4 == 0);
    // SAFETY: checked above, and any bits are a u32.
    unsafe { core::slice::from_raw_parts(it.as_ptr() as *const u32, it.len() / 4) }
}

/// A warp's extra exponents, as they come to shared memory: all those of a row, or 256 words of them at a time, which
/// follow each other in a circle.
#[derive(Clone, Copy)]
pub struct Extra<'a> {
    from: &'a [u32],
    /// The warp's shared memory: `room` words.
    at: *mut u32,
    room: usize,
    skip: usize,
    mask: usize,
    /// In a circle: how many parts of 32 words have been overwritten, and the lane's words of the next two parts.
    turn: usize,
    next: [u32; 2],
}

/// The parts of the circle, and the words of one.
const PARTS: usize = 8;
const PART: usize = 32;

impl<'a> Extra<'a> {
    pub fn none(at: *mut u32, room: usize) -> Self {
        Self { from: &[], at, room, skip: 0, mask: usize::MAX, turn: 0, next: [0; 2] }
    }

    /// Starts to copy the words from `start` to `end`. Lanes 0 to 2 put a zero word each behind them. `BulkEscReader::issue`.
    #[inline(always)]
    pub fn ask(from: &'a [u32], at: *mut u32, room: usize, start: u32, end: u32, lane: usize, policy: u64) -> Self {
        let mut it = Self::none(at, room);
        let (start, end) = (start as usize, end as usize);
        if start == end {
            if lane < 3 {
                assert!(lane < room);
                unsafe { *at.add(lane) = 0 };
            }
            unsafe { cp_async_commit_group() };
            return it;
        }
        let first = start / 4 * 4;
        assert!(start < end && end <= from.len() && end - first + 3 <= room);
        let count = end - first;
        it.skip = start - first;
        let mut base = 0;
        while base < count {
            each!(J in [0 1 2 3] {
                let i = base + lane * 4 + J * 128;
                if i + 4 <= count {
                    // SAFETY: both places are inside, and no other thread touches the one in shared memory until `join`.
                    unsafe { cp_async_ca_16(at.add(i), from.as_ptr().add(first + i)) };
                }
            });
            base += 512;
        }
        unsafe { cp_async_commit_group() };
        if lane < 3 {
            let rest = count / 4 * 4 + lane;
            if rest < count {
                unsafe { *at.add(rest) = word_passing(from, first + rest, policy)[0] };
            }
            unsafe { *at.add(count + lane) = 0 };
        }
        it
    }

    /// Waits for the copies of `ask`.
    #[inline(always)]
    pub fn join(&self) {
        unsafe { cp_async_wait_all() };
        warp::sync_mask(u32::MAX);
    }

    /// A lane's word of a part.
    #[inline(always)]
    fn fetch(&self, part: usize, lane: usize, policy: u64) -> u32 {
        let at = part * PART + lane;
        if at < self.from.len() { word_passing(self.from, at, policy)[0] } else { 0 }
    }

    /// Fills the circle with the first of the words from `start` to `end`. `RingEscReader::begin`.
    #[inline(always)]
    pub fn begin(from: &'a [u32], at: *mut u32, room: usize, start: u32, end: u32, lane: usize, policy: u64) -> Self {
        assert!(PARTS * PART <= room);
        let mut it = Self::none(at, room);
        it.from = &from[start as usize..end as usize];
        it.mask = PARTS * PART - 1;
        let mut words = [0; PARTS];
        each!(K in [0 1 2 3 4 5 6 7] { words[K] = it.fetch(K, lane, policy); });
        it.next = [it.fetch(PARTS, lane, policy), it.fetch(PARTS + 1, lane, policy)];
        each!(K in [0 1 2 3 4 5 6 7] { unsafe { *at.add(K * PART + lane) = words[K] }; });
        warp::sync_mask(u32::MAX);
        it
    }

    /// 64 bits from bit `place` on.
    #[inline(always)]
    fn bits(&self, place: u32) -> [u32; 2] {
        let at = self.skip + (place / 32) as usize;
        assert!(at + 2 < self.room || self.mask < self.room);
        // SAFETY: checked above. The words are in shared memory that the whole block has.
        let word = |k: usize| unsafe { *self.at.add(at + k & self.mask) };
        let (a, b, c) = (word(0), word(1), word(2));
        [funnel(a, b, place & 31), funnel(b, c, place & 31)]
    }

    /// Overwrites the parts that lie before bit `place`. All lanes have the same one.
    #[inline(always)]
    fn advance(&mut self, place: u32, lane: usize, policy: u64) {
        let now = place as usize / (PART * 32);
        if now <= self.turn {
            return;
        }
        warp::sync_mask(u32::MAX);
        while now > self.turn {
            unsafe { *self.at.add(self.turn % PARTS * PART + lane) = self.next[0] };
            self.next = [self.next[1], self.fetch(self.turn + PARTS + 2, lane, policy)];
            self.turn += 1;
        }
        warp::sync_mask(u32::MAX);
    }
}

/// Which of the 16 exponents are among the extra ones: a bit for each, two bits apart.
#[inline(always)]
fn extras(exponents: u32) -> u32 {
    exponents & exponents >> 1 & 0x5555_5555
}

/// Where each panel's extra exponents of this lane begin, in bits. The lanes' follow each other. `now` moves past them.
#[inline(always)]
fn places(exponents: [u32; 2], both: bool, now: &mut u32) -> [u32; 2] {
    let second = if both { extras(exponents[1]).count_ones() } else { 0 };
    let own = extras(exponents[0]).count_ones() | second << 16;
    let lane = warp::lane_id();
    let mut sum = own;
    each!(FAR in [1 2 4 8 16] {
        let before = warp::shuffle_up(sum, FAR as u32);
        if lane >= FAR as u32 {
            sum += before;
        }
    });
    let before = sum - own;
    let all = warp::redux_sync_add(u32::MAX, own);
    let first = *now + 4 * (before & 0xFFFF);
    *now += 4 * (all & 0xFFFF);
    let second = *now + 4 * (before >> 16);
    *now += 4 * (all >> 16);
    [first, second]
}

/// A lane's 16 weights as four words of codes: `lane_decode_prism`.
#[inline(always)]
fn unpack(near: [u32; 2], exponents: u32, [low, high]: [u32; 2], frequent: u32) -> [u32; 4] {
    const BEFORE: [u32; 4] = [0, 0x1111, 0x1111_1111, 0x1111_5555];
    let extra = extras(exponents);
    let mut out = [0; 4];
    each!(M in [0 1 2 3] {
        let shift = 16 * (M as u32 % 2) + 2 * (M as u32 / 2);
        let own = extra >> shift & 0x1111;
        let choose = (exponents >> shift & 0x3333) + (own * 7 & own.wrapping_mul(0x1111));
        let value = if M == 0 {
            low
        } else {
            let before = (extra & BEFORE[M]).count_ones();
            funnel(if M >= 2 && before >= 8 { high } else { low }, high, 4 * before & 31)
        };
        let own = cuda_device::prmt::prmt(value, value >> 4, 0x5140) & 0x0F0F_0F0F;
        let it = near[M / 2] >> (4 * (M as u32 % 2));
        out[M] = it & 0x0707_0707 | cuda_device::prmt::prmt(frequent, own, choose) << 3 | it << 4 & 0x8080_8080;
    });
    out
}

/// A lane's weights of two panels.
#[inline(always)]
pub fn decode(it: &Two, extra: &mut Extra, now: &mut u32, both: bool, frequent: u32, policy: u64) -> [[u32; 4]; 2] {
    let [first, second] = places(it.exponents, both, now);
    let a = unpack(it.near[0], it.exponents[0], extra.bits(first), frequent);
    let b = if both { unpack(it.near[1], it.exponents[1], extra.bits(second), frequent) } else { [0; 4] };
    if extra.mask != usize::MAX {
        extra.advance(*now, warp::lane_id() as usize, policy);
    }
    [a, b]
}

/// Rows of the input that a warp reads right from where they are: up to 16, or 8 with `EIGHT`.
#[derive(Clone, Copy)]
pub struct Direct<'a> {
    x: &'a [u32],
    x_scale: &'a [u8],
    scale_words: &'a [u32],
    weights: Weights<'a>,
    weight_words: &'a [u32],
    /// Where this lane's rows begin, and whether they are there.
    rows: [usize; 2],
    there: [bool; 2],
    /// Where the scales of the row begin whose scales this lane has, and whether it has any.
    scales: usize,
    scaled: bool,
    of_weights: (usize, u32),
}

impl<'a> Direct<'a> {
    /// `stride` and `skip` are the bytes from one row to the next, and those before the group's part of it.
    #[inline(always)]
    pub fn new<const FAST: bool, const EIGHT: bool>(
        x: &'a [u32], x_scale: &'a [u8], weights: Weights<'a>, first_row: usize, count: usize, output: usize, stride: usize,
        skip: usize, lane: usize,
    ) -> Self {
        let (g, t) = (lane / 4, lane % 4);
        let odd = lane % 2 == 1;
        let there = [g < count, !EIGHT && g + 8 < count];
        let scaled = if EIGHT { there[0] && !odd } else if odd { there[1] } else { there[0] };
        let row = |k: usize| first_row + if there[k] { g + 8 * k } else { 0 };
        let begin = |k: usize| (row(k) * stride + skip) / 4 + t;
        let scales = row(if EIGHT { 0 } else { odd as usize }) * (stride / 32) + skip / 32;
        let of_weights = weights.scales_of(output, lane);
        let none: &[u32] = &[];
        let (scale_words, weight_words) = if FAST { (as_words(x_scale), as_words(weights.scales)) } else { (none, none) };
        assert!(!FAST || scales % 4 == 0 && of_weights.0 % 4 == 0);
        let rows = [begin(0), if EIGHT { 0 } else { begin(1) }];
        Self { x, x_scale, scale_words, weights, weight_words, rows, there, scales, scaled, of_weights }
    }

    /// The four scales of the lane's row of the input.
    #[inline(always)]
    fn four_scales<const FAST: bool>(&self, p: usize, both: bool) -> u32 {
        if !self.scaled {
            return ONES;
        }
        if FAST {
            return self.scale_words[self.scales / 4 + p / 2];
        }
        if both {
            four_bytes(self.x_scale, self.scales + 2 * p)
        } else {
            two_bytes(self.x_scale, self.scales + 2 * p) | ONES << 16
        }
    }

    /// Adds the products of panel `p` and the next one.
    #[inline(always)]
    pub fn add<const FAST: bool, const EIGHT: bool>(
        &self, mut sums: [f32; 4], w: [[u32; 4]; 2], p: usize, both: bool,
    ) -> [f32; 4] {
        let of_x = self.four_scales::<FAST>(p, both);
        let of_w = if FAST {
            self.weight_words[self.of_weights.0 / 4 + p / 2]
        } else {
            self.weights.four_scales(self.of_weights, p, both)
        };
        let from = [self.rows[0] + p * 16, self.rows[1] + p * 16];
        let last = if both { 28 } else { 12 };
        assert!(!self.there[0] || from[0] + last < self.x.len());
        assert!(EIGHT || !self.there[1] || from[1] + last < self.x.len());
        // SAFETY: checked above for the rows that are there, and `at` is at most `last`.
        let word = |k: usize, at: usize| if self.there[k] { unsafe { *self.x.get_unchecked(from[k] + at) } } else { 0 };
        each!(K in [0 1 2 3] {
            if K < 2 || both {
                let x = if EIGHT {
                    [word(0, 8 * K), 0, word(0, 8 * K + 4), 0]
                } else {
                    [word(0, 8 * K), word(1, 8 * K), word(0, 8 * K + 4), word(1, 8 * K + 4)]
                };
                let w = [w[K / 2][K % 2 * 2], w[K / 2][K % 2 * 2 + 1]];
                sums = unsafe { mma_codes(sums, x, w, of_x >> (8 * K) & 255, of_w >> (8 * K) & 255) };
            }
        });
        sums
    }
}

/// Writes two results that follow each other, as bf16 or as f32. `y` has words of either.
#[inline(always)]
pub fn write_two(y: &mut DisjointSlice<u32>, bf16: bool, at: usize, a: f32, b: f32) {
    if bf16 {
        put!(y, at / 2, convert::cvt_bf16x2_f32(a, b));
    } else {
        put!(y, at, a.to_bits());
        put!(y, at + 1, b.to_bits());
    }
}

/// Turns pairs of the results by the angles of their rows' positions, if they are among the last 64 of a head.
#[derive(Clone, Copy)]
pub struct Turn<'a> {
    pub positions: &'a [i32],
    pub frequencies: &'a [f32],
    pub head: usize,
}

impl Turn<'_> {
    /// The pair of `row` at `column`, rounded to bf16, turned and rounded again. `place` is the pair's place in its head,
    /// and `frequency` its own.
    #[inline(always)]
    fn turned(&self, a: f32, b: f32, row: usize, frequency: f32) -> u32 {
        let round = |it: f32| convert::bf16_to_f32(convert::f32_to_bf16_rne(it));
        let (a, b) = (round(a), round(b));
        let (sine, cosine) = sine_and_cosine(self.positions[row] as f32 * frequency);
        convert::cvt_bf16x2_f32(cosine.mul_add(a, -(sine * b)), cosine.mul_add(b, sine * a))
    }

    /// Writes a lane's four results: `store_tile16_rope_bf16`.
    #[inline(always)]
    pub fn write<const EIGHT: bool>(
        &self, y: &mut DisjointSlice<u32>, sums: [f32; 4], first_row: usize, rows: usize, column: usize, stride: usize,
        skip: usize, g: usize,
    ) {
        let place = column & (self.head - 1);
        let turns = place >= self.head - 64;
        let frequency = if turns { self.frequencies[(place - (self.head - 64)) / 2] } else { 0.0 };
        each!(K in [0 1] {
            if (K == 0 || !EIGHT) && g + 8 * K < rows {
                let (a, b) = (sums[2 * K], sums[2 * K + 1]);
                let row = first_row + g + 8 * K;
                let two = if turns { self.turned(a, b, row, frequency) } else { convert::cvt_bf16x2_f32(a, b) };
                put!(y, (row * stride + skip + column) / 2, two);
            }
        });
    }
}

/// Says in a flag that all blocks have finished: `signal_done_flag_cta`.
#[inline(always)]
pub fn flag_when_all_done(arrived: &[DeviceAtomicU32], flag: &[DeviceAtomicU32], thread: usize) {
    if arrived.is_empty() || flag.is_empty() {
        return;
    }
    thread::sync_threads();
    fence::threadfence();
    if thread == 0 {
        let blocks = thread::gridDim_x() * thread::gridDim_y() * thread::gridDim_z();
        if arrived[0].fetch_add(1, AcqRel) + 1 == blocks {
            arrived[0].store(0, Relaxed);
            flag[0].store(1, Release);
        }
    }
}

/// `z2b_mxfp8_decode_seq16_kernel` (ds41_z2b_mxfp8_cuda.cuh:822): a warp multiplies up to 16 rows, or 8, with eight
/// outputs. `room` words of shared memory take the extra exponents, 648 or 1608 as the row with the most of them needs.
/// With `turning` it is 256 words, which take one group after another. The fast ones want paired panels of an even number,
/// scales for 32 x 32 weights and no `turning`. The original has templates for `bf16`, `early`, `room` and `paired`.
macro_rules! few {
    ($name:ident, fast $fast:literal, eight $eight:literal) => {
        #[cuda_module]
        mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(32, 16)]
            #[launch_contract(domain = 3, coordinates = u32, block = (32, 1, 1))]
            pub fn $name(
                x: &[u32], x_scale: &[u8], panels: &[u32], extra: &[u32], starts: &[u32], bases: &[u8], scales: &[u8],
                frequent: u32, k: u32, kind: u32, paired: bool, mut y: DisjointSlice<u32>, bf16: bool, m: u32, n: u32,
                x_stride: u32, x_group: u32, y_stride: u32, y_group: u32, room: u32, turning: bool, early: bool,
                control: &[Control], ring: &[State], waves: &[Waves], slab: &[Word<u8>], layout: u32, op: u32, flags: u32,
                direct: bool,
            ) {
                let _ = launch;
                let w = Weights { panels, extra, starts, bases, scales, frequent, count: k as usize / 64, kind, paired };
                let out = Out::new(control, ring, waves, slab, layout, op, flags, direct);
                let (m, n, room) = (m as usize, n as usize, room as usize);
                let (x_stride, y_stride) = (x_stride as usize, y_stride as usize);
                let of_group = thread::blockIdx_z() as usize;
                let first_row = thread::blockIdx_y() as usize * 16;
                let column = thread::blockIdx_x() as usize * 8;
                let thread = thread::threadIdx_x() as usize;
                if first_row >= m || column >= n {
                    wait_for_kernel(early);
                    if first_row >= m && (column < n || direct) {
                        out.done(column, m, y_stride, thread);
                    }
                    start_next_kernel(early);
                    return;
                }
                let rows = (m - first_row).min(16);
                let output = of_group * n + column;
                let row = output / 8;
                let (first, group_of) = (row * w.count * PANEL, row * 4);
                let policy = evict_first();
                let it = Direct::new::<$fast, $eight>(x, x_scale, w, first_row, rows, output, x_stride,
                    of_group * x_group as usize, thread);
                let shared = DynamicSharedArray::<u32, 16>::get();
                let mut sums = [0.0f32; 4];
                let mut now = 0u32;

                // Two pairs of panels at a time. The next ones are loaded before the products of these.
                macro_rules! pairs {
                    ($some:ident, $more:ident, $words:ident, $from:expr, $to:expr, |$at:ident| $jump:expr) => {
                        let (from, to) = ($from, $to);
                        let mut p = from;
                        while p < to {
                            pairs!(@one $some, $words, p, to, |$at| $jump);
                            if p + 2 < to {
                                pairs!(@one $more, $words, p + 2, to, |$at| $jump);
                            }
                            p += 4;
                        }
                    };
                    (@one $some:ident, $words:ident, $p:expr, $to:ident, |$at:ident| $jump:expr) => {
                        let $at = $p;
                        $jump;
                        let both = $fast || $at + 1 < $to;
                        let codes = decode(&$some, &mut $words, &mut now, both, frequent, policy);
                        if $at + 4 < $to {
                            $some = w.load::<$fast>(first, $at + 4, $to, thread, policy);
                        }
                        sums = it.add::<$fast, $eight>(sums, codes, $at, both);
                    };
                }
                if $fast || !turning {
                    let of = [starts[group_of], starts[group_of + 1], starts[group_of + 2], starts[group_of + 3],
                        starts[group_of + 4]];
                    let mut words = Extra::ask(extra, shared, room, of[0], of[4], thread, policy);
                    let mut some = w.load::<$fast>(first, 0, w.count, thread, policy);
                    let mut more = Two::NONE;
                    if 2 < w.count {
                        more = w.load::<$fast>(first, 2, w.count, thread, policy);
                    }
                    wait_for_kernel(early);
                    words.join();
                    let jump = Jumps::new(w.count, of);
                    pairs!(some, more, words, 0, w.count, |at| jump.take(at, &mut now));
                } else {
                    let mut waited = false;
                    let mut which = 0;
                    while which < 4 {
                        let (from, to) = group(w.count, which);
                        if from < to {
                            let (start, end) = (starts[group_of + which], starts[group_of + which + 1]);
                            let mut some = w.load::<$fast>(first, from, to, thread, policy);
                            let mut more = Two::NONE;
                            if from + 2 < to {
                                more = w.load::<$fast>(first, from + 2, to, thread, policy);
                            }
                            let mut words = Extra::begin(extra, shared, room, start, end, thread, policy);
                            if !waited {
                                wait_for_kernel(early);
                                waited = true;
                            }
                            now = 0;
                            pairs!(some, more, words, from, to, |at| ());
                        }
                        which += 1;
                    }
                    if !waited {
                        wait_for_kernel(early);
                    }
                }

                if !out.counts() {
                    start_next_kernel(early);
                }
                if !bf16 {
                    out.wait();
                }
                out.write::<$eight>(&mut y, bf16, sums, first_row, rows, m, column + thread % 4 * 2, y_stride,
                    of_group * y_group as usize, thread / 4);
                if out.counts() {
                    out.done(column, m, y_stride, thread);
                    start_next_kernel(early);
                }
            }
        }
    };
}
few!(few_8, fast true, eight true);
few!(few_16, fast true, eight false);
few!(few_8_any, fast false, eight true);
few!(few_16_any, fast false, eight false);

/// Where the extra exponents of a row's second to fourth group of panels begin, in bits.
#[derive(Clone, Copy)]
pub struct Jumps {
    panels: [usize; 3],
    bits: [u32; 3],
}

impl Jumps {
    #[inline(always)]
    pub fn new(count: usize, of: [u32; 5]) -> Self {
        let mut it = Self { panels: [0; 3], bits: [0; 3] };
        each!(K in [0 1 2] {
            it.panels[K] = count / 2 * (K + 1) / 4 * 2;
            it.bits[K] = 32 * (of[K + 1] - of[0]);
        });
        it
    }

    /// Moves `now` to the group that begins with panel `p`, if one does.
    #[inline(always)]
    pub fn take(&self, p: usize, now: &mut u32) {
        each!(K in [0 1 2] {
            if p == self.panels[K] {
                *now = self.bits[K];
            }
        });
    }
}
