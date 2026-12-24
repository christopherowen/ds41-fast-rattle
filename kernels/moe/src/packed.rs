//! Layers whose weights are packed e4m3 codes with block scales. See include/ds41_z2b_mxfp8.hpp of ds41-fast.
//!
//! Eight outputs make a row of panels, each with 64 inputs in 96 words. Lane 4g+t has 16 of an output's weights: their
//! signs and mantissas in two words, and in a third one two bits for each exponent. These choose one of the three most
//! frequent exponents, or say that it is among the `extra` ones, which follow each other in four bits. A row has four
//! groups of panels, whose first words among the `extra` ones are in `starts`. If the panels are `paired`, two of them
//! have their words side by side, so that one load gets both. `kind` says how the scales are stored.

use crate::linear::{add_eight, total};
use crate::ring::{Control, State};
use crate::span::Word;
use crate::tools::{words as four_words, *};
use crate::wire::{Out, Waves};
use crate::{each, twins};
use cuda_device::async_copy::{
    cp_async_ca_16, cp_async_cg_16, cp_async_commit_group, cp_async_wait_all, cp_async_wait_group,
};
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32};
use cuda_device::wmma::ldmatrix_x4;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, SpaceLayout, convert, cuda_module, fence, kernel, launch_bounds,
    launch_contract, programmatic_dependent_launch, thread, warp,
};
use ds41_common::{Grid, HIDDEN, inverse, put};

/// The words of a panel, and where its exponents' bits begin.
const PANEL: usize = 96;
const EXPONENTS: usize = 64;

/// How the scales of the weights are stored: one for 32 x 32 weights, one for 32 inputs of each output, or four bits
/// for these that are added to the output's base.
const BLOCKS: u32 = 1;
const STEPS: u32 = 3;

/// What a kernel knows of its weights before it runs: nothing, or that the panels are paired and that 32 x 32 weights
/// share a scale. Then their number is odd, or it is even and the scales of the input begin at multiples of 4.
const ANY: u32 = 0;
const ODD: u32 = 1;
const EVEN: u32 = 2;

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
    /// Loads a lane's words of panel `p` and the next one, as far as they are before `end`. The row begins at `row`.
    #[inline(always)]
    pub fn load<const SHAPE: u32>(&self, row: usize, p: usize, end: usize, lane: usize, policy: u64) -> Two {
        let at = row + p * PANEL;
        if SHAPE == EVEN || (SHAPE == ODD || self.paired) && p + 1 < end && p + 1 < self.count {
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
    pub fn scales_of<const SHAPE: u32>(&self, output: usize, lane: usize) -> (usize, u32) {
        if SHAPE != ANY || self.kind == BLOCKS {
            (output / 32 * self.count * 2, 0)
        } else if self.kind == STEPS {
            ((output + lane / 4) * self.count, self.bases[output + lane / 4] as u32)
        } else {
            ((output + lane / 4) * self.count * 2, 0)
        }
    }

    /// The four scales of the weights of panel `p` and the next one, or two of them unless `both`.
    #[inline(always)]
    fn four_scales<const SHAPE: u32>(&self, (from, base): (usize, u32), p: usize, both: bool) -> u32 {
        if SHAPE == EVEN {
            return as_words(self.scales)[from / 4 + p / 2];
        }
        if SHAPE == ANY && self.kind == STEPS {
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
    let four = from[at..at + 4].as_ptr();
    assert!(four as usize % 2 == 0);
    // SAFETY: checked above.
    unsafe {
        if four as usize % 4 == 0 {
            *(four as *const u32)
        } else {
            let two = four as *const u16;
            *two as u32 | (*two.add(1) as u32) << 16
        }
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

    /// Starts to copy the words from `start` to `end`. Lanes 0 to 2 put a zero word each behind them.
    /// `BulkEscReader::issue`.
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
                    // SAFETY: both places are inside, and no other thread touches the one in shared memory until
                    // `join`.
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

    /// What another warp has asked for. The block has to wait for the copies.
    #[inline(always)]
    pub fn beside(at: *mut u32, room: usize, start: u32, end: u32) -> Self {
        let mut it = Self::none(at, room);
        it.skip = if start == end { 0 } else { start as usize % 4 };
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
    weights: Weights<'a>,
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
    pub fn new<const SHAPE: u32, const EIGHT: bool>(
        x: &'a [u32], x_scale: &'a [u8], weights: Weights<'a>, first_row: usize, count: usize, output: usize,
        stride: usize, skip: usize, lane: usize,
    ) -> Self {
        let (g, t) = (lane / 4, lane % 4);
        let odd = lane % 2 == 1;
        let there = [g < count, !EIGHT && g + 8 < count];
        let scaled = if EIGHT {
            there[0] && !odd
        } else if odd {
            there[1]
        } else {
            there[0]
        };
        let row = |k: usize| first_row + if there[k] { g + 8 * k } else { 0 };
        let begin = |k: usize| (row(k) * stride + skip) / 4 + t;
        let scales = row(if EIGHT { 0 } else { odd as usize }) * (stride / 32) + skip / 32;
        let of_weights = weights.scales_of::<SHAPE>(output, lane);
        assert!(SHAPE != EVEN || scales % 4 == 0 && of_weights.0 % 4 == 0);
        let rows = [begin(0), if EIGHT { 0 } else { begin(1) }];
        Self { x, x_scale, weights, rows, there, scales, scaled, of_weights }
    }

    /// The four scales of the lane's row of the input.
    #[inline(always)]
    fn four_scales<const SHAPE: u32>(&self, p: usize, both: bool) -> u32 {
        if !self.scaled {
            return ONES;
        }
        if SHAPE == EVEN {
            return as_words(self.x_scale)[self.scales / 4 + p / 2];
        }
        if both {
            four_bytes(self.x_scale, self.scales + 2 * p)
        } else {
            two_bytes(self.x_scale, self.scales + 2 * p) | ONES << 16
        }
    }

    /// Adds the products of panel `p` and the next one.
    #[inline(always)]
    pub fn add<const SHAPE: u32, const EIGHT: bool>(
        &self, mut sums: [f32; 4], w: [[u32; 4]; 2], p: usize, both: bool,
    ) -> [f32; 4] {
        let of_x = self.four_scales::<SHAPE>(p, both);
        let of_w = self.weights.four_scales::<SHAPE>(self.of_weights, p, both);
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

/// Turns pairs of the results by the angles of their rows' positions, if they are among the last 64 of a head.
#[derive(Clone, Copy)]
pub struct Turn<'a> {
    pub positions: &'a [i32],
    pub frequencies: &'a [f32],
    pub head: usize,
}

impl Turn<'_> {
    /// The pair of `row` at `column`, rounded to bf16, turned and rounded again. `place` is the pair's place in its
    /// head, and `frequency` its own.
    #[inline(always)]
    fn turned(&self, a: f32, b: f32, row: usize, frequency: f32) -> u32 {
        let round = |it: f32| convert::bf16_to_f32(convert::f32_to_bf16_rne(it));
        let (a, b) = (round(a), round(b));
        let (sine, cosine) = sine_and_cosine(self.positions[row] as f32 * frequency);
        convert::cvt_bf16x2_f32(cosine.mul_add(a, -(sine * b)), cosine.mul_add(b, sine * a))
    }

    /// Writes a lane's four results: `store_tile16_rope_bf16`.
    #[inline(always)]
    pub fn write<const EIGHT: bool, Space: SpaceLayout>(
        &self, y: &mut DisjointSlice<u32, Space>, sums: [f32; 4], first_row: usize, rows: usize, column: usize,
        stride: usize, skip: usize, g: usize,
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
        let blocks = thread::gridDim_x() * thread::gridDim_y();
        if arrived[0].fetch_add(1, AcqRel) + 1 == blocks {
            arrived[0].store(0, Relaxed);
            flag[0].store(1, Release);
        }
    }
}

/// Goes through a lane's panels, two pairs at a time. The next ones are loaded before these are used.
macro_rules! pairs {
    (
        $w:ident $shape:ident at $first:ident, [$some:ident $more:ident], $words:ident, $now:ident, $lane:ident,
        $policy:ident,
        $from:expr, $to:expr, |$at:ident| $jump:expr, |$codes:ident, $both:ident| $use:expr
    ) => {
        let (from, to) = ($from, $to);
        let mut p = from;
        while p < to {
            pairs!(@one $w $shape $first $some $words $now $lane $policy, p, to, |$at| $jump, |$codes, $both| $use);
            if p + 2 < to {
                pairs!(@one $w $shape $first $more $words $now $lane $policy, p + 2, to,
                    |$at| $jump, |$codes, $both| $use);
            }
            p += 4;
        }
    };
    (
        @one $w:ident $shape:ident $first:ident $some:ident $words:ident $now:ident $lane:ident $policy:ident, $p:expr,
        $to:ident,
        |$at:ident| $jump:expr, |$codes:ident, $both:ident| $use:expr
    ) => {
        let $at = $p;
        $jump;
        let $both = $shape == EVEN || $at + 1 < $to;
        let $codes = decode(&$some, &mut $words, &mut $now, $both, $w.frequent, $policy);
        if $at + 4 < $to {
            $some = $w.load::<$shape>($first, $at + 4, $to, $lane, $policy);
        }
        $use;
    };
}

/// `z2b_mxfp8_decode_seq16_kernel` (ds41_z2b_mxfp8_cuda.cuh:822): a warp multiplies up to 16 rows, or 8, with eight
/// outputs. `room` words of shared memory take the extra exponents, 648 or 1608 as the row with the most of them needs.
/// With `turning` it is 256 words, which take one group after another. The fast ones want paired panels of an even
/// number, scales for 32 x 32 weights, and no `turning`. The original has templates for `bf16`, `room` and `paired`.
macro_rules! few {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, $shape:ident, eight $eight:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(32, 16)]
            // One group along y: each has blocks for its rows, and only the launch says how many groups there are.
            #[launch_contract(
                domain = 2, coordinates = u32, block = (32, 1, 1), dynamic_shared_range = (1024, 6432),
                requires = (n <= 8 * grid.x, m <= 16 * grid.y),
            )]
            pub fn $name(
                x: &[u32], x_scale: &[u8], panels: &[u32], extra: &[u32], starts: &[u32], bases: &[u8], scales: &[u8],
                frequent: u32, k: u32, kind: u32, paired: bool, mut y: DisjointSlice<u32, Grid>, bf16: bool, m: u32,
                n: u32,
                x_stride: u32, x_group: u32, y_stride: u32, y_group: u32, room: u32, turning: bool,
                control: &[Control], ring: &[State], waves: &[Waves], slab: &[Word<u8>], layout: u32, op: u32,
                flags: u32,
                direct: bool,
            ) {
                const EARLY: bool = $early;
                let _ = launch;
                let w = Weights { panels, extra, starts, bases, scales, frequent, count: k as usize / 64, kind,
                    paired };
                let out = Out::new(control, ring, waves, slab, layout, op, flags, direct);
                let (m, n, room) = (m as usize, n as usize, room as usize);
                let (x_stride, y_stride) = (x_stride as usize, y_stride as usize);
                let (tile, of_group) = tile_and_group(m.div_ceil(16));
                let first_row = tile * 16;
                let column = thread::blockIdx_x() as usize * 8;
                let thread = thread::threadIdx_x() as usize;
                if column >= n {
                    wait_for_kernel(EARLY);
                    start_next_kernel(EARLY);
                    return;
                }
                let rows = (m - first_row).min(16);
                let output = of_group * n + column;
                let row = output / 8;
                let (first, group_of) = (row * w.count * PANEL, row * 4);
                let policy = evict_first();
                let it = Direct::new::<$shape, $eight>(x, x_scale, w, first_row, rows, output, x_stride,
                    of_group * x_group as usize, thread);
                let shared = DynamicSharedArray::<u32, 16>::get();
                let mut sums = [0.0f32; 4];
                let mut now = 0u32;

                if $shape == EVEN || !turning {
                    let of = [starts[group_of], starts[group_of + 1], starts[group_of + 2], starts[group_of + 3],
                        starts[group_of + 4]];
                    let mut words = Extra::ask(extra, shared, room, of[0], of[4], thread, policy);
                    let mut some = w.load::<$shape>(first, 0, w.count, thread, policy);
                    let mut more = Two::NONE;
                    if 2 < w.count {
                        more = w.load::<$shape>(first, 2, w.count, thread, policy);
                    }
                    wait_for_kernel(EARLY);
                    words.join();
                    let jump = Jumps::new(w.count, of);
                    pairs!(w $shape at first, [some more], words, now, thread, policy, 0, w.count,
                        |at| jump.take(at, &mut now),
                        |codes, both| sums = it.add::<$shape, $eight>(sums, codes, at, both));
                } else {
                    let mut waited = false;
                    let mut which = 0;
                    while which < 4 {
                        let (from, to) = group(w.count, which);
                        if from < to {
                            let (start, end) = (starts[group_of + which], starts[group_of + which + 1]);
                            let mut some = w.load::<$shape>(first, from, to, thread, policy);
                            let mut more = Two::NONE;
                            if from + 2 < to {
                                more = w.load::<$shape>(first, from + 2, to, thread, policy);
                            }
                            let mut words = Extra::begin(extra, shared, room, start, end, thread, policy);
                            if !waited {
                                wait_for_kernel(EARLY);
                                waited = true;
                            }
                            now = 0;
                            pairs!(w $shape at first, [some more], words, now, thread, policy, from, to,
                                |at| (), |codes, both| sums = it.add::<$shape, $eight>(sums, codes, at, both));
                        }
                        which += 1;
                    }
                    if !waited {
                        wait_for_kernel(EARLY);
                    }
                }

                if !out.counts() {
                    start_next_kernel(EARLY);
                }
                if !bf16 {
                    out.wait();
                }
                out.write::<$eight, _>(&mut y, bf16, sums, first_row, rows, m, column + thread % 4 * 2, y_stride,
                    of_group * y_group as usize, thread / 4);
                if out.counts() {
                    out.done(column, m, y_stride, thread);
                    start_next_kernel(EARLY);
                }
            }
        }
    };
}
twins!(few!(few_8 | few_8_early, EVEN, eight true));
twins!(few!(few_16 | few_16_early, EVEN, eight false));
twins!(few!(few_8_any | few_8_any_early, ANY, eight true));
twins!(few!(few_16_any | few_16_any_early, ANY, eight false));

/// Where the extra exponents of a row's second to fourth group of panels begin, in bits.
#[derive(Clone, Copy)]
pub struct Jumps {
    panels: [usize; 3],
    bits: [u32; 3],
}

impl Jumps {
    const NONE: Self = Self { panels: [usize::MAX; 3], bits: [0; 3] };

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

/// Rows of the input that a block's warps share. `skip` is the bytes of a row before the group's part.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub x: &'a [u128],
    pub scales: &'a [u8],
    pub first: usize,
    pub count: usize,
    pub stride: usize,
    pub skip: usize,
}

/// Two stages in shared memory with `ROWS` rows of two panels, and their scales, four of a row in a word.
#[derive(Clone, Copy)]
pub struct Stages<const ROWS: usize, const THREADS: usize> {
    pub x: *mut u32,
    pub scales: *mut u8,
}

impl<const ROWS: usize, const THREADS: usize> Stages<ROWS, THREADS> {
    /// Rows past the first `count` get zeros and scales of 1.
    #[inline(always)]
    fn fill(&self, count: usize, thread: usize) {
        let missing = ROWS - count;
        let mut at = thread;
        while at < missing * 8 {
            let to = (count * 8 + at) * 4;
            // SAFETY: `count` + `missing` rows are all.
            unsafe {
                *(self.x.add(to) as *mut u128) = 0;
                *(self.x.add(to + ROWS * 32) as *mut u128) = 0;
            }
            at += THREADS;
        }
        let mut at = thread;
        while at < missing * 4 {
            unsafe {
                *self.scales.add(count * 4 + at) = 127;
                *self.scales.add((ROWS + count) * 4 + at) = 127;
            }
            at += THREADS;
        }
    }

    /// Starts to copy panel `p` of the rows, and the next one if there are two, and loads their scales. A row's 16
    /// bytes are turned by its number, so that `ldmatrix` finds what it takes together in different banks.
    #[inline(always)]
    fn ask(&self, rows: &Rows, p: usize, which: usize, both: bool, thread: usize) {
        if both { self.ask_some::<8, 4>(rows, p, which, thread) } else { self.ask_some::<4, 2>(rows, p, which, thread) }
    }

    #[inline(always)]
    fn ask_some<const QUADS: usize, const SCALES: usize>(&self, rows: &Rows, p: usize, which: usize, thread: usize) {
        assert!(rows.count <= ROWS && which < 2);
        let mut at = thread;
        while at < rows.count * QUADS {
            let (row, column) = (at / QUADS, at % QUADS);
            let from = &rows.x[((rows.first + row) * rows.stride + rows.skip + p * 64) / 16 + column];
            let to = ((which * ROWS + row) * 8 + (column ^ row % 8)) * 4;
            // SAFETY: the place is inside, checked above, and no other thread touches it until the copies have arrived.
            unsafe { cp_async_cg_16(self.x.add(to), from as *const u128 as *const u32) };
            at += THREADS;
        }
        unsafe { cp_async_commit_group() };
        let mut at = thread;
        while at < rows.count * SCALES {
            let (row, k) = (at / SCALES, at % SCALES);
            let its = rows.scales[(rows.first + row) * (rows.stride / 32) + rows.skip / 32 + 2 * p + k];
            unsafe { *self.scales.add((which * ROWS + row) * 4 + k) = its };
            at += THREADS;
        }
    }

    /// Adds the products of a stage's rows. `tile` counts 16 of them.
    #[inline(always)]
    fn add(
        &self, mut sums: [f32; 4], w: [[u32; 4]; 2], of_w: u32, which: usize, tile: usize, lane: usize, both: bool,
    ) -> [f32; 4] {
        let g = lane / 4;
        let (row, scaled) = if ROWS == 8 { (lane % 8, g) } else { (lane % 16, if lane % 2 == 1 { g + 8 } else { g }) };
        let (row, scaled) = (which * ROWS + tile * 16 + row, which * ROWS + tile * 16 + scaled);
        // SAFETY: `which` is 0 or 1, and `tile` one of the stage's.
        let of_x = unsafe { *(self.scales.add(scaled * 4) as *const u32) };
        each!(K in [0 1 2 3] {
            if K < 2 || both {
                let at = (row * 8 + (2 * K + lane / 16 ^ row % 8)) * 4;
                unsafe {
                    let [a, b, c, d] = ldmatrix_x4(self.x.add(at));
                    let x = if ROWS == 8 { [a, 0, c, 0] } else { [a, b, c, d] };
                    let w = [w[K / 2][K % 2 * 2], w[K / 2][K % 2 * 2 + 1]];
                    sums = mma_codes(sums, x, w, of_x >> (8 * K) & 255, of_w >> (8 * K) & 255);
                }
            }
        });
        sums
    }

    /// Multiplies the rows with the warps' eight outputs each, of which `output` is the first. A warp that isn't
    /// `there` has none, but its threads copy as well. `extra` is the warp's shared memory of `room` words for the
    /// extra exponents. The next panels come to one stage while the products of the other are added.
    #[inline(always)]
    pub fn multiply<const TILES: usize, const SHAPE: u32>(
        &self, w: &Weights, rows: &Rows, extra: *mut u32, room: usize, output: usize, there: bool, turning: bool,
        early: bool, thread: usize,
    ) -> [[f32; 4]; TILES] {
        let lane = thread % 32;
        let row = output / 8;
        let (first, group_of) = (row * w.count * PANEL, row * 4);
        let policy = evict_first();
        let turning = SHAPE == ANY && turning;
        self.fill(rows.count, thread);
        let of_weights = w.scales_of::<SHAPE>(output, lane);
        assert!(SHAPE != EVEN || of_weights.0 % 4 == 0);

        let mut words = Extra::none(extra, room);
        let mut now = 0u32;
        let mut jump = Jumps::NONE;
        let (mut some, mut more) = (Two::NONE, Two::NONE);
        if there {
            if !turning {
                let of = [
                    w.starts[group_of],
                    w.starts[group_of + 1],
                    w.starts[group_of + 2],
                    w.starts[group_of + 3],
                    w.starts[group_of + 4],
                ];
                words = Extra::ask(w.extra, extra, room, of[0], of[4], lane, policy);
                jump = Jumps::new(w.count, of);
            }
            some = w.load::<SHAPE>(first, 0, w.count, lane, policy);
            if 2 < w.count {
                more = w.load::<SHAPE>(first, 2, w.count, lane, policy);
            }
        }
        wait_for_kernel(early);
        if there && !turning {
            words.join();
        }
        let both = |p: usize| SHAPE == EVEN || p + 1 < w.count;
        self.ask(rows, 0, 0, both(0), thread);
        let mut sums = [[0.0f32; 4]; TILES];
        // Which group of panels comes next, and where the last one ends.
        let (mut next, mut end) = (0, 0);

        macro_rules! pair {
            ($its:ident, $p:expr, $which:literal) => {
                let p = $p;
                if p + 2 < w.count {
                    self.ask(rows, p + 2, 1 - $which, both(p + 2), thread);
                    unsafe { cp_async_wait_group(1) };
                } else {
                    unsafe { cp_async_wait_all() };
                }
                thread::sync_threads();
                if there {
                    if !turning {
                        jump.take(p, &mut now);
                    } else if p >= end {
                        while next < 4 {
                            end = group(w.count, next).1;
                            if p < end {
                                break;
                            }
                            next += 1;
                        }
                        let (start, stop) = (w.starts[group_of + next], w.starts[group_of + next + 1]);
                        words = Extra::begin(w.extra, extra, room, start, stop, lane, policy);
                        now = 0;
                        next += 1;
                    }
                    let both = both(p);
                    let codes = decode(&$its, &mut words, &mut now, both, w.frequent, policy);
                    if p + 4 < w.count {
                        $its = w.load::<SHAPE>(first, p + 4, w.count, lane, policy);
                    }
                    let of_w = w.four_scales::<SHAPE>(of_weights, p, both);
                    each!(T in [0 1 2 3] {
                        if T < TILES {
                            sums[T] = self.add(sums[T], codes, of_w, $which, T, lane, both);
                        }
                    });
                }
                if p + 2 < w.count {
                    thread::sync_threads();
                }
            };
        }
        let mut p = 0;
        while p < w.count {
            pair!(some, p, 0);
            if p + 2 < w.count {
                pair!(more, p + 2, 1);
            }
            p += 4;
        }
        sums
    }
}

/// Four results in two words of bf16 as e4m3, and the scale that they share with those of seven more lanes in `mask`.
#[inline(always)]
fn to_codes(words: [u32; 2], mask: u32) -> (u32, u32) {
    let (a, b) = convert::cvt_f32x2_bf16x2(words[0]);
    let (c, d) = convert::cvt_f32x2_bf16x2(words[1]);
    let mut most = a.abs().max(b.abs()).max(c.abs().max(d.abs()));
    each!(FAR in [1 2 4] {
        most = most.max(warp::shuffle_xor_f32_sync(mask, most, FAR as u32));
    });
    let scale = scale_for(most);
    let by = inverse(scale);
    (code(a * by) | code(b * by) << 8 | code(c * by) << 16 | code(d * by) << 24, scale)
}

/// `z2b_mxfp8_decode_wide_allwarp_kernel` (ds41_z2b_mxfp8_cuda.cuh:1165) and `z2b_mxfp8_decode_tide_sma_kernel`
/// (:1518): each warp multiplies the block's rows with eight outputs. `room` and `turning` are as for `few`. The
/// results are f32 or bf16. With `positions` pairs of bf16 are turned by their angles, in heads of `head`. `codes` and
/// `code_scales` get e4m3 codes instead of `y`, if there are four warps. The original has templates for `bf16`,
/// `room`, `paired`, and for whether pairs turn and how long a head is. It has a template for `turning` even
/// if the weights are of the even shape.
macro_rules! many {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, $rows:literal rows, $tiles:literal tiles,
        $warps:literal warps,
        $threads:literal threads at $blocks:literal,
        $shape:ident) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, $blocks)]
            // One group along y: each has blocks for its rows, and only the launch says how many groups there are.
            #[launch_contract(
                domain = 2, coordinates = u32, block = ($threads, 1, 1), dynamic_shared_range = (1024, 25728),
                requires = (n <= $warps * 8 * grid.x, m <= $rows * grid.y),
            )]
            pub fn $name(
                x: &[u128], x_scale: &[u8], panels: &[u32], extra: &[u32], starts: &[u32], bases: &[u8], scales: &[u8],
                frequent: u32, k: u32, kind: u32, paired: bool, mut y: DisjointSlice<u32, Grid>, bf16: bool, m: u32,
                n: u32,
                x_stride: u32, x_group: u32, y_stride: u32, y_group: u32, room: u32, turning: bool,
                control: &[Control], ring: &[State], waves: &[Waves], slab: &[Word<u8>], layout: u32, op: u32,
                flags: u32,
                direct: bool, positions: &[i32], frequencies: &[f32], head: u32, mut codes: DisjointSlice<u32, Grid>,
                mut code_scales: DisjointSlice<u8, Grid>, arrived: &[DeviceAtomicU32], flag: &[DeviceAtomicU32],
            ) {
                static mut STAGES: SharedArray<u32, { 2 * $rows * 32 }, 16> = SharedArray::UNINIT;
                static mut SCALES: SharedArray<u8, { 2 * $rows * 4 }, 4> = SharedArray::UNINIT;
                const EARLY: bool = $early;
                let _ = launch;
                let w = Weights { panels, extra, starts, bases, scales, frequent, count: k as usize / 64, kind,
                    paired };
                let out = Out::new(control, ring, waves, slab, layout, op, flags, direct);
                let (m, n, room) = (m as usize, n as usize, room as usize);
                let (x_stride, y_stride) = (x_stride as usize, y_stride as usize);
                let (tile, of_group) = tile_and_group(m.div_ceil($rows));
                let first_row = tile * $rows;
                let first_column = thread::blockIdx_x() as usize * $warps * 8;
                let thread = thread::threadIdx_x() as usize;
                let count = (m - first_row).min($rows);
                let (warp, lane) = (thread / 32, thread % 32);
                let column = first_column + warp * 8;
                let there = column < n;
                let output = of_group * n + if there { column } else { 0 };
                let rows = Rows {
                    x, scales: x_scale, first: first_row, count, stride: x_stride, skip: of_group * x_group as usize,
                };
                let shared = unsafe { DynamicSharedArray::<u32, 16>::get().add(warp * room) };
                let stages = unsafe { Stages::<$rows, $threads> { x: &raw mut STAGES[0], scales: &raw mut SCALES[0] } };
                let sums = stages
                    .multiply::<$tiles, $shape>(&w, &rows, shared, room, output, there, turning, EARLY, thread);

                let skip = of_group * y_group as usize;
                let flagged = !arrived.is_empty() && !flag.is_empty();
                if !out.counts() && !flagged {
                    start_next_kernel(EARLY);
                }
                if !bf16 {
                    out.wait();
                }
                if $warps == 4 && bf16 && codes.len() > 0 && code_scales.len() > 0 {
                    // The rows as bf16 in shared memory, from where 8 threads take each to find its scale.
                    thread::sync_threads();
                    let place = |row: usize, k: usize| unsafe { &raw mut STAGES[row * $warps * 4 + k] };
                    if there {
                        each!(T in [0 1 2 3] {
                            if T < $tiles {
                                let (row, at) = (T * 16 + lane / 4, warp * 4 + lane % 4);
                                unsafe {
                                    *place(row, at) = convert::cvt_bf16x2_f32(sums[T][0], sums[T][1]);
                                    if $rows > 8 {
                                        *place(row + 8, at) = convert::cvt_bf16x2_f32(sums[T][2], sums[T][3]);
                                    }
                                }
                            }
                        });
                    }
                    thread::sync_threads();
                    let (mut row, eighth) = (thread / 8, thread % 8);
                    while row < count {
                        let words = unsafe { [*place(row, eighth * 2), *place(row, eighth * 2 + 1)] };
                        let (four, scale) = to_codes(words, 0xFF << (thread as u32 & 24));
                        let at = (first_row + row) * y_stride + skip + first_column;
                        put!(codes, at / 4 + eighth, four);
                        if eighth == 0 {
                            put!(code_scales, at / 32, scale as u8);
                        }
                        row += $threads / 8;
                    }
                    flag_when_all_done(arrived, flag, thread);
                    if flagged && !out.counts() {
                        start_next_kernel(EARLY);
                    }
                    return;
                }
                if there {
                    let turn = Turn { positions, frequencies, head: head as usize };
                    let turns = bf16 && !positions.is_empty() && !frequencies.is_empty() && head >= 64;
                    let at = column + lane % 4 * 2;
                    each!(T in [0 1 2 3] {
                        if T < $tiles {
                            let first = first_row + T * 16;
                            let left = m.saturating_sub(first).min(16);
                            const EIGHT: bool = $rows == 8;
                            if turns {
                                turn.write::<EIGHT, _>(&mut y, sums[T], first, left, at, y_stride, skip, lane / 4);
                            } else {
                                out.write::<EIGHT, _>(&mut y, bf16, sums[T], first, left, m, at, y_stride, skip,
                                    lane / 4);
                            }
                        }
                    });
                }
                if out.counts() {
                    out.done(first_column, m, y_stride, thread);
                }
                flag_when_all_done(arrived, flag, thread);
                if out.counts() || flagged {
                    start_next_kernel(EARLY);
                }
            }
        }
    };
}
twins!(many!(many_16 | many_16_early, 16 rows, 1 tiles, 4 warps, 128 threads at 2, EVEN));
many!(many_32, early false, 32 rows, 2 tiles, 4 warps, 128 threads at 2, EVEN);
many!(many_48, early false, 48 rows, 3 tiles, 4 warps, 128 threads at 2, EVEN);
twins!(many!(many_16_any | many_16_any_early, 16 rows, 1 tiles, 4 warps, 128 threads at 2, ANY));
many!(many_32_any, early false, 32 rows, 2 tiles, 4 warps, 128 threads at 2, ANY);
many!(many_48_any, early false, 48 rows, 3 tiles, 4 warps, 128 threads at 2, ANY);
twins!(many!(many_16x16 | many_16x16_early, 16 rows, 1 tiles, 2 warps, 64 threads at 8, EVEN));
many!(many_32x16, early false, 32 rows, 2 tiles, 2 warps, 64 threads at 8, EVEN);
many!(many_48x16, early false, 48 rows, 3 tiles, 2 warps, 64 threads at 8, EVEN);
many!(many_64x16, early false, 64 rows, 4 tiles, 2 warps, 64 threads at 8, EVEN);
twins!(many!(many_16x16_any | many_16x16_any_early, 16 rows, 1 tiles, 2 warps, 64 threads at 8, ANY));
many!(many_32x16_any, early false, 32 rows, 2 tiles, 2 warps, 64 threads at 8, ANY);
many!(many_48x16_any, early false, 48 rows, 3 tiles, 2 warps, 64 threads at 8, ANY);
many!(many_64x16_any, early false, 64 rows, 4 tiles, 2 warps, 64 threads at 8, ANY);
many!(many_32x8, early false, 32 rows, 2 tiles, 1 warps, 32 threads at 8, EVEN);
many!(many_48x8, early false, 48 rows, 3 tiles, 1 warps, 32 threads at 8, EVEN);
many!(many_64x8, early false, 64 rows, 4 tiles, 1 warps, 32 threads at 8, EVEN);
many!(many_32x8_any, early false, 32 rows, 2 tiles, 1 warps, 32 threads at 8, ANY);
many!(many_48x8_any, early false, 48 rows, 3 tiles, 1 warps, 32 threads at 8, ANY);
many!(many_64x8_any, early false, 64 rows, 4 tiles, 1 warps, 32 threads at 8, ANY);
twins!(many!(tide_16 | tide_16_early, 16 rows, 1 tiles, 4 warps, 128 threads at 4, EVEN));
twins!(many!(tide_16_odd | tide_16_odd_early, 16 rows, 1 tiles, 4 warps, 128 threads at 4, ODD));
twins!(many!(tide_8 | tide_8_early, 8 rows, 1 tiles, 4 warps, 128 threads at 4, EVEN));
twins!(many!(tide_8_odd | tide_8_odd_early, 8 rows, 1 tiles, 4 warps, 128 threads at 4, ODD));
twins!(many!(tide_8_dense | tide_8_dense_early, 8 rows, 1 tiles, 4 warps, 128 threads at 6, EVEN));
twins!(many!(tide_8_odd_dense | tide_8_odd_dense_early, 8 rows, 1 tiles, 4 warps, 128 threads at 6, ODD));

/// `z2b_mxfp8_decode_coop4_kernel` (ds41_z2b_mxfp8_cuda.cuh:1007): four warps unpack a group of panels each. The first
/// one also multiplies: its own group at once, and then those of the others, who leave their weights in shared memory.
/// That has room for `room` panels of each. The original has templates for `bf16` and `paired`.
macro_rules! together {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, $shape:ident, eight $eight:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 2)]
            // One group along y: each has blocks for its rows, and only the launch says how many groups there are.
            #[launch_contract(
                domain = 2, coordinates = u32, block = (128, 1, 1), dynamic_shared_range = (1536, 30720),
                requires = (n <= 8 * grid.x, m <= 16 * grid.y),
            )]
            pub fn $name(
                x: &[u32], x_scale: &[u8], panels: &[u32], extra: &[u32], starts: &[u32], bases: &[u8], scales: &[u8],
                frequent: u32, k: u32, kind: u32, paired: bool, mut y: DisjointSlice<u32, Grid>, bf16: bool, m: u32,
                n: u32,
                x_stride: u32, x_group: u32, y_stride: u32, y_group: u32, room: u32, control: &[Control],
                ring: &[State], waves: &[Waves], slab: &[Word<u8>], layout: u32, op: u32, flags: u32, direct: bool,
            ) {
                const WORDS: usize = 456;
                static mut EXTRA: SharedArray<u32, 1824, 16> = SharedArray::UNINIT;
                const _: () = assert!(4 * WORDS == 1824);
                const EARLY: bool = $early;
                let _ = launch;
                let w = Weights { panels, extra, starts, bases, scales, frequent, count: k as usize / 64, kind,
                    paired };
                let out = Out::new(control, ring, waves, slab, layout, op, flags, direct);
                let (m, n, room) = (m as usize, n as usize, room as usize);
                let (x_stride, y_stride) = (x_stride as usize, y_stride as usize);
                let (tile, of_group) = tile_and_group(m.div_ceil(16));
                let first_row = tile * 16;
                let column = thread::blockIdx_x() as usize * 8;
                let thread = thread::threadIdx_x() as usize;
                if column >= n {
                    wait_for_kernel(EARLY);
                    if direct {
                        out.done(column, m, y_stride, thread);
                    }
                    start_next_kernel(EARLY);
                    return;
                }
                let rows = (m - first_row).min(16);
                let (warp, lane) = (thread / 32, thread % 32);
                let output = of_group * n + column;
                let first = output / 8 * w.count * PANEL;
                let policy = evict_first();
                let (from, to) = group(w.count, warp);
                let stage = DynamicSharedArray::<u128, 16>::get();
                // The place of a panel's words of this lane in the memory that `owner` fills.
                let place = |owner: usize, k: usize| {
                    assert!(k < room);
                    unsafe { stage.add(((owner - 1) * room + k) * 32 + lane) }
                };

                let mut words = Extra::none(unsafe { (&raw mut EXTRA[0]).add(warp * WORDS) }, WORDS);
                let (mut some, mut more) = (Two::NONE, Two::NONE);
                if from < to {
                    let which = output / 8 * 4 + warp;
                    words = Extra::ask(extra, words.at, WORDS, starts[which], starts[which + 1], lane, policy);
                    some = w.load::<$shape>(first, from, to, lane, policy);
                    if from + 2 < to {
                        more = w.load::<$shape>(first, from + 2, to, lane, policy);
                    }
                    words.join();
                }
                let it = Direct::new::<$shape, $eight>(x, x_scale, w, first_row, rows, output, x_stride,
                    of_group * x_group as usize, lane);
                if warp == 0 {
                    wait_for_kernel(EARLY);
                }
                let mut sums = [0.0f32; 4];
                let mut now = 0u32;
                pairs!(w $shape at first, [some more], words, now, lane, policy, from, to, |at| (), |codes, both| {
                    if warp == 0 {
                        sums = it.add::<$shape, $eight>(sums, codes, at, both);
                    } else {
                        unsafe { *place(warp, at - from) = whole(codes[0]) };
                        if both {
                            unsafe { *place(warp, at - from + 1) = whole(codes[1]) };
                        }
                    }
                });
                if warp != 0 {
                    wait_for_kernel(EARLY);
                }
                thread::sync_threads();
                if warp == 0 {
                    each!(OWNER in [1 2 3] {
                        let (from, to) = group(w.count, OWNER);
                        let mut p = from;
                        while p < to {
                            let both = $shape == EVEN || p + 1 < to;
                            let a = four_words(unsafe { *place(OWNER, p - from) });
                            let b = if both { four_words(unsafe { *place(OWNER, p - from + 1) }) } else { [0; 4] };
                            sums = it.add::<$shape, $eight>(sums, [a, b], p, both);
                            p += 2;
                        }
                    });
                }
                if !out.counts() {
                    start_next_kernel(EARLY);
                }
                if !bf16 {
                    out.wait();
                }
                if warp == 0 {
                    out.write::<$eight, _>(&mut y, bf16, sums, first_row, rows, m, column + lane % 4 * 2, y_stride,
                        of_group * y_group as usize, lane / 4);
                }
                if out.counts() {
                    out.done(column, m, y_stride, thread);
                    start_next_kernel(EARLY);
                }
            }
        }
    };
}
twins!(together!(together_8 | together_8_early, EVEN, eight true));
twins!(together!(together_16 | together_16_early, EVEN, eight false));
twins!(together!(together_8_any | together_8_any_early, ANY, eight true));
twins!(together!(together_16_any | together_16_any_early, ANY, eight false));

/// `z2b_mxfp8_decode_woa_atomic_quant_kernel` (ds41_z2b_mxfp8_cuda.cuh:1763): `few`, but the results become e4m3 codes.
/// Each block leaves its eight columns in `scratch`. Who completes 32 columns makes their codes and scales. The panels
/// are paired and even in number. The original has a template for `room`.
macro_rules! few_codes {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, eight $eight:literal, at $blocks:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(32, $blocks)]
            // No grid in the contract for the groups: each has one row of blocks, and only the launch says how many.
            #[launch_contract(
                domain = 2, coordinates = u32, block = (32, 1, 1), dynamic_shared_range = (2592, 6432),
                requires = (n <= 8 * grid.x),
            )]
            pub fn $name(
                x: &[u32], x_scale: &[u8], panels: &[u32], extra: &[u32], starts: &[u32], bases: &[u8], scales: &[u8],
                frequent: u32, k: u32, mut scratch: DisjointSlice<u32, Grid>, arrived: &[DeviceAtomicU32],
                mut codes: DisjointSlice<u32, Grid>, mut code_scales: DisjointSlice<u8, Grid>, m: u32, n: u32,
                x_stride: u32,
                x_group: u32, y_stride: u32, y_group: u32, room: u32,
            ) {
                const EARLY: bool = $early;
                let _ = launch;
                let (kind, paired) = (BLOCKS, true);
                let w = Weights { panels, extra, starts, bases, scales, frequent, count: k as usize / 64, kind,
                    paired };
                let (m, n, room) = (m as usize, n as usize, room as usize);
                let y_stride = y_stride as usize;
                let of_group = thread::blockIdx_y() as usize;
                let column = thread::blockIdx_x() as usize * 8;
                let lane = thread::threadIdx_x() as usize;
                if column >= n {
                    wait_for_kernel(EARLY);
                    start_next_kernel(EARLY);
                    return;
                }
                let output = of_group * n + column;
                let row = output / 8;
                let (first, group_of) = (row * w.count * PANEL, row * 4);
                let policy = evict_first();
                let rows = m.min(16);
                let of = [starts[group_of], starts[group_of + 1], starts[group_of + 2], starts[group_of + 3],
                    starts[group_of + 4]];
                let shared = DynamicSharedArray::<u32, 16>::get();
                let mut words = Extra::ask(extra, shared, room, of[0], of[4], lane, policy);
                let mut some = w.load::<EVEN>(first, 0, w.count, lane, policy);
                let mut more = Two::NONE;
                if 2 < w.count {
                    more = w.load::<EVEN>(first, 2, w.count, lane, policy);
                }
                let it = Direct::new::<EVEN, $eight>(x, x_scale, w, 0, rows, output, x_stride as usize,
                    of_group * x_group as usize, lane);
                wait_for_kernel(EARLY);
                words.join();
                let jump = Jumps::new(w.count, of);
                let mut sums = [0.0f32; 4];
                let mut now = 0u32;
                pairs!(w EVEN at first, [some more], words, now, lane, policy, 0, w.count,
                    |at| jump.take(at, &mut now), |codes, both| sums = it.add::<EVEN, $eight>(sums, codes, at, both));
                // No more loads of weights, so that the next kernel can have the memory.
                start_next_kernel(EARLY);

                let skip = of_group * y_group as usize;
                let (g, to) = (lane / 4, skip + column + lane % 4 * 2);
                if g < rows {
                    write_two(&mut scratch, true, g * y_stride + to, sums[0], sums[1]);
                }
                if !$eight && g + 8 < rows {
                    write_two(&mut scratch, true, (g + 8) * y_stride + to, sums[2], sums[3]);
                }
                warp::sync_mask(u32::MAX);
                let mut last = 0;
                if lane == 0 {
                    let count = &arrived[output / 32];
                    if count.fetch_add(1, AcqRel) + 1 == 4 {
                        count.store(0, Relaxed);
                        last = 1;
                    }
                }
                let last = warp::shuffle(last, 0);
                warp::sync_mask(u32::MAX);
                if last == 0 {
                    return;
                }
                let mut row = lane / 8;
                while row < m {
                    let at = row * y_stride + skip + column / 32 * 32;
                    let from = at / 2 + lane % 8 * 2;
                    assert!(from + 1 < scratch.len());
                    // SAFETY: checked above. The four blocks that wrote here have been counted.
                    let two = unsafe { [*scratch.get_unchecked_mut(from), *scratch.get_unchecked_mut(from + 1)] };
                    let (four, scale) = to_codes(two, 0xFF << (lane as u32 & 24));
                    put!(codes, at / 4 + lane % 8, four);
                    if lane % 8 == 0 {
                        put!(code_scales, at / 32, scale as u8);
                    }
                    row += 4;
                }
            }
        }
    };
}
twins!(few_codes!(few_codes_8 | few_codes_8_early, eight true, at 16));
twins!(few_codes!(few_codes_16 | few_codes_16_early, eight false, at 16));
twins!(few_codes!(few_codes_8_large | few_codes_8_large_early, eight true, at 12));
twins!(few_codes!(few_codes_16_large | few_codes_16_large_early, eight false, at 12));
twins!(few_codes!(few_codes_8_huge | few_codes_8_huge_early, eight true, at 8));
twins!(few_codes!(few_codes_16_huge | few_codes_16_huge_early, eight false, at 8));

/// `wide` (ds41_z2b_mxfp8.cuh:176): two warps with a row of panels each, for up to eight rows and `$k` inputs. The next
/// two panels are loaded while a warp multiplies. A warp has `room` words of shared memory, as the tensor needs.
macro_rules! apart {
    ($name:ident, $k:literal inputs, $shape:ident) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(64, 8)]
            #[launch_contract(
                domain = 1, coordinates = u32, block = (64, 1, 1), dynamic_shared_range = (64, 12864),
                requires = (all <= 16 * grid.x),
            )]
            pub fn $name(
                x: &[u32], x_scale: &[u8], panels: &[u32], extra: &[u32], starts: &[u32], scales: &[u8], frequent: u32,
                all: u32, mut y: DisjointSlice<u32>, m: u32, room: u32, groups: u32,
            ) {
                let _ = launch;
                let (bases, kind, paired): (&[u8], u32, bool) = (&[], BLOCKS, true);
                let w = Weights { panels, extra, starts, bases, scales, frequent, count: $k / 64, kind, paired };
                let (m, all, room, groups) = (m as usize, all as usize, room as usize, groups as usize);
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let row = thread::blockIdx_x() as usize * 2 + warp;
                let (output, group_of, first) = (row * 8, row * 4, row * ($k / 64) * PANEL);
                let start = starts[group_of];
                let policy = evict_first();
                let shared = unsafe { DynamicSharedArray::<u32, 16>::get().add(warp * room) };
                let mut words = Extra::ask(extra, shared, room, start, starts[group_of + 4], lane, policy);
                let it = Direct::new::<$shape, true>(x, x_scale, w, 0, m, output, groups * $k,
                    output / (all / groups) * $k,
                    lane);
                let mut some = w.load::<$shape>(first, 0, $k / 64, lane, policy);
                words.join();
                let mut sums = [0.0f32; 4];
                each!(G in [0 1 2 3] {
                    const RANGE: (usize, usize) = group_of_panels($k / 64, G);
                    let mut now = (starts[group_of + G] - start) * 32;
                    let mut p = RANGE.0;
                    while p < RANGE.1 {
                        let both = $shape == EVEN || p + 1 < $k / 64;
                        let these = some;
                        if p + 2 < $k / 64 {
                            some = w.load::<$shape>(first, p + 2, $k / 64, lane, policy);
                        }
                        let codes = decode(&these, &mut words, &mut now, both, frequent, policy);
                        sums = it.add::<$shape, true>(sums, codes, p, both);
                        p += 2;
                    }
                });
                let g = lane / 4;
                if g < m {
                    write_two(&mut y, false, g * all + output + lane % 4 * 2, sums[0], sums[1]);
                }
            }
        }
    };
}
apart!(apart_576, 576 inputs, ODD);
apart!(apart_1280, 1280 inputs, EVEN);
apart!(apart_2048, 2048 inputs, EVEN);
apart!(apart_4096, 4096 inputs, EVEN);

/// `group` before the kernel runs.
const fn group_of_panels(count: usize, which: usize) -> (usize, usize) {
    let pairs = count / 2;
    (pairs * which / 4 * 2, if which == 3 { count } else { pairs * (which + 1) / 4 * 2 })
}

#[cuda_module]
pub mod packed {
    use super::*;

    /// The panels of a row with 5120 inputs, and what a warp has of them.
    const COUNT: usize = 80;
    const OWN: usize = 10;

    /// `coop8` (ds41_z2b_mxfp8.cuh:71): eight warps unpack ten panels each, and the first one multiplies with up to
    /// eight rows of 5120 inputs. Two warps share a group of panels. `middle` has the bits that the first of them takes
    /// from the extra exponents. With `split` the outputs from there on go behind all rows of the others.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (all <= 8 * grid.x))]
    pub fn together_5120(
        x: &[u32], x_scale: &[u8], panels: &[u32], extra: &[u32], starts: &[u32], scales: &[u8], frequent: u32,
        all: u32, middle: &[u16], mut y: DisjointSlice<u32>, m: u32, split: u32,
    ) {
        const WORDS: usize = 456;
        static mut EXTRA: SharedArray<u32, 1824, 16> = SharedArray::UNINIT;
        static mut STAGE: SharedArray<u128, 2240> = SharedArray::UNINIT;
        let _ = launch;
        let (bases, kind, paired): (&[u8], u32, bool) = (&[], BLOCKS, true);
        let w = Weights { panels, extra, starts, bases, scales, frequent, count: COUNT, kind, paired };
        let (m, all, split) = (m as usize, all as usize, split as usize);
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let row = thread::blockIdx_x() as usize;
        let output = row * 8;
        let which = row * 4 + warp / 2;
        let first = row * COUNT * PANEL;
        let policy = evict_first();
        let (start, end) = (starts[which], starts[which + 1]);
        let shared = unsafe { (&raw mut EXTRA[0]).add(warp / 2 * WORDS) };
        let mut words = if warp % 2 == 0 {
            Extra::ask(extra, shared, WORDS, start, end, lane, policy)
        } else {
            Extra::beside(shared, WORDS, start, end)
        };
        let mut now = if warp % 2 == 0 { 0 } else { middle[which] as u32 };
        let mut pairs = [Two::NONE; 5];
        each!(I in [0 1 2 3 4] { pairs[I] = w.load::<EVEN>(first, OWN * warp + 2 * I, COUNT, lane, policy); });
        let it = Direct::new::<EVEN, true>(x, x_scale, w, 0, m, output, HIDDEN, 0, lane);
        unsafe { cp_async_wait_all() };
        thread::sync_threads();
        let mut sums = [0.0f32; 4];
        each!(I in [0 1 2 3 4] {
            let codes = decode(&pairs[I], &mut words, &mut now, true, frequent, policy);
            if warp == 0 {
                sums = it.add::<EVEN, true>(sums, codes, 2 * I, true);
            } else {
                let at = ((warp - 1) * OWN + 2 * I) * 32 + lane;
                unsafe {
                    STAGE[at] = whole(codes[0]);
                    STAGE[at + 32] = whole(codes[1]);
                }
            }
        });
        thread::sync_threads();
        if warp == 0 {
            let mut p = OWN;
            while p < COUNT {
                let at = (p - OWN) * 32 + lane;
                let codes = unsafe { [four_words(STAGE[at]), four_words(STAGE[at + 32])] };
                sums = it.add::<EVEN, true>(sums, codes, p, true);
                p += 2;
            }
            let right = split > 0 && output >= split;
            let stride = if split == 0 {
                all
            } else if right {
                all - split
            } else {
                split
            };
            let g = lane / 4;
            if g < m {
                let skip = if right { (m - 1) * split } else { 0 };
                write_two(&mut y, false, g * stride + skip + output + lane % 4 * 2, sums[0], sums[1]);
            }
        }
    }

    /// `z2b_verify_roundtrip_gpu_kernel` (ds41_z2b_mxfp8_cuda.cuh:2156): counts the words of packed weights, and their
    /// scales, that differ from what they were before. The original has a template for `paired`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (starts.len() <= 4 * grid.x + 1))]
    pub fn compare_unpacked(
        panels: &[u32], extra: &[u32], starts: &[u32], bases: &[u8], scales: &[u8], frequent: u32, k: u32, kind: u32,
        paired: bool, plain: &[u32], plain_scales: &[u8], wrong: &[DeviceAtomicU32],
    ) {
        static mut CIRCLE: SharedArray<u32, 1024> = SharedArray::UNINIT;
        const ROOM: usize = PARTS * PART;
        let _ = launch;
        let k = k as usize;
        let w = Weights { panels, extra, starts, bases, scales, frequent, count: k / 64, kind, paired };
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let row = thread::blockIdx_x() as usize;
        let policy = evict_first();
        let mut different = 0u32;
        let (from, to) = group(w.count, warp);
        if from < to {
            let which = row * 4 + warp;
            let shared = unsafe { (&raw mut CIRCLE[0]).add(warp * ROOM) };
            let mut words = Extra::begin(extra, shared, ROOM, starts[which], starts[which + 1], lane, policy);
            let mut now = 0u32;
            let its = (row * 8 + lane / 4) * (k / 4) + lane % 4;
            let mut p = from;
            while p < to {
                let two = w.load::<ANY>(row * w.count * PANEL, p, to, lane, policy);
                let both = p + 1 < to;
                let codes = decode(&two, &mut words, &mut now, both, frequent, policy);
                each!(K in [0 1 2 3 4 5 6 7] {
                    if K < 4 || both {
                        different += (codes[K / 4][K % 4] != plain[its + p * 16 + K * 4]) as u32;
                    }
                });
                p += 2;
            }
        }
        // The scales of 32 inputs for each output, or for 32 of them.
        let columns = k / 32;
        if kind == BLOCKS {
            let mut at = thread;
            while row % 4 == 0 && at < columns {
                different += (scales[row / 4 * columns + at] != plain_scales[row / 4 * columns + at]) as u32;
                at += 128;
            }
        } else {
            let mut at = thread;
            while at < 8 * columns {
                let (its, column) = (row * 8 + at / columns, at % columns);
                let scale = if kind == STEPS {
                    let two = scales[its * w.count + column / 2];
                    bases[its].wrapping_add(if column % 2 == 1 { two >> 4 } else { two & 15 })
                } else {
                    scales[its * columns + column]
                };
                different += (scale != plain_scales[its * columns + column]) as u32;
                at += 128;
            }
        }
        each!(FAR in [16 8 4 2 1] { different += warp::shuffle_down(different, FAR as u32); });
        if lane == 0 && different != 0 {
            wrong[0].fetch_add(different, Relaxed);
        }
    }
}

/// `z2b_rides_idx_wqb_plus_iw_kernel` (ds41_z2b_mxfp8_cuda.cuh:1909): 128 blocks do what `tide` does for the 4096
/// outputs of the indexer's queries, whose pairs turn in heads of 128. The next 32 blocks multiply the rows with a bf16
/// vector of 5120 each, for the indexer's weights. The original has a template for `room`.
macro_rules! beside_scores {
    ($(#[$attribute:meta])* $name:ident, early $early:literal, $rows:literal rows $all:tt, at $blocks:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            $(#[$attribute])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $blocks)]
            #[launch_contract(
                domain = 1, coordinates = u32, block = (128, 1, 1), dynamic_shared_range = (4224, 10368),
                requires = (160 <= grid.x),
            )]
            pub fn $name(
                x: &[u128], x_scale: &[u8], panels: &[u32], extra: &[u32], starts: &[u32], scales: &[u8], frequent: u32,
                k: u32, mut y: DisjointSlice<u32>, positions: &[i32], frequencies: &[f32], plain: &[u128],
                vectors: &[u128], mut scores: DisjointSlice<f32>, factor: f32, m: u32, room: u32,
            ) {
                const OUTPUTS: usize = 4096;
                const STEP: usize = 128;
                static mut STAGES: SharedArray<u32, { 2 * $rows * 32 }, 16> = SharedArray::UNINIT;
                static mut SCALES: SharedArray<u8, { 2 * $rows * 4 }, 4> = SharedArray::UNINIT;
                static mut VECTOR: SharedArray<u128, 256> = SharedArray::UNINIT;
                const EARLY: bool = $early;
                let _ = launch;
                let (m, k, room) = (m as usize, k as usize, room as usize);
                let block = thread::blockIdx_x() as usize;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                if block < OUTPUTS / 32 {
                    let (bases, kind, paired): (&[u8], u32, bool) = (&[], BLOCKS, true);
                    let w = Weights { panels, extra, starts, bases, scales, frequent, count: k / 64, kind, paired };
                    let count = m.min($rows);
                    let output = block * 32 + warp * 8;
                    let rows = Rows { x, scales: x_scale, first: 0, count, stride: k, skip: 0 };
                    let shared = unsafe { DynamicSharedArray::<u32, 16>::get().add(warp * room) };
                    let stages = unsafe { Stages::<$rows, 128> { x: &raw mut STAGES[0], scales: &raw mut SCALES[0] } };
                    let sums = stages.multiply::<1, EVEN>(&w, &rows, shared, room, output, true, false, EARLY, thread);
                    let turn = Turn { positions, frequencies, head: 128 };
                    const EIGHT: bool = $rows == 8;
                    turn.write::<EIGHT, _>(&mut y, sums[0], 0, count, output + lane % 4 * 2, OUTPUTS, 0, lane / 4);
                    start_next_kernel(EARLY);
                    return;
                }
                let column = block - OUTPUTS / 32;
                if column >= 32 {
                    wait_for_kernel(EARLY);
                    start_next_kernel(EARLY);
                    return;
                }
                let from = column * (HIDDEN / 8);
                macro_rules! ask {
                    ($step:expr) => {{
                        let its = &vectors[from + $step * STEP + thread];
                        unsafe {
                            cp_async_cg_16(&raw mut VECTOR[$step % 2 * STEP + thread] as *mut u32,
                                its as *const u128 as *const u32);
                            cp_async_commit_group();
                        }
                    }};
                }
                ask!(0);
                wait_for_kernel(EARLY);
                let mut sums = [0.0f32; $rows];
                let mut step = 0usize;
                while step < 5 {
                    if step + 1 < 5 {
                        ask!((step + 1));
                        unsafe { cp_async_wait_group(1) };
                    } else {
                        unsafe { cp_async_wait_all() };
                    }
                    thread::sync_threads();
                    if warp == 0 {
                        each!(PART in [0 1 2 3] {
                            let w = words(unsafe { VECTOR[step % 2 * STEP + PART * 32 + lane] });
                            let at = step * STEP + PART * 32 + lane;
                            each!(ROW in $all {
                                if ROW < m {
                                    sums[ROW] = add_eight(sums[ROW], words(plain[ROW * (HIDDEN / 8) + at]), w);
                                }
                            });
                        });
                    }
                    if step + 1 < 5 {
                        thread::sync_threads();
                    }
                    step += 1;
                }
                if warp == 0 {
                    each!(ROW in $all {
                        if ROW < m {
                            let sum = total(sums[ROW]);
                            if lane == 0 {
                                put!(scores, ROW * 32 + column, sum * factor);
                            }
                        }
                    });
                }
                start_next_kernel(EARLY);
            }
        }
    };
}
twins!(beside_scores!(beside_scores_8 | beside_scores_8_early, 8 rows [0 1 2 3 4 5 6 7], at 4));
twins!(beside_scores!(beside_scores_8_dense | beside_scores_8_dense_early, 8 rows [0 1 2 3 4 5 6 7], at 6));
twins!(
    beside_scores!(beside_scores_16 | beside_scores_16_early, 16 rows [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15], at 4)
);
