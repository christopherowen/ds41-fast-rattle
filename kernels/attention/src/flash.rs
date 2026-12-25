//! Attention over the last 128 tokens and the 512 entries of the compressed store that the index picked. A block has 4,
//! 8 or 16 heads of one row. It goes through the keys 32 at a time: multiplies them with the queries, raises the
//! largest score so far, and adds the values, weighted, to registers. A row's keys may be split among several blocks,
//! whose parts a later kernel joins. A layer without compressed keys has 4 for its `source`.
//!
//! The paths and lines are those of ds41-fast's include/ds41_csa2_longctx.cuh. Its `comp_kv_pool` and `O_local` are
//! left out. No launch reads the first, since each one with compressed entries has them in fp4, and all leave the
//! second null.

use crate::prim::{
    copy4, evict_first, evict_last, exp, fp8, inverse, load2, of_fp4_entry, scale_for_fp8, sin_cos, store4,
};
use crate::top_keys::{PAGE, SOURCES, TOP};
use crate::{each, place, weight};
use cuda_core::DeviceCopy;
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::float::{ex2_approx_ftz_f32 as exp2, mul_rn_f32 as times};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, warp, wmma,
};
use ds41_common::{Grid, Quad, difference, let_the_next_kernel_start, put, wait_for_the_kernel_before};

/// The tokens that every row attends to, in a ring.
pub const WINDOW: usize = 128;
/// Pieces of 16 bytes in a head's query, and in a key.
const PARTS: usize = 64;
const LOG2_E: f32 = 1.442_695_040_888_963_4;
const LN_2: f32 = 0.693_147_180_559_945_3;
const NONE: f32 = f32::NEG_INFINITY;

/// A compressed key: 512 e2m1 codes, and an e4m3 scale for each 16 of them.
#[derive(Clone, Copy, DeviceCopy)]
#[repr(C, align(16))]
pub struct Entry {
    pub codes: [[u32; 2]; 32],
    pub scales: [u8; 32],
}

const _: () = assert!(size_of::<Entry>() == 288);

/// The shared memory of a block. What follows the queries and the keys has the weights, the largest scores and the
/// places of the window's rows: for 16 heads in the same words, one after the other, and else side by side.
#[repr(C, align(16))]
pub struct Room<const QUERIES: usize, const TAIL: usize> {
    queries: [Quad; QUERIES],
    keys: [Quad; 32 * PARTS],
    tail: [u32; TAIL],
}

const _: () = assert!(size_of::<Room<1024, 256>>() == 50176);
const _: () = assert!(size_of::<Room<512, 224>>() == 41856);
const _: () = assert!(size_of::<Room<256, 224>>() == 37760);

/// The next 32 compressed keys: a lane's codes and scale of each of its warp's eight, and which of them there are.
#[derive(Clone, Copy)]
struct Ahead {
    codes: [[u32; 2]; 8],
    scales: [u32; 8],
    there: u32,
}

/// What a lane has of its head's row, and of the one eight heads on, if the block has 16: the largest score yet, the
/// sum of the weights below it, and the weighted sums of 32 numbers each.
pub struct Sums {
    most: [f32; 2],
    total: [f32; 2],
    out: [[f32; 4]; 16],
}

/// Where a row's keys are.
pub struct Keys<'a> {
    /// The rows of this pass, and the ring that has those of the passes before it.
    pub current: &'a [Quad],
    pub ring: &'a [Quad],
    /// Which row of this pass has a token of the window, or -1. If empty, `first` is the position of the pass's first
    /// row.
    pub before: &'a [i32],
    pub first: i32,
    pub entries: &'a [Entry],
    /// The entry of each key that the index picked. If empty, it is looked up with `tops` and `pages`.
    pub found: &'a [i32],
    pub tops: &'a [i32],
    pub pages: &'a [i32],
    pub row: usize,
    /// Where the slot's part of the ring and of the page table start.
    pub ring_base: usize,
    pub table: usize,
    /// The position of the window's first token, how many it has, and how many keys the index picked.
    pub start: i32,
    pub window: i32,
    pub picked: i32,
}

pub const RING: u64 = 1 << 63;
pub const NOWHERE: u64 = u64::MAX;

impl Keys<'_> {
    /// The entry that has a picked key, or -1.
    #[inline(always)]
    pub fn entry(&self, i: i32) -> i32 {
        let at = self.row * TOP + i as usize;
        if self.found.len() > 0 {
            return self.found[at];
        }
        let key = self.tops[at];
        if key < 0 {
            return -1;
        }
        let page = self.pages[self.table + key as usize / PAGE];
        if page >= 0 { page << 6 | key & 63 } else { -1 }
    }

    /// The row that has a token of the window. The upper bit says that it is in the ring.
    #[inline(always)]
    pub fn token(&self, i: i32) -> u64 {
        let row = if self.before.len() > 0 {
            self.before[self.row * WINDOW + i as usize]
        } else {
            self.start + i - self.first
        };
        if row >= 0 { row as u64 } else { RING | (self.ring_base + ((self.start + i) as usize & WINDOW - 1)) as u64 }
    }
}

/// A thread of a block, and what it works on.
pub struct Desk<const HEADS: usize, const QUERIES: usize, const TAIL: usize> {
    pub room: *mut Room<QUERIES, TAIL>,
    pub thread: usize,
    /// What a product is multiplied with to give the logarithm of a weight to the base of two.
    pub scale: f32,
    pub keep: u64,
}

impl<const HEADS: usize, const QUERIES: usize, const TAIL: usize> Desk<HEADS, QUERIES, TAIL> {
    /// Whether a lane has a second head.
    const TWO: bool = HEADS == 16;
    /// Where the words after the keys have the largest scores and the places of the window's rows.
    const MOST: usize = if HEADS == 16 { 0 } else { 128 };
    const PLACES: usize = if HEADS == 16 { 0 } else { 160 };

    #[inline(always)]
    fn warp(&self) -> usize {
        self.thread >> 5 & 3
    }

    #[inline(always)]
    fn lane(&self) -> usize {
        self.thread & 31
    }

    /// Which of the block's heads the lane has the results of, and which two columns of eight.
    #[inline(always)]
    fn head(&self) -> usize {
        self.lane() >> 2
    }

    #[inline(always)]
    fn column(&self) -> usize {
        self.thread & 3
    }

    /// Whether there is such a head.
    #[inline(always)]
    fn has_head(&self) -> bool {
        HEADS >= 8 || self.head() < HEADS
    }

    #[inline(always)]
    fn word(&self, at: usize) -> *mut u32 {
        unsafe { &raw mut (*self.room).tail[at] }
    }

    #[inline(always)]
    fn set_most(&self, row: usize, value: f32) {
        unsafe { *self.word(Self::MOST + row * 4 + self.warp()) = value.to_bits() };
    }

    #[inline(always)]
    fn most(&self, row: usize, warp: usize) -> f32 {
        f32::from_bits(unsafe { *self.word(Self::MOST + row * 4 + warp) })
    }

    #[inline(always)]
    fn place(&self, i: usize) -> *mut u64 {
        assert!(i < 32);
        self.word(Self::PLACES + 2 * i) as *mut u64
    }

    /// Starts to copy the queries of the block's heads, from the piece `first` on.
    #[inline(always)]
    pub fn copy_queries(&self, queries: &[Quad], first: usize, policy: u64) {
        each!(k in 8 {
            if k * 128 < QUERIES {
                let u = self.thread + k * 128;
                let (row, part) = (u >> 6, u & 63);
                unsafe {
                    copy4(&raw mut (*self.room).queries[row * PARTS + (part ^ row & 7)], &queries[first + u], policy)
                };
            }
        });
        unsafe { cp_async_commit_group() };
    }

    /// A lane's fragment of eight columns of the queries, and of the keys, from the piece `part` on.
    #[inline(always)]
    fn query(&self, part: usize) -> [u32; 4] {
        let lane = self.lane();
        let row = if Self::TWO { lane & 15 } else { lane & HEADS - 1 };
        let half = if Self::TWO { lane >> 4 } else { lane >> 3 & 1 };
        unsafe {
            let from = &raw const (*self.room).queries[row * PARTS + (part + half ^ row & 7)] as *const u32;
            self.eight_or_sixteen(from)
        }
    }

    #[inline(always)]
    unsafe fn eight_or_sixteen(&self, from: *const u32) -> [u32; 4] {
        if Self::TWO {
            unsafe { wmma::ldmatrix_x4(from) }
        } else {
            let [low, high] = unsafe { wmma::ldmatrix_x2(from) };
            [low, 0, high, 0]
        }
    }

    #[inline(always)]
    fn key(&self, part: usize) -> [u32; 4] {
        let row = self.warp() * 8 + (self.lane() & 7);
        unsafe {
            let from = &raw const (*self.room).keys[row * PARTS + (part + (self.lane() >> 3) ^ row & 7)];
            wmma::ldmatrix_x4(from as *const u32)
        }
    }

    /// A lane's fragment of 16 columns of 16 values, turned. A warp has 128 columns.
    #[inline(always)]
    fn value(&self, rows: usize, columns: usize) -> [u32; 4] {
        let row = rows * 16 + (self.lane() & 15);
        let part = self.warp() * 16 + columns * 2 + (self.lane() >> 4);
        unsafe { wmma::ldmatrix_x4_trans(&raw const (*self.room).keys[row * PARTS + (part ^ row & 7)] as *const u32) }
    }

    /// A lane's fragment of the weights of 16 values.
    #[inline(always)]
    fn weight(&self, values: usize) -> [u32; 4] {
        let lane = self.lane();
        let row = if Self::TWO { lane & 15 } else { lane & HEADS - 1 };
        let half = if Self::TWO { lane >> 4 } else { lane >> 3 & 1 };
        unsafe { self.eight_or_sixteen(self.word(row * 16 + values * 8 + half * 4)) }
    }

    /// Adds a product to a lane's sums. Those of a second head stay zero if there is none.
    #[inline(always)]
    fn multiply(&self, sum: &mut [f32; 4], a: [u32; 4], b: [u32; 2]) {
        let so_far = if Self::TWO { *sum } else { [sum[0], sum[1], 0.0, 0.0] };
        let new = unsafe { wmma::mma_m16n8k16_f32_bf16(so_far, a, b) };
        *sum = if Self::TWO { new } else { [new[0], new[1], 0.0, 0.0] };
    }

    /// The products of the queries with the warp's eight keys.
    #[inline(always)]
    fn products(&self) -> [f32; 4] {
        let (mut one, mut two) = ([0.0; 4], [0.0; 4]);
        let mut k = self.key(0);
        let mut a = self.query(0);
        let mut b = self.query(2);
        macro_rules! step {
            ($d:expr) => {
                let next_k = self.key($d + 4);
                let next_a = self.query($d + 4);
                self.multiply(&mut one, a, [k[0], k[1]]);
                let next_b = self.query($d + 6);
                self.multiply(&mut two, b, [k[2], k[3]]);
                (k, a, b) = (next_k, next_a, next_b);
            };
        }
        let mut d = 0;
        while d < 48 {
            step!(d);
            step!(d + 4);
            step!(d + 8);
            step!(d + 12);
            d += 16;
        }
        step!(48);
        step!(52);
        step!(56);
        self.multiply(&mut one, a, [k[0], k[1]]);
        self.multiply(&mut two, b, [k[2], k[3]]);
        [one[0] + two[0], one[1] + two[1], one[2] + two[2], one[3] + two[3]]
    }

    /// The entries of the warp's eight keys from `first` on. With `SHARED`, each of eight lanes looks up one, and only
    /// `picked` hands them round.
    #[inline(always)]
    fn look_up<const SHARED: bool>(&self, keys: &Keys, first: i32, end: i32) -> [i32; 8] {
        let mut found = [-1; 8];
        let first = first + self.warp() as i32 * 8;
        if SHARED {
            let i = first + self.lane() as i32;
            found[0] = if self.lane() < 8 && i < end { keys.entry(i) } else { -1 };
        } else {
            each!(r in 8 {
                let i = first + r as i32;
                found[r] = if i < end { keys.entry(i) } else { -1 };
            });
        }
        found
    }

    /// Loads a lane's part of these entries.
    #[inline(always)]
    fn load<const SHARED: bool>(&self, keys: &Keys, found: [i32; 8]) -> Ahead {
        let mut ahead = Ahead { codes: [[0; 2]; 8], scales: [0; 8], there: 0 };
        each!(r in 8 {
            let at = if SHARED { warp::shuffle(found[0] as u32, r as u32) as i32 } else { found[r] };
            if at >= 0 {
                let entry = &keys.entries[at as usize];
                ahead.codes[r] = load2(&entry.codes[self.lane()], self.keep);
                ahead.scales[r] = entry.scales[self.lane()] as u32;
                ahead.there |= 1 << r;
            }
        });
        ahead
    }

    /// Raises a head's largest score, and adds the weights of a lane's two keys and of the warp's others to its sum.
    /// Gives the two weights, what the sums so far are worth now, and whether any of the warp's largest scores rose.
    #[inline(always)]
    fn weigh(&self, sums: &mut Sums, second: usize, scores: [f32; 2], there: [bool; 2]) -> ([f32; 2], f32, bool) {
        let row = self.head() + 8 * second;
        let most = self.most(row, 0).max(self.most(row, 1)).max(self.most(row, 2).max(self.most(row, 3)));
        let was = sums.most[second];
        let now = was.max(most);
        let worth = if was == NONE || now == NONE { 0.0 } else { exp2(was - now) };
        let rose = warp::any(now != was);
        sums.most[second] = now;
        let one = if there[0] && now > NONE { exp2(scores[0] - now) } else { 0.0 };
        let two = if there[1] && now > NONE { exp2(scores[1] - now) } else { 0.0 };
        let mut sum = one + two;
        sum += warp::shuffle_xor_f32(sum, 1);
        sum += warp::shuffle_xor_f32(sum, 2);
        sums.total[second] = sums.total[second].mul_add(worth, sum);
        ([one, two], worth, rose)
    }

    /// Adds the values, weighted.
    #[inline(always)]
    fn add_values(&self, sums: &mut Sums) {
        each!(rows in 2 {
            let mut v = self.value(rows, 0);
            let w = self.weight(rows);
            each!(j in 7 {
                let next = self.value(rows, j + 1);
                self.multiply(&mut sums.out[j * 2], w, [v[0], v[1]]);
                self.multiply(&mut sums.out[j * 2 + 1], w, [v[2], v[3]]);
                v = next;
            });
            self.multiply(&mut sums.out[14], w, [v[0], v[1]]);
            self.multiply(&mut sums.out[15], w, [v[2], v[3]]);
        });
    }

    /// Attends to the `count` keys in shared memory, of which the warp has those in `there`. If there are `more`,
    /// meanwhile loads the entries of the 32 keys from `next` on. With `FINE`, what the weights lose as bf16 is added
    /// in a second pass.
    #[inline(always)]
    fn attend<const SHARED: bool, const FINE: bool>(
        &self, sums: &mut Sums, keys: &Keys, count: i32, there: u32, more: bool, next: i32, end: i32,
    ) -> Ahead {
        let found = if more { self.look_up::<SHARED>(keys, next, end) } else { [-1; 8] };
        let products = self.products();
        let mut ahead = Ahead { codes: [[0; 2]; 8], scales: [0; 8], there: 0 };
        if more {
            ahead = self.load::<SHARED>(keys, found);
        }

        let (row, column, warp) = (self.head(), self.column(), self.warp());
        let first = (warp * 8 + column * 2) as i32;
        let there = [
            first < count && there >> (column * 2) & 1 != 0,
            first + 1 < count && there >> (column * 2 + 1) & 1 != 0,
        ];
        // ptxas doesn't fuse these products with the differences from the largest score.
        let score = |k: usize| times(products[k], self.scale);
        let one = [score(0), score(1)];
        let two = if Self::TWO { [score(2), score(3)] } else { [NONE; 2] };
        let largest = |scores: [f32; 2]| {
            let a = if there[0] { scores[0] } else { NONE };
            let mut most = a.max(if there[1] { scores[1] } else { NONE });
            most = most.max(warp::shuffle_xor_f32(most, 1));
            most.max(warp::shuffle_xor_f32(most, 2))
        };
        let most = largest(one);
        if column == 0 {
            self.set_most(row, most);
        }
        if Self::TWO {
            let most = largest(two);
            if column == 0 {
                self.set_most(row + 8, most);
            }
        }
        thread::sync_threads();

        let (weights, worth, rose) = self.weigh(sums, 0, one, there);
        let mut others = ([0.0; 2], 0.0, false);
        if Self::TWO {
            others = self.weigh(sums, 1, two, there);
            // The weights go where the largest scores were.
            thread::sync_threads();
        }
        let pair = convert::cvt_bf16x2_f32(weights[0], weights[1]);
        let other = convert::cvt_bf16x2_f32(others.0[0], others.0[1]);
        let set = |pair: u32, other: u32| unsafe {
            *self.word(row * 16 + warp * 4 + column) = pair;
            if Self::TWO {
                *self.word((row + 8) * 16 + warp * 4 + column) = other;
            }
        };
        set(pair, other);
        if rose {
            each!(j in 16 {
                sums.out[j][0] *= worth;
                sums.out[j][1] *= worth;
            });
        }
        if Self::TWO && others.2 {
            each!(j in 16 {
                sums.out[j][2] *= others.1;
                sums.out[j][3] *= others.1;
            });
        }
        thread::sync_threads();
        self.add_values(sums);
        if FINE {
            let rest = |weights: [f32; 2], pair: u32| {
                let (low, high) = convert::cvt_f32x2_bf16x2(pair);
                convert::cvt_bf16x2_f32(weights[0] - low, weights[1] - high)
            };
            let pair = rest(weights, pair);
            let other = if Self::TWO { rest(others.0, other) } else { 0 };
            thread::sync_threads();
            set(pair, other);
            thread::sync_threads();
            self.add_values(sums);
        }
        ahead
    }

    /// Attends to a row's keys from `first` to `end`, the window's before those that the index picked. Gives the sum of
    /// the weights of each head.
    #[inline(always)]
    pub fn attend_to_all<const SHARED: bool, const FINE: bool>(
        &self, sums: &mut Sums, keys: &Keys, first: i32, end: i32,
    ) -> [f32; 2] {
        let window_end = end.min(keys.window);
        let picked = (first - keys.window).max(0);
        let picked_end = (end - keys.window).min(keys.picked);
        let mut ahead = Ahead { codes: [[0; 2]; 8], scales: [0; 8], there: 0 };
        let mut started = false;
        let mut at = first.max(0);
        while at < window_end {
            let count = (window_end - at).min(32);
            if self.thread < 32 {
                let i = self.thread as i32;
                unsafe { *self.place(self.thread) = if i < count { keys.token(at + i) } else { NOWHERE } };
            }
            thread::sync_threads();
            each!(k in 16 {
                let u = self.thread + k * 128;
                let (row, part) = (u >> 6, u & 63);
                let place = unsafe { *self.place(row) };
                let to = unsafe { &raw mut (*self.room).keys[row * PARTS + (part ^ row & 7)] };
                if place != NOWHERE {
                    let rows = if place & RING != 0 { keys.ring } else { keys.current };
                    unsafe { copy4(to, &rows[(place & !RING) as usize * PARTS + part], self.keep) };
                } else {
                    unsafe { *to = Quad(0, 0, 0, 0) };
                }
            });
            unsafe { cp_async_commit_group() };
            unsafe { cp_async_wait_group(0) };
            thread::sync_threads();
            let more = at + 32 >= window_end && picked < picked_end;
            started |= more;
            ahead = self.attend::<SHARED, FINE>(sums, keys, count, 0xFF, more, picked, picked_end);
            thread::sync_threads();
            at += 32;
        }
        if picked < picked_end {
            if !started {
                ahead = self.load::<SHARED>(keys, self.look_up::<SHARED>(keys, picked, picked_end));
            }
            let mut at = picked;
            while at < picked_end {
                let count = (picked_end - at).min(32);
                let there = ahead.there;
                each!(r in 8 {
                    let row = self.warp() * 8 + r;
                    let mut values = (Quad(0, 0, 0, 0), Quad(0, 0, 0, 0));
                    if there >> r & 1 != 0 {
                        values = of_fp4_entry(ahead.codes[r], ahead.scales[r]);
                    }
                    unsafe {
                        (*self.room).keys[row * PARTS + (self.lane() * 2 ^ r)] = values.0;
                        (*self.room).keys[row * PARTS + (self.lane() * 2 + 1 ^ r)] = values.1;
                    }
                });
                thread::sync_threads();
                let more = at + 32 < picked_end;
                ahead = self.attend::<SHARED, FINE>(sums, keys, count, there, more, at + 32, picked_end);
                if more {
                    thread::sync_threads();
                }
                at += 32;
            }
        }
        thread::sync_threads();
        let row = self.head();
        if self.column() == 0 {
            self.set_most(row, sums.total[0]);
            if Self::TWO {
                self.set_most(row + 8, sums.total[1]);
            }
        }
        thread::sync_threads();
        let total = |row| (self.most(row, 0) + self.most(row, 1)) + (self.most(row, 2) + self.most(row, 3));
        [total(row), if Self::TWO { total(row + 8) } else { 0.0 }]
    }

    /// Multiplies the sums with `by`, one over the total weights, turns their last 64 columns back by the row's
    /// position, and writes them as e4m3 with a scale for each 32. The codes pass through the queries' shared memory,
    /// so that they are written in larger pieces.
    #[inline(always)]
    pub fn write<const JOINED: bool>(
        &self, sums: &Sums, by: [f32; 2], position: i32, frequencies: &[f32], mut codes: DisjointSlice<Quad, Grid>,
        mut scales: DisjointSlice<Quad, Grid>, head: usize, policy: u64,
    ) {
        let (row, column, warp) = (self.head(), self.column(), self.warp());
        let turns = warp == 3 && frequencies.len() > 0;
        let mut turn = (0.0, 1.0);
        if turns {
            turn = sin_cos(position as f32 * frequencies[self.lane()]);
        }
        let staged = |at: usize| unsafe { (&raw mut (*self.room).queries[at / 16] as *mut u8).add(at % 16) };
        each!(block in 4 {
            let mut values = [[(0.0f32, 0.0f32); 4]; 2];
            let mut most = [0.0f32; 2];
            each!(k in 4 {
                let j = block * 4 + k;
                let mut x = (sums.out[j][0] * by[0], sums.out[j][1] * by[0]);
                let mut y = (0.0, 0.0);
                if Self::TWO {
                    y = (sums.out[j][2] * by[1], sums.out[j][3] * by[1]);
                }
                if turns && block >= 2 {
                    let lane = ((j - 8) * 4 + column) as u32;
                    let turn = (warp::shuffle_f32(turn.0, lane), warp::shuffle_f32(turn.1, lane));
                    if JOINED {
                        x = turn_back_joined(x, turn);
                    } else {
                        x = turn_back(x, turn);
                        y = turn_back(y, turn);
                    }
                }
                values[0][k] = convert::cvt_f32x2_bf16x2(convert::cvt_bf16x2_f32(x.0, x.1));
                most[0] = most[0].max(values[0][k].0.abs().max(values[0][k].1.abs()));
                if Self::TWO {
                    values[1][k] = convert::cvt_f32x2_bf16x2(convert::cvt_bf16x2_f32(y.0, y.1));
                    most[1] = most[1].max(values[1][k].0.abs().max(values[1][k].1.abs()));
                }
            });
            each!(second in 2 {
                if second == 0 || Self::TWO {
                    let mut most = most[second];
                    most = most.max(warp::shuffle_xor_f32(most, 1));
                    most = most.max(warp::shuffle_xor_f32(most, 2));
                    let scale = scale_for_fp8(most);
                    let by = inverse(scale);
                    let row = row + 8 * second;
                    if self.has_head() {
                        each!(k in 4 {
                            let (a, b) = values[second][k];
                            let pair = fp8((a * by).min(448.0).max(-448.0)) | fp8((b * by).min(448.0).max(-448.0)) << 8;
                            let at = row * 512 + warp * 128 + (block * 4 + k) * 8 + column * 2;
                            unsafe { *(staged(at) as *mut u16) = pair as u16 };
                        });
                        if column == 0 {
                            unsafe { *staged(HEADS * 512 + row * 16 + warp * 4 + block) = scale as u8 };
                        }
                    }
                }
            });
        });
        thread::sync_threads();
        each!(k in 4 {
            if k * 128 < HEADS * 32 {
                let u = self.thread + k * 128;
                let to = place!(codes, head * 32 + u, 1);
                unsafe { store4(to, (*self.room).queries[u], policy) };
            }
        });
        if self.thread < HEADS {
            let to = place!(scales, head + self.thread, 1);
            unsafe { store4(to, (*self.room).queries[HEADS * 32 + self.thread], policy) };
        }
    }
}

/// Rounds a pair to bf16 and turns it by minus the angle whose sine and cosine `turn` has.
#[inline(always)]
fn turn_back(pair: (f32, f32), turn: (f32, f32)) -> (f32, f32) {
    let (x, y) = convert::cvt_f32x2_bf16x2(convert::cvt_bf16x2_f32(pair.0, pair.1));
    (turn.1.mul_add(x, times(turn.0, y)), turn.1.mul_add(y, -times(turn.0, x)))
}

/// The same as the kernels that join parts do it, where ptxas may fuse the first difference.
#[inline(always)]
pub fn turn_back_joined(pair: (f32, f32), turn: (f32, f32)) -> (f32, f32) {
    let (x, y) = convert::cvt_f32x2_bf16x2(convert::cvt_bf16x2_f32(pair.0, pair.1));
    let sine = -turn.0;
    (difference!(turn.1, x, sine, y), sine.mul_add(x, turn.1 * y))
}

macro_rules! attend {
    ($(#[$doc:meta])* $name:ident, $heads:literal, $queries:literal, $tail:literal, $room:literal,
        shared: $shared:literal, fine: $fine:literal, [$(#[$pdl:meta])*] $starts:expr) => {
        $(#[$doc])*
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            $(#[$pdl])*
            #[launch_bounds(128, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), dynamic_shared = $room, requires = (
                slots.len() == positions.len(), top_counts.len() == positions.len(),
                queries.len() == 64 * heads * positions.len(), scales.len() == heads * positions.len(),
                codes.len() == 32 * scales.len(), source <= 4, splits >= 1, heads * splits <= $heads * grid.x,
                positions.len() <= grid.y,
            ))]
            pub fn $name(
                queries: &[Quad], current: &[Quad], ring: &[Quad], before: &[i32], first: i32, entries: &[Entry],
                pages: &[i32], tops: &[i32], top_counts: &[i32], found: &[i32], slots: &[i32], positions: &[i32],
                ring_slots: &[i32], wide: &[f32], narrow: &[u16], frequencies: &[f32], codes: DisjointSlice<Quad, Grid>,
                scales: DisjointSlice<Quad, Grid>, mut parts: DisjointSlice<u64, Grid>,
                mut shares: DisjointSlice<f32, Grid>, scale: f32, heads: u32, first_head: u32, layer: u32, layers: u32,
                source: u32, pages_per_slot: u32, splits: u32,
            ) {
                let _ = launch;
                let (block, row) = (thread::blockIdx_x(), thread::blockIdx_y() as usize);
                let (split, tile) = ((block % splits) as usize, (block / splits) as usize * $heads);
                let (heads, splits) = (heads as usize, splits as usize);
                if row >= positions.len() || tile >= heads {
                    $starts;
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let slot = slots[row] as usize;
                let position = positions[row];
                let start = (position - WINDOW as i32 + 1).max(0);
                let window = position - start + 1;
                $starts;

                let picked = if source < 4 { top_counts[row] } else { 0 };
                let all = window + picked;
                let mut share = (all + splits as i32 - 1) / splits as i32;
                if all >= splits as i32 * 32 {
                    share = share + 31 & !31;
                }
                let from = split as i32 * share;
                let end = all.min(from + share);
                let head = row * heads + tile;
                let sink = first_head as usize + tile;
                if from >= end && splits > 1 {
                    if thread < $heads {
                        let at = ((head + thread) * splits + split) * 2;
                        let of_first = split == 0;
                        let most = if of_first { weight!(wide, narrow, sink + thread) } else { NONE };
                        let total = if of_first { 1.0 } else { 0.0 };
                        put!(shares, at, most);
                        put!(shares, at + 1, total);
                    }
                    return;
                }

                let drop = evict_first();
                let desk = Desk::<$heads, $queries, $tail> {
                    room: DynamicSharedArray::<Room<$queries, $tail>>::get(), thread, scale: scale * LOG2_E,
                    keep: evict_last(),
                };
                desk.copy_queries(queries, head * PARTS, drop);
                let (group, warp) = (desk.head(), desk.warp());
                let mut sums = Sums { most: [NONE; 2], total: [0.0; 2], out: [[0.0; 4]; 16] };
                if split == 0 && desk.has_head() {
                    sums.most[0] = weight!(wide, narrow, sink + group) * LOG2_E;
                    if warp == 0 {
                        sums.total[0] = 1.0;
                    }
                }
                if split == 0 && $heads == 16 {
                    sums.most[1] = weight!(wide, narrow, sink + group + 8) * LOG2_E;
                    if warp == 0 {
                        sums.total[1] = 1.0;
                    }
                }
                let ring_slot = if ring_slots.len() > 0 { ring_slots[slot] as usize } else { slot };
                let keys = Keys {
                    current, ring, before, first, entries, found, tops, pages, row,
                    ring_base: (ring_slot * layers as usize + layer as usize) * WINDOW,
                    table: (slot * SOURCES + source as usize) * pages_per_slot as usize, start, window, picked,
                };
                unsafe { cp_async_wait_group(0) };
                thread::sync_threads();
                let total = desk.attend_to_all::<$shared, $fine>(&mut sums, &keys, from, end);

                if splits > 1 {
                    if desk.has_head() {
                        each!(second in 2 {
                            if second == 0 || $heads == 16 {
                                let at = (head + group + 8 * second) * splits + split;
                                if thread == group * 4 {
                                    let most = sums.most[second];
                                    put!(shares, at * 2, if most == NONE { NONE } else { most * LN_2 });
                                    put!(shares, at * 2 + 1, total[second]);
                                }
                                each!(j in 16 {
                                    let (low, high) = (sums.out[j][2 * second], sums.out[j][2 * second + 1]);
                                    let pair = low.to_bits() as u64 | (high.to_bits() as u64) << 32;
                                    put!(parts, at * 256 + warp * 64 + j * 4 + thread % 4, pair);
                                });
                            }
                        });
                    }
                    return;
                }
                let by = [1.0 / total[0].max(1e-20), if $heads == 16 { 1.0 / total[1].max(1e-20) } else { 0.0 }];
                desk.write::<false>(&sums, by, position, frequencies, codes, scales, head, drop);
            }
        }
    };
}

macro_rules! attend_all {
    ($heads:literal, $queries:literal, $tail:literal, $room:literal; $($shared:literal $fine:literal
        $(#[$doc:meta])* $name:ident, $early:ident;)*) => { $(
        attend! {
            $(#[$doc])*
            ///
            /// The block has this kernel's number of heads, and `splits` of them share a row's keys. These follow one
            /// another in a row of the grid, which has `heads / HEADS * splits` blocks. The original has a third
            /// dimension for that, which the host can't launch here, and starts them in the same order.
            $name, $heads, $queries, $tail, $room, shared: $shared, fine: $fine, [] ()
        }
        attend! {
            /// The same, started before the launches that write its inputs are done. It reads a row's slot and position
            /// before it waits, as the original does: these are there before the pass starts.
            $early, $heads, $queries, $tail, $room, shared: $shared, fine: $fine, [#[programmatic_dependent_launch]] {
                let_the_next_kernel_start();
                wait_for_the_kernel_before();
            }
        }
    )* };
}

attend_all! { 16, 1024, 256, 50176;
    false false
    /// `lctx_csa2_flash_decode_cqsp_splitk_kernel<false, 16, false, false>` (:2451), and with one split
    /// `rt_csa2_swa_flash_attn_cqsp_v2_kernel` (src/runtime/11_csa2_flash_attn.cuh:48).
    attend_16, attend_16_early;
    false true
    /// `lctx_csa2_flash_decode_cqsp_splitk_kernel<true, 16, false, false>`, which adds what the weights lose as bf16.
    attend_16_fine, attend_16_fine_early;
}
attend_all! { 8, 512, 224, 41856;
    false false
    /// `lctx_csa2_flash_decode_cqsp_splitk_kernel<false, 8, false, false>`
    attend_8, attend_8_early;
    true false
    /// `lctx_csa2_flash_decode_cqsp_splitk_kernel<false, 8, true, false>`, where each lane looks up one entry.
    attend_8_shared, attend_8_shared_early;
    false true
    /// `lctx_csa2_flash_decode_cqsp_splitk_kernel<true, 8, false, false>`, which adds what the weights lose as bf16.
    attend_8_fine, attend_8_fine_early;
}
attend_all! { 4, 256, 224, 37760;
    false false
    /// `lctx_csa2_flash_decode_cqsp_splitk_kernel<false, 4, false, false>`
    attend_4, attend_4_early;
    true false
    /// `lctx_csa2_flash_decode_cqsp_splitk_kernel<false, 4, true, false>`, where each lane looks up one entry.
    attend_4_shared, attend_4_shared_early;
    false true
    /// `lctx_csa2_flash_decode_cqsp_splitk_kernel<true, 4, false, false>`, which adds what the weights lose as bf16.
    attend_4_fine, attend_4_fine_early;
}

/// The shared memory of a block that goes through three splits, with what a lane has of the first two.
#[repr(C, align(16))]
pub struct LongRoom<const QUERIES: usize, const PARTS: usize> {
    room: Room<QUERIES, 224>,
    parts: [[f32; 2]; PARTS],
}

const _: () = assert!(size_of::<LongRoom<512, 4096>>() == 74624);
const _: () = assert!(size_of::<LongRoom<256, 2048>>() == 54144);

macro_rules! attend_in_turn {
    ($(#[$doc:meta])* $name:ident, $heads:literal, $queries:literal, $parts:literal, $room:literal, $fine:literal) => {
        $(#[$doc])*
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128)]
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), dynamic_shared = $room, requires = (
                slots.len() == positions.len(), top_counts.len() == positions.len(),
                queries.len() == 64 * heads * positions.len(), scales.len() == heads * positions.len(),
                codes.len() == 32 * scales.len(), source <= 4, heads <= $heads * grid.x, positions.len() <= grid.y,
            ))]
            pub fn $name(
                queries: &[Quad], current: &[Quad], ring: &[Quad], before: &[i32], first: i32, entries: &[Entry],
                pages: &[i32], tops: &[i32], top_counts: &[i32], found: &[i32], slots: &[i32], positions: &[i32],
                ring_slots: &[i32], wide: &[f32], narrow: &[u16], frequencies: &[f32], codes: DisjointSlice<Quad, Grid>,
                scales: DisjointSlice<Quad, Grid>, scale: f32, heads: u32, first_head: u32, layer: u32, layers: u32,
                source: u32, pages_per_slot: u32,
            ) {
                let _ = launch;
                let tile = thread::blockIdx_x() as usize * $heads;
                let row = thread::blockIdx_y() as usize;
                let heads = heads as usize;
                if row >= positions.len() || tile >= heads {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let slot = slots[row] as usize;
                let position = positions[row];
                let start = (position - WINDOW as i32 + 1).max(0);
                let window = position - start + 1;
                let picked = if source < 4 { top_counts[row] } else { 0 };
                let all = window + picked;
                let mut share = (all + 2) / 3;
                if all >= 96 {
                    share = share + 31 & !31;
                }

                let drop = evict_first();
                let long = DynamicSharedArray::<LongRoom<$queries, $parts>>::get();
                let desk = Desk::<$heads, $queries, 224> {
                    room: unsafe { &raw mut (*long).room }, thread, scale: scale * LOG2_E, keep: evict_last(),
                };
                let head = row * heads + tile;
                desk.copy_queries(queries, head * PARTS, drop);
                let (group, warp) = (desk.head(), desk.warp());
                let at = first_head as usize + tile + group;
                let sink = if desk.has_head() { weight!(wide, narrow, at) } else { NONE };
                let ring_slot = if ring_slots.len() > 0 { ring_slots[slot] as usize } else { slot };
                let keys = Keys {
                    current, ring, before, first, entries, found, tops, pages, row,
                    ring_base: (ring_slot * layers as usize + layer as usize) * WINDOW,
                    table: (slot * SOURCES + source as usize) * pages_per_slot as usize, start, window, picked,
                };
                unsafe { cp_async_wait_group(0) };
                thread::sync_threads();

                // A lane's part of a split is in this column of its warp's 16 rows, so that no two lanes share a bank.
                let part = |split: usize, j: usize| unsafe {
                    &raw mut (*long).parts[((split * 4 + warp) * 16 + j) * ($heads * 4) + group * 4 + thread % 4]
                };
                let mut most = [NONE; 3];
                let mut totals = [0.0f32; 3];
                let mut sums;
                macro_rules! split {
                    ($split:literal) => {
                        let from = $split * share;
                        let end = all.min(from + share);
                        sums = Sums { most: [NONE; 2], total: [0.0; 2], out: [[0.0; 4]; 16] };
                        if from < end {
                            if $split == 0 && desk.has_head() {
                                sums.most[0] = sink * LOG2_E;
                                if warp == 0 {
                                    sums.total[0] = 1.0;
                                }
                            }
                            let total = desk.attend_to_all::<false, $fine>(&mut sums, &keys, from, end);
                            most[$split] = if sums.most[0] == NONE { NONE } else { sums.most[0] * LN_2 };
                            totals[$split] = total[0];
                        }
                        if $split < 2 {
                            if desk.has_head() {
                                each!(j in 16 {
                                    unsafe { *part($split, j) = [sums.out[j][0], sums.out[j][1]] };
                                });
                            }
                            thread::sync_threads();
                        }
                    };
                }
                split!(0);
                split!(1);
                split!(2);

                let largest = most[0].max(most[1]).max(most[2]);
                let worth = |split: usize| {
                    if totals[split] > 0.0 && most[split] > NONE { exp(most[split] - largest) } else { 0.0 }
                };
                let (a, b, c) = (worth(0), worth(1), worth(2));
                let total = b.mul_add(totals[1], a.mul_add(totals[0], c * totals[2]));
                let by = 1.0 / total.max(1e-20);
                thread::sync_threads();
                each!(j in 16 {
                    let (mut x, mut y) = (0.0, 0.0);
                    if a > 0.0 && desk.has_head() {
                        let it = unsafe { *part(0, j) };
                        (x, y) = (it[0].mul_add(a, x), it[1].mul_add(a, y));
                    }
                    if b > 0.0 && desk.has_head() {
                        let it = unsafe { *part(1, j) };
                        (x, y) = (it[0].mul_add(b, x), it[1].mul_add(b, y));
                    }
                    if c > 0.0 {
                        (x, y) = (sums.out[j][0].mul_add(c, x), sums.out[j][1].mul_add(c, y));
                    }
                    sums.out[j] = [x * by, y * by, 0.0, 0.0];
                });
                desk.write::<true>(&sums, [1.0, 0.0], position, frequencies, codes, scales, head, drop);
            }
        }
    };
}

attend_in_turn! {
    /// `lctx_csa2_flash_decode_cqsp_serial3_kernel<false, 8>` (:3119): a block of eight heads goes through three splits
    /// of a row's keys and joins them.
    attend_8_in_turn, 8, 512, 4096, 74624, false
}
attend_in_turn! {
    /// `lctx_csa2_flash_decode_cqsp_serial3_kernel<false, 4>`
    attend_4_in_turn, 4, 256, 2048, 54144, false
}
attend_in_turn! {
    /// `lctx_csa2_flash_decode_cqsp_serial3_kernel<true, 8>`, which adds what the weights lose as bf16.
    attend_8_in_turn_fine, 8, 512, 4096, 74624, true
}
attend_in_turn! {
    /// `lctx_csa2_flash_decode_cqsp_serial3_kernel<true, 4>`, which adds what the weights lose as bf16.
    attend_4_in_turn_fine, 4, 256, 2048, 54144, true
}

macro_rules! join_splits {
    ($(#[$doc:meta])* $name:ident, [$(#[$pdl:meta])*] $starts:expr) => {
        $(#[$doc])*
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            $(#[$pdl])*
            #[launch_bounds(128)]
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                frequencies.len() == 32, splits <= 32, shares.len() >= 2 * splits * heads * positions.len(),
                parts.len() >= 128 * splits * heads * positions.len(), codes.len() == 128 * heads * positions.len(),
                scales.len() == 16 * heads * positions.len(), heads <= grid.x, positions.len() <= grid.y,
            ))]
            pub fn $name(
                parts: &[Quad], shares: &[f32], positions: &[i32], frequencies: &[f32],
                mut codes: DisjointSlice<u32, Grid>, mut scales: DisjointSlice<u8, Grid>, current: &[u64],
                mut ring: DisjointSlice<u64, Grid>, slots: &[i32], layer: u32, layers: u32, heads: u32, splits: u32,
            ) {
                static mut WORTHS: SharedArray<f32, 32> = SharedArray::UNINIT;
                static mut BY: SharedArray<f32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let head = thread::blockIdx_x() as usize;
                let row = thread::blockIdx_y() as usize;
                let (heads, splits) = (heads as usize, splits as usize);
                if row >= positions.len() || head >= heads {
                    $starts;
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let turns = thread >= 112;
                let mut turn = [(0.0, 1.0); 2];
                if turns {
                    let position = positions[row] as f32;
                    turn = [
                        sin_cos(position * frequencies[(thread - 112) * 2]),
                        sin_cos(position * frequencies[(thread - 112) * 2 + 1]),
                    ];
                }
                // The row's own key goes into the ring, if the launch says where. No block reads the ring any more.
                let mut place = usize::MAX;
                if head == 0 && slots.len() > 0 {
                    let base = (slots[row] as usize * layers as usize + layer as usize) * WINDOW;
                    place = (base + (positions[row] as usize & WINDOW - 1)) * 128 + thread;
                }
                $starts;
                if place != usize::MAX {
                    put!(ring, place, current[row * 128 + thread]);
                }

                let at = (row * heads + head) * splits;
                if thread < 32 {
                    let there = thread < splits;
                    let most = if there { shares[(at + thread) * 2] } else { NONE };
                    let share = if there { shares[(at + thread) * 2 + 1] } else { 0.0 };
                    let mut largest = most;
                    let mut off = 16;
                    #[unroll]
                    for _ in 0..5 {
                        largest = largest.max(warp::shuffle_xor_f32(largest, off));
                        off /= 2;
                    }
                    let worth = if there && share > 0.0 && most > NONE { exp(most - largest) } else { 0.0 };
                    if there {
                        unsafe { WORTHS[thread] = worth };
                    }
                    let mut sum = times(share, worth);
                    let mut off = 16;
                    #[unroll]
                    for _ in 0..5 {
                        sum += warp::shuffle_xor_f32(sum, off);
                        off /= 2;
                    }
                    if thread == 0 {
                        unsafe { BY[0] = 1.0 / sum.max(1e-20) };
                    }
                }
                thread::sync_threads();

                let by = unsafe { BY[0] };
                let mut sum = [0.0f32; 4];
                let mut split = 0;
                while split < splits {
                    let worth = unsafe { WORTHS[split] };
                    if worth > 0.0 {
                        let part = parts[(at + split) * 128 + thread];
                        sum[0] = f32::from_bits(part.0).mul_add(worth, sum[0]);
                        sum[1] = f32::from_bits(part.1).mul_add(worth, sum[1]);
                        sum[2] = f32::from_bits(part.2).mul_add(worth, sum[2]);
                        sum[3] = f32::from_bits(part.3).mul_add(worth, sum[3]);
                    }
                    split += 1;
                }
                let mut pairs = [(sum[0] * by, sum[1] * by), (sum[2] * by, sum[3] * by)];
                if turns {
                    pairs = [turn_back_joined(pairs[0], turn[0]), turn_back_joined(pairs[1], turn[1])];
                }
                let (a, b) = convert::cvt_f32x2_bf16x2(convert::cvt_bf16x2_f32(pairs[0].0, pairs[0].1));
                let (c, d) = convert::cvt_f32x2_bf16x2(convert::cvt_bf16x2_f32(pairs[1].0, pairs[1].1));
                let mut most = a.abs().max(b.abs()).max(c.abs().max(d.abs()));
                most = most.max(warp::shuffle_xor_f32(most, 1));
                most = most.max(warp::shuffle_xor_f32(most, 2));
                most = most.max(warp::shuffle_xor_f32(most, 4));
                let scale = scale_for_fp8(most);
                let by = inverse(scale);
                let code = |value: f32| fp8((value * by).min(448.0).max(-448.0));
                let to = row * heads + head;
                put!(codes, to * 128 + thread, code(a) | code(b) << 8 | code(c) << 16 | code(d) << 24);
                if thread % 8 == 0 {
                    put!(scales, to * 16 + thread / 8, scale as u8);
                }
            }
        }
    };
}

join_splits! {
    /// `lctx_csa2_flash_split_merge_kernel` (:3767): joins the parts of a head's row, turns the last 64 columns back by
    /// the row's position, and rounds the result to e4m3 with a scale for each 32 numbers. The first head's block may
    /// also put the row's key into the ring.
    join_splits, [] ()
}
join_splits! {
    /// `lctx_csa2_flash_split_merge_pdl_kernel<true>` (:3792): the same, started before the launch that writes the
    /// parts is done.
    join_splits_early, [#[programmatic_dependent_launch]] {
        let_the_next_kernel_start();
        wait_for_the_kernel_before();
    }
}
