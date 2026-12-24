//! The drafter's head in two factors: `vt` takes a hidden state to its rank's few hundred values, and those times the
//! int8 matrix `u` are near the logits. Then the likeliest tokens of a draft can get their exact logits from the head's
//! own matrix.
//!
//! The paths and lines are those of include/ds41_dspark_svd_head.cuh of ds41-fast, at the commit in upstreams.json.
//! Matrices come as words of sixteen bytes, and `wide` is how many of those a row has.

use crate::hint;
use crate::values::{finite, spread, sum_of_warp};
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, dotprod, kernel, launch_bounds, launch_contract, ptx_asm, thread,
    warp, wmma,
};
use ds41_common::{Grid, NOTHING, Quad, put, take};

/// The words of a hidden state in bf16.
const HIDDEN: usize = 640;
/// The least that the shortlist takes a logit for.
const LEAST: f32 = -3.4e38;
/// Blocks that share a draft's vocabulary when they look for its likeliest tokens.
const SHARES: usize = 32;

/// `bf16_u4_to_fp16_u4` (:314): eight values of bf16 as half floats, whose greatest value is 65504.
#[inline(always)]
fn to_half(from: Quad) -> Quad {
    let two = |both: u32| {
        let (a, b) = convert::cvt_f32x2_bf16x2(both);
        let within = |value: f32| value.min(65504.0).max(-65504.0);
        let it: u32;
        unsafe {
            ptx_asm!(
                "{ cvt.rn.f16x2.f32 %0, %1, %2; }",
                out("=r") it, in("f") within(b), in("f") within(a), options(register_only),
            )
        };
        it
    };
    Quad(two(from.0), two(from.1), two(from.2), two(from.3))
}

/// Adds the products of four int8 and four bf16, which it sums from the last to the first.
#[inline(always)]
fn add_four(sum: f32, bytes: u32, first: u32, second: u32) -> f32 {
    let one = |at: u32| (bytes >> at) as u8 as i8 as f32;
    let (a, b) = convert::cvt_f32x2_bf16x2(first);
    let (c, d) = convert::cvt_f32x2_bf16x2(second);
    sum + one(0).mul_add(a, one(8).mul_add(b, one(16).mul_add(c, one(24) * d)))
}

/// Adds the products of sixteen int8 and as many bf16.
#[inline(always)]
fn add_sixteen(sum: f32, bytes: [u32; 4], first: Quad, second: Quad) -> f32 {
    let sum = add_four(sum, bytes[0], first.0, first.1);
    let sum = add_four(sum, bytes[1], first.2, first.3);
    let sum = add_four(sum, bytes[2], second.0, second.1);
    add_four(sum, bytes[3], second.2, second.3)
}

/// Adds the products of eight pairs of values, from the last to the first.
#[inline(always)]
fn add_eight(sum: f32, x: Quad, of: [(f32, f32); 4]) -> f32 {
    let two = |sum: f32, both: u32, of: (f32, f32)| {
        let (a, b) = convert::cvt_f32x2_bf16x2(both);
        a.mul_add(of.0, b.mul_add(of.1, sum))
    };
    two(two(two(two(sum, x.3, of[3]), x.2, of[2]), x.1, of[1]), x.0, of[0])
}

/// `dspark_svd_project_gemv_kernel` (:334): up to eight hidden states times a row of `vt` for each warp. Those with
/// `any` take fewer than `$m` states too.
macro_rules! factor {
    ($name:ident, $m:literal, $any:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(64, 8)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 2, 1), requires = (rank <= 2 * grid.x))]
            pub fn $name(x: &[Quad], vt: &[u128], mut z: DisjointSlice<f32, Grid>, m: u32, rank: u32) {
                let _ = launch;
                let (m, rank) = (m as usize, rank as usize);
                let lane = thread::threadIdx_x() as usize;
                let row = thread::blockIdx_x() as usize * 2 + thread::threadIdx_y() as usize;
                if row >= rank {
                    return;
                }
                let last = hint::evict_last();
                let mut sums = [0.0f32; $m];
                let mut at = lane;
                while at < HIDDEN {
                    let now = hint::load4(&vt[row * HIDDEN + at], last);
                    let now = [
                        convert::cvt_f32x2_f16x2(now[0]), convert::cvt_f32x2_f16x2(now[1]),
                        convert::cvt_f32x2_f16x2(now[2]), convert::cvt_f32x2_f16x2(now[3]),
                    ];
                    let mut i = 0;
                    #[unroll]
                    while i < $m {
                        if !$any || i < m {
                            sums[i] = add_eight(sums[i], x[i * HIDDEN + at], now);
                        }
                        i += 1;
                    }
                    at += 32;
                }
                let mut i = 0;
                #[unroll]
                while i < $m {
                    if !$any || i < m {
                        let sum = sum_of_warp(sums[i]);
                        if lane == 0 {
                            put!(z, i * rank + row, sum);
                        }
                    }
                    i += 1;
                }
            }
        }
    };
}
factor!(factor1, 1, false);
factor!(factor4, 4, true);
factor!(factor5, 5, false);
factor!(factor7, 7, false);
factor!(factor8, 8, true);

/// `dspark_svd_screen_dp4a_kernel` (:632): up to eight states of int8 times four rows of `u` for each warp, eight lanes
/// to a row. It takes 256 values at a time, for which `Z` has the states' part. Those with `any` take fewer than `$m`
/// states too.
macro_rules! screen {
    ($name:ident, $m:literal, $any:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 8)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (n <= 16 * grid.x))]
            pub fn $name(
                z: &[u32], z_scales: &[f32], u: &[u128], scales: &[f32], mut y: DisjointSlice<f32, Grid>, m: u32,
                n: u32, rank: u32,
            ) {
                static mut Z: SharedArray<u32, { $m * 64 }> = SharedArray::UNINIT;
                static mut SCALES: SharedArray<f32, $m> = SharedArray::UNINIT;
                let _ = launch;
                let (m, n) = (m as usize, n as usize);
                let (lane, warp) = (thread::threadIdx_x() as usize, thread::threadIdx_y() as usize);
                let (thread, part) = (warp * 32 + lane, lane % 8);
                let row = (thread::blockIdx_x() as usize * 4 + warp) * 4 + lane / 8;
                let (words, wide) = (rank as usize / 4, rank as usize / 16);
                if thread < $m {
                    unsafe { SCALES[thread] = if !$any || thread < m { z_scales[thread] } else { 0.0 } };
                }
                let last = hint::evict_last();
                let mut sums = [0i32; $m];
                let mut first = 0;
                while first < words {
                    let count = if words - first < 64 { words - first } else { 64 };
                    let mut at = thread;
                    while at < $m * count {
                        let (i, word) = (at / count, at % count);
                        let value = if !$any || i < m { z[i * words + first + word] } else { 0 };
                        unsafe { Z[i * 64 + word] = value };
                        at += 128;
                    }
                    thread::sync_threads();
                    if row < n {
                        let at = first / 4 + part * 2;
                        let load = |at: usize| if at < wide { hint::load4(&u[row * wide + at], last) } else { [0; 4] };
                        let (a, b) = (load(at), load(at + 1));
                        let mut i = 0;
                        #[unroll]
                        while i < $m {
                            if !$any || i < m {
                                let mut k = 0;
                                #[unroll]
                                while k < 8 {
                                    let bytes = if k < 4 { a[k % 4] } else { b[k % 4] };
                                    let of = unsafe { Z[i * 64 + part * 8 + k] };
                                    sums[i] = dotprod::dp4a_s32(bytes, of, sums[i]);
                                    k += 1;
                                }
                            }
                            i += 1;
                        }
                    }
                    first += 64;
                    if first < words {
                        thread::sync_threads();
                    }
                }
                // The lanes of a row past the end go on too, because a shuffle takes a whole warp.
                let scale = if part == 0 && row < n { scales[row] } else { 0.0 };
                let mut i = 0;
                #[unroll]
                while i < $m {
                    if !$any || i < m {
                        let sum = sums[i];
                        let sum = sum.wrapping_add(warp::shuffle_down(sum as u32, 4) as i32);
                        let sum = sum.wrapping_add(warp::shuffle_down(sum as u32, 2) as i32);
                        let sum = sum.wrapping_add(warp::shuffle_down(sum as u32, 1) as i32);
                        if part == 0 && row < n {
                            let of_state = unsafe { SCALES[i] };
                            put!(y, i * n + row, sum as f32 * of_state * scale);
                        }
                    }
                    i += 1;
                }
            }
        }
    };
}
screen!(screen1, 1, false);
screen!(screen4, 4, true);
screen!(screen5, 5, false);
screen!(screen7, 7, false);
screen!(screen8, 8, true);

/// What the two kinds of tile differ in.
macro_rules! of_kind {
    (number project) => { f32 };
    (number screen) => { i32 };
    (state project, $words:expr) => { to_half($words) };
    (state screen, $words:expr) => { $words };
    (add project, $sums:expr, $a:expr, $b:expr) => { wmma::mma_m16n8k16_f32_f16($sums, $a, $b) };
    (add screen, $sums:expr, $a:expr, $b:expr) => { wmma::mma_m16n8k32_s32_s8($sums, $a, $b) };
    (scale project, $sum:expr, $by:expr, $of:expr) => { $sum };
    (scale screen, $sum:expr, $by:expr, $of:expr) => { $sum as f32 * $by * $of };
}

/// `dspark_svd_project_mma_kernel` (:397) and `dspark_svd_screen_int8_mma_kernel` (:727): `$m_tile` rows of `x` times
/// `$n_tile` rows of `w`, eight words of each at a time. `X` and `W` have two halves, and the kernel fills one while it
/// multiplies the other. What is left of a row after the last eight words goes at the end. The first kind has bf16
/// times half floats, and the second one int8, whose sums the scales of both rows make logits of.
macro_rules! tiles {
    (
        $name:ident, $kind:ident, $m_tile:literal, $n_tile:literal, $m_warps:literal, $n_warps:literal, $threads:literal
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            /// How many tiles of 16 by 8 a warp has.
            const ROWS: usize = $m_tile / $m_warps / 16;
            const COLUMNS: usize = $n_tile / $n_warps / 8;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                n <= $n_tile * grid.x, m <= $m_tile * grid.y,
            ))]
            pub fn $name(
                x: &[Quad], x_scales: &[f32], w: &[u128], scales: &[f32], mut y: DisjointSlice<f32, Grid>, m: u32,
                n: u32, wide: u32,
            ) {
                static mut X: SharedArray<Quad, { 2 * $m_tile * 8 }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<Quad, { 2 * $n_tile * 8 }, 16> = SharedArray::UNINIT;
                let _ = (launch, x_scales, scales);
                let (m, n, wide) = (m as usize, n as usize, wide as usize);
                let first_row = thread::blockIdx_y() as usize * $m_tile;
                let first_column = thread::blockIdx_x() as usize * $n_tile;
                if first_row >= m || first_column >= n {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let warp_row = warp / $n_warps * (16 * ROWS);
                let warp_column = warp % $n_warps * (8 * COLUMNS);
                let row = first_row + warp_row;
                let last = hint::evict_last();

                /// Fills half `$stage` with `$words` words of each row, from word `$from` on.
                macro_rules! fill {
                    ($stage:expr, $from:expr, $words:expr) => {
                        let (from, words) = ($from, $words);
                        let mut at = thread;
                        while at < $m_tile * words {
                            let (r, c) = (at / words, at % words);
                            let row = first_row + r;
                            let value = if row < m { x[row * wide + from + c] } else { NOTHING };
                            let value = of_kind!(state $kind, value);
                            unsafe { X[$stage * ($m_tile * 8) + r * 8 + (c ^ r % 8)] = value };
                            at += $threads;
                        }
                        let mut at = thread;
                        while at < $n_tile * words {
                            let (r, c) = (at / words, at % words);
                            let row = first_column + r;
                            let value = if row < n { hint::load4(&w[row * wide + from + c], last) } else { [0; 4] };
                            let value = Quad(value[0], value[1], value[2], value[3]);
                            unsafe { W[$stage * ($n_tile * 8) + r * 8 + (c ^ r % 8)] = value };
                            at += $threads;
                        }
                    };
                }

                let mut sums = [[[0 as of_kind!(number $kind); 4]; COLUMNS]; ROWS];
                let (steps, rest) = (wide / 8, wide % 8);
                if steps > 0 {
                    fill!(0, 0, 8);
                    thread::sync_threads();
                }
                let mut step = 0;
                while step < steps + (rest > 0) as usize {
                    let mut parts = 4;
                    if step + 1 < steps {
                        fill!(1 - step % 2, 8 * step + 8, 8);
                    }
                    let mut stage = step % 2;
                    if step == steps {
                        (stage, parts) = (0, rest / 2);
                        fill!(0, 8 * step, rest);
                        thread::sync_threads();
                    }
                    let mut part = 0;
                    while part < parts && row < m {
                        let mut a = [[0u32; 4]; ROWS];
                        let mut i = 0;
                        #[unroll]
                        while i < ROWS {
                            if row + 16 * i < m {
                                let r = warp_row + 16 * i + lane % 16;
                                let at = stage * ($m_tile * 8) + r * 8 + (part * 2 + lane / 16 ^ r % 8);
                                a[i] = unsafe { wmma::ldmatrix_x4(&raw const X[at] as *const u32) };
                            }
                            i += 1;
                        }
                        let mut j = 0;
                        #[unroll]
                        while j < COLUMNS {
                            let r = warp_column + 8 * j + lane % 8;
                            let at = stage * ($n_tile * 8) + r * 8 + (part * 2 + lane / 8 % 2 ^ r % 8);
                            let b = unsafe { wmma::ldmatrix_x2(&raw const W[at] as *const u32) };
                            let mut i = 0;
                            #[unroll]
                            while i < ROWS {
                                if row + 16 * i < m {
                                    sums[i][j] = unsafe { of_kind!(add $kind, sums[i][j], a[i], b) };
                                }
                                i += 1;
                            }
                            j += 1;
                        }
                        part += 1;
                    }
                    thread::sync_threads();
                    step += 1;
                }

                let mut j = 0;
                #[unroll]
                while j < COLUMNS {
                    let column = first_column + warp_column + 8 * j + lane % 4 * 2;
                    let mut i = 0;
                    #[unroll]
                    while i < ROWS {
                        let mut side = 0;
                        #[unroll]
                        while side < 4 {
                            let (row, column) = (row + 16 * i + lane / 4 + side / 2 * 8, column + side % 2);
                            if row < m && column < n {
                                let value = of_kind!(scale $kind, sums[i][j][side], x_scales[row], scales[column]);
                                put!(y, row * n + column, value);
                            }
                            side += 1;
                        }
                        i += 1;
                    }
                    j += 1;
                }
            }
        }
    };
}
tiles!(factor_tiles16, project, 16, 32, 1, 4, 128);
tiles!(factor_tiles32, project, 32, 32, 2, 4, 256);
tiles!(factor_tiles64, project, 64, 32, 4, 2, 256);
tiles!(screen_tiles16, screen, 16, 64, 1, 8, 256);
tiles!(screen_tiles32, screen, 32, 64, 2, 4, 256);
tiles!(screen_tiles48, screen, 48, 64, 3, 4, 384);
tiles!(screen_tiles64, screen, 64, 64, 4, 2, 256);
tiles!(screen_tiles80, screen, 80, 32, 5, 2, 320);
tiles!(screen_tiles96, screen, 96, 64, 6, 2, 384);
tiles!(screen_tiles128, screen, 128, 64, 4, 2, 256);

/// `dspark_svd_strided_topk_kernel` (:898): the likeliest `$each` tokens of a block's share of a draft's vocabulary,
/// which is every 32nd run of 32 tokens. A thread keeps its best `$own`, and then the block takes its best one again
/// and again.
macro_rules! best_of_share {
    ($name:ident, $each:literal, $own:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 8)]
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                32 <= grid.x, m <= grid.y,
            ))]
            pub fn $name(logits: &[f32], mut out: DisjointSlice<i32, Grid>, m: u32, n: u32) {
                static mut VALUES: SharedArray<f32, { 128 * $own }> = SharedArray::UNINIT;
                static mut TOKENS: SharedArray<i32, { 128 * $own }> = SharedArray::UNINIT;
                static mut BEST: SharedArray<f32, 128> = SharedArray::UNINIT;
                static mut PLACE: SharedArray<i32, 128> = SharedArray::UNINIT;
                let _ = launch;
                let (share, draft) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
                if share >= SHARES || draft >= m as usize {
                    return;
                }
                let (thread, n) = (thread::threadIdx_x() as usize, n as usize);
                let mut values = [LEAST; $own];
                let mut tokens = [-1i32; $own];
                let mut run = share + thread / 32 * SHARES;
                while run < n.div_ceil(32) {
                    let token = run * 32 + thread % 32;
                    if token < n {
                        let value = logits[draft * n + token];
                        let mut open = finite(value) && value > values[$own - 1];
                        let mut k = $own - 1;
                        #[unroll]
                        while k > 0 {
                            let further = open && value > values[k - 1];
                            if further {
                                (values[k], tokens[k]) = (values[k - 1], tokens[k - 1]);
                            } else if open {
                                (values[k], tokens[k]) = (value, token as i32);
                            }
                            open = further;
                            k -= 1;
                        }
                        if open {
                            (values[0], tokens[0]) = (value, token as i32);
                        }
                    }
                    run += SHARES * 4;
                }
                let mut k = 0;
                #[unroll]
                while k < $own {
                    unsafe {
                        VALUES[k * 128 + thread] = values[k];
                        TOKENS[k * 128 + thread] = tokens[k];
                    }
                    k += 1;
                }
                thread::sync_threads();
                let mut place = 0;
                while place < $each {
                    let (mut best, mut at) = (LEAST, -1i32);
                    let mut k = 0;
                    #[unroll]
                    while k < $own {
                        let value = unsafe { VALUES[k * 128 + thread] };
                        if value > best {
                            (best, at) = (value, (k * 128 + thread) as i32);
                        }
                        k += 1;
                    }
                    unsafe { (BEST[thread], PLACE[thread]) = (best, at) };
                    thread::sync_threads();
                    let mut apart = 64;
                    while apart > 0 {
                        if thread < apart {
                            unsafe {
                                if BEST[thread + apart] > BEST[thread] {
                                    BEST[thread] = BEST[thread + apart];
                                    PLACE[thread] = PLACE[thread + apart];
                                }
                            }
                        }
                        thread::sync_threads();
                        apart /= 2;
                    }
                    if thread == 0 {
                        let at = unsafe { PLACE[0] };
                        let token = if at >= 0 { unsafe { TOKENS[at as usize] } } else { -1 };
                        if token >= 0 {
                            unsafe { VALUES[at as usize] = LEAST };
                        }
                        put!(out, (draft * SHARES + share) * $each + place, if token >= 0 { token } else { -1 });
                    }
                    thread::sync_threads();
                    place += 1;
                }
            }
        }
    };
}
best_of_share!(best_of_share2, 2, 2);
best_of_share!(best_of_share4, 4, 4);
best_of_share!(best_of_share8, 8, 4);
best_of_share!(best_of_share16, 16, 4);

/// How the exact matrix comes: as int8, in two planes of nibbles whose high one has the sign turned over, or as bf16.
macro_rules! exact {
    (row bf16, $w:ident, $low:ident, $at:expr, $cached:expr, $first:expr) => {
        exact!(row whole, $w, $low, $at, $cached, $first)
    };
    (row whole, $w:ident, $low:ident, $at:expr, $cached:expr, $first:expr) => {{
        let words = &$w[$at];
        if $cached {
            let words = *words;
            [words as u32, (words >> 32) as u32, (words >> 64) as u32, (words >> 96) as u32]
        } else {
            hint::load4(words, $first)
        }
    }};
    (row split, $w:ident, $low:ident, $at:expr, $cached:expr, $first:expr) => {{
        let (high, low) = ($w[$at], $low[$at]);
        let four = |high: u32, low: u32| (spread(high & 0xFFFF) << 4 | spread(low & 0xFFFF)) ^ 0x8080_8080;
        let (a, b, c, d) = (high as u32, (high >> 32) as u32, low as u32, (low >> 32) as u32);
        [four(a, c), four(a >> 16, c >> 16), four(b, d), four(b >> 16, d >> 16)]
    }};
    (add bf16, $sum:expr, $row:expr, $x:ident, $at:expr) => {{
        let row = $row;
        let of = [
            convert::cvt_f32x2_bf16x2(row[0]), convert::cvt_f32x2_bf16x2(row[1]),
            convert::cvt_f32x2_bf16x2(row[2]), convert::cvt_f32x2_bf16x2(row[3]),
        ];
        add_eight($sum, $x[$at], of)
    }};
    (add $form:ident, $sum:expr, $row:expr, $x:ident, $at:expr) => {
        add_sixteen($sum, $row, $x[$at], $x[$at + 1])
    };
    (step bf16) => { 1 };
    (step $form:ident) => { 2 };
}

/// `dspark_svd_rescore_int8_inplace_kernel` (:996), `dspark_svd_rescore_split_nibble_inplace_kernel` (:1050) and
/// `dspark_svd_rescore_bf16_inplace_kernel` (:1117): the exact logit of a token on a draft's shortlist for each warp.
/// It goes where the near one was. `$words` is how many words a row of the matrix has.
///
/// `dspark_svd_rescore_int8_union_kernel` (:1206), `dspark_svd_rescore_split_nibble_union_kernel` (:1328) and
/// `dspark_svd_rescore_bf16_union_kernel` (:1458): the same by tokens. A warp takes a token that any draft listed, and
/// has four of the drafts in each pass over its row. `heads` and `next` are what `join_lists` made. With several blocks
/// in y, each of them takes every so many of the passes. The number of a place, shifted by `shift`, is its draft.
macro_rules! rescore {
    ($by_draft:ident, $by_token:ident, $form:ident, $word:ty, $words:literal) => {
        #[cuda_module]
        pub mod $by_draft {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 8)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1), requires = (
                each <= 4 * grid.x, m <= grid.y,
            ))]
            pub fn $by_draft(
                x: &[Quad], listed: &[i32], w: &[$word], low: &[u64], scales: &[f32], mut y: DisjointSlice<f32, Grid>,
                m: u32, n: u32, each: u32,
            ) {
                let _ = launch;
                let _ = low;
                let (m, n, each) = (m as usize, n as usize, each as usize);
                let lane = thread::threadIdx_x() as usize;
                let draft = thread::blockIdx_y() as usize;
                let place = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
                if draft >= m || place >= each {
                    return;
                }
                let token = listed[draft * each + place];
                if token < 0 || token as usize >= n {
                    return;
                }
                let token = token as usize;
                let first = hint::evict_first();
                let _ = first;
                let mut sum = 0.0f32;
                let mut at = lane;
                while at < $words {
                    let row = exact!(row $form, w, low, token * $words + at, false, first);
                    sum = exact!(add $form, sum, row, x, draft * HIDDEN + at * exact!(step $form));
                    at += 32;
                }
                let sum = sum_of_warp(sum);
                if lane == 0 {
                    put!(y, draft * n + token, if scales.len() > 0 { sum * scales[token] } else { sum });
                }
            }
        }

        #[cuda_module]
        pub mod $by_token {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 6)]
            // Any grid: the blocks go round until all is done.
            #[launch_contract(domain = 2, coordinates = u32, block = (32, 4, 1))]
            pub fn $by_token(
                x: &[Quad], heads: &[i32], next: &[i32], w: &[$word], low: &[u64], scales: &[f32],
                mut y: DisjointSlice<f32, Grid>, m: u32, n: u32, shift: u32,
            ) {
                let _ = launch;
                let _ = low;
                let (m, n) = (m as usize, n as usize);
                let lane = thread::threadIdx_x() as usize;
                let (turn, turns) = (thread::blockIdx_y(), thread::gridDim_y());
                let first = hint::evict_first();
                let _ = first;
                let mut token = thread::blockIdx_x() as usize * 4 + thread::threadIdx_y() as usize;
                while token < n {
                    let mut now = heads[token];
                    let mut skip = 0;
                    while skip < turn * 4 && now >= 0 {
                        now = next[now as usize];
                        skip += 1;
                    }
                    let scale = if now >= 0 && lane == 0 && scales.len() > 0 { scales[token] } else { 1.0 };
                    let mut cached = turn > 0;
                    while now >= 0 {
                        let mut drafts = [0usize; 4];
                        let mut count = 0;
                        while now >= 0 && count < 4 {
                            let draft = (now >> shift) as usize;
                            now = next[now as usize];
                            if draft < m {
                                let mut k = 0;
                                #[unroll]
                                while k < 4 {
                                    if k == count {
                                        drafts[k] = draft;
                                    }
                                    k += 1;
                                }
                                count += 1;
                            }
                        }
                        if count == 0 {
                            break;
                        }
                        cached = cached || now >= 0;
                        let _ = cached;
                        let mut sums = [0.0f32; 4];
                        let mut at = lane;
                        while at < $words {
                            let row = exact!(row $form, w, low, token * $words + at, cached, first);
                            let mut k = 0;
                            #[unroll]
                            while k < 4 {
                                if k < count {
                                    let from = drafts[k] * HIDDEN + at * exact!(step $form);
                                    sums[k] = exact!(add $form, sums[k], row, x, from);
                                }
                                k += 1;
                            }
                            at += 32;
                        }
                        let mut k = 0;
                        #[unroll]
                        while k < 4 {
                            if k < count {
                                let sum = sum_of_warp(sums[k]);
                                if lane == 0 {
                                    let sum = if scales.len() > 0 { sum * scale } else { sum };
                                    put!(y, drafts[k] * n + token, sum);
                                }
                            }
                            k += 1;
                        }
                        cached = true;
                        let mut skip = 0;
                        while skip < (turns - 1) * 4 && now >= 0 {
                            now = next[now as usize];
                            skip += 1;
                        }
                    }
                    token += thread::gridDim_x() as usize * 4;
                }
            }
        }
    };
}
rescore!(rescore_int8, rescore_int8_once, whole, u128, 320);
rescore!(rescore_split, rescore_split_once, split, u64, 320);
rescore!(rescore_bf16, rescore_bf16_once, bf16, u128, 640);

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `dspark_svd_quantize_z_kernel` (:591): a state's values as int8, with a scale for the greatest one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (m <= grid.x))]
    pub fn shorten_state(z: &[f32], mut out: DisjointSlice<i8>, mut scales: DisjointSlice<f32>, m: u32, rank: u32) {
        static mut MOST: SharedArray<f32, 256> = SharedArray::UNINIT;
        let _ = launch;
        let (row, rank) = (thread::blockIdx_x() as usize, rank as usize);
        if row >= m as usize {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let mut most = 0.0f32;
        let mut at = thread;
        while at < rank {
            let value = z[row * rank + at].abs();
            if finite(value) {
                most = most.max(value);
            }
            at += 256;
        }
        unsafe { MOST[thread] = most };
        thread::sync_threads();
        let mut apart = 128;
        while apart > 0 {
            if thread < apart {
                unsafe { MOST[thread] = MOST[thread].max(MOST[thread + apart]) };
            }
            thread::sync_threads();
            apart /= 2;
        }
        let scale = unsafe { MOST[0] }.max(1e-7) / 127.0;
        let by = 1.0 / scale;
        if thread == 0 {
            put!(scales, row, scale);
        }
        let mut at = thread;
        while at < rank {
            let value = z[row * rank + at];
            let near = if finite(value) { (value * by).round_ties_even() as i32 } else { 0 };
            put!(out, row * rank + at, near.min(127).max(-127) as i8);
            at += 256;
        }
    }

    /// `dspark_svd_union_init_kernel` (:1177): no token is on a list yet.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    pub fn forget_lists(mut heads: DisjointSlice<i32>) {
        let _ = launch;
        let mut at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        while at < heads.len() {
            put!(heads, at, -1);
            at += thread::gridDim_x() as usize * 256;
        }
    }

    /// `dspark_svd_union_scatter_kernel` (:1189): chains the places of the shortlists that have the same token.
    /// `heads` gets the last one of each token, and a place the one before it instead of its token.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (listed.len() <= 256 * grid.x))]
    pub fn join_lists(mut listed: DisjointSlice<i32>, heads: &[DeviceAtomicU32]) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at >= listed.len() {
            return;
        }
        let token = take!(listed, at);
        let mut before = -1;
        if token >= 0 && (token as usize) < heads.len() {
            before = heads[token as usize].swap(at as u32, Relaxed) as i32;
        }
        put!(listed, at, before);
    }
}
