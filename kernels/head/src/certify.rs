//! The steps that the certified heads share: a row's norm, the tokens that may still win, and the best exact score.

use crate::bounds::*;
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32, SystemAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, verify, warp,
};
use ds41_common::put;

/// `rt_cert_int8_xnorm_init_kernel` (16_lm_head.cuh:410): the norm of each row, rounded up, and the start of its best
/// score, its best token and the number of tokens that may win. That number has at least three places.
macro_rules! start_rows {
    ($($(#[$early:ident])? $name:ident $how:ident $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            $(#[$early])?
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                x.len() == rows * width, norms.len() == rows, best.len() == rows, tokens.len() == rows,
                counts.len() >= rows, counts.len() >= 3, rows <= grid.x,
            ))]
            #[verify(
                no_oob_idx(x, norms, best, tokens, counts, SUMS), no_data_race(SUMS),
                disjoint_writes(norms, best, tokens, counts), uniform_barriers,
            )]
            pub fn $name(
                x: &[u16], norms: &mut [f32], best: &mut [u64], tokens: &mut [u64], counts: &mut [u32],
                rows: u32, width: u32,
            ) {
                static mut SUMS: SharedArray<f64, 256> = SharedArray::UNINIT;
                let _ = launch;
                let row = thread::blockIdx_x() as usize;
                let lane = thread::threadIdx_x() as usize;
                begin!($how);
                if row < rows as usize {
                    let mut sum = 0.0f64;
                    let mut at = lane;
                    while at < width as usize {
                        let value = convert::bf16_to_f32(x[row * width as usize + at]) as f64;
                        sum = value.mul_add(value, sum);
                        at += 256;
                    }
                    SUMS[lane] = sum;
                    thread::sync_threads();
                    // The order of the C++, whose block halves until one sum is left.
                    let first = lane % 32;
                    let even = (SUMS[first] + SUMS[first + 128]) + (SUMS[first + 64] + SUMS[first + 192]);
                    let odd = (SUMS[first + 32] + SUMS[first + 160]) + (SUMS[first + 96] + SUMS[first + 224]);
                    let mut sum = even + odd;
                    sum += warp::shuffle_down_f64(sum, 16);
                    sum += warp::shuffle_down_f64(sum, 8);
                    sum += warp::shuffle_down_f64(sum, 4);
                    sum += warp::shuffle_down_f64(sum, 2);
                    sum += warp::shuffle_down_f64(sum, 1);
                    if lane == 0 {
                        let norm = sum.sqrt() as f32;
                        norms[row] = if norm < f32::INFINITY { f32::from_bits(norm.to_bits() + 1) } else { norm };
                        best[row] = !(-1e300f64).to_bits();
                        tokens[row] = 0;
                        counts[row] = 0;
                        if row == 0 && rows < 2 {
                            counts[1] = 0;
                        }
                        if row == 0 && rows < 3 {
                            counts[2] = 0;
                        }
                    }
                }
                end!($how);
            }
        }
    )*};
}
start_rows! {
    start_rows alone "`rt_cert_int8_xnorm_init_kernel<false>` (16_lm_head.cuh:410)."
    #[programmatic_dependent_launch]
    start_rows_chained chained "`rt_cert_int8_xnorm_init_kernel<true>` (16_lm_head.cuh:410)."
}

/// Takes the score and the token of the lane `$off` further, if they are better.
macro_rules! better {
    ($best:ident, $chosen:ident, $off:literal) => {
        let (score, token) = (warp::shuffle_down_f64($best, $off), warp::shuffle_down($chosen as u32, $off) as i32);
        if score > $best || (score == $best && token < $chosen) {
            $best = score;
            $chosen = token;
        }
    };
}

/// `rt_cert_int8_rescore_final_kernel` (16_lm_head.cuh:783): the best of the blocks' best tokens for each row. A row
/// whose norm or score breaks the certificate gets an infinite score, and is reported if there is where to.
macro_rules! best_of_parts {
    ($($(#[$early:ident])? $name:ident $how:ident $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            $(#[$early])?
            #[kernel(launch_context = launch)]
            #[launch_bounds(32)]
            #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
                part_scores.len() == out_scores.len() * parts, part_ids.len() == out_scores.len() * parts,
                out_ids.len() == out_scores.len(), norms.len() == out_scores.len(), out_scores.len() <= grid.x,
            ))]
            #[verify(
                no_oob_idx(part_scores, part_ids, out_scores, out_ids, norms, reported),
                disjoint_writes(out_scores, out_ids), uniform_barriers,
            )]
            pub fn $name(
                part_scores: &[f64], part_ids: &[i32], out_scores: &mut [f64], out_ids: &mut [i32], norms: &[f32],
                reported: &[SystemAtomicU32], parts: u32, first: i32,
            ) {
                let _ = launch;
                let row = thread::blockIdx_x() as usize;
                let lane = thread::threadIdx_x() as usize;
                begin!($how);
                if row < out_scores.len() {
                    let (mut best, mut chosen) = (-1e300f64, first);
                    let mut part = lane;
                    while part < parts as usize {
                        let score = part_scores[row * parts as usize + part];
                        let id = part_ids[row * parts as usize + part];
                        if score > best || (score == best && id < chosen) {
                            best = score;
                            chosen = id;
                        }
                        part += 32;
                    }
                    better!(best, chosen, 16);
                    better!(best, chosen, 8);
                    better!(best, chosen, 4);
                    better!(best, chosen, 2);
                    better!(best, chosen, 1);
                    if lane == 0 {
                        let norm = norms[row];
                        let sound = norm.abs() < f32::INFINITY && norm > 1e-30 && best > -1e299 && best < 1e300;
                        out_scores[row] = if sound { best } else { f64::INFINITY };
                        out_ids[row] = chosen;
                        if !sound && reported.len() > 0 {
                            reported[0].store(row as u32 + 1, Relaxed);
                        }
                    }
                }
                end!($how);
            }
        }
    )*};
}

best_of_parts! {
    best_of_parts alone "`rt_cert_int8_rescore_final_kernel<false>` (16_lm_head.cuh:783)."
    #[programmatic_dependent_launch]
    best_of_parts_chained chained "`rt_cert_int8_rescore_final_kernel<true>` (16_lm_head.cuh:783)."
}

/// A place in a list for each lane of the warp that has something to add, in the lanes' order. `count` counts on when
/// the list is full.
#[inline(always)]
pub fn place(count: &DeviceAtomicU32, adds: bool) -> usize {
    let adding = warp::ballot(adds);
    if adding == 0 {
        return usize::MAX;
    }
    let (lane, first) = (thread::threadIdx_x() % 32, adding.trailing_zeros());
    let start = if lane == first { count.fetch_add(adding.count_ones(), Relaxed) } else { 0 };
    warp::shuffle(start, first) as usize + (adding & ((1 << lane) - 1)).count_ones() as usize
}

/// The tokens whose score can reach the row's best lower bound, and for each the rows where it can. `best` has that
/// bound of each of `rows` rows, and `most` the greatest score of each token for each row. A list may be too short:
/// the count says so, and the next kernels then take all tokens.
macro_rules! keep_tokens {
    ($($(#[$early:ident])? $name:ident $how:ident $rows:literal $mask:ty, $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            $(#[$early])?
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                ids.len() == masks.len(), tokens <= 256 * grid.x,
            ))]
            pub fn $name(
                most: &[f32], best: &[u64], mut ids: DisjointSlice<u32>, mut masks: DisjointSlice<$mask>,
                count: &[DeviceAtomicU32], tokens: u32,
            ) {
                static mut BOUNDS: SharedArray<f32, $rows> = SharedArray::UNINIT;
                let _ = launch;
                begin!($how);
                let (lane, rows) = (thread::threadIdx_x() as usize, best.len());
                let token = thread::blockIdx_x() as usize * 256 + lane;
                if lane < rows {
                    unsafe { BOUNDS[lane] = f32_below(of_ordered(best[lane])) };
                }
                thread::sync_threads();
                let mut mask: $mask = 0;
                if token < tokens as usize {
                    let mut row = 0usize;
                    while row < rows {
                        if most[row * tokens as usize + token] >= unsafe { BOUNDS[row] } {
                            mask |= 1 << row;
                        }
                        row += 1;
                    }
                }
                let at = place(&count[0], mask != 0);
                if mask != 0 && at < ids.len() {
                    put!(ids, at, token as u32);
                    put!(masks, at, mask);
                }
                end!($how);
            }
        }
    )*};
}
keep_tokens! {
    keep_tokens_16 alone 16 u32, "`p17c_cert_filter_f32_m16_kernel<false>` (ds41_cert_head_tc_cuda.cuh:1044)."
    #[programmatic_dependent_launch]
    keep_tokens_16_chained chained 16 u32, "`p17c_cert_filter_f32_m16_kernel<true>` (ds41_cert_head_tc_cuda.cuh:1044)."
    keep_tokens_64 alone 64 u64, "`p17c_cert_filter_f32_wide_kernel` (ds41_cert_head_tc_cuda.cuh:1090)."
    #[programmatic_dependent_launch]
    keep_tokens_64_chained chained 64 u64,
        "`g16_filter_wide_kernel` (16b_lm_head_g16.cuh:312), whose list has room for all."
}

#[cuda_module]
pub mod keep_tokens_96 {
    use super::*;

    /// `p17c_cert_filter_f32_m96_kernel` (ds41_cert_head_tc_cuda.cuh:1136): the same for 96 rows. A mask is two words,
    /// and the score's bound also counts as reached if it is no number.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        masks.len() == 2 * ids.len(), tokens <= 256 * grid.x,
    ))]
    pub fn keep_tokens_96(
        most: &[f32], best: &[u64], mut ids: DisjointSlice<u32>, mut masks: DisjointSlice<u64>,
        count: &[DeviceAtomicU32], tokens: u32,
    ) {
        static mut BOUNDS: SharedArray<f32, 96> = SharedArray::UNINIT;
        let _ = launch;
        let (lane, rows) = (thread::threadIdx_x() as usize, best.len());
        let token = thread::blockIdx_x() as usize * 256 + lane;
        if lane < rows {
            unsafe { BOUNDS[lane] = f32_below(of_ordered(best[lane])) };
        }
        thread::sync_threads();
        let (mut low, mut high) = (0u64, 0u64);
        if token < tokens as usize {
            let mut row = 0usize;
            while row < rows && row < 64 {
                if !(most[row * tokens as usize + token] < unsafe { BOUNDS[row] }) {
                    low |= 1 << row;
                }
                row += 1;
            }
            while row < rows {
                if !(most[row * tokens as usize + token] < unsafe { BOUNDS[row] }) {
                    high |= 1 << (row - 64);
                }
                row += 1;
            }
        }
        let at = place(&count[0], low | high != 0);
        if low | high != 0 && at < ids.len() {
            put!(ids, at, token as u32);
            put!(masks, at * 2, low);
            put!(masks, at * 2 + 1, high);
        }
    }
}
