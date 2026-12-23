//! A shortlist of each rank's best tokens, sent together with their rows of the Markov head. With it one kernel chooses
//! the tokens of all depths, and the ranks gather only once.
//!
//! The paths and lines are those of include/ds41_dspark_diet_cuda.cuh of ds41-fast, at the commit in upstreams.json.
//! A choice (`DsparkStepOut`) is sixteen bytes: a score in f64, a token, and how sure the drafter is.

use crate::values::{dot, from_int8, of_bf16};
use cuda_core::DeviceCopy;
use cuda_device::atomic::SystemAtomicU32;
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp};
use ds41_common::put;

/// How many tokens a rank lists for each depth.
const LISTED: usize = 128;
/// Values of a row of the Markov head.
const WIDE: usize = 256;

/// `ShortlistCandI8` (include/ds41_dspark_diet.hpp:224): a token, its logit, and its row of the Markov head in int8.
#[repr(C, align(16))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Listed {
    pub token: i32,
    pub logit: f32,
    pub scale: f32,
    pub unused: f32,
    pub row: [i8; WIDE],
}

/// `sl_cand_better` (:1211): whether the first of two tokens is the better one.
#[inline(always)]
fn better(value: f32, token: i32, other: f32, its_token: i32) -> bool {
    value > other || value == other && token < its_token
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `dspark_shortlist_extract_top128_i8_kernel` (:1219): the 128 best logits of a depth, with what the Markov head
    /// has for their tokens. Each thread keeps the best four of its share. The block sorts these 1024.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    pub fn list_best(
        logits: &[f32], head: &[i8], scales: &[f32], mut out: DisjointSlice<Listed>, depths: u32, vocabulary: u32,
        first_token: u32,
    ) {
        static mut VALUES: SharedArray<f32, 1024> = SharedArray::UNINIT;
        static mut TOKENS: SharedArray<i32, 1024> = SharedArray::UNINIT;
        let _ = launch;
        let (depth, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
        let vocabulary = vocabulary as usize;
        if depth >= depths as usize {
            return;
        }
        let logits = &logits[depth * vocabulary..(depth + 1) * vocabulary];
        let mut values = [f32::MIN; 4];
        let mut tokens = [-1i32; 4];
        macro_rules! rise {
            ($at:literal) => {
                if better(values[$at], tokens[$at], values[$at - 1], tokens[$at - 1]) {
                    (values[$at], values[$at - 1]) = (values[$at - 1], values[$at]);
                    (tokens[$at], tokens[$at - 1]) = (tokens[$at - 1], tokens[$at]);
                }
            };
        }
        let mut at = thread;
        while at < vocabulary {
            let (value, token) = (logits[at], (first_token as usize + at) as i32);
            if better(value, token, values[3], tokens[3]) {
                (values[3], tokens[3]) = (value, token);
                rise!(3);
                rise!(2);
                rise!(1);
            }
            at += 256;
        }
        let mut i = 0;
        #[unroll]
        while i < 4 {
            unsafe {
                VALUES[i * 256 + thread] = values[i];
                TOKENS[i * 256 + thread] = tokens[i];
            }
            i += 1;
        }
        thread::sync_threads();

        let mut run = 2;
        while run <= 1024 {
            let mut apart = run / 2;
            while apart > 0 {
                let mut i = 0;
                #[unroll]
                while i < 2 {
                    let pair = i * 256 + thread;
                    let low = (pair & !(apart - 1)) * 2 + (pair & (apart - 1));
                    let high = low + apart;
                    unsafe {
                        let (value, other) = (VALUES[low], VALUES[high]);
                        let (token, its) = (TOKENS[low], TOKENS[high]);
                        if (low & run == 0) != better(value, token, other, its) {
                            VALUES[low] = other;
                            TOKENS[low] = its;
                            VALUES[high] = value;
                            TOKENS[high] = token;
                        }
                    }
                    i += 1;
                }
                thread::sync_threads();
                apart /= 2;
            }
            run *= 2;
        }

        let mut i = 0;
        while i < LISTED {
            let token = unsafe { TOKENS[i] };
            let row = token.wrapping_sub(first_token as i32);
            let there = row >= 0 && (row as usize) < vocabulary;
            let row = row as usize;
            let to = depth * LISTED + i;
            assert!(to < out.len());
            let it = unsafe { out.as_mut_ptr().add(to) };
            if thread == 0 {
                unsafe {
                    (*it).token = token;
                    (*it).logit = VALUES[i];
                    (*it).scale = if there { scales[row] } else { 0.0 };
                    (*it).unused = 0.0;
                }
            }
            unsafe { (*it).row[thread] = if there { head[row * WIDE + thread] } else { 0 } };
            i += 1;
        }
    }

    /// `dspark_shortlist_1ag_rollout_kernel` (:1306): chooses the tokens of all depths, one after the other, out of
    /// what the ranks listed. The host sees each in its mailbox, unlike in `best_of_ranks` without telling it that
    /// there is no second and no third one. Here a listed token is its first sixteen bytes and those of its row.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1))]
    pub fn choose_listed(
        listed: &[[u128; 17]], previous: &[i32], embedding: &[u16], mut out: DisjointSlice<u128>,
        mut mail: DisjointSlice<i32>, published: &[SystemAtomicU32], ranks: u32, depths: u32, each: u32,
        base_scale: f32, scale: f32,
    ) {
        static mut EMBEDDING: SharedArray<f32, WIDE> = SharedArray::UNINIT;
        static mut PREVIOUS: SharedArray<i32, 1> = SharedArray::UNINIT;
        static mut BEST: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut TOKENS: SharedArray<i32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let (depths, each) = (depths as usize, each as usize);
        if thread == 0 {
            unsafe { PREVIOUS[0] = previous[0] };
        }
        thread::sync_threads();

        let mut depth = 0;
        while depth < depths {
            let token = unsafe { PREVIOUS[0] };
            let there = token >= 0 && (token as usize) < embedding.len() / WIDE;
            let value = if there { of_bf16(embedding[token as usize * WIDE + thread]) } else { 0.0 };
            unsafe { EMBEDDING[thread] = value };
            thread::sync_threads();

            let (mut best, mut chosen, mut any) = (-1e300f64, 0i32, false);
            let mut at = thread;
            while at < ranks as usize * each {
                let it = &listed[(at / each * depths + depth) * each + at % each];
                let its = it[0] as i32;
                if its >= 0 {
                    let mut sum = 0.0f32;
                    if there {
                        let mut i = 0;
                        #[unroll]
                        while i < 16 {
                            let (row, from) = (it[1 + i], i * 16);
                            let part = |k: usize| unsafe { EMBEDDING[from + k] };
                            let low = [part(0), part(1), part(2), part(3), part(4), part(5), part(6), part(7)];
                            let high = [part(8), part(9), part(10), part(11), part(12), part(13), part(14), part(15)];
                            sum = dot(sum, low, from_int8(row as u32, (row >> 32) as u32));
                            sum = dot(sum, high, from_int8((row >> 64) as u32, (row >> 96) as u32));
                            i += 1;
                        }
                        sum *= f32::from_bits((it[0] >> 64) as u32);
                    }
                    let logit = f32::from_bits((it[0] >> 32) as u32);
                    let score = scale.mul_add(sum, base_scale * logit) as f64;
                    if !any || score > best || score == best && its < chosen {
                        (any, best, chosen) = (true, score, its);
                    }
                }
                at += 256;
            }
            macro_rules! reduce {
                ($best:ident, $chosen:ident, $from:literal) => {
                    let mut by = $from;
                    while by > 0 {
                        let (other, its) = (warp::shuffle_xor_f64($best, by), warp::shuffle_xor($chosen as u32, by));
                        if other > $best || other == $best && (its as i32) < $chosen {
                            ($best, $chosen) = (other, its as i32);
                        }
                        by >>= 1;
                    }
                };
            }
            reduce!(best, chosen, 16);
            if lane == 0 {
                unsafe {
                    BEST[warp] = best;
                    TOKENS[warp] = chosen;
                }
            }
            thread::sync_threads();

            if warp == 0 {
                let (mut best, mut chosen) = (-1e300f64, i32::MAX);
                if lane < 8 {
                    (best, chosen) = unsafe { (BEST[lane], TOKENS[lane]) };
                }
                reduce!(best, chosen, 4);
                if lane == 0 {
                    let sure = (-1.0f32).to_bits() as u128;
                    put!(out, depth, best.to_bits() as u128 | (chosen as u32 as u128) << 64 | sure << 96);
                    unsafe { PREVIOUS[0] = chosen };
                    if published.len() > 0 {
                        put!(mail, depth, chosen);
                        cuda_device::fence::threadfence_system();
                        published[0].store(depth as u32 + 1, cuda_device::atomic::AtomicOrdering::Release);
                    }
                }
            }
            thread::sync_threads();
            depth += 1;
        }
    }
}
