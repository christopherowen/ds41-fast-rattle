//! The INT8 head as it was before `DS41_CERT_P17C`, which that switch still brings back when it is off.

use crate::bounds::*;
use crate::device::*;
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32, DeviceAtomicU64};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, float, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Grid, put};

/// Below all scores.
const NONE: f64 = -1e300;

/// A logit and its error are such that a score's bounds hold as f32 too.
#[inline(always)]
fn bounded(logit: f64, off: f64) -> bool {
    logit.abs() < f64::INFINITY
        && off.abs() < f64::INFINITY
        && off < 2.0e35
        && finite((logit + off) as f32)
        && finite((logit - off) as f32)
}

/// A token below its score, so that the greatest word has the best score.
#[inline(always)]
fn seen(score: f64, token: usize) -> u64 {
    (ordered_f32(score as f32) as u64) << 32 | token as u64
}

/// Raises a row's lower bound and token.
#[inline(always)]
fn raise(least: f64, found: u64, best: &DeviceAtomicU64, token: &DeviceAtomicU64) {
    if least > -1e299 {
        best.fetch_max(ordered(least), Relaxed);
    }
    if found > 0 {
        token.fetch_max(found, Relaxed);
    }
}

/// `rt_cert_int8_pass1_kernel` (16_lm_head.cuh:456): the greatest score that each token can have by its i8 weights, for
/// each row of X, and of each row the greatest lower bound and the token that did best. A warp has one token. Its lanes
/// add up the logits, and then each takes a row.
macro_rules! bound_tokens {
    ($($name:ident $rows:literal [$($m:literal)*] $doc:literal)*) => {$(
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[doc = $doc]
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                x.len() == 640 * norms.len(), codes.len() == 640 * scales.len(), bounds.len() == scales.len(),
                most.len() == norms.len() * scales.len(), best.len() == norms.len(), found.len() == norms.len(),
                scales.len() <= 8 * grid.x,
            ))]
            pub fn $name(
                x: &[u128], codes: &[u64], scales: &[f32], bounds: &[f32], norms: &[f32], seeds: &[u64],
                positions: &[u64], temperatures: &[f32], mut most: DisjointSlice<f64>, best: &[DeviceAtomicU64],
                found: &[DeviceAtomicU64], first: u32,
            ) {
                static mut LEAST: SharedArray<[f64; $rows], 8> = SharedArray::UNINIT;
                static mut FOUND: SharedArray<[u64; $rows], 8> = SharedArray::UNINIT;
                static mut SUMS: SharedArray<[f32; $rows], 8> = SharedArray::UNINIT;
                let _ = launch;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane, rows, tokens) = (thread / 32, thread % 32, norms.len(), scales.len());
                let token = thread::blockIdx_x() as usize * 8 + warp;
                if lane == 0 {
                    unsafe {
                        LEAST[warp] = [NONE; $rows];
                        FOUND[warp] = [0; $rows];
                    }
                }
                if token < tokens {
                    let policy = evict_first();
                    let codes: &[u64; 640] = line(codes, token * 640);
                    let mut sums = [0.0f32; $rows];
                    let mut at = lane;
                    while at < 640 {
                        let eight = floats(load_8(&codes[at], policy));
                        each!(M in [$($m)*] {
                            if M < rows {
                                sums[M] += dot_8(eight, x[M * 640 + at]);
                            }
                        });
                        at += 32;
                    }
                    each!(M in [$($m)*] {
                        if M < rows {
                            each!(OFF in [16 8 4 2 1] {
                                sums[M] += warp::shuffle_down_f32(sums[M], OFF as u32);
                            });
                        }
                    });
                    if lane == 0 {
                        each!(M in [$($m)*] {
                            if M < rows {
                                unsafe { SUMS[warp][M] = sums[M] };
                            }
                        });
                    }
                    warp::sync_mask(u32::MAX);
                    if lane < rows {
                        let of = Row::at(lane, seeds, positions, temperatures, norms[lane]);
                        let logit = unsafe { SUMS[warp][lane] } as f64 * scales[token] as f64;
                        let off = bounds[token] as f64 * norms[lane] as f64;
                        let noise = of.noise(first.wrapping_add(token as u32));
                        let sure = bounded(logit, off);
                        let high = if sure { (logit + off).mul_add(of.by, noise) } else { f64::INFINITY };
                        put!(most, lane * tokens + token, high);
                        if sure {
                            unsafe {
                                LEAST[warp][lane] = (logit - off).mul_add(of.by, noise);
                                FOUND[warp][lane] = seen(logit.mul_add(of.by, noise), token);
                            }
                        }
                    }
                }
                thread::sync_threads();
                if thread < rows {
                    let (mut least, mut it) = unsafe { (LEAST[0][thread], FOUND[0][thread]) };
                    each!(W in [1 2 3 4 5 6 7] {
                        least = least.max(unsafe { LEAST[W][thread] });
                        it = it.max(unsafe { FOUND[W][thread] });
                    });
                    raise(least, it, &best[thread], &found[thread]);
                }
            }
        }
    )*};
}
bound_tokens! {
    bound_tokens_1 1 [0] "`rt_cert_int8_pass1_kernel<1>` (16_lm_head.cuh:456)."
    bound_tokens_6 6 [0 1 2 3 4 5] "`rt_cert_int8_pass1_kernel<6>` (16_lm_head.cuh:456)."
    bound_tokens_8 8 [0 1 2 3 4 5 6 7] "`rt_cert_int8_pass1_kernel<8>` (16_lm_head.cuh:456)."
    bound_tokens_16 16 [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] "`rt_cert_int8_pass1_kernel<16>` (16_lm_head.cuh:456)."
}

#[cuda_module]
pub mod list_tokens {
    use super::*;

    /// `rt_cert_int8_filter_kernel` (16_lm_head.cuh:633): the tokens whose greatest score reaches the best lower bound
    /// of a row, and a mask of these rows. The order depends on the blocks.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        most.len() == best.len() * ids.len(), masks.len() == ids.len(), ids.len() <= 256 * grid.x,
    ))]
    pub fn list_tokens(
        most: &[f64], best: &[u64], mut ids: DisjointSlice<u32>, mut masks: DisjointSlice<u32>,
        count: &[DeviceAtomicU32],
    ) {
        static mut BOUNDS: SharedArray<f64, 16> = SharedArray::UNINIT;
        let _ = launch;
        let (thread, rows, tokens) = (thread::threadIdx_x() as usize, best.len(), ids.len());
        let token = thread::blockIdx_x() as usize * 256 + thread;
        if thread < rows {
            unsafe { BOUNDS[thread] = of_ordered(best[thread]) };
        }
        thread::sync_threads();
        let mut mask = 0u32;
        if token < tokens {
            let mut row = 0usize;
            while row < rows {
                // A score that is no number may be the best.
                let below = most[row * tokens + token] < unsafe { BOUNDS[row] };
                if !below {
                    mask |= 1 << row;
                }
                row += 1;
            }
        }
        let at = crate::certify::place(&count[0], mask != 0);
        if mask != 0 {
            put!(ids, at, token as u32);
            put!(masks, at, mask);
        }
    }
}

#[cuda_module]
pub mod bound_drafted {
    use super::*;

    /// `rt_cert_int8_bounds_from_yhat_kernel` (16_lm_head.cuh:844): the same bounds as `bound_tokens` has, for logits
    /// that the drafter's INT8 head left in memory. A row of blocks does a row of X. A token that f32 arithmetic shows
    /// to be out of reach needs no logarithm: `noise` is off by far less than the 0.05 that this allows for.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks of a row go round until all tokens are done.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        logits.len() == norms.len() * bounds.len(), most.len() == norms.len() * bounds.len(),
        best.len() == norms.len(), found.len() == norms.len(), norms.len() <= grid.y,
    ))]
    pub fn bound_drafted(
        logits: &[f32], bounds: &[f32], norms: &[f32], seeds: &[u64], positions: &[u64], temperatures: &[f32],
        mut most: DisjointSlice<f32, Grid>, best: &[DeviceAtomicU64], found: &[DeviceAtomicU64], first: u32,
    ) {
        static mut LEAST: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut FOUND: SharedArray<u64, 256> = SharedArray::UNINIT;
        static mut KNOWN: SharedArray<f32, 1> = SharedArray::UNINIT;
        const LOWEST: f32 = -3.4e38;
        let _ = launch;
        let (row, tokens) = (thread::blockIdx_y() as usize, bounds.len());
        let thread = thread::threadIdx_x() as usize;
        if row >= norms.len() {
            return;
        }
        let of = Row::at(row, seeds, positions, temperatures, norms[row]);
        if thread == 0 {
            let known = of_ordered(best[row].load(Relaxed));
            unsafe { KNOWN[0] = if known > -1e299 { f32_below(known) } else { LOWEST } };
        }
        thread::sync_threads();
        let (mut least, mut it) = (NONE, 0u64);
        let mut token = thread::blockIdx_x() as usize * 256 + thread;
        while token < tokens {
            let logit = logits[row * tokens + token] as f64;
            let off = bounds[token] as f64 * norms[row] as f64;
            let high = if !bounded(logit, off) {
                f32::INFINITY
            } else if of.greedy {
                least = least.max(logit - off);
                it = it.max(seen(logit, token));
                f32_above(logit + off)
            } else {
                let bits = random_bits(of.seed, of.position, first.wrapping_add(token as u32));
                let leading = (bits >> 28) as u32;
                let mut about = f32::INFINITY;
                if leading < 0xFF_0000 {
                    let high = f32_above((logit + off) * of.by);
                    let most_noise = about_noise(leading + 1);
                    let room = (high.abs() + most_noise.abs()).mul_add(1e-4, high + most_noise);
                    about = room + 0.05;
                }
                let known = if least > -1e299 { f32_below(least) } else { LOWEST };
                if about < unsafe { KNOWN[0] }.max(known) {
                    about
                } else {
                    let noise = noise(bits);
                    least = least.max((logit - off).mul_add(of.by, noise));
                    it = it.max(seen(logit.mul_add(of.by, noise), token));
                    f32_above((logit + off).mul_add(of.by, noise))
                }
            };
            put!(most, row * tokens + token, high);
            token += thread::gridDim_x() as usize * 256;
        }
        unsafe {
            LEAST[thread] = least;
            FOUND[thread] = it;
        }
        thread::sync_threads();
        each!(HALF in [128 64 32 16 8 4 2 1] {
            if thread < HALF {
                unsafe {
                    LEAST[thread] = LEAST[thread].max(LEAST[thread + HALF]);
                    FOUND[thread] = FOUND[thread].max(FOUND[thread + HALF]);
                }
            }
            thread::sync_threads();
        });
        if thread == 0 {
            raise(unsafe { LEAST[0] }, unsafe { FOUND[0] }, &best[row], &found[row]);
        }
    }

    /// The noise of 24 random bits, and 0.05 more.
    #[inline(always)]
    fn about_noise(bits: u32) -> f32 {
        const LN_2: f32 = std::f32::consts::LN_2;
        let inner = float::mul_rn_f32(float::lg2_approx_f32(bits as f32 * (1.0 / 16_777_216.0)), -LN_2);
        float::lg2_approx_f32(inner).mul_add(-LN_2, 0.05)
    }
}
