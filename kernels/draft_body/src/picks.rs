//! The best tokens of the drafter's head, and the search for them. A list has a draft's twelve best tokens at most, and
//! what the logits of all the others add up to. The sum of their exponentials is kept as a greatest exponent and a
//! factor of it, so that no large sum is taken from another.
//!
//! Without `race` a list has the best `count` tokens. With it, and a temperature, it has the best `clean` ones and then
//! the `race` ones of the rest whose logits with noise are the best.

use crate::parts::product;
use cuda_core::DeviceCopy;
use cuda_device::{DisjointSlice, SharedArray, cuda_module, float, kernel, launch_bounds, launch_contract, thread, warp};
use ds41_common::put;

/// How many tokens a list has room for.
pub const PLACES: usize = 12;
/// The value of a place without a token.
pub const NONE: f32 = f32::NEG_INFINITY;

/// `RankTop12LseCand` (include/ds41_gumbel_top8_switch.hpp:1472): a list. Places without a token have -inf and -1.
#[repr(C, align(16))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Found {
    pub values: [f32; PLACES],
    pub tokens: [i32; PLACES],
    pub rest: Rest,
}

/// What isn't on a list: the logarithm of its sum, and that sum as `sum` times the exponential of `most`. The logits
/// were multiplied by `by`.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Rest {
    pub log: f32,
    pub most: f32,
    pub sum: f32,
    pub by: f32,
}

/// Whether it is a number, and neither infinite.
#[inline(always)]
pub fn finite(value: f32) -> bool {
    value.abs() < f32::INFINITY
}

/// `gt8_effective_inv_t` (include/ds41_gumbel_top8_switch.hpp:1150): what a temperature multiplies the logits by.
#[inline(always)]
pub fn inverse(temperature: f32) -> f32 {
    if warm(temperature) { 1.0 / temperature } else { 1.0 }
}

/// Whether a temperature lets the noise choose.
#[inline(always)]
pub fn warm(temperature: f32) -> bool {
    finite(temperature) && temperature > 0.0
}

impl Rest {
    #[inline(always)]
    pub fn none(by: f32) -> Rest {
        Rest { log: NONE, most: NONE, sum: 0.0, by }
    }

    /// `lse_merge_scaled` (include/ds41_gumbel_top8_switch.hpp:1175): adds another sum.
    #[inline(always)]
    pub fn add(&mut self, most: f32, sum: f32) {
        if sum <= 0.0 || !finite(most) {
            return;
        }
        if self.sum <= 0.0 || !finite(self.most) {
            (self.most, self.sum) = (most, sum);
        } else if most > self.most {
            let less = self.most - most;
            self.sum = if less > -88.0 { product(self.sum, less.exp()) } else { 0.0 } + sum;
            self.most = most;
        } else {
            let less = most - self.most;
            if less > -88.0 {
                self.sum = sum.mul_add(less.exp(), self.sum);
            }
        }
    }

    /// `lse_finalize_scaled` (include/ds41_gumbel_top8_switch.hpp:1195)
    #[inline(always)]
    pub fn finish(&mut self) {
        self.log = if self.sum <= 0.0 || !finite(self.most) { NONE } else { self.most + self.sum.ln() };
    }
}

/// A token with its value, and `key`, by which it is compared: the value too, or its luck in a race.
#[derive(Clone, Copy)]
pub struct Pick {
    pub key: f32,
    pub value: f32,
    pub token: i32,
}

impl Pick {
    pub const NONE: Pick = Pick { key: NONE, value: NONE, token: -1 };

    #[inline(always)]
    pub fn new(value: f32, token: i32) -> Pick {
        Pick { key: value, value, token }
    }

    /// `cand_better` and `race_better` (include/ds41_gumbel_top8_switch.hpp:515): the greater key wins, and of the same
    /// ones the lower token. A key that is a NaN loses to any other.
    #[inline(always)]
    pub fn beats(self, other: Pick) -> bool {
        self.token >= 0
            && (other.token < 0 || self.key > other.key || self.key == other.key && self.token < other.token)
    }

    /// The other one if that is better.
    #[inline(always)]
    pub fn or(self, other: Pick) -> Pick {
        if other.beats(self) { other } else { self }
    }

    /// `hybrid_race_score_f32` (include/ds41_gumbel_top8_switch.hpp:1729): enters the race.
    #[inline(always)]
    pub fn race(self, noise: Noise) -> Pick {
        if self.token < 0 {
            return self;
        }
        let key = float::mul_rn_f32(self.value, noise.by) + noise.of(self.token as u32);
        Pick { key, ..self }
    }

    /// The order of the key, which isn't a NaN, as an integer. Both zeros are the same, and no token comes last.
    #[inline(always)]
    fn order(self) -> i32 {
        let bits = self.key.to_bits();
        if self.token < 0 {
            i32::MIN
        } else if bits << 1 == 0 {
            0
        } else {
            (if bits >> 31 != 0 { bits ^ 0x7FFF_FFFF } else { bits }) as i32
        }
    }

    /// `warp_argmax_step` and, with `RACE`, `warp_argmax_race_step` (include/ds41_dspark_fast_body.cuh:909): the best
    /// one of the warp, in every lane.
    #[inline(always)]
    pub fn best_of_warp<const RACE: bool>(self) -> Pick {
        const ALL: u32 = u32::MAX;
        // Zero times infinity, which a tiny temperature can give, has no place in the order.
        if RACE && warp::any_sync(ALL, self.token >= 0 && self.key.is_nan()) {
            let mut best = self;
            let mut other = 16;
            while other > 0 {
                best = best.or(Pick {
                    key: warp::shuffle_xor_f32(best.key, other),
                    value: warp::shuffle_xor_f32(best.value, other),
                    token: warp::shuffle_xor(best.token as u32, other) as i32,
                });
                other /= 2;
            }
            return best;
        }
        let order = self.order();
        let most = warp::redux_sync_max_i32(ALL, order);
        let token = warp::redux_sync_min_i32(ALL, if order == most { self.token } else { i32::MAX });
        let lane = warp::ballot_sync(ALL, self.token == token && order == most).trailing_zeros();
        let value = warp::shuffle_f32_sync(ALL, self.value, lane);
        Pick { key: if RACE { warp::shuffle_f32_sync(ALL, self.key, lane) } else { value }, value, token }
    }
}

/// What decides a draft's noise at a position.
#[derive(Clone, Copy)]
pub struct Noise {
    /// One over the temperature.
    pub by: f32,
    pub seed: u64,
    pub position: u64,
}

impl Noise {
    /// Ten rounds of Philox4x32 for a token: 52 bits. The last word, `DS41`, is the domain of the drafts' noise.
    #[inline(always)]
    pub fn bits(self, token: u32) -> u64 {
        let (mut k0, mut k1) = (self.seed as u32, (self.seed >> 32) as u32);
        let mut c = [token, self.position as u32, (self.position >> 32) as u32, 0x4453_3431];
        let mut round = 0;
        while round < 10 {
            let (a, b) = (0xD251_1F53 * c[0] as u64, 0xCD9E_8D57 * c[2] as u64);
            c = [(b >> 32) as u32 ^ c[1] ^ k0, b as u32, (a >> 32) as u32 ^ c[3] ^ k1, a as u32];
            k0 = k0.wrapping_add(0x9E37_79B9);
            k1 = k1.wrapping_add(0xBB67_AE85);
            round += 1;
        }
        ((c[0] as u64) << 20 ^ (c[1] & 0xF_FFFF) as u64) & ((1 << 52) - 1)
    }

    /// `philox_ds41_gumbel_f64` (include/ds41_gumbel_top8_switch.hpp:184): a token's noise, as the check of the draft
    /// has it.
    #[inline(always)]
    pub fn exact(self, token: u32) -> f64 {
        -(-((self.bits(token) as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0)).ln()).ln()
    }

    /// `philox_ds41_gumbel_fast_f32` (include/ds41_gumbel_top8_switch.hpp:1706): a token's noise.
    #[inline(always)]
    fn of(self, token: u32) -> f32 {
        const SMALL: f32 = 1.0 / 4_503_599_627_370_496.0;
        let bits = self.bits(token);
        let log = if bits < 1 << 51 {
            -((bits as f32 + 0.5) * SMALL).ln()
        } else {
            -(-((((1u64 << 52) - 1 - bits) as f32 + 0.5) * SMALL)).ln_1p()
        };
        -log.ln()
    }
}

/// A place of a list.
#[derive(Clone, Copy)]
pub struct Place {
    pub value: f32,
    pub token: i32,
}

impl Place {
    pub const NONE: Place = Place { value: NONE, token: -1 };

    #[inline(always)]
    pub fn pick(self) -> Pick {
        Pick::new(self.value, self.token)
    }
}

/// The best of a lane's picks.
#[inline(always)]
pub fn best<const N: usize>(mine: &[Pick; N]) -> Pick {
    let mut best = mine[0];
    let mut k = 1;
    while k < N {
        best = best.or(mine[k]);
        k += 1;
    }
    best
}

/// Takes a token out of a lane's picks.
#[inline(always)]
pub fn remove<const N: usize>(mine: &mut [Pick; N], token: i32) {
    let mut k = 0;
    while k < N {
        if mine[k].token == token {
            mine[k] = Pick::NONE;
        }
        k += 1;
    }
}

/// Moves the best pick of a block of `WARPS` warps to a place of a list.
///
/// # Safety
/// All threads of the block call it with the same `to`, and no other touches that or `bests`.
#[inline(always)]
pub unsafe fn take<const RACE: bool, const N: usize, const WARPS: usize>(
    mine: &mut [Pick; N], bests: *mut SharedArray<Pick, WARPS>, to: *mut Place, warp: usize, lane: usize,
) {
    let first = best(mine).best_of_warp::<RACE>();
    unsafe {
        if lane == 0 {
            (&mut *bests)[warp] = first;
        }
        thread::sync_threads();
        if warp == 0 {
            let first = if lane < WARPS { (&*bests)[lane] } else { Pick::NONE }.best_of_warp::<RACE>();
            if lane == 0 {
                *to = Place { value: first.value, token: first.token };
            }
        }
        thread::sync_threads();
        remove(mine, (*to).token);
    }
}

/// The greatest value of the warp.
#[inline(always)]
pub fn most_of_warp(value: f32) -> f32 {
    let mut most = value;
    let mut other = 16;
    while other > 0 {
        most = most.max(warp::shuffle_xor_f32(most, other));
        other /= 2;
    }
    most
}

/// `dspark_asym_lse_final_pack_p17f_kernel` (include/ds41_dspark_fast_body.cuh:1863): joins the lists that the `parts`
/// blocks of a kernel of `scores` found for a draft. Each thread has `$slots` of their tokens. The C++ has a kernel for
/// each `count`.
macro_rules! join {
    ($name:ident, $most:literal, $slots:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
                found.len() == drafts * parts, parts >= 1, parts <= 64, count >= 1, count <= $most, clean <= $most,
                race <= $most, clean + race <= $most, drafts <= grid.x,
            ))]
            pub fn $name(
                found: &[Found], seeds: &[u64], positions: &[u64], temperatures: &[f32], mut out: DisjointSlice<Found>,
                drafts: u32, parts: u32, first: u32, step: u32, count: u32, clean: u32, race: u32,
            ) {
                static mut BESTS: SharedArray<Pick, 8> = SharedArray::UNINIT;
                static mut LIST: SharedArray<Place, PLACES> = SharedArray::UNINIT;
                static mut MOSTS: SharedArray<f32, 8> = SharedArray::UNINIT;
                static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
                let _ = launch;
                let draft = thread::blockIdx_x() as usize;
                if draft >= drafts as usize {
                    return;
                }
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (count, clean, race) = (count as usize, clean as usize, race as usize);
                let found = &found[draft * parts as usize..][..parts as usize];
                let by = found[0].rest.by;
                let temperature = if temperatures.len() > 0 { temperatures[draft] } else { 0.0 };
                let races = race > 0 && seeds.len() > 0 && positions.len() > 0 && warm(temperature);
                let places = if races { clean + race } else { count };

                let mut mine = [Pick::NONE; $slots];
                let mut slot = 0;
                #[unroll]
                while slot < $slots {
                    let at = (slot * 256 + thread) as u32;
                    if at < parts * places as u32 {
                        let list = (at / places as u32) as usize;
                        let k = at as usize - list * places;
                        let (value, token) = (found[list].values[k], found[list].tokens[k]);
                        if token >= 0 && finite(value) {
                            mine[slot] = Pick::new(value, token);
                        }
                    }
                    slot += 1;
                }

                let mut k = 0;
                while k < if races { clean } else { count } {
                    unsafe { take::<false, _, _>(&mut mine, &raw mut BESTS, &raw mut LIST[k], warp, lane) };
                    k += 1;
                }
                if races {
                    let noise = Noise {
                        by: (1.0 / temperature as f64) as f32,
                        seed: seeds[draft],
                        position: positions[draft].wrapping_add(step as i32 as i64 as u64),
                    };
                    let mut slot = 0;
                    #[unroll]
                    while slot < $slots {
                        mine[slot] = mine[slot].race(noise);
                        slot += 1;
                    }
                    while k < places {
                        unsafe { take::<true, _, _>(&mut mine, &raw mut BESTS, &raw mut LIST[k], warp, lane) };
                        k += 1;
                    }
                }

                // What the parts left out, and what is on no place now.
                let rest = if thread < parts as usize { found[thread].rest } else { Rest::none(1.0) };
                let counts = rest.sum > 0.0 && finite(rest.most);
                let mut most = if counts { rest.most } else { NONE };
                // One product for the maximum and the difference, or ptxas fuses the latter, which it doesn't do in the
                // original.
                let mut scaled = [NONE; $slots];
                let mut slot = 0;
                #[unroll]
                while slot < $slots {
                    scaled[slot] = product(mine[slot].value, by);
                    if mine[slot].token >= 0 {
                        most = most.max(scaled[slot]);
                    }
                    slot += 1;
                }
                let most = most_of_warp(most);
                if lane == 0 {
                    unsafe { MOSTS[warp] = most };
                }
                thread::sync_threads();
                if warp == 0 {
                    let most = most_of_warp(if lane < 8 { unsafe { MOSTS[lane] } } else { NONE });
                    if lane == 0 {
                        unsafe { MOSTS[0] = most };
                    }
                }
                thread::sync_threads();
                let most = unsafe { MOSTS[0] };
                let mut sum = 0.0f32;
                if finite(most) {
                    if counts && rest.most - most > -88.0 {
                        sum = rest.sum.mul_add((rest.most - most).exp(), 0.0);
                    }
                    let mut slot = 0;
                    #[unroll]
                    while slot < $slots {
                        if mine[slot].token >= 0 {
                            let less = scaled[slot] - most;
                            if less > -88.0 {
                                sum += less.exp();
                            }
                        }
                        slot += 1;
                    }
                }
                let sum = warp_sum_down!(sum);
                if lane == 0 {
                    unsafe { SUMS[warp] = sum };
                }
                thread::sync_threads();
                if warp != 0 {
                    return;
                }
                let sum = warp_sum_down!(if lane < 8 { unsafe { SUMS[lane] } } else { 0.0 });
                if lane == 0 {
                    let mut it = Found { values: [NONE; PLACES], tokens: [-1; PLACES], rest: Rest::none(by) };
                    let mut k = 0;
                    #[unroll]
                    while k < $most {
                        if k < places {
                            let place = unsafe { LIST[k] };
                            (it.values[k], it.tokens[k]) = (place.value, place.token);
                        }
                        k += 1;
                    }
                    if finite(most) {
                        (it.rest.most, it.rest.sum) = (most, sum);
                    }
                    it.rest.finish();
                    put!(out, first as usize + draft, it);
                }
            }
        }
    };
}
join!(join_4, 4, 1);
join!(join_8, 8, 2);
join!(join_12, 12, 3);
