//! Gumbel noise, which makes the greatest of the logits a sample. Philox4x32 gives each token its own random bits.
//!
//! Macros and not functions, because Lean follows no call that is left in a kernel.

/// Ten rounds of Philox4x32 for a token: 52 bits. `DS41` is the domain of the draft's noise.
macro_rules! random_bits {
    ($seed:expr, $position:expr, $token:expr) => {
        random_bits!($seed, $position, $token, 0x4453_3431)
    };
    ($seed:expr, $position:expr, $token:expr, $domain:expr) => {{
        let (seed, position): (u64, u64) = ($seed, $position);
        let (mut k0, mut k1) = (seed as u32, (seed >> 32) as u32);
        let (mut c0, mut c1, mut c2, mut c3): (u32, u32, u32, u32) =
            ($token, position as u32, (position >> 32) as u32, $domain);
        let mut round = 0u32;
        while round < 10 {
            let (p0, p1) = (0xD251_1F53u64 * c0 as u64, 0xCD9E_8D57u64 * c2 as u64);
            (c0, c1, c2, c3) = ((p1 >> 32) as u32 ^ c1 ^ k0, p1 as u32, (p0 >> 32) as u32 ^ c3 ^ k1, p0 as u32);
            k0 = k0.wrapping_add(0x9E37_79B9);
            k1 = k1.wrapping_add(0xBB67_AE85);
            round += 1;
        }
        let _ = (c2, c3);
        ((c0 as u64) << 20 ^ (c1 & 0xF_FFFF) as u64) & ((1 << 52) - 1)
    }};
}

/// Random bits as a number between 0 and 1, and neither of them.
macro_rules! uniform {
    ($bits:expr) => {
        ($bits as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0)
    };
}

macro_rules! gumbel {
    ($bits:expr) => {
        -(-uniform!($bits).ln()).ln()
    };
}

/// An f32's bits as an integer in the same order, and back.
macro_rules! ordered {
    ($bits:expr) => {{
        let bits: i32 = $bits;
        if bits >= 0 { bits } else { bits ^ 0x7FFF_FFFF }
    }};
}

/// -3.4e38 as `ordered` has it, a bound that no score is below.
pub const LOWEST: i32 = (0xFF7F_C99Eu32 ^ 0x7FFF_FFFF) as i32;

/// The greatest f32 that isn't above an f64.
macro_rules! below {
    ($value:expr) => {{
        let value: f64 = $value;
        let it: f32;
        // SAFETY: it only converts a number.
        unsafe {
            cuda_device::ptx_asm!("cvt.rm.f32.f64 %0, %1;", out("=f") it, in("d") value, options(register_only))
        };
        it
    }};
}

/// About 1e-4 more than a sum of two terms, and 0.05 more.
macro_rules! above {
    ($term:expr, $noise:expr) => {{
        let (term, noise): (f32, f32) = ($term, $noise);
        (term.abs() + noise.abs()).mul_add(1e-4, term + noise) + 0.05
    }};
}

/// `philox_gumbel_f64_update_pruned` (include/ds41_dspark_int8_head.cuh:259): makes `token` the best one if its logit
/// and its noise beat `$best`. `$bound` is an atomic that has the greatest score of the block, from below. Three
/// bounds for this token's score, each closer than the one before and slower, may show that it can't win. So how many
/// tokens get noise in f64 depends on the lanes' timing, but not which one is the best of the block. The products in
/// the bounds round by themselves, as `ptxas` leaves them apart from the sums in the C++.
macro_rules! consider {
    (
        $seed:expr, $position:expr, $token:expr, $logit:expr, $by:expr, $noise:expr, $bound:expr, $best:ident,
        $chosen:ident
    ) => {{
        let (token, logit, by, noise): (u32, f32, f64, f64) = ($token, $logit, $by, $noise);
        let noise_f32 = noise as f32;
        let mut bound = f32::from_bits(ordered!($bound.load(cuda_device::atomic::AtomicOrdering::Relaxed)) as u32);
        if $best > -1e299 {
            bound = bound.max(below!($best));
        }
        let finite = logit.to_bits() & 0x7F80_0000 != 0x7F80_0000;
        let prune = finite && bound > -1e37;
        let term = cuda_device::float::mul_rn_f32(logit, by as f32);
        let most = above!(term, cuda_device::float::mul_rn_f32(noise_f32, 36.8));
        if !(prune && most < bound) {
            let bits = random_bits!($seed, $position, token);
            let high = (bits >> 28) as u32;
            let mut open = true;
            if prune && high < 0xFF_0000 {
                let quick = if high < 0x80_0000 {
                    0.4
                } else if high < 0xDE_0000 {
                    2.0
                } else if high < 0xFD_70A3 {
                    4.65
                } else {
                    6.95
                };
                let most = above!(term, cuda_device::float::mul_rn_f32(noise_f32, quick));
                open = !(most < bound);
                if open {
                    const LN_2: f32 = std::f32::consts::LN_2;
                    let log = cuda_device::float::lg2_approx_f32((high + 1) as f32 * (1.0 / 16_777_216.0)) * -LN_2;
                    let near = cuda_device::float::lg2_approx_f32(log).mul_add(-LN_2, 0.05);
                    let most = above!(term, cuda_device::float::mul_rn_f32(noise_f32, near));
                    open = !(most < bound);
                }
            }
            if open {
                let value = if finite { logit as f64 } else { -1e300 };
                let score = noise.mul_add(gumbel!(bits), value * by);
                if score > $best || (score == $best && (token as i32) < $chosen) {
                    $best = score;
                    $chosen = token as i32;
                    let least = below!(score);
                    if least.abs() < f32::INFINITY && least > bound {
                        let least = ordered!(least.to_bits() as i32);
                        $bound.fetch_max(least, cuda_device::atomic::AtomicOrdering::Relaxed);
                    }
                }
            }
        }
    }};
}

/// Takes another score and token if they are better: greater, or as great and of a lower number.
macro_rules! or_better {
    ($best:ident, $chosen:ident, $score:expr, $token:expr) => {{
        let (score, token) = ($score, $token);
        if score > $best || (score == $best && token < $chosen) {
            $best = score;
            $chosen = token;
        }
    }};
}

/// Leaves the best of a warp's scores in its first lane.
macro_rules! best_of_warp {
    ($best:ident, $chosen:ident) => {{
        best_of_warp!($best, $chosen, 16 8 4 2 1)
    }};
    ($best:ident, $chosen:ident, $($off:literal)*) => {{
        $(or_better!(
            $best, $chosen,
            cuda_device::warp::shuffle_down_f64($best, $off),
            cuda_device::warp::shuffle_down($chosen as u32, $off) as i32
        );)*
    }};
}

pub(crate) use {above, below, best_of_warp, consider, gumbel, or_better, ordered, random_bits, uniform};
