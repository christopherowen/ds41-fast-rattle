//! The INT8 rows of the G16 proposal head, reconstructed from BF16 only for shortlisted tokens.
//! v0.19.0 uses rt_cert_int8_build_kernel for the scale, then dspark_g16::int8x4_from_bf16.

/// Magnitudes of BF16 values sort as unsigned integers. Any infinity or NaN therefore wins the maximum.
#[inline(always)]
pub fn largest(word: u128) -> u32 {
    let pair = |bits: u32| (bits & 0x7fff).max((bits >> 16) & 0x7fff);
    let low = pair(word as u32).max(pair((word >> 32) as u32));
    let high = pair((word >> 64) as u32).max(pair((word >> 96) as u32));
    low.max(high)
}

#[inline(always)]
pub fn row_scale(most: u32) -> f32 {
    if most >= 0x7f80 {
        0.0
    } else {
        f32::from_bits(most << 16) / 127.0
    }
}

/// Keep both FP32 divisions. Replacing the reciprocal of the rounded scale by 127 / max changes ties.
#[inline(always)]
pub fn inverse(scale: f32) -> f32 {
    if scale > 0.0 { 1.0 / scale } else { 0.0 }
}

#[inline(always)]
pub fn codes(word: u128, by: f32) -> [u32; 2] {
    if by == 0.0 {
        return [0; 2];
    }
    let code = |bits: u32| {
        let value = f32::from_bits(bits << 16);
        let rounded = (value * by).max(-127.0).min(127.0).round_ties_even() as i32;
        rounded as u32 & 255
    };
    let pair = |bits: u32| code(bits) | (code(bits >> 16) << 8);
    [
        pair(word as u32) | pair((word >> 32) as u32) << 16,
        pair((word >> 64) as u32) | pair((word >> 96) as u32) << 16,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(values: [f32; 8]) -> u128 {
        values
            .iter()
            .enumerate()
            .fold(0, |w, (i, x)| w | ((x.to_bits() >> 16) as u128) << (16 * i))
    }

    #[test]
    fn scale_and_signed_codes() {
        let w = word([127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5]);
        let scale = row_scale(largest(w));
        assert_eq!(scale, 1.0);
        assert_eq!(codes(w, inverse(scale)), [0x0000_817f, 0xfe02_fe02]);
        for value in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let w = word([0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, value]);
            assert_eq!(row_scale(largest(w)), 0.0);
            assert_eq!(codes(w, inverse(0.0)), [0; 2]);
        }
    }

    /// Host model of the two consecutive dot_8 calls per lane and the final shuffle-down tree.
    fn gemv(x: &[f32; 5120], weights: &[f32; 5120]) -> f32 {
        let words: [u128; 640] = std::array::from_fn(|i| word(weights[i * 8..][..8].try_into().unwrap()));
        let scale = row_scale(words.iter().copied().map(largest).max().unwrap());
        let mut lanes = [0.0f32; 32];
        for (lane, sum) in lanes.iter_mut().enumerate() {
            for tile in 0..10 {
                for at in [2 * (tile * 32 + lane), 2 * (tile * 32 + lane) + 1] {
                    let bytes = codes(words[at], inverse(scale));
                    let mut dot = 0.0f32;
                    for i in (0..8).rev() {
                        let weight = (bytes[i / 4] >> (8 * (i % 4))) as i8;
                        dot = (weight as f32).mul_add(x[8 * at + i], dot);
                    }
                    *sum += dot;
                }
            }
        }
        for off in [16, 8, 4, 2, 1] {
            for i in 0..off {
                lanes[i] += lanes[i + off];
            }
        }
        lanes[0] * scale
    }

    #[test]
    fn gemv_matches_v019_head_dot8() {
        // Generated with ds41_dspark_head_g16.hpp int8_weight and the FP32 fmaf order of head_dot8.
        let row = |seed: usize| {
            std::array::from_fn(|i| {
                let n = i * seed;
                f32::from_bits((((n + 7) % 1024 + 0x3c00) as u32 | ((n >> 3 & 1) as u32) << 15) << 16)
            })
        };
        let x = row(61);
        for (seed, expected) in [(179, 0xc406_bbce), (373, 0x4094_f232), (223, 0x4333_da1a)] {
            assert_eq!(gemv(&x, &row(seed)).to_bits(), expected);
        }
    }

    #[test]
    fn requantizing_can_change_the_shortlist_winner() {
        let (mut x, mut a, mut b) = ([0.0; 5120], [0.0; 5120], [0.0; 5120]);
        x[..2].copy_from_slice(&[1.0, 1.0 / 512.0]);
        a[..3].copy_from_slice(&[1.0 / 256.0, 0.0, 1.0]);
        b[..3].copy_from_slice(&[0.0, 1.0, 1.0]);
        assert!(x[0] * a[0] > x[1] * b[1]);
        assert!(gemv(&x, &a) < gemv(&x, &b));
    }
}
