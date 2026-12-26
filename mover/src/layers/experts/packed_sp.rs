//! Rank-major TP2 FFN packets. The first 330 quads are written by between_halves,
//! the last three by pick_experts. Only those two kernels own a packet before gather.

use super::{HIDDEN, PACKED};
use crate::layers::plan::TRIMS;
use std::ops::Range;

pub(crate) const MIN: usize = 1024;
pub(crate) const QUADS: usize = PACKED / 16;
const _: () = assert!(QUADS == 333 && PACKED == QUADS * 16);

// Reserve the entire maximum p21b scratch prefix, including the other
// resident CTAs even for short launches. The packet is dead after unpack.
const FIRST: usize = 96 * 16 * HIDDEN * size_of::<u16>();

pub(crate) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41_TP2_PREFILL_PACKED").as_deref() == Ok("1"))
}

/// Guesses only order this rank's SSD queue. Exact CSR still drives demand.
/// In packed mode only local BF16 rows exist. Intersect with the CED suffix
/// before sampling so no forecast reads the peer's stale BF16.
pub(crate) fn forecast_window(count: usize, kept: usize, packet: Option<Layout>) -> Range<usize> {
    let own = packet.map_or(0..count, Layout::rows);
    count.saturating_sub(kept).clamp(own.start, own.end)..own.end
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    count: usize,
    rank: usize,
}

impl Layout {
    /// Called only in full SP, never for the two ping-pong batches. Require
    /// complete 64-row score tiles per rank. Keep the L19 CED handoff on BF16.
    pub(crate) fn select(
        enabled: bool,
        world: usize,
        rank: usize,
        layer: usize,
        count: usize,
        single_text: bool,
        shared_bytes: usize,
    ) -> Option<Self> {
        if !enabled
            || world != 2
            || rank >= 2
            || !single_text
            || layer >= TRIMS - 1
            || !(MIN..=16_384).contains(&count)
            || !count.is_multiple_of(128)
        {
            return None;
        }
        let layout = Self { count, rank };
        (layout.all().end <= shared_bytes).then_some(layout)
    }

    pub(crate) fn rows(self) -> Range<usize> {
        self.rank * (self.count / 2)..(self.rank + 1) * (self.count / 2)
    }

    pub(crate) fn packet(self) -> Range<usize> {
        let rows = self.rows();
        FIRST + rows.start * PACKED..FIRST + rows.end * PACKED
    }

    pub(crate) fn all(self) -> Range<usize> {
        FIRST..FIRST + self.count * PACKED
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forecast_reads_only_owned_retained_rows() {
        for count in (MIN..=16_384).step_by(128) {
            let half = count / 2;
            let at = |rank| Layout::select(true, 2, rank, 18, count, true, usize::MAX);
            for kept in [0, 1, half - 1, half, half + 1, count - 1, count, count + 1] {
                let all = forecast_window(count, kept, None);
                let a = forecast_window(count, kept, at(0));
                let b = forecast_window(count, kept, at(1));
                assert_eq!(all, count.saturating_sub(kept)..count);
                assert_eq!(a, all.start.min(half)..half);
                assert_eq!(b, all.start.max(half)..count);
                assert_eq!(a.len() + b.len(), all.len());
            }
        }
    }

    #[test]
    fn guard_masks_world_layer_rows_text_and_space() {
        let select =
            |world, rank, layer, count, text, room| Layout::select(true, world, rank, layer, count, text, room);
        assert!(Layout::select(false, 2, 0, 0, 8192, true, usize::MAX).is_none());
        assert!(select(2, 2, 0, 8192, true, usize::MAX).is_none());
        assert!(select(2, 0, 0, 8192, false, usize::MAX).is_none());
        for world in 1..=4 {
            for layer in 0..40 {
                assert_eq!(
                    select(world, 0, layer, 8192, true, usize::MAX).is_some(),
                    world == 2 && layer < 19
                );
            }
        }
        for count in 0..=16_512 {
            let end = FIRST + count * PACKED;
            let selected = select(2, 0, 0, count, true, end).is_some();
            assert_eq!(selected, (1024..=16384).contains(&count) && count % 128 == 0);
            assert!(select(2, 1, 0, count, true, end - 1).is_none());
        }
    }

    #[test]
    fn disjoint_packets_cover_wire_and_exact_last_store() {
        for count in (MIN..=16_384).step_by(128) {
            // Even the SHARED_JOINED prefix alone has room.
            let at = |r| Layout::select(true, 2, r, 18, count, true, count * 32768).unwrap();
            let (a, b) = (at(0), at(1));
            assert_eq!(a.rows(), 0..count / 2);
            assert_eq!(b.rows(), count / 2..count);
            assert_eq!(a.all(), b.all());
            assert_eq!(a.packet().start, a.all().start);
            assert_eq!(a.packet().end, b.packet().start);
            assert_eq!(b.packet().end, b.all().end);
            for part in [a, b] {
                assert_eq!(part.packet().start % 16, 0);
                assert_eq!(part.rows().len() % 64, 0);
                let last = part.packet().start + (part.rows().len() - 1) * QUADS * 16;
                let after_codes = last + 320 * 16;
                let after_scales = after_codes + 10 * 16;
                assert_eq!(after_scales, last + HIDDEN + HIDDEN / 32);
                assert_eq!(after_scales + 2 * 6 * 4, part.packet().end);
            }
            assert!(count * QUADS < u32::MAX as usize);
        }
    }

    // Model tap::quantize and halves::norm_and_quantize on finite BF16.
    // With a power-of-two scale, every product that can survive rounding
    // to e4m3 is representable in BF16. This does not exercise PTX.
    #[test]
    fn equal_scale_and_no_extra_rounding_before_e4m3() {
        for magnitude in 0u32..0x7f80 {
            let value = f32::from_bits(magnitude << 16);
            let bits = (value.max(1e-4) * (1.0 / 448.0)).to_bits();
            let scale = (bits + 0x7f_ffff) >> 23;
            let ceiling = (bits >> 23) + u32::from(bits & 0x7f_ffff != 0);
            assert_eq!(scale, ceiling);
            assert!((105..=247).contains(&scale));
            // Any of the other 31 elements can set a larger group scale.
            for exponent in scale..=247 {
                let scaled = value * f32::from_bits((254 - exponent) << 23);
                assert!(scaled <= 448.0);
                if scaled >= 1.0 / 1024.0 {
                    assert_eq!(scaled.to_bits() & 0xffff, 0);
                }
            }
        }
    }
}
