//! The head as the drafter reads it. It needn't be exact: scans of a matrix with four bits for each weight find the
//! tokens that are likely, and only those get their scores from the one with eight bits. `ensure_cert_int8_head` and
//! `prepare_packed7`.
//!
//! ds41-fast goes on without the second matrix, or without both, if there is no room for them, and then this rank
//! launches other kernels than the rest. Here that is an error.

use crate::device::Device;
use crate::error::Result;
use crate::kernels::Kernels;
use crate::memory::Fixed;
use crate::model::{HEAD_ROWS, HIDDEN};
use ds41_draft_body::setup::Draft5;

/// The weights of a tile, which is what 32 threads read together, and of one of them.
const TILE: usize = 512;
const LANE: usize = 16;

/// Standalone packed draft head (`Draft5` coarse + `SevenBits` packed int8).
pub struct PackedDraftHead {
    /// What a code of eight bits is worth, for each token.
    pub scales: Fixed<f32>,
    /// `Draft5` for each tile.
    pub coarse: Fixed<u64>,
    /// The codes of eight bits in less room: `SevenBits`.
    pub tiles: Fixed<[u32; 2]>,
    pub low: Fixed<u32>,
    pub seventh: Fixed<u16>,
    pub patches: Fixed<u16>,
}

/// Drafter LM head backing:
/// - `SharedG16`: zero-allocation shared path (`DS41_DSPARK_HEAD_G16=1` + `DS41_DSPARK_HEAD_BF16_REFINE=1`,
///   default ON for TP1/TP2), reusing `weights.packed_head.coarse` + `weights.head` BF16 directly
///   (saving ~502 MiB/rank on TP2 and ~1004 MiB on TP1, plus faster Tensor Core coarse scan + 128-token refine).
/// - `Packed`: legacy standalone `Draft5` + `SevenBits` backing (default on TP4 / `DS41_DSPARK_HEAD_G16=0`).
pub enum DraftHead {
    SharedG16(SharedG16Policy),
    Packed(PackedDraftHead),
}

/// Shared G16 draft head policy (`DS41_DSPARK_HEAD_G16` + `DS41_DSPARK_HEAD_BF16_REFINE`).
/// Reuses the target LM head's coarse 4-bit plane on TP1/TP2 (saving 562 MiB on TP1, 281 MiB/rank on TP2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedG16Policy {
    pub enabled: bool,
    pub refine_from_bf16: bool,
    /// Reconstruct the proposal head's INT8 rows from BF16 only for shortlisted IDs.
    pub requantize_int8: bool,
    pub max_rows: usize,
    pub vocab_local: usize,
}

impl SharedG16Policy {
    pub const MAX_ROWS: usize = 56;

    pub const fn for_world(world_size: usize, vocab_local: usize, save_draft_logits: bool) -> Self {
        let valid_shard = matches!(vocab_local, 129_280 | 64_640 | 43_104 | 43_072 | 32_320);
        let default_on = matches!(world_size, 1 | 2);
        let enabled = default_on && valid_shard && !save_draft_logits;
        Self { enabled, refine_from_bf16: enabled, requantize_int8: false, max_rows: Self::MAX_ROWS, vocab_local }
    }

    pub const fn can_launch(&self, rows: usize) -> bool {
        self.enabled && rows >= 1 && rows <= self.max_rows
    }

    pub const fn refine_cap(rows: usize) -> usize {
        if rows <= 8 {
            128
        } else if rows <= 16 {
            96
        } else {
            64
        }
    }
}

impl DraftHead {
    pub fn new(device: &Device, kernels: &Kernels, head: &Fixed<u16>) -> Result<Self> {
        Self::with_rows(device, kernels, head, HEAD_ROWS)
    }

    /// Builds the optimal drafter head for `world_size`:
    /// - On TP1/TP2 with `DS41_DSPARK_HEAD_G16 != 0`: returns zero-allocation `DraftHead::SharedG16`
    ///   reusing `weights.packed_head.coarse` + `weights.head` BF16 (~502 MiB/rank saved on TP2).
    /// - Otherwise: builds standalone `DraftHead::Packed` (`Draft5` + `SevenBits`).
    pub fn for_world(
        device: &Device, kernels: &Kernels, head: &Fixed<u16>, local: usize, world_size: usize,
    ) -> Result<Self> {
        let env_off = matches!(
            std::env::var("DS41_DSPARK_HEAD_G16").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "no" | "NO")
        );
        let mut policy = SharedG16Policy::for_world(world_size, local, false);
        if !env_off && policy.enabled {
            crate::check!(head.len() == local * HIDDEN, "wrong physical draft head width {local}");
            policy.requantize_int8 = world_size == 2 && std::env::var("DS41_TP2_DSPARK_G16_INT8").as_deref() == Ok("1");
            return Ok(Self::SharedG16(policy));
        }
        Self::with_rows(device, kernels, head, local)
    }

    /// Build the standalone packed drafter head for any TP1–TP4 local vocabulary shard
    /// (`129_280`, `64_640`, `43_104`, `43_072`, `32_320`).
    pub fn with_rows(device: &Device, kernels: &Kernels, head: &Fixed<u16>, local: usize) -> Result<Self> {
        crate::check!(
            matches!(local, 129_280 | 64_640 | 43_104 | 43_072 | 32_320) && head.len() == local * HIDDEN,
            "wrong physical draft head width {local}"
        );
        let mut codes = device.unwritten::<i8>("head.int8", local * HIDDEN)?;
        let mut scales = device.unwritten("head.int8_scale", local)?;
        // Nobody reads these two: they bound a score by the codes, and drafts need no bounds.
        let mut norms = device.unwritten("head.int8_norm", local)?;
        let mut bounds = device.unwritten("head.int8_bound", local)?;
        let mut coarse = device.unwritten("head.draft", local * HIDDEN / TILE * size_of::<Draft5>() / 8)?;
        let stream = device.default_stream();

        let program = &kernels.head.pack_int8;
        program.pack_int8(
            &stream,
            &*kernels.one(local, 256, |shape| program.prepare_pack_int8(shape))?,
            &*stream.read(head, ..)?,
            &mut *stream.write(&mut codes, ..)?,
            &mut *stream.write(&mut scales, ..)?,
            &mut *stream.write(&mut norms, ..)?,
            &mut *stream.write(&mut bounds, ..)?,
            HIDDEN as u32,
        )?;
        let program = &kernels.draft_body.setup;
        program.pack_draft(
            &stream,
            &*kernels.one((local * HIDDEN / LANE).div_ceil(128), 128, |shape| program.prepare_pack_draft(shape))?,
            &*stream.read(&codes, ..)?.of()?,
            &*stream.write(&mut coarse, ..)?.shared::<Draft5>()?,
        )?;
        let packed = {
            let host_codes = device.get_now(&codes, ..)?;
            // Wait for `pack_draft` to finish reading `codes` before freeing temp GPU buffers (~331 MiB peak saving on TP2).
            device.settle()?;
            drop((codes, norms, bounds));
            SevenBits::of(&host_codes)
        };
        let it = Self::Packed(PackedDraftHead {
            tiles: device.fixed("head.seven_tiles", &packed.tiles)?,
            low: device.fixed("head.seven_low", &packed.low)?,
            seventh: device.fixed("head.seven_seventh", &packed.seventh)?,
            patches: device.fixed("head.seven_patches", &packed.patches)?,
            scales: scales.promise_fixed(),
            coarse: coarse.promise_fixed(),
        });
        // Other streams may now read the finished draft head buffers.
        device.settle()?;
        Ok(it)
    }

    /// Returns true if this draft head shares the target's `packed_head.coarse` + BF16 `weights.head`.
    pub fn is_shared_g16(&self) -> bool {
        matches!(self, Self::SharedG16(_))
    }

    pub(crate) fn mode_name(&self) -> &'static str {
        match self {
            Self::SharedG16(p) if p.requantize_int8 => "shared_g16_int8_from_bf16",
            Self::SharedG16(_) => "shared_g16_bf16",
            Self::Packed(_) => "packed_draft5_7b",
        }
    }

    /// Persistent extra device memory footprint (bytes) allocated exclusively by this `DraftHead`.
    /// Returns `0` for `DraftHead::SharedG16` (~502 MiB/rank saved on TP2, ~1004 MiB on TP1).
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::SharedG16(_) => 0,
            Self::Packed(p) => {
                p.scales.len() * size_of::<f32>()
                    + p.coarse.len() * size_of::<u64>()
                    + p.tiles.len() * size_of::<[u32; 2]>()
                    + p.low.len() * size_of::<u32>()
                    + p.seventh.len() * size_of::<u16>()
                    + p.patches.len() * size_of::<u16>()
            }
        }
    }
}

/// Codes of eight bits in less room, since the highest two bits of most are the same. `PackedHead`.
#[derive(Default)]
struct SevenBits {
    /// Which lanes of a tile have codes whose highest two bits differ, and where their patches start.
    tiles: Vec<[u32; 2]>,
    /// The lowest six bits of a lane's 16 codes in three words, which lie 32 words apart. The fourth four codes are in
    /// the highest two bits of the bytes of the others.
    low: Vec<u32>,
    /// The seventh bit of each code: `one_each`.
    seventh: Vec<u16>,
    /// For each of those lanes, which of its codes they are.
    patches: Vec<u16>,
}

impl SevenBits {
    /// `pack_head` with seven bits.
    fn of(codes: &[i8]) -> Self {
        let tiles = codes.len() / TILE;
        let mut it = Self { low: vec![0; tiles * 96], seventh: Vec::with_capacity(tiles * 32), ..Self::default() };
        for (codes, low) in codes.chunks_exact(TILE).zip(it.low.chunks_exact_mut(96)) {
            let (mut mask, first) = (0u32, it.patches.len() as u32);
            for (lane, codes) in codes.chunks_exact(LANE).enumerate() {
                let word = |at: usize| u32::from_le_bytes(std::array::from_fn(|byte| codes[4 * at + byte] as u8));
                let words: [u32; 4] = std::array::from_fn(word);
                for part in 0..3 {
                    let last = (words[3] & 0x3F3F_3F3F) << (6 - 2 * part) & 0xC0C0_C0C0;
                    low[32 * part + lane] = words[part] & 0x3F3F_3F3F | last;
                }
                it.seventh.push(one_each(words.map(|word| word >> 6)));
                let patch = one_each(words.map(|word| word >> 6 ^ word >> 7));
                if patch != 0 {
                    mask |= 1 << lane;
                    it.patches.push(patch);
                }
            }
            it.tiles.push([mask, first]);
        }
        it
    }
}

/// The lowest bit of each byte of four words. A byte of the first word is four bits from the next one, and the same
/// byte of the next word one bit.
fn one_each(words: [u32; 4]) -> u16 {
    let near = |word: u32| {
        let word = word & 0x0101_0101;
        let word = (word | word >> 4) & 0x0011_0011;
        (word | word >> 8) & 0x1111
    };
    words.into_iter().enumerate().fold(0, |all, (at, word)| all | (near(word) << at) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `decode_lane<7>`, as the kernels do it.
    fn lane(it: &SevenBits, tile: usize, lane: usize) -> [u32; 4] {
        let spread = |word: u32| {
            let word = (word | word << 8) & 0x00FF_00FF;
            (word | word << 4) & 0x0F0F_0F0F
        };
        let [a, b, c] = [0, 32, 64].map(|part| it.low[tile * 96 + part + lane]);
        let d = (a & 0xC0C0_C0C0) >> 6 | (b & 0xC0C0_C0C0) >> 4 | (c & 0xC0C0_C0C0) >> 2;
        let plane = spread(it.seventh[tile * 32 + lane] as u32);
        let [mask, first] = it.tiles[tile];
        let before = (mask & ((1 << lane) - 1)).count_ones();
        let patch = if mask >> lane & 1 != 0 { spread(it.patches[(first + before) as usize] as u32) } else { 0 };
        let mut word = 0;
        [a, b, c, d].map(|low| {
            let it = low & 0x3F3F_3F3F | plane << (6 - word) & 0x4040_4040;
            word += 1;
            (it | (it & 0x4040_4040) << 1) ^ (patch << (8 - word) & 0x8080_8080)
        })
    }

    #[test]
    fn codes_come_back_from_seven_bits() {
        // The first tile has every code, the second only small ones, and the third a large one here and there.
        let codes: Vec<i8> = (0..3 * TILE as i32)
            .map(|at| match at / TILE as i32 {
                0 => (at * 37 + at / 256 * 5) as i8,
                1 => (at % 127 - 63) as i8,
                _ => (if at % 101 == 0 { -128 + at % 7 } else { at % 11 - 5 }) as i8,
            })
            .collect();
        let packed = SevenBits::of(&codes);
        assert_eq!(packed.tiles[0][0], u32::MAX);
        assert_eq!(packed.tiles[1], [0, 32]);
        assert!(packed.tiles[2][0].count_ones() == 5 && packed.patches.len() == 37);
        for (at, codes) in codes.chunks_exact(LANE).enumerate() {
            let bytes = lane(&packed, at / 32, at % 32).into_iter().flat_map(u32::to_le_bytes);
            assert_eq!(bytes.map(|byte| byte as i8).collect::<Vec<_>>(), codes, "lane {at}");
        }
    }

    #[test]
    fn shared_g16_policy_gates_tp1_tp2_and_save_logits() {
        let tp1 = SharedG16Policy::for_world(1, 129_280, false);
        let tp2 = SharedG16Policy::for_world(2, 64_640, false);
        let tp2_logits = SharedG16Policy::for_world(2, 64_640, true);
        let tp4 = SharedG16Policy::for_world(4, 32_320, false);
        assert!(tp1.enabled && tp1.refine_from_bf16 && tp1.can_launch(8));
        assert!(tp2.enabled && tp2.refine_from_bf16 && tp2.can_launch(56) && !tp2.can_launch(57));
        assert!(!tp1.requantize_int8 && !tp2.requantize_int8);
        assert!(!tp2_logits.enabled && !tp2_logits.can_launch(1));
        assert!(!tp4.enabled);
        assert_eq!(SharedG16Policy::refine_cap(8), 128);
        assert_eq!(SharedG16Policy::refine_cap(16), 96);
        assert_eq!(SharedG16Policy::refine_cap(32), 64);
    }
}
