//! The sizes of DeepSeek-V4.1-Flash on four ranks. `include/ds41_config.h` of ds41-fast.

pub const RANKS: usize = 4;
pub const LAYERS: usize = 40;
/// The layers of the drafter.
pub const DRAFT_LAYERS: usize = 3;
/// A row of the model.
pub const HIDDEN: usize = 5120;
pub const VOCABULARY: usize = 129280;
/// The rows of the head that each rank has.
pub const HEAD_ROWS: usize = VOCABULARY / RANKS;
pub const HEADS: usize = 64;
pub const HEAD_WIDTH: usize = 512;
pub const EXPERTS: usize = 384;
pub const DRAFT_EXPERTS: usize = 128;
/// How many of its last tokens a slot keeps at full length. `kSwaWindow`.
pub const WINDOW: usize = 128;
/// The entries of a page. `kKvPageTokens`.
pub const PAGE: usize = 64;
/// The layers whose states the drafter reads.
pub const TAPS: usize = 3;
/// The inner width of an expert that each rank has.
pub const INNER: usize = 2304 / RANKS;
/// What the heads' queries are made from, and those for the index. `kQLoraRank`.
pub const QUERY: usize = 1280;
/// Fp8 weights have a scale for each 32 x 32 of them, and fp4 weights one for each 32 of a row.
pub const SCALED: usize = 32;

/// Layers whose keys and values are compressed for themselves and the layers after them. `is_kv_source_layer`.
pub const SOURCES: [usize; 4] = [2, 8, 14, 20];
/// Layers that choose which compressed entries are read. `is_index_source_layer`.
pub const CHOOSERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
/// Layers that read the Engram.
pub const ENGRAM_LAYERS: [usize; 2] = [1, 14];
/// Whether a layer's compressed entries stand for two tokens each, and not for one. `compress_ratio_for_layer`.
pub const fn halves(layer: usize) -> bool {
    2 <= layer && layer < 20
}

/// MoE expert inner width per rank for `world_size in 1..=4` (`ds41_tp_layout.hpp`).
pub const fn inner_for_world(world_size: usize) -> Option<usize> {
    match world_size {
        1 => Some(2304),
        2 => Some(1152),
        3 => Some(768),
        4 => Some(576),
        _ => None,
    }
}

/// Attention heads owned by `rank` for `world_size in 1..=4` (`64`; `32`; `24,24,16`; `16`).
pub const fn heads_for_world(rank: usize, world_size: usize) -> Option<usize> {
    if world_size == 0 || world_size > RANKS || rank >= world_size {
        return None;
    }
    let groups = 8;
    let base = groups / world_size;
    let spare = groups % world_size;
    let owned_groups = base + if rank < spare { 1 } else { 0 };
    Some(owned_groups * (HEADS / groups))
}

/// Vocabulary rows owned by `rank` for `world_size in 1..=4`, aligned to `SCALED = 32` (`ds41_tp_layout.hpp`).
pub const fn head_rows_for_world(rank: usize, world_size: usize) -> Option<usize> {
    if world_size == 0 || world_size > RANKS || rank >= world_size {
        return None;
    }
    let blocks = VOCABULARY / SCALED;
    let base = blocks / world_size;
    let spare = blocks % world_size;
    let owned_blocks = base + if rank < spare { 1 } else { 0 };
    Some(owned_blocks * SCALED)
}

/// Whether `world_size` uses NVMe expert offload (`TP1` and `TP2`).
pub const fn uses_nvme_offload(world_size: usize) -> bool {
    world_size == 1 || world_size == 2
}

/// Minimum resident experts per layer guaranteed by the residency budget solver (`ds41_nvme_offload_spec.hpp`).
pub const fn min_layer_cap_for_world(world_size: usize) -> Option<u32> {
    match world_size {
        1 => Some(72),
        2 => Some(192),
        3 | 4 => Some(EXPERTS as u32),
        _ => None,
    }
}
