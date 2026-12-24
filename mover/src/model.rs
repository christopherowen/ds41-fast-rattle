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
