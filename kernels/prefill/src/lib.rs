//! What encodes, moves and decodes a prefill between the ranks.
//!
//! - `window` and `encode` have what the ranks send each other before the attention, and `cyclic` has the rows that
//!   they deal among themselves in turn.
//! - `attention` has the attention, and `slices` its last two matrices.
//! - `dense` and `mapped` have the dense layers. Threads copy the tiles in the first, and the tensor-memory unit does
//!   in the second.
//! - `halves` goes from the end of one half of a layer to the start of the next.
//! - `router` picks the experts of each row, and `routes` sorts the pairs by expert and cuts them into tiles.
//! - `copied`, `tiled` and `pipe` have the first half of the experts, and `down`, `down_small`, `slots` and `chunks`
//!   the second one. `experts` has what they share.
//! - `coded`, `lost` and `bands` add up what the ranks send each other as 16-bit codes, which `codes` describes.
//! - `state` looks after the state of a chunk, and `prim` has conversions, loads and stores.
//! - `span` and `ring` are the checked views of memory and the control block of `kernels/ring`.
//!
//! `tests/ptx/prefill.py` compares them with those of ds41-fast.

#[macro_use]
#[path = "../../ring/src/span.rs"]
#[allow(dead_code, unused_macros, unused_imports)]
pub mod span;
#[path = "../../ring/src/state.rs"]
#[allow(dead_code)]
pub mod ring;

pub mod attention;
pub mod bands;
pub mod chunks;
pub mod coded;
pub mod codes;
pub mod copied;
pub mod cyclic;
pub mod dense;
pub mod down;
pub mod down_small;
pub mod encode;
pub mod experts;
pub mod halves;
pub mod lost;
pub mod mapped;
pub mod pipe;
pub mod prim;
pub mod router;
pub mod routes;
pub mod slices;
pub mod slots;
pub mod state;
pub mod tiled;
pub mod window;

/// The same number, about which Lean then knows nothing. It gives up on a check whose terms get too long, so an index
/// that is checked and not proved goes through this.
#[inline(always)]
pub fn unknown(it: u32) -> u32 {
    it.rotate_left(0)
}

ds41_common::programs! {
    attend_sixteen = attention::attend_sixteen,
    attend_rows = attention::attend_rows,
    attend_rows_early = attention::attend_rows_early,
    attend_window = attention::attend_window,
    attend_full = attention::attend_full,
    attend_full_by_page = attention::attend_full_by_page,
    bands = bands::kernels,
    chunks = chunks::parts,
    down_by_expert = chunks::whole,
    down_by_expert_1152 = chunks::whole_1152,
    coded = coded::kernels,
    copied_128 = copied::copied_128,
    copied_64 = copied::copied_64,
    copied_96 = copied::copied_96,
    copied_ahead_128 = copied::copied_ahead_128,
    copied_ahead_64 = copied::copied_ahead_64,
    cyclic = cyclic::kernels,
    tile_scales = dense::scales,
    shared_gate = dense::shared,
    dense_bf16 = dense::dense_bf16,
    dense_f32 = dense::dense_f32,
    dense_codes = dense::dense_codes,
    narrow_bf16 = dense::narrow_bf16,
    narrow_f32 = dense::narrow_f32,
    narrow_chance = dense::narrow_chance,
    down = down::down,
    down_1152 = down::down_1152,
    down_coded = down::down_coded,
    down_64 = down::down_64,
    down_64_coded = down::down_64_coded,
    down_two = down::down_two,
    down_32_by_64 = down_small::down_32_by_64,
    down_32_by_64_1152 = down_small::down_32_by_64_1152,
    encode_rows = encode::rows,
    encode = encode::encode,
    split_weights = halves::split,
    start_layer = halves::start,
    end_layer = halves::end,
    between_halves = halves::between_halves,
    between_halves_and_norm_later = halves::between_halves_and_norm_later,
    lost = lost::kernels,
    mapped = mapped::mapped,
    mapped_sums = mapped::mapped_output,
    mapped_two = mapped::mapped_two,
    mapped_two_wide = mapped::mapped_two_wide,
    up_by_sm = pipe::up_by_sm,
    up_by_sm_1152 = pipe::up_by_sm_1152,
    pick_and_pack_experts = router::router,
    lists = routes::lists,
    sort_two = routes::two,
    sort_four = routes::four,
    sum_in_slab = slices::sum_in_slab,
    sum_in_shared = slices::sum_in_shared,
    send_middle = slices::send_middle,
    sum_of_ranks = slices::sum_of_ranks,
    few_rows_to_parts = slots::few,
    many_rows_to_parts = slots::many,
    sum_parts_256 = slots::sum_parts_256,
    sum_parts_512 = slots::sum_parts_512,
    sum_parts_1024 = slots::sum_parts_1024,
    state = state::kernels,
    up_team = tiled::up_team,
    up_96 = tiled::up_96,
    up_64 = tiled::up_64,
    up_32 = tiled::up_32,
    window = window::window,
    write_eight_entries = window::write_eight_entries,
}
