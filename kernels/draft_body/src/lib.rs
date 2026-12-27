//! The body of the drafter: its three layers, and the way from their output to tokens.
//!
//! - `setup` unpacks the batch's numbers and the head's matrix. `taps` keeps what a pass of the model leaves for the
//!   drafter, and `keys` makes keys and values of it.
//! - A layer has `attention`, `products` and `streams`, the router in `three`, and the `experts`. `routing` is the
//!   older router. `rows` leaves out the rows that the last layer doesn't need.
//! - `scores` finds the best tokens and `picks` joins those of a rank's blocks. `choice` takes one from the lists of
//!   all ranks, with the numbers of `network`. `logits` has the older steps, and `adapter` an addition to the head.
//! - `forks` and `extras` have small kernels for drafts with a fork, and for the other sources of drafts.
//! - `eagle` is EAGLE-3, another drafter.
//! - `parts` is what the others use, and `ring` what they know of the ring between the ranks.
//!
//! `tests/ptx/draft_body.py` compares them with those of ds41-fast.

#[macro_use]
pub mod parts;
pub mod adapter;
pub mod attention;
pub mod choice;
pub mod eagle;
pub mod experts;
pub mod extras;
pub mod forks;
pub mod keys;
pub mod logits;
pub mod network;
pub mod picks;
pub mod products;
pub mod ring;
pub mod routing;
pub mod rows;
pub mod scores;
pub mod setup;
pub mod streams;
pub mod taps;
pub mod three;

ds41_common::programs! {
    adapter = adapter::kernels,
    attend_draft_1 = attention::attend_draft_1,
    attend_draft_2 = attention::attend_draft_2,
    attend_draft_4 = attention::attend_draft_4,
    attention = attention::kernels,
    choice = choice::kernels,
    shrink_1 = eagle::shrink_1,
    shrink_8 = eagle::shrink_8,
    shrink_16 = eagle::shrink_16,
    multiply_1 = eagle::multiply_1,
    multiply_8 = eagle::multiply_8,
    multiply_16 = eagle::multiply_16,
    project_1 = eagle::project_1,
    project_8 = eagle::project_8,
    eagle = eagle::kernels,
    best_token_1 = eagle::best_token_1,
    best_token_8 = eagle::best_token_8,
    eagle_tiles = eagle::tiles,
    last_layers_16 = experts::last_layers_16,
    last_layers_32 = experts::last_layers_32,
    last_layers_16_to_ring = experts::last_layers_16_to_ring,
    last_layers_32_to_ring = experts::last_layers_32_to_ring,
    last_layers_16_1152 = experts::last_layers_16_1152,
    last_layers_32_1152 = experts::last_layers_32_1152,
    last_layers_16_to_ring_1152 = experts::last_layers_16_to_ring_1152,
    last_layers_32_to_ring_1152 = experts::last_layers_32_to_ring_1152,
    first_layers_8 = experts::first_layers_8,
    first_layers_16 = experts::first_layers_16,
    first_layers_8_early = experts::first_layers_8_early,
    first_layers_16_early = experts::first_layers_16_early,
    all_last_layers_8 = experts::all_last_layers_8,
    all_last_layers_16 = experts::all_last_layers_16,
    all_last_layers_8_to_ring = experts::all_last_layers_8_to_ring,
    all_last_layers_16_to_ring = experts::all_last_layers_16_to_ring,
    all_last_layers_8_early = experts::all_last_layers_8_early,
    all_last_layers_16_early = experts::all_last_layers_16_early,
    all_last_layers_8_to_ring_early = experts::all_last_layers_8_to_ring_early,
    all_last_layers_16_to_ring_early = experts::all_last_layers_16_to_ring_early,
    all_last_layers_8_1152 = experts::all_last_layers_8_1152,
    all_last_layers_16_1152 = experts::all_last_layers_16_1152,
    all_last_layers_8_to_ring_1152 = experts::all_last_layers_8_to_ring_1152,
    all_last_layers_16_to_ring_1152 = experts::all_last_layers_16_to_ring_1152,
    all_last_layers_8_early_1152 = experts::all_last_layers_8_early_1152,
    all_last_layers_16_early_1152 = experts::all_last_layers_16_early_1152,
    all_last_layers_8_to_ring_early_1152 = experts::all_last_layers_8_to_ring_early_1152,
    all_last_layers_16_to_ring_early_1152 = experts::all_last_layers_16_to_ring_early_1152,
    fast_keys_16 = extras::fast_keys_16,
    fast_keys_32 = extras::fast_keys_32,
    extras = extras::kernels,
    forks = forks::kernels,
    keys = keys::kernels,
    logits = logits::kernels,
    join_4 = picks::join_4,
    join_8 = picks::join_8,
    join_12 = picks::join_12,
    first_queries_16 = products::first_queries_16,
    first_queries_32 = products::first_queries_32,
    shared_expert = products::shared,
    routing = routing::kernels,
    rows = rows::kernels,
    best1 = scores::best1,
    best1_int8 = scores::best1_int8,
    best1_wide = scores::best1_wide,
    best1_wide_int8 = scores::best1_wide_int8,
    best2 = scores::best2,
    best2_int8 = scores::best2_int8,
    best4 = scores::best4,
    best4_int8 = scores::best4_int8,
    best4_wide = scores::best4_wide,
    best4_wide_int8 = scores::best4_wide_int8,
    best8 = scores::best8,
    best8_int8 = scores::best8_int8,
    best8_wide = scores::best8_wide,
    best8_wide_int8 = scores::best8_wide_int8,
    best16 = scores::best16,
    best16_int8 = scores::best16_int8,
    setup = setup::kernels,
    start_streams = streams::start,
    project_streams_wide = streams::project_streams_wide,
    project_streams_narrow = streams::project_streams_narrow,
    balance_draft_mixes = streams::balance,
    update_draft_streams = streams::update_draft_streams,
    update_streams_from_sums = streams::update_streams_from_sums,
    update_streams_from_quarters = streams::update_streams_from_quarters,
    taps = taps::kernels,
    last_hidden = taps::last_hidden,
    last_hidden_early = taps::last_hidden_early,
    score_few = three::score_few,
    score_few_early = three::score_few_early,
    three = three::kernels,
    route_three = three::route_three,
    route_three_of_few = three::route_three_of_few,
    route_three_of_few_early = three::route_three_of_few_early,
}
