//! The ring between the ranks.
//!
//! - `link` has the copies and sums for the mapped buffers of the links, which the engine uses without the ring.
//! - `send` has the kernels that put data into a send buffer of the ring and tell the CPU.
//! - `wait` has those that wait for the data of the other ranks, and `arrive` what they share.
//! - `receive` has those that read them, and `waves` those for the sums that go over the ring in waves.
//! - `pairs` has what else is needed where no rank sends to the opposite one: the ranks then add up in pairs first.
//! - `swap` has the all-to-all, where each rank has something else for each other.
//! - `marks` notes when things happened.
//! - `shards` puts the ranks' parts of a gathered matrix next to each other.
//! - `span` has the checked views of memory that the others use, and `state` the ring's control block.
//!
//! `tests/ptx/ring.py` compares them with those of ds41-fast.

#[macro_use]
pub mod span;
pub mod arrive;
pub mod link;
pub mod marks;
pub mod pairs;
pub mod receive;
pub mod send;
pub mod shards;
pub mod state;
pub mod swap;
pub mod wait;
pub mod waves;

ds41_common::programs! {
    link = link::kernels,
    marks = marks::kernels,
    pairs = pairs::kernels,
    receive = receive::kernels,
    wait_and_gather_bf16_512 = receive::wait_and_gather_bf16_512,
    wait_and_gather_bytes_32 = receive::wait_and_gather_bytes_32,
    wait_and_gather_bytes_256 = receive::wait_and_gather_bytes_256,
    wait_and_gather_bytes_512 = receive::wait_and_gather_bytes_512,
    wait_and_add_residual_rmsnorm_tp2 = receive::wait_and_add_residual_rmsnorm_tp2,
    wait_and_add_residual_rmsnorm_tp2_rows = receive::wait_and_add_residual_rmsnorm_tp2_rows,
    send = send::kernels,
    send_wide = send::wide,
    stage_floats = send::stage_floats,
    stage_bf16 = send::stage_bf16,
    stage_bytes = send::stage_bytes,
    send_floats_512 = send::send_floats_512,
    send_floats_1024 = send::send_floats_1024,
    send_bf16_512 = send::send_bf16_512,
    send_bytes_32 = send::send_bytes_32,
    send_bytes_256 = send::send_bytes_256,
    send_bytes_512 = send::send_bytes_512,
    begin_waves = send::begin_waves,
    begin_waves_early = send::begin_waves_early,
    shards = shards::kernels,
    multiply_q_and_kv_16 = shards::multiply_q_and_kv_16,
    multiply_q_and_kv_16_wide = shards::multiply_q_and_kv_16_wide,
    multiply_q_and_kv_32 = shards::multiply_q_and_kv_32,
    swap = swap::kernels,
    wait = wait::kernels,
    wait_for_peers_early = wait::wait_for_peers_early,
    wait_for_quarters_early = wait::wait_for_quarters_early,
    wait_for_peers_early_and_fetch = wait::wait_for_peers_early_and_fetch,
    wait_for_quarters_early_and_fetch = wait::wait_for_quarters_early_and_fetch,
    wait_for_four_waves = wait::wait_for_four_waves,
    wait_for_four_waves_early = wait::wait_for_four_waves_early,
    wait_for_two_waves = wait::wait_for_two_waves,
    wait_for_two_waves_early = wait::wait_for_two_waves_early,
    wait_for_two_waves_then_early = wait::wait_for_two_waves_then_early,
    wait_for_four_waves_and_fetch = wait::wait_for_four_waves_and_fetch,
    wait_for_four_waves_early_and_fetch = wait::wait_for_four_waves_early_and_fetch,
    wait_for_two_waves_and_fetch = wait::wait_for_two_waves_and_fetch,
    wait_for_two_waves_early_and_fetch = wait::wait_for_two_waves_early_and_fetch,
    wait_for_two_waves_then_early_and_fetch = wait::wait_for_two_waves_then_early_and_fetch,
    take_four_waves = waves::take_four_waves,
    take_four_waves_early = waves::take_four_waves_early,
    take_two_waves = waves::take_two_waves,
    take_two_waves_early = waves::take_two_waves_early,
    take_two_waves_and_add = waves::take_two_waves_and_add,
}
