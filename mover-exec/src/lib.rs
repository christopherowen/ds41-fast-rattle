//! Unified TP1–TP4 execution fast paths for `ds41-fast` v0.19.0 parity.
//!
//! Pure portable Rust (tested natively on macOS and Linux) with 1:1 correspondence
//! to the formal Rattle specifications in `tp_exec/src/*.rt`:
//! - `topology`: unified `WorldSize(1..=4)` sharding geometry & feature policy.
//! - `prefill`: batched chunked prefill (`m = 1..16384`), `ONE_W2`, `ENC_CQSP64`,
//!   `CED_TAIL_ROWS`, `PREFILL_EVEN_ROWS`, `TP1_LAYER_MAJOR`, `PREFILL_SHARED`,
//!   and prefix-cache resume/equivalence.
//! - `graphs`: CUDA graph capture cache & collective/paging eligibility gate.
//! - `decode`: batched multi-slot decode coordinator (replacing serial `swap_other()`)
//!   with single-pass cap sub-pass slicing and isolated per-slot rollback.
//! - `spec`: 100% integer-only lockstep speculative decoding (`DYNAMIC_K`,
//!   `KNAPSACK_K`, `DEAD_ROWS_TAU`, `STREAM_PRICES`, PLD up to `K=8`, DSpark
//!   `K=1..8`, shared G16 head plan, and lossless greedy verification).

pub mod decode;
pub mod graphs;
pub mod prefill;
pub mod sam;
pub mod spec;
pub mod topology;
pub mod tree;

pub use topology::{
    CollectiveCapabilities, PagingGraphEligibility, PagingTelemetry, TpExecPolicy, WorldSize,
};

#[inline]
pub(crate) fn err(msg: impl Into<String>) -> mover_common::error::Error {
    mover_common::error::Error(msg.into())
}
