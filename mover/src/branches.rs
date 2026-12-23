//! How slots start over, go back, and split. `reset_slot`, `truncate_slot`, `prepare_fork_slots`, `finish_fork_slots`
//! and the snapshots of `src/runtime/21_kv_pool.cuh`, and `arm_prefix_resume` of `35_slot_state.cuh`. Nothing of it is
//! here yet.
//!
//! Which pages a slot has comes with the next pass, so nothing here has to copy, share or clear tables.

use crate::error::Result;
use crate::mover::Loaded;
use crate::not_ported;
use crate::orders::{Answer, Branch, Cut};

/// `Order::Cut`. `exec_worker_truncate_locked`: `commit_slot_tap_from_batch`, `truncate_slot`, and the drafter's
/// window.
pub fn cut(_all: &mut Loaded, _slots: &[Cut]) -> Result<Answer> {
    not_ported!("going back")
}

/// `Order::Branch`. `prepare_fork_slots`. The next pass needs `all.slots.branched`.
pub fn branch(_all: &mut Loaded, _slot: u32, _base: u32, _branches: Vec<Branch>) -> Result<Answer> {
    not_ported!("branching")
}

/// `Order::Join`. `finish_fork_slots`.
pub fn join(_all: &mut Loaded, _slot: u32, _winner: Option<u32>, _kept: u32) -> Result<Answer> {
    not_ported!("joining branches")
}

/// `Order::Reset`. `reset_slot` and `reset_dspark_window_slot`.
pub fn reset(_all: &mut Loaded, _slots: &[u32]) -> Result<Answer> {
    not_ported!("starting a slot over")
}

/// `Order::Replay`. `arm_prefix_resume`.
pub fn replay(_all: &mut Loaded, _slot: u32, _from: u32, _kept: u32) -> Result<Answer> {
    not_ported!("running a part again")
}
