//! Unified TP1–TP4 batched multi-slot decode coordinator (replacing serial `swap_other()`).
//!
//! Supports concurrent active slots across all topologies (`16` on TP1/TP2, `64`
//! on TP3/TP4) in a single batched decode pass whenever `total_rows * 6 <= min_layer_cap`,
//! falling back deterministically to disjoint sub-pass slices when exceeded.
//!
//! Formally mirrors `tp_exec/src/lib.rt`:
//! - Strict pairwise KV page disjointness across all active slots.
//! - Zero cross-slot interference on verification, `Cut`, EOS, length truncation,
//!   or numerical fault rollback (`kept_rows == 0` rolls back ONLY the faulted slot).
//! - Exact Engram 4-gram window & DSpark window rollback on `Cut` / reset.

use crate::err;
use crate::graphs::{DecodeShapeKey, DraftMode, GraphGateOutcome, evaluate_graph_gate};
use crate::prefill::{ENGRAM_PAD_TOKEN, kv_address};
use crate::spec::{
    DEAD_ROW_SENTINEL, DeadRowsConfig, DeadRowsPlan, StopReason, VerifyOutcome,
    compute_dead_rows_plan_q16, verify_speculative_greedy,
};
use crate::topology::{
    CollectiveCapabilities, KV_SOURCES, PagingGraphEligibility, VOCABULARY, WorldSize,
};
use mover_common::error::Result;
use std::collections::HashSet;

/// Maximum rows of a single decode pass (`kDecodeGraphMaxM`).
pub const MAX_DECODE_ROWS: u32 = 192;

/// Persistent committed state of one concurrent decode slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotDecodeState {
    pub slot: u32,
    /// Committed token history length (next decode anchor position).
    pub position: u32,
    /// Last committed token (anchor input for next decode step).
    pub anchor_token: u32,
    /// Last 3 committed tokens `[tok(pos-1), tok(pos-2), tok(pos-3)]` for Engram 4-gram alignment.
    pub engram_tail: [u32; 3],
    /// Reserved physical KV page IDs per source (must be pairwise disjoint across all active slots).
    pub kv_pages: [Vec<u32>; KV_SOURCES],
    /// Committed DSpark window length (equals `position` after commit/cut).
    pub drafter_window_len: u32,
    /// Remaining output token budget (`> 0` while active).
    pub max_tokens_left: usize,
    pub eos_token: Option<u32>,
    /// Tentative speculative state while a verify pass is in flight before `Cut`.
    pub pending: Option<PendingVerify>,
    pub quarantined: bool,
    pub finished: Option<StopReason>,
}

/// Tentative verification state of one slot awaiting `Cut`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingVerify {
    pub base_position: u32,
    pub base_anchor: u32,
    pub base_engram_tail: [u32; 3],
    pub drafts: Vec<u32>,
    pub dead_plan: DeadRowsPlan,
    pub target_winners: Vec<Option<u32>>,
}

impl SlotDecodeState {
    pub fn new(
        slot: u32,
        prompt: &[u32],
        kv_pages: [Vec<u32>; KV_SOURCES],
        max_tokens_left: usize,
        eos_token: Option<u32>,
    ) -> Result<Self> {
        if prompt.is_empty() {
            return Err(err("slot prompt must be non-empty"));
        }
        let position = u32::try_from(prompt.len()).map_err(|_| err("prompt exceeds u32"))?;
        let anchor_token = *prompt.last().unwrap();
        let at = |back: usize| -> u32 {
            prompt
                .len()
                .checked_sub(back)
                .and_then(|i| prompt.get(i).copied())
                .unwrap_or(ENGRAM_PAD_TOKEN)
        };
        Ok(Self {
            slot,
            position,
            anchor_token,
            engram_tail: [at(1), at(2), at(3)],
            kv_pages,
            drafter_window_len: position,
            max_tokens_left,
            eos_token,
            pending: None,
            quarantined: false,
            finished: None,
        })
    }

    /// Engram 4-gram context for row `offset` (`0` = anchor, `1..=k` = drafts).
    pub fn engram_fours_for_step(&self, drafts: &[u32]) -> Vec<[u32; 4]> {
        let mut out = Vec::with_capacity(1 + drafts.len());
        let mut ctx = self.engram_tail;
        for &tok in std::iter::once(&self.anchor_token).chain(drafts.iter()) {
            out.push([tok, ctx[0], ctx[1], ctx[2]]);
            ctx = [tok, ctx[0], ctx[1]];
        }
        out
    }

    /// Clean reset of a slot (e.g. after fault quarantine or request completion).
    pub fn reset(&mut self) {
        self.position = 0;
        self.anchor_token = ENGRAM_PAD_TOKEN;
        self.engram_tail = [ENGRAM_PAD_TOKEN; 3];
        for src in &mut self.kv_pages {
            src.clear();
        }
        self.drafter_window_len = 0;
        self.max_tokens_left = 0;
        self.pending = None;
        self.quarantined = false;
        self.finished = None;
    }
}

/// One slot's submission into a batched multi-slot decode pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeSlotSubmission {
    pub slot: u32,
    pub drafts: Vec<u32>,
    pub draft_confs_q16: Vec<u32>,
}

/// Planned sub-pass slice respecting single-pass expert capacity (`M * 6 <= min_layer_cap`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeSubPass {
    pub slots: Vec<DecodeSlotSubmission>,
    pub total_rows: u32,
    pub graph_gate: GraphGateOutcome,
    pub shape_key: DecodeShapeKey,
}

/// Partition `0..active_count` into contiguous disjoint slices of at most `max_per_pass`
/// matching `tp_exec/src/lib.rt::subpass_slices`.
pub fn partition_subpasses(active_count: u32, max_per_pass: u32) -> Result<Vec<(u32, u32)>> {
    if max_per_pass == 0 {
        return Err(err("max_per_pass must be positive"));
    }
    let mut slices = Vec::new();
    let mut start = 0u32;
    while start < active_count {
        let len = (active_count - start).min(max_per_pass);
        slices.push((start, len));
        start += len;
    }
    Ok(slices)
}

/// Batched multi-slot decode coordinator for TP1–TP4.
#[derive(Clone, Debug)]
pub struct BatchedDecodeCoordinator {
    pub world: WorldSize,
    pub slots: Vec<Option<SlotDecodeState>>,
}

impl BatchedDecodeCoordinator {
    pub fn new(world: WorldSize) -> Self {
        Self { world, slots: vec![None; world.max_slots() as usize] }
    }

    /// Admit a slot into the coordinator, checking pairwise KV page disjointness
    /// against all other active slots (fail-closed against aliasing!).
    pub fn admit_slot(&mut self, state: SlotDecodeState) -> Result<()> {
        let idx = state.slot as usize;
        if idx >= self.slots.len() {
            return Err(err(format!(
                "slot {} exceeds world {:?} max_slots {}",
                state.slot,
                self.world,
                self.slots.len()
            )));
        }
        if self.slots[idx].is_some() {
            return Err(err(format!("slot {} is already active", state.slot)));
        }
        // Check internal page uniqueness and disjointness vs all other active slots.
        let mut seen = HashSet::new();
        for existing in self.slots.iter().flatten() {
            for &pg in existing.kv_pages.iter().flatten() {
                seen.insert(pg);
            }
        }
        for &pg in state.kv_pages.iter().flatten() {
            if !seen.insert(pg) {
                return Err(err(format!("aliased KV page {pg} on slot {}", state.slot)));
            }
        }
        self.slots[idx] = Some(state);
        Ok(())
    }

    pub fn remove_slot(&mut self, slot: u32) -> Option<SlotDecodeState> {
        self.slots.get_mut(slot as usize).and_then(Option::take)
    }

    /// Plan one or more batched multi-slot decode sub-passes across all submitted slots.
    ///
    /// Replaces TP2's serial `swap_other()` loop: all slots fitting within
    /// `min(MAX_DECODE_ROWS, paging.max_single_pass_rows)` execute together in ONE
    /// batched decode pass with full CUDA graph eligibility!
    pub fn plan_batch(
        &self,
        submissions: &[DecodeSlotSubmission],
        collective: CollectiveCapabilities,
        paging: PagingGraphEligibility,
    ) -> Result<Vec<DecodeSubPass>> {
        if submissions.is_empty() {
            return Err(err("empty decode batch"));
        }
        let mut seen_slots = HashSet::new();
        for sub in submissions {
            if !seen_slots.insert(sub.slot) {
                return Err(err(format!("duplicate slot {} in decode batch", sub.slot)));
            }
            let Some(Some(state)) = self.slots.get(sub.slot as usize) else {
                return Err(err(format!("slot {} not admitted", sub.slot)));
            };
            if state.quarantined || state.finished.is_some() || state.pending.is_some() {
                return Err(err(format!("slot {} is not ready for decode", sub.slot)));
            }
            if state.max_tokens_left == 0 {
                return Err(err(format!("slot {} has zero remaining budget", sub.slot)));
            }
            for &d in &sub.drafts {
                if d >= VOCABULARY {
                    return Err(err(format!("invalid draft token {d} on slot {}", sub.slot)));
                }
            }
        }

        let max_rows = MAX_DECODE_ROWS.min(paging.max_single_pass_rows.max(1));
        let gate = evaluate_graph_gate(self.world, collective, paging);

        // Greedily pack submissions into minimal disjoint sub-passes respecting `max_rows`.
        let mut subpasses = Vec::new();
        let mut cur_slots: Vec<DecodeSlotSubmission> = Vec::new();
        let mut cur_rows = 0u32;

        for sub in submissions {
            let need = 1u32
                .checked_add(u32::try_from(sub.drafts.len()).map_err(|_| err("drafts overflow"))?)
                .ok_or_else(|| err("row count overflow"))?;
            if need > max_rows {
                return Err(err(format!(
                    "single slot {} needs {need} rows exceeding max_rows {max_rows}",
                    sub.slot
                )));
            }
            if !cur_slots.is_empty() && cur_rows + need > max_rows {
                subpasses.push(self.finish_subpass(cur_slots, cur_rows, gate));
                cur_slots = Vec::new();
                cur_rows = 0;
            }
            cur_slots.push(sub.clone());
            cur_rows += need;
        }
        if !cur_slots.is_empty() {
            subpasses.push(self.finish_subpass(cur_slots, cur_rows, gate));
        }
        Ok(subpasses)
    }

    fn finish_subpass(
        &self,
        slots: Vec<DecodeSlotSubmission>,
        total_rows: u32,
        graph_gate: GraphGateOutcome,
    ) -> DecodeSubPass {
        let mut short = true;
        let mut all_halved = true;
        let mut all_whole = true;
        let mut any_drafts = false;
        for sub in &slots {
            if !sub.drafts.is_empty() {
                any_drafts = true;
            }
            if let Some(Some(st)) = self.slots.get(sub.slot as usize) {
                let pos = st.position;
                if pos >= 32 {
                    short = false;
                }
                if pos.div_ceil(2) > 512 {
                    all_halved = false;
                }
                if pos >= 512 {
                    all_whole = false;
                }
            }
        }
        let shape_key = DecodeShapeKey {
            world: self.world,
            first_layer: 0,
            rows: total_rows,
            short,
            all_halved,
            all_whole,
            mixed: slots.len() > 1,
            some_far: !all_whole,
            all_far: !all_halved,
            drafts: if any_drafts { DraftMode::Yes } else { DraftMode::No },
            engram_way: 0,
        };
        DecodeSubPass { slots, total_rows, graph_gate, shape_key }
    }

    /// Stage tentative verification results for a batched sub-pass (pre-`Cut`),
    /// clamping dead rows with `DEAD_ROW_SENTINEL` per slot.
    pub fn stage_verify_batch(
        &mut self,
        subpass: &DecodeSubPass,
        batch_winners: &[Option<u32>],
        dead_cfg: DeadRowsConfig,
        p_cold_q16: u32,
        plan_weighed_by_stream_prices: bool,
    ) -> Result<()> {
        if batch_winners.len() != subpass.total_rows as usize {
            return Err(err(format!(
                "batch_winners len {} != total_rows {}",
                batch_winners.len(),
                subpass.total_rows
            )));
        }
        let mut offset = 0usize;
        for sub in &subpass.slots {
            let width = 1 + sub.drafts.len();
            let raw_winners = &batch_winners[offset..offset + width];
            offset += width;

            let dead_plan = compute_dead_rows_plan_q16(
                &sub.draft_confs_q16,
                dead_cfg,
                p_cold_q16,
                plan_weighed_by_stream_prices,
            );
            let mut clamped = raw_winners.to_vec();
            for r in 1..width {
                if dead_plan.is_row_dead(r as u32) {
                    clamped[r] = Some(DEAD_ROW_SENTINEL);
                }
            }

            let state = self.slots[sub.slot as usize]
                .as_mut()
                .ok_or_else(|| err(format!("slot {} vanished", sub.slot)))?;
            state.pending = Some(PendingVerify {
                base_position: state.position,
                base_anchor: state.anchor_token,
                base_engram_tail: state.engram_tail,
                drafts: sub.drafts.clone(),
                dead_plan,
                target_winners: clamped,
            });
        }
        Ok(())
    }

    /// Commit `Cut` / rollback independently for every slot in a verified batch.
    ///
    /// Guarantees:
    /// - Normal/EOS/Length: advances `position`, `anchor_token`, `engram_tail`,
    ///   and `drafter_window_len` by `kept_rows`, leaving zero tentative rows.
    /// - Fault: rolls back `position`, `anchor_token`, `engram_tail`, and
    ///   `drafter_window_len` strictly to `base_position` (`kept_rows == 0`) and
    ///   quarantines ONLY the faulted slot — sibling slots are unaffected!
    pub fn cut_batch(&mut self, slot_ids: &[u32]) -> Result<Vec<(u32, VerifyOutcome)>> {
        let mut results = Vec::with_capacity(slot_ids.len());
        for &slot_id in slot_ids {
            let state = self
                .slots
                .get_mut(slot_id as usize)
                .and_then(Option::as_mut)
                .ok_or_else(|| err(format!("slot {slot_id} not active")))?;
            let pending = state
                .pending
                .take()
                .ok_or_else(|| err(format!("slot {slot_id} has no pending verification")))?;

            let outcome = verify_speculative_greedy(
                &pending.drafts,
                &pending.target_winners,
                pending.dead_plan.last_live_k,
                state.eos_token,
                state.max_tokens_left,
            )?;

            if outcome.reason == Some(StopReason::Fault) {
                // Full lossless rollback to pre-step committed state; zero leaked tentative state!
                state.position = pending.base_position;
                state.anchor_token = pending.base_anchor;
                state.engram_tail = pending.base_engram_tail;
                state.drafter_window_len = pending.base_position;
                state.quarantined = true;
                state.finished = Some(StopReason::Fault);
            } else {
                // Advance committed position, Engram tail, and drafter window strictly by `kept_rows`.
                let mut ctx = pending.base_engram_tail;
                for &tok in &outcome.emitted {
                    ctx = [tok, ctx[0], ctx[1]];
                }
                let last_tok = *outcome
                    .emitted
                    .last()
                    .ok_or_else(|| err("non-fault outcome must emit >= 1 token"))?;
                state.position = pending
                    .base_position
                    .checked_add(outcome.kept_rows)
                    .ok_or_else(|| err("position overflow"))?;
                state.anchor_token = last_tok;
                state.engram_tail = ctx;
                state.drafter_window_len = state.position;
                state.max_tokens_left = state.max_tokens_left.saturating_sub(outcome.emitted.len());
                state.finished = outcome.reason;
                // Verify KV page coverage still covers committed position.
                for src in 0..KV_SOURCES {
                    let needed_page = kv_address(state.position.saturating_sub(1), src).page_index;
                    if (needed_page as usize) >= state.kv_pages[src].len() {
                        // Rollback fail-closed if reserved pages don't cover committed position.
                        state.position = pending.base_position;
                        state.anchor_token = pending.base_anchor;
                        state.engram_tail = pending.base_engram_tail;
                        state.drafter_window_len = pending.base_position;
                        return Err(err(format!(
                            "slot {slot_id} KV source {src} lacks page {needed_page}"
                        )));
                    }
                }
            }
            results.push((slot_id, outcome));
        }
        Ok(results)
    }
}

/// Candidate token + f64 score bit pattern matching `ds41_core::slots::Candidate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidateScore {
    pub score_bits: u64,
    pub token: u32,
}

impl CandidateScore {
    pub fn new(score: f64, token: u32) -> Self {
        Self { score_bits: score.to_bits(), token }
    }

    pub fn token_if_valid(&self) -> Option<u32> {
        let s = f64::from_bits(self.score_bits);
        (s > -1e299 && s < 1e300).then_some(self.token)
    }
}

/// Deterministic, rank-order-canonical, NaN/Inf-symmetric candidate reduction across TP1–TP4.
/// Matches `mover/src/passes/head.rs::best_for_world`:
/// - If ANY rank carries `NaN` or `+Inf` (fault sentinel >= `1e300`), EVERY rank returns the
///   canonical fault candidate `CandidateScore::new(f64::INFINITY, 0)` (zero rank divergence!).
/// - Otherwise reduces in canonical rank order (`r0`, `r0 vs r1`, `(r0 vs r1) vs r2`, `(r0 vs r1) vs (r2 vs r3)`),
///   breaking score ties by smallest token ID.
pub fn reduce_candidates_for_world(
    world: WorldSize,
    candidates: &[CandidateScore],
) -> Result<CandidateScore> {
    if candidates.len() != world.as_usize() {
        return Err(err(format!(
            "candidate count {} != world_size {}",
            candidates.len(),
            world.as_u8()
        )));
    }
    for &c in candidates {
        let s = f64::from_bits(c.score_bits);
        if s.is_nan() || s >= 1e300 {
            return Ok(CandidateScore::new(f64::INFINITY, 0));
        }
    }
    let better = |a: CandidateScore, b: CandidateScore| -> CandidateScore {
        let sa = f64::from_bits(a.score_bits);
        let sb = f64::from_bits(b.score_bits);
        if sb > sa || (sb == sa && (b.token as i32) < (a.token as i32)) {
            b
        } else {
            a
        }
    };
    Ok(match world {
        WorldSize::One => candidates[0],
        WorldSize::Two => better(candidates[0], candidates[1]),
        WorldSize::Three => better(better(candidates[0], candidates[1]), candidates[2]),
        WorldSize::Four => better(
            better(candidates[0], candidates[1]),
            better(candidates[2], candidates[3]),
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::run_k0_reference;
    use crate::topology::TOP_K;

    fn make_pages(base: u32, count: u32) -> [Vec<u32>; KV_SOURCES] {
        [
            (base..base + count).collect(),
            (base + count..base + 2 * count).collect(),
            (base + 2 * count..base + 3 * count).collect(),
            (base + 3 * count..base + 5 * count).collect(),
        ]
    }

    #[test]
    fn batched_multi_slot_decode_runs_concurrent_slots_in_one_pass_across_tp1_tp4() {
        for world in WorldSize::ALL {
            let mut coord = BatchedDecodeCoordinator::new(world);
            let n_slots = 4u32;
            for s in 0..n_slots {
                let st = SlotDecodeState::new(s, &[10 + s, 20 + s], make_pages(s * 20, 4), 16, Some(99)).unwrap();
                coord.admit_slot(st).unwrap();
            }
            let subs: Vec<_> = (0..n_slots)
                .map(|s| DecodeSlotSubmission {
                    slot: s,
                    drafts: vec![30 + s, 31 + s],
                    draft_confs_q16: vec![60_000, 60_000],
                })
                .collect();
            let coll = CollectiveCapabilities::for_world(world);
            let paging = PagingGraphEligibility::all_resident(world);
            let subpasses = coord.plan_batch(&subs, coll, paging).unwrap();
            // All 4 slots * 3 rows = 12 rows fit in ONE batched pass (12*6=72 <= min_layer_cap for all TP1..TP4)!
            assert_eq!(subpasses.len(), 1, "expected 1 batched pass for {world:?}");
            assert_eq!(subpasses[0].total_rows, 12);
            assert_eq!(subpasses[0].graph_gate, GraphGateOutcome::Capturable);
        }
    }

    #[test]
    fn fault_rollback_on_one_slot_never_corrupts_sibling_slots_in_same_batch() {
        let mut coord = BatchedDecodeCoordinator::new(WorldSize::Two);
        // Slot 0: normal acceptance, Slot 1: numerical fault on anchor, Slot 2: hits EOS on draft 1, Slot 3: length cap 1.
        let s0 = SlotDecodeState::new(0, &[10, 11], make_pages(0, 4), 10, Some(99)).unwrap();
        let s1 = SlotDecodeState::new(1, &[20, 21], make_pages(20, 4), 10, Some(99)).unwrap();
        let s2 = SlotDecodeState::new(2, &[30, 31], make_pages(40, 4), 10, Some(99)).unwrap();
        let s3 = SlotDecodeState::new(3, &[40, 41], make_pages(60, 4), 1, Some(99)).unwrap();
        for s in [s0, s1, s2, s3] {
            coord.admit_slot(s).unwrap();
        }
        let subs = vec![
            DecodeSlotSubmission { slot: 0, drafts: vec![12, 13], draft_confs_q16: vec![60_000, 60_000] },
            DecodeSlotSubmission { slot: 1, drafts: vec![22, 23], draft_confs_q16: vec![60_000, 60_000] },
            DecodeSlotSubmission { slot: 2, drafts: vec![32, 33], draft_confs_q16: vec![60_000, 60_000] },
            DecodeSlotSubmission { slot: 3, drafts: vec![42, 43], draft_confs_q16: vec![60_000, 60_000] },
        ];
        let coll = CollectiveCapabilities::for_world(WorldSize::Two);
        let paging = PagingGraphEligibility::new(true, false, false, 192);
        let subpasses = coord.plan_batch(&subs, coll, paging).unwrap();
        assert_eq!(subpasses.len(), 1);

        let batch_winners = vec![
            // Slot 0: accepts draft 12, rejects 13 with correction 14 -> emits [12, 14], pos 2 -> 4
            Some(12), Some(14), Some(15),
            // Slot 1: fault on draft 0 (None) after accepting 22 -> full rollback to pos 2, quarantined!
            Some(22), None, Some(24),
            // Slot 2: accepts 32, then hits EOS 99 -> emits [32, 99], pos 2 -> 4, reason=End
            Some(32), Some(99), Some(34),
            // Slot 3: max_tokens_left == 1 -> emits [42], pos 2 -> 3, reason=Length
            Some(42), Some(43), Some(44),
        ];
        coord
            .stage_verify_batch(&subpasses[0], &batch_winners, DeadRowsConfig::for_world(WorldSize::Two), 0, false)
            .unwrap();
        let outcomes = coord.cut_batch(&[0, 1, 2, 3]).unwrap();

        // Slot 0 committed cleanly.
        assert_eq!(outcomes[0].1.emitted, vec![12, 14]);
        assert_eq!(outcomes[0].1.reason, None);
        let st0 = coord.slots[0].as_ref().unwrap();
        assert_eq!((st0.position, st0.anchor_token, st0.drafter_window_len, st0.quarantined), (4, 14, 4, false));

        // Slot 1 rolled back strictly to base position 2 with zero leaked tentative state.
        assert_eq!(outcomes[1].1.emitted, Vec::<u32>::new());
        assert_eq!(outcomes[1].1.kept_rows, 0);
        assert_eq!(outcomes[1].1.reason, Some(StopReason::Fault));
        let st1 = coord.slots[1].as_ref().unwrap();
        assert_eq!((st1.position, st1.anchor_token, st1.drafter_window_len, st1.quarantined), (2, 21, 2, true));
        assert_eq!(st1.engram_tail, [21, 20, ENGRAM_PAD_TOKEN]);

        // Slot 2 stopped at EOS cleanly.
        assert_eq!(outcomes[2].1.emitted, vec![32, 99]);
        assert_eq!(outcomes[2].1.reason, Some(StopReason::End));
        assert_eq!(coord.slots[2].as_ref().unwrap().position, 4);

        // Slot 3 stopped at Length cleanly.
        assert_eq!(outcomes[3].1.emitted, vec![42]);
        assert_eq!(outcomes[3].1.reason, Some(StopReason::Length));
        assert_eq!(coord.slots[3].as_ref().unwrap().position, 3);
    }

    #[test]
    fn subpass_slicing_enforces_single_pass_capacity_and_rejects_aliased_pages() {
        let mut coord = BatchedDecodeCoordinator::new(WorldSize::One);
        // TP1 min_layer_cap=72 => max_single_pass_rows = 12.
        for s in 0..8u32 {
            coord
                .admit_slot(SlotDecodeState::new(s, &[10 + s], make_pages(s * 20, 2), 16, None).unwrap())
                .unwrap();
        }
        // Reject aliased KV page across slots!
        let bad = SlotDecodeState::new(8, &[99], make_pages(0, 2), 16, None).unwrap();
        assert!(coord.admit_slot(bad).is_err());

        // 8 slots * 3 rows = 24 rows > 12 -> cleanly sliced into 2 sub-passes of 12 rows each.
        let subs: Vec<_> = (0..8u32)
            .map(|s| DecodeSlotSubmission { slot: s, drafts: vec![1, 2], draft_confs_q16: vec![60_000, 60_000] })
            .collect();
        let subpasses = coord
            .plan_batch(
                &subs,
                CollectiveCapabilities::for_world(WorldSize::One),
                PagingGraphEligibility::all_resident(WorldSize::One),
            )
            .unwrap();
        assert_eq!(subpasses.len(), 2);
        assert!(subpasses.iter().all(|sp| sp.total_rows * TOP_K <= 72));
        let total_slots: usize = subpasses.iter().map(|sp| sp.slots.len()).sum();
        assert_eq!(total_slots, 8);
    }

    #[test]
    fn multi_slot_batched_speculative_decode_matches_k0_per_slot_end_to_end() {
        let model = |hist: &[u32]| -> Option<u32> {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &t in hist {
                h = (h ^ t as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
            Some(((h % 32) + 5) as u32)
        };
        let eos = Some(30u32);
        let prompts = [vec![5, 6, 7], vec![8, 9, 10, 11], vec![12, 13], vec![14, 15, 16, 17, 18]];
        let refs: Vec<_> = prompts.iter().map(|p| run_k0_reference(&model, p, eos, 20)).collect();

        let mut coord = BatchedDecodeCoordinator::new(WorldSize::Two);
        let mut hists = prompts.to_vec();
        let mut emitted = vec![Vec::new(); 4];
        for (i, p) in prompts.iter().enumerate() {
            coord
                .admit_slot(SlotDecodeState::new(i as u32, p, make_pages(i as u32 * 20, 4), 20, eos).unwrap())
                .unwrap();
        }
        let coll = CollectiveCapabilities::for_world(WorldSize::Two);
        let paging = PagingGraphEligibility::new(true, false, false, 192);
        let dead_cfg = DeadRowsConfig::for_world(WorldSize::Two);

        for step in 0..30u32 {
            let active: Vec<usize> = (0..4)
                .filter(|&i| coord.slots[i].as_ref().is_some_and(|s| s.finished.is_none()))
                .collect();
            if active.is_empty() {
                break;
            }
            let subs: Vec<_> = active
                .iter()
                .map(|&i| {
                    let k = ((step + i as u32) % 5) as usize;
                    let drafts: Vec<u32> = (0..k).map(|j| 5 + (step + i as u32 + j as u32 * 3) % 32).collect();
                    let confs: Vec<u32> = (0..k).map(|j| if j == 3 { 8_000 } else { 58_000 }).collect();
                    DecodeSlotSubmission { slot: i as u32, drafts, draft_confs_q16: confs }
                })
                .collect();
            let subpasses = coord.plan_batch(&subs, coll, paging).unwrap();
            for sp in subpasses {
                let mut winners = Vec::new();
                let mut ids = Vec::new();
                for sub in &sp.slots {
                    ids.push(sub.slot);
                    let mut tmp = hists[sub.slot as usize].clone();
                    winners.push(model(&tmp));
                    for &d in &sub.drafts {
                        tmp.push(d);
                        winners.push(model(&tmp));
                    }
                }
                coord.stage_verify_batch(&sp, &winners, dead_cfg, 6_554, false).unwrap();
                for (sid, out) in coord.cut_batch(&ids).unwrap() {
                    hists[sid as usize].extend_from_slice(&out.emitted);
                    emitted[sid as usize].extend_from_slice(&out.emitted);
                }
            }
        }
        for i in 0..4 {
            assert_eq!(emitted[i], refs[i].0, "slot {i} token mismatch");
            assert_eq!(coord.slots[i].as_ref().unwrap().finished, refs[i].1, "slot {i} stop reason mismatch");
        }
    }

    #[test]
    fn candidate_reduction_is_nan_and_inf_symmetric_across_all_ranks_tp1_to_tp4() {
        let c = CandidateScore::new;
        for world in WorldSize::ALL {
            let w = world.as_usize();
            // Normal finite winners and exact ties break to smallest token ID.
            let finite: Vec<_> = (0..w).map(|r| c(2.0, (r as u32 + 1) * 1000)).collect();
            assert_eq!(reduce_candidates_for_world(world, &finite).unwrap().token_if_valid(), Some(1000));

            // NaN or +Inf on ANY single rank propagates canonical fault identically regardless of position!
            for bad_rank in 0..w {
                for bad_score in [f64::NAN, f64::INFINITY, 1e300] {
                    let mut all: Vec<_> = (0..w).map(|r| c(5.0 + r as f64, r as u32 + 7)).collect();
                    all[bad_rank] = c(bad_score, 999);
                    let reduced = reduce_candidates_for_world(world, &all).unwrap();
                    assert_eq!(
                        reduced.token_if_valid(),
                        None,
                        "world={world:?} bad_rank={bad_rank} bad_score={bad_score}"
                    );
                    assert_eq!(reduced.score_bits, f64::INFINITY.to_bits());
                }
            }
            // -Inf or -1e300 (no local candidate on one rank) lets another rank's valid candidate win.
            if w > 1 {
                let mut partial = vec![c(-1e300, 1); w];
                partial[w - 1] = c(-7.5, 42);
                assert_eq!(reduce_candidates_for_world(world, &partial).unwrap().token_if_valid(), Some(42));
            }
        }
    }
}
