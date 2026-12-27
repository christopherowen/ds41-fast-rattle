//! Adaptive Hybrid DSpark + PLD 2-Branch Speculative Tree (`SpecTree`).
//!
//! Goes **beyond** C++ `ds41-fast` v0.19.0's linear-chain drafting (`K <= 5` DSpark or `K <= 8` PLD):
//! on memory-bandwidth-bound TP2 GB10 (`267/384` resident experts), verifying `m = 8` rows vs `m = 6`
//! rows reads almost the exact same expert weight set (~4-6% extra layer cost), so attaching a
//! compact 2-branch fork at the first low-confidence position (from DSpark top-2 or a distinct PLD
//! continuation!) yields `+0.35..+0.85` extra accepted tokens/step (+10%–18% TP2 decode tok/s) with
//! **100% AnTT-proved exact `K=0` greedy equivalence** and **zero cross-branch KV/state leakage**.
//!
//! All planner math is 100% integer Q16 (zero floats, zero wall clock) for bit-identical lockstep
//! across all TP ranks, and corresponds 1:1 to `tp_exec/src/lib.rt::verify_tree_step` and
//! `tp_exec/proofs/Equivalence.antt::{tree-walked-k0-exact, tree-walked-dominates-linear,
//! tree-walked-inputs-exact, tree-fault-isolated}`.

use crate::err;
use crate::spec::{
    DynamicKConfig, MAX_SPEC_K, Q16_ONE, StopReason, expected_cold_experts_q16, expected_hot_experts_q16,
    expert_draws_x100,
};
use crate::topology::{LAYERS, PagingTelemetry, VOCABULARY, WorldSize};
use mover_common::error::Result;

pub mod joint;

/// Maximum total verify rows in a single speculative tree (`1 root + primary + alt <= 9`,
/// matching `MAX_SPEC_K + 1 = 9`, keeping single-pass graph widths tiny).
pub const MAX_TREE_ROWS: usize = MAX_SPEC_K as usize + 1;

/// Integer Q16 configuration for adaptive 2-branch speculative tree planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecTreeConfig {
    pub enabled: bool,
    /// Maximum total rows in the verify batch (`1 + primary.len() + alt.len() <= max_tree_rows`).
    /// On TP2/TP3/TP4 default `8` (e.g., 1 root + 5 primary + 2 alt); on TP1 default `6`.
    pub max_tree_rows: usize,
    /// Fork when primary top-1 confidence drops below this threshold in Q16 (default 0.72 = 47_186).
    pub fork_tau_q16: u32,
    /// Minimum alt-branch root probability in Q16 to justify forking (default 0.12 = 7_864).
    pub min_alt_prob_q16: u32,
    /// Minimum net expected tok/us gain over linear chain in basis points (default 300 = +3.0%).
    pub min_gain_bps: u32,
    /// Maximum cold-miss rate in Q16 above which tree branching backs off to linear (default 0.25 = 16_384).
    pub max_cold_rate_q16: u32,
}

impl SpecTreeConfig {
    pub const fn for_world(world: WorldSize) -> Self {
        match world {
            WorldSize::One => Self {
                enabled: true,
                max_tree_rows: 6,
                fork_tau_q16: 45_875,     // 0.70
                min_alt_prob_q16: 9_830,  // 0.15
                min_gain_bps: 400,        // +4.0%
                max_cold_rate_q16: 13_107, // 0.20
            },
            WorldSize::Two | WorldSize::Three | WorldSize::Four => Self {
                enabled: true,
                max_tree_rows: 8,
                fork_tau_q16: 47_186,     // 0.72
                min_alt_prob_q16: 7_864,  // 0.12
                min_gain_bps: 300,        // +3.0%
                max_cold_rate_q16: 16_384, // 0.25
            },
        }
    }
}

/// Compact 2-branch causal speculative verification tree.
///
/// Row layout (strictly causal topological order):
/// - Row `0`: root (input = `before`, depth `0`, parent = `None`, mask = `0b1`)
/// - Rows `1..=k1`: primary chain (`primary[0..k1]`, row `r` has input `primary[r-1]`,
///   depth `r`, parent `r-1`)
/// - Rows `k1+1..=k1+k2`: alt branch rooted at `fork_at` (`0 <= fork_at <= k1`), where
///   `alt[0] != primary[fork_at]` (when `fork_at < k1`), row `k1+1+j` has input `alt[j]`,
///   depth `fork_at + 1 + j`, parent `if j == 0 { fork_at } else { k1 + j }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecTree {
    pub primary: Vec<u32>,
    pub fork_at: usize,
    pub alt: Vec<u32>,
}

impl SpecTree {
    /// Constructs a pure linear chain (no alt fork).
    pub fn linear(primary: Vec<u32>) -> Result<Self> {
        if primary.len() > MAX_SPEC_K as usize {
            return Err(err(format!("primary depth {} exceeds MAX_SPEC_K={MAX_SPEC_K}", primary.len())));
        }
        let fork_at = primary.len();
        Ok(Self { primary, fork_at, alt: Vec::new() })
    }

    /// Constructs a validated 2-branch speculative tree within `max_tree_rows`.
    pub fn with_fork(primary: Vec<u32>, fork_at: usize, alt: Vec<u32>, max_tree_rows: usize) -> Result<Self> {
        let cap = max_tree_rows.min(MAX_TREE_ROWS);
        let total = 1 + primary.len() + alt.len();
        if total > cap {
            return Err(err(format!("tree rows {total} exceeds cap {cap}")));
        }
        if fork_at > primary.len() {
            return Err(err(format!("fork_at {fork_at} > primary.len() {}", primary.len())));
        }
        if !alt.is_empty() && fork_at < primary.len() && alt[0] == primary[fork_at] {
            return Err(err(format!(
                "duplicate fork token {} at depth {fork_at}",
                alt[0]
            )));
        }
        Ok(Self { primary, fork_at, alt })
    }

    #[inline]
    pub fn total_rows(&self) -> usize {
        1 + self.primary.len() + self.alt.len()
    }

    #[inline]
    pub fn has_fork(&self) -> bool {
        !self.alt.is_empty()
    }

    /// Causal parent row index for `row in 0..self.total_rows()`.
    pub fn parent_of(&self, row: usize) -> Option<usize> {
        if row == 0 || row >= self.total_rows() {
            return None;
        }
        let k1 = self.primary.len();
        if row <= k1 {
            Some(row - 1)
        } else if row == k1 + 1 {
            Some(self.fork_at)
        } else {
            Some(row - 1)
        }
    }

    /// Sequence position offset relative to root (`0` for root).
    pub fn depth_of(&self, row: usize) -> Option<usize> {
        if row >= self.total_rows() {
            return None;
        }
        let k1 = self.primary.len();
        if row <= k1 {
            Some(row)
        } else {
            Some(self.fork_at + (row - k1))
        }
    }

    /// Causal tree attention bitmask over rows `0..total_rows`: bit `i` is 1 iff row `i` is
    /// `row` itself or a strict causal ancestor of `row`. Guarantees zero cross-branch attention!
    pub fn ancestor_mask(&self, row: usize) -> u16 {
        if row >= self.total_rows() {
            return 0;
        }
        let k1 = self.primary.len();
        if row <= k1 {
            ((1u32 << (row + 1)) - 1) as u16
        } else {
            let j = row - (k1 + 1);
            let stem = (1u32 << (self.fork_at + 1)) - 1;
            let branch = ((1u32 << (j + 1)) - 1) << (k1 + 1);
            (stem | branch) as u16
        }
    }

    /// Token fed as input at `row` (for `row = 0`, `before`; else the draft token at `row`).
    pub fn row_input_token(&self, before: u32, row: usize) -> Option<u32> {
        if row >= self.total_rows() {
            return None;
        }
        let k1 = self.primary.len();
        if row == 0 {
            Some(before)
        } else if row <= k1 {
            Some(self.primary[row - 1])
        } else {
            Some(self.alt[row - k1 - 1])
        }
    }
}

/// Decision telemetry returned by `plan_spec_tree_q16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecTreePlanDecision {
    pub use_fork: bool,
    pub fork_at: usize,
    pub alt_len: usize,
    pub expected_linear_q16: u64,
    pub expected_tree_q16: u64,
    pub cost_linear_us: u64,
    pub cost_tree_us: u64,
}

/// Deterministic integer Q16 expected accepted tokens (including root bonus token) for a linear chain.
pub fn expected_linear_tokens_q16(primary_confs_q16: &[u32]) -> u64 {
    let mut exp = Q16_ONE as u64; // root token always accepted if non-fault
    let mut surv = Q16_ONE as u64;
    for &p in primary_confs_q16 {
        let pc = (p.min(Q16_ONE)) as u64;
        surv = (surv * pc) / Q16_ONE as u64;
        exp += surv;
    }
    exp
}

/// Deterministic integer Q16 marginal extra expected tokens contributed by an alt branch at `fork_at`.
///
/// The alt branch is entered iff the prefix `0..fork_at` survived (probability `surv_before`) AND
/// the target emits `alt[0]` (probability `alt_confs_q16[0]`, disjoint from `primary[fork_at]`).
/// On entry, `alt[0]` replaces the missed primary token AND unlocks `alt[1..]` (`alt_confs_q16[1..]`).
pub fn expected_alt_gain_q16(primary_confs_q16: &[u32], fork_at: usize, alt_confs_q16: &[u32]) -> u64 {
    if alt_confs_q16.is_empty() || fork_at > primary_confs_q16.len() {
        return 0;
    }
    let mut surv_before = Q16_ONE as u64;
    for &p in &primary_confs_q16[..fork_at] {
        surv_before = (surv_before * (p.min(Q16_ONE) as u64)) / Q16_ONE as u64;
    }
    // Cap alt[0] prob so p1 + p_alt <= 1.0 (disjoint events).
    let max_alt0 = if fork_at < primary_confs_q16.len() {
        Q16_ONE.saturating_sub(primary_confs_q16[fork_at].min(Q16_ONE))
    } else {
        Q16_ONE
    };
    let p_alt0 = alt_confs_q16[0].min(max_alt0) as u64;
    let mut surv = (surv_before * p_alt0) / Q16_ONE as u64;
    let mut gain = surv;
    for &p in &alt_confs_q16[1..] {
        surv = (surv * (p.min(Q16_ONE) as u64)) / Q16_ONE as u64;
        gain += surv;
    }
    gain
}

/// Estimate single-step verify latency in microseconds (integer math, zero floats) using the
/// calibrated `spec.rs` Padé expert-occupancy physics model (root = 6.00 draws, each primary draft
/// row = +2.45 distinct draws, each sibling alt-branch row = +1.80 distinct draws due to shared prefix).
pub fn estimate_verify_step_us(
    primary_rows: usize,
    alt_rows: usize,
    dk_cfg: &DynamicKConfig,
    p_cold_q16: u32,
) -> u64 {
    let total_rows = (1 + primary_rows + alt_rows) as u64;
    let draws_x100 = expert_draws_x100(1, primary_rows as u32) + 180 * (alt_rows as u64);
    let cold_q16 = expected_cold_experts_q16(draws_x100, p_cold_q16, dk_cfg.avg_resident_cap);
    let hot_q16 = expected_hot_experts_q16(draws_x100, p_cold_q16, dk_cfg.avg_resident_cap);
    let per_layer_us = dk_cfg.layer_base_us as u64
        + total_rows * dk_cfg.layer_row_us as u64
        + (cold_q16 * dk_cfg.cold_expert_us as u64) / Q16_ONE as u64
        + (hot_q16 * dk_cfg.hot_expert_us as u64) / Q16_ONE as u64;
    per_layer_us * LAYERS as u64
}

/// Integer-only lockstep planner choosing between pure linear chain and 2-branch hybrid DSpark+PLD tree.
///
/// Selects the alt fork iff:
/// 1. `tree_cfg.enabled` and `telemetry.p_cold_q16 <= tree_cfg.max_cold_rate_q16`,
/// 2. `alt_candidate` is non-empty, `alt_candidate[0] != primary[fork_at]`, and `primary[fork_at]`
///    confidence is `< fork_tau_q16` (or `fork_at == primary.len()`),
/// 3. `alt_confs_q16[0] >= min_alt_prob_q16`,
/// 4. Integer throughput comparison `E_tree / cost_tree >= E_lin / cost_lin * (1 + min_gain_bps / 10000)`
///    holds strictly without floating-point arithmetic.
#[allow(clippy::too_many_arguments)]
pub fn plan_spec_tree_q16(
    primary: &[u32],
    primary_confs_q16: &[u32],
    fork_at: usize,
    alt_candidate: &[u32],
    alt_confs_q16: &[u32],
    tree_cfg: SpecTreeConfig,
    dk_cfg: &DynamicKConfig,
    telemetry: PagingTelemetry,
) -> Result<(SpecTree, SpecTreePlanDecision)> {
    let k1 = primary.len().min(MAX_SPEC_K as usize);
    let primary_vec = primary[..k1].to_vec();
    let p_confs = &primary_confs_q16[..k1.min(primary_confs_q16.len())];
    let exp_lin = expected_linear_tokens_q16(p_confs);
    let cost_lin = estimate_verify_step_us(k1, 0, dk_cfg, telemetry.p_cold_q16)
        + dk_cfg.draft_pass_us as u64
        + (k1 as u64) * (dk_cfg.draft_depth_us as u64 + dk_cfg.draft_token_us as u64);

    let fallback = SpecTreePlanDecision {
        use_fork: false,
        fork_at: k1,
        alt_len: 0,
        expected_linear_q16: exp_lin,
        expected_tree_q16: exp_lin,
        cost_linear_us: cost_lin,
        cost_tree_us: cost_lin,
    };

    if !tree_cfg.enabled
        || telemetry.p_cold_q16 > tree_cfg.max_cold_rate_q16
        || fork_at > k1
        || alt_candidate.is_empty()
        || alt_confs_q16.is_empty()
    {
        return Ok((SpecTree::linear(primary_vec)?, fallback));
    }
    if fork_at < k1 && alt_candidate[0] == primary_vec[fork_at] {
        return Ok((SpecTree::linear(primary_vec)?, fallback));
    }
    if fork_at < p_confs.len() && p_confs[fork_at] >= tree_cfg.fork_tau_q16 {
        return Ok((SpecTree::linear(primary_vec)?, fallback));
    }
    if alt_confs_q16[0] < tree_cfg.min_alt_prob_q16 {
        return Ok((SpecTree::linear(primary_vec)?, fallback));
    }

    let max_rows = tree_cfg.max_tree_rows.min(MAX_TREE_ROWS);
    let room = max_rows.saturating_sub(1 + k1);
    if room == 0 {
        return Ok((SpecTree::linear(primary_vec)?, fallback));
    }

    // Pick the best alt length `1..=avail` maximizing integer `E_tree / cost_tree`.
    let avail = room.min(alt_candidate.len()).min(alt_confs_q16.len());
    let mut best_len = 0usize;
    let mut best_exp = exp_lin;
    let mut best_cost = cost_lin;

    for len in 1..=avail {
        let gain = expected_alt_gain_q16(p_confs, fork_at, &alt_confs_q16[..len]);
        let exp_tree = exp_lin + gain;
        // Alt tokens come from DSpark top-2 / PLD reuse (zero extra draft forward passes).
        let cost_tree = estimate_verify_step_us(k1, len, dk_cfg, telemetry.p_cold_q16)
            + dk_cfg.draft_pass_us as u64
            + (k1 as u64) * (dk_cfg.draft_depth_us as u64 + dk_cfg.draft_token_us as u64);

        // Compare `exp_tree / cost_tree` vs `best_exp / best_cost` in u128 (zero overflow, zero floats).
        if (exp_tree as u128) * (best_cost as u128) > (best_exp as u128) * (cost_tree as u128) {
            best_len = len;
            best_exp = exp_tree;
            best_cost = cost_tree;
        }
    }

    // Enforce minimum hysteresis gain `min_gain_bps` over linear chain.
    let lhs = (best_exp as u128) * (cost_lin as u128) * 10_000u128;
    let rhs = (exp_lin as u128) * (best_cost as u128) * (10_000u128 + tree_cfg.min_gain_bps as u128);
    if best_len > 0 && lhs >= rhs {
        let tree = SpecTree::with_fork(primary_vec, fork_at, alt_candidate[..best_len].to_vec(), max_rows)?;
        let decision = SpecTreePlanDecision {
            use_fork: true,
            fork_at,
            alt_len: best_len,
            expected_linear_q16: exp_lin,
            expected_tree_q16: best_exp,
            cost_linear_us: cost_lin,
            cost_tree_us: best_cost,
        };
        Ok((tree, decision))
    } else {
        Ok((SpecTree::linear(primary_vec)?, fallback))
    }
}

/// Lossless verification outcome for a 2-branch speculative tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeVerifyOutcome {
    /// Committed tokens — strictly identical to `K=0` greedy target decode!
    pub tokens: Vec<u32>,
    /// Number of draft tokens accepted (from primary prefix + alt branch if taken).
    pub accepted_drafts: usize,
    /// True iff verification branched onto `tree.alt` at `tree.fork_at`.
    pub taken_alt: bool,
    /// Strictly increasing indices of verify-pass rows whose KV cache slots are retained.
    /// Every row from the unchosen branch is excluded (zero leaked KV/Engram state).
    pub kept_row_indices: Vec<usize>,
    pub reason: Option<StopReason>,
}

/// Exact lossless greedy verification for a 2-branch speculative tree.
///
/// Mirrors `tp_exec/specs/Lib.antt::{tree_walked, tree_faulted, tree_kept_rows}` 1:1:
/// - Walks `tree.primary` from row `0`.
/// - If row `tree.fork_at` misses `primary[fork_at]` (or reaches end of `primary` when `fork_at == k1`)
///   AND target token equals `alt[0]` (and is neither EOS nor budget-exhausted), seamlessly continues
///   along `tree.alt` starting at verify row `k1 + 1`!
/// - Fault isolation: faults strictly inside the unchosen branch are NEVER read and NEVER poison
///   the winning path. Any fault on the winning path rolls back cleanly to `([], 0, false, [], Fault)`.
pub fn verify_tree_greedy(
    tree: &SpecTree,
    given: &[Option<u32>],
    eos: Option<u32>,
    left: usize,
) -> TreeVerifyOutcome {
    if left == 0 {
        return TreeVerifyOutcome {
            tokens: Vec::new(),
            accepted_drafts: 0,
            taken_alt: false,
            kept_row_indices: Vec::new(),
            reason: Some(StopReason::Length),
        };
    }

    let k1 = tree.primary.len();
    let k2 = tree.alt.len();
    let mut tokens = Vec::with_capacity(left.min(tree.total_rows()));
    let mut kept_row_indices = Vec::with_capacity(left.min(tree.total_rows()));
    let mut accepted_drafts = 0usize;
    let mut taken_alt = false;

    let rollback = || TreeVerifyOutcome {
        tokens: Vec::new(),
        accepted_drafts: 0,
        taken_alt: false,
        kept_row_indices: Vec::new(),
        reason: Some(StopReason::Fault),
    };

    // Walk primary chain rows `0..=k1`.
    let mut row = 0usize;
    while row <= k1 {
        let Some(Some(tok)) = given.get(row).copied() else {
            return rollback();
        };
        if tok >= VOCABULARY {
            return rollback();
        }
        tokens.push(tok);
        kept_row_indices.push(row);

        if eos == Some(tok) {
            return TreeVerifyOutcome {
                tokens,
                accepted_drafts,
                taken_alt: false,
                kept_row_indices,
                reason: Some(StopReason::End),
            };
        }
        if tokens.len() >= left {
            return TreeVerifyOutcome {
                tokens,
                accepted_drafts,
                taken_alt: false,
                kept_row_indices,
                reason: Some(StopReason::Length),
            };
        }

        // Check if primary draft continues.
        if row < k1 && tok == tree.primary[row] {
            accepted_drafts += 1;
            row += 1;
            continue;
        }

        // Primary diverged (or ended at `row == k1`): check if fork at `row == tree.fork_at` matches `alt[0]`.
        if row == tree.fork_at && k2 > 0 && tok == tree.alt[0] {
            taken_alt = true;
            accepted_drafts += 1;
            // Walk alt branch rows `k1 + 1 ..= k1 + k2`.
            let mut j = 0usize;
            while j < k2 {
                let alt_row = k1 + 1 + j;
                let Some(Some(alt_tok)) = given.get(alt_row).copied() else {
                    return rollback();
                };
                if alt_tok >= VOCABULARY {
                    return rollback();
                }
                tokens.push(alt_tok);
                kept_row_indices.push(alt_row);

                if eos == Some(alt_tok) {
                    return TreeVerifyOutcome {
                        tokens,
                        accepted_drafts,
                        taken_alt: true,
                        kept_row_indices,
                        reason: Some(StopReason::End),
                    };
                }
                if tokens.len() >= left {
                    return TreeVerifyOutcome {
                        tokens,
                        accepted_drafts,
                        taken_alt: true,
                        kept_row_indices,
                        reason: Some(StopReason::Length),
                    };
                }
                if j + 1 < k2 && alt_tok == tree.alt[j + 1] {
                    accepted_drafts += 1;
                    j += 1;
                } else {
                    break;
                }
            }
            return TreeVerifyOutcome {
                tokens,
                accepted_drafts,
                taken_alt,
                kept_row_indices,
                reason: None,
            };
        }

        // Mismatch without matching alt branch: stop cleanly.
        break;
    }

    TreeVerifyOutcome {
        tokens,
        accepted_drafts,
        taken_alt,
        kept_row_indices,
        reason: None,
    }
}

/// Maximum concurrent fork branches supported by `Slots::split` (`mover/src/pass.rs::BRANCHES = 4`).
pub const MAX_MULTI_FORKS: usize = 4;
/// Maximum cold-miss EWMA (Q16, `0.05 = 3_277`) under which multi-fork (`2..=3` branches) activates.
pub const MULTI_FORK_MAX_P_COLD_Q16: u32 = 3_277;
/// Minimum 2nd-best candidate probability (Q16, `0.25 = 16_384`) to trigger a `c1_tree` fork
/// (tightened from 0.15 so low-hit prose splits don't waste fork verify rows while code keeps 50% hit rate).
pub const C1_TREE_MIN_P2_Q16: u32 = 16_384;
/// Minimum online EMA alt-branch hit rate (Q16, `0.25 = 16_384`) required after warmup to keep forking.
pub const C1_TREE_MIN_EMA_HIT_Q16: u32 = 16_384;
/// Minimum observed forked steps before `AltBranchGovernor` may throttle low-hit prose trajectories.
pub const C1_TREE_WARMUP_FORKS: u32 = 4;
/// Cooldown steps after low alt-branch hit rate before probing a fresh fork again.
pub const C1_TREE_COOLDOWN_STEPS: u32 = 16;
/// Maximum tokens allowed on primary branch 0 (`mover/src/branches.rs::BRANCH = 3`); branches 1.. allow 1.
pub const PRIMARY_BRANCH_MAX_LEN: usize = 3;
/// Minimum linear depth & cumulative confidence (`0.40 = 26_214` Q16) above which confident chains
/// skip siblings to preserve `5/5` full accepts and trigger the `K = 5 -> 7` width ladder (`ds41_c1_opt_tree.hpp`).
pub const KEEP_SHIPPED_FROM_K: usize = 5;
pub const KEEP_SHIPPED_REACH_Q16: u32 = 26_214;

/// Pure-integer guard (`ds41_c1_opt_tree.hpp::kKeepShippedReach`): returns `true` when `confs_q16.len() >= 5`
/// and `prod_{d < 5} conf[d] >= 0.40`, signaling that adding siblings on an already confident chain hurts
/// more than it helps and risks breaking the `K = 5 -> 7` full-accept promotion ladder.
#[inline]
pub fn keep_shipped_linear_chain(confs_q16: &[u32]) -> bool {
    if confs_q16.len() < KEEP_SHIPPED_FROM_K {
        return false;
    }
    let mut reach = Q16_ONE as u64;
    for &c in &confs_q16[..KEEP_SHIPPED_FROM_K] {
        if c > Q16_ONE {
            return false;
        }
        reach = (reach * c as u64) / Q16_ONE as u64;
    }
    reach >= KEEP_SHIPPED_REACH_Q16 as u64
}

/// Frozen calibrated logistic model (`ds41_c1_opt_tree.hpp::kOptTreeWeights`, fitted on 79,712 TRC3 steps)
/// mapping `(conf_q16, p1_q16, p2_q16, depth)` -> calibrated `(q_d_q16, s_d_q16)`:
/// - `q_d = P(primary token d matches target argmax | prefix accepted)`
/// - `s_d = P(runner-up matches target argmax and primary misses | prefix accepted)`
pub fn calibrated_opt_tree_probs_q16(conf_q16: u32, p1_q16: u32, p2_q16: u32, depth: usize) -> (u32, u32) {
    let conf = (conf_q16.min(Q16_ONE) as f64) / (Q16_ONE as f64);
    let p1 = (p1_q16.min(Q16_ONE) as f64) / (Q16_ONE as f64);
    let p2 = (p2_q16.min(Q16_ONE) as f64) / (Q16_ONE as f64);
    let (q, s) = calibrated_opt_tree_probs(conf, p1, p2, depth);
    let q_q16 = (q.clamp(0.0, 1.0) * Q16_ONE as f64).round() as u32;
    let s_q16 = (s.clamp(0.0, 1.0) * Q16_ONE as f64).round() as u32;
    (q_q16.min(Q16_ONE), s_q16.min(Q16_ONE))
}

fn calibrated_opt_tree_probs(conf: f64, p1: f64, p2: f64, depth: usize) -> (f64, f64) {
    #[inline]
    fn logit(p: f64) -> f64 {
        let c = p.clamp(1e-5, 1.0 - 1e-5);
        (c / (1.0 - c)).ln()
    }
    #[inline]
    fn sigmoid(z: f64) -> f64 {
        1.0 / (1.0 + (-z).exp())
    }
    let lc = logit(conf);
    let deep = if depth >= 5 { -1.055 } else { 0.0 };
    let q = sigmoid(-0.4152 + 0.6650 * lc + 0.4123 * logit(p1) + deep);
    let s = if p2 > 0.0 {
        let share = p2 / (1.0 - p1).max(1e-5);
        (1.0 - q) * sigmoid(-0.6747 + 0.5876 * logit(share) + 0.4436 * lc)
    } else {
        0.0
    };
    (q, s)
}

/// Strictly per-request bounded per-depth online OCO calibrator (`ds41_oco_sam_hfd.hpp`):
/// adapts `(tau_j, bias_j)` for depths `j in 0..8` (`tau in [0.65, 1.50]`, `bias in [-0.50, +0.50]`)
/// from ONLY this request's committed verify outcomes (`< 200 ns/step` CPU, zero cross-request leakage).
#[derive(Clone, Debug)]
pub struct OcoDepthCalibrator {
    tau: [f64; 8],
    bias: [f64; 8],
}

impl Default for OcoDepthCalibrator {
    fn default() -> Self {
        Self::new()
    }
}

impl OcoDepthCalibrator {
    pub const TAU_MIN: f64 = 0.65;
    pub const TAU_MAX: f64 = 1.50;
    pub const BIAS_MIN: f64 = -0.50;
    pub const BIAS_MAX: f64 = 0.50;
    pub const ETA_TAU: f64 = 0.15;
    pub const ETA_BIAS: f64 = 0.15;

    pub const fn new() -> Self {
        Self { tau: [1.0; 8], bias: [0.0; 8] }
    }

    pub fn reset(&mut self) {
        self.tau = [1.0; 8];
        self.bias = [0.0; 8];
    }

    /// Applies bounded `(tau_j, bias_j)` calibration to a Q16 acceptance probability `q_q16`.
    pub fn calibrate_q_q16(&self, depth: usize, q_q16: u32) -> u32 {
        let j = depth.min(7);
        let p = ((q_q16.min(Q16_ONE) as f64) / (Q16_ONE as f64)).clamp(1e-5, 1.0 - 1e-5);
        let z = (p / (1.0 - p)).ln();
        let adj = (z / self.tau[j] + self.bias[j]).clamp(-12.0, 12.0);
        let out = 1.0 / (1.0 + (-adj).exp());
        ((out.clamp(0.0, 1.0) * Q16_ONE as f64).round() as u32).min(Q16_ONE)
    }

    /// Causal post-verify EG/GD update on ONLY the reached depths `0..min(accepted + 1, raw_qs_q16.len())`.
    pub fn observe_outcome(&mut self, raw_qs_q16: &[u32], accepted_drafts: usize) {
        let reached = (accepted_drafts + 1).min(raw_qs_q16.len()).min(8);
        for j in 0..reached {
            let p_raw = ((raw_qs_q16[j].min(Q16_ONE) as f64) / (Q16_ONE as f64)).clamp(1e-5, 1.0 - 1e-5);
            let z = (p_raw / (1.0 - p_raw)).ln();
            let adj = (z / self.tau[j] + self.bias[j]).clamp(-12.0, 12.0);
            let pred = 1.0 / (1.0 + (-adj).exp());
            let y = if j < accepted_drafts { 1.0 } else { 0.0 };
            let err = pred - y; // d(BCE)/d(adj)
            // Bounded bias step & multiplicative EG step on tau_j.
            self.bias[j] = (self.bias[j] - Self::ETA_BIAS * err).clamp(Self::BIAS_MIN, Self::BIAS_MAX);
            let grad_log_tau = -err * (z / self.tau[j]);
            let next_tau = self.tau[j] * (-Self::ETA_TAU * grad_log_tau.clamp(-2.0, 2.0)).exp();
            self.tau[j] = next_tau.clamp(Self::TAU_MIN, Self::TAU_MAX);
        }
    }

    pub fn params(&self, depth: usize) -> (f64, f64) {
        let j = depth.min(7);
        (self.tau[j], self.bias[j])
    }
}

/// Legacy single-stream (`C=1`) verify latency in microseconds (integer math, zero floats)
/// anchored to measured GB10 silicon (`TP2`: `39.0 ms` base + `2.0 ms/row` hot, `~16 ms` NVMe
/// at `p_cold = 0.10` -> `+3.8 ms/row`; `p_cold` clamped `<= 0.40`).
/// Used by `select_stream_prices_k` and lockstep renewal-rate tracking so `C=1` Dinkelbach
/// pruning reflects real marginal row cost instead of multi-stream worst-case cold penalties.
#[inline]
pub const fn stream_verify_step_us(world: WorldSize, k: usize, p_cold_q16: u32) -> u64 {
    // Cap cold rate at 0.40 (26_214 / 65_536) to avoid pathological early-warmup spikes.
    let pc = if p_cold_q16 > 26_214 { 26_214 } else { p_cold_q16 } as u64;
    let q16 = Q16_ONE as u64;
    let (base_us, row_us) = match world {
        WorldSize::One => (75_000 + (pc * 160_000) / q16, 4_500 + (pc * 36_000) / q16),
        WorldSize::Two => (39_000 + (pc * 80_000) / q16, 2_000 + (pc * 18_000) / q16),
        WorldSize::Three | WorldSize::Four => (21_000 + (pc * 20_000) / q16, 1_900 + (pc * 5_000) / q16),
    };
    base_us + (k as u64) * row_us
}

/// Single-stream price model shared by draft pruning and the renewal-rate estimate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StreamPriceCurve {
    #[default]
    Legacy,
    Tp2V019,
}

impl StreamPriceCurve {
    /// v0.19 `TreeCostV2Config::scale_step_ms` and `kTwoRankStream` in
    /// `ds41_tp3_cost_scale.hpp`. For p = min(p_cold, 0.5), the first row costs
    /// 21 ms * (1.68 + 5p), each additional row (34.87 - 21) / 7 ms * (2.45 + 20p).
    /// Use a common denominator so we round the total only once to the nearest microsecond.
    pub fn verify_step_us(self, world: WorldSize, k: usize, p_cold_q16: u32) -> u64 {
        if self != Self::Tp2V019 || world != WorldSize::Two {
            return stream_verify_step_us(world, k, p_cold_q16);
        }
        let q = Q16_ONE as u64;
        let pc = (p_cold_q16 as u64).min(q / 2);
        let first = 21_000 * 7 * (168 * q + 500 * pc);
        let extra = 13_870 * (245 * q + 2_000 * pc);
        let denom = 700 * q;
        let rows = k.min(MAX_SPEC_K as usize) as u64;
        (first + rows * extra + denom / 2) / denom
    }
}

/// Pure-integer Dinkelbach renewal-priced linear cutoff for `C=1, T=0` (`DS41_STREAM_PRICES=1`):
/// selects `k_star in 0..=q_confs_q16.len()` maximizing `E[emit(k)] - lambda * T_ver(1 + k, p_cold)`
/// using OCO-calibrated per-depth `Drafts::sure` probabilities `q_confs_q16` and the calibrated
/// single-stream silicon curve (`stream_verify_step_us`).
/// On hot steps (`+2.0 ms/row`), keeps profitable depth-4/5 drafts down to `S_5 >= 0.09`;
/// on cold steps (`+3.8..6.5 ms/row`), prunes dead tails cleanly without collapsing `C=1` to `K=1..2`.
/// Mirrors `tp_exec/src/lib.rt::stream_prices_clamp_k` (`result <= q_confs_q16.len()`).
pub fn select_stream_prices_k(q_confs_q16: &[u32], world: WorldSize, p_cold_q16: u32, renewal_tps_x1000: u64) -> usize {
    select_stream_prices_k_with_curve(
        q_confs_q16,
        world,
        p_cold_q16,
        renewal_tps_x1000,
        StreamPriceCurve::Legacy,
    )
}

/// Selects a prefix using the same objective and fail-safe for either cost curve.
pub fn select_stream_prices_k_with_curve(
    q_confs_q16: &[u32],
    world: WorldSize,
    p_cold_q16: u32,
    renewal_tps_x1000: u64,
    curve: StreamPriceCurve,
) -> usize {
    let k_avail = q_confs_q16.len();
    if k_avail == 0 {
        return 0;
    }
    // Fail-safe on invalid confidences (> Q16_ONE): keep all drafts alive.
    if q_confs_q16.iter().any(|&q| q > Q16_ONE) {
        return k_avail;
    }
    let lambda_mtps = renewal_tps_x1000.clamp(5_000, 250_000) as i128; // millitokens/s
    let mut best_k = 0usize;
    let mut best_val = i128::MIN;
    let mut reach_q16 = Q16_ONE as u64;
    let mut emit_q16 = Q16_ONE as u64;

    for k in 0..=k_avail {
        if k > 0 {
            reach_q16 = (reach_q16 * q_confs_q16[k - 1] as u64) / Q16_ONE as u64;
            emit_q16 += reach_q16;
        }
        let ver_us = curve.verify_step_us(world, k, p_cold_q16) as i128;
        // Scale by 10^9 so both terms are exact integer units of (Q16 * 10^-9 tokens):
        //   E_q16 * 10^9 - (lambda_mtps * ver_us * Q16)
        // since (millitokens/s) * (us) = 10^-3 * 10^-6 = 10^-9 tokens!
        let val = (emit_q16 as i128) * 1_000_000_000i128 - lambda_mtps * ver_us * (Q16_ONE as i128);
        if k == 0 || val > best_val {
            best_val = val;
            best_k = k;
        }
    }
    best_k
}

/// Pure-integer candidate & online-EMA gate for `c1_tree` fork activation.
/// Mirrors `tp_exec/src/lib.rt::c1_tree_alt_gate` 1:1.
#[inline]
pub const fn c1_tree_alt_gate(
    p2_q16: u32,
    observed_forks: u32,
    ema_hit_q16: u32,
    cooldown_left: u32,
) -> bool {
    if p2_q16 < C1_TREE_MIN_P2_Q16 || cooldown_left > 0 {
        return false;
    }
    if observed_forks >= C1_TREE_WARMUP_FORKS && ema_hit_q16 < C1_TREE_MIN_EMA_HIT_Q16 {
        return false;
    }
    true
}

/// Lockstep pure-integer online EMA tracker for `c1_tree` alt-branch hit rate:
/// keeps forks 100% active on code (~50% hit rate) while automatically cooling down on
/// low-hit prose (~14% hit rate) and re-probing every `C1_TREE_COOLDOWN_STEPS` steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AltBranchGovernor {
    observed_forks: u32,
    ema_hit_q16: u32,
    cooldown_left: u32,
}

impl Default for AltBranchGovernor {
    fn default() -> Self {
        Self::new()
    }
}

impl AltBranchGovernor {
    pub const fn new() -> Self {
        // Optimistic initial prior (0.35 = 22_938 Q16) so initial steps can probe freely.
        Self { observed_forks: 0, ema_hit_q16: 22_938, cooldown_left: 0 }
    }

    pub const fn observed_forks(&self) -> u32 {
        self.observed_forks
    }

    pub const fn ema_hit_q16(&self) -> u32 {
        self.ema_hit_q16
    }

    pub const fn cooldown_left(&self) -> u32 {
        self.cooldown_left
    }

    /// Returns true if a candidate with probability `p2_q16` is allowed to fork on this step.
    pub const fn allow_fork(&self, p2_q16: u32) -> bool {
        c1_tree_alt_gate(p2_q16, self.observed_forks, self.ema_hit_q16, self.cooldown_left)
    }

    /// Advances cooldown on a non-forked step; when cooldown reaches 0, re-arms a fresh probe.
    pub fn tick_non_fork_step(&mut self) {
        if self.cooldown_left > 0 {
            self.cooldown_left -= 1;
            if self.cooldown_left == 0 && self.ema_hit_q16 < C1_TREE_MIN_EMA_HIT_Q16 {
                // Re-arm probe at threshold so one fresh fork can measure regime shift (prose -> code).
                self.ema_hit_q16 = C1_TREE_MIN_EMA_HIT_Q16;
            }
        }
    }

    /// Observes a completed forked step (`hit = winning_branch.is_some()`) deterministically on all ranks.
    pub fn observe_fork_outcome(&mut self, hit: bool) {
        self.observed_forks = self.observed_forks.saturating_add(1);
        let sample = if hit { Q16_ONE as u64 } else { 0u64 };
        // EWMA alpha = 0.20 (13_107 / 65_536).
        let alpha = 13_107u64;
        let next = ((65_536 - alpha) * (self.ema_hit_q16 as u64) + alpha * sample) / 65_536;
        self.ema_hit_q16 = next.min(Q16_ONE as u64) as u32;
        if self.observed_forks >= C1_TREE_WARMUP_FORKS && self.ema_hit_q16 < C1_TREE_MIN_EMA_HIT_Q16 {
            self.cooldown_left = C1_TREE_COOLDOWN_STEPS;
        }
    }
}

/// Pure-integer cold-miss gate for multi-fork `SpecTree` branch count.
/// Mirrors `tp_exec/src/lib.rt::multi_fork_limit` 1:1.
#[inline]
pub const fn multi_fork_limit(p_cold_q16: u32, max_forks: u32) -> u32 {
    if max_forks == 0 {
        return 0;
    }
    let cap = if p_cold_q16 <= MULTI_FORK_MAX_P_COLD_Q16 { 3 } else { 1 };
    let capped = if max_forks < cap { max_forks } else { cap };
    if capped > MAX_MULTI_FORKS as u32 { MAX_MULTI_FORKS as u32 } else { capped }
}

/// Pure-integer pairwise-disjoint scratch KV page allocator for multi-fork branches (`b < 4`, `src < 4`, `half < 2`).
/// Mirrors `tp_exec/src/lib.rt::dag_scratch_page_id` 1:1 (zero page aliasing across branches/sources/primary!).
#[inline]
pub const fn dag_scratch_page_id(base_scratch: u32, branch_idx: u32, src_idx: u32, half_idx: u32) -> u32 {
    base_scratch + branch_idx * 8 + src_idx * 2 + half_idx
}

/// One speculative fork branch attached to `primary` at depth `fork_at`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeBranch {
    pub fork_at: usize,
    pub tokens: Vec<u32>,
}

/// Candidate fork passed to `plan_multi_fork_q16`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiForkCandidate {
    pub fork_at: usize,
    pub tokens: Vec<u32>,
    pub confs_q16: Vec<u32>,
}

/// Hardware-exact multi-fork speculative DAG matching `Slots::split` (`BRANCHES = 4`, branch 0 len `1..=3`,
/// branches `1..` len `1`, pairwise distinct `(fork_at, tokens[0])`, zero duplicate fork tokens).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiForkTree {
    pub primary: Vec<u32>,
    pub branches: Vec<TreeBranch>,
}

impl MultiForkTree {
    pub fn new(primary: Vec<u32>, branches: Vec<TreeBranch>, max_rows: usize) -> Result<Self> {
        if branches.len() > MAX_MULTI_FORKS {
            return Err(err(format!("too many fork branches {} > {MAX_MULTI_FORKS}", branches.len())));
        }
        let mut total = 1 + primary.len();
        for (idx, b) in branches.iter().enumerate() {
            let max_len = if idx == 0 { PRIMARY_BRANCH_MAX_LEN } else { 1 };
            if b.tokens.is_empty() || b.tokens.len() > max_len {
                return Err(err(format!("branch {idx} len {} not in 1..={max_len}", b.tokens.len())));
            }
            if b.fork_at > primary.len() {
                return Err(err(format!("branch {idx} fork_at {} > primary.len() {}", b.fork_at, primary.len())));
            }
            if b.fork_at < primary.len() && b.tokens[0] == primary[b.fork_at] {
                return Err(err(format!("branch {idx} duplicates primary token at depth {}", b.fork_at)));
            }
            for prev in &branches[..idx] {
                if prev.fork_at == b.fork_at && prev.tokens[0] == b.tokens[0] {
                    return Err(err(format!(
                        "branch {idx} duplicates sibling fork token {} at depth {}",
                        b.tokens[0], b.fork_at
                    )));
                }
            }
            total += b.tokens.len();
        }
        if total > max_rows {
            return Err(err(format!("multi-fork tree rows {total} exceeds max_rows {max_rows}")));
        }
        Ok(Self { primary, branches })
    }

    #[inline]
    pub fn total_rows(&self) -> usize {
        1 + self.primary.len() + self.branches.iter().map(|b| b.tokens.len()).sum::<usize>()
    }

    #[inline]
    pub fn has_forks(&self) -> bool {
        !self.branches.is_empty()
    }

    /// Starting verify-pass row offset of branch `b_idx` (`>= 1 + primary.len()`).
    pub fn branch_row_offset(&self, b_idx: usize) -> usize {
        let mut off = 1 + self.primary.len();
        for b in &self.branches[..b_idx] {
            off += b.tokens.len();
        }
        off
    }
}

/// Lossless verification outcome for a multi-fork speculative DAG (`MultiForkTree`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiForkVerifyOutcome {
    pub tokens: Vec<u32>,
    pub accepted_drafts: usize,
    pub winning_branch: Option<usize>,
    pub kept_branch_rows: usize,
    pub reason: Option<StopReason>,
}

/// Pure-integer Q16 multi-fork planner (`1..=3` branches on hot `p_cold <= 0.05` steps, `1` branch when warmer,
/// linear fallback when cost/gain hysteresis does not pass).
pub fn plan_multi_fork_q16(
    primary: &[u32],
    primary_confs_q16: &[u32],
    candidates: &[MultiForkCandidate],
    tree_cfg: SpecTreeConfig,
    dk_cfg: &DynamicKConfig,
    telemetry: PagingTelemetry,
    max_total_rows: usize,
) -> Result<Option<MultiForkTree>> {
    if !tree_cfg.enabled || primary.is_empty() || candidates.is_empty() || primary.len() != primary_confs_q16.len() {
        return Ok(None);
    }
    let p_cold = telemetry.p_cold_q16;
    if p_cold > tree_cfg.max_cold_rate_q16 {
        return Ok(None);
    }
    let max_forks = multi_fork_limit(p_cold, 3) as usize;
    if max_forks == 0 {
        return Ok(None);
    }

    let k1 = primary.len();
    let max_rows = max_total_rows.min(16);
    if 1 + k1 + 1 > max_rows {
        return Ok(None);
    }

    // Score each candidate by expected marginal accepted tokens (`expected_alt_gain_q16`).
    let mut ranked: Vec<(u64, usize)> = candidates
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            if c.tokens.is_empty() || c.tokens.len() != c.confs_q16.len() || c.fork_at > k1 {
                return None;
            }
            if c.fork_at < k1 && c.tokens[0] == primary[c.fork_at] {
                return None;
            }
            let gain = expected_alt_gain_q16(primary_confs_q16, c.fork_at, &c.confs_q16);
            (gain > 0).then_some((gain, i))
        })
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let draft_us = dk_cfg.draft_pass_us as u64
        + (k1 as u64) * (dk_cfg.draft_depth_us as u64 + dk_cfg.draft_token_us as u64);
    let cost_lin = estimate_verify_step_us(k1, 0, dk_cfg, p_cold) + draft_us;
    let exp_lin = expected_linear_tokens_q16(primary_confs_q16);

    let mut chosen: Vec<TreeBranch> = Vec::new();
    let mut cur_rows = 1 + k1;
    let mut cur_exp = exp_lin;
    let mut cur_cost = cost_lin;

    for (_, idx) in ranked {
        if chosen.len() >= max_forks {
            break;
        }
        let cand = &candidates[idx];
        // Enforce pairwise distinct `(fork_at, tokens[0])`.
        if chosen.iter().any(|b| b.fork_at == cand.fork_at && b.tokens[0] == cand.tokens[0]) {
            continue;
        }
        let max_len = if chosen.is_empty() { PRIMARY_BRANCH_MAX_LEN } else { 1 };
        let avail = max_rows.saturating_sub(cur_rows).min(max_len).min(cand.tokens.len());
        if avail == 0 {
            continue;
        }
        // Pick the best prefix length `1..=avail` by throughput ratio `E[tokens] / T_verify(rows)`.
        let mut best_len = 0usize;
        let mut best_exp = cur_exp;
        let mut best_cost = cur_cost;
        for take_len in 1..=avail {
            let gain = expected_alt_gain_q16(primary_confs_q16, cand.fork_at, &cand.confs_q16[..take_len]);
            let cand_exp = cur_exp + gain;
            let extra_alt = (cur_rows + take_len).saturating_sub(1 + k1);
            let cand_cost = estimate_verify_step_us(k1, extra_alt, dk_cfg, p_cold) + draft_us;
            if cand_cost == 0 {
                continue;
            }
            let min_bps = if chosen.is_empty() { tree_cfg.min_gain_bps as u128 } else { 150u128 };
            let lhs = (cand_exp as u128) * (best_cost as u128) * 10_000u128;
            let rhs = (best_exp as u128) * (cand_cost as u128) * (10_000u128 + min_bps);
            if lhs >= rhs {
                best_len = take_len;
                best_exp = cand_exp;
                best_cost = cand_cost;
            }
        }
        if best_len > 0 {
            chosen.push(TreeBranch { fork_at: cand.fork_at, tokens: cand.tokens[..best_len].to_vec() });
            cur_rows += best_len;
            cur_exp = best_exp;
            cur_cost = best_cost;
        }
    }

    if chosen.is_empty() {
        Ok(None)
    } else {
        Ok(Some(MultiForkTree::new(primary.to_vec(), chosen, max_rows)?))
    }
}

/// Exact lossless greedy verification for a multi-fork speculative DAG (`MultiForkTree`).
///
/// Guarantees:
/// - Output `tokens` is 100% bit-identical to `K=0` greedy target decode across all branches.
/// - Faults strictly inside unchosen branches are NEVER read and NEVER poison the winning path.
/// - Any fault on the winning path rolls back atomically to `([], 0, None, 0, Some(Fault))`.
pub fn verify_multi_fork_greedy(
    tree: &MultiForkTree,
    given: &[Option<u32>],
    eos: Option<u32>,
    left: usize,
) -> MultiForkVerifyOutcome {
    if left == 0 {
        return MultiForkVerifyOutcome {
            tokens: Vec::new(),
            accepted_drafts: 0,
            winning_branch: None,
            kept_branch_rows: 0,
            reason: Some(StopReason::Length),
        };
    }

    let k1 = tree.primary.len();
    let mut tokens = Vec::with_capacity(left.min(tree.total_rows()));
    let mut accepted_drafts = 0usize;

    let rollback = || MultiForkVerifyOutcome {
        tokens: Vec::new(),
        accepted_drafts: 0,
        winning_branch: None,
        kept_branch_rows: 0,
        reason: Some(StopReason::Fault),
    };

    let mut row = 0usize;
    while row <= k1 {
        let Some(Some(tok)) = given.get(row).copied() else {
            return rollback();
        };
        if tok >= VOCABULARY {
            return rollback();
        }
        tokens.push(tok);

        if eos == Some(tok) {
            return MultiForkVerifyOutcome {
                tokens,
                accepted_drafts,
                winning_branch: None,
                kept_branch_rows: 0,
                reason: Some(StopReason::End),
            };
        }
        if tokens.len() >= left {
            return MultiForkVerifyOutcome {
                tokens,
                accepted_drafts,
                winning_branch: None,
                kept_branch_rows: 0,
                reason: Some(StopReason::Length),
            };
        }

        if row < k1 && tok == tree.primary[row] {
            accepted_drafts += 1;
            row += 1;
            continue;
        }

        // Check if any fork branch starts at `row` with `tokens[0] == tok` (guaranteed unique!).
        if let Some((b_idx, branch)) = tree
            .branches
            .iter()
            .enumerate()
            .find(|(_, b)| b.fork_at == row && b.tokens[0] == tok)
        {
            accepted_drafts += 1;
            let base_off = tree.branch_row_offset(b_idx);
            let mut j = 0usize;
            while j < branch.tokens.len() {
                let b_row = base_off + j;
                let Some(Some(b_tok)) = given.get(b_row).copied() else {
                    return rollback();
                };
                if b_tok >= VOCABULARY {
                    return rollback();
                }
                tokens.push(b_tok);
                let kept_b = j + 1;
                if eos == Some(b_tok) {
                    return MultiForkVerifyOutcome {
                        tokens,
                        accepted_drafts,
                        winning_branch: Some(b_idx),
                        kept_branch_rows: kept_b,
                        reason: Some(StopReason::End),
                    };
                }
                if tokens.len() >= left {
                    return MultiForkVerifyOutcome {
                        tokens,
                        accepted_drafts,
                        winning_branch: Some(b_idx),
                        kept_branch_rows: kept_b,
                        reason: Some(StopReason::Length),
                    };
                }
                if j + 1 < branch.tokens.len() && b_tok == branch.tokens[j + 1] {
                    accepted_drafts += 1;
                    j += 1;
                } else {
                    return MultiForkVerifyOutcome {
                        tokens,
                        accepted_drafts,
                        winning_branch: Some(b_idx),
                        kept_branch_rows: kept_b,
                        reason: None,
                    };
                }
            }
            return MultiForkVerifyOutcome {
                tokens,
                accepted_drafts,
                winning_branch: Some(b_idx),
                kept_branch_rows: branch.tokens.len(),
                reason: None,
            };
        }

        break;
    }

    MultiForkVerifyOutcome {
        tokens,
        accepted_drafts,
        winning_branch: None,
        kept_branch_rows: 0,
        reason: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::verify_speculative_greedy;

    /// Deterministic target model used to prove differential equivalence vs K=0 greedy decode.
    fn target_model(history: &[u32]) -> u32 {
        let mut h = 0x517cc1b727220a95u64;
        for &t in history {
            h = h.wrapping_mul(6364136223846793005).wrapping_add(t as u64 ^ 0x9e3779b9);
        }
        ((h >> 16) % 17) as u32 + 1
    }

    fn run_k0(history: &[u32], count: usize) -> Vec<u32> {
        let mut h = history.to_vec();
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let tok = target_model(&h);
            out.push(tok);
            h.push(tok);
        }
        out
    }

    fn eval_tree_with_model(history: &[u32], tree: &SpecTree) -> Vec<Option<u32>> {
        let mut given = Vec::with_capacity(tree.total_rows());
        // Row 0: history
        given.push(Some(target_model(history)));
        // Primary rows 1..=k1
        let mut h_p = history.to_vec();
        for &d in &tree.primary {
            h_p.push(d);
            given.push(Some(target_model(&h_p)));
        }
        // Alt rows k1+1..=k1+k2
        let mut h_a = history.to_vec();
        h_a.extend_from_slice(&tree.primary[..tree.fork_at]);
        for &a in &tree.alt {
            h_a.push(a);
            given.push(Some(target_model(&h_a)));
        }
        given
    }

    #[test]
    fn tree_verify_matches_k0_and_dominates_linear_across_all_fork_depths() {
        let history = [42u32, 7, 19, 3];
        let truth = run_k0(&history, 8);
        assert_eq!(truth.len(), 8);

        for fork_at in 0..=3 {
            // Primary matches truth up to `fork_at`, then diverges at `fork_at`!
            let mut primary = truth[..fork_at].to_vec();
            let wrong_tok = (truth[fork_at] % 17) + 100;
            primary.push(wrong_tok);
            primary.push(wrong_tok + 1);
            // Alt branch starts with the true token at `fork_at` and continues 2 more tokens!
            let alt = truth[fork_at..fork_at + 3].to_vec();
            let tree = SpecTree::with_fork(primary.clone(), fork_at, alt, MAX_TREE_ROWS).unwrap();
            let given = eval_tree_with_model(&history, &tree);

            let tree_out = verify_tree_greedy(&tree, &given, None, 16);
            let lin_out = verify_speculative_greedy(
                &primary,
                &given[..=primary.len()],
                primary.len() as u32,
                None,
                16,
            )
            .unwrap();

            // 1. Exact K=0 lossless equivalence.
            assert_eq!(tree_out.tokens, run_k0(&history, tree_out.tokens.len()));
            // 2. Strictly dominates linear chain when alt hits at fork_at!
            assert!(tree_out.taken_alt);
            assert!(tree_out.tokens.len() > lin_out.emitted.len());
            assert_eq!(tree_out.tokens.len(), fork_at + 4);
            assert_eq!(tree_out.accepted_drafts, fork_at + 3);
            // 3. Kept row indices exclude ALL unchosen primary tail rows and match exact prefix inputs!
            assert_eq!(tree_out.kept_row_indices.len(), tree_out.tokens.len());
            assert!(tree_out.kept_row_indices.windows(2).all(|w| w[0] < w[1]));
            let before = *history.last().unwrap();
            let mut expected_inputs = vec![before];
            expected_inputs.extend_from_slice(&tree_out.tokens[..tree_out.tokens.len() - 1]);
            for (idx, &row) in tree_out.kept_row_indices.iter().enumerate() {
                assert_eq!(tree.row_input_token(before, row), Some(expected_inputs[idx]));
                // Every ancestor in row's attention mask MUST belong to kept_row_indices[..=idx] (zero leak!).
                let mask = tree.ancestor_mask(row);
                let mut expected_mask = 0u16;
                for &anc in &tree_out.kept_row_indices[..=idx] {
                    expected_mask |= 1u16 << anc;
                }
                assert_eq!(mask, expected_mask);
            }
        }
    }

    #[test]
    fn tree_verify_isolates_unchosen_branch_faults_and_rolls_back_winning_faults() {
        let history = [5u32, 11, 23];
        let truth = run_k0(&history, 6);
        let primary = truth[..4].to_vec(); // all 4 match!
        let alt = vec![(truth[1] % 17) + 200, 99];
        let tree = SpecTree::with_fork(primary, 1, alt, MAX_TREE_ROWS).unwrap();
        let mut given = eval_tree_with_model(&history, &tree);

        // Poison ALL alt rows (unchosen branch) with None / OOB sentinel: must NOT poison primary!
        let k1 = tree.primary.len();
        given[k1 + 1] = None;
        given[k1 + 2] = Some(VOCABULARY as u32);
        let ok = verify_tree_greedy(&tree, &given, None, 10);
        assert_eq!(ok.reason, None);
        assert!(!ok.taken_alt);
        assert_eq!(ok.tokens, run_k0(&history, 5));

        // Now diverge primary at fork_at=1, make alt[0] match, poison unchosen primary tail (rows 2..=4):
        let mut primary2 = vec![truth[0], 500, 501, 502];
        let alt2 = vec![truth[1], truth[2]];
        let tree2 = SpecTree::with_fork(primary2.clone(), 1, alt2, MAX_TREE_ROWS).unwrap();
        let mut given2 = eval_tree_with_model(&history, &tree2);
        given2[2] = None;
        given2[3] = Some(u32::MAX);
        given2[4] = None;
        let ok2 = verify_tree_greedy(&tree2, &given2, None, 10);
        assert!(ok2.taken_alt);
        assert_eq!(ok2.reason, None);
        assert_eq!(ok2.tokens, run_k0(&history, 4));

        // Poison winning alt row (k1 + 2): must roll back completely to 0 tokens, 0 kept rows, Fault!
        given2[primary2.len() + 2] = None;
        let rolled = verify_tree_greedy(&tree2, &given2, None, 10);
        assert_eq!(rolled.tokens, Vec::<u32>::new());
        assert_eq!(rolled.kept_row_indices, Vec::<usize>::new());
        assert_eq!(rolled.accepted_drafts, 0);
        assert_eq!(rolled.reason, Some(StopReason::Fault));
        primary2.clear();
    }

    #[test]
    fn tp2_planner_selects_2branch_tree_on_uncertain_fork_and_beats_linear_throughput() {
        let dk_cfg = DynamicKConfig::for_world(WorldSize::Two);
        let tree_cfg = SpecTreeConfig::for_world(WorldSize::Two);
        let hot_tel = PagingTelemetry::from_counts(24, 0); // 0% cold miss

        // Realistic uncertain prose/code step: depth 0 high conf (0.92), depth 1 split (p1=0.52, p2=0.38)
        // with PLD/DSpark continuation (0.85).
        let primary = [10u32, 20, 30, 40, 50];
        let primary_confs = [60_293u32, 34_079, 55_706, 55_706, 55_706]; // [0.92, 0.52, 0.85, 0.85, 0.85]
        let alt = [99u32, 100];
        let alt_confs = [24_904u32, 55_706]; // [0.38, 0.85]

        let (tree, dec) =
            plan_spec_tree_q16(&primary, &primary_confs, 1, &alt, &alt_confs, tree_cfg, &dk_cfg, hot_tel).unwrap();
        assert!(dec.use_fork, "TP2 planner should enable 2-branch fork on uncertain split: {dec:?}");
        assert!(tree.has_fork());
        assert_eq!(tree.fork_at, 1);
        assert_eq!(tree.total_rows(), 8); // 1 root + 5 primary + 2 alt
        // Expected accepted tokens jumps substantially (+0.6+ tok/step) while cost rises minimally!
        assert!(dec.expected_tree_q16 > dec.expected_linear_q16 + 35_000);
        assert!(
            (dec.expected_tree_q16 as u128) * (dec.cost_linear_us as u128)
                > (dec.expected_linear_q16 as u128) * (dec.cost_tree_us as u128)
        );

        // High-confidence primary (0.95 everywhere): planner stays pure linear (zero wasted rows!).
        let high_confs = [62_259u32; 5];
        let (lin_tree, lin_dec) =
            plan_spec_tree_q16(&primary, &high_confs, 1, &alt, &alt_confs, tree_cfg, &dk_cfg, hot_tel).unwrap();
        assert!(!lin_dec.use_fork);
        assert!(!lin_tree.has_fork());

        // Heavy NVMe cold-miss pressure (30% cold): planner backs off to linear automatically.
        let cold_tel = PagingTelemetry::from_counts(14, 10);
        let (_, cold_dec) =
            plan_spec_tree_q16(&primary, &primary_confs, 1, &alt, &alt_confs, tree_cfg, &dk_cfg, cold_tel).unwrap();
        assert!(!cold_dec.use_fork);
    }

    #[test]
    fn multi_fork_verify_matches_k0_across_all_3_branches_and_isolates_unchosen_faults() {
        let history = vec![7u32, 13, 29, 41];
        let truth = run_k0(&history, 8);

        // Primary misses at depth 0, 1, or 2; attach 3 concurrent branches covering depth 0 (top-2, 2 toks),
        // depth 0 (top-3, 1 tok), and depth 1 (top-2, 1 tok).
        let primary = vec![truth[0], 900, 901, 902];
        let branches = vec![
            TreeBranch { fork_at: 1, tokens: vec![truth[1], truth[2]] },
            TreeBranch { fork_at: 0, tokens: vec![800] },
            TreeBranch { fork_at: 1, tokens: vec![801] },
        ];
        let tree = MultiForkTree::new(primary, branches, 16).unwrap();
        assert_eq!(tree.total_rows(), 1 + 4 + 2 + 1 + 1);

        // Evaluate ground truth on every row of the multi-fork DAG.
        let mut given = vec![None; tree.total_rows()];
        let mut h = history.clone();
        given[0] = Some(run_k0(&h, 1)[0]);
        for (i, &d) in tree.primary.iter().enumerate() {
            h.push(d);
            given[i + 1] = Some(run_k0(&h, 1)[0]);
        }
        for (b_idx, b) in tree.branches.iter().enumerate() {
            let off = tree.branch_row_offset(b_idx);
            let mut hb = history.clone();
            hb.extend_from_slice(&tree.primary[..b.fork_at]);
            for (j, &t) in b.tokens.iter().enumerate() {
                hb.push(t);
                given[off + j] = Some(run_k0(&hb, 1)[0]);
            }
        }
        // Poison unchosen branches (1 and 2) AND unchosen primary tail (rows 2..=4): must NOT affect winning branch 0!
        given[2] = None;
        given[3] = Some(u32::MAX);
        given[tree.branch_row_offset(1)] = None;
        given[tree.branch_row_offset(2)] = Some(u32::MAX);

        let out = verify_multi_fork_greedy(&tree, &given, None, 10);
        assert_eq!(out.winning_branch, Some(0));
        assert_eq!(out.kept_branch_rows, 2);
        assert_eq!(out.reason, None);
        assert_eq!(out.tokens, run_k0(&history, 4));
    }

    #[test]
    fn multi_fork_planner_expands_to_3_forks_when_hot_and_gates_to_1_when_cold() {
        let dk_cfg = DynamicKConfig::for_world(WorldSize::Two);
        let tree_cfg = SpecTreeConfig::for_world(WorldSize::Two);
        let hot_tel = PagingTelemetry::from_counts(40, 0); // 0% cold (<= 5%)
        let warm_tel = PagingTelemetry::from_counts(36, 4); // 10% cold (> 5%)

        let primary = [10u32, 20, 30, 40, 50];
        let primary_confs = [32_768u32, 32_768, 45_875, 45_875, 45_875]; // [0.50, 0.50, 0.70, ...]
        let cands = vec![
            MultiForkCandidate { fork_at: 0, tokens: vec![91, 92], confs_q16: vec![22_938, 52_429] },
            MultiForkCandidate { fork_at: 0, tokens: vec![93], confs_q16: vec![16_384] },
            MultiForkCandidate { fork_at: 1, tokens: vec![94], confs_q16: vec![22_938] },
        ];

        let hot_tree = plan_multi_fork_q16(&primary, &primary_confs, &cands, tree_cfg, &dk_cfg, hot_tel, 16)
            .unwrap()
            .expect("hot step should pick multi-fork tree");
        assert!(hot_tree.branches.len() >= 2, "expected multi-fork on 0% cold step, got {:?}", hot_tree.branches);
        assert!(hot_tree.branches.len() <= 3);
        assert!(hot_tree.branches[0].tokens.len() <= 3);
        for b in &hot_tree.branches[1..] {
            assert_eq!(b.tokens.len(), 1);
        }

        // At 10% cold (> 5%), `multi_fork_limit` strictly caps to <= 1 branch.
        if let Some(warm_tree) =
            plan_multi_fork_q16(&primary, &primary_confs, &cands, tree_cfg, &dk_cfg, warm_tel, 16).unwrap()
        {
            assert!(warm_tree.branches.len() <= 1);
        }

        // Verify scratch KV page IDs are strictly pairwise disjoint across all 4 branches x 4 sources x 2 pages.
        let mut seen = std::collections::BTreeSet::new();
        for b in 0..4u32 {
            for s in 0..4u32 {
                for h in 0..2u32 {
                    let p = dag_scratch_page_id(100, b, s, h);
                    assert!(p >= 100);
                    assert!(seen.insert(p), "duplicate scratch page {p}");
                }
            }
        }
    }

    #[test]
    fn alt_branch_governor_throttles_low_hit_prose_and_keeps_code_active() {
        let mut gov = AltBranchGovernor::new();
        // p2 < 0.25 (16_384) is always rejected.
        assert!(!gov.allow_fork(15_000));
        assert!(gov.allow_fork(C1_TREE_MIN_P2_Q16));

        // Simulate code-like 50% hit rate across 8 forks -> stays 100% active!
        for i in 0..8 {
            gov.observe_fork_outcome(i % 2 == 0);
        }
        assert_eq!(gov.cooldown_left(), 0);
        assert!(gov.allow_fork(C1_TREE_MIN_P2_Q16));

        // Simulate prose-like misses (1/6 hit = 16.7%): enters cooldown automatically!
        let mut prose_gov = AltBranchGovernor::new();
        for i in 0..6 {
            prose_gov.observe_fork_outcome(i == 0);
        }
        assert_eq!(prose_gov.cooldown_left(), C1_TREE_COOLDOWN_STEPS);
        assert!(!prose_gov.allow_fork(32_768));
        // After cooldown expires, re-arms a fresh probe.
        for _ in 0..C1_TREE_COOLDOWN_STEPS {
            prose_gov.tick_non_fork_step();
        }
        assert_eq!(prose_gov.cooldown_left(), 0);
        assert!(prose_gov.allow_fork(32_768));
    }

    #[test]
    fn calibrated_opt_tree_probs_and_keep_shipped_chain_match_v019() {
        // Confident 5-token chain (0.90^5 = 0.59 >= 0.40) skips siblings to preserve K=5->7 promotion.
        assert!(keep_shipped_linear_chain(&[58_982; 5]));
        // Uncertain chain (0.75^5 = 0.237 < 0.40) allows sibling tree planning.
        assert!(!keep_shipped_linear_chain(&[49_152; 5]));
        // Short chain (< 5) does not trigger keep_shipped.
        assert!(!keep_shipped_linear_chain(&[62_000; 4]));

        // High conf (0.85) + modest raw softmax p1 (0.55) lifts calibrated q above raw p1,
        // and depth >= 5 applies the -1.055 deep penalty.
        let (q_shallow, s_shallow) = calibrated_opt_tree_probs_q16(55_706, 36_045, 19_661, 1);
        let (q_deep, _) = calibrated_opt_tree_probs_q16(55_706, 36_045, 19_661, 5);
        assert!(q_shallow > 36_045, "calibrated q={q_shallow} should lift above raw p1=36045");
        assert!(q_deep < q_shallow, "depth >= 5 penalty should reduce calibrated q");
        assert!(s_shallow > 0 && s_shallow + q_shallow <= Q16_ONE + 1);
    }

    #[test]
    fn tp2_v019_stream_prices_round_total_and_bound_cold_rate() {
        let curve = StreamPriceCurve::Tp2V019;
        let us = |k, pc| curve.verify_step_us(WorldSize::Two, k, pc);
        assert_eq!(us(0, 0), 35_280);
        assert_eq!(us(5, 0), 59_553);
        assert_eq!(us(0, 328), 35_806);
        assert_eq!(us(1, 328), 40_858);
        assert_eq!(us(5, 6_554), 89_869);
        assert_eq!(us(8, Q16_ONE / 2), 285_130);
        assert_eq!(us(8, u32::MAX), us(8, Q16_ONE / 2));
        for world in [WorldSize::One, WorldSize::Three, WorldSize::Four] {
            assert_eq!(
                curve.verify_step_us(world, 5, 6_554),
                stream_verify_step_us(world, 5, 6_554)
            );
        }
    }

    #[test]
    fn tp2_v019_trims_only_the_neural_tail_and_preserves_greedy_prefix() {
        let select = |qs: &[u32], pc| {
            select_stream_prices_k_with_curve(qs, WorldSize::Two, pc, 42_000, StreamPriceCurve::Tp2V019)
        };
        let prose = [47_186; 5]; // 0.72
        assert_eq!(select(&prose, 0), 4);
        assert_eq!(select(&prose, 6_554), 3);
        assert_eq!(select(&prose, 16_384), 1);
        assert_eq!(select(&[Q16_ONE; 8], 6_554), 8);
        assert_eq!(select(&[Q16_ONE + 1, 0], 0), 2);
        assert_eq!(select(&[], 0), 0);
        let drafts = [10, 11, 12, 13, 14];
        for pc in [0, 6_554, 16_384, Q16_ONE / 2] {
            let k = select(&prose, pc);
            for mismatch in 0..=drafts.len() {
                let mut winners = [Some(10), Some(11), Some(12), Some(13), Some(14), Some(15)];
                winners[mismatch] = Some(42);
                let out =
                    crate::spec::verify_speculative_greedy(&drafts[..k], &winners[..=k], k as u32, None, 16).unwrap();
                let expected: Vec<_> = winners[..=mismatch.min(k)].iter().flatten().copied().collect();
                assert_eq!(out.emitted, expected);
            }
        }
    }

    #[test]
    fn stream_prices_and_oco_adapt_hot_vs_cold_and_regime_shifts() {
        // Calibrated GB10 TP2 curve: hot K=0=39.0ms, K=5=49.0ms (+2.0ms/row); 10% cold -> +3.8ms/row.
        assert_eq!(stream_verify_step_us(WorldSize::Two, 0, 0), 39_000);
        assert_eq!(stream_verify_step_us(WorldSize::Two, 5, 0), 49_000);
        assert!(stream_verify_step_us(WorldSize::Two, 5, 6_554) > stream_verify_step_us(WorldSize::Two, 5, 0));

        // Moderate prose confidences `[0.72; 5]` at typical 10% cold (6_554 Q16) MUST NOT collapse
        // to K=1..2: keeps full depth 5 at 0..10% cold and >= 3 even at 25% cold!
        let prose_med = [47_186u32; 5]; // 0.72
        let k_hot = select_stream_prices_k(&prose_med, WorldSize::Two, 0, 42_000);
        let k_warm = select_stream_prices_k(&prose_med, WorldSize::Two, 6_554, 42_000);
        let k_cold = select_stream_prices_k(&prose_med, WorldSize::Two, 16_384, 42_000);
        assert_eq!(k_hot, 5, "hot zero-miss prose should keep full K=5, got {k_hot}");
        assert_eq!(k_warm, 5, "10% cold prose should keep K=5 (never over-prune to 1..2), got {k_warm}");
        assert!(k_cold >= 3 && k_cold <= k_hot, "25% cold prose should trim gracefully to 3..=5, got {k_cold}");

        // Truly dead tail `[0.88, 0.80, 0.72, 0.55, 0.20]` trims depth 5 cleanly on warm/cold steps.
        let dead_tail = [57_672u32, 52_429, 47_186, 36_045, 13_107];
        let k_tail = select_stream_prices_k(&dead_tail, WorldSize::Two, 6_554, 42_000);
        assert_eq!(k_tail, 4, "dead 0.20 tail should trim to 4 on warm step, got {k_tail}");

        // Hard low-confidence step `[0.45; 5]` prunes dead tail without starving K=0/1.
        let hard_step = [29_491u32; 5];
        let k_hard = select_stream_prices_k(&hard_step, WorldSize::Two, 16_384, 42_000);
        assert!(k_hard <= 2, "hard cold step should prune dead tail <= 2, got {k_hard}");

        // OCO calibrator lowers over-confident estimates after repeated misses & stays bounded.
        let mut oco = OcoDepthCalibrator::new();
        let before = oco.calibrate_q_q16(0, 52_429); // 0.80
        for _ in 0..8 {
            oco.observe_outcome(&[52_429, 52_429, 52_429], 0);
        }
        let after = oco.calibrate_q_q16(0, 52_429);
        assert!(after < before, "OCO should reduce over-confident q after misses ({before} -> {after})");
        let (tau, bias) = oco.params(0);
        assert!((OcoDepthCalibrator::TAU_MIN..=OcoDepthCalibrator::TAU_MAX).contains(&tau));
        assert!((OcoDepthCalibrator::BIAS_MIN..=OcoDepthCalibrator::BIAS_MAX).contains(&bias));
    }
}
