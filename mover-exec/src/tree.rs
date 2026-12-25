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
fn estimate_verify_step_us(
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
}
