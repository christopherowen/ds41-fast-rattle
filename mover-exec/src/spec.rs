//! 100% integer-only lockstep speculative decoding parity for `ds41-fast` v0.19.0.
//!
//! Zero floating-point arithmetic and zero wall-clock inputs in any rank-agreed
//! decision (`DYNAMIC_K`, `KNAPSACK_K`, `DEAD_ROWS_TAU`, `STREAM_PRICES`, PLD,
//! shared G16 head policy), guaranteeing bit-identical lockstep across all ranks
//! and 1:1 correspondence with `tp_exec/src/lib.rt`.
//!
//! Includes:
//! - `DeadRowsConfig` / `compute_dead_rows_plan_q16` (`DS41_TP2_DEAD_ROWS_TAU`)
//! - `DynamicKGovernor` (`DS41_TP2_DYNAMIC_K`, discrete K ladder `{5,4,3,2,1,0}`,
//!   hysteresis, cooldown, `k0_probe_steps = 16`, single-pass cap clamp)
//! - `KnapsackAllocator` (`DS41_TP2_KNAPSACK_K`, multi-user marginal-gain allocation)
//! - `PldIndex` & `PldPlanner` (Prompt-Lookup Decoding up to `K=8` on TP2–TP4)
//! - `SharedG16HeadPlan` (`DS41_DSPARK_HEAD_G16` + `DS41_DSPARK_HEAD_BF16_REFINE`)
//! - `verify_speculative_greedy`: exact lossless greedy acceptance walk with
//!   dead-row clamping, EOS, length cap, and numerical fault rollback.

use crate::err;
use crate::topology::{
    HIDDEN, LAYERS, NUM_EXPERTS, PagingTelemetry, TOP_K, VOCABULARY, WorldSize,
};
use mover_common::error::Result;

/// Fixed-point Q16 unit (`1.0 == 65_536`).
pub const Q16_ONE: u32 = 65_536;
/// Fixed-point 0.99 cap in Q16 (`floor(0.99 * 65536) == 64_880`).
pub const Q16_MAX_TAU: u32 = 64_880;
/// Maximum neural speculative draft depth (`kMaxSpecK`).
pub const MAX_SPEC_K: u32 = 8;
/// Nominal DSpark speculative depth (`DS41_SPEC_K`, Candidate 90 `usual_drafts = 5`).
pub const DEFAULT_SPEC_K: u32 = 5;
/// Nominal DSpark speculative depth (`usual_drafts = 5`).
pub const USUAL_DRAFT_DEPTH: u32 = 5;
/// Promoted DSpark speculative depth (`long_drafts = 7`) when `active_reqs <= MAX_LONG_REQUESTS`
/// after `LONG_PROMOTE_STREAK` consecutive full accepts (Candidate 90 `r10h`–`r10k`).
pub const LONG_DRAFT_DEPTH: u32 = 7;
/// Maximum `C=1` streak-promoted DSpark depth (`8`, so `1 + 8 = 9 <= Slots::UNSURE`, zero extra KV slots,
/// staying strictly inside `rollout::FEW = 8` 4-bit G16 fast path).
pub const STREAK_MAX_DEPTH: u32 = MAX_SPEC_K;
/// Maximum active requests eligible for promoted depth 7 (`MAX_LONG_REQUESTS = 2`).
pub const MAX_LONG_REQUESTS: u32 = 2;
/// Consecutive full `USUAL_DRAFT_DEPTH`-draft accepts required before promoting to `LONG_DRAFT_DEPTH`.
pub const LONG_PROMOTE_STREAK: u32 = 2;
/// Consecutive full accepts required on `C=1` before promoting `7 -> 8`.
pub const STREAK_MAX_PROMOTE: u32 = 3;
/// Default Q16 dead-row survival threshold on TP2 (`0.25 * 65536 = 16_384`, Candidate 90).
pub const TP2_DEAD_ROWS_TAU_Q16: u32 = 16_384;
/// Default Q16 dead-row survival threshold on TP1 (`round(0.30 * 65536) = 19_661`, Candidate 90).
pub const TP1_DEAD_ROWS_TAU_Q16: u32 = 19_661;
/// Maximum PLD copy-drafts on TP2–TP4 (`copy_drafts_max_drafts = 23`, Candidate 90).
pub const TP2_COPY_DRAFTS_MAX: u32 = 23;
/// Maximum PLD copy-drafts on TP1 (`copy_drafts_max_drafts = 15`, Candidate 90).
pub const TP1_COPY_DRAFTS_MAX: u32 = 15;
/// Maximum concurrent decode slots in the fast captured CUDA-graph regime (`C = 1..=8`).
pub const MAX_CONCURRENT_FAST_SLOTS: u32 = 8;
/// Maximum verify rows inside the fast captured CUDA-graph regime (`8 * 6 = 48`).
pub const MAX_FAST_DECODE_ROWS: u32 = 48;
/// Sentinel stamped onto pruned dead verification rows (`0xFFFF_FFFF`).
pub const DEAD_ROW_SENTINEL: u32 = 0xFFFF_FFFF;
/// Discrete K ladder from highest to lowest.
pub const K_LADDER: [u32; 6] = [5, 4, 3, 2, 1, 0];
/// FNV-1a 64-bit offset & prime for deterministic lockstep digests.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
const fn fnv_u32(h: u64, v: u32) -> u64 {
    (h ^ (v as u64)).wrapping_mul(FNV_PRIME)
}

#[inline]
const fn fnv_u64(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(FNV_PRIME)
}

// ============================================================================
// 1. Pre-L0 Dead Verification Rows (`DS41_TP2_DEAD_ROWS_TAU`) — Integer Q16
// ============================================================================

/// Configuration for pre-L0 dead verification row pruning (100% integer Q16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeadRowsConfig {
    pub enabled: bool,
    /// Base survival threshold in Q16 (`0..=64880`; default `13_107` ~ 0.20 on offload).
    pub tau_q16: u32,
    /// Minimum live drafts kept regardless of survival (`0..=8`).
    pub min_live_drafts: u32,
    /// Additive threshold lift scaled by `p_cold_q16` in Q16 (`eff = min(64880, tau + slope*p_cold/65536)`).
    pub nvme_slope_q16: u32,
    /// True if operator explicitly set `DS41_TP2_DEAD_ROWS_TAU` (overrides `DS41_STREAM_PRICES` bypass).
    pub from_user: bool,
}

impl DeadRowsConfig {
    pub const fn for_world(world: WorldSize) -> Self {
        match world {
            WorldSize::One => Self {
                enabled: true,
                tau_q16: TP1_DEAD_ROWS_TAU_Q16, // 0.30 * 65536
                min_live_drafts: 0,
                nvme_slope_q16: 13_107, // rises up to +0.20 under cold-miss pressure
                from_user: false,
            },
            WorldSize::Two => Self {
                enabled: true,
                tau_q16: TP2_DEAD_ROWS_TAU_Q16, // 0.25 * 65536
                min_live_drafts: 0,
                nvme_slope_q16: 13_107, // rises up to +0.20 under cold-miss pressure
                from_user: false,
            },
            WorldSize::Three | WorldSize::Four => Self {
                enabled: false,
                tau_q16: 0,
                min_live_drafts: 0,
                nvme_slope_q16: 0,
                from_user: false,
            },
        }
    }

    /// Effective survival threshold in Q16, deterministically scaled by `p_cold_q16`.
    pub const fn effective_tau_q16(&self, p_cold_q16: u32) -> u32 {
        if !self.enabled || self.tau_q16 == 0 {
            return 0;
        }
        let pc = if p_cold_q16 > Q16_ONE { Q16_ONE } else { p_cold_q16 };
        let boost = ((self.nvme_slope_q16 as u64 * pc as u64) / Q16_ONE as u64) as u32;
        let sum = self.tau_q16.saturating_add(boost);
        if sum > Q16_MAX_TAU { Q16_MAX_TAU } else { sum }
    }
}

/// Strictly causal pre-L0 dead verification row plan for one slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeadRowsPlan {
    pub k_in: u32,
    /// Last live row index `L` in `0..=k_in`. Row 0 is ALWAYS alive; rows `L+1..=k_in` are dead.
    pub last_live_k: u32,
    pub pruned_rows: u32,
    pub eff_tau_q16: u32,
    pub row_dead: [bool; MAX_SPEC_K as usize + 1],
    pub survival_q16: [u32; MAX_SPEC_K as usize + 1],
}

impl DeadRowsPlan {
    pub const fn is_row_dead(&self, row: u32) -> bool {
        row <= self.k_in && (row as usize) < self.row_dead.len() && self.row_dead[row as usize]
    }
}

/// Compute strictly causal pre-L0 dead verification row mask in pure integer Q16 math.
///
/// Mirrors `tp_exec/src/lib.rt::dead_rows_last_live`:
/// - Row `0` (root) is ALWAYS alive (`survival[0] = Q16_ONE`, `row_dead[0] = false`).
/// - Any confidence `> Q16_ONE` (invalid sentinel) fails safe by keeping all rows alive.
/// - Once `survival[r] < eff_tau_q16` (and `r > min_live`), rows `r..=k_in` form a strict dead tail.
pub fn compute_dead_rows_plan_q16(
    draft_confs_q16: &[u32],
    cfg: DeadRowsConfig,
    p_cold_q16: u32,
    plan_weighed_by_stream_prices: bool,
) -> DeadRowsPlan {
    let k_in = draft_confs_q16.len().min(MAX_SPEC_K as usize) as u32;
    let mut plan = DeadRowsPlan {
        k_in,
        last_live_k: k_in,
        pruned_rows: 0,
        eff_tau_q16: 0,
        row_dead: [false; MAX_SPEC_K as usize + 1],
        survival_q16: [Q16_ONE; MAX_SPEC_K as usize + 1],
    };

    if plan_weighed_by_stream_prices && !cfg.from_user {
        return plan;
    }
    let eff_tau = cfg.effective_tau_q16(p_cold_q16);
    plan.eff_tau_q16 = eff_tau;
    if !cfg.enabled || eff_tau == 0 || k_in == 0 {
        return plan;
    }

    // Fail-safe: any invalid confidence (> Q16_ONE) keeps all rows alive.
    for &c in &draft_confs_q16[..k_in as usize] {
        if c > Q16_ONE {
            return plan;
        }
    }

    let min_live = cfg.min_live_drafts.min(k_in);
    let mut surv = Q16_ONE;
    let mut tail_dead = false;
    let mut last_live = 0u32;

    for r in 1..=k_in {
        let p = draft_confs_q16[(r - 1) as usize];
        surv = ((surv as u64 * p as u64) / Q16_ONE as u64) as u32;
        plan.survival_q16[r as usize] = surv;
        if !tail_dead && (r <= min_live || surv >= eff_tau) {
            plan.row_dead[r as usize] = false;
            last_live = r;
        } else {
            tail_dead = true;
            plan.row_dead[r as usize] = true;
        }
    }

    plan.last_live_k = last_live;
    plan.pruned_rows = k_in - last_live;
    plan
}

// ============================================================================
// 2. Integer-Only Lockstep Dynamic-K Governor (`DS41_TP2_DYNAMIC_K`)
//    & Multi-User Knapsack K-Allocator (`DS41_TP2_KNAPSACK_K`)
// ============================================================================

/// Fixed-point Q16 physics and pricing parameters (zero floats, zero wall clock).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamicKConfig {
    pub world: WorldSize,
    pub base_max_k: u32,
    pub avg_resident_cap: u32,
    pub min_layer_cap: u32,
    pub enforce_single_pass_cap: bool,
    /// Last row count of split decode path (`0` = unrestricted).
    pub split_row_limit: u32,
    /// Microseconds per layer for dense/attention/router/shared base cost.
    pub layer_base_us: u32,
    /// Microseconds per layer per verify row.
    pub layer_row_us: u32,
    /// Microseconds per layer per cold expert read exposed beyond overlap.
    pub cold_expert_us: u32,
    /// Microseconds per layer per hot expert loaded from DRAM.
    pub hot_expert_us: u32,
    /// Drafter fixed + per-depth + per-token microseconds.
    pub draft_pass_us: u32,
    pub draft_depth_us: u32,
    pub draft_token_us: u32,
    /// EWMA alpha for cold-miss rate in Q16 (default 0.20 = 13_107).
    pub ewma_alpha_q16: u32,
    /// EWMA alpha for acceptance probability in Q16 (default 0.15 = 9_830).
    pub accept_alpha_q16: u32,
    /// Initial cold-miss prior in Q16 (default 2% TP2 = 1_311, 10% TP1 = 6_554).
    pub init_p_cold_q16: u32,
    /// Initial acceptance prior in Q16 (default 0.80 = 52_429).
    pub init_accept_q16: u32,
    /// Upward hysteresis margin in basis points (`400` = 4%).
    pub hysteresis_bps: u32,
    /// Cooldown steps after stepping K down before stepping back up (`3`).
    pub step_up_cooldown_steps: u32,
    /// Floor on K for `C <= 2` (`0` = unrestricted, `DS41_TP2_DK_MIN_K`).
    pub min_k_low_c: u32,
    /// Probe period at K=0: draft 1 token every `k0_probe_steps` (`16`) steps (`0` = never).
    pub k0_probe_steps: u32,
    /// Enable `DS41_TP2_C1_PLANNER_DEPTH` (C=1 `T>0` up to K=8 on TP2).
    pub c1_planner_depth: bool,
    /// Enable `DS41_STREAM_PRICES` (measured single-stream T=0 pricing).
    pub stream_prices: bool,
}

impl DynamicKConfig {
    pub const fn for_world(world: WorldSize) -> Self {
        match world {
            WorldSize::One => Self {
                world,
                base_max_k: DEFAULT_SPEC_K,
                avg_resident_cap: 132,
                min_layer_cap: 72,
                enforce_single_pass_cap: true,
                split_row_limit: 0,
                layer_base_us: 1050,
                layer_row_us: 16,
                cold_expert_us: 1080, // ~18 MiB / 11.4 GB/s * 0.67 overlap
                hot_expert_us: 76,    // ~18 MiB / 238 GB/s
                draft_pass_us: 0,
                draft_depth_us: 640,
                draft_token_us: 180,
                ewma_alpha_q16: 13_107,
                accept_alpha_q16: 9_830,
                init_p_cold_q16: 6_554, // 10%
                init_accept_q16: 52_429,
                hysteresis_bps: 400,
                step_up_cooldown_steps: 3,
                min_k_low_c: 0,
                k0_probe_steps: 16,
                c1_planner_depth: false,
                stream_prices: true,
            },
            WorldSize::Two => Self {
                world,
                base_max_k: DEFAULT_SPEC_K,
                avg_resident_cap: 267,
                min_layer_cap: 192,
                enforce_single_pass_cap: true,
                split_row_limit: 0,
                layer_base_us: 720,
                layer_row_us: 8,
                cold_expert_us: 540, // ~9 MiB / 11.4 GB/s * 0.67 overlap
                hot_expert_us: 38,   // ~9 MiB / 238 GB/s
                draft_pass_us: 0,
                draft_depth_us: 520,
                draft_token_us: 160,
                ewma_alpha_q16: 13_107,
                accept_alpha_q16: 9_830,
                init_p_cold_q16: 1_311, // 2%
                init_accept_q16: 52_429,
                hysteresis_bps: 400,
                step_up_cooldown_steps: 3,
                min_k_low_c: 0,
                k0_probe_steps: 16,
                c1_planner_depth: true,
                stream_prices: true,
            },
            WorldSize::Three | WorldSize::Four => Self {
                world,
                base_max_k: DEFAULT_SPEC_K,
                avg_resident_cap: NUM_EXPERTS,
                min_layer_cap: NUM_EXPERTS,
                enforce_single_pass_cap: false,
                split_row_limit: 0,
                layer_base_us: 450,
                layer_row_us: 6,
                cold_expert_us: 0,
                hot_expert_us: 20,
                draft_pass_us: 0,
                draft_depth_us: 250,
                draft_token_us: 80,
                ewma_alpha_q16: 13_107,
                accept_alpha_q16: 9_830,
                init_p_cold_q16: 0,
                init_accept_q16: 52_429,
                hysteresis_bps: 400,
                step_up_cooldown_steps: 3,
                min_k_low_c: 0,
                k0_probe_steps: 16,
                c1_planner_depth: true,
                stream_prices: false,
            },
        }
    }
}

/// Pure-integer expert draw count in hundredths (`100 == 1.0` expert draw).
/// First row per stream brings `6.00` draws; each draft row adds `2.45` distinct draws.
#[inline]
pub const fn expert_draws_x100(streams: u32, draft_rows: u32) -> u64 {
    (TOP_K as u64) * 100 * (streams as u64) + 245 * (draft_rows as u64)
}

/// Deterministic integer approximation of distinct cold experts per layer in Q16.
/// Uses exact second-order saturating occupancy `n_cold * (1 - (1 - q)^d)` approximated
/// monotonically via `d * p / (1 + d * p / n_cold)` (rational Padé bound, strictly
/// increasing in both `draws` and `p_cold`, bounded by `n_cold * Q16_ONE`, zero floats!).
pub const fn expected_cold_experts_q16(draws_x100: u64, p_cold_q16: u32, avg_cap: u32) -> u64 {
    if avg_cap >= NUM_EXPERTS || draws_x100 == 0 || p_cold_q16 == 0 {
        return 0;
    }
    let n_cold = (NUM_EXPERTS - avg_cap) as u64;
    let pc = if p_cold_q16 > Q16_ONE { Q16_ONE } else { p_cold_q16 } as u64;
    // linear_cold_q16 = draws * p_cold in Q16 = (draws_x100 * pc) / 100
    let linear_q16 = (draws_x100 * pc) / 100;
    let cap_q16 = n_cold * (Q16_ONE as u64);
    // Monotone saturating occupancy: cap * linear / (cap + linear)
    let denom = cap_q16 + linear_q16;
    if denom == 0 {
        0
    } else {
        (cap_q16 * linear_q16) / denom
    }
}

/// Deterministic integer approximation of distinct hot experts per layer in Q16.
pub const fn expected_hot_experts_q16(draws_x100: u64, p_cold_q16: u32, avg_cap: u32) -> u64 {
    if avg_cap == 0 || draws_x100 == 0 {
        return 0;
    }
    let pc = if p_cold_q16 > Q16_ONE { Q16_ONE } else { p_cold_q16 } as u64;
    let p_hot = (Q16_ONE as u64) - pc;
    let n_hot = if avg_cap < 96 { avg_cap as u64 } else { 96 };
    let linear_q16 = (draws_x100 * p_hot) / 100;
    let cap_q16 = n_hot * (Q16_ONE as u64);
    let denom = cap_q16 + linear_q16;
    if denom == 0 {
        0
    } else {
        (cap_q16 * linear_q16) / denom
    }
}

/// Deterministic integer verify step time in microseconds across all 40 layers.
pub const fn verify_step_us(
    cfg: &DynamicKConfig,
    verify_rows_m: u32,
    active_reqs: u32,
    p_cold_q16: u32,
) -> (u64, u64) {
    let m = if verify_rows_m == 0 { 1 } else { verify_rows_m };
    let c = if active_reqs == 0 { 1 } else { active_reqs };
    let draft_rows = m.saturating_sub(c);
    let draws_x100 = expert_draws_x100(c, draft_rows);
    let cold_q16 = expected_cold_experts_q16(draws_x100, p_cold_q16, cfg.avg_resident_cap);
    let hot_q16 = expected_hot_experts_q16(draws_x100, p_cold_q16, cfg.avg_resident_cap);

    let dense_us = (cfg.layer_base_us as u64) + (cfg.layer_row_us as u64) * (m as u64);
    let hot_us = (hot_q16 * (cfg.hot_expert_us as u64)) / (Q16_ONE as u64);
    let mut cold_us = (cold_q16 * (cfg.cold_expert_us as u64)) / (Q16_ONE as u64);

    // Bank-path penalty if exceeding split_row_limit (no hot/cold overlap).
    if cfg.split_row_limit > 0 && m > cfg.split_row_limit {
        cold_us = cold_us.saturating_add(50);
    }

    // Smooth max(rank0, rank1) tail-skew penalty at C >= 4 when linear cold demand > 2.5/layer.
    if c >= 4 && cold_us > 0 {
        let pc = if p_cold_q16 > Q16_ONE { Q16_ONE } else { p_cold_q16 } as u64;
        let linear_x100 = (draws_x100 * pc) / (Q16_ONE as u64);
        if linear_x100 > 250 {
            let excess_x100 = linear_x100 - 250;
            // +8% per excess cold expert/layer -> * (10000 + 8 * excess_x100) / 10000
            cold_us = (cold_us * (10_000 + 8 * excess_x100)) / 10_000;
        }
    }

    let per_layer_us = dense_us + hot_us + cold_us;
    ((LAYERS as u64) * per_layer_us, cold_q16)
}

/// Deterministic drafter time in microseconds.
#[inline]
pub const fn draft_step_us(cfg: &DynamicKConfig, drafting_reqs: u32, depth: u32) -> u64 {
    if drafting_reqs == 0 || depth == 0 {
        return 0;
    }
    (cfg.draft_pass_us as u64)
        + (depth as u64) * ((cfg.draft_depth_us as u64) + (cfg.draft_token_us as u64) * (drafting_reqs as u64))
}

/// Expected emitted tokens per request in Q16 under geometric acceptance `a_q16`:
/// `E[emit] = 1 + a + a^2 + ... + a^k`.
pub const fn expected_emit_q16(accept_q16: u32, k: u32) -> u64 {
    let a = if accept_q16 > Q16_ONE { Q16_ONE } else { accept_q16 } as u64;
    let mut emit = Q16_ONE as u64;
    let mut pow = a;
    let mut j = 0u32;
    while j < k && j < MAX_SPEC_K {
        emit += pow;
        pow = (pow * a) / (Q16_ONE as u64);
        j += 1;
    }
    emit
}

/// Candidate-90 batch-gated dynamic draft depth (`5 <-> 7`, `MAX_LONG_REQUESTS = 2`):
/// promotes from `USUAL_DRAFT_DEPTH` (5) to `LONG_DRAFT_DEPTH` (7) ONLY after
/// `LONG_PROMOTE_STREAK` (2) consecutive full accepts AND `active_reqs <= MAX_LONG_REQUESTS` (2).
///
/// Mirrors `tp_exec/src/lib.rt::batch_gated_draft_depth` 1:1:
/// - Guarantees `active_reqs > 2 -> result <= 5`, keeping `C = 3..=8` batches inside the
///   `8 * 6 = 48`-row CUDA-graph / MoE tier (avoiding C4 24-row tier spillover).
/// - Guarantees `1 <= active_reqs <= 8 && max_k <= 7 -> active_reqs * (result + 1) <= 48`.
#[inline]
pub const fn batch_gated_draft_depth(
    active_reqs: u32,
    consecutive_full_accepts: u32,
    max_k: u32,
) -> u32 {
    if active_reqs == 0 || max_k == 0 {
        return 0;
    }
    let target = if active_reqs <= MAX_LONG_REQUESTS
        && consecutive_full_accepts >= LONG_PROMOTE_STREAK
    {
        LONG_DRAFT_DEPTH
    } else {
        USUAL_DRAFT_DEPTH
    };
    if target < max_k { target } else { max_k }
}

/// Single-stream `5 -> 7 -> 8` (`1 + 8 = 9 <= Slots::UNSURE`) streak-promoted draft depth:
/// - `active_reqs == 1 && streak >= 3`: promotes to `STREAK_MAX_DEPTH (8)` (zero extra KV slots,
///   stays inside `rollout::FEW = 8` 4-bit G16 fast path).
/// - `active_reqs <= 2 && streak >= 2`: promotes to `LONG_DRAFT_DEPTH (7)`.
/// - `active_reqs > 2`: strictly capped at `USUAL_DRAFT_DEPTH (5)` (`C <= 8 -> <= 48` verify rows).
/// Mirrors `tp_exec/src/lib.rt::c1_streak_draft_depth` 1:1.
#[inline]
pub const fn c1_streak_draft_depth(
    active_reqs: u32,
    consecutive_full_accepts: u32,
    max_k: u32,
) -> u32 {
    if active_reqs == 0 || max_k == 0 {
        return 0;
    }
    let target = if active_reqs == 1 && consecutive_full_accepts >= STREAK_MAX_PROMOTE {
        STREAK_MAX_DEPTH
    } else if active_reqs <= MAX_LONG_REQUESTS && consecutive_full_accepts >= LONG_PROMOTE_STREAK {
        LONG_DRAFT_DEPTH
    } else {
        USUAL_DRAFT_DEPTH
    };
    if target < max_k { target } else { max_k }
}

/// Pure-integer lockstep per-slot streak tracker for `5 -> 7 -> 8` draft depth gating.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotDraftDepthTracker {
    consecutive_full_accepts: u32,
}

impl SlotDraftDepthTracker {
    pub const fn new() -> Self {
        Self { consecutive_full_accepts: 0 }
    }

    pub const fn consecutive_full_accepts(&self) -> u32 {
        self.consecutive_full_accepts
    }

    /// Computes next speculative depth for this slot given active batch size and upper ceiling.
    pub const fn next_depth(&self, active_reqs: u32, max_k: u32) -> u32 {
        c1_streak_draft_depth(active_reqs, self.consecutive_full_accepts, max_k)
    }

    /// Updates the full-accept streak deterministically across all ranks:
    /// - Full accept (`proposed >= 5 && accepted >= proposed`): increments streak (`0->1->2->3+`,
    ///   unlocking `5 -> 7 -> 8` on `C=1`).
    /// - High partial accept on a promoted step (`proposed > 5 && accepted >= 5`, e.g. `5/7` or `6/7`):
    ///   holds streak at `LONG_PROMOTE_STREAK (2)` so hot code/structured streaks stay at `K=7`
    ///   instead of crashing back to `K=5`.
    /// - Otherwise (`accepted < 5`): resets streak to `0`.
    pub fn observe(&mut self, proposed: u32, accepted: u32) {
        if proposed >= USUAL_DRAFT_DEPTH && accepted >= proposed {
            self.consecutive_full_accepts = self.consecutive_full_accepts.saturating_add(1);
        } else if proposed > USUAL_DRAFT_DEPTH
            && accepted >= USUAL_DRAFT_DEPTH
            && self.consecutive_full_accepts >= LONG_PROMOTE_STREAK
        {
            self.consecutive_full_accepts = LONG_PROMOTE_STREAK;
        } else {
            self.consecutive_full_accepts = 0;
        }
    }

    pub fn reset(&mut self) {
        self.consecutive_full_accepts = 0;
    }
}

/// Single-pass capacity cap matching `tp_exec/src/lib.rt::dynamic_k_cap`.
/// Guarantees `active_reqs * (result + 1) * 6 <= min_layer_cap` whenever `active_reqs * 6 <= min_layer_cap`.
pub const fn single_pass_k_cap(active_reqs: u32, min_layer_cap: u32, ceiling_k: u32) -> (u32, bool, bool) {
    let max_m = min_layer_cap / TOP_K;
    if active_reqs == 0 {
        return (0, false, false);
    }
    if active_reqs > max_m {
        return (0, ceiling_k > 0, true);
    }
    let cap_k = (max_m / active_reqs) - 1;
    if cap_k < ceiling_k {
        (cap_k, true, false)
    } else {
        (ceiling_k, false, false)
    }
}

/// Decision returned by `DynamicKGovernor::choose_k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamicKDecision {
    pub chosen_k: u32,
    pub verify_rows_m: u32,
    pub ewma_p_cold_q16: u32,
    pub expected_cold_per_layer_q16: u64,
    pub predicted_step_us: u64,
    /// Throughput score in tokens / 1000 seconds (`tok_per_ks`).
    pub predicted_tok_per_ks: u64,
    pub clamped_by_layer_cap: bool,
    pub held_by_hysteresis: bool,
    pub k0_probe: bool,
    pub needs_scratch_subpass: bool,
    pub max_reqs_per_pass: u32,
}

/// Lockstep integer-only dynamic-K governor across TP1–TP4.
#[derive(Clone, Debug)]
pub struct DynamicKGovernor {
    cfg: DynamicKConfig,
    p_cold_ewma_q16: u32,
    accept_acc_q16: u32,
    accept_rej_q16: u32,
    accept_prob_q16: u32,
    has_observed_misses: bool,
    last_active_reqs: u32,
    last_chosen_k: u32,
    steps_since_drop: u32,
    steps_since_draft: u32,
    k0_probe: bool,
    probe_from_id: u64,
    total_steps: u64,
    total_lookups: u64,
    total_misses: u64,
}

impl DynamicKGovernor {
    pub fn new(mut cfg: DynamicKConfig) -> Self {
        cfg.base_max_k = cfg.base_max_k.min(MAX_SPEC_K);
        cfg.avg_resident_cap = cfg.avg_resident_cap.clamp(1, NUM_EXPERTS);
        cfg.min_layer_cap = cfg.min_layer_cap.clamp(TOP_K, NUM_EXPERTS);
        cfg.ewma_alpha_q16 = cfg.ewma_alpha_q16.clamp(655, Q16_ONE);
        cfg.accept_alpha_q16 = cfg.accept_alpha_q16.clamp(655, Q16_ONE);
        cfg.init_p_cold_q16 = cfg.init_p_cold_q16.min(Q16_ONE);
        cfg.init_accept_q16 = cfg.init_accept_q16.clamp(3_277, 64_225); // [0.05, 0.98]
        Self {
            p_cold_ewma_q16: cfg.init_p_cold_q16,
            accept_acc_q16: cfg.init_accept_q16,
            accept_rej_q16: Q16_ONE - cfg.init_accept_q16,
            accept_prob_q16: cfg.init_accept_q16,
            has_observed_misses: false,
            last_active_reqs: 0,
            last_chosen_k: cfg.base_max_k,
            steps_since_drop: cfg.step_up_cooldown_steps,
            steps_since_draft: 0,
            k0_probe: false,
            probe_from_id: 0,
            total_steps: 0,
            total_lookups: 0,
            total_misses: 0,
            cfg,
        }
    }

    pub fn config(&self) -> DynamicKConfig {
        self.cfg
    }

    pub fn update_resident_caps(&mut self, avg_cap: u32, min_layer_cap: u32) {
        self.cfg.avg_resident_cap = avg_cap.clamp(1, NUM_EXPERTS);
        self.cfg.min_layer_cap = min_layer_cap.clamp(TOP_K, NUM_EXPERTS);
    }

    pub fn p_cold_ewma_q16(&self) -> u32 {
        self.p_cold_ewma_q16
    }

    pub fn accept_prob_q16(&self) -> u32 {
        self.accept_prob_q16
    }

    pub fn last_chosen_k(&self) -> u32 {
        self.last_chosen_k
    }

    /// Observe deterministic step outcomes (identical on every rank!).
    /// Uses truncated-geometric MLE in pure integer Q16 arithmetic.
    pub fn observe_step(
        &mut self,
        telemetry: PagingTelemetry,
        step_accepted_draft: u32,
        step_proposed_draft: u32,
        active_reqs: u32,
        explicit_rejects: Option<u32>,
    ) {
        self.total_steps = self.total_steps.saturating_add(1);
        self.steps_since_drop = self.steps_since_drop.saturating_add(1).min(1_000_000);
        if step_proposed_draft > 0 || self.k0_probe {
            self.steps_since_draft = 0;
        } else {
            self.steps_since_draft = self.steps_since_draft.saturating_add(1).min(1_000_000);
        }
        if self.k0_probe && step_accepted_draft == 0 {
            self.probe_from_id = self.probe_from_id.wrapping_add(1);
        }
        self.k0_probe = false;

        let lookups = telemetry.layer_hits as u64 + telemetry.layer_misses as u64;
        if lookups > 0 {
            let misses = (telemetry.layer_misses as u64).min(lookups);
            self.total_lookups = self.total_lookups.saturating_add(lookups);
            self.total_misses = self.total_misses.saturating_add(misses);
            let inst_q16 = ((misses * Q16_ONE as u64) / lookups) as u32;
            if !self.has_observed_misses {
                self.p_cold_ewma_q16 = inst_q16;
                self.has_observed_misses = true;
            } else {
                let a = self.cfg.ewma_alpha_q16 as u64;
                let blended = (a * inst_q16 as u64 + (Q16_ONE as u64 - a) * self.p_cold_ewma_q16 as u64)
                    / Q16_ONE as u64;
                self.p_cold_ewma_q16 = (blended as u32).min(Q16_ONE);
            }
        }

        if step_proposed_draft > 0 {
            let acc = step_accepted_draft.min(step_proposed_draft);
            let reqs = active_reqs.clamp(1, step_proposed_draft);
            let rej = match explicit_rejects {
                Some(r) => r.min(reqs),
                None if acc < step_proposed_draft => (step_proposed_draft - acc).min(reqs),
                None => 0,
            };
            let acc_per_req_q16 = ((acc as u64 * Q16_ONE as u64) / reqs as u64) as u64;
            let rej_per_req_q16 = ((rej as u64 * Q16_ONE as u64) / reqs as u64) as u64;
            let a = self.cfg.accept_alpha_q16 as u64;
            let inv_a = Q16_ONE as u64 - a;
            self.accept_acc_q16 = ((a * acc_per_req_q16 + inv_a * self.accept_acc_q16 as u64)
                / Q16_ONE as u64)
                .min(u32::MAX as u64) as u32;
            self.accept_rej_q16 = ((a * rej_per_req_q16 + inv_a * self.accept_rej_q16 as u64)
                / Q16_ONE as u64)
                .min(u32::MAX as u64) as u32;
            let denom = self.accept_acc_q16 as u64 + self.accept_rej_q16 as u64;
            if denom > 0 {
                let ratio = ((self.accept_acc_q16 as u64 * Q16_ONE as u64) / denom) as u32;
                self.accept_prob_q16 = ratio.clamp(3_277, 64_225);
            }
        }
    }

    fn evaluate_candidate(&self, active_reqs: u32, k: u32) -> (u64, u64, u64) {
        let m = active_reqs.saturating_mul(k + 1);
        let (ver_us, cold_q16) = verify_step_us(&self.cfg, m, active_reqs, self.p_cold_ewma_q16);
        let d_us = draft_step_us(&self.cfg, active_reqs, k);
        let step_us = ver_us.saturating_add(d_us).max(1);
        let emit_q16 = (active_reqs as u64).saturating_mul(expected_emit_q16(self.accept_prob_q16, k));
        // Tokens per 1,000 seconds = (emit_q16 * 1_000_000_000) / (Q16_ONE * step_us)
        // Compute in u128 to prevent any overflow.
        let tok_per_ks =
            ((emit_q16 as u128 * 1_000_000_000u128) / (Q16_ONE as u128 * step_us as u128)) as u64;
        (cold_q16, step_us, tok_per_ks)
    }

    /// Deterministically select speculative depth `K` for the next decode step.
    pub fn choose_k(&mut self, active_reqs: u32, req_max_k: u32) -> DynamicKDecision {
        let ceiling_k = self.cfg.base_max_k.min(req_max_k).min(MAX_SPEC_K);
        self.choose_k_with_ceiling(active_reqs, ceiling_k)
    }

    /// Candidate-90 + `C=1` `5 -> 7 -> 8` (`Slots::DRAFTED = 8`) batch-gated dynamic depth selection:
    /// - When `active_reqs > 2`, caps ceiling strictly at `USUAL_DRAFT_DEPTH` (`<= 5`), keeping
    ///   `C = 3..=8` inside the 24..48-row CUDA-graph / MoE tiers.
    /// - When `active_reqs <= 2` and `consecutive_full_accepts >= 2`, unlocks `LONG_DRAFT_DEPTH` (`7`).
    /// - When `active_reqs == 1` and `consecutive_full_accepts >= 3`, unlocks `STREAK_MAX_DEPTH` (`8`,
    ///   `1 + 8 = 9 <= Slots::UNSURE`, zero extra KV slots).
    pub fn choose_k_batch_gated(
        &mut self,
        active_reqs: u32,
        consecutive_full_accepts: u32,
        req_max_k: u32,
    ) -> DynamicKDecision {
        let gated_ceiling = c1_streak_draft_depth(
            active_reqs,
            consecutive_full_accepts,
            req_max_k.min(MAX_SPEC_K),
        );
        self.choose_k_with_ceiling(active_reqs, gated_ceiling)
    }

    fn choose_k_with_ceiling(&mut self, active_reqs: u32, ceiling_k: u32) -> DynamicKDecision {
        let max_m = self.cfg.min_layer_cap / TOP_K;
        if active_reqs == 0 {
            return DynamicKDecision {
                chosen_k: 0,
                verify_rows_m: 0,
                ewma_p_cold_q16: self.p_cold_ewma_q16,
                expected_cold_per_layer_q16: 0,
                predicted_step_us: 0,
                predicted_tok_per_ks: 0,
                clamped_by_layer_cap: false,
                held_by_hysteresis: false,
                k0_probe: false,
                needs_scratch_subpass: false,
                max_reqs_per_pass: max_m,
            };
        }

        let (max_allowed_k, clamped_cap, needs_subpass) = if self.cfg.enforce_single_pass_cap {
            single_pass_k_cap(active_reqs, self.cfg.min_layer_cap, ceiling_k)
        } else {
            (ceiling_k, false, false)
        };

        let min_k_floor = if active_reqs <= 2 && self.cfg.min_k_low_c > 0 {
            self.cfg.min_k_low_c.min(max_allowed_k)
        } else {
            0
        };

        let mut cands = [0u32; 8];
        let mut nc = 0usize;
        let push_unique = |cands: &mut [u32; 8], nc: &mut usize, kv: u32| {
            if kv > max_allowed_k || kv < min_k_floor {
                return;
            }
            if cands[..*nc].contains(&kv) {
                return;
            }
            if *nc < cands.len() {
                cands[*nc] = kv;
                *nc += 1;
            }
        };
        push_unique(&mut cands, &mut nc, max_allowed_k);
        for kv in K_LADDER {
            push_unique(&mut cands, &mut nc, kv);
        }
        if nc == 0 {
            push_unique(&mut cands, &mut nc, min_k_floor);
        }

        let mut best_k = 0u32;
        let mut best_score = 0u64;
        let mut best_cold = 0u64;
        let mut best_us = 0u64;
        let mut best_tpks = 0u64;

        let mut have_prev = false;
        let mut prev_score = 0u64;
        let mut prev_cold = 0u64;
        let mut prev_us = 0u64;
        let mut prev_tpks = 0u64;

        for &kv in &cands[..nc] {
            let (cold_q16, step_us, tpks) = self.evaluate_candidate(active_reqs, kv);
            let mut score = tpks;
            let linear_x100 =
                (expert_draws_x100(active_reqs, active_reqs * kv) * self.p_cold_ewma_q16 as u64)
                    / Q16_ONE as u64;
            if active_reqs <= 2
                && kv == max_allowed_k
                && linear_x100 <= 150
                && (self.cfg.split_row_limit == 0 || active_reqs * (kv + 1) <= self.cfg.split_row_limit)
            {
                score = score.saturating_mul(108) / 100;
            }
            if active_reqs >= 4 && kv > 0 && linear_x100 > 250 {
                let excess_x100 = linear_x100 - 250;
                // Divide by (1 + 0.06 * excess) in integer arithmetic.
                score = (score.saturating_mul(10_000)) / (10_000 + 6 * excess_x100);
            }

            if active_reqs == self.last_active_reqs && kv == self.last_chosen_k {
                have_prev = true;
                prev_score = score;
                prev_cold = cold_q16;
                prev_us = step_us;
                prev_tpks = tpks;
            }

            if score > best_score || (score == best_score && kv < best_k) {
                best_k = kv;
                best_score = score;
                best_cold = cold_q16;
                best_us = step_us;
                best_tpks = tpks;
            }
        }

        // Hysteresis: stepping DOWN is immediate; stepping UP requires cooldown + margin.
        let mut held_hyst = false;
        if have_prev && best_k > self.last_chosen_k {
            let cooldown_blocked = self.steps_since_drop < self.cfg.step_up_cooldown_steps;
            let required_score =
                (prev_score as u128 * (10_000u128 + self.cfg.hysteresis_bps as u128) / 10_000u128) as u64;
            let margin_blocked = best_score < required_score;
            if cooldown_blocked || margin_blocked {
                best_k = self.last_chosen_k;
                best_cold = prev_cold;
                best_us = prev_us;
                best_tpks = prev_tpks;
                held_hyst = true;
            }
        }

        if active_reqs == self.last_active_reqs && best_k < self.last_chosen_k {
            self.steps_since_drop = 0;
        }
        self.last_active_reqs = active_reqs;
        self.last_chosen_k = best_k;

        // K=0 probe liveness: never stay stuck permanently at K=0 after a stretch of rejects.
        self.k0_probe = best_k == 0
            && max_allowed_k > 0
            && self.cfg.k0_probe_steps > 0
            && self.steps_since_draft + 1 >= self.cfg.k0_probe_steps;
        if self.k0_probe {
            best_k = 1;
            held_hyst = false;
            let (c, u, t) = self.evaluate_candidate(active_reqs, 1);
            best_cold = c;
            best_us = u;
            best_tpks = t;
        }

        DynamicKDecision {
            chosen_k: best_k,
            verify_rows_m: active_reqs.saturating_mul(best_k + 1),
            ewma_p_cold_q16: self.p_cold_ewma_q16,
            expected_cold_per_layer_q16: best_cold,
            predicted_step_us: best_us,
            predicted_tok_per_ks: best_tpks,
            clamped_by_layer_cap: clamped_cap,
            held_by_hysteresis: held_hyst,
            k0_probe: self.k0_probe,
            needs_scratch_subpass: needs_subpass,
            max_reqs_per_pass: max_m,
        }
    }

    /// Lone-request depth cap (`lone_request_depth_cap` in `ds41_tp2_dynamic_k.hpp`):
    /// At `C=1` with `T>0` and `c1_planner_depth=true`, allows up to K=8 when `chosen_k > 0`.
    pub fn lone_request_depth_cap(&self, decision: &DynamicKDecision, temperature_nonzero: bool) -> u32 {
        let planned = decision.chosen_k;
        if !self.cfg.c1_planner_depth || !temperature_nonzero || planned == 0 || decision.k0_probe {
            return planned;
        }
        let mut rows = decision.max_reqs_per_pass;
        if self.cfg.split_row_limit > 0 {
            rows = rows.min(self.cfg.split_row_limit);
        }
        planned.max(rows.saturating_sub(1)).min(MAX_SPEC_K)
    }

    /// Canonical lockstep digest across ranks (identical inputs -> bit-identical u64).
    pub fn digest_u64(&self) -> u64 {
        let mut h = FNV_OFFSET;
        h = fnv_u32(h, self.cfg.world.as_u32());
        h = fnv_u32(h, self.cfg.base_max_k);
        h = fnv_u32(h, self.cfg.avg_resident_cap);
        h = fnv_u32(h, self.cfg.min_layer_cap);
        h = fnv_u32(h, self.p_cold_ewma_q16);
        h = fnv_u32(h, self.accept_prob_q16);
        h = fnv_u32(h, self.accept_acc_q16);
        h = fnv_u32(h, self.accept_rej_q16);
        h = fnv_u32(h, self.last_active_reqs);
        h = fnv_u32(h, self.last_chosen_k);
        h = fnv_u32(h, self.steps_since_drop);
        h = fnv_u32(h, self.steps_since_draft);
        h = fnv_u32(h, u32::from(self.k0_probe) | (u32::from(self.has_observed_misses) << 1));
        h = fnv_u64(h, self.probe_from_id);
        h = fnv_u64(h, self.total_steps);
        h = fnv_u64(h, self.total_lookups);
        fnv_u64(h, self.total_misses)
    }
}

/// Multi-user marginal-gain knapsack stream input (integer Q16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KnapsackStreamInput {
    pub request_id: u64,
    pub slot_id: u32,
    pub accept_prob_q16: u32,
    pub max_k: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KnapsackAllocation {
    pub slot_k: Vec<u32>,
    pub total_verify_rows_m: u32,
    pub max_assigned_k: u32,
    pub clamped_by_layer_cap: bool,
    pub digest_u64: u64,
}

/// Pure-integer lockstep multi-user knapsack K-allocator (`DS41_TP2_KNAPSACK_K`).
pub fn allocate_knapsack_k(
    cfg: &DynamicKConfig,
    streams: &[KnapsackStreamInput],
    p_cold_q16: u32,
    max_verify_rows: u32,
) -> KnapsackAllocation {
    const MIN_MARGINAL_GAIN_Q16: u32 = 2_621; // ~0.04
    const LOW_CONF_P0_Q16: u32 = 16_384; // 0.25

    let n = streams.len();
    if n == 0 {
        return KnapsackAllocation {
            slot_k: Vec::new(),
            total_verify_rows_m: 0,
            max_assigned_k: 0,
            clamped_by_layer_cap: false,
            digest_u64: FNV_OFFSET,
        };
    }
    let c = n as u32;
    let layer_row_cap = if cfg.enforce_single_pass_cap {
        cfg.min_layer_cap / TOP_K
    } else {
        max_verify_rows
    };
    let m_cap = max_verify_rows.min(layer_row_cap);
    if c > m_cap {
        let mut h = fnv_u32(FNV_OFFSET, c);
        h = fnv_u32(h, p_cold_q16);
        return KnapsackAllocation {
            slot_k: vec![0; n],
            total_verify_rows_m: c,
            max_assigned_k: 0,
            clamped_by_layer_cap: true,
            digest_u64: h,
        };
    }

    let mut caps = vec![0u32; n];
    let mut marg = vec![[0u32; MAX_SPEC_K as usize]; n];
    for (i, s) in streams.iter().enumerate() {
        let mut cap_i = s.max_k.min(MAX_SPEC_K);
        let p = s.accept_prob_q16.clamp(655, 64_880);
        let mut surv = Q16_ONE;
        for j in 0..cap_i as usize {
            surv = ((surv as u64 * p as u64) / Q16_ONE as u64) as u32;
            marg[i][j] = surv;
        }
        if cap_i > 0 && marg[i][0] < LOW_CONF_P0_Q16 {
            cap_i = cap_i.min(1);
        }
        caps[i] = cap_i;
    }

    let eval_tpks = |ks: &[u32], m_tot: u32, emit_q16: u64| -> (u64, u32) {
        let mut max_k = 0u32;
        let mut drafting = 0u32;
        for &kv in ks {
            if kv > max_k {
                max_k = kv;
            }
            if kv > 0 {
                drafting += 1;
            }
        }
        let (ver_us, _) = verify_step_us(cfg, m_tot, c, p_cold_q16);
        let step_us = ver_us.saturating_add(draft_step_us(cfg, drafting, max_k)).max(1);
        let tpks =
            ((emit_q16 as u128 * 1_000_000_000u128) / (Q16_ONE as u128 * step_us as u128)) as u64;
        (tpks, max_k)
    };

    let mut cur_k = vec![0u32; n];
    let mut cur_m = c;
    let mut cur_emit_q16 = (c as u64) * (Q16_ONE as u64);
    let (mut best_tpks, mut best_max_k) = eval_tpks(&cur_k, cur_m, cur_emit_q16);
    let mut best_k = cur_k.clone();
    let mut best_m = cur_m;

    while cur_m < m_cap {
        let mut pick: Option<usize> = None;
        let mut best_gain = 0u32;
        for i in 0..n {
            if cur_k[i] >= caps[i] {
                continue;
            }
            let g = marg[i][cur_k[i] as usize];
            if g < MIN_MARGINAL_GAIN_Q16 {
                continue;
            }
            let better = match pick {
                None => true,
                Some(p) => g > best_gain || (g == best_gain && streams[i].request_id < streams[p].request_id),
            };
            if better {
                best_gain = g;
                pick = Some(i);
            }
        }
        let Some(idx) = pick else { break };
        cur_k[idx] += 1;
        cur_m += 1;
        cur_emit_q16 += best_gain as u64;
        let (tpks, mk) = eval_tpks(&cur_k, cur_m, cur_emit_q16);
        if tpks > best_tpks {
            best_tpks = tpks;
            best_max_k = mk;
            best_k = cur_k.clone();
            best_m = cur_m;
        }
    }

    let clamped = best_m == layer_row_cap
        && (0..n).any(|i| best_k[i] < caps[i] && marg[i][best_k[i] as usize] >= MIN_MARGINAL_GAIN_Q16);
    let mut h = fnv_u32(FNV_OFFSET, best_m);
    h = fnv_u32(h, best_max_k);
    for &kv in &best_k {
        h = fnv_u32(h, kv);
    }
    h = fnv_u32(h, p_cold_q16);
    KnapsackAllocation {
        slot_k: best_k,
        total_verify_rows_m: best_m,
        max_assigned_k: best_max_k,
        clamped_by_layer_cap: clamped,
        digest_u64: h,
    }
}

// ============================================================================
// 3. Prompt-Lookup Decoding (PLD up to K=8 on TP2/TP3/TP4, K=5 on TP1)
// ============================================================================

/// A copy proposal and the length of its initial context match.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PldProposal {
    pub tokens: Vec<u32>,
    pub match_len: u32,
}

impl PldProposal {
    /// Static C=1 eligibility thresholds from v0.19 ds41_c1_adaptive_depth.hpp.
    /// Use the final length after budget and turn-boundary clipping. This gate
    /// is independent of cost estimates, confidence calibration and timing.
    pub fn into_strict_copy(self, target: u32) -> Vec<u32> {
        let min_match = if self.tokens.len() < target as usize { 8 } else { 6 };
        if self.tokens.len() >= 3 && self.match_len >= min_match {
            self.tokens
        } else {
            Vec::new()
        }
    }
}

/// Candidate-90 PLD copy-draft cap by world size (`tp_exec/src/lib.rt::pld_copy_max_drafts`):
/// `5` initially, unlocking up to `23` on TP2–TP4 (`15` on TP1) once the previous copy held 100%.
pub const fn pld_copy_max_drafts(world: WorldSize, prev_copy_full_hit: bool) -> u32 {
    if !prev_copy_full_hit {
        return USUAL_DRAFT_DEPTH;
    }
    match world {
        WorldSize::One => TP1_COPY_DRAFTS_MAX,
        WorldSize::Two | WorldSize::Three | WorldSize::Four => TP2_COPY_DRAFTS_MAX,
    }
}

/// Per-request Prompt-Lookup Decoding index supporting Candidate-90 copy caps
/// (`copy_drafts_max_drafts = 23` on TP2–TP4, `15` on TP1).
#[derive(Clone, Debug)]
pub struct PldPlanner {
    history: Vec<u32>,
    world: WorldSize,
    prev_copy_full_hit: bool,
}

impl PldPlanner {
    pub fn new(world: WorldSize) -> Self {
        Self { history: Vec::new(), world, prev_copy_full_hit: false }
    }

    pub fn append(&mut self, token: u32) {
        self.history.push(token);
        // Keep last 65,536 tokens (matching `copies` / `drafts` window).
        if self.history.len() > 65_536 {
            let excess = self.history.len() - 65_536;
            self.history.drain(..excess);
        }
    }

    pub fn append_slice(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.append(t);
        }
    }

    pub fn truncate_to(&mut self, len: usize) {
        self.history.truncate(len);
    }

    pub fn observe_pld_outcome(&mut self, proposed: u32, accepted: u32) {
        self.prev_copy_full_hit = proposed > 0 && accepted >= proposed;
    }

    /// Current PLD K cap: `5` normally, up to `23` on TP2/TP3/TP4 (`15` on TP1) when previous copy held 100%.
    pub const fn max_k(&self) -> u32 {
        pld_copy_max_drafts(self.world, self.prev_copy_full_hit)
    }

    /// Propose up to `room.min(self.max_k())` continuation tokens matching the latest 4-gram
    /// (requiring at least `min_match = 4` tokens matched).
    pub fn propose(&self, room: u32) -> PldProposal {
        const MIN_MATCH: usize = 4;
        let want = room.min(self.max_k()) as usize;
        if want == 0 || self.history.len() < MIN_MATCH + 1 {
            return PldProposal::default();
        }
        let n = self.history.len();
        let needle = &self.history[n - MIN_MATCH..n];
        // Scan backwards for the most recent matching suffix (preferring longer matches).
        let mut best_end: Option<usize> = None;
        let mut best_match = 0usize;
        for end in (MIN_MATCH..n).rev() {
            if &self.history[end - MIN_MATCH..end] != needle {
                continue;
            }
            if end >= n {
                continue;
            }
            let mut m = MIN_MATCH;
            while m < 64 && m < end && m < n && self.history[end - 1 - m] == self.history[n - 1 - m] {
                m += 1;
            }
            if m > best_match {
                best_match = m;
                best_end = Some(end);
            }
        }
        let Some(end) = best_end else {
            return PldProposal::default();
        };
        let avail = (n - end).min(want);
        PldProposal {
            tokens: self.history[end..end + avail].to_vec(),
            match_len: best_match as u32,
        }
    }
}

// ============================================================================
// 4. Shared G16 Draft LM Head Policy (`DS41_DSPARK_HEAD_G16` + `BF16_REFINE`)
// ============================================================================

/// Shared G16 head constants (`include/ds41_dspark_head_g16.hpp`).
pub const G16_MAX_ROWS: u32 = 56;
pub const G16_CAP_SMALL: u32 = 128;
pub const G16_CAP_MID: u32 = 96;
pub const G16_CAP_WIDE: u32 = 64;
pub const G16_MAX_SMEM_BYTES: usize = 99 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedG16HeadPlan {
    pub enabled: bool,
    pub refine_from_bf16: bool,
    pub vocab_local: u32,
    pub tile_rows: u32,
    pub refine_cap: u32,
    pub scan_smem_bytes: usize,
    pub saved_mib_per_rank: u32,
}

impl SharedG16HeadPlan {
    pub const fn supported_vocab_shard(vocab_local: u32) -> bool {
        matches!(vocab_local, 129_280 | 64_640 | 43_104 | 43_072 | 32_320)
    }

    pub const fn refine_cap_for_rows(rows: u32) -> u32 {
        if rows <= 8 {
            G16_CAP_SMALL
        } else if rows <= 16 {
            G16_CAP_MID
        } else {
            G16_CAP_WIDE
        }
    }

    pub const fn tile_rows_for(rows: u32) -> u32 {
        if rows <= 8 { 8 } else { rows.div_ceil(16) * 16 }
    }

    pub const fn scan_smem_for(tile: u32) -> usize {
        let row_bytes = (HIDDEN as usize) * 2; // BF16
        if tile <= 16 {
            row_bytes * 8
        } else {
            let parts = if tile <= 48 { 5 } else { 10 };
            (row_bytes / parts) * (tile as usize)
        }
    }

    /// Maximum streams per draft batch when refining from BF16 without allocating an extra INT8 copy.
    pub const fn streams_without_int8_copy(streams: u32, rows_per_stream: u32) -> u32 {
        if rows_per_stream == 0 {
            return streams;
        }
        let fit = G16_MAX_ROWS / rows_per_stream;
        let min_fit = if fit > 1 { fit } else { 1 };
        if streams < min_fit { streams } else { min_fit }
    }

    /// Decide whether the shared G16 head can be launched for `(world, rank, rows, save_draft_logits)`.
    pub const fn plan(world: WorldSize, rank: u32, rows: u32, save_draft_logits: bool) -> Self {
        let vr = world.vocab_range(rank);
        let vocab_local = vr.end - vr.start;
        let default_on = world.uses_nvme_offload();
        let can = !save_draft_logits
            && rows >= 1
            && rows <= G16_MAX_ROWS
            && Self::supported_vocab_shard(vocab_local);
        let tile = Self::tile_rows_for(if rows == 0 { 1 } else { rows });
        let saved_mib_per_rank = match world {
            WorldSize::One => 562,
            WorldSize::Two => 281,
            WorldSize::Three => 187,
            WorldSize::Four => 141,
        };
        Self {
            enabled: default_on && can,
            refine_from_bf16: default_on && can,
            vocab_local,
            tile_rows: tile,
            refine_cap: Self::refine_cap_for_rows(rows),
            scan_smem_bytes: Self::scan_smem_for(tile),
            saved_mib_per_rank,
        }
    }
}

// ============================================================================
// 5. Lossless Greedy Speculative Verification (1:1 with `tp_exec/src/lib.rt`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    End,
    Length,
    Fault,
}

/// Verified outcome for one slot in a speculative decode step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyOutcome {
    /// Accepted + correction/bonus tokens emitted this step (strictly identical to K=0 greedy).
    pub emitted: Vec<u32>,
    /// Number of speculative rows to retain in KV/Engram/drafter (`0` on Fault rollback).
    pub kept_rows: u32,
    /// Number of draft tokens accepted (before the final correction/bonus token).
    pub accepted_drafts: u32,
    pub reason: Option<StopReason>,
}

/// Stamp `DEAD_ROW_SENTINEL` onto any pruned rows (`r > last_live_k`) and run
/// lossless greedy verification strictly on `0..=last_live_k`.
///
/// Matches `tp_exec/src/lib.rt::verify_greedy` 1:1:
/// - `target_winners[0]` is target output for the root/anchor token;
/// - `target_winners[r]` (`1 <= r <= k`) is target output after `drafts[0..r]`;
/// - `None` or `Some(DEAD_ROW_SENTINEL)` represents a faulted or pruned row.
pub fn verify_speculative_greedy(
    drafts: &[u32],
    target_winners: &[Option<u32>],
    last_live_k: u32,
    eos: Option<u32>,
    max_left: usize,
) -> Result<VerifyOutcome> {
    if max_left == 0 {
        return Err(err("verify_speculative_greedy requires max_left > 0"));
    }
    let k = u32::try_from(drafts.len()).map_err(|_| err("draft count exceeds u32"))?;
    let live_k = last_live_k.min(k);
    if target_winners.len() <= live_k as usize {
        return Err(err(format!(
            "target_winners len {} too short for live_k {}",
            target_winners.len(),
            live_k
        )));
    }

    let mut emitted = Vec::with_capacity((live_k as usize + 1).min(max_left));
    let mut accepted_drafts = 0u32;

    for row in 0..=live_k as usize {
        let Some(tok) = target_winners[row] else {
            return Ok(VerifyOutcome {
                emitted: Vec::new(),
                kept_rows: 0,
                accepted_drafts: 0,
                reason: Some(StopReason::Fault),
            });
        };
        if tok == DEAD_ROW_SENTINEL || tok >= VOCABULARY {
            return Ok(VerifyOutcome {
                emitted: Vec::new(),
                kept_rows: 0,
                accepted_drafts: 0,
                reason: Some(StopReason::Fault),
            });
        }
        emitted.push(tok);
        if eos == Some(tok) {
            let kept = u32::try_from(emitted.len()).map_err(|_| err("emitted overflow"))?;
            return Ok(VerifyOutcome {
                emitted,
                kept_rows: kept,
                accepted_drafts,
                reason: Some(StopReason::End),
            });
        }
        if emitted.len() >= max_left {
            let kept = u32::try_from(emitted.len()).map_err(|_| err("emitted overflow"))?;
            return Ok(VerifyOutcome {
                emitted,
                kept_rows: kept,
                accepted_drafts,
                reason: Some(StopReason::Length),
            });
        }
        if row == live_k as usize {
            // Bonus token at the end of the live prefix.
            let kept = u32::try_from(emitted.len()).map_err(|_| err("emitted overflow"))?;
            return Ok(VerifyOutcome {
                emitted,
                kept_rows: kept,
                accepted_drafts,
                reason: None,
            });
        }
        if tok != drafts[row] {
            // Mismatch: emit correction token and stop; rejected suffix is never read.
            let kept = u32::try_from(emitted.len()).map_err(|_| err("emitted overflow"))?;
            return Ok(VerifyOutcome {
                emitted,
                kept_rows: kept,
                accepted_drafts,
                reason: None,
            });
        }
        accepted_drafts += 1;
    }

    unreachable!("loop always terminates at row == live_k")
}

/// Pure K=0 sequential greedy reference decode over a deterministic target model.
pub fn run_k0_reference(
    model: &impl Fn(&[u32]) -> Option<u32>,
    history: &[u32],
    eos: Option<u32>,
    max_tokens: usize,
) -> (Vec<u32>, Option<StopReason>) {
    let mut seq = history.to_vec();
    let mut out = Vec::new();
    while out.len() < max_tokens {
        let Some(tok) = model(&seq) else {
            return (out, Some(StopReason::Fault));
        };
        if tok >= VOCABULARY {
            return (out, Some(StopReason::Fault));
        }
        out.push(tok);
        seq.push(tok);
        if eos == Some(tok) {
            return (out, Some(StopReason::End));
        }
    }
    (out, Some(StopReason::Length))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dead_rows_tau_monotone_and_fails_safe_on_invalid_confs() {
        let cfg = DeadRowsConfig::for_world(WorldSize::Two);
        // High confidences stay alive; sudden drop prunes tail strictly.
        let confs = [60_000, 58_000, 10_000, 64_000, 64_000];
        let plan = compute_dead_rows_plan_q16(&confs, cfg, 0, false);
        assert_eq!(plan.k_in, 5);
        assert_eq!(plan.last_live_k, 2);
        assert_eq!(plan.pruned_rows, 3);
        assert!(!plan.is_row_dead(0));
        assert!(!plan.is_row_dead(1));
        assert!(!plan.is_row_dead(2));
        assert!(plan.is_row_dead(3));
        assert!(plan.is_row_dead(4));
        assert!(plan.is_row_dead(5));

        // Invalid confidence (> Q16_ONE) fails safe -> keeps all rows alive.
        let bad = [60_000, Q16_ONE + 1, 100];
        let safe = compute_dead_rows_plan_q16(&bad, cfg, 32_768, false);
        assert_eq!(safe.last_live_k, 3);
        assert_eq!(safe.pruned_rows, 0);

        // Stream-prices bypass when !from_user.
        let bypassed = compute_dead_rows_plan_q16(&confs, cfg, 32_768, true);
        assert_eq!(bypassed.last_live_k, 5);
        assert_eq!(bypassed.pruned_rows, 0);
    }

    #[test]
    fn dynamic_k_throttles_under_cold_misses_and_probes_out_of_k0() {
        let mut g0 = DynamicKGovernor::new(DynamicKConfig::for_world(WorldSize::Two));
        let mut g1 = DynamicKGovernor::new(DynamicKConfig::for_world(WorldSize::Two));

        // Warm C=1 -> keeps K=5.
        let d_warm = g0.choose_k(1, 5);
        let d_warm1 = g1.choose_k(1, 5);
        assert_eq!(d_warm, d_warm1);
        assert_eq!(d_warm.chosen_k, 5);
        assert_eq!(g0.digest_u64(), g1.digest_u64());

        // Heavy C=8 with 60% cold misses -> throttles K down and respects single-pass cap (M*6 <= 192 -> M <= 32).
        for _ in 0..10 {
            let t = PagingTelemetry::from_counts(40, 60);
            g0.observe_step(t, 1, 8, 8, None);
            g1.observe_step(t, 1, 8, 8, None);
        }
        let d_cold = g0.choose_k(8, 5);
        assert_eq!(d_cold, g1.choose_k(8, 5));
        assert!(d_cold.verify_rows_m * TOP_K <= g0.config().min_layer_cap);
        assert!(d_cold.chosen_k < 5);

        // Force low acceptance + high cold misses until K=0, then verify k0_probe fires at step 16!
        let mut g_probe = DynamicKGovernor::new(DynamicKConfig::for_world(WorldSize::One));
        for _ in 0..20 {
            g_probe.observe_step(PagingTelemetry::from_counts(10, 90), 0, 1, 4, Some(4));
        }
        let mut saw_k0 = false;
        let mut saw_probe = false;
        for _ in 0..25 {
            let dec = g_probe.choose_k(4, 5);
            if dec.chosen_k == 0 {
                saw_k0 = true;
            }
            if dec.k0_probe {
                saw_probe = true;
                assert_eq!(dec.chosen_k, 1);
                break;
            }
            g_probe.observe_step(PagingTelemetry::from_counts(10, 90), 0, 0, 4, None);
        }
        assert!(saw_k0 && saw_probe, "expected K=0 followed by k0_probe liveness trigger");
    }

    #[test]
    fn knapsack_allocator_is_lockstep_deterministic_and_respects_layer_cap() {
        let cfg = DynamicKConfig::for_world(WorldSize::Two); // min_layer_cap=192 => M <= 32
        let streams: Vec<_> = (0..8u64)
            .map(|id| KnapsackStreamInput {
                request_id: id + 1,
                slot_id: id as u32,
                accept_prob_q16: if id < 4 { 58_000 } else { 20_000 },
                max_k: 5,
            })
            .collect();
        let a = allocate_knapsack_k(&cfg, &streams, 6_554, 64);
        let b = allocate_knapsack_k(&cfg, &streams, 6_554, 64);
        assert_eq!(a, b);
        assert!(a.total_verify_rows_m * TOP_K <= cfg.min_layer_cap);
        // High-acceptance streams receive at least as many drafts as low-acceptance streams.
        assert!(a.slot_k[0] >= a.slot_k[7]);
    }

    #[test]
    fn strict_copy_requires_three_tokens_and_a_stronger_partial_match() {
        let copy = |match_len, count, target| {
            PldProposal { tokens: vec![42; count], match_len }.into_strict_copy(target)
        };
        assert!(copy(16, 2, 2).is_empty());
        assert!(copy(5, 5, 5).is_empty());
        assert_eq!(copy(6, 3, 3), vec![42; 3]);
        assert!(copy(7, 4, 5).is_empty());
        assert_eq!(copy(8, 3, 5), vec![42; 3]);
    }

    #[test]
    fn pld_copy_drafts_max_23_tp2_and_15_tp1() {
        for world in WorldSize::ALL {
            let mut pld = PldPlanner::new(world);
            // Repeating 32-token pattern so 4-gram suffix matches with >= 24 continuation tokens.
            let pattern: Vec<u32> = (1000..1032).collect();
            pld.append_slice(&pattern);
            pld.append_slice(&pattern[..4]);
            let p1 = pld.propose(24);
            assert_eq!(p1.tokens.len(), 5);
            assert_eq!(p1.tokens, pattern[4..9]);

            pld.observe_pld_outcome(5, 5);
            let p2 = pld.propose(24);
            let expected_len = if world == WorldSize::One {
                TP1_COPY_DRAFTS_MAX as usize
            } else {
                TP2_COPY_DRAFTS_MAX as usize
            };
            assert_eq!(p2.tokens.len(), expected_len);
            assert_eq!(p2.tokens, pattern[4..4 + expected_len]);

            // Caller-supplied room=8 still clamps cleanly (e.g., the `DRAFTED` cap).
            let p_clamped = pld.propose(8);
            assert_eq!(p_clamped.tokens.len(), 8);
            assert_eq!(p_clamped.tokens, pattern[4..12]);
        }
    }

    #[test]
    fn dead_rows_default_tau_is_025_tp2_and_030_tp1() {
        let tp2 = DeadRowsConfig::for_world(WorldSize::Two);
        assert!(tp2.enabled);
        assert_eq!(tp2.tau_q16, TP2_DEAD_ROWS_TAU_Q16);
        assert_eq!(tp2.tau_q16, 16_384);

        let tp1 = DeadRowsConfig::for_world(WorldSize::One);
        assert!(tp1.enabled);
        assert_eq!(tp1.tau_q16, TP1_DEAD_ROWS_TAU_Q16);
        assert_eq!(tp1.tau_q16, 19_661);

        for w in [WorldSize::Three, WorldSize::Four] {
            let c = DeadRowsConfig::for_world(w);
            assert!(!c.enabled);
            assert_eq!(c.tau_q16, 0);
        }
    }

    #[test]
    fn batch_gated_draft_depth_promotes_5_to_7_only_for_low_batch_and_fits_48_rows() {
        let mut tracker = SlotDraftDepthTracker::new();
        // Before 2 full accepts, stays at 5 even at C=1.
        assert_eq!(tracker.next_depth(1, 7), 5);
        tracker.observe(5, 5);
        assert_eq!(tracker.consecutive_full_accepts(), 1);
        assert_eq!(tracker.next_depth(1, 7), 5);
        // After 2 consecutive full accepts, promotes to 7 for C=1..=2, stays <=5 for C>=3!
        tracker.observe(5, 5);
        assert_eq!(tracker.consecutive_full_accepts(), 2);
        assert_eq!(tracker.next_depth(1, 7), 7);
        assert_eq!(tracker.next_depth(2, 7), 7);
        for c in 3..=16u32 {
            assert_eq!(tracker.next_depth(c, 7), 5, "C={c} must stay capped at 5");
        }
        // Exhaustively verify fast 48-row graph fit for all C=1..=8 and all streaks.
        for c in 1..=MAX_CONCURRENT_FAST_SLOTS {
            for streak in 0..=4u32 {
                let d = batch_gated_draft_depth(c, streak, LONG_DRAFT_DEPTH);
                assert!(c * (d + 1) <= MAX_FAST_DECODE_ROWS, "C={c} depth={d} exceeded 48 rows");
            }
        }
        // Third full accept (7/7) promotes C=1 to K=8 (1+8=9 <= Slots::UNSURE), while C=2 stays <=7 and C>=3 <=5!
        tracker.observe(7, 7);
        assert_eq!(tracker.consecutive_full_accepts(), 3);
        assert_eq!(tracker.next_depth(1, 8), 8);
        assert_eq!(tracker.next_depth(2, 8), 7);
        assert_eq!(tracker.next_depth(3, 8), 5);

        // High partial accept on promoted depth (6/8 >= 5) holds K=7 instead of crashing to K=5.
        tracker.observe(8, 6);
        assert_eq!(tracker.consecutive_full_accepts(), 2);
        assert_eq!(tracker.next_depth(1, 8), 7);

        // Low accept (< 5) resets the streak back to 5 immediately.
        tracker.observe(7, 4);
        assert_eq!(tracker.consecutive_full_accepts(), 0);
        assert_eq!(tracker.next_depth(1, 8), 5);

        // Governor integration: promotes to 8 at C=1 (streak>=3), 7 at C=2 (streak>=2), strictly <=5 at C=3..=8.
        let mut g = DynamicKGovernor::new(DynamicKConfig::for_world(WorldSize::Two));
        // Warm acceptance (~95%) so 8/7 beat 5 on throughput.
        for _ in 0..10 {
            g.observe_step(PagingTelemetry::from_counts(40, 0), 5, 5, 1, Some(0));
        }
        let d_c1_s2 = g.choose_k_batch_gated(1, 2, 8);
        assert_eq!(d_c1_s2.chosen_k, 7);
        let d_c1_s3 = g.choose_k_batch_gated(1, 3, 8);
        assert_eq!(d_c1_s3.chosen_k, 8);
        assert_eq!(d_c1_s3.verify_rows_m, 9);
        let d_c2 = g.choose_k_batch_gated(2, 3, 8);
        assert_eq!(d_c2.chosen_k, 7);
        for c in 3..=8u32 {
            let d = g.choose_k_batch_gated(c, 5, 7);
            assert!(d.chosen_k <= USUAL_DRAFT_DEPTH, "C={c} promoted to {}", d.chosen_k);
            assert!(d.verify_rows_m <= MAX_FAST_DECODE_ROWS);
        }
    }

    #[test]
    fn differential_batch_gated_and_pld_23_match_k0_greedy() {
        let target_model = |hist: &[u32]| -> Option<u32> {
            let mut h = FNV_OFFSET;
            for &t in hist {
                h = fnv_u32(h, t);
            }
            Some(((h % 16) + 100) as u32)
        };
        let eos = Some(115u32);
        let max_tokens = 64usize;
        for active_reqs in [1u32, 2, 4, 8] {
            let prompt: Vec<u32> = (0..28u32).map(|i| 100 + (active_reqs * 5 + i) % 16).collect();
            let (ref_tokens, ref_reason) = run_k0_reference(&target_model, &prompt, eos, max_tokens);
            let mut history = prompt.clone();
            let mut emitted_all = Vec::new();
            let mut stop_reason = None;
            let mut tracker = SlotDraftDepthTracker::new();
            let mut pld = PldPlanner::new(WorldSize::Two);
            pld.append_slice(&prompt);

            let mut step = 0u32;
            while emitted_all.len() < max_tokens && stop_reason.is_none() {
                let left = max_tokens - emitted_all.len();
                let drafts: Vec<u32> = if step % 2 == 0 {
                    // Up to 23 PLD copy-drafts!
                    let p = pld.propose(TP2_COPY_DRAFTS_MAX);
                    if !p.tokens.is_empty() {
                        p.tokens
                    } else {
                        let k = tracker.next_depth(active_reqs, LONG_DRAFT_DEPTH);
                        if active_reqs > MAX_LONG_REQUESTS {
                            assert!(k <= USUAL_DRAFT_DEPTH);
                        }
                        (0..k).map(|j| 100 + (step + j) % 16).collect()
                    }
                } else {
                    let k = tracker.next_depth(active_reqs, LONG_DRAFT_DEPTH);
                    if active_reqs > MAX_LONG_REQUESTS {
                        assert!(k <= USUAL_DRAFT_DEPTH);
                    }
                    let mut tmp = history.clone();
                    let mut ds = Vec::with_capacity(k as usize);
                    for j in 0..k {
                        let tok = if j < 5 || active_reqs <= 2 {
                            target_model(&tmp).unwrap()
                        } else {
                            100 + (step + j) % 16
                        };
                        ds.push(tok);
                        tmp.push(tok);
                    }
                    ds
                };
                let mut winners = Vec::with_capacity(drafts.len() + 1);
                let mut eval_hist = history.clone();
                for r in 0..=drafts.len() {
                    winners.push(target_model(&eval_hist));
                    if r < drafts.len() {
                        eval_hist.push(drafts[r]);
                    }
                }
                let out = verify_speculative_greedy(&drafts, &winners, drafts.len() as u32, eos, left).unwrap();
                tracker.observe(drafts.len() as u32, out.accepted_drafts);
                pld.observe_pld_outcome(drafts.len() as u32, out.accepted_drafts);
                for &tok in &out.emitted {
                    history.push(tok);
                    pld.append(tok);
                    emitted_all.push(tok);
                }
                stop_reason = out.reason;
                step += 1;
            }
            assert_eq!(emitted_all, ref_tokens, "mismatch at active_reqs={active_reqs}");
            assert_eq!(stop_reason, ref_reason, "reason mismatch at active_reqs={active_reqs}");
        }
    }

    #[test]
    fn shared_g16_head_supports_all_world_sizes_and_bypasses_when_saving_logits() {
        for world in WorldSize::ALL {
            for rank in 0..world.as_u32() {
                let p = SharedG16HeadPlan::plan(world, rank, 8, false);
                assert_eq!(p.enabled, world.uses_nvme_offload());
                assert!(p.scan_smem_bytes <= G16_MAX_SMEM_BYTES);
                assert_eq!(p.refine_cap, G16_CAP_SMALL);

                let disabled_logits = SharedG16HeadPlan::plan(world, rank, 8, true);
                assert!(!disabled_logits.enabled);

                let too_wide = SharedG16HeadPlan::plan(world, rank, G16_MAX_ROWS + 1, false);
                assert!(!too_wide.enabled);
            }
        }
        assert_eq!(SharedG16HeadPlan::streams_without_int8_copy(16, 5), 11);
    }

    #[test]
    fn differential_speculative_verify_matches_k0_greedy_under_dynamic_k_pld_and_dead_rows() {
        // Deterministic pseudo-random target model depending on full token history.
        let target_model = |hist: &[u32]| -> Option<u32> {
            let mut h = FNV_OFFSET;
            for &t in hist {
                h = fnv_u32(h, t);
            }
            Some(((h % 50) + 10) as u32) // small vocab subset so drafts hit/miss/EOS often
        };

        let eos = Some(42u32);
        let max_tokens = 40usize;
        for seed in 0..25u32 {
            let prompt: Vec<u32> = (0..12u32).map(|i| 10 + (seed * 7 + i * 13) % 50).collect();
            let (ref_tokens, ref_reason) = run_k0_reference(&target_model, &prompt, eos, max_tokens);

            // Now run full adaptive speculative decode with varying K (0..=8), PLD, and DEAD_ROWS_TAU!
            let mut history = prompt.clone();
            let mut emitted_all = Vec::new();
            let mut stop_reason = None;
            let mut pld = PldPlanner::new(WorldSize::Two);
            pld.append_slice(&prompt);
            let dead_cfg = DeadRowsConfig::for_world(WorldSize::Two);

            let mut step = 0u32;
            while emitted_all.len() < max_tokens && stop_reason.is_none() {
                let left = max_tokens - emitted_all.len();
                let k = (seed + step) % (MAX_SPEC_K + 1); // cycles K = 0..8
                let drafts: Vec<u32> = if step % 3 == 0 {
                    let prop = pld.propose(k);
                    if !prop.tokens.is_empty() {
                        prop.tokens
                    } else {
                        (0..k).map(|j| 10 + (seed + step + j) % 50).collect()
                    }
                } else {
                    // Mix exact hits and deliberate mismatches.
                    let mut tmp = history.clone();
                    let mut ds = Vec::with_capacity(k as usize);
                    for j in 0..k {
                        let tok = if (step + j) % 2 == 0 {
                            target_model(&tmp).unwrap()
                        } else {
                            10 + (seed + j * 11) % 50
                        };
                        ds.push(tok);
                        tmp.push(tok);
                    }
                    ds
                };

                // Compute dead-rows plan with varying confidences.
                let confs: Vec<u32> = (0..drafts.len())
                    .map(|j| if j % 3 == 2 { 10_000 } else { 58_000 })
                    .collect();
                let dead_plan = compute_dead_rows_plan_q16(&confs, dead_cfg, (step * 4096) % Q16_ONE, false);

                // Compute target winners on live prefix, poison dead rows with DEAD_ROW_SENTINEL!
                let mut winners = Vec::with_capacity(drafts.len() + 1);
                let mut eval_hist = history.clone();
                for r in 0..=drafts.len() {
                    if dead_plan.is_row_dead(r as u32) {
                        winners.push(Some(DEAD_ROW_SENTINEL));
                    } else {
                        winners.push(target_model(&eval_hist));
                    }
                    if r < drafts.len() {
                        eval_hist.push(drafts[r]);
                    }
                }

                let outcome = verify_speculative_greedy(&drafts, &winners, dead_plan.last_live_k, eos, left).unwrap();
                assert_eq!(outcome.kept_rows as usize, outcome.emitted.len());
                pld.observe_pld_outcome(drafts.len() as u32, outcome.accepted_drafts);
                for &tok in &outcome.emitted {
                    history.push(tok);
                    pld.append(tok);
                    emitted_all.push(tok);
                }
                stop_reason = outcome.reason;
                step += 1;
            }

            assert_eq!(emitted_all, ref_tokens, "token mismatch on seed {seed}");
            assert_eq!(stop_reason, ref_reason, "stop reason mismatch on seed {seed}");
        }
    }

    #[test]
    fn fault_in_rejected_suffix_or_past_eos_never_poisons_accepted_prefix() {
        // Drafts [10, 20, 30], anchor returns 99 (mismatch) while row 1 & 2 faulted!
        let out = verify_speculative_greedy(&[10, 20, 30], &[Some(99), None, Some(DEAD_ROW_SENTINEL), None], 3, Some(42), 10).unwrap();
        assert_eq!(out.emitted, vec![99]);
        assert_eq!(out.kept_rows, 1);
        assert_eq!(out.accepted_drafts, 0);
        assert_eq!(out.reason, None);

        // Anchor matches 10, draft 0 hits EOS 42 while row 2 faulted -> clean End, no Fault!
        let eos_out = verify_speculative_greedy(&[10, 20], &[Some(10), Some(42), None], 2, Some(42), 10).unwrap();
        assert_eq!(eos_out.emitted, vec![10, 42]);
        assert_eq!(eos_out.kept_rows, 2);
        assert_eq!(eos_out.accepted_drafts, 1);
        assert_eq!(eos_out.reason, Some(StopReason::End));

        // Reachable fault on row 1 after matching row 0 -> full rollback (kept_rows = 0, emitted = [])!
        let fault_out = verify_speculative_greedy(&[10, 20], &[Some(10), None, Some(30)], 2, Some(42), 10).unwrap();
        assert_eq!(fault_out.emitted, Vec::<u32>::new());
        assert_eq!(fault_out.kept_rows, 0);
        assert_eq!(fault_out.reason, Some(StopReason::Fault));

        // Dead-rows clamp to last_live_k = 0 ignores fault at row 1.
        let clamped = verify_speculative_greedy(&[10, 20], &[Some(10), Some(DEAD_ROW_SENTINEL), None], 0, Some(42), 10).unwrap();
        assert_eq!(clamped.emitted, vec![10]);
        assert_eq!(clamped.kept_rows, 1);
        assert_eq!(clamped.reason, None);
    }

    #[test]
    fn lone_request_depth_cap_unlocks_k8_on_tp2_nonzero_temp_only() {
        let mut g2 = DynamicKGovernor::new(DynamicKConfig::for_world(WorldSize::Two));
        let d2 = g2.choose_k(1, 5);
        assert_eq!(g2.lone_request_depth_cap(&d2, false), 5);
        assert_eq!(g2.lone_request_depth_cap(&d2, true), 8);

        let mut g1 = DynamicKGovernor::new(DynamicKConfig::for_world(WorldSize::One));
        let d1 = g1.choose_k(1, 5);
        assert_eq!(g1.lone_request_depth_cap(&d1, true), d1.chosen_k);
    }
}
