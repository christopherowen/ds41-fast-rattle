//! Lockstep dynamic cross-layer resident slot rebalancing (`CrossLayerRebalancer`).
//!
//! C++ `ds41-fast` v0.19.0 fixes per-layer expert capacities `base_caps[0..40]` at boot from a
//! static offline profile. Under real coding, prose, or agentic workloads, middle/late layers
//! frequently experience 3x-5x higher cold-miss rates than saturated early layers.
//!
//! `CrossLayerRebalancer` transfers idle, unpinned physical resident slots from low-pressure donor
//! layers (`cap > min_layer_cap`) to high-pressure receiver layers (`cap < 384`) at deterministic
//! epoch boundaries using strictly pure-integer lockstep miss-rate EWMA (`miss_q10[0..40]`), with
//! ZERO extra DRAM allocation, ZERO wall-clock inputs, and formal AnTT proofs (`paging/proofs/Rebalance.antt`)
//! of:
//!   1. Budget conservation (`sum_caps` strictly invariant — preserves the >= 3072 MiB OS RAM floor).
//!   2. Per-layer floor & ceiling (`min_layer_cap <= cap[l] <= 384` for all layers).
//!   3. Zero cross-layer slot aliasing (physical slot is evicted & removed from donor before handoff).
//!   4. Pin safety & canonical weight identity (`Right memory` preserved across all layers).

use crate::{EXPERTS, LAYERS, err};
use mover_common::error::Result;

/// Fixed-point Q10 scale (`1024 == 100%` cold-miss rate).
pub const PRESSURE_Q10_ONE: u32 = 1024;
/// Default minimum Q10 miss-pressure gap (`dst - src >= 64` = 6.25%) required to migrate a slot.
pub const DEFAULT_HYSTERESIS_Q10: u32 = 64;
/// Default epoch interval (in decode steps) between lockstep rebalance evaluations.
pub const DEFAULT_EPOCH_STEPS: u64 = 16;
/// Default maximum slots migrated per epoch to prevent thrashing.
pub const DEFAULT_MAX_MOVES_PER_EPOCH: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RebalanceConfig {
    pub min_layer_cap: u32,
    pub hysteresis_q10: u32,
    pub epoch_steps: u64,
    pub max_moves_per_epoch: usize,
    /// EWMA shift (`new = old + (sample - old) >> ewma_shift`, default 3 => alpha = 1/8).
    pub ewma_shift: u32,
}

impl RebalanceConfig {
    pub const fn for_tp2() -> Self {
        Self {
            min_layer_cap: 192,
            hysteresis_q10: DEFAULT_HYSTERESIS_Q10,
            epoch_steps: DEFAULT_EPOCH_STEPS,
            max_moves_per_epoch: DEFAULT_MAX_MOVES_PER_EPOCH,
            ewma_shift: 3,
        }
    }

    pub const fn for_tp1() -> Self {
        Self {
            min_layer_cap: 72,
            hysteresis_q10: DEFAULT_HYSTERESIS_Q10,
            epoch_steps: DEFAULT_EPOCH_STEPS,
            max_moves_per_epoch: DEFAULT_MAX_MOVES_PER_EPOCH,
            ewma_shift: 3,
        }
    }
}

/// One deterministic, budget-conserving cross-layer slot transfer directive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotTransfer {
    pub donor_layer: usize,
    pub receiver_layer: usize,
    pub donor_new_cap: u32,
    pub receiver_new_cap: u32,
    pub donor_pressure_q10: u32,
    pub receiver_pressure_q10: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RebalanceStats {
    pub epochs_evaluated: u64,
    pub total_transfers: u64,
    pub skipped_by_hysteresis: u64,
    pub skipped_by_floor_or_pin: u64,
}

/// Pure-integer, lockstep deterministic cross-layer residency capacity rebalancer.
#[derive(Clone, Debug)]
pub struct CrossLayerRebalancer {
    cfg: RebalanceConfig,
    caps: [u32; LAYERS],
    total_budget: u64,
    pressure_q10: [u32; LAYERS],
    steps_observed: u64,
    stats: RebalanceStats,
}

impl CrossLayerRebalancer {
    pub fn new(caps: [u32; LAYERS], cfg: RebalanceConfig) -> Result<Self> {
        if cfg.min_layer_cap == 0 || cfg.min_layer_cap > EXPERTS as u32 {
            return Err(err("invalid rebalance min_layer_cap"));
        }
        if cfg.epoch_steps == 0 || cfg.ewma_shift > 8 {
            return Err(err("invalid rebalance epoch_steps or ewma_shift"));
        }
        let mut total = 0u64;
        for (l, &cap) in caps.iter().enumerate() {
            if cap < cfg.min_layer_cap || cap > EXPERTS as u32 {
                return Err(mover_common::error::Error(format!(
                    "layer {l} cap {cap} outside [{}..={EXPERTS}]",
                    cfg.min_layer_cap
                )));
            }
            total += u64::from(cap);
        }
        Ok(Self {
            cfg,
            caps,
            total_budget: total,
            pressure_q10: [0; LAYERS],
            steps_observed: 0,
            stats: RebalanceStats::default(),
        })
    }

    pub const fn caps(&self) -> &[u32; LAYERS] {
        &self.caps
    }

    pub const fn total_budget(&self) -> u64 {
        self.total_budget
    }

    pub const fn pressure_q10(&self) -> &[u32; LAYERS] {
        &self.pressure_q10
    }

    pub const fn stats(&self) -> RebalanceStats {
        self.stats
    }

    /// Records deterministic per-layer `(hits, misses)` for one layer pass (identical on both TP2 ranks).
    pub fn record_layer(&mut self, layer: usize, hits: u32, misses: u32) -> Result<()> {
        if layer >= LAYERS {
            return Err(err("layer out of range"));
        }
        let total = u64::from(hits) + u64::from(misses);
        if total == 0 {
            return Ok(());
        }
        let sample_q10 = ((u64::from(misses) * u64::from(PRESSURE_Q10_ONE)) / total) as u32;
        let cur = self.pressure_q10[layer];
        let shift = self.cfg.ewma_shift;
        self.pressure_q10[layer] = if sample_q10 >= cur {
            cur + ((sample_q10 - cur) >> shift).max(u32::from(sample_q10 > cur))
        } else {
            cur - ((cur - sample_q10) >> shift).max(1)
        };
        Ok(())
    }

    /// Advances the lockstep step counter and, at epoch boundaries, computes up to
    /// `max_moves_per_epoch` budget-conserving slot transfers.
    ///
    /// `donor_has_unpinned[l]` reports whether layer `l` currently has at least one unpinned
    /// resident slot available to vacate without touching any in-flight pinned slot.
    pub fn on_step_end(&mut self, donor_has_unpinned: &[bool; LAYERS]) -> Vec<SlotTransfer> {
        self.steps_observed += 1;
        if !self.steps_observed.is_multiple_of(self.cfg.epoch_steps) {
            return Vec::new();
        }
        self.evaluate_epoch(donor_has_unpinned)
    }

    /// Deterministically plans and applies up to `max_moves_per_epoch` slot transfers while
    /// strictly conserving `sum(caps) == total_budget` and `min_layer_cap <= caps[l] <= 384`.
    /// Tie-breaking is deterministic by lowest layer index so both TP2 ranks stay bit-identical.
    pub fn evaluate_epoch(&mut self, donor_has_unpinned: &[bool; LAYERS]) -> Vec<SlotTransfer> {
        self.stats.epochs_evaluated += 1;
        let mut transfers = Vec::with_capacity(self.cfg.max_moves_per_epoch);

        for _ in 0..self.cfg.max_moves_per_epoch {
            // Receiver: highest pressure layer with cap < EXPERTS (tie -> lower layer id).
            let mut best_recv: Option<(usize, u32)> = None;
            for l in 0..LAYERS {
                if self.caps[l] >= EXPERTS as u32 {
                    continue;
                }
                let p = self.pressure_q10[l];
                if best_recv.is_none_or(|(_, bp)| p > bp) {
                    best_recv = Some((l, p));
                }
            }
            let Some((recv, recv_p)) = best_recv else {
                self.stats.skipped_by_floor_or_pin += 1;
                break;
            };

            // Donor: lowest pressure layer with cap > min_layer_cap, unpinned slot available, != recv.
            let mut best_donor: Option<(usize, u32)> = None;
            for l in 0..LAYERS {
                if l == recv || self.caps[l] <= self.cfg.min_layer_cap || !donor_has_unpinned[l] {
                    continue;
                }
                let p = self.pressure_q10[l];
                if best_donor.is_none_or(|(_, bp)| p < bp) {
                    best_donor = Some((l, p));
                }
            }
            let Some((donor, donor_p)) = best_donor else {
                self.stats.skipped_by_floor_or_pin += 1;
                break;
            };

            if recv_p < donor_p.saturating_add(self.cfg.hysteresis_q10) {
                self.stats.skipped_by_hysteresis += 1;
                break;
            }

            // Strictly budget-conserving atomic capacity transfer.
            self.caps[donor] -= 1;
            self.caps[recv] += 1;
            debug_assert_eq!(self.caps.iter().map(|&c| u64::from(c)).sum::<u64>(), self.total_budget);

            transfers.push(SlotTransfer {
                donor_layer: donor,
                receiver_layer: recv,
                donor_new_cap: self.caps[donor],
                receiver_new_cap: self.caps[recv],
                donor_pressure_q10: donor_p,
                receiver_pressure_q10: recv_p,
            });
            self.stats.total_transfers += 1;
        }

        transfers
    }

    /// Canonical FNV-1a digest of `(caps, pressure_q10)` for lockstep cross-rank verification.
    pub fn state_digest(&self) -> u64 {
        let mut h = crate::fnv::OFFSET;
        for &c in &self.caps {
            h = crate::fnv::mix_u32(h, c);
        }
        for &p in &self.pressure_q10 {
            h = crate::fnv::mix_u32(h, p);
        }
        h
    }
}
