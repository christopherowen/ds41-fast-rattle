//! Deterministic pure-integer memory budget approval, per-layer capacity solver (`routed`,
//! `entropy`, `tail`), and full uncompressed startup residency agreement (`residency_digest`).
//!
//! Mirrors `include/ds41_tp2_memory_budget.hpp` and `Tp2ResidencyAgreement` in
//! `include/ds41_tp2_expert_cache.hpp`, using 100% integer PPM weights (zero floats) so
//! allocation is bit-identical across architectures and ranks.

use crate::fnv;
use crate::{ABS_MIN_FREE_RAM_MIB, EXPERTS, LAYERS, WorldSize};
use mover_common::error::{Error, Result};

pub const MIB: u64 = 1024 * 1024;
pub const MAX_LAYER_CAP: u32 = EXPERTS as u32;
pub const MAX_TOTAL_SLOTS: u32 = (LAYERS * EXPERTS) as u32; // 15,360
pub const TAIL_FIRST_LAYER: usize = 20;

/// Per-layer capacity profile (`DS41_TP2_CAP_PROFILE`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CapProfile {
    Entropy = 0,
    Tail = 1,
    Routed = 2,
}

impl CapProfile {
    /// Default for v0.19.0: `Routed` on TP1/TP2, `Entropy` (unused) on all-resident TP3/TP4.
    pub const fn default_for_world(world: WorldSize) -> Self {
        if world.uses_nvme_offload() { Self::Routed } else { Self::Entropy }
    }

    /// Strict parser: rejects unknown names (fail-closed) so a typo stops startup.
    pub fn parse(name: Option<&str>, world: WorldSize) -> Result<Self> {
        match name {
            None | Some("") => Ok(Self::default_for_world(world)),
            Some("entropy") => Ok(Self::Entropy),
            Some("tail") => Ok(Self::Tail),
            Some("routed") => Ok(Self::Routed),
            Some(other) => Err(Error(format!("unknown DS41_TP2_CAP_PROFILE '{other}'"))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Entropy => "entropy",
            Self::Tail => "tail",
            Self::Routed => "routed",
        }
    }
}

/// Calibrated 1214 routing entropy weights in exact integer PPM (`w * 1_000_000`),
/// matching `default_1214_entropy_weights()` in `ds41_tp2_memory_budget.hpp`.
pub const fn entropy_1214_weights_ppm() -> [u64; LAYERS] {
    [
        2_100_000, 2_200_000, 1_950_000, 1_850_000, // L00..L03
        1_050_000, 1_100_000,   960_000, 1_100_000, // L04..L07
          900_000, 1_040_000,   880_000,   900_000, // L08..L11
        1_080_000,   950_000,   620_000, 1_100_000, // L12..L15
          580_000,   950_000,   840_000, 1_140_000, // L16..L19
        1_080_000, 1_020_000,   980_000,   940_000, // L20..L23
          920_000,   890_000,   860_000,   840_000, // L24..L27
          820_000,   800_000,   780_000,   770_000, // L28..L31
          780_000,   810_000,   850_000,   900_000, // L32..L35
          940_000,   980_000, 1_020_000, 1_080_000, // L36..L39
    ]
}

/// Calibrated v0.19.0 routed weights in exact integer PPM (`w * 1_000_000`),
/// matching `routed_1214_weights()` in `ds41_tp2_memory_budget.hpp`.
pub const fn routed_1214_weights_ppm() -> [u64; LAYERS] {
    [
        2_210_000, 2_060_000, 1_440_000, 1_130_000, // L00..L03
        1_450_000, 1_050_000,   600_000,   580_000, // L04..L07
          720_000,   530_000,   560_000,   600_000, // L08..L11
          760_000, 1_210_000,   610_000, 1_500_000, // L12..L15
          550_000,   770_000,   590_000, 1_930_000, // L16..L19
          560_000,   600_000,   590_000, 1_430_000, // L20..L23
          540_000,   530_000,   540_000,   750_000, // L24..L27
          540_000,   620_000,   550_000,   730_000, // L28..L31
          930_000,   890_000,   890_000, 1_000_000, // L32..L35
        1_040_000, 1_330_000, 1_290_000, 1_370_000, // L36..L39
    ]
}

/// Integer PPM weights for `profile`. For `Tail`, L0 gets `1_000_000_000_000` (fills L0 to 384
/// first) and decoder layers `L20..L39` get `3x` entropy weight, matching `cap_profile_weights`.
pub const fn cap_profile_weights_ppm(profile: CapProfile) -> [u64; LAYERS] {
    match profile {
        CapProfile::Routed => routed_1214_weights_ppm(),
        CapProfile::Entropy => entropy_1214_weights_ppm(),
        CapProfile::Tail => {
            let mut w = entropy_1214_weights_ppm();
            w[0] = 1_000_000_000_000;
            let mut l = TAIL_FIRST_LAYER;
            while l < LAYERS {
                w[l] *= 3;
                l += 1;
            }
            w
        }
    }
}

/// Deterministic bounded Hamilton water-filling allocator (pure integer `u64` / `u128` arithmetic).
///
/// Guarantees:
/// - `sum(out_caps) == total_slots`
/// - `min_layer_cap <= out_caps[l] <= 384` for every layer `l in 0..40`
/// - L0..L3 tie-break priority on equal fractional remainders, then ascending layer index
/// - Fail-closed error if `min_layer_cap == 0`, `min_layer_cap > 384`, `total_slots` out of range,
///   or any weight is 0 or exceeds `1e12`.
pub fn compute_nonuniform_layer_caps(
    total_slots: u32,
    weights_ppm: &[u64; LAYERS],
    min_layer_cap: u32,
) -> Result<[u32; LAYERS]> {
    if min_layer_cap == 0 || min_layer_cap > MAX_LAYER_CAP {
        return Err(Error(format!("invalid min_layer_cap {min_layer_cap}")));
    }
    let min_total = (LAYERS as u32) * min_layer_cap;
    if total_slots < min_total || total_slots > MAX_TOTAL_SLOTS {
        return Err(Error(format!(
            "total_slots {total_slots} outside [{min_total}..={MAX_TOTAL_SLOTS}]"
        )));
    }
    for (l, &w) in weights_ppm.iter().enumerate() {
        if w == 0 || w > 1_000_000_000_000 {
            return Err(Error(format!("invalid weight {w} at layer {l}")));
        }
    }

    let mut caps = [min_layer_cap; LAYERS];
    let mut saturated = [min_layer_cap >= MAX_LAYER_CAP; LAYERS];
    let mut remaining = total_slots - min_total;

    while remaining > 0 {
        let mut sum_w: u128 = 0;
        for l in 0..LAYERS {
            if !saturated[l] {
                sum_w += weights_ppm[l] as u128;
            }
        }
        if sum_w == 0 {
            break;
        }

        let mut granted: u32 = 0;
        let mut any_saturated = false;
        let mut rem_num = [0u128; LAYERS];

        for l in 0..LAYERS {
            if saturated[l] {
                continue;
            }
            let prod = (remaining as u128) * (weights_ppm[l] as u128);
            let whole = (prod / sum_w) as u32;
            rem_num[l] = prod % sum_w;
            let room = MAX_LAYER_CAP - caps[l];
            let add = whole.min(room);
            caps[l] += add;
            granted += add;
            if caps[l] >= MAX_LAYER_CAP {
                saturated[l] = true;
                any_saturated = true;
            }
        }

        remaining -= granted;
        if remaining == 0 {
            break;
        }
        if any_saturated && granted > 0 {
            continue;
        }

        let mut order: Vec<usize> = (0..LAYERS).filter(|&l| !saturated[l]).collect();
        order.sort_by(|&a, &b| {
            rem_num[b]
                .cmp(&rem_num[a])
                .then_with(|| (b < 4).cmp(&(a < 4)))
                .then_with(|| a.cmp(&b))
        });

        for l in order {
            if remaining == 0 {
                break;
            }
            if caps[l] < MAX_LAYER_CAP {
                caps[l] += 1;
                remaining -= 1;
                if caps[l] >= MAX_LAYER_CAP {
                    saturated[l] = true;
                }
            }
        }
    }

    if remaining != 0 {
        return Err(Error(format!("water-filling left {remaining} unallocated slots")));
    }
    Ok(caps)
}

/// Allocates any `total_slots` (not necessarily a multiple of 40) matching
/// `compute_layer_caps_for_total_slots` in `ds41_tp2_memory_budget.hpp`.
pub fn compute_layer_caps_for_total_slots(
    total_slots: u32,
    weights_ppm: &[u64; LAYERS],
    min_layer_cap: u32,
) -> Result<[u32; LAYERS]> {
    if total_slots < LAYERS as u32 || total_slots > MAX_TOTAL_SLOTS {
        return Err(Error(format!(
            "total_slots {total_slots} outside [{}..={MAX_TOTAL_SLOTS}]",
            LAYERS
        )));
    }
    let avg_cap = total_slots / LAYERS as u32;
    let base_total = avg_cap * LAYERS as u32;
    let eff_floor = min_layer_cap.min(avg_cap).max(1);
    let mut caps = compute_nonuniform_layer_caps(base_total, weights_ppm, eff_floor)?;
    let mut rem = total_slots - base_total;

    let mut order: [usize; LAYERS] = std::array::from_fn(|i| i);
    order.sort_by(|&a, &b| weights_ppm[b].cmp(&weights_ppm[a]).then_with(|| a.cmp(&b)));
    // Saturation can leave fewer distinct layers than residual slots.
    // Repeat the priority order as in v0.19.0. Each pass makes progress:
    // sum(caps) + rem == total_slots <= MAX_TOTAL_SLOTS. At most 39
    // increments remain, even if all but one layer are full.
    while rem > 0 {
        for &l in &order {
            if caps[l] < MAX_LAYER_CAP {
                caps[l] += 1;
                rem -= 1;
                if rem == 0 {
                    break;
                }
            }
        }
    }
    Ok(caps)
}

/// Optional TP2 layout for long prefills. Layers before the causal tail
/// process every chunk. Tail layers run only near the end of the prompt,
/// with progressively fewer live rows. Move surplus slots from the last
/// layers to the least-resident full layer, breaking ties by layer index.
///
/// Apply this before loading any weights. Each transfer preserves total
/// slots and the lowest allocation, hence also the maximum cold slab size.
/// This can trade away decode hits, so routed decode keeps its own layout.
pub fn long_prefill_caps(mut caps: [u32; LAYERS]) -> Result<[u32; LAYERS]> {
    if caps.iter().any(|c| !(1..=MAX_LAYER_CAP).contains(c)) {
        return Err(Error("invalid prefill resident capacity".into()));
    }
    let floor = *caps.iter().min().unwrap();
    let (full, tail) = caps.split_at_mut(TAIL_FIRST_LAYER);
    for donor in tail.iter_mut().rev() {
        while *donor > floor {
            let smallest = full.iter_mut().min_by_key(|c| **c).unwrap();
            if *smallest == MAX_LAYER_CAP {
                return Ok(caps);
            }
            *donor -= 1;
            *smallest += 1;
        }
    }
    Ok(caps)
}

/// Optional startup policies applied to the approved TP2 base capacities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillCaps {
    Off,
    Full,
    Balanced,
}

impl PrefillCaps {
    pub fn parse(value: Option<&str>) -> Self {
        match value {
            Some("1") => Self::Full,
            Some("balanced") => Self::Balanced,
            _ => Self::Off,
        }
    }

    /// Keep the original bit for Full. Bit 14 belongs to the boot prior.
    pub const fn agreement_bits(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Full => 1 << 10,
            Self::Balanced => (1 << 10) | (1 << 15),
        }
    }
}

/// After long_prefill_caps, leave all layers through the final Engram
/// unchanged. Each remaining paired encoder layer can hide roughly 128
/// cold reads (about 215 ms at 1.68 ms per expert). Move only surplus
/// capacity to the least resident decoder layers, with lower indices first.
///
/// The first decoder layer already has an encoder chunk to hide its reads.
/// Stop at the CED suffix where reads wait for exact routing. This uses
/// model geometry only and never changes the live rows or routing order.
/// Preserve the exact total. The minimum cannot drop, so the worst-case
/// cold staging allocation can only stay unchanged or shrink.
pub fn balance_prefill_tail(caps: &mut [u32; LAYERS]) -> Result<u32> {
    if caps.iter().any(|c| !(1..=MAX_LAYER_CAP).contains(c)) {
        return Err(Error("invalid prefill resident capacity".into()));
    }
    const HIDDEN_READS: u32 = 128;
    let floor = MAX_LAYER_CAP.saturating_sub(HIDDEN_READS).max(*caps.iter().min().unwrap());
    let donors = crate::ENGRAM_LAYERS[crate::ENGRAM_LAYERS.len() - 1] + 1..TAIL_FIRST_LAYER;
    let first = TAIL_FIRST_LAYER + 1;
    // Mirrors the 128-token attention window in layers::plan::tail.
    let end = (first..LAYERS)
        .find(|&layer| crate::prefill_reads::routed_only(true, 1 + 127 * (LAYERS - 1 - layer)))
        .unwrap_or(LAYERS);
    let mut moved = 0;
    for donor in donors {
        while caps[donor] > floor {
            let Some(to) = (first..end).min_by_key(|&i| caps[i]) else { break };
            if caps[to] + 1 >= caps[donor] {
                break;
            }
            caps[donor] -= 1;
            caps[to] += 1;
            moved += 1;
        }
    }
    Ok(moved)
}

/// Fail-closed runtime memory budget approval result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetApproval {
    pub approved: bool,
    pub approved_total_slots: u32,
    pub approved_avg_cap: u32,
    pub effective_floor_mib: u64,
    pub observed_mem_avail_mib: u64,
    pub post_alloc_free_mib: u64,
    pub reason: &'static str,
}

#[inline]
pub const fn mib_ceil(bytes: u64) -> u64 {
    bytes.div_ceil(MIB)
}

/// Fail-closed admission against observed `MemAvailable` (`approve_tp2_moe_budget`).
///
/// Hard invariants enforced:
/// 1. `effective_floor_mib >= 3072 MiB` (`ABS_MIN_FREE_RAM_MIB`).
/// 2. Rejects when `!has_mem_avail` or `observed_mem_avail_mib < effective_floor_mib`.
/// 3. Rejects when available slots fall below `40 * world.min_layer_cap()`.
/// 4. Post-allocation free memory strictly satisfies `post_alloc_free_mib >= effective_floor_mib`.
pub fn approve_moe_budget(
    world: WorldSize,
    observed_mem_avail_mib: u64,
    has_mem_avail: bool,
    expert_slot_bytes: u64,
    requested_floor_mib: u64,
    carveout_backed_mib: u64,
    max_slots_cap: u32,
) -> BudgetApproval {
    let effective_floor_mib = requested_floor_mib.max(ABS_MIN_FREE_RAM_MIB);
    let reject = |reason: &'static str| BudgetApproval {
        approved: false,
        approved_total_slots: 0,
        approved_avg_cap: 0,
        effective_floor_mib,
        observed_mem_avail_mib,
        post_alloc_free_mib: 0,
        reason,
    };

    if !world.uses_nvme_offload() {
        // TP3/TP4 keep all 15,360 experts resident; still enforce memory floor check.
        if !has_mem_avail {
            return reject("mem_available_unknown");
        }
        if observed_mem_avail_mib < effective_floor_mib {
            return reject("below_hard_mem_floor");
        }
        return BudgetApproval {
            approved: true,
            approved_total_slots: MAX_TOTAL_SLOTS,
            approved_avg_cap: MAX_LAYER_CAP,
            effective_floor_mib,
            observed_mem_avail_mib,
            post_alloc_free_mib: observed_mem_avail_mib,
            reason: "all_resident",
        };
    }

    if !has_mem_avail {
        return reject("mem_available_unknown");
    }
    if observed_mem_avail_mib < effective_floor_mib {
        return reject("below_hard_mem_floor");
    }
    if expert_slot_bytes == 0 {
        return reject("invalid_slot_bytes");
    }

    let linux_headroom_mib = observed_mem_avail_mib - effective_floor_mib;
    let total_headroom_bytes = (linux_headroom_mib.saturating_add(carveout_backed_mib))
        .saturating_mul(MIB);
    let live_cap_slots = (total_headroom_bytes / expert_slot_bytes).min(MAX_TOTAL_SLOTS as u64) as u32;
    let mut target_slots = live_cap_slots.min(max_slots_cap.min(MAX_TOTAL_SLOTS));

    let min_total_slots = (LAYERS as u32) * world.min_layer_cap();
    if target_slots < min_total_slots {
        return reject("insufficient_slots_for_min_layer_cap");
    }

    // Account for ceiling MiB rounding so post-alloc free NEVER breaches the floor.
    loop {
        let alloc_mib = mib_ceil(target_slots as u64 * expert_slot_bytes);
        let linux_alloc_mib = alloc_mib.saturating_sub(carveout_backed_mib);
        if observed_mem_avail_mib >= effective_floor_mib.saturating_add(linux_alloc_mib) {
            return BudgetApproval {
                approved: true,
                approved_total_slots: target_slots,
                approved_avg_cap: target_slots / LAYERS as u32,
                effective_floor_mib,
                observed_mem_avail_mib,
                post_alloc_free_mib: observed_mem_avail_mib - linux_alloc_mib,
                reason: "approved",
            };
        }
        if target_slots <= min_total_slots {
            return reject("floor_breach_rejected");
        }
        target_slots -= 1;
    }
}

/// Full uncompressed startup residency agreement exchanged between TP2 ranks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidencyAgreement {
    pub version: u32,
    pub world_size: u8,
    pub num_layers: u32,
    pub num_experts: u32,
    pub avg_cap: u32,
    pub min_layer_cap: u32,
    pub max_layer_cap: u32,
    pub prefill_chunk_m: u32,
    pub slab_split_slots: u32,
    pub staging_slots: u32,
    pub overflow_slots: u32,
    pub prefill_bank_slots: u32,
    pub expert_slot_bytes: u64,
    pub nonuniform_caps: bool,
    pub eviction_policy: u8,
    pub backing_mode: u8,
    pub cap_profile: u8,
    pub boot_meta_digest: u64,
    pub order_digest: u64,
    pub layer_cap: [u16; LAYERS],
    pub layer_pin: [u16; LAYERS],
    pub loan_split: [u16; LAYERS],
}

impl ResidencyAgreement {
    /// Deterministic 64-bit FNV-1a digest matching `compute_residency_agreement_digest`
    /// plus `ws_loan::fold_split`.
    pub fn digest(&self) -> u64 {
        let mut h = fnv::OFFSET;
        h = fnv::mix_u64(h, 0x3145_5250_3250_5444); // "DTP2PRE1"
        h = fnv::mix_u32(h, self.version);
        h = fnv::mix_u32(h, u32::from(self.world_size));
        h = fnv::mix_u32(h, self.num_layers);
        h = fnv::mix_u32(h, self.num_experts);
        h = fnv::mix_u32(h, self.avg_cap);
        h = fnv::mix_u32(h, self.min_layer_cap);
        h = fnv::mix_u32(h, self.max_layer_cap);
        h = fnv::mix_u32(h, self.prefill_chunk_m);
        h = fnv::mix_u32(h, self.slab_split_slots);
        h = fnv::mix_u32(h, self.staging_slots);
        h = fnv::mix_u32(h, self.overflow_slots);
        h = fnv::mix_u32(h, self.prefill_bank_slots);
        h = fnv::mix_u64(h, self.expert_slot_bytes);
        h = fnv::mix_u8(h, u8::from(self.nonuniform_caps));
        h = fnv::mix_u8(h, self.eviction_policy);
        h = fnv::mix_u8(h, self.backing_mode);
        h = fnv::mix_u8(h, self.cap_profile);
        h = fnv::mix_u64(h, self.boot_meta_digest);
        h = fnv::mix_u64(h, self.order_digest);
        for l in 0..LAYERS {
            h = fnv::mix_u16(h, self.layer_cap[l]);
            h = fnv::mix_u16(h, self.layer_pin[l]);
        }
        let mut d = if h != 0 { h } else { 0x3145_5250_3250_5444 };
        if self.loan_split.iter().any(|&n| n != 0) {
            for &n in &self.loan_split {
                d = (d ^ u64::from(n)).wrapping_mul(fnv::PRIME);
            }
        }
        d
    }

    /// Strict fail-closed field-by-field comparison between two ranks (zero hash-collision gaps).
    pub fn verify_equal(&self, peer: &Self) -> Result<()> {
        if self != peer {
            return Err(Error(format!(
                "residency agreement mismatch: local_digest={:#018x} peer_digest={:#018x}",
                self.digest(),
                peer.digest()
            )));
        }
        Ok(())
    }
}
