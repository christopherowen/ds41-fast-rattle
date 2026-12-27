//! Host-only driver for the production TP2 paging policy. Input is the
//! validated sequence of masks emitted by tp2_cold_replay.py.
#![allow(dead_code)]

use std::io::{self, Read};

use mover_common::{check, error};
use mover_paging as model;
use mover_paging::budget::{
    CapProfile, MAX_TOTAL_SLOTS, cap_profile_weights_ppm, compute_layer_caps_for_total_slots,
};
use mover_paging::{EXPERTS, LAYERS, WorldSize};

#[path = "../mover/src/layers/experts/offload.rs"]
mod offload;
use offload::{OffloadState, PromotionPlan, ResidencyMode};

fn ids(input: &mut impl Read) -> io::Result<Vec<u32>> {
    let mut mask = [0u8; EXPERTS / 8];
    input.read_exact(&mut mask)?;
    Ok((0..EXPERTS)
        .filter(|&e| mask[e / 8] & (1 << (e % 8)) != 0)
        .map(|e| e as u32)
        .collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [
        total,
        loans,
        profile,
        smooth,
        ordered,
        seeding,
        initial @ ..,
    ] = args.as_slice()
    else {
        return Err("use tp2_cold_replay.py".into());
    };
    if initial.len() > 1
        || initial.first().is_some_and(|s| {
            !matches!(
                s.as_str(),
                "numeric" | "trained" | "prior" | "curve" | "calibrated" | "coverage"
            )
        })
    {
        return Err("unknown boot policy".into());
    }
    let (total, loans) = (total.parse::<u32>()?, loans.parse::<u32>()?);
    if !matches!(seeding.as_str(), "none" | "additions") {
        return Err("unknown seeding mode".into());
    }
    let ordered = ordered.parse::<bool>()?;
    let smooth = smooth.parse::<u64>()?;
    let world = WorldSize::Two;
    if total < LAYERS as u32 * world.min_layer_cap()
        || total > MAX_TOTAL_SLOTS
        || loans > MAX_TOTAL_SLOTS - total
    {
        return Err("infeasible TP2 slot budget".into());
    }
    let profile = CapProfile::parse(Some(profile), world)?;
    let mut weights = cap_profile_weights_ppm(profile);
    for w in &mut weights {
        *w = w.checked_add(smooth).ok_or("layout weight overflow")?;
    }
    let mut input = io::stdin().lock();
    let policy = initial.first().map(String::as_str);
    let curve = policy == Some("curve");
    let mut caps = compute_layer_caps_for_total_slots(total, &weights, world.min_layer_cap())?;
    if curve {
        // Fit each layer independently at uniform capacity, without loans or prefill hints.
        if !total.is_multiple_of(LAYERS as u32) || loans != 0 || seeding != "none" {
            return Err("invalid TP2 calibration run".into());
        }
        caps.fill(total / LAYERS as u32);
    } else if matches!(policy, Some("calibrated" | "coverage")) {
        let mut data = [0; model::cap_order::BYTES];
        input.read_exact(&mut data)?;
        caps = model::cap_order::CapOrder::parse(&data)?.assign(caps)?;
    }
    let mut state = OffloadState::new(ResidencyMode::Tp2Offload, caps, true, true)?;
    let limit = offload::prefill_seed_max_env();
    let prior = matches!(policy, Some("prior" | "calibrated" | "curve"));
    let boot = if prior || matches!(policy, Some("trained" | "coverage")) {
        let mut data = vec![0; model::boot::BYTES];
        input.read_exact(&mut data)?;
        Some(model::boot::BootOrder::parse(&data)?)
    } else {
        None
    };
    state.set_ranked_boot(boot.is_some());
    // After the optional profile: initial masks, then (frame count, prompt length, new masks,
    // frame-major active masks) for each prompt, ending in a zero count.
    // The trace lacks boot slot order. Truncate by ascending expert ID,
    // leaving any extra slots empty until a real admission.
    for (layer, &cap) in caps.iter().enumerate() {
        let observed = ids(&mut input)?;
        let entries = match &boot {
            Some(boot) => boot.prefix(layer, cap)?,
            None if !initial.is_empty() => (0..cap).collect(),
            None => observed,
        };
        for (slot, eid) in entries.into_iter().take(cap as usize).enumerate() {
            state.record_gpu_loaded(layer, eid, slot as u16)?;
        }
        state.mark_layer_materialized(layer)?;
    }
    if prior && !state.seed_boot_support()? {
        return Err("expected ranked boot and enabled support".into());
    }
    let mut costs = [0u64; LAYERS];
    loop {
        let mut bytes = [0; 4];
        input.read_exact(&mut bytes)?;
        let frames = u32::from_le_bytes(bytes);
        if frames == 0 {
            if input.read(&mut [0])? != 0 {
                return Err("trailing replay input".into());
            }
            break;
        }
        input.read_exact(&mut bytes)?;
        let rows = u32::from_le_bytes(bytes) as usize;
        let short = model::prefill_reads::routed_only(true, rows);
        state.begin_support_pass(true);
        state.reclaim_ws_loan_keep_hot()?;
        let mut seeds = 0;
        for layer in 0..LAYERS {
            let new = ids(&mut input)?;
            // No prompt histograms in the trace. Model each proven addition
            // as two uses, enough to qualify for the repeated seed gate.
            if seeding == "additions" && !new.is_empty() {
                let hist: Vec<_> = new.into_iter().map(|e| (e, 2)).collect();
                let chosen = if short {
                    let count = offload::ShortSeed::get().limit(rows, rows, limit);
                    state.plan_staged_seed(layer, &hist, count, true)?
                } else {
                    state.plan_prefill_seed(layer, &hist, limit)?
                };
                state.commit_prefill_seed(layer, &chosen)?;
                seeds += chosen.len();
            }
        }
        state.begin_support_pass(false);
        if state.activate_ws_loan(loans as usize) != loans {
            return Err("workspace loan slot count mismatch".into());
        }
        let (mut cold, mut miss_layers) = (0usize, 0usize);
        for _ in 0..frames {
            for layer in 0..LAYERS {
                let active = ids(&mut input)?;
                if active.is_empty() {
                    return Err("missing active experts".into());
                }
                if state.is_all_resident_hit(layer, &active)? {
                    if ordered {
                        state.touch_all_hit(layer, &active);
                    }
                    continue;
                }
                let PromotionPlan::PromoteInPlace { replacements, .. } =
                    state.plan_in_place_promotions(layer, &active)?
                else {
                    return Err("unsupported overflow or inconsistent resident set".into());
                };
                state.commit_in_place_promotions(layer, &active, &replacements)?;
                if !state.is_all_resident_hit(layer, &active)? {
                    return Err("mandatory admission failed".into());
                }
                costs[layer] += replacements.len() as u64;
                cold += replacements.len();
                miss_layers += 1;
            }
        }
        if !curve {
            println!("{cold} {miss_layers} {seeds}");
        }
    }
    if curve {
        println!("{costs:?}");
    }
    Ok(())
}
