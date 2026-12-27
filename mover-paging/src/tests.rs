use crate::budget::*;
use crate::directory::*;
use crate::engram_async::*;
use crate::prefetch::*;
use crate::ws_loan::*;
use crate::*;

/// Simulated canonical weight oracle: every `(layer, expert)` has a unique canonical shard hash
/// that must NEVER be altered by residency, eviction, promotion, lookahead, `COLD_BESIDE`,
/// `PREFILL_SEED`, or `WS_LOAN`.
fn canonical_shard(layer: usize, eid: u16) -> u64 {
    ((layer as u64 + 1) << 32) ^ ((eid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Simulated GPU resident memory bank backing a 40-layer `ExpertResidency`.
struct SimulatedGpuMemory {
    /// `resident_mem[layer][slot]` holds the canonical shard stored in that resident GPU slot.
    resident_mem: Vec<[u64; EXPERTS]>,
    /// `staging_mem[layer][staging_slot]` holds transient `COLD_BESIDE` shards.
    staging_mem: Vec<Vec<u64>>,
}

impl SimulatedGpuMemory {
    fn new(residency: &ExpertResidency, staging_slots: usize) -> Self {
        let mut resident_mem = vec![[0u64; EXPERTS]; LAYERS];
        for l in 0..LAYERS {
            let cap = residency.layer(l).effective_cap();
            for s in 0..cap {
                let eid = residency.layer(l).eid_of_slot(s);
                if eid != INVALID_EXPERT {
                    resident_mem[l][s as usize] = canonical_shard(l, eid);
                }
            }
        }
        Self {
            resident_mem,
            staging_mem: vec![vec![0u64; staging_slots.max(1)]; LAYERS],
        }
    }

    fn apply_loan_moves(&mut self, moves: &[LoanMove]) {
        // Snapshot source bytes first so moves never overwrite unread sources.
        let src_vals: Vec<u64> = moves
            .iter()
            .map(|m| self.resident_mem[m.layer as usize][m.from as usize])
            .collect();
        for (m, val) in moves.iter().zip(src_vals) {
            self.resident_mem[m.layer as usize][m.to as usize] = val;
            self.resident_mem[m.layer as usize][m.from as usize] = 0;
        }
    }

    fn clear_loan_evictions(&mut self, evicted: &[EvictedLoanSlot]) {
        for ev in evicted {
            self.resident_mem[ev.layer as usize][ev.ram_slot as usize] = 0;
        }
    }

    fn execute_layer(
        &mut self,
        residency: &mut ExpertResidency,
        layer: usize,
        routed_eids: &[u16],
    ) -> Result<bool> {
        let (decision, _tel) = residency.plan_decode_layer(layer, routed_eids, true)?;
        let zero_sync = decision.zero_host_sync();
        match decision {
            FastPathDecision::AllResidentZeroOverhead => {
                // TP3/TP4: every routed expert is directly resident with zero paging.
                for &eid in routed_eids {
                    let s = residency.split_table().hot_slot(layer, eid).expect("all-resident missing");
                    assert_eq!(self.resident_mem[layer][s as usize], canonical_shard(layer, eid));
                }
            }
            FastPathDecision::ResidentHitFastPath { .. } => {
                // All-hit fast path: verify ZERO host sync and exact canonical weight identity!
                assert!(zero_sync);
                for &eid in routed_eids {
                    let s = residency.split_table().hot_slot(layer, eid).expect("hit missing from split table");
                    assert_eq!(self.resident_mem[layer][s as usize], canonical_shard(layer, eid));
                }
            }
            FastPathDecision::ColdBesideSplit { mut reservation, .. } => {
                // Phase A: verify every hot expert resolves to its exact canonical shard in GPU resident memory.
                for (&eid, &slot) in reservation.hot_eids.iter().zip(&reservation.hot_slots) {
                    assert_eq!(self.resident_mem[layer][slot as usize], canonical_shard(layer, eid));
                }
                // Phase B: simulate async SSD load of cold experts into transient staging slots, then promote.
                for (i, adm) in reservation.admissions.iter().enumerate() {
                    let st = i % self.staging_mem[layer].len();
                    let bytes = canonical_shard(layer, adm.expert_id);
                    self.staging_mem[layer][st] = bytes;
                    // Verify staging holds exact canonical shard for compute.
                    assert_eq!(self.staging_mem[layer][st], canonical_shard(layer, adm.expert_id));
                    if adm.ram_slot != NOT_RESIDENT {
                        self.resident_mem[layer][adm.ram_slot as usize] = bytes;
                    }
                }
                residency.commit_decode_layer(&mut reservation)?;
                // Post-commit: every routed expert that was admitted resolves to exact canonical shard.
                for &eid in routed_eids {
                    if let Some(s) = residency.split_table().hot_slot(layer, eid) {
                        assert_eq!(self.resident_mem[layer][s as usize], canonical_shard(layer, eid));
                    }
                }
            }
            FastPathDecision::ScratchSubpassFallback { .. } => {}
        }
        assert!(residency.layer(layer).verify_invariants());
        Ok(zero_sync)
    }
}

#[test]
fn world_size_geometry_matches_parity_plan_contract() {
    assert_eq!(WorldSize::try_from(1).unwrap().inner_per_rank(), 2304);
    assert_eq!(WorldSize::try_from(2).unwrap().inner_per_rank(), 1152);
    assert_eq!(WorldSize::try_from(3).unwrap().inner_per_rank(), 768);
    assert_eq!(WorldSize::try_from(4).unwrap().inner_per_rank(), 576);
    assert!(WorldSize::try_from(0).is_err());
    assert!(WorldSize::try_from(5).is_err());

    // TP3 uneven sharding exact values: heads 24/24/16, vocab 43104/43104/43072.
    assert_eq!(WorldSize::Three.head_range(0).unwrap(), 0..24);
    assert_eq!(WorldSize::Three.head_range(1).unwrap(), 24..48);
    assert_eq!(WorldSize::Three.head_range(2).unwrap(), 48..64);
    assert_eq!(WorldSize::Three.vocab_range(0).unwrap().len(), 43_104);
    assert_eq!(WorldSize::Three.vocab_range(1).unwrap().len(), 43_104);
    assert_eq!(WorldSize::Three.vocab_range(2).unwrap().len(), 43_072);

    // Offload flags & min layer caps.
    assert!(WorldSize::One.uses_nvme_offload());
    assert!(WorldSize::Two.uses_nvme_offload());
    assert!(!WorldSize::Three.uses_nvme_offload());
    assert!(!WorldSize::Four.uses_nvme_offload());
    assert_eq!(WorldSize::One.min_layer_cap(), 72);
    assert_eq!(WorldSize::Two.min_layer_cap(), 192);
    assert_eq!(WorldSize::Three.min_layer_cap(), 384);
    assert_eq!(WorldSize::Four.min_layer_cap(), 384);

    // VMM slab splits strictly < 1 GiB and 2 MiB aligned.
    let s1 = WorldSize::One.raw_slab_layout();
    assert_eq!((s1.split_slots, s1.slabs_per_layer), (56, 7));
    assert!(s1.split_slots as u64 * s1.slot_bytes < MAX_REGISTERED_BUF_BYTES);
    assert!((s1.split_slots as u64 * s1.slot_bytes).is_multiple_of(VMM_HUGEPAGE_BYTES));

    let s2 = WorldSize::Two.raw_slab_layout();
    assert_eq!((s2.split_slots, s2.slabs_per_layer), (112, 4));
    assert!(s2.split_slots as u64 * s2.slot_bytes < MAX_REGISTERED_BUF_BYTES);
    assert!((s2.split_slots as u64 * s2.slot_bytes).is_multiple_of(VMM_HUGEPAGE_BYTES));
}

#[test]
fn pure_integer_log2_q10_matches_ieee754_formula_over_entire_range() {
    for &x in &[1u32, 2, 3, 4, 7, 8, 15, 16, 63, 64, 255, 256, 1024, 4096, 65535, 1_000_000, (1 << 23) - 1] {
        let f = (x as i32) as f32;
        let bits = f.to_bits() as i32;
        let expected = (bits - 0x3F80_0000) >> 13;
        assert_eq!(log2_q10(x), expected, "mismatch at x={x}");
    }
}

#[test]
fn residual_capacity_revisits_layers_with_room_in_priority_order() {
    for profile in [CapProfile::Routed, CapProfile::Entropy, CapProfile::Tail] {
        let weights = cap_profile_weights_ppm(profile);
        let mut order: [usize; LAYERS] = std::array::from_fn(|i| i);
        order.sort_by_key(|&l| (std::cmp::Reverse(weights[l]), l));
        // Check every automatic TP2 total, including 11,199 (the first
        // routed failure with a single traversal) and all but one slot.
        for avg in WorldSize::Two.min_layer_cap()..MAX_LAYER_CAP {
            let base = avg * LAYERS as u32;
            let mut wanted = compute_nonuniform_layer_caps(base, &weights, 192).unwrap();
            let mut priority = order.iter().copied().cycle();
            for total in base..base + LAYERS as u32 {
                let got = compute_layer_caps_for_total_slots(total, &weights, 192).unwrap();
                assert_eq!(got, wanted, "{profile:?} total={total}");
                assert_eq!(got.iter().sum::<u32>(), total);
                assert!(got.iter().all(|&c| (192..=MAX_LAYER_CAP).contains(&c)));
                let next = priority
                    .by_ref()
                    .take(LAYERS)
                    .find(|&l| wanted[l] < MAX_LAYER_CAP)
                    .unwrap();
                wanted[next] += 1;
            }
        }
        assert_eq!(
            compute_layer_caps_for_total_slots(MAX_TOTAL_SLOTS, &weights, 192).unwrap(),
            [MAX_LAYER_CAP; LAYERS]
        );
        assert!(compute_layer_caps_for_total_slots(MAX_TOTAL_SLOTS + 1, &weights, 192).is_err());
    }
}

#[test]
fn long_prefill_moves_only_spare_tail_slots_without_changing_bank_size() {
    let weights = cap_profile_weights_ppm(CapProfile::Routed);
    let base = compute_layer_caps_for_total_slots(10_697, &weights, 192).unwrap();
    let prefill = long_prefill_caps(base).unwrap();
    assert_eq!(base[..20].iter().sum::<u32>(), 5515);
    assert_eq!(prefill[..20].iter().sum::<u32>(), 6017);
    assert_eq!(&prefill[20..], &[234; 20]);
    for total in (7680..=MAX_TOTAL_SLOTS)
        .step_by(37)
        .chain([10_697, 11_199, 11_459, 15_359, MAX_TOTAL_SLOTS])
    {
        let base = compute_layer_caps_for_total_slots(total, &weights, 192).unwrap();
        let caps = long_prefill_caps(base).unwrap();
        assert_eq!(caps.iter().sum::<u32>(), total);
        assert_eq!(caps.iter().min(), base.iter().min());
        for (i, (&a, &b)) in base.iter().zip(&caps).enumerate() {
            assert!(b <= MAX_LAYER_CAP);
            assert!(if i < TAIL_FIRST_LAYER { b >= a } else { b <= a });
        }
        assert_eq!(long_prefill_caps(caps).unwrap(), caps);
    }
    assert_eq!(long_prefill_caps([267; LAYERS]).unwrap(), [267; LAYERS]);
    assert!(long_prefill_caps([0; LAYERS]).is_err());
    assert!(long_prefill_caps([385; LAYERS]).is_err());
    let mut nearly_full = [384; LAYERS];
    nearly_full[0] = 375;
    let caps = long_prefill_caps(nearly_full).unwrap();
    assert_eq!(caps[39], 375);
    assert_eq!(caps[..39], [384; 39]);
}

#[test]
fn balanced_prefill_policy_preserves_existing_modes() {
    for raw in [None, Some("0"), Some("true"), Some(" 1"), Some("unknown")] {
        assert_eq!(PrefillCaps::parse(raw), PrefillCaps::Off);
    }
    assert_eq!(PrefillCaps::parse(Some("1")), PrefillCaps::Full);
    assert_eq!(PrefillCaps::parse(Some("balanced")), PrefillCaps::Balanced);
    assert_eq!(PrefillCaps::Off.agreement_bits(), 0);
    assert_eq!(PrefillCaps::Full.agreement_bits(), 1 << 10);
    assert_eq!(PrefillCaps::Balanced.agreement_bits(), (1 << 10) | (1 << 15));
}

#[test]
fn balanced_caps_spend_only_surplus_after_engram() {
    let weights = cap_profile_weights_ppm(CapProfile::Routed);
    let base = compute_layer_caps_for_total_slots(10_756, &weights, 192).unwrap();
    let mut caps = long_prefill_caps(base).unwrap();
    assert_eq!(balance_prefill_tail(&mut caps).unwrap(), 247);
    assert_eq!(&caps[15..20], &[256; 5]);
    assert_eq!(caps[20], 235);
    assert_eq!(&caps[21..30], &[253; 9]);
    assert_eq!(&caps[30..35], &[252; 5]);
    assert_eq!(&caps[35..], &[235; 5]);

    // Near saturation, the last minimum may itself be a receiver.
    let base = compute_layer_caps_for_total_slots(15_333, &weights, 192).unwrap();
    let mut nearly_full = long_prefill_caps(base).unwrap();
    assert_eq!(nearly_full.iter().min(), Some(&376));
    balance_prefill_tail(&mut nearly_full).unwrap();
    assert_eq!(nearly_full.iter().min(), Some(&377));

    let mut invalid = [256; LAYERS];
    for bad in [0, 385, u32::MAX] {
        invalid[18] = bad;
        let before = invalid;
        assert!(balance_prefill_tail(&mut invalid).is_err());
        assert_eq!(before, invalid);
    }
    for uniform in [1, 192, 256, 320, 384] {
        assert_eq!(balance_prefill_tail(&mut [uniform; LAYERS]).unwrap(), 0);
    }
    // A larger donor cannot exchange equal or adjacent capacities.
    let mut tied = [280; LAYERS];
    tied[15] = 281;
    assert_eq!(balance_prefill_tail(&mut tied).unwrap(), 0);
    tied[15] += 1;
    assert_eq!(balance_prefill_tail(&mut tied).unwrap(), 1);
    assert_eq!((tied[15], tied[21], tied[22]), (281, 281, 280));
}

#[test]
fn balanced_caps_keep_budget_and_staging_bound_for_all_profiles() {
    for profile in [CapProfile::Routed, CapProfile::Entropy, CapProfile::Tail] {
        let weights = cap_profile_weights_ppm(profile);
        for total in (7680..=MAX_TOTAL_SLOTS).step_by(37).chain([10_064, 10_756, 15_333, 15_359, MAX_TOTAL_SLOTS]) {
            let base = compute_layer_caps_for_total_slots(total, &weights, 192).unwrap();
            let full = long_prefill_caps(base).unwrap();
            let mut caps = full;
            let moved = balance_prefill_tail(&mut caps).unwrap();
            assert_eq!(caps.iter().sum::<u32>(), total);
            assert!(caps.iter().min() >= full.iter().min());
            assert!(caps.iter().max() <= full.iter().max());
            assert!(caps.iter().all(|&v| (192..=MAX_LAYER_CAP).contains(&v)));
            assert_eq!(&caps[..15], &full[..15]);
            assert_eq!(caps[20], full[20]);
            assert_eq!(&caps[35..], &full[35..]);
            for i in 15..20 {
                assert!((full[i].min(256)..=full[i]).contains(&caps[i]));
            }
            assert_eq!((15..20).map(|i| full[i] - caps[i]).sum::<u32>(), moved);
            assert_eq!((21..35).map(|i| caps[i] - full[i]).sum::<u32>(), moved);
            assert_eq!(balance_prefill_tail(&mut caps).unwrap(), 0);
        }
    }
}

#[test]
fn budget_solver_and_fail_closed_oom_checks() {
    for profile in [CapProfile::Routed, CapProfile::Entropy, CapProfile::Tail] {
        let w = cap_profile_weights_ppm(profile);
        for total in [132 * 40, 267 * 40, 10_720, 10_737, 15_360] {
            let floor = if total < 192 * 40 { 72 } else { 192 };
            let caps = compute_layer_caps_for_total_slots(total, &w, floor).unwrap();
            assert_eq!(caps.iter().sum::<u32>(), total);
            for &c in &caps {
                assert!((floor..=384).contains(&c));
            }
            if profile == CapProfile::Tail && total >= 192 * 40 + 192 {
                assert_eq!(caps[0], 384, "Tail profile must fill L0 to 384 first");
            }
        }
    }

    // Fail-closed: unknown MemAvailable, below hard floor 3072 MiB, or insufficient slots.
    let r_unknown = approve_moe_budget(WorldSize::Two, 100_000, false, TP2_RAW_SLOT_BYTES, 4096, 0, MAX_TOTAL_SLOTS);
    assert!(!r_unknown.approved);
    assert_eq!(r_unknown.reason, "mem_available_unknown");

    let r_low = approve_moe_budget(WorldSize::Two, 3071, true, TP2_RAW_SLOT_BYTES, 1024, 0, MAX_TOTAL_SLOTS);
    assert!(!r_low.approved);
    assert_eq!(r_low.effective_floor_mib, ABS_MIN_FREE_RAM_MIB);
    assert_eq!(r_low.reason, "below_hard_mem_floor");

    let r_oom = approve_moe_budget(WorldSize::Two, 40_000, true, TP2_RAW_SLOT_BYTES, 4096, 0, MAX_TOTAL_SLOTS);
    assert!(!r_oom.approved);
    assert_eq!(r_oom.reason, "insufficient_slots_for_min_layer_cap");

    // Approved TP2 budget respects post-alloc floor strictly.
    let r_ok = approve_moe_budget(WorldSize::Two, 105_000, true, TP2_COMPACT_SLOT_BYTES, 5120, 1968, MAX_TOTAL_SLOTS);
    assert!(r_ok.approved);
    assert!(r_ok.post_alloc_free_mib >= r_ok.effective_floor_mib);
    assert!(r_ok.approved_total_slots >= 40 * WorldSize::Two.min_layer_cap());

    // Strict profile/eviction parser rejects typos fail-closed.
    assert!(CapProfile::parse(Some("routed-typo"), WorldSize::Two).is_err());
    assert!(EvictionPolicy::parse(Some("corouted-typo"), WorldSize::Two).is_err());
    assert_eq!(CapProfile::parse(None, WorldSize::One).unwrap(), CapProfile::Routed);
    assert_eq!(EvictionPolicy::parse(None, WorldSize::Two).unwrap(), EvictionPolicy::CoRoutedNext);
}

#[test]
fn gpu_resident_hit_fast_path_zero_host_sync_and_graph_capturable() {
    for world in [WorldSize::One, WorldSize::Two, WorldSize::Three, WorldSize::Four] {
        let mut residency = ExpertResidency::new(ResidencyConfig::default_for_world(world)).unwrap();
        let mut mem = SimulatedGpuMemory::new(&residency, 24);
        // Route strictly resident experts across all 40 layers.
        for l in 0..LAYERS {
            let eids = [0u16, 1, 2, 3, 4, 5];
            let zero_sync = mem.execute_layer(&mut residency, l, &eids).unwrap();
            assert!(zero_sync, "all-hit layer {l} on {world:?} must require ZERO host stream.finish()");
            let elig = residency.graph_eligibility(true);
            assert!(elig.graph_capturable, "all-hit layer must be CUDA-graph capturable");
        }
        let (hits, misses, zero_sync_layers) = residency.stats();
        assert_eq!(hits, 40 * 6);
        assert_eq!(misses, 0);
        assert_eq!(zero_sync_layers, 40);
    }
}

#[test]
fn tp2_lockstep_determinism_corouted_next_and_weight_identity_under_heavy_eviction() {
    let cfg = ResidencyConfig::default_for_world(WorldSize::Two);
    let mut rank0 = ExpertResidency::new(cfg.clone()).unwrap();
    let mut rank1 = ExpertResidency::new(cfg).unwrap();

    // Startup agreement must match bit-for-bit.
    let ag0 = rank0.residency_agreement();
    let ag1 = rank1.residency_agreement();
    ag0.verify_equal(&ag1).unwrap();
    assert_eq!(ag0.digest(), ag1.digest());

    let mut mem0 = SimulatedGpuMemory::new(&rank0, 24);
    let mut mem1 = SimulatedGpuMemory::new(&rank1, 24);

    // Run 60 steps of mixed hot + cold streams across all 40 layers with changing topics.
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u16 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) % EXPERTS as u64) as u16
    };

    for step in 0..60u32 {
        // Interleave WS_LOAN decode streaks and large prefill workspace passes!
        let (rows, split) = if step % 15 == 10 { (1024, false) } else { (4, false) };
        let (s0, m0, e0) = rank0.on_pass_begin(rows, split, false, false).unwrap();
        let (s1, m1, e1) = rank1.on_pass_begin(rows, split, false, false).unwrap();
        assert_eq!((s0, &m0, &e0), (s1, &m1, &e1));
        if s0 == WsLoanStep::TakeBack {
            mem0.clear_loan_evictions(&e0);
            mem0.apply_loan_moves(&m0);
            mem1.clear_loan_evictions(&e1);
            mem1.apply_loan_moves(&m1);
            assert!(!rank0.is_loan_active());
            assert!(!rank1.is_loan_active());
        }

        for l in 0..LAYERS {
            let mut routed = [0u16; TOP_K];
            for r in &mut routed {
                // Mix hot (0..100) and cold (260..384) experts to force heavy eviction pressure.
                let base = if step % 3 == 0 { 260 } else { 0 };
                *r = ((base + next_u16() as usize) % EXPERTS) as u16;
            }
            mem0.execute_layer(&mut rank0, l, &routed).unwrap();
            mem1.execute_layer(&mut rank1, l, &routed).unwrap();
        }
        assert!(rank0.verify_all_invariants());
        assert!(rank1.verify_all_invariants());
        if step % 15 == 14 || step == 59 {
            assert_eq!(rank0.state_digest(), rank1.state_digest(), "rank0/rank1 diverged at step {step}");
        }
    }
}

#[test]
fn ws_loan_strict_reclaim_before_prefill_and_zero_aliasing() {
    // Check geometric alignment and head protection (640 + 16 pad rows, 4096 B aligned).
    let tail = tail_of(0x1000_0000, 16_384, 5120 * 2, HEAD_ROWS).unwrap();
    assert_eq!(tail.begin, 0x1000_0000 + (HEAD_ROWS as u64 + PAD_ROWS as u64) * 10_240);
    let region = slots_in(tail.begin, tail.end, TP2_COMPACT_SLOT_BYTES);
    assert!(region.slots > 0);
    assert_eq!(region.first % SLOT_ALIGN, 0);
    assert!(region.first >= tail.begin);
    assert!(region.first + region.slots as u64 * TP2_COMPACT_SLOT_BYTES <= tail.end);

    // Check ownership state machine & directory reclamation.
    let mut res = ExpertResidency::new(ResidencyConfig::default_for_world(WorldSize::Two)).unwrap();
    let mut mem = SimulatedGpuMemory::new(&res, 24);
    let base_l0 = res.base_caps()[0];

    // 1st small pass -> Keep; 2nd small pass -> Lend!
    assert_eq!(res.on_pass_begin(4, false, false, false).unwrap().0, WsLoanStep::Keep);
    assert!(!res.is_loan_active());
    assert_eq!(res.on_pass_begin(4, false, false, false).unwrap().0, WsLoanStep::Lend);
    assert!(res.is_loan_active());
    assert!(res.layer(0).effective_cap() > base_l0 || res.loan_split().iter().sum::<u32>() > 0);

    // Fill loaned slots with cold experts during decode.
    for e in 300..320u16 {
        mem.execute_layer(&mut res, 0, &[e, e + 1, e + 2, e + 3, e + 4, e + 5]).unwrap();
    }

    // Any pass with rows > head_rows (641) OR split=true OR sliced=true MUST reclaim ALL loan slots.
    let (step, moves, evicted) = res.on_pass_begin(HEAD_ROWS + 1, false, false, false).unwrap();
    assert_eq!(step, WsLoanStep::TakeBack);
    assert!(!res.is_loan_active());
    mem.clear_loan_evictions(&evicted);
    mem.apply_loan_moves(&moves);

    for l in 0..LAYERS {
        assert_eq!(res.layer(l).loaned_cap(), 0);
        assert_eq!(res.layer(l).effective_cap(), res.base_caps()[l]);
        for e in 0..EXPERTS as u16 {
            if let Some(s) = res.split_table().hot_slot(l, e) {
                assert!(s < res.base_caps()[l], "dangling loan slot pointer in layer {l} expert {e}");
                assert_eq!(mem.resident_mem[l][s as usize], canonical_shard(l, e));
            }
        }
    }
    assert!(res.verify_all_invariants());
}

#[test]
fn pinned_inflight_promo_slot_cannot_be_evicted_or_reclaimed() {
    let mut cfg = ResidencyConfig::default_for_world(WorldSize::One);
    cfg.total_slots = 80 * LAYERS as u32; // small cap to force immediate eviction
    let mut res = ExpertResidency::new(cfg).unwrap();
    let mut promo = PromoStream::new(true);

    // Pin slot 5 in layer 0 via PromoStream.
    let epoch = promo.enqueue(&mut res, 0, 5, 0, 5).unwrap();
    assert!(res.layer(0).is_slot_inflight_pinned(5));

    // Hammer layer 0 with 40 cold misses; slot 5 must NEVER be evicted while pinned!
    for round in 0..40u16 {
        let cold_base = 200 + (round * 4) % 150;
        let routed = [cold_base, cold_base + 1, cold_base + 2, cold_base + 3, cold_base + 4, cold_base + 5];
        let (decision, _) = res.plan_decode_layer(0, &routed, true).unwrap();
        if let FastPathDecision::ColdBesideSplit { mut reservation, .. } = decision {
            for adm in &reservation.admissions {
                assert_ne!(adm.ram_slot, 5, "evicted pinned in-flight slot 5!");
            }
            res.commit_decode_layer(&mut reservation).unwrap();
        }
        assert_eq!(res.layer(0).eid_of_slot(5), 5);
    }

    promo.mark_w13_done(epoch);
    assert_eq!(promo.complete_through(&mut res, epoch).unwrap(), 1);
    assert!(!res.layer(0).is_slot_inflight_pinned(5));
}

#[test]
fn doorbell_backpressure_and_sticky_fault_latch() {
    let mut db = DoorbellRing::new();
    for i in 1..=4u64 {
        let seq = db.submit(DoorbellSlot { step_id: i, layer: i as u32, num_hot: 6, num_cold: 0, lru_only: true, role_major_split: true, early_promote: false }).unwrap();
        assert_eq!(seq, i);
    }
    // 5th submit must block on backpressure until seq 1 finishes.
    assert!(!db.can_write_next());
    assert!(db.submit(DoorbellSlot::default()).is_err());

    db.complete_w13(1).unwrap();
    assert!(!db.can_write_next()); // W13 alone doesn't free ring slot; W2 completion does!
    db.complete_w2(1).unwrap();
    assert!(db.can_write_next());
    assert_eq!(db.submit(DoorbellSlot::default()).unwrap(), 5);

    // Sticky fault preserves first fault code and rejects further submits fail-closed.
    db.latch_fault(DoorbellFault::IoError);
    db.latch_fault(DoorbellFault::Timeout);
    assert_eq!(db.fault, DoorbellFault::IoError);
    assert!(db.submit(DoorbellSlot::default()).is_err());
}

#[test]
fn prefill_seed_lookahead_prefill_stream_and_async_engram_parity() {
    let mut res = ExpertResidency::new(ResidencyConfig::default_for_world(WorldSize::Two)).unwrap();

    // 1. PREFILL_SEED promotes heavily used cold prompt experts.
    let mut hist = PrefillRoutingHistogram::new();
    hist.begin_chunk(0, 0, 0, 4095, 4096);
    hist.record(0, 380, 900);
    hist.record(0, 381, 800);
    assert!(!res.layer(0).is_resident(380));
    let seeded = res.apply_prefill_seed(&hist, 4).unwrap();
    assert!(seeded.iter().any(|e| e.layer == 0 && e.expert_id == 380));
    assert!(res.layer(0).is_resident(380));
    assert!(res.verify_all_invariants());

    // 2. NextLayerPredictor learns deterministic edges without mutating residency.
    let digest_before = res.state_digest();
    let mut pred = NextLayerPredictor::new();
    let cold1: Vec<u16> = (0..EXPERTS as u16).filter(|&e| !res.layer(1).is_resident(e)).take(6).collect();
    assert_eq!(cold1.len(), 6);
    let bm0 = LayerDirectory::bitmap_from_eids(&[0, 1, 2, 3, 4, 5]).unwrap();
    let bm1 = LayerDirectory::bitmap_from_eids(&cold1).unwrap();
    for _ in 0..40 {
        let _ = pred.on_request(0, &bm0, &[], &res, LOOKAHEAD_MAX_EXPERTS);
        let _ = pred.on_request(1, &bm1, &cold1, &res, LOOKAHEAD_MAX_EXPERTS);
    }
    let plan = pred.on_request(0, &bm0, &[], &res, LOOKAHEAD_MAX_EXPERTS);
    assert_eq!(plan.layer, 1);
    assert!(plan.count > 0, "predictor should earn high-precision lookahead reads");
    assert_eq!(res.state_digest(), digest_before, "lookahead must never mutate residency");

    // 3. TP1 Router lookahead picks up to K=5 non-resident predicted experts.
    let cold2: Vec<u16> = (0..EXPERTS as u16).filter(|&e| !res.layer(2).is_resident(e)).take(6).collect();
    let mut pred_input = vec![0u16, 1];
    pred_input.extend_from_slice(&cold2);
    let rp = plan_router_lookahead(2, &pred_input, &res, ROUTER_PRED_DEFAULT_K);
    assert_eq!(rp.count, ROUTER_PRED_DEFAULT_K);
    assert_eq!(&rp.eids[..rp.count], &cold2[..ROUTER_PRED_DEFAULT_K]);

    // 4. PrefillStream wave lifecycle & fail-closed I/O error.
    let mut ps = PrefillStream::new(16).unwrap();
    let needed: Vec<u16> = (300..312).collect();
    ps.begin_layer(0, &needed);
    ps.guess(1, &[320, 321]);
    let mut in_flight = Vec::new();
    for _ in 0..8 {
        if let Some((slot, _l, _e)) = ps.start_next_read() {
            in_flight.push(slot);
        }
    }
    for slot in in_flight {
        ps.complete_read(slot, true).unwrap();
    }
    let wlen = ps.ready_wave_len(0, StreamWaveRule { full: 32, idle: 8 });
    assert_eq!(wlen, 8);
    let wid = ps.next_wave_id();
    let wslots = ps.launch_wave(wid, 0, wlen, &[300]).unwrap();
    assert_eq!(wslots.len(), 8);
    ps.complete_waves_through(wid);
    // Slot for 300 was held, so stream is not yet drained until released.
    assert!(!ps.is_drained());
    ps.release_hold(0, 300);
    // Complete remaining 4 reads, launch wave 2, and drain.
    for _ in 0..4 {
        let (slot, _, _) = ps.start_next_read().unwrap();
        ps.complete_read(slot, true).unwrap();
    }
    let wid2 = ps.next_wave_id();
    ps.launch_wave(wid2, 8, 4, &[]).unwrap();
    ps.complete_waves_through(wid2);
    assert!(ps.is_drained());

    // Simulate failed read -> fail-closed.
    ps.begin_layer(2, &[340]);
    let (slot, _, _) = ps.start_next_read().unwrap();
    ps.complete_read(slot, false).unwrap();
    assert!(ps.is_failed());
    assert!(ps.launch_wave(ps.next_wave_id(), 0, 1, &[]).is_err());

    // 5. Async Engram across TP1-TP4.
    assert_eq!(engram_cache_budget_mib(WorldSize::One, None, 10_000, 3072).unwrap(), 384);
    assert_eq!(engram_cache_budget_mib(WorldSize::Two, None, 10_000, 3072).unwrap(), 384);
    assert_eq!(engram_cache_budget_mib(WorldSize::Three, None, 20_000, 3072).unwrap(), 2048);
    assert_eq!(engram_cache_budget_mib(WorldSize::Four, None, 40_000, 3072).unwrap(), 8192);
    assert!(engram_cache_budget_mib(WorldSize::Two, None, 3500, 3072).is_err()); // < 3072 + 512

    let mut eng_tp1 = AsyncEngramPlan::new(WorldSize::One, 0, true).unwrap();
    assert!(!eng_tp1.needs_cross_rank_gather());
    assert_eq!(eng_tp1.tp1_idle_readers(), TP1_ENGRAM_IDLE_READERS);
    let g = eng_tp1.begin_decode(4).unwrap();
    assert!(eng_tp1.uses_early_l14(14));
    assert!(!eng_tp1.is_ready_for_layer(1));
    eng_tp1.complete_l1_and_start_l14(g).unwrap();
    assert!(eng_tp1.is_ready_for_layer(1));
    assert!(!eng_tp1.is_ready_for_layer(14));
    eng_tp1.complete_l14(g).unwrap();
    assert!(eng_tp1.is_ready_for_layer(14));

    let eng_tp2 = AsyncEngramPlan::new(WorldSize::Two, 1, true).unwrap();
    assert!(eng_tp2.needs_cross_rank_gather());
    assert_eq!(eng_tp2.owned_output_columns().unwrap(), 12_800..25_600);
}

#[test]
fn abort_recovery_wide_batch_fallback_idle_load_and_all_eviction_policies() {
    // Test every eviction policy preserves invariants under eviction pressure.
    for policy in [
        EvictionPolicy::CoRoutedNext,
        EvictionPolicy::CoRouted,
        EvictionPolicy::DecayingLfu,
        EvictionPolicy::Lru,
    ] {
        let mut cfg = ResidencyConfig::default_for_world(WorldSize::One);
        cfg.eviction_policy = policy;
        let mut res = ExpertResidency::new(cfg).unwrap();
        let mut mem = SimulatedGpuMemory::new(&res, 24);
        for step in 0..12u16 {
            let base = (step * 23) % (EXPERTS as u16 - 6);
            let routed = [base, base + 1, base + 2, base + 3, base + 4, base + 5];
            mem.execute_layer(&mut res, 5, &routed).unwrap();
        }
        assert!(res.verify_all_invariants());
    }

    // Mode A abort is 100% side-effect free; Mode B abort invalidates clobbered victims cleanly.
    let mut cfg = ResidencyConfig::default_for_world(WorldSize::One);
    cfg.total_slots = 80 * LAYERS as u32;
    let mut res = ExpertResidency::new(cfg).unwrap();
    let before = res.state_digest();
    let cold: Vec<u16> = (0..EXPERTS as u16).filter(|&e| !res.layer(0).is_resident(e)).take(6).collect();
    let (dec, _) = res.plan_decode_layer(0, &cold, true).unwrap();
    let FastPathDecision::ColdBesideSplit { mut reservation, .. } = dec else { panic!("expected cold split") };
    res.abort_decode_layer(&mut reservation, false);
    assert_eq!(res.state_digest(), before);
    assert!(res.verify_all_invariants());

    let (dec2, _) = res.plan_decode_layer(0, &cold, true).unwrap();
    let FastPathDecision::ColdBesideSplit { mut reservation, .. } = dec2 else { panic!("expected cold split") };
    let victims: Vec<u16> = reservation.admissions.iter().filter_map(|a| (a.victim_eid >= 0).then_some(a.victim_eid as u16)).collect();
    res.abort_decode_layer(&mut reservation, true);
    for v in victims {
        assert!(!res.layer(0).is_resident(v));
        assert!(res.split_table().hot_slot(0, v).is_none());
    }
    assert!(res.verify_all_invariants());

    // Wide batch > effective_cap triggers fail-closed ScratchSubpassFallback.
    let too_many: Vec<u16> = (0..200u16).collect();
    let (dec_wide, _) = res.plan_decode_layer(0, &too_many, true).unwrap();
    assert!(matches!(dec_wide, FastPathDecision::ScratchSubpassFallback { .. }));
    assert!(!dec_wide.zero_host_sync());

    // IDLE_LOAD plans up to max_admit cold experts with highest value without touching pinned slots.
    let mut values = [0u32; EXPERTS];
    values[370] = 100;
    values[371] = 90;
    let idle_plan = res.layer(0).plan_idle_load(&values, 16, 4);
    assert!(!idle_plan.is_empty());
    assert_eq!(idle_plan[0].expert_id, 370);
}

#[test]
fn slots_in_small_and_unaligned_strides_never_alias_head() {
    for &lo in &[0u64, 1, 13, 4095, 4096, 4097, 0x1000_0037] {
        for &span in &[0u64, 1, 100, 4096, 8192, 65_536, 20 * 1024 * 1024] {
            let hi = lo + span;
            for &stride in &[0u64, 1, 17, 1024, 4095, 4096, 4097, 8192, TP2_COMPACT_SLOT_BYTES, TP1_RAW_SLOT_BYTES] {
                let r = slots_in(lo, hi, stride);
                if r.slots > 0 {
                    assert!(stride > 0);
                    assert_eq!(r.first % SLOT_ALIGN, 0, "unaligned first for lo={lo} hi={hi} stride={stride}");
                    assert!(r.first >= lo, "first < lo (head aliasing!) for lo={lo} hi={hi} stride={stride}");
                    assert!(
                        r.first + (r.slots as u64) * stride <= hi,
                        "overflowed hi for lo={lo} hi={hi} stride={stride}"
                    );
                }
            }
        }
    }
}

#[test]
fn tp3_unequal_engram_gather_pad_and_row_major_unpack_exact() {
    const MADE: usize = 5 * HIDDEN; // 25_600 -> TP3 splits: 8544, 8544, 8512
    for rows in [1usize, 4, 8] {
        let mut expected = vec![0u16; rows * MADE];
        for row in 0..rows {
            for col in 0..MADE {
                expected[row * MADE + col] = ((row * 31 + col) & 0xFFFF) as u16;
            }
        }
        let max_cols = split_blocks(MADE, SCALE_BLOCK, 0, WorldSize::Three).unwrap().len();
        assert_eq!(max_cols, 8544);
        let padded_own = rows * max_cols;
        let mut gathered = vec![0u16; 3 * padded_own];
        for r in 0..3 {
            let cols = split_blocks(MADE, SCALE_BLOCK, r, WorldSize::Three).unwrap();
            let base = r * padded_own;
            for row in 0..rows {
                for (j, col) in cols.clone().enumerate() {
                    gathered[base + row * cols.len() + j] = expected[row * MADE + col];
                }
            }
        }
        let mut unpacked = vec![0u16; rows * MADE];
        for r in 0..3 {
            let cols = split_blocks(MADE, SCALE_BLOCK, r, WorldSize::Three).unwrap();
            let base = r * padded_own;
            for row in 0..rows {
                let src = base + row * cols.len();
                let dst = row * MADE + cols.start;
                unpacked[dst..dst + cols.len()].copy_from_slice(&gathered[src..src + cols.len()]);
            }
        }
        assert_eq!(unpacked, expected, "TP3 unequal Engram unpack mismatch for rows={rows}");
    }
}

#[test]
fn cross_layer_rebalancer_lockstep_budget_conservation_and_pin_safety() {
    use crate::rebalance::{CrossLayerRebalancer, RebalanceConfig};

    let init_caps = [267u32; LAYERS];
    let cfg = RebalanceConfig::for_tp2();
    let mut r0 = CrossLayerRebalancer::new(init_caps, cfg).unwrap();
    let mut r1 = CrossLayerRebalancer::new(init_caps, cfg).unwrap();
    let initial_budget = r0.total_budget();
    assert_eq!(initial_budget, 267 * LAYERS as u64);

    // Reject out-of-bounds initial caps fail-closed.
    let mut bad = init_caps;
    bad[0] = 191;
    assert!(CrossLayerRebalancer::new(bad, cfg).is_err());

    // Skewed coding/agentic workload: early layers 0..8 have 0% misses, late layers 24..32 have 50% misses.
    let unpinned_all = [true; LAYERS];
    let mut total_moves = 0usize;
    for step in 0..1024u64 {
        for l in 0..LAYERS {
            let (hits, misses) = if l < 8 {
                (6, 0)
            } else if (24..32).contains(&l) {
                (3, 3)
            } else {
                (5, 1)
            };
            r0.record_layer(l, hits, misses).unwrap();
            r1.record_layer(l, hits, misses).unwrap();
        }
        // On alternating epochs, pin all early layers 0..8 to verify pinned donors are NEVER raided.
        let mut unpinned = unpinned_all;
        if (step / cfg.epoch_steps) % 4 == 1 {
            for flag in &mut unpinned[0..8] {
                *flag = false;
            }
        }
        let m0 = r0.on_step_end(&unpinned);
        let m1 = r1.on_step_end(&unpinned);
        assert_eq!(m0, m1, "TP2 lockstep transfer divergence at step {step}");
        assert_eq!(r0.state_digest(), r1.state_digest(), "TP2 lockstep digest divergence at step {step}");
        for mv in &m0 {
            assert!(unpinned[mv.donor_layer], "pinned donor layer {} was raided!", mv.donor_layer);
            assert!(mv.donor_new_cap >= cfg.min_layer_cap);
            assert!(mv.receiver_new_cap <= EXPERTS as u32);
            assert!(mv.receiver_pressure_q10 >= mv.donor_pressure_q10 + cfg.hysteresis_q10);
        }
        total_moves += m0.len();

        // Budget conservation and bounds invariant after every single step.
        assert_eq!(r0.caps().iter().map(|&c| u64::from(c)).sum::<u64>(), initial_budget);
        assert!(r0.caps().iter().all(|&c| (cfg.min_layer_cap..=EXPERTS as u32).contains(&c)));
    }

    assert!(total_moves > 40, "rebalancer should shift slots toward high-pressure layers");
    let hot_sum: u32 = r0.caps()[24..32].iter().sum();
    let cold_sum: u32 = r0.caps()[0..8].iter().sum();
    assert!(hot_sum > 8 * 267 && cold_sum < 8 * 267, "expected slots shifted from early donors to hot late layers");
}

#[test]
fn multi_hop_prefetcher_fuses_router_and_two_hop_without_mutating_residency() {
    use crate::prefetch::MultiHopPrefetcher;

    let res = ExpertResidency::new(ResidencyConfig::default_for_world(WorldSize::Two)).unwrap();
    let digest_before = res.state_digest();
    let mut p0 = MultiHopPrefetcher::new();
    let mut p1 = MultiHopPrefetcher::new();

    // Pick guaranteed non-resident experts in layers 1, 2, and 3.
    let cold_l1: Vec<u16> = (0..EXPERTS as u16).filter(|&e| !res.layer(1).is_resident(e)).take(3).collect();
    let cold_l2: Vec<u16> = (0..EXPERTS as u16).filter(|&e| !res.layer(2).is_resident(e)).take(3).collect();
    let cold_l3: Vec<u16> = (0..EXPERTS as u16).filter(|&e| !res.layer(3).is_resident(e)).take(3).collect();
    let mut active_l0 = [0u64; BITMAP_WORDS];
    active_l0[0] = 0b11_1111; // experts 0..6
    let mut active_l1 = [0u64; BITMAP_WORDS];
    for &e in &cold_l1 {
        active_l1[(e as usize) >> 6] |= 1u64 << ((e as usize) & 63);
    }
    let mut active_l2 = [0u64; BITMAP_WORDS];
    for &e in &cold_l2 {
        active_l2[(e as usize) >> 6] |= 1u64 << ((e as usize) & 63);
    }
    let mut active_l3 = [0u64; BITMAP_WORDS];
    for &e in &cold_l3 {
        active_l3[(e as usize) >> 6] |= 1u64 << ((e as usize) & 63);
    }

    // Train correlated L0 -> L1 -> L2 -> L3 cold path over 64 tokens so 1-hop, 2-hop, and 3-hop earn precision.
    let mut saw_hop2 = false;
    let mut saw_hop3 = false;
    for _ in 0..64 {
        let plan0 = p0.on_request_fused(0, &active_l0, &[], &[cold_l1[0]], &res, 4);
        let plan1 = p1.on_request_fused(0, &active_l0, &[], &[cold_l1[0]], &res, 4);
        assert_eq!(plan0, plan1, "MultiHopPrefetcher must be bit-identical across TP2 ranks");
        assert_eq!(plan0.hop1.eids[0], cold_l1[0], "exact router hint must take highest priority");
        if plan0.hop2.count > 0 {
            assert_eq!(plan0.hop2.layer, 2);
            assert!(plan0.hop2.eids[..plan0.hop2.count].iter().all(|e| cold_l2.contains(e)));
            saw_hop2 = true;
        }
        if plan0.hop3.count > 0 {
            assert_eq!(plan0.hop3.layer, 3);
            assert!(plan0.hop3.eids[..plan0.hop3.count].iter().all(|e| cold_l3.contains(e)));
            saw_hop3 = true;
        }
        p0.on_request_fused(1, &active_l1, &cold_l1, &[], &res, 4);
        p1.on_request_fused(1, &active_l1, &cold_l1, &[], &res, 4);
        p0.on_request_fused(2, &active_l2, &cold_l2, &[], &res, 4);
        p1.on_request_fused(2, &active_l2, &cold_l2, &[], &res, 4);
        p0.on_request_fused(3, &active_l3, &cold_l3, &[], &res, 4);
        p1.on_request_fused(3, &active_l3, &cold_l3, &[], &res, 4);
    }
    assert!(saw_hop2, "2-hop L0 -> L2 prefetcher should activate once precision gate is cleared");
    assert!(saw_hop3, "3-hop L0 -> L3 prefetcher should activate once precision gate is cleared");
    assert_eq!(res.state_digest(), digest_before, "prefetching must NEVER mutate residency directory");

    // Verify hop2/hop3 still learn & fire even when an intermediate all-hit hint (L1) is dropped!
    let mut skipped = MultiHopPrefetcher::new();
    let mut saw_skip_hop2 = false;
    let mut saw_skip_hop3 = false;
    for _ in 0..40 {
        let plan = skipped.on_request_fused(0, &active_l0, &[], &[], &res, 4);
        if plan.hop2.count > 0 {
            saw_skip_hop2 = true;
        }
        if plan.hop3.count > 0 {
            saw_skip_hop3 = true;
        }
        // Intentionally skip L1 (simulating overwritten 1-slot doorbell all-hit hint)!
        skipped.on_request_fused(2, &active_l2, &cold_l2, &[], &res, 4);
        skipped.on_request_fused(3, &active_l3, &cold_l3, &[], &res, 4);
    }
    assert!(saw_skip_hop2, "2-hop L0 -> L2 must learn even when L1 hint is skipped");
    assert!(saw_skip_hop3, "3-hop L0 -> L3 must learn even when L1 hint is skipped");
}

#[test]
fn gb10_auto_routed_budget_hits_267_parity_and_lockstep_min_agrees() {
    // Post-weights GB10 unified-RAM budget: 100,000 MiB (rank 0) vs 99,400 MiB (rank 1),
    // 8.4375 MiB/expert (TP2), floor = 3072 (OS) + 3240 (staging) + 3072 (runtime) = 9384 MiB.
    let slot_bytes = 3u64 * (5120 * 1152 / 2);
    let floor_mib = ABS_MIN_FREE_RAM_MIB + mib_ceil(384 * slot_bytes) + 3072;
    let a0 = approve_moe_budget(WorldSize::Two, 100_000, true, slot_bytes, floor_mib, 0, MAX_TOTAL_SLOTS);
    let a1 = approve_moe_budget(WorldSize::Two, 99_400, true, slot_bytes, floor_mib, 0, MAX_TOTAL_SLOTS);
    assert!(a0.approved && a1.approved);
    assert!(a0.post_alloc_free_mib >= floor_mib && a1.post_alloc_free_mib >= floor_mib);
    assert!((260..=272).contains(&a0.approved_avg_cap), "got avg0={}", a0.approved_avg_cap);
    assert!((260..=272).contains(&a1.approved_avg_cap), "got avg1={}", a1.approved_avg_cap);

    let weights = cap_profile_weights_ppm(CapProfile::Routed);
    let caps0 = compute_layer_caps_for_total_slots(a0.approved_total_slots, &weights, 192).unwrap();
    let caps1 = compute_layer_caps_for_total_slots(a1.approved_total_slots, &weights, 192).unwrap();
    assert!(caps0[0] >= 360, "L0 hot layer should get high routed allocation, got {}", caps0[0]);
    assert!(caps0[0] > caps0[9], "routed profile prioritizes hot L0 over L9");
    let agreed: [u32; LAYERS] = std::array::from_fn(|l| caps0[l].min(caps1[l]));
    let total_agreed: u32 = agreed.iter().sum();
    assert!((10_400..=10_900).contains(&total_agreed), "agreed total={total_agreed}");
    assert!(agreed.iter().all(|&c| (192..=384).contains(&c)));
}

#[test]
fn fast_warmup_lookahead_gates_cold_start_and_activates_within_few_verified_hits() {
    let res = ExpertResidency::new(ResidencyConfig::default_for_world(WorldSize::Two)).unwrap();
    let cold1: Vec<u16> = (0..EXPERTS as u16).filter(|&e| !res.layer(1).is_resident(e)).take(2).collect();
    assert_eq!(cold1.len(), 2);
    let mut pred = NextLayerPredictor::new();
    let mut bm0 = [0u64; BITMAP_WORDS];
    bm0[0] = 0b11_1111;
    let mut bm1 = [0u64; BITMAP_WORDS];
    for &e in &cold1 {
        bm1[(e as usize) >> 6] |= 1u64 << ((e as usize) & 63);
    }
    // Cold start must NOT prefetch blindly before any verified hits.
    let first = pred.on_request(0, &bm0, &[], &res, LOOKAHEAD_MAX_EXPERTS);
    assert_eq!(first.count, 0, "cold start must never prefetch blindly");
    // Within 6 verified transitions (instead of 45+), fast EMA warmup must unlock lookahead!
    let mut unlocked = false;
    for _ in 0..6 {
        let p = pred.on_request(0, &bm0, &[], &res, LOOKAHEAD_MAX_EXPERTS);
        if p.count > 0 {
            assert!(p.eids[..p.count].iter().all(|e| cold1.contains(e)));
            unlocked = true;
        }
        pred.on_request(1, &bm1, &cold1, &res, LOOKAHEAD_MAX_EXPERTS);
    }
    assert!(unlocked, "fast warmup EMA must unlock lookahead within <= 6 verified transitions");
}

#[test]
fn c1_sparse_cold_lookahead_produces_prefetch_hits() {
    // Realistic C=1 sparse cold stream (~12.5% hit rate when layer 0 hits and layer 1 sparsely
    // misses on a cold expert every 8th step): previously crushed below MIN_PRECISION=20%
    // causing pf_hits=0 forever; with 6.25% break-even gate for 80 us preemptible reads,
    // cold-start stays strictly gated yet verified sparse hits unlock planned_right > 0!
    let res = ExpertResidency::new(ResidencyConfig::default_for_world(WorldSize::Two)).unwrap();
    let cold_e = (0..EXPERTS as u16).find(|&e| !res.layer(1).is_resident(e)).expect("cold expert in L1");
    let mut pf = MultiHopPrefetcher::new();
    let mut bm0 = [0u64; BITMAP_WORDS];
    for e in [10usize, 11, 12, 13, 14, 15] {
        bm0[e >> 6] |= 1u64 << (e & 63);
    }
    let mut bm1_hit = [0u64; BITMAP_WORDS];
    for e in [20usize, 21, 22, 23, 24, 25] {
        bm1_hit[e >> 6] |= 1u64 << (e & 63);
    }
    let mut bm1_miss = bm1_hit;
    bm1_miss[(cold_e as usize) >> 6] |= 1u64 << ((cold_e as usize) & 63);

    // Step 0 must emit zero blind prefetches.
    let p0 = pf.on_request_fused(0, &bm0, &[], &[], &res, LOOKAHEAD_MAX_EXPERTS);
    assert_eq!(p0.hop1.count, 0);
    assert_eq!(p0.hop2.count, 0);

    for step in 0..160usize {
        let _ = pf.on_request_fused(0, &bm0, &[], &[], &res, LOOKAHEAD_MAX_EXPERTS);
        if step % 8 == 0 {
            let _ = pf.on_request_fused(1, &bm1_miss, &[cold_e], &[], &res, LOOKAHEAD_MAX_EXPERTS);
        } else {
            let _ = pf.on_request_fused(1, &bm1_hit, &[], &[], &res, LOOKAHEAD_MAX_EXPERTS);
        }
    }
    let st = pf.hop1_stats();
    assert!(
        st.planned > 0 && st.planned_right > 0,
        "C=1 sparse cold stream (~12.5%) must unlock real prefetch hits, got {st:?}"
    );
}
