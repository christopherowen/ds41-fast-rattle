//! Use cold W1/W3/W2 directly from a settled VMM bank during a CED tail.
//! The worker cannot recycle it until all kernels and optional seed copies drain.
use super::*;
use crate::device::Stream;
use mover_paging::prefill_reads::direct::{exact_slots, retain_seeds};

pub(super) fn enabled(layer: usize, count: usize) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    (mover_paging::ENCODER_LAYERS..LAYERS - 1).contains(&layer)
        && (128..=4096).contains(&count)
        && *ENABLED
            .get_or_init(|| std::env::var("DS41_TP2_PREFILL_DIRECT_TAIL").as_deref() == Ok("1"))
}

pub(super) fn can_map(bank: &PrefillStreamBank) -> bool {
    bank.pending_w2.is_none()
        && bank.w_bytes == HIDDEN * 1152 / 2
        && bank.offsets == [0; 3]
        && bank.planes.iter().all(|p| {
            matches!(p, PrefillPlaneBuf::Vmm(v)
                if v.start != 0 && v.start.is_multiple_of(PrefillStreamBank::ALIGN as u64)
                    && v.start.checked_add(v.req_bytes as u64).is_some())
        })
}

pub(super) struct Lease<'a> {
    stream: &'a Stream,
    bank: Option<PrefillStreamBank>,
    slots: Vec<(u32, usize)>,
}

impl<'a> Lease<'a> {
    pub(super) fn new(
        stream: &'a Stream,
        bank: PrefillStreamBank,
        exact: &[u32],
        positions: &[usize; EXPERTS],
    ) -> Result<Self> {
        check!(
            can_map(&bank) && !exact.is_empty(),
            "invalid direct tail bank"
        );
        let capacity = bank
            .planes
            .iter()
            .map(|p| p.len() / bank.w_bytes)
            .min()
            .unwrap();
        let slots = exact_slots(positions, exact, capacity)
            .ok_or_else(|| Error::new("invalid completed tail bank slots"))?;
        Ok(Self {
            stream,
            bank: Some(bank),
            slots,
        })
    }

    pub(super) fn bind(
        &self,
        staging: &mut [MatrixSlots; 3],
        resident: &[MatrixSlots; 3],
        pinned: &mut [Pinned<[u64; 2]>; 3],
    ) -> Result<()> {
        let bank = self.bank.as_ref().unwrap();
        bank.publish_reads();
        for plane in 0..3 {
            let PrefillPlaneBuf::Vmm(v) = &bank.planes[plane] else {
                unreachable!()
            };
            // SAFETY: offsets are zero and W2 is settled. This lease owns the
            // VA until finish retires the tables. All launches use this stream.
            unsafe {
                staging[plane].bind_prefill_vmm(
                    self.stream,
                    &resident[plane],
                    &mut pinned[plane],
                    v.start,
                    bank.w_bytes,
                    v.req_bytes / bank.w_bytes,
                    &self.slots,
                )?;
            }
        }
        Ok(())
    }

    fn preserve_seed(
        &self,
        staging: &mut [MatrixSlots; 3],
        resident: &[MatrixSlots; 3],
        seed: &mut PendingPrefillSeed,
    ) -> Result<()> {
        // Match OffloadState::plan_staged_seed's candidate prefix. Repeat
        // mode can only remove trailing singletons. Do not advance step_clock,
        // select victims, or change the directory before the original flush.
        let bank = self.bank.as_ref().unwrap();
        let mut candidates = Vec::new();
        for &(id, uses) in &seed.active_counts {
            check!((id as usize) < EXPERTS, "invalid direct seed expert {id}");
            if uses > 0 && seed.cold_staging_slot[id as usize] != usize::MAX {
                candidates.push((uses, id));
            }
        }
        retain_seeds(&mut candidates, seed.max_seed);
        let mut slots = Vec::with_capacity(candidates.len());
        for (_, id) in candidates {
            let src = seed.cold_staging_slot[id as usize];
            check!(
                self.slots.contains(&(id, src)),
                "unmapped direct tail seed for expert {id}"
            );
            slots.push((id, src));
        }
        slots.sort_unstable_by_key(|&(_, src)| src);
        seed.cold_staging_slot.fill(usize::MAX);
        for (at, &(id, _)) in slots.iter().enumerate() {
            seed.cold_staging_slot[id as usize] = at;
        }
        for plane in 0..3 {
            staging[plane].put_merged_with_resident_on_stream(
                self.stream,
                &resident[plane],
                slots
                    .iter()
                    .map(|&(id, src)| (id, bank.plane_slice(plane, src))),
                true,
            )?;
        }
        Ok(())
    }

    pub(super) fn finish(
        mut self,
        staging: &mut [MatrixSlots; 3],
        seed: Option<(&[MatrixSlots; 3], &mut PendingPrefillSeed)>,
    ) -> Result<PrefillStreamBank> {
        let keep = seed.is_some();
        let copied = match seed {
            Some((resident, pending)) => self.preserve_seed(staging, resident, pending),
            None => Ok(()),
        };
        let drained = self.stream.finish();
        // Successful seed copies have already replaced all three temporary
        // tables with pointers to ordinary staging and resident allocations.
        if !keep || copied.is_err() || drained.is_err() {
            for plane in staging {
                plane.retire_prefill_vmm(drained.is_ok());
            }
        }
        drained?;
        let bank = self.bank.take().unwrap();
        copied?;
        Ok(bank)
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        // Quarantine on stream failure or unwinding while raw device addresses
        // might be live. Never recycle or unmap an unretired VA.
        if let Some(bank) = self.bank.take() {
            std::mem::forget(bank);
        }
    }
}
