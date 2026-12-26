//! Append exact second-chunk misses to the first chunk's merged slots. The
//! worker may already be parked on the *next* layer's route publication.
//! Borrow only its idle bank and leave its job, queue and routes untouched.
use super::*;
use std::sync::OnceLock;

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41_TP2_PAIRED_DELTA").as_deref() == Ok("1"))
}

impl Paged {
    /// The caller has queued Ready on the original CSR. It owns the matching
    /// Staged dispatch and both slot maps, regardless of the upload path.
    /// None selects the existing pageable path before any reads or copies.
    pub(super) fn try_paired_delta(
        &mut self,
        stream: &crate::device::Stream,
        layer: usize,
        start_slot: usize,
        missing: &[u32],
        ready_launched: bool,
    ) -> Result<Option<(u64, u64)>> {
        if !enabled()
            || !ready_launched
            || !self.tp2_prefill
            || !self.paired_prefill
            || layer >= mover_paging::ENCODER_LAYERS
            || start_slot == 0
            || !(1..=waves::BANK).contains(&missing.len())
        {
            return Ok(None);
        }
        let (Some(worker), Some(cache), Some(resident)) = (
            self.prefill_stream.as_mut(),
            self.staged_cache.as_ref(),
            self.resident_layers.get(layer),
        ) else {
            return Ok(None);
        };
        let Some(bank) = worker.spare_bank.as_mut() else {
            return Ok(None);
        };
        // Never resize a spare or retain two full-size decoder banks. A
        // registered bank is idle here and its plane addresses stay fixed.
        if worker.in_flight_layer.is_some_and(|l| l <= layer)
            || bank.pending_w2.is_some()
            || bank.w_bytes != PLANE
            || bank.offsets != [0; 3]
            || bank
                .planes
                .iter()
                .any(|p| !p.is_vmm() || p.len() < missing.len() * PLANE)
            || self.matrices.iter().any(|m| {
                let (_, _, cap, bytes) = m.raw_device_ptrs();
                bytes != PLANE || cap.saturating_sub(start_slot) < missing.len()
            })
        {
            return Ok(None);
        }
        check!(
            cache.layer == layer && cache.used_slots == start_slot,
            "stale paired staging cache"
        );
        let mut seen = [false; EXPERTS];
        for &id in missing {
            let i = id as usize;
            check!(
                i < EXPERTS && !seen[i] && cache.slot_of[i] == usize::MAX,
                "invalid paired delta expert {id}"
            );
            seen[i] = true;
        }

        let started = Instant::now();
        // Keep the ordinary delta reader's 16-thread ceiling. The file reader
        // still verifies full blobs when configured and handles unaligned W2.
        let workers = prefill_io_workers_env().min(16).min(missing.len());
        if self.prefill_delta_scratch.len() < workers {
            self.prefill_delta_scratch.resize_with(workers, Vec::new);
        }
        self.pool.read_uncached_many_into_planes(
            layer,
            missing,
            &mut bank.aligned_slices_mut(missing.len()),
            &mut self.prefill_delta_scratch[..workers],
            true,
        )?;
        bank.publish_reads();
        let nvme_us = started.elapsed().as_micros() as u64;
        self.timeline.mark(stream, layer, "bank_gap");

        let started = Instant::now();
        let mut upload = waves::Upload {
            stream,
            bank: worker.spare_bank.take(),
        };
        let source = upload.bank.as_ref().expect("checked spare bank");
        for plane in 0..3 {
            let items = missing
                .iter()
                .enumerate()
                .map(|(i, &id)| (id, source.plane_slice(plane, i)));
            self.matrices[plane].put_prefill_wave(stream, &resident[plane], start_slot, items, true)?;
        }
        stream.record(&self.upload_done)?;
        let put_us = started.elapsed().as_micros() as u64;
        self.timeline.mark(stream, layer, "upload");
        let wait = Instant::now();
        self.device.reach(&self.upload_done)?;
        worker.spare_bank = upload.bank.take();
        if let Some(rank) = worker.trace_rank {
            eprintln!(
                "TP2_PAIRED_DELTA rank={rank} layer={layer} read={} nvme_us={nvme_us} put_us={put_us} upload_wait_us={}",
                missing.len(),
                wait.elapsed().as_micros(),
            );
        }
        Ok(Some((nvme_us, put_us)))
    }
}
