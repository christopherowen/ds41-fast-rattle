//! Append exact second-chunk misses to the first chunk's merged slots. The
//! worker may already be parked on the *next* layer's route publication.
//! Borrow only idle storage and leave its job, queue and routes untouched.
//! `pinned` also works in single-bank mode with no spare bank.
use super::*;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Spare,
    Pinned,
}

impl Mode {
    fn parse(setting: Option<&str>) -> Self {
        match setting {
            Some("1") => Self::Spare,
            Some("pinned") => Self::Pinned,
            _ => Self::Off,
        }
    }

    fn get() -> Self {
        static MODE: OnceLock<Mode> = OnceLock::new();
        *MODE.get_or_init(|| Self::parse(std::env::var("DS41_TP2_PAIRED_DELTA").ok().as_deref()))
    }

    fn accepts(self, n: usize) -> bool {
        match self {
            Self::Off => false,
            Self::Spare => (1..=waves::BANK).contains(&n),
            Self::Pinned => (1..=EXPERTS).contains(&n),
        }
    }
}

fn batches(missing: &[u32], start: usize) -> impl Iterator<Item = (usize, &[u32])> {
    missing
        .chunks(PINNED_COLD_SLOTS)
        .enumerate()
        .map(move |(i, ids)| (start + i * PINNED_COLD_SLOTS, ids))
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
        let mode = Mode::get();
        if !mode.accepts(missing.len())
            || !ready_launched
            || !self.tp2_prefill
            || !self.paired_prefill
            || layer >= mover_paging::ENCODER_LAYERS
            || start_slot == 0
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
        if worker.in_flight_layer.is_some_and(|l| l <= layer)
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

        if mode == Mode::Pinned {
            let trace = worker.trace_rank;
            return self.pinned_delta(stream, layer, start_slot, missing, trace);
        }
        // Never resize a spare or retain two full-size decoder banks. A
        // registered bank is idle here and its plane addresses stay fixed.
        let Some(bank) = worker.spare_bank.as_mut() else {
            return Ok(None);
        };
        if bank.pending_w2.is_some()
            || bank.w_bytes != PLANE
            || bank.offsets != [0; 3]
            || bank
                .planes
                .iter()
                .any(|p| !p.is_vmm() || p.len() < missing.len() * PLANE)
        {
            return Ok(None);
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

    /// Stage each exact C1 delta through the six pinned slots used by
    /// in-place promotions. Paired encoder layers never promote in place.
    /// Ready is already queued on this stream and selects only earlier slots.
    fn pinned_delta(
        &mut self,
        stream: &crate::device::Stream,
        layer: usize,
        start: usize,
        missing: &[u32],
        trace: Option<usize>,
    ) -> Result<Option<(u64, u64)>> {
        let (Some(data), Some(addrs)) = (&mut self.cold_stage, &mut self.addr_stage) else {
            return Ok(None);
        };
        let room = PINNED_COLD_SLOTS.min(missing.len());
        if data.iter().any(|d| d.len() < room * PLANE) || addrs.iter().any(|a| a.len() < EXPERTS) {
            return Ok(None);
        }

        let workers = prefill_io_workers_env().min(room);
        if self.prefill_delta_scratch.len() < workers {
            self.prefill_delta_scratch.resize_with(workers, Vec::new);
        }
        let (mut nvme_us, mut put_us, mut wait_us) = (0u64, 0u64, 0u64);
        for (slot, ids) in batches(missing, start) {
            let started = Instant::now();
            {
                let len = ids.len() * PLANE;
                let [w1, w3, w2] = &mut *data;
                let mut first = w1.rewrite(stream, ..len)?;
                let mut third = w3.rewrite(stream, ..len)?;
                let mut down = w2.rewrite(stream, ..len)?;
                // Let the file reader do O_DIRECT into its ordinary aligned
                // scratch. The DMA source is cuMemHostAlloc memory, whose
                // alignment alone does not guarantee filesystem direct I/O.
                self.pool.read_uncached_many_into_planes(
                    layer,
                    ids,
                    &mut [&mut first, &mut third, &mut down],
                    &mut self.prefill_delta_scratch[..workers.min(ids.len())],
                    false,
                )?;
            }
            nvme_us += started.elapsed().as_micros() as u64;
            self.timeline.mark(stream, layer, "bank_gap");
            let began = Instant::now();
            for plane in 0..3 {
                self.matrices[plane].append_pinned_batch(stream, slot, ids, &data[plane], &mut addrs[plane])?;
            }
            stream.record(&self.upload_done)?;
            self.timeline.mark(stream, layer, "upload");
            put_us += began.elapsed().as_micros() as u64;
            // Even a partial/error return leaves all buffers in Paged and
            // tracked by Stream::put. Never reuse an in-flight host range.
            let wait = Instant::now();
            self.device.reach(&self.upload_done)?;
            wait_us += wait.elapsed().as_micros() as u64;
        }
        if let Some(rank) = trace {
            eprintln!(
                "TP2_PAIRED_DELTA rank={rank} layer={layer} read={} nvme_us={nvme_us} put_us={put_us} \
                 upload_wait_us={wait_us} mode=pinned batches={}",
                missing.len(),
                missing.len().div_ceil(PINNED_COLD_SLOTS),
            );
        }
        Ok(Some((nvme_us, put_us)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_delta_is_an_explicit_opt_in_and_spare_keeps_its_cap() {
        for setting in [None, Some("0"), Some("true"), Some("other")] {
            assert_eq!(Mode::parse(setting), Mode::Off);
        }
        assert_eq!(Mode::parse(Some("1")), Mode::Spare);
        assert_eq!(Mode::parse(Some("pinned")), Mode::Pinned);
        for n in 0..=EXPERTS + 1 {
            assert!(!Mode::Off.accepts(n));
            assert_eq!(Mode::Spare.accepts(n), (1..=waves::BANK).contains(&n));
            assert_eq!(Mode::Pinned.accepts(n), (1..=EXPERTS).contains(&n));
        }
    }

    #[test]
    fn pinned_batches_append_exact_ids_once_across_all_boundaries() {
        let ids: Vec<_> = (0..EXPERTS as u32).rev().collect();
        for n in 1..EXPERTS {
            let start = EXPERTS - n;
            let mut next = start;
            for (slot, batch) in batches(&ids[..n], start) {
                assert_eq!(next, slot);
                assert!((1..=PINNED_COLD_SLOTS).contains(&batch.len()));
                assert_eq!(batch, &ids[slot - start..slot - start + batch.len()]);
                next += batch.len();
            }
            assert_eq!(next, EXPERTS);
        }
    }
}
