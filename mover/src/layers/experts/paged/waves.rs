//! Bounded TP2 encoder banks. Run W1/W3 for each exact subset while the
//! worker reads the next one. The caller still runs one W2 over the full CSR.
use super::*;
use mover_paging::prefill_reads::waves::Plan;
pub(super) use mover_paging::prefill_reads::waves::{BANK, eligible};
use std::sync::OnceLock;

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41_TP2_PREFILL_WAVES").as_deref() == Ok("1"))
}

impl PrefillStreamWorker {
    pub(super) fn can_wave(&self, layer: usize) -> bool {
        layer < self.wave_layers
            && self.in_flight_layer == Some(layer)
            && self.spare_bank.is_some()
            && self.tx.is_some()
    }

    /// Called only after consuming the previous job. Keep the sampled guess
    /// for L+1 intact until the final bank has arrived.
    fn queue_after_wave(&mut self, layer: usize, next: &[u32]) -> Result<()> {
        check!(
            self.in_flight_layer.is_none() && next.len() <= BANK,
            "invalid prefill wave transition"
        );
        if next.is_empty() && self.plan[layer + 1..].iter().all(Vec::is_empty) {
            // kick_after will park the current bank. Keep the spare too.
            return Ok(());
        }
        let bank = self
            .spare_bank
            .take()
            .ok_or_else(|| Error::new("prefill wave missing spare bank"))?;
        if next.is_empty() {
            self.kick_from(layer + 1, bank);
            check!(self.in_flight_layer.is_some(), "prefill worker exited between layers");
        } else {
            let tx = self.tx.as_ref().ok_or_else(|| Error::new("prefill worker stopped"))?;
            self.cancel.store(false, Ordering::Release);
            self.routes = None;
            tx.send(PrefillJob::Read {
                layer,
                cold_ids: next.to_vec(),
                bank,
                routes: None,
            })
            .map_err(|_| Error::new("prefill worker exited during wave"))?;
            self.in_flight_layer = Some(layer);
        }
        Ok(())
    }
}

/// Keep the source alive through partial copies, event errors and unwinding.
/// On a failed drain there is no proof that the GPU has stopped reading it.
pub(super) struct Upload<'a> {
    pub(super) stream: &'a crate::device::Stream,
    pub(super) bank: Option<PrefillStreamBank>,
}

impl Drop for Upload<'_> {
    fn drop(&mut self) {
        if let Some(bank) = self.bank.take()
            && self.stream.finish().is_err()
        {
            std::mem::forget(bank);
        }
    }
}

impl Paged {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_waves(
        &mut self,
        on: On<'_>,
        p: &mut crate::long::experts::Pairs,
        rows: &Rows,
        experts: &PagedExperts,
        layer: usize,
        count: usize,
        active: &[u32],
        active_counts: &[(u32, u32)],
        cold_ids: &[u32],
        paired_counts: Option<Vec<(u32, u32)>>,
        hits: u32,
    ) -> Result<()> {
        let stream = on.stream;
        let capacity = self.matrices[0].raw_device_ptrs().2;
        check!(
            self.prefill_stream.as_ref().is_some_and(|pf| pf.can_wave(layer))
                && layer < self.resident_layers.len()
                && self.matrices.iter().all(|m| m.raw_device_ptrs().2 == capacity),
            "invalid prefill wave setup"
        );
        let mut routed = [false; EXPERTS];
        check!(
            active.len() == active_counts.len() && active.len() == hits as usize + cold_ids.len(),
            "inconsistent prefill wave counts"
        );
        for (&id, &(eid, n)) in active.iter().zip(active_counts) {
            let i = id as usize;
            check!(
                i < EXPERTS && !routed[i] && id == eid && n > 0,
                "invalid wave CSR expert {id}"
            );
            routed[i] = true;
        }
        let mut cold = [false; EXPERTS];
        for &id in cold_ids {
            let i = id as usize;
            check!(i < EXPERTS && routed[i] && !cold[i], "invalid wave miss {id}");
            cold[i] = true;
        }

        self.flush_pending_seed(stream)?;
        let mut tasks = self.launch_prefill_subset(
            on,
            p,
            rows,
            experts,
            layer,
            count,
            active,
            active_counts,
            &cold,
            PrefillSubset::Hot,
        )?;
        let worker = self.prefill_stream.as_mut().expect("checked wave worker");
        let mut ready = worker
            .receive_layer(layer, false, false, false)?
            .ok_or_else(|| Error::new("missing speculative prefill wave"))?;
        let plan = Plan::new(cold_ids, &ready.0, &worker.plan[layer], capacity, self.paired_prefill)
            .ok_or_else(|| Error::new("inconsistent prefill wave plan"))?;
        let mut rest = plan.rest.chunks(BANK).peekable();
        let mut start = 0;
        let mut first = true;
        let mut nvme_us = 0;
        let mut bg_nvme_us = 0;
        let mut put_us = 0;
        let mut upload_wait_us = 0;
        loop {
            let (ids, bank, ssd, wait) = ready;
            nvme_us += wait;
            bg_nvme_us += ssd;
            let batch = if first {
                &plan.slots[..plan.first.len()]
            } else {
                let exact = rest
                    .next()
                    .ok_or_else(|| Error::new("unexpected prefill continuation"))?;
                check!(ids == exact, "wrong prefill wave IDs at layer {layer}, slot {start}");
                exact
            };
            let end = start + batch.len();
            check!(
                plan.slots.get(start..end) == Some(batch)
                    && (!first || plan.first.iter().map(|&i| ids.get(i)).eq(batch.iter().map(Some))),
                "wrong prefill staging order at layer {layer}, slot {start}"
            );
            let next = rest.peek().copied().unwrap_or_default();
            let worker = self.prefill_stream.as_mut().expect("checked wave worker");
            worker.queue_after_wave(layer, next)?;
            self.timeline.mark(stream, layer, "bank_gap");
            let began = Instant::now();
            let mut upload = Upload {
                stream,
                bank: Some(bank),
            };
            let bank = upload.bank.as_ref().expect("owned until upload_done");
            if !batch.is_empty() {
                for plane in 0..3 {
                    let items = batch.iter().enumerate().map(|(i, &id)| {
                        let source = if first { plan.first[i] } else { i };
                        (id, bank.plane_slice(plane, source))
                    });
                    self.matrices[plane].put_prefill_wave(
                        stream,
                        &self.resident_layers[layer][plane],
                        start,
                        items,
                        bank.planes[plane].is_vmm(),
                    )?;
                }
                stream.record(&self.upload_done)?;
                self.timeline.mark(stream, layer, "upload");
                put_us += began.elapsed().as_micros() as u64;
                // This point also retires the preceding cold descriptor/count
                // DMA. Its host slot can now be rewritten without a stream drain.
                // This wait can include the previous hot or cold computation.
                // Count it separately from host upload time as on hot-first.
                let wait_began = Instant::now();
                self.device.reach(&self.upload_done)?;
                upload_wait_us += wait_began.elapsed().as_micros() as u64;
                let mask = plan.task_mask(batch);
                tasks += self.launch_prefill_subset(
                    on,
                    p,
                    rows,
                    experts,
                    layer,
                    count,
                    active,
                    active_counts,
                    &mask,
                    PrefillSubset::Staged(tasks),
                )?;
            }
            let worker = self.prefill_stream.as_mut().expect("checked wave worker");
            worker.kick_after(layer, upload.bank.take().expect("completed wave"));
            start = end;
            if next.is_empty() {
                break;
            }
            ready = worker
                .receive_layer(layer, false, false, false)?
                .ok_or_else(|| Error::new("missing exact prefill wave"))?;
            first = false;
        }
        check!(start == plan.slots.len(), "incomplete prefill waves for layer {layer}");
        let mut slot_of = [usize::MAX; EXPERTS];
        for (slot, &id) in plan.slots.iter().enumerate() {
            slot_of[id as usize] = slot;
        }
        self.staged_cache = Some(StagedLayerCache {
            layer,
            slot_of,
            used_slots: start,
        });
        if self.shared.is_some() && prefill_seed_enabled_env() {
            let max_seed = prefill_seed_max_env();
            if max_seed > 0 {
                self.pending_seed = Some(PendingPrefillSeed {
                    layer,
                    max_seed,
                    active_counts: paired_counts.unwrap_or_else(|| active_counts.to_vec()),
                    cold_staging_slot: slot_of,
                });
            }
        }
        if let Some(shared) = &self.shared
            && let Ok(mut g) = shared.lock()
            && !g.offload.prefill_seed_only()
        {
            let _ = g.plan_lookahead(layer, active, cold_ids);
        }
        if let Some(rank) = self.prefill_stream.as_ref().and_then(|pf| pf.trace_rank) {
            eprintln!(
                "TP2_PREFILL_WAVES rank={rank} layer={layer} exact={} first={} rest={} staged={start} tasks={tasks} upload_wait_us={upload_wait_us}",
                cold_ids.len(),
                plan.first.len(),
                plan.rest.len(),
            );
        }
        self.atomic_stats
            .staging_fallback_layers
            .fetch_add(1, Ordering::Relaxed);
        self.atomic_stats.hot_experts.fetch_add(hits, Ordering::Relaxed);
        self.atomic_stats
            .cold_experts
            .fetch_add(cold_ids.len() as u32, Ordering::Relaxed);
        self.atomic_stats.nvme_us.fetch_add(nvme_us, Ordering::Relaxed);
        self.atomic_stats
            .prefill_bg_nvme_us
            .fetch_add(bg_nvme_us, Ordering::Relaxed);
        self.atomic_stats.gpu_put_us.fetch_add(put_us, Ordering::Relaxed);
        Ok(())
    }
}
