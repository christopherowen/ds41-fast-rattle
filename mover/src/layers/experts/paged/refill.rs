//! Continuous io_uring submission for page-aligned TP2 expert packs.
use super::*;
use mover_paging::prefill_reads::refill::{ALIGN, Action, MDTS, PLANE, Planes, Window, offsets, split_suffix};

pub(super) fn enabled(world_size: u8, engine: Option<&PrefillUring>) -> bool {
    world_size == 2
        && std::env::var("DS41_PREFILL_URING").as_deref() == Ok("refill")
        && engine.is_some_and(|u| {
            u.io.w_bytes == PLANE && u.io.off_w2.is_multiple_of(ALIGN) && u.max_batch == 12 && u.uring.entries() >= 1024
        })
}

pub(super) enum Read {
    Full,
    SplitUp,
    FinishDown(usize),
}

/// The read worker owns the entire third allocation, including the immutable
/// prefix. No consumer can borrow it until all W2 CQEs have been validated.
pub(super) struct PendingW2 {
    rx: mpsc::Receiver<Result<(PrefillPlaneBuf, u64)>>,
    layer: usize,
    suffix: usize,
    vmm: bool,
}

impl PrefillStreamBank {
    pub(super) fn defer_w2(
        &mut self,
        layer: usize,
        suffix: usize,
    ) -> (Self, mpsc::Sender<Result<(PrefillPlaneBuf, u64)>>) {
        debug_assert!(self.pending_w2.is_none());
        let (tx, rx) = mpsc::channel();
        let mut third = Self::new(self.ctx.clone(), self.w_bytes);
        third.offsets[2] = self.offsets[2];
        third.planes[2] = std::mem::replace(&mut self.planes[2], PrefillPlaneBuf::Empty);
        self.pending_w2 = Some(PendingW2 {
            rx,
            layer,
            suffix,
            vmm: third.planes[2].is_vmm(),
        });
        (third, tx)
    }

    pub(super) fn join_w2(&mut self, trace_rank: Option<usize>) -> Result<(u64, u64)> {
        let Some(pending) = self.pending_w2.take() else {
            return Ok((0, 0));
        };
        let start = Instant::now();
        let (down, ssd_us) = pending
            .rx
            .recv()
            .map_err(|_| Error::new("prefill W2 worker stopped"))??;
        let wait_us = start.elapsed().as_micros() as u64;
        self.planes[2] = down;
        if let Some(rank) = trace_rank {
            eprintln!(
                "TP2_PREFILL_DOWN rank={rank} layer={} suffix={} ssd_us={ssd_us} wait_us={wait_us}",
                pending.layer, pending.suffix,
            );
        }
        Ok((ssd_us, wait_us))
    }

    pub(super) fn pending_vmm(&self) -> bool {
        self.pending_w2.as_ref().is_some_and(|p| p.vmm)
    }
}

// Each prefix or suffix has at most two padded submissions: the initial
// twelve and a partial tail. Eight-expert refills never require padding.
const PAD_PAGES: usize = 4 * 7;

struct Flight<'a> {
    engine: &'a mut PrefillUring,
    bank: &'a mut PrefillStreamBank,
    planes: [*mut u8; 3],
    pads: Option<Pages>,
    pad_used: usize,
    pending: usize,
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        if self.pending != 0 {
            // Unrecoverable wait failure or unwind. As in mover_disk::reader,
            // quarantine DMA targets until process exit instead of returning
            // them to the consumer or allocator while the kernel can write.
            self.engine.faulted = true;
            let empty = PrefillStreamBank::new(None, PLANE);
            std::mem::forget(std::mem::replace(self.bank, empty));
            std::mem::forget(self.pads.take());
        }
    }
}

impl Flight<'_> {
    fn submit(
        &mut self,
        slots: std::ops::Range<usize>,
        cold: &[u32],
        bases: &[[u64; 3]],
        planes: Planes,
    ) -> Result<()> {
        let u = &mut *self.engine;
        let n = planes.sqes(slots.len(), u.large);
        let pad = planes.padding(slots.len());
        check!(
            self.pending + n <= u.uring.entries() as usize && u.uring.waiting() == 0,
            "prefill refill SQ capacity"
        );
        check!(self.pad_used + pad <= PAD_PAGES, "prefill refill padding exhausted");
        // All offsets and slots are validated before the first submission.
        // No plane slice is borrowed again before the final CQE.
        let mut push = |from: u64, to: *mut u8, len: usize| -> Result<()> {
            let read = Work::Read {
                file: u.io.fd,
                from,
                to,
                len: len as u32,
                buffer: None,
            };
            // SAFETY: distinct destinations, kept alive through drain by Flight.
            let ok = unsafe { u.uring.push(read, len as u64) };
            check!(ok, "prefill refill SQ full");
            Ok(())
        };
        let stripe = if u.large { PLANE } else { MDTS };
        for slot in slots {
            let source = bases[cold[slot] as usize];
            for plane in planes.indices() {
                let (base, dest) = (source[plane], self.planes[plane]);
                for off in (0..PLANE).step_by(stripe) {
                    push(
                        base + off as u64,
                        dest.wrapping_add(slot * PLANE + off),
                        stripe.min(PLANE - off),
                    )?;
                }
            }
        }
        let pages = self.pads.as_ref().unwrap().start();
        for _ in 0..pad {
            push(0, pages.wrapping_add(self.pad_used * ALIGN), ALIGN)?;
            self.pad_used += 1;
        }
        check!(u.uring.waiting() as usize == n, "prefill refill SQ count");
        self.pending += n;
        let result = submit_uring_all(&mut u.uring, n, &mut u.faulted);
        if result.is_err() {
            // A failed enter may still have consumed part of this submission.
            self.pending -= (u.uring.waiting() as usize).min(n);
            u.uring.take_back();
        }
        result
    }

    fn reap(&mut self, count: usize) -> Result<()> {
        let u = &mut *self.engine;
        let spin = Instant::now() + URING_CQ_SPIN_DURATION;
        let mut remaining = count;
        let mut failed = None;
        while remaining != 0 {
            if let Some(ans) = u.uring.next_answer() {
                self.pending -= 1;
                remaining -= 1;
                if u64::from(ans.got) != ans.name && failed.is_none() {
                    failed = Some(Error(format!(
                        "prefill refill read got {} expected {}",
                        ans.got as i32, ans.name
                    )));
                    // Never refill after a short read. Drain even out-of-order
                    // completions for the rest of this window.
                    remaining = self.pending;
                }
            } else if Instant::now() < spin {
                std::hint::spin_loop();
            } else {
                match u.uring.enter(0, 1, false, URING_ENTER_TIMEOUT) {
                    Ok(_) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(Error(format!("prefill refill wait failed: {e}"))),
                }
            }
        }
        u.last_io = Instant::now();
        if self.pending == 0 {
            self.pad_used = 0;
        }
        failed.map_or(Ok(()), Err)
    }
}

impl PrefillUring {
    /// Once W1/W3 have been published this job must not observe the next
    /// layer's cancellation flag. Finish every remaining W2 or return an error.
    pub(super) fn finish_down(
        &mut self,
        file: &ExpertFile,
        layer: usize,
        cold: &mut Vec<u32>,
        mut third: PrefillStreamBank,
        start: usize,
        track_reads: bool,
    ) -> Result<(PrefillPlaneBuf, u64)> {
        let t0 = Instant::now();
        let mut done = 0;
        let mut parked = Duration::ZERO;
        self.read_replenished(
            file,
            layer,
            cold,
            &mut third,
            &mut None,
            &AtomicBool::new(false),
            track_reads,
            &mut done,
            &mut None,
            &mut 0,
            &mut parked,
            Read::FinishDown(start),
        )?;
        check!(done == cold.len(), "incomplete prefill W2 suffix");
        third.publish_reads();
        Ok((
            std::mem::replace(&mut third.planes[2], PrefillPlaneBuf::Empty),
            t0.elapsed().as_micros() as u64,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_replenished(
        &mut self,
        file: &ExpertFile,
        layer: usize,
        cold: &mut Vec<u32>,
        bank: &mut PrefillStreamBank,
        routes: &mut Option<Arc<PrefillRoutes>>,
        cancel: &AtomicBool,
        track_reads: bool,
        done: &mut usize,
        before_exact: &mut Option<usize>,
        pruned: &mut usize,
        parked: &mut Duration,
        read: Read,
    ) -> Result<Option<usize>> {
        check!(
            !self.faulted && bank.w_bytes == PLANE && cold.len() <= EXPERTS,
            "invalid prefill refill job"
        );
        if cold.is_empty() || cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        let mut bases = [[0; 3]; EXPERTS];
        for &eid in cold.iter() {
            check!((eid as usize) < EXPERTS, "invalid prefill expert {eid}");
            let base = file.expb_entry_offset(layer, eid as usize)?;
            bases[eid as usize] = offsets(base, self.io.off_w2, self.io.total_file_bytes)
                .ok_or_else(|| Error::new("misaligned or out-of-bounds prefill read"))?;
        }
        let mut window = Window::default();
        let down_only = matches!(read, Read::FinishDown(_));
        let planes = if let Read::FinishDown(start) = read {
            check!(start < cold.len() && routes.is_none(), "invalid prefill W2 suffix");
            window.issued = start;
            let offset = bank.offsets[2];
            let p = &mut bank.planes[2].as_mut_slice()[offset..offset + cold.len() * PLANE];
            [null_mut(), null_mut(), p.as_mut_ptr()]
        } else {
            bank.aligned_slices_mut(cold.len()).map(|p| p.as_mut_ptr())
        };
        check!(
            planes.iter().all(|&p| (p as usize).is_multiple_of(ALIGN)),
            "unaligned prefill bank"
        );
        let mut flight = Flight {
            engine: self,
            bank,
            planes,
            pads: Some(Pages::new(PAD_PAGES * ALIGN, 0)?),
            pad_used: 0,
            pending: 0,
        };
        let mut deferred = None;
        let mut reading = None;
        loop {
            let action = window.next(
                cold,
                routes.as_deref(),
                flight.engine.large,
                flight.pending,
                cancel.load(Ordering::Acquire),
            );
            match action {
                Action::Submit(slots) => {
                    if track_reads && reading.is_none() {
                        reading = Some(mover_engram::store::BankRead::begin_at(layer));
                    }
                    if !down_only {
                        deferred = split_suffix(matches!(read, Read::SplitUp), window.before_exact, cold.len());
                    }
                    let planes = if down_only {
                        Planes::Down
                    } else if deferred.is_some() {
                        Planes::Up
                    } else {
                        Planes::All
                    };
                    if let Err(error) = flight.submit(slots, cold, &bases, planes) {
                        flight.engine.faulted = true;
                        flight.engine.uring.take_back();
                        flight.reap(flight.pending)?;
                        return Err(error);
                    }
                }
                Action::Reap(count) => {
                    if let Err(error) = flight.reap(count) {
                        flight.engine.faulted = true;
                        return Err(error);
                    }
                }
                Action::Wait => {
                    drop(reading.take());
                    if let Some(r) = routes {
                        *parked += r.wait_for_suffix(window.issued, Duration::from_secs(1));
                    }
                }
                Action::Finish => {
                    *done = window.issued;
                    *before_exact = window.before_exact;
                    *pruned = window.pruned;
                    return Ok(deferred);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detached_down_keeps_prefix_and_cannot_be_resized() {
        let mut bank = PrefillStreamBank::new(None, ALIGN);
        bank.ensure_experts(12).unwrap();
        for (i, plane) in bank.aligned_slices_mut(12).into_iter().enumerate() {
            plane.fill((i + 1) as u8);
        }
        let (mut third, tx) = bank.defer_w2(14, 8);
        assert!(bank.ensure_experts_preserving(12, 13).is_err());
        assert_eq!(bank.planes[2].len(), 0);
        assert_eq!(third.planes[0].len() + third.planes[1].len(), 0);
        assert_eq!(bank.plane_slice(0, 10), &[1; ALIGN]);
        assert_eq!(bank.plane_slice(1, 10), &[2; ALIGN]);
        let start = third.offsets[2] + 4 * ALIGN;
        third.planes[2].as_mut_slice()[start..start + 8 * ALIGN].fill(9);
        let plane = std::mem::replace(&mut third.planes[2], PrefillPlaneBuf::Empty);
        assert!(tx.send(Ok((plane, 17))).is_ok());
        assert_eq!(bank.join_w2(None).unwrap().0, 17);
        assert_eq!(bank.join_w2(None).unwrap(), (0, 0));
        bank.ensure_experts_preserving(12, 13).unwrap();
        assert_eq!(bank.plane_slice(2, 3), &[3; ALIGN]);
        assert_eq!(bank.plane_slice(2, 4), &[9; ALIGN]);
        assert_eq!(bank.plane_slice(2, 11), &[9; ALIGN]);
    }

    #[test]
    fn detached_down_fails_closed_on_worker_failure() {
        for abandoned in [false, true] {
            let mut bank = PrefillStreamBank::new(None, ALIGN);
            bank.ensure_experts(8).unwrap();
            let (_third, tx) = bank.defer_w2(9, 8);
            if !abandoned {
                assert!(tx.send(Err(Error::new("short read"))).is_ok());
            }
            drop(tx);
            assert!(bank.join_w2(None).is_err());
            assert_eq!(bank.planes[2].len(), 0);
        }
    }
}
