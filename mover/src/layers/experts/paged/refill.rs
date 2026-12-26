//! Continuous io_uring submission for page-aligned TP2 expert packs.
use super::*;
use mover_paging::prefill_reads::refill::{
    ALIGN, Action, MDTS, PLANE, Window, offsets, padding, sqes,
};

pub(super) fn enabled(world_size: u8, engine: Option<&PrefillUring>) -> bool {
    world_size == 2
        && std::env::var("DS41_PREFILL_URING").as_deref() == Ok("refill")
        && engine.is_some_and(|u| {
            u.io.w_bytes == PLANE
                && u.io.off_w2.is_multiple_of(ALIGN)
                && u.max_batch == 12
                && u.uring.entries() >= 1024
        })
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
    ) -> Result<()> {
        let u = &mut *self.engine;
        let n = sqes(slots.len(), u.large);
        let pad = padding(slots.len());
        check!(
            self.pending + n <= u.uring.entries() as usize && u.uring.waiting() == 0,
            "prefill refill SQ capacity"
        );
        check!(
            self.pad_used + pad <= PAD_PAGES,
            "prefill refill padding exhausted"
        );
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
            for (base, dest) in source.into_iter().zip(self.planes) {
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
    ) -> Result<()> {
        check!(
            !self.faulted && bank.w_bytes == PLANE && cold.len() <= EXPERTS,
            "invalid prefill refill job"
        );
        if cold.is_empty() || cancel.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut bases = [[0; 3]; EXPERTS];
        for &eid in cold.iter() {
            check!((eid as usize) < EXPERTS, "invalid prefill expert {eid}");
            let base = file.expb_entry_offset(layer, eid as usize)?;
            bases[eid as usize] = offsets(base, self.io.off_w2, self.io.total_file_bytes)
                .ok_or_else(|| Error::new("misaligned or out-of-bounds prefill read"))?;
        }
        let planes = bank.aligned_slices_mut(cold.len()).map(|p| p.as_mut_ptr());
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
        let mut window = Window::default();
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
                    if let Err(error) = flight.submit(slots, cold, &bases) {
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
                    return Ok(());
                }
            }
        }
    }
}
