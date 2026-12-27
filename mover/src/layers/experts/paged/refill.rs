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

/// DS41_PREFILL_URING=refill + DS41_TP2_PREFILL_FIXED=1. Keep the ordinary
/// worker ring usable even when a kernel rejects long-term pins on CUDA VMM.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Fixed {
    Off,
    Requested,
    Active,
}

impl Fixed {
    pub(super) fn requested(world_size: u8, setting: Option<&str>) -> Self {
        if world_size == 2 && setting == Some("1") {
            Self::Requested
        } else {
            Self::Off
        }
    }

    fn prepare(&mut self, bank: &mut PrefillStreamBank, read: &Read) {
        if *self == Self::Off {
            bank.fixed = None;
            return;
        }
        let result = if !matches!(read, Read::Full) {
            Err(Error::new("split bank"))
        } else if bank.fixed.is_some() {
            return;
        } else {
            bank.register_planes()
        };
        match result {
            Ok(()) if *self == Self::Requested => {
                *self = Self::Active;
                eprintln!("TP2_PREFILL_FIXED active=true");
            }
            Ok(()) => {}
            Err(e) => {
                // A memlock limit or unsupported mapping should cost at most
                // one failed setup. Never retry a submitted read on this path.
                bank.fixed = None;
                *self = Self::Off;
                eprintln!("TP2_PREFILL_FIXED active=false reason={e}");
            }
        }
    }
}

fn registerable(address: usize, len: usize) -> bool {
    // Linux io_uring limits each registered iovec to 1 GiB. TP2 planes
    // are multiples of 64 KiB, including on 64 KiB page kernels.
    address != 0
        && address.is_multiple_of(PrefillStreamBank::ALIGN)
        && (1..=1 << 30).contains(&len)
        && len.is_multiple_of(PrefillStreamBank::ALIGN)
        && address.checked_add(len).is_some()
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
    fn register_planes(&mut self) -> Result<()> {
        let [PrefillPlaneBuf::Vmm(w1), PrefillPlaneBuf::Vmm(w3), PrefillPlaneBuf::Vmm(w2)] = &self.planes else {
            return Err(Error::new("requires three VMM planes"));
        };
        let buffers: [&dyn Memory; 3] = [w1, w3, w2];
        check!(
            self.offsets == [0; 3] && buffers.iter().all(|p| registerable(p.start() as usize, p.len())),
            "unsupported prefill bank offsets or capacities"
        );
        let ring = Uring::new(1024).map_err(|e| Error(format!("bank ring setup: {e}")))?;
        // SAFETY: fixed precedes planes in drop order, and all reallocations,
        // release and W2 detachment drop it first. Flight drains or quarantines
        // the entire bank before returning access to any plane.
        unsafe { ring.register(&buffers) }.map_err(|e| Error(format!("bank registration: {e}")))?;
        self.fixed = Some(ring);
        Ok(())
    }

    pub(super) fn defer_w2(
        &mut self,
        layer: usize,
        suffix: usize,
    ) -> (Self, mpsc::Sender<Result<(PrefillPlaneBuf, u64)>>) {
        debug_assert!(self.pending_w2.is_none());
        self.fixed = None;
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
            self.bank.fixed = None;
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
        let fixed = self.bank.fixed.is_some();
        let ring = self.bank.fixed.as_mut().unwrap_or(&mut u.uring);
        let n = planes.sqes(slots.len(), u.large);
        let pad = planes.padding(slots.len());
        check!(
            self.pending + n <= ring.entries() as usize && ring.waiting() == 0,
            "prefill refill SQ capacity"
        );
        check!(self.pad_used + pad <= PAD_PAGES, "prefill refill padding exhausted");
        // All offsets and slots are validated before the first submission.
        // No plane slice is borrowed again before the final CQE.
        let mut push = |from: u64, to: *mut u8, len: usize, buffer: Option<u16>| -> Result<()> {
            let read = Work::Read {
                file: u.io.fd,
                from,
                to,
                len: len as u32,
                buffer,
            };
            // SAFETY: distinct destinations, kept alive through drain by Flight.
            let ok = unsafe { ring.push(read, len as u64) };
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
                        fixed.then_some(plane as u16),
                    )?;
                }
            }
        }
        let pages = self.pads.as_ref().unwrap().start();
        for _ in 0..pad {
            push(0, pages.wrapping_add(self.pad_used * ALIGN), ALIGN, None)?;
            self.pad_used += 1;
        }
        check!(ring.waiting() as usize == n, "prefill refill SQ count");
        self.pending += n;
        let result = submit_uring_all(ring, n, &mut u.faulted);
        if result.is_err() {
            // A failed enter may still have consumed part of this submission.
            self.pending -= (ring.waiting() as usize).min(n);
            ring.take_back();
        }
        result
    }

    fn reap(&mut self, count: usize) -> Result<()> {
        let u = &mut *self.engine;
        let ring = self.bank.fixed.as_mut().unwrap_or(&mut u.uring);
        let spin = Instant::now() + URING_CQ_SPIN_DURATION;
        let mut remaining = count;
        let mut failed = None;
        while remaining != 0 {
            if let Some(ans) = ring.next_answer() {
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
                match ring.enter(0, 1, false, URING_ENTER_TIMEOUT) {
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
        self.fixed.prepare(bank, &read);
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
                        flight.bank.fixed.as_mut().unwrap_or(&mut flight.engine.uring).take_back();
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
    fn fixed_requires_explicit_tp2_and_a_registerable_plane() {
        assert_eq!(Fixed::requested(2, Some("1")), Fixed::Requested);
        for rank_count in [1, 3, 4] {
            assert_eq!(Fixed::requested(rank_count, Some("1")), Fixed::Off);
        }
        for setting in [None, Some("0"), Some("true")] {
            assert_eq!(Fixed::requested(2, setting), Fixed::Off);
        }
        let start = PrefillStreamBank::ALIGN;
        for n in 1..=EXPERTS {
            assert_eq!(registerable(start, n * PLANE), n * PLANE <= 1 << 30);
        }
        assert!(registerable(start, 1 << 30));
        assert!(!registerable(start, (1 << 30) + start));
        assert!(!registerable(0, PLANE));
        assert!(!registerable(start + 1, PLANE));
        assert!(!registerable(start, 0));
        assert!(!registerable(start, PLANE - 1));
        assert!(!registerable(usize::MAX - start + 1, PLANE));
    }

    #[test]
    fn fixed_falls_back_before_submit_without_changing_bank() {
        let mut bank = PrefillStreamBank::new(None, ALIGN);
        bank.ensure_experts(2).unwrap();
        let pointers = bank.aligned_slices_mut(2).map(|s| s.as_mut_ptr());
        for mode in [Read::Full, Read::SplitUp, Read::FinishDown(1)] {
            let mut state = Fixed::Requested;
            state.prepare(&mut bank, &mode);
            assert_eq!(state, Fixed::Off);
            assert!(bank.fixed.is_none());
            assert_eq!(pointers, bank.aligned_slices_mut(2).map(|s| s.as_mut_ptr()));
        }
    }

    // CPU-only stand-in: same ring, plane indices and IRQ padding, backed by
    // ordinary Pages. Requires a Linux sandbox allowing uring and >8 MiB memlock.
    #[cfg(target_os = "linux")]
    #[test]
    fn fixed_reuses_bank_ring_and_drains_short_reads() {
        use std::mem::ManuallyDrop;
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::os::unix::fs::FileExt;

        let (Ok(uring), Ok(registered)) = (Uring::new(1024), Uring::new(1024)) else {
            return;
        };
        let data = [0; 3].map(|_| Pages::new(PLANE, 0xff).unwrap());
        // SAFETY: on success, keep the targets even on unwind. Release them
        // only after the last CQE and bank ring destruction.
        if unsafe { registered.register(&[&data[0], &data[1], &data[2]]) }.is_err() {
            return;
        }
        let data = ManuallyDrop::new(data);
        let mut bank = PrefillStreamBank::new(None, PLANE);
        bank.fixed = Some(registered);
        // SAFETY: valid name and flags, ownership of a new fd on success.
        let fd = unsafe { libc::memfd_create(c"prefill-test".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        // SAFETY: the new descriptor has exactly one owner.
        let file = unsafe { std::fs::File::from_raw_fd(fd) };
        file.set_len((3 * PLANE) as u64).unwrap();
        let bases = [[0, PLANE as u64, (2 * PLANE) as u64]];
        let mut engine = PrefillUring {
            uring,
            fixed: Fixed::Active,
            pad_buf: Pages::new(ALIGN, 0).unwrap(),
            w2_scratch: Pages::new(ALIGN, 0).unwrap(),
            io: ExpbIoInfo {
                fd: file.as_raw_fd(),
                w_bytes: PLANE,
                off_w1: 0,
                off_w3: PLANE,
                off_w2: 2 * PLANE,
                total_file_bytes: (3 * PLANE) as u64,
                verify_sha256: false,
            },
            w2_max_aligned: PLANE,
            max_batch: 12,
            large: false,
            last_io: Instant::now(),
            faulted: false,
        };
        for (large, short) in [(false, false), (true, false), (false, true)] {
            engine.large = large;
            engine.fixed.prepare(&mut bank, &Read::Full);
            assert!(bank.fixed.is_some());
            for (i, from) in bases[0].iter().enumerate() {
                file.write_all_at(&[i as u8 + 1 + large as u8], *from).unwrap();
            }
            if short {
                file.set_len((2 * PLANE) as u64).unwrap();
            }
            let mut flight = Flight {
                engine: &mut engine,
                bank: &mut bank,
                planes: data.each_ref().map(Memory::start),
                pads: Some(Pages::new(PAD_PAGES * ALIGN, 0).unwrap()),
                pad_used: 0,
                pending: 0,
            };
            flight.submit(0..1, &[0], &bases, Planes::All).unwrap();
            assert_eq!(flight.pending, Planes::All.sqes(1, large));
            assert_eq!(flight.reap(flight.pending).is_err(), short);
            assert_eq!(flight.pending, 0);
            drop(flight);
            if !short {
                for (i, plane) in data.iter().enumerate() {
                    // SAFETY: all reads have been answered, no further writes during inspection.
                    let first = unsafe { disk_bytes(plane, 0..1) };
                    assert_eq!(first, &[i as u8 + 1 + large as u8]);
                }
            }
        }
        bank.release();
        assert!(bank.fixed.is_none());
        drop(ManuallyDrop::into_inner(data));
    }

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
