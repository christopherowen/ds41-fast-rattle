//! Gathers, in which each rank ends up with the parts of all, swaps, in which each has a part for each, and the bands
//! of the experts' output of long prompts.

use super::Cluster;
use super::ahead::Hints;
use super::launches::{Bytes, LOOKS, LOOKS_FOR_ROOM, Parts, blocks, for_words, is_main, launch, most_blocks};
use super::slots::{What, Which};
use crate::check;
use crate::device::Stream;
use crate::error::Result;
use crate::memory::{Read, Write};
use crate::ring::{Band, Columns, Ring};
use ds41_common::Quad;
use ds41_ring::pairs::LAST;
use ds41_ring::state::op;
use mover_ring::layout::{PEERS, RANKS};
use mover_ring::rounds::{AREA, ONE_PHASE};
use mover_ring::topology::WorldSize;
use std::cell::RefCell;
use std::sync::atomic::Ordering::{Relaxed, Release};

/// The most bytes of a rank's part in one slot, for gathers, and for swaps, whose send buffer has parts for all.
/// `roce_chunk_bytes_`, and `kRingSlotTxBytes / 4`.
const IN_A_SLOT: usize = AREA as usize;
const TO_EACH: usize = mover_ring::drive::most::TO_EACH as usize;
/// Up to so many numbers or bytes of each rank, a kernel with a single block sends, and another waits and takes.
const FEW_HALVES: usize = 20480;
const FEW_BYTES: usize = 32 << 10;
/// From so many bytes on it pays to have several loads under way: `ds41_ring_stage_tx_bytes_wide_kernel`.
const MANY_BYTES: usize = 64 << 10;
/// `kRingFlagOutputBf16`: the sums of a band go out as bf16.
const TO_HALVES: u32 = 1 << 3;

/// Sends and takes the pieces of something that needs several slots. If they are big, the next piece goes out before
/// the last one is taken, and the taker then has to look one operation back.
fn in_pieces(
    count: usize, first: usize, mut send: impl FnMut(usize) -> Result<()>,
    mut take: impl FnMut(usize, u64) -> Result<()>,
) -> Result<()> {
    // Only then does a piece go out in phases, one peer after another, so that there is time to use.
    let overlap = count > 1 && first > ONE_PHASE as usize;
    for piece in 0..count {
        if piece == 0 || !overlap {
            send(piece)?;
        }
        let next = overlap && piece + 1 < count;
        if next {
            send(piece + 1)?;
        }
        take(piece, u64::from(next))?;
    }
    Ok(())
}

/// How many threads work on so many bytes: each moves 16 if all is a multiple of that.
fn work(bytes: usize, apart: usize, parts: usize) -> usize {
    if (bytes | apart).is_multiple_of(16) { parts * bytes / 16 } else { parts * bytes }
}

/// A piece of what the ranks gather.
struct Taken {
    /// Its first byte, and how many it has, of each rank.
    from: usize,
    count: usize,
    lag: u64,
    /// This rank's part is there already.
    peers_only: bool,
    is_wide: bool,
    /// The most blocks.
    most: usize,
    flags: u32,
}

impl Cluster {
    /// `ring_allgather_bf16`.
    pub(super) fn gather_halves(&self, on: &Stream, own: &Read<'_, u16>, all: &mut Write<'_, u16>) -> Result<()> {
        const MOST: usize = IN_A_SLOT / 2;
        let (each, flags) = (own.len(), self.flags()?);
        check!(all.len() == RANKS * each, "quarters of {each} numbers for {}", all.len());
        for from in (0..each).step_by(MOST) {
            let count = MOST.min(each - from);
            let part = own.part::<u16>(from..from + count)?;
            if count <= FEW_HALVES {
                self.sends(on, op::GATHER_BF16, count, 2, None)?;
                let Parts { control, state, slab } = self.parts()?;
                launch!(self, on, 1 x 512, send_bf16_512.prepare_send_bf16_512,
                    send_bf16_512(&control, &state, &slab, &part, op::GATHER_BF16, flags));
            } else {
                self.send(on, Bytes::Halves(&part), for_words(count.div_ceil(2), 48), op::GATHER_BF16, flags)?;
            }
            self.take_some_halves(on, &mut all.part(from..)?, count, each)?;
            self.takes(on, Which::Last(0), false)?;
        }
        Ok(())
    }

    /// Waits for `count` bf16 of each rank, and puts them `apart` from each other into `out`.
    fn take_some_halves(&self, on: &Stream, out: &mut Write<'_, u16>, count: usize, apart: usize) -> Result<()> {
        let Parts { control, state, slab } = self.parts()?;
        let (n, apart) = (count as u64, apart as u64);
        if count <= FEW_HALVES {
            launch!(self, on, 1 x 512, wait_and_gather_bf16_512.prepare_wait_and_gather_bf16_512,
                wait_and_gather_bf16_512(&control, &state, &slab, out, n, apart, 0, LOOKS));
        } else {
            self.wait_for_bytes(on, 2 * count, 0, &Hints::default())?;
            let work = if count.is_multiple_of(8) { RANKS * count / 8 } else { RANKS * count };
            let blocks = blocks(work, 48);
            launch!(self, on, blocks x 256, receive.prepare_gather_bf16,
                gather_bf16(&state, &slab, out, n, apart));
        }
        Ok(())
    }

    /// `ring_direct_mr_wait_allgather_bf16`.
    pub(super) fn wait_for_halves(&self, on: &Stream, each: usize, next: Option<&Read<'_, u8>>) -> Result<()> {
        check!(0 < each && each <= IN_A_SLOT / 2, "{each} numbers of each rank in one slot");
        let w = self.topology.world.as_u32();
        if self.slab.control().ranks.load(Relaxed) != w {
            self.slab.control().ranks.store(w, Release);
        }
        self.wait_for_bytes(on, 2 * each, 0, &Hints::only(next)?)?;
        self.takes(on, Which::Placed(What::new(op::GATHER_BF16, each, 2)), true)
    }

    /// `ring_direct_mr_finish_allgather_bf16`.
    pub(super) fn take_halves(&self, on: &Stream, all: &mut Write<'_, u16>) -> Result<()> {
        let ranks = self.topology.world.as_usize();
        let w = self.topology.world.as_u32();
        let each = all.len() / ranks;
        check!(all.len().is_multiple_of(ranks), "{ranks} parts of {} numbers", all.len());
        check!(0 < each && each <= IN_A_SLOT / 2, "{each} numbers of each rank in one slot");
        if self.slab.control().ranks.load(Relaxed) != w {
            self.slab.control().ranks.store(w, Release);
        }
        if self.topology.world == WorldSize::Tp4 {
            self.take_some_halves(on, all, each, each)?;
        } else {
            let Parts { control, state, slab } = self.parts()?;
            let (n, apart) = (each as u64, each as u64);
            if each <= FEW_HALVES {
                launch!(self, on, 1 x 512, wait_and_gather_bf16_512.prepare_wait_and_gather_bf16_512,
                    wait_and_gather_bf16_512(&control, &state, &slab, all, n, apart, 0, LOOKS));
            } else {
                self.wait_for_bytes(on, 2 * each, 0, &Hints::default())?;
                let work = if each.is_multiple_of(8) { ranks * each / 8 } else { ranks * each };
                let blocks = blocks(work, 48);
                launch!(self, on, blocks x 256, receive.prepare_gather_bf16_world,
                    gather_bf16_world(&state, &slab, all, n, apart, w));
            }
        }
        self.takes(on, Which::Placed(What::new(op::GATHER_BF16, each, 2)), false)
    }

    /// `ring_allgather_bytes`. Without `own`, this rank's part is at its place in `all`.
    /// `more` flags say who reads what.
    pub(super) fn gather_bytes(
        &self, on: &Stream, own: Option<&Read<'_, u8>>, all: &mut Write<'_, u8>, more: u32,
    ) -> Result<()> {
        let (each, flags) = (all.len() / RANKS, self.flags()? | more);
        check!(all.len().is_multiple_of(RANKS), "quarters of {} bytes", all.len());
        check!(
            own.is_none_or(|own| own.len() == each),
            "{} bytes for quarters of {each}",
            own.map_or(0, |own| own.len())
        );
        if each == 0 {
            return Ok(());
        }
        if each <= FEW_BYTES {
            return self.gather_few(on, own, all, flags);
        }
        let first = self.rank as usize * each;
        let start = own.map_or(all.cu_deviceptr() + first as u64, |own| own.cu_deviceptr());
        let aligned = each.is_multiple_of(16) && (start | all.cu_deviceptr()).is_multiple_of(16);
        let is_wide = |count: usize| aligned && count >= MANY_BYTES && count.is_multiple_of(16);
        let (most, count) = (most_blocks(on), |piece: usize| IN_A_SLOT.min(each - piece * IN_A_SLOT));
        // Kernels run one after another here, and both steps need it.
        let all = RefCell::new(all);
        in_pieces(
            each.div_ceil(IN_A_SLOT),
            IN_A_SLOT.min(each),
            |piece| {
                let (from, count, all) = (piece * IN_A_SLOT, count(piece), all.borrow());
                let mine = match own {
                    Some(own) => own.part::<u8>(from..from + count)?,
                    None => all.seen(first + from..first + from + count)?,
                };
                let blocks = blocks(work(count, 0, 1), most);
                if is_wide(count) {
                    self.send(on, Bytes::Wide(&*mine.of()?), blocks, op::GATHER_BYTES, flags)
                } else {
                    self.send(on, Bytes::Bytes(&mine), blocks, op::GATHER_BYTES, flags)
                }
            },
            |piece, lag| {
                let (from, count, peers_only) = (piece * IN_A_SLOT, count(piece), own.is_none());
                let taken = Taken { from, count, lag, peers_only, is_wide: is_wide(count), most, flags };
                self.take_bytes(on, &mut all.borrow_mut(), taken)?;
                self.takes(on, Which::Last(lag), false)
            },
        )
    }

    /// Up to 32 KiB of each rank: `ds41_ring_stage_and_signal_bytes_1cta_kernel` and
    /// `ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernel`.
    fn gather_few(&self, on: &Stream, own: Option<&Read<'_, u8>>, all: &mut Write<'_, u8>, flags: u32) -> Result<()> {
        let each = all.len() / RANKS;
        let (n, first) = (each as u64, self.rank as usize * each);
        self.sends(on, op::GATHER_BYTES, each, 1, None)?;
        let Parts { control, state, slab } = self.parts()?;
        macro_rules! with {
            ($threads:literal, $send:ident, $prepare_send:ident, $take:ident, $prepare_take:ident) => {{
                let mine = own.map_or_else(|| all.seen(first..first + each), |own| own.part(..))?;
                launch!(self, on, 1 x $threads, $send.$prepare_send,
                    $send(&control, &state, &slab, &mine, op::GATHER_BYTES, flags));
                drop(mine);
                launch!(self, on, 1 x $threads, $take.$prepare_take,
                    $take(&control, &state, &slab, all, n, n, u32::from(own.is_none()), LOOKS));
            }};
        }
        match each {
            ..=512 => with!(
                32,
                send_bytes_32,
                prepare_send_bytes_32,
                wait_and_gather_bytes_32,
                prepare_wait_and_gather_bytes_32
            ),
            ..=4096 => with!(
                256,
                send_bytes_256,
                prepare_send_bytes_256,
                wait_and_gather_bytes_256,
                prepare_wait_and_gather_bytes_256
            ),
            _ => with!(
                512,
                send_bytes_512,
                prepare_send_bytes_512,
                wait_and_gather_bytes_512,
                prepare_wait_and_gather_bytes_512
            ),
        }
        self.takes(on, Which::Last(0), false)
    }

    /// Takes a piece of what the ranks gather: `launch_wait_unpack`.
    fn take_bytes(&self, on: &Stream, all: &mut Write<'_, u8>, it: Taken) -> Result<()> {
        let Taken { from, count, lag, peers_only, is_wide, most, flags } = it;
        let (each, Parts { control, state, slab }) = (all.len() / RANKS, self.parts()?);
        // Counts and places of the kernel for much are in 16 bytes.
        let [n, apart, at] = [count, each, from].map(|bytes| bytes as u64 / if is_wide { 16 } else { 1 });
        if is_wide && peers_only && (count > ONE_PHASE as usize || self.goes_around(flags, count)) {
            // It comes from one peer after another.
            let (blocks, mut out) = (blocks(count / 16, most), all.part::<Quad>(..)?);
            for peer in self.in_order(flags, count) {
                launch!(self, on, 1 x 32, wait.prepare_wait_for_peer,
                    wait_for_peer(&control, &state, count as u64, peer, lag, LOOKS));
                launch!(self, on, blocks x 256, receive.prepare_gather_bytes_wide,
                    gather_bytes_wide(&state, &slab, &mut out, n, apart, at, lag, peer, peer + 1));
            }
            return Ok(());
        }
        self.wait_for_bytes(on, count, lag, &Hints::default())?;
        let parts = if peers_only { PEERS } else { RANKS };
        let blocks = blocks(work(count, each, parts), most);
        if is_wide {
            launch!(self, on, blocks x 256, receive.prepare_gather_bytes_wide,
                gather_bytes_wide(&state, &slab, &mut *all.part::<Quad>(..)?, n, apart, at, lag, 0, parts as u32));
        } else {
            launch!(self, on, blocks x 256, receive.prepare_gather_bytes,
                gather_bytes(&state, &slab, all, n, apart, at, lag, u32::from(peers_only)));
        }
        Ok(())
    }

    /// `ring_alltoall_bytes`: each rank's partition of `from` goes to that rank (supports `W in {2, 3, 4}`).
    pub(super) fn swap_bytes(&self, on: &Stream, from: &Read<'_, u8>, to: &mut Write<'_, u8>) -> Result<()> {
        let (ranks, peers, w) =
            (self.topology.world.as_usize(), self.topology.world.peers(), self.topology.world.as_u32());
        let (each, flags, most) = (from.len() / ranks, self.flags()?, most_blocks(on));
        let fits = from.len() == to.len() && from.len().is_multiple_of(ranks);
        check!(fits, "{ranks} parts of {} bytes for {}", from.len(), to.len());
        if self.slab.control().ranks.load(Relaxed) != w {
            self.slab.control().ranks.store(w, Release);
        }
        let count = |piece: usize| TO_EACH.min(each - piece * TO_EACH);
        in_pieces(
            each.div_ceil(TO_EACH),
            TO_EACH.min(each),
            |piece| {
                let (n, at) = (count(piece), (piece * TO_EACH) as u64);
                self.sends(on, op::SWAP_BYTES, n, 1, None)?;
                self.wait_for_room(on)?;
                let Parts { state, slab, .. } = self.parts()?;
                let blocks = blocks(work(n, each, peers), most);
                // This rank's own part stays, and `take_swap` finds it in `from`.
                if self.topology.world == WorldSize::Tp4 {
                    launch!(self, on, blocks x 256, swap.prepare_stage_swap,
                        stage_swap(from, &slab, &state, n as u64, each as u64, at, 1));
                } else {
                    launch!(self, on, blocks x 256, swap.prepare_stage_swap_world,
                        stage_swap_world(from, &slab, &state, n as u64, each as u64, at, 1, w));
                }
                self.ring(on, op::SWAP_BYTES, n, 1, flags, -1)
            },
            |piece, lag| {
                let (n, at) = (count(piece), (piece * TO_EACH) as u64);
                self.wait_for_bytes(on, n, lag, &Hints::default())?;
                let Parts { state, slab, .. } = self.parts()?;
                let blocks = blocks(work(n, each, ranks), most);
                if self.topology.world == WorldSize::Tp4 {
                    launch!(self, on, blocks x 256, swap.prepare_take_swap,
                        take_swap(&state, &slab, from, to, n as u64, each as u64, at, lag, 0, each as u64));
                } else {
                    launch!(self, on, blocks x 256, swap.prepare_take_swap_world,
                        take_swap_world(&state, &slab, from, to, n as u64, each as u64, at, lag, 0, each as u64, w));
                }
                self.takes(on, Which::Last(lag), false)
            },
        )
    }

    /// `ring_reducescatter_f32_to_bf16`: each rank gets the sums of its partition of `values` (`W in {2, 3, 4}`).
    pub(super) fn sum_quarters(&self, on: &Stream, values: &Read<'_, f32>, own: &mut Write<'_, u16>) -> Result<()> {
        let (ranks, peers, w) =
            (self.topology.world.as_usize(), self.topology.world.peers(), self.topology.world.as_u32());
        // On TP2 (`peers == 1`), one peer occupies the entire `12 MiB` `AREA` (vs `9 MiB` `TO_EACH`
        // for TP3/TP4), cutting 16K prefill Reduce-Scatter chunks from 19 -> 14 (-26% phase acks).
        let most_chunk = if peers == 1 { (IN_A_SLOT / 4) & !3 } else { (TO_EACH / 4) & !3 };
        let (each, flags, most) = (values.len() / ranks, self.flags()? | TO_HALVES, most_blocks(on).min(32));
        let first = self.rank as usize * each;
        let fits = values.len().is_multiple_of(ranks) && own.len() == each && values.len() <= u32::MAX as usize;
        check!(fits, "{ranks} parts of {} numbers for {}", values.len(), own.len());
        if self.slab.control().ranks.load(Relaxed) != w {
            self.slab.control().ranks.store(w, Release);
        }
        let count = |piece: usize| most_chunk.min(each - piece * most_chunk);
        in_pieces(
            each.div_ceil(most_chunk),
            4 * most_chunk.min(each),
            |piece| {
                let n = count(piece);
                self.sends(on, op::PREFILL_SCATTER, n, 4, None)?;
                self.wait_for_room(on)?;
                let (Parts { state, slab, .. }, blocks) = (self.parts()?, for_words(peers * n, most));
                if self.topology.world == WorldSize::Tp4 {
                    launch!(self, on, blocks x 256, send.prepare_stage_quarters, stage_quarters(
                        &*values.part(..)?, &slab, &state, each as u32, (piece * most_chunk) as u32, n as u32,
                    ));
                    self.ring(on, op::PREFILL_SCATTER, n, 4, flags | self.flags_in_pairs(n), -1)?;
                    return self.add_partners(on, n, None, most);
                }
                launch!(self, on, blocks x 256, send.prepare_stage_quarters_world, stage_quarters_world(
                    &*values.part::<u32>(..)?, &slab, &state, each as u32, (piece * most_chunk) as u32, n as u32, w,
                ));
                self.ring(on, op::PREFILL_SCATTER, n, 4, flags, -1)
            },
            |piece, lag| {
                let (n, blocks) = (count(piece), for_words(count(piece), most));
                let Parts { control, state, slab } = self.parts()?;
                launch!(self, on, 1 x 32, wait.prepare_wait_for_floats,
                    wait_for_floats(&control, &state, n as u64, lag, LOOKS));
                if self.topology.world != WorldSize::Tp4 {
                    launch!(self, on, blocks x 256, receive.prepare_add_quarters_world, add_quarters_world(
                        &state, &slab, &*values.part::<u32>(..)?, own, each as u64, (piece * most_chunk) as u64,
                        n as u64, lag, w,
                    ));
                } else if self.is_in_pairs(n) {
                    let at = piece * most_chunk;
                    launch!(self, on, blocks x 256, pairs.prepare_add_pairs_to_rows, add_pairs_to_rows(
                        &state, &slab, &*values.part(first + at..first + at + n)?, &mut *own.part(at..at + n)?,
                        &mut *on.nothing_mut()?, 0, 0, 0, 0, lag, LAST,
                    ));
                } else {
                    launch!(self, on, blocks x 256, receive.prepare_add_quarters, add_quarters(
                        &state, &slab, &*values.part(..)?, own, each as u64, (piece * most_chunk) as u64, n as u64, lag,
                    ));
                }
                self.takes(on, Which::Last(lag), false)
            },
        )
    }

    /// `ring_w2_direct_mr_reserve_tx`.
    pub(super) fn reserve(&self, on: &Stream, band: Band, own: &mut Write<'_, f32>) -> Result<()> {
        let Band { at, values, empty, empties, ranks, ahead } = band;
        fits(values)?;
        let inside = empties == 0 || empty.checked_add(empties).is_some_and(|end| end <= values);
        check!(
            inside && own.len() == values,
            "a band of {values} numbers with {} here, {empty} and {empties}",
            own.len()
        );
        let w = self.topology.world.as_u32();
        if self.slab.control().ranks.load(Relaxed) != w {
            self.slab.control().ranks.store(w, Release);
        }
        self.fills(on, ahead)?;
        let Parts { control, state, slab } = self.parts()?;
        launch!(self, on, 1 x 32, send.prepare_reserve, reserve(
            &control, &state, &slab, &mut *own.part(..)?, at, values as u32, empty as u32, empties as u32, ranks, ahead,
            LOOKS_FOR_ROOM,
        ));
        Ok(())
    }

    /// `ring_w2_direct_mr_signal_tx`, and with a slot `ring_w2_direct_mr_signal_tx_decoupled`: the kernels that take it
    /// find it there by its number.
    pub(super) fn send_reserved(&self, on: &Stream, values: usize, at: u32, slot: Option<usize>) -> Result<()> {
        fits(values)?;
        check!(at <= i32::MAX as u32, "there is no reservation {at}");
        let flags = self.flags()? | TO_HALVES | self.flags_in_pairs(values);
        self.sends(on, op::PREFILL_SCATTER, values, 4, slot)?;
        let Some(slot) = slot else {
            self.ring(on, op::PREFILL_SCATTER, values, 4, flags, at as i32)?;
            // Whoever takes it may first want a slot that is only free after this.
            return self.add_partners(on, values, None, most_for_bands(on));
        };
        let (slot, Parts { control, state, .. }) = (slot as u32, self.parts()?);
        launch!(self, on, 1 x 1, send.prepare_signal_band,
            signal_band(&control, &state, op::PREFILL_SCATTER, values as u64, 4, flags, at as i32, slot));
        Ok(())
    }

    /// `ring_w2_direct_mr_wait_reduce`, and with a slot `ring_w2_direct_mr_wait_reduce_band` (`W in {2, 3, 4}`).
    pub(super) fn take_band(
        &self, on: &Stream, own: &Read<'_, f32>, values: usize, to: &mut Write<'_, u16>, columns: Columns,
        slot: Option<usize>,
    ) -> Result<()> {
        fits(values)?;
        let Columns { row, count, from, split, lag } = columns;
        let small = [row, count, from, split].iter().all(|&number| number <= i32::MAX as usize);
        check!(small && own.len() == values, "a band of {values} numbers with {} here, in {columns:?}", own.len());
        let w = self.topology.world.as_u32();
        if self.slab.control().ranks.load(Relaxed) != w {
            self.slab.control().ranks.store(w, Release);
        }
        let Parts { control, state, slab } = self.parts()?;
        let (blocks, mut nowhere) = (for_words(values, most_for_bands(on)), on.nothing_mut()?);
        let (row, count, from, split) = (row as u32, count as u32, from as u32, split as i32);
        if let Some(slot) = slot {
            // The stream that has sent it may wait already until its slot is free again.
            self.add_partners(on, values, Some(slot), most_for_bands(on))?;
            let slot = slot as u32;
            launch!(self, on, 1 x 32, wait.prepare_wait_for_band,
                wait_for_band(&control, &state, values as u64, slot, LOOKS));
        } else {
            launch!(self, on, 1 x 32, wait.prepare_wait_for_floats,
                wait_for_floats(&control, &state, values as u64, lag, LOOKS));
        }
        let four = self.topology.world == WorldSize::Tp4;
        if self.is_in_pairs(values) {
            let (lag, band) = slot.map_or((lag, LAST), |slot| (0, slot as u32));
            launch!(self, on, blocks x 256, pairs.prepare_add_pairs_to_rows, add_pairs_to_rows(
                &state, &slab, &*own.part(..)?, to, &mut nowhere, row, count, from, split, lag, band,
            ));
        } else if let Some(slot) = slot {
            let slot = slot as u32;
            if four {
                launch!(self, on, blocks x 256, receive.prepare_add_quarter_to_rows_of_band,
                    add_quarter_to_rows_of_band(
                        &state, &slab, &*own.part(..)?, to, &mut nowhere, row, count, from, split, slot,
                    ));
            } else {
                launch!(self, on, blocks x 256, receive.prepare_add_quarter_to_rows_of_band_world,
                    add_quarter_to_rows_of_band_world(
                        &state, &slab, &*own.part::<u32>(..)?, to, &mut nowhere, row, count, from, split, slot, w,
                    ));
            }
        } else if four {
            launch!(self, on, blocks x 256, receive.prepare_add_quarter_to_rows, add_quarter_to_rows(
                &state, &slab, &*own.part(..)?, to, &mut nowhere, row, count, from, split, lag,
            ));
        } else {
            launch!(self, on, blocks x 256, receive.prepare_add_quarter_to_rows_world,
                add_quarter_to_rows_world(
                    &state, &slab, &*own.part::<u32>(..)?, to, &mut nowhere, row, count, from, split, lag, w,
                ));
        }
        self.takes(on, slot.map_or(Which::Last(lag), Which::Band), false)
    }
}

/// The most blocks of the kernels that add up a band: `prefill_rs_block_cap`.
fn most_for_bands(on: &Stream) -> usize {
    if is_main(on) { 32 } else { 16 }
}

/// Whether each rank's part of a band fits into a slot.
fn fits(values: usize) -> Result<()> {
    check!(0 < values && values <= IN_A_SLOT / 4, "a band of {values} numbers");
    Ok(())
}
