//! The second half of the experts sends its sums over the ring in bands of columns, and the ranks add them up (see
//! `down`). Here they send codes instead of floats (see `codes`). What isn't sure is mended while later bands are on
//! their way. The lines are those of ds41-fast's include/ds41_prefill_w2_cdfp16_cuda.cuh.
//!
//! What a rank sends to another in a band's turn is a part of the slot's send buffer:
//!
//! - 128 bytes that say what follows, a `Head`.
//! - The band's codes and, behind them, a byte for each 32 with their largest exponent. The last two bands have floats.
//! - A bit for each element of the band before, whether this rank isn't sure of its sum.
//! - The lost bits of those elements of the band before that one, of which the other rank wasn't sure. There are 16
//!   bits for each, whose upper one says if there are 16 more. These come after all of the first ones. If more than a
//!   quarter of the elements has them, there are 16 for each. Otherwise only those are there that say something, each
//!   with its element's place in the list.
//!
//! Every band has the same number of elements, a multiple of 256.

use crate::codes::{ZERO, interval, sum, sure_sum, with_rest};
use crate::each;
use crate::lost::{before_and_all, count, list};
use crate::ring::{Control, SLOTS, Slab, State};
use crate::span::{Sink, Span, Word, first, stride};
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Grid, NOTHING, Quad, put};

const MAGIC: u32 = 0x5641_5231;
const MAGIC2: u32 = 0x5031_364C;
/// The bytes of a `Head`.
const HEAD: usize = 128;
/// What `Head::flags` says of a part.
const HAS_FLOATS: u32 = 1;
const HAS_MAP: u32 = 2;
const HAS_LOST: u32 = 4;
const IS_DENSE: u32 = 8;
/// So many blocks can count bits for a rank.
const BLOCKS: usize = 256;
/// No place in a part.
const NOWHERE: u32 = u32::MAX;

/// What begins a part, `P16lPiggybackHeader` (include/ds41_prefill_w2_cdfp16_plan.hpp:123). All places count bytes from
/// the part's beginning.
#[derive(Clone, Copy, Default)]
struct Head {
    bytes: u32,
    flags: u32,
    band: u32,
    elements: u32,
    payload: u32,
    map_at: u32,
    map_bytes: u32,
    lost_at: u32,
    count: u32,
    more: u32,
    lost_bytes: u32,
    bands: u32,
    rank: u32,
}

impl Head {
    /// Writes it past the first-level cache.
    #[inline(always)]
    fn store(self, part: Sink<u8>) {
        let to = part.cast::<Quad>();
        to.store(0, Quad(MAGIC, self.bytes, self.flags, self.band));
        to.store(1, Quad(MAGIC2, self.elements, self.payload, self.map_at));
        to.store(2, Quad(self.map_bytes, self.lost_at, self.count, self.more));
        to.store(3, Quad(self.lost_bytes, self.bands, self.rank, 0));
        each!(I in [4 5 6 7] { to.store(I, NOTHING); });
    }

    /// Reads what another rank sent, and says if it is a head for this band.
    #[inline(always)]
    fn load(part: Span<u8>, band: u32) -> (Self, bool) {
        let from = part.cast::<Quad>();
        let (a, b, c, d) = (from.fresh(0), from.fresh(1), from.fresh(2), from.fresh(3));
        let it = Self {
            bytes: a.1, flags: a.2, band: a.3, elements: b.1, payload: b.2, map_at: b.3, map_bytes: c.0, lost_at: c.1,
            count: c.2, more: c.3, lost_bytes: d.0, bands: d.1, rank: d.2,
        };
        (it, a.0 == MAGIC && b.0 == MAGIC2 && it.band == band)
    }
}

/// The head of a band's part, without lost bits.
#[inline(always)]
fn head(
    state: &State, [band, bands]: [u32; 2], elements: u64, payload: u64, map_bytes: u64,
    [has_floats, has_map]: [u32; 2],
) -> Head {
    let (payload, map_bytes) = (payload as u32, if has_map != 0 { map_bytes as u32 } else { 0 });
    let map_at = HEAD as u32 + payload;
    let floats = if has_floats != 0 { HAS_FLOATS } else { 0 };
    Head {
        bytes: map_at + map_bytes, flags: floats | if has_map != 0 { HAS_MAP } else { 0 }, band,
        elements: elements as u32, payload, map_at: if has_map != 0 { map_at } else { 0 }, map_bytes, bands,
        rank: state.rank.get(), ..Head::default()
    }
}

/// Runs the body for each number below `count` that is this lane's of 32.
#[inline(always)]
fn each_lane(lane: usize, count: usize, body: impl Fn(usize)) {
    let mut i = lane;
    while i < count {
        body(i);
        i += 32;
    }
}

/// The bytes of the first 16 bits of so many elements.
#[inline(always)]
fn rest_bytes(count: u32) -> usize {
    (count as usize * 2).next_multiple_of(16)
}

/// Whether all elements get 16 more bits if `more` of them have some.
#[inline(always)]
fn is_dense(count: u32, more: u32) -> bool {
    count > 0 && more as u64 * 4 > count as u64
}

/// The bytes of all lost bits. `p16l_patch_bytes`.
#[inline(always)]
fn lost_bytes(count: u32, more: u32) -> usize {
    if count == 0 {
        0
    } else if more == 0 {
        rest_bytes(count)
    } else if is_dense(count, more) {
        2 * rest_bytes(count)
    } else {
        rest_bytes(count) + (more as usize * 8).next_multiple_of(16)
    }
}

/// What the kernels of a band tell each other about the lost bits, for each other rank: 16 words of ds41-fast's
/// `d_scalars`.
#[repr(C)]
pub struct Numbers {
    /// The elements in the list, and how many of them have 16 more bits.
    count: Word<u32>,
    more: DeviceAtomicU32,
    /// How many of those are written.
    next: DeviceAtomicU32,
    /// What each other rank's head says.
    is_dense: [Word<u32>; 3],
    lost_at: [Word<u32>; 3],
    its_more: [Word<u32>; 3],
    /// Whether all heads are right. Several blocks may note that one isn't.
    ok: DeviceAtomicU32,
    unused: [Word<u32>; 3],
}

const _: () = assert!(size_of::<Numbers>() == 64);

/// Where a band's elements go in the result, `p16l_store_bf16_strided` (:297): one after another or, with a `stride`,
/// as `columns` of each row from `first` on. If there is a second output, it has the rows from `split` on.
#[derive(Clone, Copy)]
struct Rows {
    a: Sink<u16>,
    b: Sink<u16>,
    stride: usize,
    columns: usize,
    first: usize,
    split: i32,
}

impl Rows {
    #[inline(always)]
    fn new(a: &mut DisjointSlice<u16>, b: &mut DisjointSlice<u16>, [stride, columns, first, split]: [i32; 4]) -> Self {
        let columns = if stride > 0 && columns > 0 { columns as usize } else { 0 };
        Self { a: Sink::of(a), b: Sink::of(b), stride: stride as usize, columns, first: first as usize, split }
    }

    /// Writes element `i`, which has `EACH` numbers.
    #[inline(always)]
    fn put<T: Copy, const EACH: usize>(self, i: usize, value: T) {
        let (a, b) = (self.a.cast::<T>(), self.b.cast::<T>());
        if self.columns == 0 {
            a.put(i, value);
            return;
        }
        let columns = self.columns / EACH;
        let (row, at) = (i / columns, self.first / EACH + i % columns);
        if self.b.len() > 0 && self.split > 0 && row as i32 >= self.split {
            b.put((row - self.split as usize) * (self.stride / EACH) + at, value);
        } else {
            a.put(row * (self.stride / EACH) + at, value);
        }
    }
}

/// By rank: this one's, and those of the others, which are in the order of the receive buffers.
#[inline(always)]
fn by_rank<T: Copy>(rank: u32, own: T, others: [T; 3]) -> [T; 4] {
    let one = |of: u32| match of ^ rank {
        0 => own,
        1 => others[0],
        2 => others[1],
        _ => others[2],
    };
    [one(0), one(1), one(2), one(3)]
}

/// What another rank sent in the last collective.
#[inline(always)]
fn received(state: &State, slab: &[Word<u8>], k: usize) -> Span<u8> {
    let slot = state.slot_of(state.seq.get());
    Slab(slab).at(state.receive[slot][k].get()).read()
}

/// The send buffer that is reserved for a band, if there is one.
#[inline(always)]
fn reserved(state: &State, slab: &[Word<u8>], band: u32) -> Option<Sink<u8>> {
    let it = &state.reserved[band as usize % SLOTS];
    if it.ok.get() == 0 || it.send.get() == 0 { None } else { Some(Slab(slab).at(it.send.get())) }
}

/// The bits of the elements of which a rank isn't sure: this rank's own, or those that another one sent.
#[derive(Clone, Copy)]
struct Map<'a> {
    own: &'a [u32],
    sent: Span<u32>,
}

impl Map<'_> {
    #[inline(always)]
    fn word(self, i: usize) -> u32 {
        if self.own.len() > 0 { self.own[i] } else { self.sent.fresh(i) }
    }
}

/// The map that another rank sent, the grid's row. `place` finds it, and only the first thread asks it.
#[inline(always)]
fn sent_map(state: &State, slab: &[Word<u8>], place: impl Fn(Span<u8>) -> Option<u32>) -> Option<Span<u32>> {
    static mut PLACE: SharedArray<u32, 1> = SharedArray::UNINIT;
    let shared: *mut u32 = (&raw mut PLACE).cast();
    let part = received(state, slab, thread::blockIdx_y() as usize);
    if thread::threadIdx_x() == 0 {
        let at = if state.sees_fault() { None } else { place(part) };
        unsafe { *shared = at.unwrap_or(NOWHERE) };
    }
    thread::sync_threads();
    let at = unsafe { *shared };
    if at == NOWHERE { None } else { Some(part.from(at as usize).cast()) }
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `p16l_reserve_tx_slot_kernel` (line 332): waits for the credit of the next slot, and writes down for the band
    /// where its send buffer is. The first band's heads are written now, as nothing else is known later. If rank 3 has
    /// fewer rows than the others, the `clear` elements from `clear_from` on are zeros: in its own band, or in its part
    /// and in `rest`, the plane of the lost bits.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1), requires = (
        control.len() == 1, state.len() == 1,
    ))]
    pub fn reserve_band(
        control: &[Control], state: &[State], slab: &[Word<u8>], mut own: DisjointSlice<u32>,
        mut rest: DisjointSlice<u16>, band: u32, bands: u32, elements: u64, part_bytes: u64, codes_bytes: u64,
        payload: u64, has_floats: u32, clear_from: u64, clear: u64, spins: u32,
    ) {
        let _ = launch;
        let (control, state) = (&control[0], &state[0]);
        if thread::blockIdx_x() != 0 {
            return;
        }
        let lane = thread::threadIdx_x() as usize;
        let entry = &state.reserved[band as usize % SLOTS];
        let rank = state.rank.get();
        let failed = state.failed.get() != 0;
        warp::sync_mask(u32::MAX);
        if failed {
            if lane == 0 {
                entry.send.set(0);
                entry.rank.set(rank);
                entry.slot.set(0);
                entry.ok.set(0);
                entry.unused.set(0);
                entry.seq.set(0);
            }
            return;
        }
        let seq = state.seq.get().wrapping_add(1);
        let slot = state.slot_of(seq);
        let ok = state.wait_for_credit(control, seq, spins);
        // The vote in there doesn't put the card's reads before this lane's writes. ds41-fast has no barrier here.
        warp::sync_mask(u32::MAX);
        let send = if ok { state.send[slot].get() } else { 0 };
        if lane == 0 {
            state.failed.set(!ok as u32);
            entry.send.set(send);
            entry.rank.set(rank);
            entry.slot.set(slot as u32);
            entry.ok.set(ok as u32);
            entry.unused.set(0);
            entry.seq.set(seq);
        }
        if send == 0 {
            return;
        }
        let parts = Slab(slab).at(send);
        if band == 0 && lane == 0 {
            let head = head(state, [band, bands], elements, payload, 0, [has_floats, 0]);
            each!(K in [0 1 2] { head.store(parts.from(K * part_bytes as usize)); });
        }
        if clear == 0 {
            return;
        }
        let (clear_from, clear) = (clear_from as usize, clear as usize);
        if rank == 3 {
            if own.len() > 0 {
                let own = Sink::of(&mut own).from(clear_from);
                each_lane(lane, clear, |i| own.store(i, 0));
            }
            return;
        }
        let k = (rank ^ 3) as usize - 1;
        let part = parts.from(k * part_bytes as usize + HEAD);
        if has_floats != 0 {
            let floats = part.cast::<u32>().from(clear_from);
            each_lane(lane, clear, |i| floats.store(i, 0));
        } else {
            let codes = part.cast::<u16>().from(clear_from);
            each_lane(lane, clear, |i| codes.store(i, ZERO as u16));
            let largest = part.from(codes_bytes as usize + clear_from / 32);
            each_lane(lane, clear / 32, |i| largest.store(i, 0));
            if rest.len() > 0 {
                let rest = Sink::of(&mut rest).from(k * elements as usize + clear_from);
                each_lane(lane, clear, |i| rest.put(i, 0));
            }
        }
    }

    /// `p16l_certify_reduce_direct_kernel` (line 425): the sums of this rank's floats and the other ranks' codes, where
    /// they are sure. For the others, `codes` and `largest` keep what the other ranks sent, and `unsure` gets their
    /// bits. If `map_at` isn't 0, the bits go to that place in the next band's parts too, and zeros after them until
    /// there are `map_words`. A warp does 32 elements at a time, and loads the largest exponents of 32 such groups.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn sum_band(
        state: &[State], slab: &[Word<u8>], own: &[f32], mut out: DisjointSlice<u16>, mut out_b: DisjointSlice<u16>,
        mut unsure: DisjointSlice<u32>, mut codes: DisjointSlice<u16>, mut largest: DisjointSlice<u8>, band: u32,
        codes_bytes: u64, part_bytes: u64, map_at: u64, map_words: u64, rows: [i32; 4],
    ) {
        let _ = launch;
        let (state, elements) = (&state[0], own.len());
        if state.failed.get() != 0 || elements == 0 {
            return;
        }
        let rank = state.rank.get();
        let one = |k: usize| received(state, slab, k).from(HEAD);
        let from = [one(0), one(1), one(2)];
        let next = if map_at > 0 { reserved(state, slab, band + 1) } else { None };
        let map = |parts: Sink<u8>, k: usize| parts.from(k * part_bytes as usize + map_at as usize).cast::<u32>();
        let to = Rows::new(&mut out, &mut out_b, rows);
        let groups = elements / 32;
        let lane = thread::threadIdx_x() as usize % 32;
        let mut most = [0u32; 3];
        let mut step = 0;
        loop {
            let base = (first() / 32 + step / 32 * (stride() / 32)) * 32;
            let nth = step % 32;
            let group = base + nth;
            if group >= groups {
                break;
            }
            if nth == 0 && base + lane < groups {
                each!(K in [0 1 2] { most[K] = from[K].from(codes_bytes as usize).fresh(base + lane) as u32; });
            }
            let its = [
                warp::shuffle(most[0], nth as u32), warp::shuffle(most[1], nth as u32),
                warp::shuffle(most[2], nth as u32),
            ];
            let element = group * 32 + lane;
            let x = own[element];
            let code = |k: usize| from[k].cast::<u16>().fresh(element);
            let its_codes = [code(0), code(1), code(2)];
            let sure = if x.to_bits() & 0x7F80_0000 == 0x7F80_0000 {
                None
            } else {
                let one = |k: usize| interval(its_codes[k], its[k] as u8);
                match (one(0), one(1), one(2)) {
                    (Some(a), Some(b), Some(c)) => sure_sum(by_rank(rank, [x, x], [a, b, c])),
                    _ => None,
                }
            };
            let bits = warp::ballot_sync(u32::MAX, sure.is_none());
            if let Some(sum) = sure {
                to.put::<u16, 1>(element, sum);
            } else {
                each!(K in [0 1 2] { put!(codes, K * elements + element, its_codes[K]); });
            }
            if lane == 0 {
                if bits != 0 {
                    each!(K in [0 1 2] { put!(largest, K * groups + group, its[K] as u8); });
                }
                put!(unsure, group, bits);
                if let Some(parts) = next {
                    each!(K in [0 1 2] { map(parts, K).store(group, bits); });
                }
            }
            step += 1;
        }
        if let Some(parts) = next {
            if first() < 32 {
                each_lane(lane, (map_words as usize).saturating_sub(groups), |i| {
                    each!(K in [0 1 2] { map(parts, K).store(groups + i, 0); });
                });
            }
        }
    }

    /// `p16l_reduce_fp32_tail_direct_kernel` (line 549): the sums of a band that came as floats.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn sum_band_of_floats(
        state: &[State], slab: &[Word<u8>], own: &[Quad], mut out: DisjointSlice<u16>, mut out_b: DisjointSlice<u16>,
        rows: [i32; 4],
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 || own.len() == 0 {
            return;
        }
        let one = |k: usize| received(state, slab, k).from(HEAD).cast::<Quad>();
        let from = by_rank(state.rank.get(), Span::of(own), [one(0), one(1), one(2)]);
        let to = Rows::new(&mut out, &mut out_b, rows);
        let mut i = first();
        while i < own.len() {
            let (a, b, c, d) = (from[0].fresh(i), from[1].fresh(i), from[2].fresh(i), from[3].fresh(i));
            let add = |a: u32, b: u32, c: u32, d: u32| {
                (f32::from_bits(a) + f32::from_bits(b)) + (f32::from_bits(c) + f32::from_bits(d))
            };
            let low = convert::cvt_bf16x2_f32(add(a.0, b.0, c.0, d.0), add(a.1, b.1, c.1, d.1));
            let high = convert::cvt_bf16x2_f32(add(a.2, b.2, c.2, d.2), add(a.3, b.3, c.3, d.3));
            to.put::<u64, 4>(i, low as u64 | (high as u64) << 32);
            i += stride();
        }
    }

    /// `p16l_bmap_count_kernel` (line 630): how many bits are set in each block's share of the `words` of a map. It is
    /// `own` or, if that is empty, what the other rank sent that is the grid's row. Stops the ring if that rank's head
    /// isn't right.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // No grid in the contract for the maps: only the launch says whether there is one, or one for each other rank.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1,
    ))]
    pub fn count_map(
        state: &[State], slab: &[Word<u8>], own: &[u32], mut counts: DisjointSlice<u32, Grid>, band: u32,
        part_bytes: u64, words: u64,
    ) {
        static mut SUMS: SharedArray<u32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let state = &state[0];
        let is_first = thread::threadIdx_x() == 0;
        let at = thread::blockIdx_y() as usize * BLOCKS + thread::blockIdx_x() as usize;
        let mut map = Map { own, sent: Span::of(own) };
        if own.len() == 0 {
            let place = |part: Span<u8>| {
                let (its, is_head) = Head::load(part, band);
                let ok = is_head
                    && its.flags & HAS_MAP != 0
                    && its.map_at as u64 + its.map_bytes as u64 <= part_bytes
                    && its.map_bytes as u64 >= words * 4;
                if !ok {
                    // As in ds41-fast, only the state learns of this, and nothing on the CPU reads it. Before anybody
                    // launches this kernel, it has to call `Control::fail` too. docs/ds41-fast-bugs.md, 35.
                    state.note_fault();
                }
                if ok { Some(its.map_at) } else { None }
            };
            match sent_map(state, slab, place) {
                Some(sent) => map.sent = sent,
                None => {
                    if is_first {
                        put!(counts, at, 0);
                    }
                    return;
                }
            }
        }
        let blocks = thread::gridDim_x() as usize;
        let all = count(|i| map.word(i), words as usize, blocks, (&raw mut SUMS).cast());
        if is_first {
            put!(counts, at, all);
        }
    }

    /// `p16l_scan_counts_and_reset_scalars_kernel` (line 703): from what each of so many blocks has, where its part of
    /// the list begins, and how long the list is. The grid has a row for each other rank. The C++ doubles the distance
    /// in the block with 16 barriers. Here shuffles do most of it.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // No grid in the contract for the maps: only the launch says whether there is one, or one for each other rank.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1))]
    pub fn place_maps(counts: &[u32], mut places: DisjointSlice<u32, Grid>, numbers: &[Numbers], blocks: u32) {
        static mut SUMS: SharedArray<u32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let (thread, k) = (thread::threadIdx_x() as usize, thread::blockIdx_y() as usize);
        let is_there = thread < blocks as usize;
        let own = if is_there { counts[k * BLOCKS + thread] } else { 0 };
        let (before, all) = before_and_all(own, (&raw mut SUMS).cast());
        if is_there {
            put!(places, k * BLOCKS + thread, before);
        }
        if thread == 0 {
            numbers[k].count.set(all);
            numbers[k].more.store(0, Relaxed);
            numbers[k].next.store(0, Relaxed);
        }
    }

    /// `p16l_bmap_compact_kernel` (line 736): lists the elements whose bits are set in the map that `count_map`
    /// counted. A block does the same share. Each other rank has a list of `32 * words`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // No grid in the contract for the maps: only the launch says whether there is one, or one for each other rank.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1,
    ))]
    pub fn list_map(
        state: &[State], slab: &[Word<u8>], own: &[u32], places: &[u32], mut to: DisjointSlice<u32, Grid>, words: u64,
    ) {
        static mut SUMS: SharedArray<u32, 8> = SharedArray::UNINIT;
        let _ = launch;
        let mut map = Map { own, sent: Span::of(own) };
        if own.len() == 0 {
            // `count_map` has looked at the head.
            match sent_map(&state[0], slab, |part| Some(part.cast::<u32>().fresh(7))) {
                Some(sent) => map.sent = sent,
                None => return,
            }
        }
        let (k, words) = (thread::blockIdx_y() as usize, words as usize);
        let place = places[k * BLOCKS + thread::blockIdx_x() as usize];
        let to = Sink::of(&mut to).from(k * words * 32);
        list(|i| map.word(i), words, thread::gridDim_x() as usize, place, (&raw mut SUMS).cast(), to);
    }

    /// `p16l_write_next_hdr_nopatch_kernel` (line 853): writes the heads of a band that has no lost bits with it. If it
    /// has a map, that one has `map_bytes`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (state.len() == 1))]
    pub fn write_heads(
        state: &[State], slab: &[Word<u8>], band: u32, bands: u32, elements: u64, part_bytes: u64, payload: u64,
        map_bytes: u64, has_floats: u32, has_map: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if thread::blockIdx_x() != 0 || state.failed.get() != 0 {
            return;
        }
        if let Some(parts) = reserved(state, slab, band) {
            let head = head(state, [band, bands], elements, payload, map_bytes, [has_floats, has_map]);
            each!(K in [0 1 2] { head.store(parts.from(K * part_bytes as usize)); });
        }
    }

    /// `p16l_pack_r16_count_extra_kernel` (line 892): puts the first 16 lost bits of each element that another rank,
    /// the grid's row, isn't sure of, into the band's part for it, and counts those that have more. `rest` has the lost
    /// bits of the floats for each other rank, and `list` the elements.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks of a row go round until all is done.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1, 3 <= grid.y))]
    pub fn send_rest(
        state: &[State], slab: &[Word<u8>], rest: &[u16], list: &[u32], numbers: &[Numbers], band: u32, elements: u64,
        part_bytes: u64, lost_at: u64,
    ) {
        let _ = launch;
        let (state, k) = (&state[0], thread::blockIdx_y() as usize);
        if state.failed.get() != 0 {
            return;
        }
        let count = numbers[k].count.get() as usize;
        if count == 0 {
            return;
        }
        let Some(parts) = reserved(state, slab, band) else { return };
        let to = parts.from(k * part_bytes as usize + lost_at as usize).cast::<u16>();
        let of = k * elements as usize;
        let mut more = 0;
        let mut i = first();
        while i < count {
            let its = rest[of + list[of + i] as usize];
            to.store(i, its);
            more += its as u32 >> 15;
            i += stride();
        }
        each!(BY in [16 8 4 2 1] { more += warp::shuffle_down(more, BY as u32); });
        if warp::lane_id() == 0 && more != 0 {
            numbers[k].more.fetch_add(more, Relaxed);
        }
    }

    /// `p16l_pack_extra_and_hdr_kernel` (line 929): puts the other 16 lost bits behind those of `send_rest`, and writes
    /// the head. `extra` has them for each other rank, where there are some.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks of a row go round until all is done.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1, 3 <= grid.y))]
    pub fn send_more(
        state: &[State], slab: &[Word<u8>], rest: &[u16], extra: &[u16], list: &[u32], numbers: &[Numbers], band: u32,
        bands: u32, elements: u64, part_bytes: u64, payload: u64, map_bytes: u64, has_floats: u32, has_map: u32,
    ) {
        let _ = launch;
        let (state, k) = (&state[0], thread::blockIdx_y() as usize);
        if state.failed.get() != 0 {
            return;
        }
        let Some(parts) = reserved(state, slab, band) else { return };
        let part = parts.from(k * part_bytes as usize);
        let numbers = &numbers[k];
        let (count, more) = (numbers.count.get(), numbers.more.load(Relaxed));
        let is_dense = is_dense(count, more);
        let head = head(state, [band, bands], elements, payload, map_bytes, [has_floats, has_map]);
        let lost_at = head.bytes;
        if count > 0 && more > 0 {
            let to = part.from(lost_at as usize + rest_bytes(count));
            let of = k * elements as usize;
            let mut i = first();
            while i < count as usize {
                let at = of + list[of + i] as usize;
                if is_dense {
                    to.cast::<u16>().store(i, extra[at]);
                } else if rest[at] & 0x8000 != 0 {
                    let place = numbers.next.fetch_add(1, Relaxed);
                    if place < more {
                        to.cast::<u64>().store(place as usize, i as u64 | (extra[at] as u64) << 32);
                    }
                }
                i += stride();
            }
        }
        if first() == 0 {
            let lost_bytes = lost_bytes(count, more) as u32;
            Head {
                bytes: lost_at + lost_bytes, flags: head.flags | HAS_LOST | if is_dense { IS_DENSE } else { 0 },
                lost_at, count, more, lost_bytes, ..head
            }.store(part);
        }
    }

    /// `p16l_validate_and_scatter_sparse_extra_kernel` (line 1006): a block looks at another rank's head, notes what it
    /// says, and stops the ring if it isn't right. If only some elements have 16 more bits, it puts them to their
    /// places in the list, in `extra0`, `extra1` or `extra2`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, numbers.len() >= 1, 3 <= grid.x,
    ))]
    pub fn take_more(
        state: &[State], slab: &[Word<u8>], mut extra0: DisjointSlice<u16>, mut extra1: DisjointSlice<u16>,
        mut extra2: DisjointSlice<u16>, numbers: &[Numbers], band: u32, part_bytes: u64,
    ) {
        /// Where the 16 more bits are and how many, if they aren't there for all elements.
        static mut SPARSE: SharedArray<[u32; 2], 1> = SharedArray::UNINIT;
        let _ = launch;
        let (state, numbers) = (&state[0], &numbers[0]);
        let (thread, k) = (thread::threadIdx_x() as usize, thread::blockIdx_x() as usize);
        if k >= 3 {
            return;
        }
        let part = received(state, slab, k);
        let count = numbers.count.get();
        let sparse: *mut [u32; 2] = (&raw mut SPARSE).cast();
        let fail = || {
            // As in ds41-fast, only the state learns of this, and nothing on the CPU reads it. Before anybody
            // launches this kernel, it has to call `Control::fail` too. docs/ds41-fast-bugs.md, 35.
            state.note_fault();
            numbers.ok.store(0, Relaxed);
        };
        // Another block may just be noting a fault, so one thread looks for all of this one. In ds41-fast each looks for
        // itself, and some may go on without the first one. docs/ds41-fast-bugs.md, 35.
        if thread == 0 && state.sees_fault() {
            if k == 0 {
                numbers.ok.store(0, Relaxed);
            }
            unsafe { *sparse = [0, 0] };
        } else if thread == 0 {
            let (its, is_head) = Head::load(part, band);
            let is_dense = its.flags & IS_DENSE != 0;
            let ok = is_head
                && its.flags & HAS_LOST != 0
                && its.count == count
                && its.more <= count
                && its.lost_bytes as usize == lost_bytes(count, its.more)
                && its.lost_at as u64 + its.lost_bytes as u64 <= part_bytes;
            numbers.is_dense[k].set(is_dense as u32);
            numbers.lost_at[k].set(its.lost_at);
            numbers.its_more[k].set(its.more);
            if !ok {
                fail();
            }
            unsafe { *sparse = [its.lost_at, if ok && count > 0 && !is_dense { its.more } else { 0 }] };
        }
        thread::sync_threads();
        let [at, more] = unsafe { *sparse };
        if more == 0 {
            return;
        }
        let from = part.from(at as usize + rest_bytes(count)).cast::<u64>();
        let to = match k {
            0 => Sink::of(&mut extra0),
            1 => Sink::of(&mut extra1),
            _ => Sink::of(&mut extra2),
        };
        let mut i = thread;
        while i < more as usize {
            let it = from.fresh(i);
            if (it as u32) < count {
                to.put(it as u32 as usize, (it >> 32) as u16);
            } else {
                fail();
            }
            i += 256;
        }
    }

    /// `p16l_apply_patch_reduce4_direct_kernel` (line 1068): the sums of the elements that weren't sure, from this
    /// rank's floats, the codes that `sum_band` kept, and the lost bits.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, numbers.len() >= 1,
    ))]
    pub fn sum_unsure_of_band(
        state: &[State], slab: &[Word<u8>], own: &[f32], codes: &[u16], largest: &[u8], list: &[u32], extra0: &[u16],
        extra1: &[u16], extra2: &[u16], numbers: &[Numbers], mut out: DisjointSlice<u16>,
        mut out_b: DisjointSlice<u16>, rows: [i32; 4],
    ) {
        let _ = launch;
        let (state, numbers, elements) = (&state[0], &numbers[0], own.len());
        if state.failed.get() != 0 || numbers.ok.load(Relaxed) == 0 {
            return;
        }
        let count = numbers.count.get();
        if count == 0 {
            return;
        }
        let rank = state.rank.get();
        let one = |k: usize| received(state, slab, k).from(numbers.lost_at[k].get() as usize);
        let from = [one(0), one(1), one(2)];
        let one = |k: usize| numbers.is_dense[k].get() != 0;
        let is_dense = [one(0), one(1), one(2)];
        let to = Rows::new(&mut out, &mut out_b, rows);
        let mut i = first();
        while i < count as usize {
            let at = list[i] as usize;
            let one = |k: usize, extra: &[u16]| {
                let rest = from[k].cast::<u16>().fresh(i);
                let more = if rest & 0x8000 == 0 {
                    0
                } else if is_dense[k] {
                    from[k].from(rest_bytes(count)).cast::<u16>().fresh(i)
                } else {
                    extra[i]
                };
                with_rest(codes[k * elements + at], largest[k * (elements / 32) + at / 32], rest, more)
            };
            let others = [one(0, extra0), one(1, extra1), one(2, extra2)];
            to.put::<u16, 1>(at, sum(by_rank(rank, own[at], others)));
            i += stride();
        }
    }

    /// `p16l_set_hdr_ok_kernel` (line 1129): all heads are right until `take_more` finds one that isn't.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (numbers.len() >= 1))]
    pub fn begin_heads(numbers: &[Numbers]) {
        let _ = launch;
        if thread::blockIdx_x() == 0 {
            numbers[0].ok.store(1, Relaxed);
        }
    }
}
