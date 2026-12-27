//! All-to-all: each rank has a part for each rank, and gets one from each. The kernels here put the parts into a send
//! buffer, one after another, and take those that the other ranks sent out of the receive buffers. The lines are those
//! of ds41-fast's include/ds41_gpu_direct_ring.hpp.

use crate::receive::{gather, gather_world, order, order_world};
use crate::span::{Sink, Span, Word, first, pick, stride};
use crate::state::{Slab, State, aligned, world_ranks};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract};
use ds41_common::Quad;

/// A row of a query for the indexer: 136 times 16 bytes of the query, and 8 of its weights.
const QUERY: usize = 136;
const WEIGHTS: usize = 8;
/// A row of its results: 128 times 16 bytes, and 16 bytes for how many there are.
const FOUND: usize = 128;

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `ds41_ring_stage_tx_alltoall_bytes_kernel` (line 5497): `from` has a part for each rank, `apart` bytes from each
    /// other. Copies `count` bytes of each from `at` on to the next slot's send buffer, or with `peers_only` of all but
    /// this rank's.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn stage_swap(
        from: &[u8], slab: &[Word<u8>], state: &[State], count: u64, apart: u64, at: u64, peers_only: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let to = Slab(slab).at(state.send[state.slot_of(state.seq.get().wrapping_add(1))].get());
        let ranks = order(state.rank.get(), peers_only != 0);
        let copies = if peers_only != 0 { 3 } else { 4 };
        let (from, count, apart, at) = (Span::of(from), count as usize, apart as usize, at as usize);
        if aligned(from, to) && (count | apart | at) % 16 == 0 {
            let (from, to, count) = (from.cast::<Quad>(), to.cast::<Quad>(), count / 16);
            deal!(i in 0, copies * count => {
                let rank = pick(&ranks, i / count) as usize;
                to.store(rank * count + i % count, from.get(rank * (apart / 16) + at / 16 + i % count));
            });
        } else {
            deal!(i in 0, copies * count => {
                let rank = pick(&ranks, i / count) as usize;
                to.store(rank * count + i % count, from.get(rank * apart + at + i % count));
            });
        }
    }

    /// World-parameterized `stage_swap` for `world in {2, 3, 4}`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, 2 <= world, world <= 4,
    ))]
    pub fn stage_swap_world(
        from: &[u8], slab: &[Word<u8>], state: &[State], count: u64, apart: u64, at: u64, peers_only: u32, world: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let w = world_ranks(world);
        let peers_only = peers_only != 0;
        let to = Slab(slab).at(state.send[state.slot_of(state.seq.get().wrapping_add(1))].get());
        let ranks = order_world(state.rank.get(), peers_only, w);
        let copies = if peers_only { w - 1 } else { w } as usize;
        let (from, count, apart, at) = (Span::of(from), count as usize, apart as usize, at as usize);
        if aligned(from, to) && (count | apart | at) % 16 == 0 {
            let (from, to, count) = (from.cast::<Quad>(), to.cast::<Quad>(), count / 16);
            deal!(i in 0, copies * count => {
                let rank = pick(&ranks, i / count) as usize;
                to.store(rank * count + i % count, from.get(rank * (apart / 16) + at / 16 + i % count));
            });
        } else {
            deal!(i in 0, copies * count => {
                let rank = pick(&ranks, i / count) as usize;
                to.store(rank * count + i % count, from.get(rank * apart + at + i % count));
            });
        }
    }

    /// `ds41_ring_unpack_alltoall_bytes_kernel` (line 5568): copies the `count` bytes that each rank sent to `out`,
    /// `apart` bytes from each other, from `at` on. This rank's own come from the send buffer or, if there is one, from
    /// `own`, where the parts are `own_apart` bytes from each other. With `peers_only`, they are there already.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn take_swap(
        state: &[State], slab: &[Word<u8>], own: &[u8], mut out: DisjointSlice<u8>, count: u64, apart: u64, at: u64,
        lag: u64, peers_only: u32, own_apart: u64,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 || count == 0 {
            return;
        }
        let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
        let me = state.rank.get();
        let mine = if own.len() > 0 {
            Span::of(own).from((me as u64 * own_apart + at) as usize)
        } else {
            Slab(slab).at(state.send[slot].get()).from((me as u64 * count) as usize).read()
        };
        let ranks = order(me, peers_only != 0);
        let one = |k: usize| if ranks[k] == me { mine } else { Slab(slab).at(state.part(slot, ranks[k], 0)).read() };
        let copies = if peers_only != 0 { 3 } else { 4 };
        let out = Sink::of(&mut out).from(at as usize);
        let from = [one(0), one(1), one(2), one(3)];
        gather(&from, &ranks, copies, out, count as usize, apart as usize, first(), stride());
    }

    /// World-parameterized `take_swap` for `world in {2, 3, 4}`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        state.len() == 1, 2 <= world, world <= 4,
    ))]
    pub fn take_swap_world(
        state: &[State], slab: &[Word<u8>], own: &[u8], mut out: DisjointSlice<u8>, count: u64, apart: u64, at: u64,
        lag: u64, peers_only: u32, own_apart: u64, world: u32,
    ) {
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 || count == 0 {
            return;
        }
        let w = world_ranks(world);
        let peers_only = peers_only != 0;
        let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
        let me = state.rank.get();
        let mine = if own.len() > 0 {
            Span::of(own).from((me as u64 * own_apart + at) as usize)
        } else {
            Slab(slab).at(state.send[slot].get()).from((me as u64 * count) as usize).read()
        };
        let ranks = order_world(me, peers_only, w);
        let copies = if peers_only { w - 1 } else { w } as usize;
        let p0 = if ranks[0] == me { mine } else { Slab(slab).at(state.part_world(slot, ranks[0], 0, w)).read() };
        let one = |k: usize| {
            if k >= copies {
                p0
            } else if ranks[k] == me {
                mine
            } else {
                Slab(slab).at(state.part_world(slot, ranks[k], 0, w)).read()
            }
        };
        let out = Sink::of(&mut out).from(at as usize);
        let from = [p0, one(1), one(2), one(3)];
        gather_world(&from, &ranks, copies, out, count as usize, apart as usize, first(), stride());
    }

    /// `ds41_ring_stage_tx_idx_q_a2a_kernel` (line 5822): each rank gets every fourth row of the queries and of their
    /// weights. Copies its next `rows` rows, from its row `at` on, to the next slot's send buffer, a query and its
    /// weights after each other. With `peers_only`, this rank's own stay where they are.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn stage_queries(
        queries: &[Quad], weights: &[Quad], slab: &[Word<u8>], state: &[State], at: u64, rows: u64, peers_only: u32,
    ) {
        const ROW: usize = QUERY + WEIGHTS;
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let to = Slab(slab).at(state.send[state.slot_of(state.seq.get().wrapping_add(1))].get()).cast::<Quad>();
        let ranks = order(state.rank.get(), peers_only != 0);
        let copies = if peers_only != 0 { 3 } else { 4 };
        let (queries, weights) = (Span::of(queries), Span::of(weights));
        let each = rows as usize * ROW;
        deal!(i in 0, copies * each => {
            let (rank, rest) = (pick(&ranks, i / each) as usize, i % each);
            let (row, column) = (4 * (at as usize + rest / ROW) + rank, rest % ROW);
            let it = if column < QUERY {
                queries.get(row * QUERY + column)
            } else {
                weights.get(row * WEIGHTS + column - QUERY)
            };
            to.store(rank * each + rest, it);
        });
    }

    /// `ds41_ring_unpack_idx_q_a2a_kernel` (line 5882): puts the `rows` rows that each rank sent into `queries` and
    /// `weights`, which have `all_rows` rows for each rank, from row `at` of them on. This rank's own come from the
    /// send buffer or, if they are given, from `own_queries` and `own_weights`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn take_queries(
        state: &[State], slab: &[Word<u8>], own_queries: &[Quad], own_weights: &[Quad],
        mut queries: DisjointSlice<Quad>, mut weights: DisjointSlice<Quad>, all_rows: u64, at: u64, rows: u64, lag: u64,
    ) {
        const ROW: usize = QUERY + WEIGHTS;
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
        let me = state.rank.get() as usize;
        let each = rows as usize * ROW;
        let one = |rank: u32| Slab(slab).at(state.part(slot, rank, state.send[slot].get())).cast::<Quad>().read();
        let from = [one(0), one(1), one(2), one(3)];
        let given = own_queries.len() > 0 && own_weights.len() > 0;
        let (own_queries, own_weights) = (Span::of(own_queries), Span::of(own_weights));
        let (queries, weights) = (Sink::of(&mut queries), Sink::of(&mut weights));
        deal!(i in 0, 4 * each => {
            let (rank, rest) = (i / each, i % each);
            let (row, column) = (at as usize + rest / ROW, rest % ROW);
            let it = if rank != me {
                pick(&from, rank).fresh(rest)
            } else if !given {
                pick(&from, rank).fresh(me * each + rest)
            } else if column < QUERY {
                own_queries.get((4 * row + me) * QUERY + column)
            } else {
                own_weights.get((4 * row + me) * WEIGHTS + column - QUERY)
            };
            let row = rank * all_rows as usize + row;
            if column < QUERY {
                queries.put(row * QUERY + column, it);
            } else {
                weights.put(row * WEIGHTS + column - QUERY, it);
            }
        });
    }

    /// `ds41_ring_stage_tx_idx_topk_a2a_kernel` (line 5958): `found` and `counts` have `all_rows` rows of results for
    /// each rank. Copies `rows` rows of each from row `at` on to the next slot's send buffer, a row and its count after
    /// each other. With `peers_only`, this rank's own stay where they are.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn stage_found(
        found: &[Quad], counts: &[u32], slab: &[Word<u8>], state: &[State], all_rows: u64, at: u64, rows: u64,
        peers_only: u32,
    ) {
        const ROW: usize = FOUND + 1;
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let to = Slab(slab).at(state.send[state.slot_of(state.seq.get().wrapping_add(1))].get()).cast::<Quad>();
        let ranks = order(state.rank.get(), peers_only != 0);
        let copies = if peers_only != 0 { 3 } else { 4 };
        let found = Span::of(found);
        let each = rows as usize * ROW;
        deal!(i in 0, copies * each => {
            let (rank, rest) = (pick(&ranks, i / each) as usize, i % each);
            let (row, column) = (rank * all_rows as usize + at as usize + rest / ROW, rest % ROW);
            let it = if column < FOUND { found.get(row * FOUND + column) } else { Quad(counts[row], 0, 0, 0) };
            to.store(rank * each + rest, it);
        });
    }

    /// `ds41_ring_unpack_idx_topk_a2a_kernel` (line 6019): puts the `rows` rows that each rank sent into every fourth
    /// row of `found` and `counts`, from the rank's row `at` on. This rank's own come from the send buffer or, if they
    /// are given, from `own_found` and `own_counts`, which have `all_rows` rows for each rank.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (state.len() == 1))]
    pub fn take_found(
        state: &[State], slab: &[Word<u8>], own_found: &[Quad], own_counts: &[u32], mut found: DisjointSlice<Quad>,
        mut counts: DisjointSlice<u32>, all_rows: u64, at: u64, rows: u64, lag: u64,
    ) {
        const ROW: usize = FOUND + 1;
        let _ = launch;
        let state = &state[0];
        if state.failed.get() != 0 {
            return;
        }
        let slot = state.slot_of(state.seq.get().wrapping_sub(lag));
        let me = state.rank.get() as usize;
        let each = rows as usize * ROW;
        let one = |rank: u32| Slab(slab).at(state.part(slot, rank, state.send[slot].get())).cast::<Quad>().read();
        let from = [one(0), one(1), one(2), one(3)];
        let given = own_found.len() > 0 && own_counts.len() > 0;
        let (own_found, found, counts) = (Span::of(own_found), Sink::of(&mut found), Sink::of(&mut counts));
        deal!(i in 0, 4 * each => {
            let (rank, rest) = (i / each, i % each);
            let (row, column) = (at as usize + rest / ROW, rest % ROW);
            let own = me * all_rows as usize + row;
            let it = if rank != me {
                pick(&from, rank).fresh(rest)
            } else if !given {
                pick(&from, rank).fresh(me * each + rest)
            } else if column < FOUND {
                own_found.get(own * FOUND + column)
            } else {
                Quad(own_counts[own], 0, 0, 0)
            };
            let row = 4 * row + rank;
            if column < FOUND {
                found.put(row * FOUND + column, it);
            } else {
                counts.put(row, it.0);
            }
        });
    }
}
