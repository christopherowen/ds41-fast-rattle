//! What lets the GPU go on to the next draft of a request before the CPU has seen the last one, with
//! `DS41_C1_GPU_PIPELINE`: it checks the drafted tokens against the model's, takes back what the wrong ones left in
//! the cache, and tells the CPU.
//!
//! The lines are those of ds41-fast's include/ds41_c1_gpu_pipeline.cuh.

use ds41_ring::span::Word;
use cuda_core::DeviceCopy;
use cuda_device::atomic::{AtomicOrdering::*, DeviceAtomicU32, SystemAtomicU64};
use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread};
use ds41_common::Quad;

/// The most tokens that a step accepts, the forks of its draft, and the rows of all of them.
const TILE: usize = 8;
const FORKS: usize = 4;
const ROWS: usize = TILE + FORKS + 2;
/// The entries of a layer's ring, and the numbers of one.
const RING: usize = 128;
const WIDTH: usize = 512;
/// The entries of a page of the cache.
const PAGE: usize = 64;
/// The token that ends a text.
const END: i32 = 1;

/// What a step computes: a row for the last token, for the drafted ones after it, and for the forks. `Plan` (:48).
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Plan {
    /// The slot of the request, and the position of the first row.
    slot: i32,
    base: i32,
    /// How many tokens the request may still get.
    remaining: i32,
    draft: i32,
    /// The entries of the draft's window.
    window: i32,
    /// The rows before those of the forks, and all rows.
    primary: i32,
    rows: i32,
    tokens: [i32; ROWS],
    top_k: i32,
    forks: i32,
    /// How many positions the rows have.
    span: i32,
    /// The drafted token that a fork replaces, its slot, its first row, and its length.
    depth: [i32; FORKS],
    fork_slot: [i32; FORKS],
    fork_row: [i32; FORKS],
    fork_len: [i32; FORKS],
    seed: u64,
    temperature: f32,
    top_p: f32,
}

/// The model's token for a row: `DistributedArgmaxCandidate` (include/ds41_tp4_runtime.hpp:961).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Winner {
    score: f64,
    token: i32,
    unused: i32,
}

/// What a step gave: `Packet` (:115).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Packet {
    /// The drafted tokens that were right, the fork that has the next one or -1, and the tokens of both and one more.
    accepted: i32,
    hit: i32,
    count: i32,
    /// How many of them the request gets, why no more may follow, and the positions that then are in the cache.
    emitted: i32,
    reason: i32,
    length: i32,
    tokens: [i32; TILE],
    /// The row that each token comes from.
    from: [i32; TILE],
    winners: [i32; ROWS],
    scores: [f64; ROWS],
}

impl Packet {
    /// The rows of a fork that count. `committed_rows` (:122).
    #[inline(always)]
    fn forked(&self) -> i32 {
        if self.emitted > self.accepted + 1 { self.emitted - self.accepted - 1 } else { 0 }
    }
}

/// What the graph of a draft reads first: `DsparkCoalescedMetaSlab` (include/ds41_dspark_fast_body.cuh:143).
#[repr(C, align(64))]
pub struct Inputs {
    slot: [Word<i32>; 64],
    window_start: [Word<i32>; 64],
    window: [Word<i32>; 64],
    tokens: [Word<i32>; 256],
    positions: [Word<i32>; 256],
    /// The last token, and the one that stands for noise.
    distinct: [Word<i32>; 65],
    last: [Word<i32>; 64],
    temperature: [Word<f32>; 64],
    top_p: [Word<f32>; 64],
    seed: [Word<u64>; 64],
    sampled_at: [Word<u64>; 64],
    commit_row: [Word<i32>; 128],
    commit_slot: [Word<i32>; 128],
    commit_at: [Word<i32>; 128],
}

/// Where the next draft tells the CPU of its tokens: `DraftPublication` (include/ds41_dspark_fast_body.cuh:181).
#[repr(C)]
#[derive(Clone, Copy)]
struct Publication {
    proposals: *const Proposal,
    steps: *const SystemAtomicU64,
    sequence: u64,
}

/// What stays on the GPU between the kernels of a step: `Device` (:211).
#[repr(C)]
pub struct Step {
    inputs: Inputs,
    packet: Word<Packet>,
    fault: DeviceAtomicU32,
    publication: Word<Publication>,
}

/// A drafted token and its forks: `DsparkTop8Out` (include/ds41_gumbel_top8_switch.hpp:800).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Proposal([Quad; 3]);

/// A sequence number on a cache line of its own.
#[repr(C, align(64))]
struct Line(SystemAtomicU64);

/// What the CPU reads of a step: `Slot` (:322).
#[repr(C, align(64))]
pub struct Told {
    packet: Word<Packet>,
    fault: Word<u32>,
    verified: Line,
    proposals: [Word<Proposal>; TILE + 2],
    drafted_steps: Line,
    drafted: Line,
}

const _: () = {
    use core::mem::offset_of;
    assert!(size_of::<Plan>() == 176 && size_of::<Packet>() == 256 && size_of::<Inputs>() == 6464);
    assert!(offset_of!(Told, verified) == 320 && offset_of!(Told, proposals) == 384);
    assert!(offset_of!(Told, drafted_steps) == 896 && size_of::<Told>() == 1024);
};

/// Accepts drafted tokens as long as they are the model's. Where the first one isn't, a fork may have the right one.
/// `verify` (:131).
#[inline(always)]
fn check(plan: &Plan, winners: &[Winner]) -> Packet {
    let mut it = Packet {
        accepted: 0, hit: -1, count: 0, emitted: 0, reason: 0, length: 0, tokens: [0; TILE], from: [0; TILE],
        winners: [0; ROWS], scores: [0.0; ROWS],
    };
    let mut row = 0;
    while row < plan.rows as usize {
        it.winners[row] = winners[row].token;
        it.scores[row] = winners[row].score;
        row += 1;
    }
    let mut right = 0;
    while right + 1 < plan.primary as usize && it.winners[right] == plan.tokens[right + 1] {
        right += 1;
    }
    it.accepted = right as i32;
    let mut count = 0;
    while count <= right {
        it.tokens[count] = it.winners[count];
        it.from[count] = count as i32;
        count += 1;
    }
    let mut fork = 0;
    while fork < plan.forks as usize {
        let first = plan.fork_row[fork] as usize;
        if plan.depth[fork] == right as i32 && plan.tokens[first] == it.tokens[right] {
            it.hit = fork as i32;
            let mut row = first;
            while row < first + plan.fork_len[fork] as usize && plan.tokens[row] == it.tokens[count - 1] {
                it.from[count] = row as i32;
                it.tokens[count] = it.winners[row];
                count += 1;
                row += 1;
            }
            break;
        }
        fork += 1;
    }
    it.count = count as i32;
    while it.emitted < it.count && it.reason == 0 {
        let token = it.tokens[it.emitted as usize];
        it.emitted += 1;
        it.reason = if token == END { 1 } else { 2 * (it.emitted >= plan.remaining) as i32 };
    }
    it.length = plan.base + it.emitted;
    it
}

/// Writes what the next draft starts from. The last token isn't in the cache yet. `seed` (:168).
#[inline(always)]
fn begin(plan: &Plan, it: &Packet, block: u32, noise: i32, protect: bool, to: &Inputs) {
    let token = it.tokens[it.emitted as usize - 1];
    let (valid, ring) = (plan.window + it.emitted, RING as i32);
    to.slot[0].set(plan.slot);
    to.window[0].set(valid.min(ring) | ((protect && block > 5) as i32) << 16);
    let whole = valid >= ring || valid == it.length;
    to.window_start[0].set(if whole { 0 } else { (it.length - valid) & (ring - 1) });
    to.last[0].set(token);
    to.distinct[0].set(token);
    to.distinct[1].set(noise);
    to.seed[0].set(plan.seed);
    to.sampled_at[0].set(it.length as i64 as u64);
    to.temperature[0].set(plan.temperature);
    to.top_p[0].set(plan.top_p);
    let mut i = 0;
    while i < block as usize {
        to.tokens[i].set(if i == 0 { token } else { noise });
        to.positions[i].set(it.length + i as i32);
        i += 1;
    }
    let mut i = 0;
    while i < TILE {
        let given = (i as i32) < it.emitted;
        to.commit_row[i].set(if given { it.from[i] } else { 0 });
        to.commit_slot[i].set(if given { plan.slot } else { -1 });
        to.commit_at[i].set(if given { plan.base + i as i32 } else { 0 });
        i += 1;
    }
}

#[cuda_module]
pub mod check_draft {
    use super::*;

    /// `verify_and_seed` (:372): checks a draft by the model's tokens, and writes the inputs of the next one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (step.len() == 1))]
    pub fn check_draft(plan: Plan, winners: &[Winner], block: u32, noise: i32, protect: u32, step: &[Step]) {
        let _ = launch;
        if thread::blockIdx_x() != 0 {
            return;
        }
        let it = check(&plan, winners);
        begin(&plan, &it, block, noise, protect != 0, &step[0].inputs);
        step[0].packet.set(it);
        step[0].fault.store(0, Relaxed);
    }
}

/// Rows of a slot that its rings can take back. `kMaxSpecSnapRing`.
const KEPT: usize = 16;

/// One of four numbers of a fork. An index that isn't known here would copy the plan to the thread's own memory.
#[inline(always)]
fn of_fork(from: &[i32; FORKS], fork: i32) -> i32 {
    ds41_ring::span::pick(from, fork as usize)
}

#[cuda_module]
pub mod take_back {
    use super::*;

    /// `rollback` (:383): makes the request's slot hold what it would if only the accepted tokens had run. A block has
    /// a row and a layer of the rings, a source of the cache's carry, or one of the compressed sources.
    ///
    /// A row that was accepted from a fork comes from the fork's slot, and one that was wrong gets back what the ring
    /// had before. The host has made sure that the pages of the two slots are different ones.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // No grid in the contract: a field of `plan` says how many rows there are, and `requires` takes only numbers.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (step.len() == 1))]
    pub fn take_back(
        plan: Plan, step: &[Step], ring: &[Word<u16>], before: &[u16], layers: u32, carry: &[Word<u32>],
        carry_score: &[Word<u32>], even: &[u32], even_score: &[u32], carry_at: &[Word<i32>], even_at: &[i32],
        pages: &[i32], stride: u32, whole: &[Word<u16>], index: &[Word<u16>], packed: &[Word<u8>],
        packed_index: &[Word<u8>],
    ) {
        let _ = launch;
        let thread = thread::threadIdx_x() as usize;
        let (block, layers) = (thread::blockIdx_x() as i32, layers as i32);
        let it = step[0].packet.get();
        let (emitted, forked, length) = (it.emitted, it.forked(), it.length);
        let fork = if forked != 0 { it.hit } else { -1 };
        let other = if fork < 0 { -1 } else { of_fork(&plan.fork_slot, fork) };
        let (row, prefix) = (block / layers, emitted - forked);
        let fail = || {
            if thread == 0 {
                step[0].fault.swap(1, Relaxed);
            }
        };
        if row < plan.span {
            let replace = row < emitted;
            if row < prefix || !replace && row >= plan.primary {
                return;
            }
            let layer = block % layers;
            let lane = (plan.base + row) as usize % RING;
            let to = (plan.slot * layers + layer) as usize;
            let mut i = thread;
            while i < WIDTH {
                let value = if replace {
                    ring[((other * layers + layer) as usize * RING + lane) * WIDTH + i].get()
                } else {
                    before[(to * KEPT + row as usize) * WIDTH + i]
                };
                ring[(to * RING + lane) * WIDTH + i].set(value);
                i += 256;
            }
            return;
        }
        let source = block - plan.span * layers;
        if source < 3 {
            if other < 0 && emitted == plan.primary {
                return;
            }
            // The carry is the entry of an even position that waits for the next one.
            let to = (plan.slot * 3 + source) as usize;
            let forks = other >= 0 && length % 2 != 0;
            let start = plan.base + prefix;
            let end = if forks { length } else { start };
            if end % 2 == 0 {
                if thread == 0 {
                    carry_at[to].set(-1);
                }
                return;
            }
            let live = forks && forked == of_fork(&plan.fork_len, fork);
            let from = if forks { (other * 3 + source) as usize } else { to };
            let from = if live {
                from
            } else {
                from * 8 + (end - 1 - if forks { start } else { plan.base }) as usize / 2
            };
            if (if live { carry_at[from].get() } else { even_at[from] }) != end - 1 {
                return fail();
            }
            let mut i = thread;
            while i < WIDTH {
                let (from, to) = (from * WIDTH + i, to * WIDTH + i);
                carry[to].set(if live { carry[from].get() } else { even[from] });
                carry_score[to].set(if live { carry_score[from].get() } else { even_score[from] });
                i += 256;
            }
            if thread == 0 {
                carry_at[to].set(if length % 2 != 0 { length - 1 } else { -1 });
            }
            return;
        }
        if other < 0 {
            return;
        }
        let source = source - 3;
        let ratio = if source == 3 { 1 } else { 2 };
        let mut entry = (plan.base + prefix) / ratio;
        while entry < length / ratio {
            let page = entry / PAGE as i32;
            if page >= stride as i32 {
                return fail();
            }
            let of = |slot: i32| pages[((slot * 4 + source) * stride as i32 + page) as usize];
            let (from, to) = (of(other), of(plan.slot));
            if from < 0 || to < 0 || from == to {
                return fail();
            }
            copy_entry(whole, index, packed, packed_index, to as usize, from as usize, entry as usize % PAGE, thread);
            entry += 1;
        }
    }
}

/// Copies an entry of a page of the cache to another page. The first two forms needn't be there. `kv_copy_entry`
/// (include/ds41_kv_layout.hpp:197).
#[inline(always)]
fn copy_entry(
    whole: &[Word<u16>], index: &[Word<u16>], packed: &[Word<u8>], packed_index: &[Word<u8>], to: usize, from: usize,
    entry: usize, thread: usize,
) {
    let (a, b) = (to * PAGE + entry, from * PAGE + entry);
    if whole.len() > 0 {
        whole[a * WIDTH + thread].set(whole[b * WIDTH + thread].get());
        whole[a * WIDTH + 256 + thread].set(whole[b * WIDTH + 256 + thread].get());
    }
    if index.len() > 0 && thread < 128 {
        index[a * 128 + thread].set(index[b * 128 + thread].get());
    }
    packed[a * 288 + thread].set(packed[b * 288 + thread].get());
    if thread < 32 {
        packed[a * 288 + 256 + thread].set(packed[b * 288 + 256 + thread].get());
    }
    // A page has 64 bytes of values for each entry, and then 4 bytes of scales for each.
    let copy = |at: usize| packed_index[to * 4352 + at].set(packed_index[from * 4352 + at].get());
    if thread < 64 {
        copy(entry * 64 + thread);
    }
    if thread < 4 {
        copy(4096 + entry * 4 + thread);
    }
}

#[cuda_module]
pub mod tell {
    use super::*;

    /// `publish_verified` (:389): tells the CPU which tokens were accepted, and the next draft where to put its own.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (step.len() == 1, told.len() == 1))]
    pub fn tell_verified(step: &[Step], told: &[Told], sequence: u64) {
        let _ = launch;
        if thread::blockIdx_x() != 0 {
            return;
        }
        let (step, told) = (&step[0], &told[0]);
        let proposals = &raw const told.proposals as *const Proposal;
        step.publication.set(Publication { proposals, steps: &raw const told.drafted_steps.0, sequence });
        told.packet.set(step.packet.get());
        told.fault.set(step.fault.load(Relaxed));
        told.verified.0.store(sequence, Release);
    }

    /// `publish_draft` (:398): gives the CPU the last proposals of a draft, from `first` on, and tells it that the
    /// draft is done.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (told.len() == 1))]
    pub fn tell_drafted(proposals: &[Proposal], first: u32, told: &[Told], sequence: u64) {
        let _ = launch;
        if thread::blockIdx_x() != 0 {
            return;
        }
        let mut i = first as usize;
        while i < proposals.len() {
            told[0].proposals[i].set(proposals[i]);
            i += 1;
        }
        told[0].drafted.0.store(sequence, Release);
    }
}
