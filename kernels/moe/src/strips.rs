//! Direct-to-register streaming MoE decode (`DS41_TP2_DECODE_STREAM=1`, porting Knapcio v0.19.0
//! `include/ds41_split_strips.cuh::rt_split_experts_kernel<1152>`): fuses W1, W3, SwiGLU, MXFP8
//! quantization, and W2 into ONE persistent PDL kernel (`2 CTAs/SM = 96 CTAs` on GB10) with
//! zero weight SMEM staging, contiguous address-order streaming (`evict_first`), and reusable
//! per-group counters (0-ULP identical to `first_*_early` + `down_tiles_16_1152_masked`).

mod schedule;
use schedule::Schedule;

use crate::each;
use crate::experts::{Four, Packed, Place, array_of, by_twos, gated};
use crate::tools::*;
use cuda_device::atomic::{AtomicOrdering::*, BlockAtomicU32, DeviceAtomicU32};
use cuda_device::barrier::nanosleep;
use cuda_device::prmt::prmt;
use cuda_device::wmma::ldmatrix_x4;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, ptx_asm, thread, warp,
};
use ds41_common::{HIDDEN, inverse};

/// TP2 inner expert width (`1152`), blocks of 32 (`36`), 8-row groups (`96` max for `count <= 16`).
const INNER_1152: usize = 1152;
const W13_BLKS: usize = HIDDEN / 32; // 160
const W13_N: usize = W13_BLKS / 16; // 10 chunks of 4 blocks = 40 blocks/warp
const W13_STRIPS: usize = INNER_1152 / 8; // 144
const W13_TILES: usize = INNER_1152 / 32; // 36
const W2_BLKS: usize = INNER_1152 / 32; // 36
const W2_N: usize = W2_BLKS / 4; // 9 chunks of 4 blocks = 36 blocks
const W2_TILES: usize = HIDDEN / 32; // 160
const ROWS_ALL: usize = 8;
pub const MAX_GROUPS: usize = 96; // 16 decode rows * 6 picks
/// `counters` layout: `[0..96]` = `ready[group]`, `[96..192]` = `w2_done[group]`,
/// `[192..3648]` = `strips_done[group * 36 + tile]` (mod-4 forever). For precleared launches,
/// the first two ranges are hot and cold readiness, respectively. They share the same suffix.
pub const COUNTER_WORDS: usize = MAX_GROUPS * (2 + W13_TILES); // 3,648 u32s = 14.6 KiB

#[inline(always)]
fn strip_base(words: usize, precleared: bool) -> usize {
    if precleared { words - MAX_GROUPS * W13_TILES } else { 2 * MAX_GROUPS }
}

#[inline(always)]
fn fence_gpu() {
    unsafe { ptx_asm!("fence.acq_rel.gpu;", clobber("memory")) };
}

/// Loads 16 bytes directly from a raw global pointer (skipping L1, L2 `evict_first`).
///
/// # Safety
/// `from` points to 16 readable bytes in global memory.
#[inline(always)]
unsafe fn load_16_cg_plain(from: *const u128) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d,
            in("l") from as u64,
            clobber("memory")
        );
    }
    [a, b, c, d]
}

/// Transposes 4 lanes' 16-byte MXFP4 blocks (`lane 4g + t` holds block `t` of row `g`) into the
/// four MXFP4 MMA B-fragments `q[0..4]` for blocks `0..4` (`blocks_to_fragments`, `ds41_split_strips.cuh:102`).
#[inline(always)]
fn blocks_to_fragments(v: [u32; 4], lane: usize) -> [u32; 4] {
    let odd = (lane & 1) != 0;
    let high = (lane & 2) != 0;
    let p0 = prmt(v[0], v[2], 0x5410);
    let p1 = prmt(v[0], v[2], 0x7632);
    let p2 = prmt(v[1], v[3], 0x5410);
    let p3 = prmt(v[1], v[3], 0x7632);
    let ra = warp::shuffle_xor(if odd { p0 } else { p1 }, 1);
    let rb = warp::shuffle_xor(if odd { p2 } else { p3 }, 1);
    let (lo0, hi0) = if odd { (ra, p1) } else { (p0, ra) };
    let (lo2, hi2) = if odd { (rb, p3) } else { (p2, rb) };
    let rc = warp::shuffle_xor(if high { lo0 } else { lo2 }, 2);
    let rd = warp::shuffle_xor(if high { hi0 } else { hi2 }, 2);
    [if high { rc } else { lo0 }, if high { rd } else { hi0 }, if high { lo2 } else { rc }, if high { hi2 } else { rd }]
}

#[repr(C, align(16))]
struct SharedW13 {
    a: [[Four; W13_BLKS * 2]; ROWS_ALL], // 8 * 320 * 16 = 40,960 B
    sf: [[u32; W13_BLKS / 4]; ROWS_ALL], // 8 * 40 * 4   =  1,280 B
    acc: [[[f32; 4]; 32]; 2],            // 2 * 32 * 16  =  1,024 B
    next: [u32; 2],                      //                     8 B
    token: [u8; MAX_GROUPS],             // route pair -> original input row, only for reuse
}

#[repr(C, align(16))]
struct SharedW2Rows {
    a: [[Four; W2_BLKS * 2]; ROWS_ALL], // 8 * 72 * 16 = 9,216 B
    sf: [[u32; W2_BLKS / 4]; ROWS_ALL], // 8 * 9 * 4   =   288 B
}

#[repr(C, align(16))]
struct SharedW2 {
    rows: [SharedW2Rows; 2], // 19,008 B
    next: [u32; 2],
}

const DYN_SHARED_BYTES: usize = 44032; // 43 KiB -> 2 CTAs/SM = 86 KiB + 0.5 KiB static < 99 KiB
const _: () = assert!(size_of::<SharedW13>() <= DYN_SHARED_BYTES);
const _: () = assert!(size_of::<SharedW2>() <= DYN_SHARED_BYTES);

#[inline(always)]
fn pick_sf3(sf: [u32; 3], i: usize) -> u32 {
    if i == 0 { sf[0] } else if i == 1 { sf[1] } else { sf[2] }
}

/// Nine groups of four W2 scales are striped across lanes t=0..3. Only t=0 uses
/// word 2 as data. Keep base+1 in t=1's spare word so the pending tile still
/// fits in three words per lane. Zero means the words are already decoded.
#[inline(always)]
fn issue_w2_scales(bytes: &[u8], offsets: &[u32], row: usize, t: usize) -> [u32; 3] {
    if !offsets.is_empty() {
        let at = offsets[row] as usize;
        if bytes[at] == 2 {
            let lo = bytes[at + 1] as u32;
            let d0 = bytes[at + 2 + t] as u32;
            let d1 = bytes[at + 6 + t] as u32;
            let last = if t == 0 { bytes[at + 10] as u32 } else { lo + 1 };
            return [d0, d1, last];
        }
    }
    // Untagged raw planes, wide rows (tag 0), and legacy one-bit rows (tag 1).
    let mut words = [0; 3];
    each!(I in [0 1 2] {
        let q = 4 * I + t;
        if q < W2_N {
            words[I] = four_scales(bytes, offsets, row, q * 4, W2_BLKS);
        }
    });
    words
}

#[inline(always)]
fn expand_w2_scales(words: [u32; 3], marker: u32) -> [u32; 3] {
    if marker == 0 {
        return words;
    }
    let base = (marker - 1) * 0x0101_0101;
    [by_twos(base, words[0]), by_twos(base, words[1]), by_twos(base, words[2])]
}

// Use literal indices on the staged hot path. An indirect access to a
// register tile can force local memory. Keep the reduction order unchanged.
const _: () = assert!(W13_N == 10 && W2_N == 9);
macro_rules! strip_chunks {
    ($unroll:expr, $n:expr, $j:ident, $body:block) => {
        if $unroll {
            each!(INDEX in [0 1 2 3 4 5 6 7 8 9] {
                if INDEX < $n {
                    let $j = INDEX;
                    $body
                }
            });
        } else {
            let mut $j = 0usize;
            while $j < $n {
                $body
                $j += 1;
            }
        }
    };
}

// Inactive MMA rows repeat the first route of the group. In reuse mode the
// physical activation and scale rows are the original token indices instead.
#[inline(always)]
fn lane_rows(rows: usize, place: Place) -> [usize; 2] {
    let ar = if (place.lane & 7) < rows { place.lane & 7 } else { 0 };
    let sr = if place.g < rows { place.g } else { 0 };
    [ar, sr]
}

/// Direct-register multiply of `N` 4-block chunks (`9` for W2, `10` for W1/W3) against swizzled
/// activations `a` (`stride_a` Quads/row) and scales `sf_a` (`stride_sf` u32s/row).
///
/// # Safety
/// `a` and `sf_a` point to shared inputs with valid physical rows `ar` and `sr` respectively.
#[inline(always)]
unsafe fn multiply_chunk<const N: usize, const UNROLL: bool>(
    mut acc: [f32; 4],
    w: &[[u32; 4]; N],
    sf_w: [u32; 3],
    a: *const Four,
    sf_a: *const u32,
    stride_a: usize,
    stride_sf: usize,
    [ar, sr]: [usize; 2],
    place: Place,
) -> [f32; 4] {
    let a_row = unsafe { a.add(ar * stride_a) };
    let sf_row = unsafe { sf_a.add(sr * stride_sf) };
    strip_chunks!(UNROLL, N, j, {
        let sfb = warp::shuffle(pick_sf3(sf_w, j >> 2), (place.g * 4 + (j & 3)) as u32);
        let sfa = unsafe { *sf_row.add(j) };
        let q = blocks_to_fragments(w[j], place.lane);
        each!(S4 in [0 1 2 3] {
            let b = spread(q[S4]);
            let col = ((4 * j + S4) * 2 + (place.lane >> 4)) ^ (ar & 7);
            let a_frag = unsafe { ldmatrix_x4(a_row.add(col) as *const u32) };
            acc = unsafe { mma_mixed(acc, a_frag, b, [sfa, sfb], S4 as u16) };
        });
    });
    acc
}

// Only thread 0 claims work. The other threads consume its published task number
// after the existing block barrier. Neither task width crosses a group boundary.
const _: () = assert!(W13_STRIPS % 4 == 0 && W2_TILES % 4 == 0);

#[inline(always)]
fn next_task(plan: Schedule, task: u32, reserved: u32, counter: &DeviceAtomicU32) -> u32 {
    if plan.same_ticket(task) {
        task + 1
    } else {
        plan.first(reserved + counter.fetch_add(1, Relaxed))
    }
}

// W1 and W3 have 1152 rows of 160 packed blocks, W2 has 5120 rows of 36.
// Their shapes differ but all three occupy this many 16-byte words.
const PLANE_WORDS: usize = INNER_1152 * W13_BLKS;
const _: () = assert!(PLANE_WORDS == HIDDEN * W2_BLKS);
// Allow 1 KiB for the existing group tables (492 bytes before padding). The
// staged variant still fits below 48 KiB per CTA including the dynamic area.
const _: () = assert!(DYN_SHARED_BYTES + 1024 + MAX_GROUPS * size_of::<[u64; 3]>() <= 48 * 1024);

#[inline(always)]
fn plane_bases(w1: &[u128], w3: &[u128], w2: &[u128]) -> [u64; 3] {
    assert!(w1.len() >= PLANE_WORDS && w3.len() >= PLANE_WORDS && w2.len() >= PLANE_WORDS);
    [w1.as_ptr() as u64, w3.as_ptr() as u64, w2.as_ptr() as u64]
}

// For <=8 rows the second half of BASES is free. Stage the byte pointers
// alongside the three weight pointers, without resizing the shared array.
const SCALE_START: usize = MAX_GROUPS / 2;
const UP_STRIDE: usize = 2 + W13_BLKS / 4;
const DOWN_STRIDE: usize = 2 + W2_BLKS / 4;
const _: () = assert!(SCALE_START == 48 && UP_STRIDE == 42 && DOWN_STRIDE == 11);

/// Only valid for matrices produced by the TP2 external compact encoder.
/// A single wide row increases the length. Keep both up planes on the
/// general reader when either has an escape. Down is independent.
#[inline(always)]
fn compact_bases(one: &[u8], three: &[u8], two: &[u8]) -> [u64; 3] {
    let mut bases = [0; 3];
    if one.len() == INNER_1152 * UP_STRIDE && three.len() == INNER_1152 * UP_STRIDE {
        bases[0] = one.as_ptr() as u64;
        bases[1] = three.as_ptr() as u64;
    }
    if two.len() == HIDDEN * DOWN_STRIDE {
        bases[2] = two.as_ptr() as u64;
    }
    bases
}

#[inline(always)]
fn compact_up(matrix: &[u8; INNER_1152 * UP_STRIDE], row: usize, quarter: usize, t: usize) -> [u32; 3] {
    let at = row * UP_STRIDE;
    let base = matrix[at + 1] as u32 * 0x0101_0101;
    let first = at + 2 + quarter * W13_N + t;
    let a = matrix[first] as u32;
    let b = matrix[first + 4] as u32;
    let c = if t < 2 { matrix[first + 8] as u32 } else { 0 };
    [by_twos(base, a), by_twos(base, b), by_twos(base, c)]
}

#[inline(always)]
fn compact_down(matrix: &[u8; HIDDEN * DOWN_STRIDE], row: usize, t: usize) -> [u32; 3] {
    let at = row * DOWN_STRIDE;
    // Preserve the marker in lanes 1..3 for expand_w2_scales, including base 255.
    let last = if t == 0 {
        matrix[at + 10] as u32
    } else {
        matrix[at + 1] as u32 + 1
    };
    [matrix[at + 2 + t] as u32, matrix[at + 6 + t] as u32, last]
}

// Emit the original table access unless the launch explicitly stages bases.
macro_rules! strip_plane {
    ($table:ident, $eid:ident, $p0:ident, $plane:literal) => {
        $table[$eid]
    };
    ($table:ident, $eid:ident, $p0:ident, $plane:literal, $bases:ident) => {{
        // SAFETY: only published group starts are used. Before the block barrier
        // their unique writer checked each slice in plane_bases. Its backing
        // remains live and immutable through both phases of this kernel.
        unsafe { &*($bases[$p0][$plane] as *const [u128; PLANE_WORDS]) }
    }};
}

/// Fused single-launch direct-register streaming MoE (`W1 + W3 + SwiGLU + Quant + W2`) for TP2
/// `inner = 1152`, `count <= 16` (`96` max pairs), PDL-chained, `2 CTAs/SM` (`96` CTAs on GB10).
macro_rules! strip_launch {
    ($name:ident, $precleared:literal, $minimum:tt, $group4:literal, $unroll:literal, $reuse:literal $(, $bases:ident, $stride:literal)?) => {
#[cuda_module]
pub mod $name {
    use super::*;

    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 2)]
    // No grid in the contract: any number of blocks goes round with the tasks until there are none, but the tests
    // begin behind most tasks, which depends on their number of blocks. So they have a launch with one block.
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), dynamic_shared = 44032, requires = (
        x.len() == 8 * x_scale.len(), rows.len() == shares.len(),
        w1.len() == s1.len(), w3.len() == s3.len(), w2.len() == s2.len(),
        w1.len() == w3.len(), w1.len() == w2.len(),
        work_ctr.len() >= 2, counters.len() >= $minimum,
    ))]
    pub fn $name(
        x: &[u128],
        x_scale: &[u32],
        rows: &[u32],
        shares: &[f32],
        starts: &[u32],
        active: &[u32],
        some_of: &[u32],
        subset_count: &[u32],
        w1: &[&[u128]],
        s1: &[&[u8]],
        o1: &[&[u32]],
        w3: &[&[u128]],
        s3: &[&[u8]],
        o3: &[&[u32]],
        w2: &[&[u128]],
        s2: &[&[u8]],
        o2: &[&[u32]],
        mut codes: DisjointSlice<u8>,
        mut scales: DisjointSlice<u8>,
        mut partials: DisjointSlice<f32>,
        work_ctr: &[DeviceAtomicU32],
        counters: &[DeviceAtomicU32],
    ) {
        static mut EXPERT_AT: SharedArray<u16, MAX_GROUPS> = SharedArray::UNINIT;
        static mut ROWS_AT: SharedArray<u8, MAX_GROUPS> = SharedArray::UNINIT;
        static mut GROUP_P0: SharedArray<u16, MAX_GROUPS> = SharedArray::UNINIT;
        static mut STARTS_BM: SharedArray<BlockAtomicU32, 3> = SharedArray::UNINIT;
        $(static mut $bases: SharedArray<[u64; 3], MAX_GROUPS> = SharedArray::UNINIT;)?

        let _ = launch;
        wait_for_kernel(true);
        let n_sub = subset_count[0] as usize;
        if n_sub == 0 {
            start_next_kernel(true);
            return;
        }

        let place = Place::here();
        let Place { thread, warp, lane, g, t } = place;
        let (first, last) = (evict_first(), evict_last());
        let dyn_ptr = DynamicSharedArray::<u128, 16>::get();
        let sm13 = dyn_ptr as *mut SharedW13;
        let partials_ptr = partials.as_mut_ptr();
        let codes_ptr = codes.as_mut_ptr();
        let scales_ptr = scales.as_mut_ptr();

        // Grab first W13 task before the group-table barriers so every active CTA claims work
        // dynamically (never stranding tasks on an unscheduled block).
        if thread == 0 {
            unsafe { (*sm13).next[0] = work_ctr[0].fetch_add(1, Relaxed) };
            unsafe { STARTS_BM[0].store(0, Relaxed) };
            unsafe { STARTS_BM[1].store(0, Relaxed) };
            unsafe { STARTS_BM[2].store(0, Relaxed) };
        }
        thread::sync_threads();

        // Build deterministic ascending 8-row GroupTable in shared memory (identical on every CTA).
        let mut i = thread;
        while i < n_sub {
            let ei = if some_of.len() > 0 { some_of[i] as usize } else { i };
            let p0 = starts[ei] as usize;
            let p1 = (starts[ei + 1] as usize).min(MAX_GROUPS);
            let eid = active[ei] as u16;
            let mut r = p0;
            while r < p1 {
                unsafe {
                    // Empty ranges and experts outside this subset can have
                    // empty table entries during concurrent cold promotion.
                    $(
                        if $stride {
                            assert!(p1 <= SCALE_START);
                            $bases[SCALE_START + r] = compact_bases(s1[eid as usize], s3[eid as usize], s2[eid as usize]);
                        }
                        $bases[r] = plane_bases(w1[eid as usize], w3[eid as usize], w2[eid as usize]);
                    )?
                    EXPERT_AT[r] = eid;
                    ROWS_AT[r] = (p1 - r).min(ROWS_ALL) as u8;
                    STARTS_BM[r >> 5].fetch_or(1u32 << (r & 31), Relaxed);
                }
                r += ROWS_ALL;
            }
            i += 128;
        }
        thread::sync_threads();

        let bm0 = unsafe { STARTS_BM[0].load(Relaxed) };
        let bm1 = unsafe { STARTS_BM[1].load(Relaxed) };
        let bm2 = unsafe { STARTS_BM[2].load(Relaxed) };
        let n_groups = (bm0.count_ones() + bm1.count_ones() + bm2.count_ones()) as usize;
        if n_groups == 0 {
            start_next_kernel(true);
            return;
        }
        if thread < MAX_GROUPS {
            let w_idx = thread >> 5;
            let bit = 1u32 << (thread & 31);
            let word = if w_idx == 0 { bm0 } else if w_idx == 1 { bm1 } else { bm2 };
            if (word & bit) != 0 {
                let mut before = (word & (bit - 1)).count_ones();
                if w_idx >= 1 {
                    before += bm0.count_ones();
                }
                if w_idx >= 2 {
                    before += bm1.count_ones();
                }
                unsafe { GROUP_P0[before as usize] = thread as u16 };
            }
        }
        thread::sync_threads();

        let ready = &counters[..MAX_GROUPS];
        // Cold skips the hot ready words. Both precleared views end at COUNTER_WORDS.
        let base = strip_base(counters.len(), $precleared);
        let w2_done = &counters[MAX_GROUPS..base];
        let strips_done = &counters[base..];

        // ---- Phase 1: Direct-register W1 + W3 + SwiGLU + MXFP8 quant ----------------------------
        let total_w13 = n_groups * W13_STRIPS;
        let grid = thread::gridDim_x() as usize;
        let up = Schedule::new($group4, n_sub, total_w13, grid);
        let first_w13 = up.first(unsafe { (*sm13).next[0] }) as usize;
        if first_w13 < total_w13 {
            let q0 = warp;
            let q1 = (warp + 2) & 3;
            let mut w1_chunk = [[0u32; 4]; W13_N];
            let mut w3_chunk = [[0u32; 4]; W13_N];
            let mut sf1 = [0u32; 3];
            let mut sf3 = [0u32; 3];

            let issue_w13 = |task: usize,
                                 w1_c: &mut [[u32; 4]; W13_N],
                                 w3_c: &mut [[u32; 4]; W13_N],
                                 s1_out: &mut [u32; 3],
                                 s3_out: &mut [u32; 3]| {
                let group = task / W13_STRIPS;
                let col = (task % W13_STRIPS) * 8;
                let p0 = unsafe { GROUP_P0[group] } as usize;
                let eid = unsafe { EXPERT_AT[p0] } as usize;
                let row = col + g;
                let w1_mat = strip_plane!(w1, eid, p0, 0 $(, $bases)?);
                let w3_mat = strip_plane!(w3, eid, p0, 1 $(, $bases)?);
                let w1_base = row * W13_BLKS + q0 * 4 * W13_N;
                let w3_base = row * W13_BLKS + q1 * 4 * W13_N;
                strip_chunks!($unroll, W13_N, j, {
                    w1_c[j] = load_16_past_l1(&w1_mat[w1_base + 4 * j + t], first);
                    w3_c[j] = load_16_past_l1(&w3_mat[w3_base + 4 * j + t], first);
                });
                // Issue both weight quarters before chasing the scale row offsets.
                $(
                    if $stride {
                        // SAFETY: the group owner checked both lengths before
                        // the CTA barrier. Nonzero bases are a matched pair.
                        let at = unsafe { $bases[SCALE_START + p0][0] };
                        if at != 0 {
                            let other = unsafe { $bases[SCALE_START + p0][1] };
                            *s1_out = compact_up(unsafe { &*(at as *const _) }, row, q0, t);
                            *s3_out = compact_up(unsafe { &*(other as *const _) }, row, q1, t);
                            return;
                        }
                    }
                )?
                let p1_sc = Packed::begin(s1[eid], array_of(o1, eid), row);
                let p3_sc = Packed::begin(s3[eid], array_of(o3, eid), row);
                each!(I in [0 1 2] {
                    let q = 4 * I + t;
                    if q < W13_N {
                        s1_out[I] = p1_sc.read((q0 * W13_N + q) * 4);
                        s3_out[I] = p3_sc.read((q1 * W13_N + q) * 4);
                    }
                });
            };

            let sm13_p = sm13;
            let stage_w13_rows = |group: usize| {
                // Up to eight input rows fit in the existing shared tile. Copy
                // them in token order once and map the pair rows at MMA time.
                let (p0, g_rows) = if $reuse {
                    let tokens = x.len() / (W13_BLKS * 2);
                    assert!(tokens <= ROWS_ALL && rows.len() <= MAX_GROUPS);
                    if thread < rows.len() {
                        let tok = rows[thread] as usize;
                        assert!(tok < tokens);
                        unsafe { (*sm13_p).token[thread] = tok as u8 };
                    }
                    (0, tokens)
                } else {
                    let p0 = unsafe { GROUP_P0[group] } as usize;
                    (p0, unsafe { ROWS_AT[p0] } as usize)
                };
                let mut u = thread;
                while u < g_rows * (W13_BLKS * 2) {
                    let r = u / (W13_BLKS * 2);
                    let c = u - r * (W13_BLKS * 2);
                    let tok = if $reuse { r } else { rows[p0 + r] as usize };
                    unsafe { (*sm13_p).a[r][c ^ (r & 7)] = Four(words(x[tok * (W13_BLKS * 2) + c])) };
                    u += 128;
                }
                let mut u = thread;
                while u < g_rows * (W13_BLKS / 4) {
                    let r = u / (W13_BLKS / 4);
                    let c = u - r * (W13_BLKS / 4);
                    let tok = if $reuse { r } else { rows[p0 + r] as usize };
                    unsafe { (*sm13_p).sf[r][c] = x_scale[tok * (W13_BLKS / 4) + c] };
                    u += 128;
                }
            };

            let publish_tile = |done_task: usize| {
                let group = done_task / W13_STRIPS;
                let tile = (done_task % W13_STRIPS) / 4;
                let p0 = unsafe { GROUP_P0[group] } as usize;
                let g_rows = unsafe { ROWS_AT[p0] } as usize;
                // All 32 lanes of warp 0 arrive. bar.warp.sync orders their stores before
                // lane 0's device-scope RMW. The last AcqRel arrival broadcasts via the
                // second warp barrier below. The same handoff publishes bytes via ready.
                if !$precleared {
                    fence_gpu();
                }
                warp::sync_mask(u32::MAX);
                let before = if lane == 0 {
                    strips_done[group * W13_TILES + tile].fetch_add(1, AcqRel)
                } else {
                    0
                };
                let before = warp::shuffle(before, 0);
                if (before & 3) != 3 {
                    return;
                }
                warp::sync_mask(u32::MAX);
                let mut r = 0usize;
                while r < g_rows {
                    let pair = p0 + r;
                    let v = unsafe { load_past_l1(&*(partials_ptr.add(pair * HIDDEN + tile * 32 + lane) as *const f32)) };
                    let scale = scale_for(most_of_warp(v.abs()));
                    let q = code(v * inverse(scale));
                    unsafe {
                        store_byte(&mut *codes_ptr.add(pair * INNER_1152 + tile * 32 + lane), q, last);
                        if lane == 0 {
                            store_byte(&mut *scales_ptr.add(pair * W13_TILES + tile), scale, last);
                        }
                    }
                    r += 1;
                }
                if !$precleared {
                    fence_gpu();
                }
                warp::sync_mask(u32::MAX);
                if lane == 0 {
                    ready[group].fetch_add(1, Release);
                }
            };

            let mut cur = first_w13;
            let mut done = cur;
            let mut to_publish = false;
            issue_w13(cur, &mut w1_chunk, &mut w3_chunk, &mut sf1, &mut sf3);
            stage_w13_rows(cur / W13_STRIPS);
            if thread == 0 {
                unsafe { (*sm13).next[1] = next_task(up, cur as u32, 0, &work_ctr[0]) };
            }
            let mut slot = 1usize;
            loop {
                thread::sync_threads();
                let next = unsafe { (*sm13).next[slot] } as usize;
                let got = if thread == 0 { next_task(up, next as u32, 0, &work_ctr[0]) } else { 0 };
                let cur_group = cur / W13_STRIPS;
                let cur_p0 = unsafe { GROUP_P0[cur_group] } as usize;
                let cur_rows = unsafe { ROWS_AT[cur_p0] } as usize;
                let [ar, sr] = lane_rows(cur_rows, place);
                let inputs = if $reuse {
                    // First stage and CTA barrier precede this read. Swizzle
                    // follows the physical row for both matrix quarters.
                    unsafe { [(*sm13).token[cur_p0 + ar] as usize, (*sm13).token[cur_p0 + sr] as usize] }
                } else {
                    [ar, sr]
                };

                let mut q_step = 0usize;
                while q_step < 4 {
                    if q_step == q0 {
                        let acc_in = if q0 > 0 { unsafe { (*sm13).acc[0][lane] } } else { [0.0; 4] };
                        let acc_out = unsafe {
                            multiply_chunk::<W13_N, $unroll>(
                                acc_in,
                                &w1_chunk,
                                sf1,
                                (&raw const (*sm13).a[0][q0 * 8 * W13_N]) as *const Four,
                                (&raw const (*sm13).sf[0][q0 * W13_N]) as *const u32,
                                W13_BLKS * 2,
                                W13_BLKS / 4,
                                inputs,
                                place,
                            )
                        };
                        unsafe { (*sm13).acc[0][lane] = acc_out };
                    }
                    if q_step == q1 {
                        let acc_in = if q1 > 0 { unsafe { (*sm13).acc[1][lane] } } else { [0.0; 4] };
                        let acc_out = unsafe {
                            multiply_chunk::<W13_N, $unroll>(
                                acc_in,
                                &w3_chunk,
                                sf3,
                                (&raw const (*sm13).a[0][q1 * 8 * W13_N]) as *const Four,
                                (&raw const (*sm13).sf[0][q1 * W13_N]) as *const u32,
                                W13_BLKS * 2,
                                W13_BLKS / 4,
                                inputs,
                                place,
                            )
                        };
                        unsafe { (*sm13).acc[1][lane] = acc_out };
                    }
                    if q_step == 1 && warp == 0 && to_publish {
                        publish_tile(done);
                    }
                    thread::sync_threads();
                    q_step += 1;
                }

                if warp == 0 && g < cur_rows {
                    let cur_col = (cur % W13_STRIPS) * 8;
                    let rw = shares[cur_p0 + g];
                    let a0 = unsafe { (*sm13).acc[0][lane][0] };
                    let a1 = unsafe { (*sm13).acc[0][lane][1] };
                    let b0 = unsafe { (*sm13).acc[1][lane][0] };
                    let b1 = unsafe { (*sm13).acc[1][lane][1] };
                    let out_ptr = unsafe { partials_ptr.add((cur_p0 + g) * HIDDEN + cur_col + 2 * t) };
                    store_pair_cg(unsafe { &mut *(out_ptr as *mut [f32; 2]) }, gated(a0, b0, rw), gated(a1, b1, rw), last);
                }
                done = cur;
                to_publish = true;
                if next >= total_w13 {
                    break;
                }
                cur = next;
                issue_w13(cur, &mut w1_chunk, &mut w3_chunk, &mut sf1, &mut sf3);
                if !$reuse && cur / W13_STRIPS != done / W13_STRIPS {
                    stage_w13_rows(cur / W13_STRIPS);
                }
                slot ^= 1;
                if thread == 0 {
                    unsafe { (*sm13).next[slot] = got };
                }
            }
            if warp == 0 {
                publish_tile(done);
            }
        }
        thread::sync_threads();

        // ---- Phase 2: Direct-register 32-row W2 streaming (overlaps tail W1+W3!) ----------------
        let sm2 = dyn_ptr as *mut SharedW2;
        let total_w2 = n_groups * W2_TILES;
        let down = Schedule::new($group4, n_sub, total_w2, grid);
        let first_w2 = down.first(thread::blockIdx_x()) as usize;
        if first_w2 < total_w2 {
            let mut buf_w = [[[0u32; 4]; W2_N]; 2];
            let mut buf_sf = [[0u32; 3]; 2];

            let issue_w2 = |task: usize, w_out: &mut [[u32; 4]; W2_N], sf_out: &mut [u32; 3]| {
                let group = task / W2_TILES;
                let col = (task % W2_TILES) * 32 + warp * 8;
                let p0 = unsafe { GROUP_P0[group] } as usize;
                let eid = unsafe { EXPERT_AT[p0] } as usize;
                let row = col + g;
                let w2_mat = strip_plane!(w2, eid, p0, 2 $(, $bases)?);
                let w_base = row * W2_BLKS;
                strip_chunks!($unroll, W2_N, j, {
                    w_out[j] = load_16_past_l1(&w2_mat[w_base + 4 * j + t], first);
                });
                $(
                    if $stride {
                        // SAFETY: as for W1/W3, checked independently for W2.
                        let at = unsafe { $bases[SCALE_START + p0][2] };
                        if at != 0 {
                            *sf_out = compact_down(unsafe { &*(at as *const _) }, row, t);
                            return;
                        }
                    }
                )?
                *sf_out = issue_w2_scales(s2[eid], array_of(o2, eid), row, t);
            };

            let sm2_p = sm2;
            let stage_w2_rows = |group: usize, half: usize| {
                while ready[group].load(Acquire) != W13_TILES as u32 {
                    unsafe { nanosleep(100) };
                }
                let p0 = unsafe { GROUP_P0[group] } as usize;
                let g_rows = unsafe { ROWS_AT[p0] } as usize;
                let codes_base = codes_ptr as *const u128;
                let scales_base = scales_ptr as *const u32;
                let mut u = thread;
                while u < g_rows * (W2_BLKS * 2) {
                    let r = u / (W2_BLKS * 2);
                    let c = u - r * (W2_BLKS * 2);
                    let v = unsafe { load_16_cg_plain(codes_base.add((p0 + r) * (W2_BLKS * 2) + c)) };
                    unsafe { (*sm2_p).rows[half].a[r][c ^ (r & 7)] = Four(v) };
                    u += 128;
                }
                let mut u = thread;
                while u < g_rows * W2_N {
                    let r = u / W2_N;
                    let c = u - r * W2_N;
                    let v = unsafe { word_cg(&*scales_base.add((p0 + r) * W2_N + c)) };
                    unsafe { (*sm2_p).rows[half].sf[r][c] = v };
                    u += 128;
                }
            };

            let mut cur = first_w2;
            let mut half = 0usize;
            issue_w2(cur, &mut buf_w[0], &mut buf_sf[0]);
            stage_w2_rows(cur / W2_TILES, 0);
            if thread == 0 {
                unsafe { (*sm2).next[0] = down.second(first_w2 as u32, grid as u32) };
            }

            // Match run_w2's step(0), step(1). Constant indices let the compiler keep both
            // weight tiles in registers. Either phase can finish the last task and exit.
            loop {
                each!(IDX in [0 1] {
                    thread::sync_threads();
                    let next = unsafe { (*sm2).next[IDX] } as usize;
                    let more = next < total_w2;
                    let cur_group = cur / W2_TILES;
                    let mut next_half = half;
                    let mut got = 0u32;
                    if more {
                        issue_w2(next, &mut buf_w[IDX ^ 1], &mut buf_sf[IDX ^ 1]);
                        if thread == 0 {
                            got = next_task(down, next as u32, down.reserved(grid as u32), &work_ctr[1]);
                        }
                        if next / W2_TILES != cur_group {
                            next_half = half ^ 1;
                            stage_w2_rows(next / W2_TILES, next_half);
                        }
                    }
                    let p0 = unsafe { GROUP_P0[cur_group] } as usize;
                    let g_rows = unsafe { ROWS_AT[p0] } as usize;
                    let col = (cur % W2_TILES) * 32 + warp * 8;
                    // All lanes participate, including lanes whose group has a wide row.
                    let marker = warp::shuffle(buf_sf[IDX][2], (g * 4 + 1) as u32);
                    let sf = expand_w2_scales(buf_sf[IDX], marker);
                    let acc = unsafe {
                        multiply_chunk::<W2_N, $unroll>(
                            [0.0; 4],
                            &buf_w[IDX],
                            sf,
                            (&raw const (*sm2).rows[half].a[0][0]) as *const Four,
                            (&raw const (*sm2).rows[half].sf[0][0]) as *const u32,
                            W2_BLKS * 2,
                            W2_N,
                            lane_rows(g_rows, place),
                            place,
                        )
                    };
                    if g < g_rows {
                        let out_ptr = unsafe { partials_ptr.add((p0 + g) * HIDDEN + col + 2 * t) };
                        store_pair_cg(unsafe { &mut *(out_ptr as *mut [f32; 2]) }, acc[0], acc[1], last);
                    }
                    // Self-reset `ready[cur_group]` and `w2_done[cur_group]` with Release ordering once
                    // all 160 W2 tasks of `cur_group` have passed `stage_w2_rows` + `multiply` (zero
                    // `memset` kernel and safe across back-to-back PDL launches!).
                    if !$precleared
                        && thread == 0
                        && w2_done[cur_group].fetch_add(1, AcqRel) == (W2_TILES - 1) as u32
                    {
                        ready[cur_group].store(0, Release);
                        w2_done[cur_group].store(0, Release);
                    }
                    if !more {
                        break;
                    }
                    cur = next;
                    half = next_half;
                    if thread == 0 {
                        unsafe { (*sm2).next[IDX ^ 1] = got };
                    }
                });
            }
        }
        start_next_kernel(true);
    }
}
    };
}

strip_launch!(split_experts_1152_early, false, 3648, false, false, false);
strip_launch!(split_experts_1152_staged, false, 3648, false, false, false, BASES, false);
strip_launch!(split_experts_1152_unrolled, false, 3648, false, true, false, BASES, false);
strip_launch!(split_experts_1152_reuse, false, 3648, false, true, true, BASES, false);
strip_launch!(split_experts_1152_stride, false, 3648, false, true, false, BASES, true);
strip_launch!(split_experts_1152_precleared, true, 3552, false, false, false);
strip_launch!(split_experts_1152_group4, false, 3648, true, false, false);
strip_launch!(split_experts_1152_group4_precleared, true, 3552, true, false, false);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_stride_reads_match_every_scale_group() {
        fn matrix<const N: usize>(stride: usize) -> Box<[u8; N]> {
            let mut data = vec![0u8; N];
            for (i, row) in data.chunks_exact_mut(stride).enumerate() {
                row[0] = 2;
                row[1] = i as u8;
                for (j, byte) in row[2..].iter_mut().enumerate() {
                    // Include all 256 delta words and bases, without overflow.
                    *byte = if i % 256 <= 252 { (i * 13 + j * 7) as u8 } else { 0 };
                }
            }
            data.into_boxed_slice().try_into().unwrap()
        }
        let up = matrix::<{ INNER_1152 * UP_STRIDE }>(UP_STRIDE);
        let down = matrix::<{ HIDDEN * DOWN_STRIDE }>(DOWN_STRIDE);
        let offsets = |rows: usize, stride: usize| (0..rows).map(|r| (r * stride) as u32).collect::<Vec<_>>();
        let o1 = offsets(INNER_1152, UP_STRIDE);
        let o2 = offsets(HIDDEN, DOWN_STRIDE);
        for row in 0..INNER_1152 {
            for quarter in 0..4 {
                for t in 0..4 {
                    let got = compact_up(&up, row, quarter, t);
                    for j in (t..W13_N).step_by(4) {
                        let k = (quarter * W13_N + j) * 4;
                        assert_eq!(got[j / 4], four_scales(&up[..], &o1, row, k, W13_BLKS));
                    }
                }
            }
        }
        for row in 0..HIDDEN {
            for t in 0..4 {
                assert_eq!(compact_down(&down, row, t), issue_w2_scales(&down[..], &o2, row, t));
            }
        }
    }

    #[test]
    fn compact_stride_requires_both_up_planes_and_independent_down() {
        let up = vec![2; INNER_1152 * UP_STRIDE];
        let down = vec![2; HIDDEN * DOWN_STRIDE];
        let escaped_up = vec![0; up.len() + 1 + W13_BLKS - UP_STRIDE];
        let escaped_down = vec![0; down.len() + 1 + W2_BLKS - DOWN_STRIDE];
        let all = compact_bases(&up, &up, &down);
        assert!(all.iter().all(|&p| p != 0));
        assert_eq!(compact_bases(&up, &escaped_up, &down), [0, 0, all[2]]);
        assert_eq!(compact_bases(&escaped_up, &up, &down), [0, 0, all[2]]);
        assert_eq!(compact_bases(&up, &up, &escaped_down), [all[0], all[1], 0]);
        assert_eq!(compact_bases(&up[1..], &up, &down[1..]), [0; 3]);
    }

    #[test]
    fn unrolled_tiles_have_the_same_register_and_mma_order() {
        fn order<const N: usize, const UNROLL: bool>() -> Vec<usize> {
            let mut indices = vec![];
            strip_chunks!(UNROLL, N, j, {
                each!(S4 in [0 1 2 3] {
                    indices.push(4 * j + S4);
                });
            });
            indices
        }
        assert_eq!(order::<W13_N, false>(), order::<W13_N, true>());
        assert_eq!(order::<W2_N, false>(), order::<W2_N, true>());
        assert_eq!(order::<W13_N, true>(), (0..40).collect::<Vec<_>>());
        assert_eq!(order::<W2_N, true>(), (0..36).collect::<Vec<_>>());
    }

    #[test]
    fn staged_planes_follow_active_group_starts_and_replacement() {
        let words: Vec<_> = (0..PLANE_WORDS + 2).map(|i| i as u128).collect();
        let mut bases = [[0; 3]; MAX_GROUPS];
        // Empty entries represent inactive experts. The second pass swaps
        // backing slots while reusing the same sparse group starts.
        for offset in [0, 2] {
            let w1: [&[u128]; 3] = [&[], &words[offset..], &words[2 - offset..]];
            let w3: [&[u128]; 3] = [&[], &words[1..], &words[1..]];
            let w2 = [w1[0], w1[2], w1[1]];
            for (p0, eid) in [(0, 1), (8, 1), (MAX_GROUPS - 1, 2)] {
                bases[p0] = plane_bases(w1[eid], w3[eid], w2[eid]);
                let a = strip_plane!(w1, eid, p0, 0, bases);
                let b = strip_plane!(w3, eid, p0, 1, bases);
                let c = strip_plane!(w2, eid, p0, 2, bases);
                for (staged, direct) in [(a, w1[eid]), (b, w3[eid]), (c, w2[eid])] {
                    assert_eq!(staged.as_ptr(), direct.as_ptr());
                    assert_eq!(&staged[..], &direct[..PLANE_WORDS]);
                }
            }
        }
        assert_eq!(bases[1], [0; 3]);
    }

    #[test]
    fn staging_rejects_any_short_active_plane() {
        let words = vec![0u128; PLANE_WORDS];
        for i in 0..3 {
            let mut planes = [&words[..]; 3];
            planes[i] = &words[..PLANE_WORDS - 1];
            assert!(std::panic::catch_unwind(|| plane_bases(planes[0], planes[1], planes[2])).is_err());
        }
    }

    #[test]
    fn precleared_replays_keep_hot_and_cold_ready_disjoint() {
        let mut words = [u32::MAX - 3; COUNTER_WORDS];
        let prefix = 2 * MAX_GROUPS;
        assert_eq!(strip_base(COUNTER_WORDS, false), prefix);
        assert_eq!(COUNTER_WORDS - MAX_GROUPS, 3552);
        // All hot, all cold, mixed, empty, and the early-W13 path skipping cold strips.
        for (hot, cold) in [(96, 0), (0, 96), (48, 48), (0, 0), (31, 0), (1, 95), (96, 0)] {
            for lane in 0..32 {
                for i in (lane..prefix).step_by(32) {
                    words[i] = 0;
                }
            }
            for (offset, groups) in [(0, hot), (MAX_GROUPS, cold)] {
                let view = &mut words[offset..];
                let base = strip_base(view.len(), true);
                assert_eq!(offset + base, prefix);
                assert_eq!(view[..MAX_GROUPS], [0; MAX_GROUPS]);
                for task in 0..groups * W13_STRIPS {
                    let group = task / W13_STRIPS;
                    let tile = (task % W13_STRIPS) / 4;
                    let at = base + group * W13_TILES + tile;
                    let before = view[at];
                    view[at] = before.wrapping_add(1);
                    if before & 3 == 3 {
                        view[group] += 1;
                    }
                }
                for g in 0..MAX_GROUPS {
                    assert_eq!(view[g], if g < groups { W13_TILES as u32 } else { 0 });
                }
            }
            assert!(words[prefix..].iter().all(|x| x & 3 == 0));
            assert!(words[..hot].iter().all(|&x| x == W13_TILES as u32));
        }
    }

    // Emulate both warp shuffles, including the source lane for the ninth word.
    fn check_warp(bytes: &[u8], offsets: &[u32]) {
        let issued: [_; 32] = std::array::from_fn(|lane| issue_w2_scales(bytes, offsets, lane / 4, lane % 4));
        for g in 0..8 {
            let marker = issued[4 * g + 1][2];
            for j in 0..W2_N {
                let lane = 4 * g + (j & 3);
                let decoded = expand_w2_scales(issued[lane], marker);
                assert_eq!(pick_sf3(decoded, j >> 2), four_scales(bytes, offsets, g, j * 4, W2_BLKS));
            }
        }
    }

    #[test]
    fn w2_raw_and_mixed_rows_match_four_scales() {
        let raw: Vec<_> = (0..8 * W2_BLKS + 1).map(|i| i as u8).collect();
        check_warp(&raw, &[]);
        check_warp(&raw[1..], &[]);
        for delta in 0..=255u8 {
            let mut bytes = Vec::new();
            let mut offsets = Vec::new();
            for g in 0..8u8 {
                offsets.push(bytes.len() as u32);
                match g {
                    0 | 5 => {
                        bytes.push(0);
                        bytes.extend((0..36).map(|i| delta.wrapping_add(i)));
                    }
                    1 | 4 => bytes.extend_from_slice(&[1, 254, delta, !delta, delta, !delta, delta & 15]),
                    _ => {
                        let base = if g == 7 {
                            255
                        } else if g == 6 {
                            252
                        } else {
                            0
                        };
                        bytes.extend_from_slice(&[2, base]);
                        bytes.extend((0..9).map(|i| if base == 255 { 0 } else { delta.wrapping_add(i) }));
                    }
                }
            }
            check_warp(&bytes, &offsets);
        }
    }
}
