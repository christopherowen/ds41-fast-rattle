//! The shared expert's first two layers, and how the experts' results come together, as ds41-fast's
//! src/runtime/15_moe_exact_shared.cuh has them for prefill. The lines below are of that file. The weights are e4m3
//! with a scale for 32 x 32 of them.

use crate::ring::{Control, Slab, State};
use crate::span::Word;
use crate::tools::*;
use crate::wire::{Out, Waves};
use crate::{each, gated_unit};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_all, cp_async_wait_group};
use cuda_device::wmma::ldmatrix_x4;
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, thread, verify, warp,
};
use ds41_common::{Grid, HIDDEN, Quad, inverse, put};

/// Blocks of 32 inner elements.
const BLOCKS: usize = HIDDEN / 32;

/// `rt_shared_w1w3_swiglu_quant_decode_kernel` (:739): a tile of `$rows` rows and 32 outputs of both layers, through
/// the gated unit and as e4m3 codes with a scale. A step takes 128 of the inner elements. The kernel multiplies one
/// step while the next one arrives.
macro_rules! gated_tile {
    ($name:ident, $rows:literal rows $subs:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 3)]
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                x.len() == 2 * x_scale.len(), codes.len() == 32 * scales.len(), w1.len() == w3.len(), n <= 32 * grid.x,
                m <= $rows * grid.y,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], w1: &[u128], s1: &[u8], w3: &[u128], s3: &[u8],
                mut codes: DisjointSlice<u8, Grid>,
                mut scales: DisjointSlice<u8, Grid>, m: u32, n: u32,
            ) {
                const STEPS: usize = BLOCKS / 4;
                const ROW: usize = HIDDEN / 16;
                const W: usize = 2 * $rows * 8;
                static mut ROOM: SharedArray<u128, { 2 * ($rows + 64) * 8 }> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u8, { 2 * $rows * 4 }> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u8, 16> = SharedArray::UNINIT;
                let _ = launch;
                let (m, n) = (m as usize, n as usize);
                let part = thread::blockIdx_x() as usize;
                let first_row = thread::blockIdx_y() as usize * $rows;
                let first_column = part * 32;
                if first_row >= m || first_column >= n {
                    return;
                }
                let some = (m - first_row).min($rows);
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let last = evict_last();
                let policy = if m > $rows { last } else { evict_first() };

                // Rows past the end count as zeros.
                let mut at = some * 8 + thread;
                while at < $rows * 8 {
                    unsafe {
                        ROOM[at] = 0;
                        ROOM[$rows * 8 + at] = 0;
                    }
                    at += 128;
                }
                let mut at = some * 4 + thread;
                while at < $rows * 4 {
                    unsafe {
                        X_SCALES[at] = 127;
                        X_SCALES[$rows * 4 + at] = 127;
                    }
                    at += 128;
                }
                macro_rules! ask {
                    ($step:expr, $half:expr) => {
                        let (step, half): (usize, usize) = ($step, $half);
                        let mut at = thread;
                        while at < some * 8 {
                            let (row, k) = (at / 8, at % 8);
                            let from = &x[(first_row + row) * ROW + step * 8 + k];
                            let to = (half * $rows + row) * 8 + (k ^ row % 8);
                            unsafe { copy_16(&raw mut ROOM[to] as *mut u32, from, last) };
                            at += 128;
                        }
                        each!(I in [0 1] {
                            let (row, k) = (I * 16 + thread / 8, thread % 8);
                            let from = (first_column + row) * ROW + step * 8 + k;
                            let to = W + (half * 32 + row) * 8 + (k ^ row % 8);
                            unsafe {
                                copy_16(&raw mut ROOM[to] as *mut u32, &w1[from], policy);
                                copy_16(&raw mut ROOM[to + 512] as *mut u32, &w3[from], policy);
                            }
                        });
                        unsafe { cp_async_commit_group() };
                        let mut at = thread;
                        while at < some * 4 {
                            let its = x_scale[(first_row + at / 4) * BLOCKS + step * 4 + at % 4];
                            unsafe { X_SCALES[half * ($rows * 4) + at] = its };
                            at += 128;
                        }
                        if thread < 4 {
                            let from = part * BLOCKS + step * 4 + thread;
                            unsafe {
                                W_SCALES[half * 8 + thread] = s1[from];
                                W_SCALES[half * 8 + 4 + thread] = s3[from];
                            }
                        }
                    };
                }
                let (mut gate, mut up) = ([[0.0f32; 4]; 2], [[0.0f32; 4]; 2]);
                ask!(0, 0);
                let mut step = 0usize;
                while step < STEPS {
                    let half = step % 2;
                    if step + 1 < STEPS {
                        ask!(step + 1, half ^ 1);
                        unsafe { cp_async_wait_group(1) };
                    } else {
                        unsafe { cp_async_wait_all() };
                    }
                    thread::sync_threads();
                    each!(K in [0 1 2 3] {
                        let row = warp * 8 + g;
                        let word = |layer: usize, k: usize| {
                            let at = W + layer * 512 + (half * 32 + row) * 8 + (k ^ row % 8);
                            unsafe { *(&raw const ROOM[at] as *const u32).add(t) }
                        };
                        let (two_1, two_3) = ([word(0, K * 2), word(0, K * 2 + 1)],
                            [word(1, K * 2), word(1, K * 2 + 1)]);
                        let (of_1, of_3) = unsafe { (W_SCALES[half * 8 + K] as u32,
                            W_SCALES[half * 8 + 4 + K] as u32) };
                        each!(S in $subs {
                            let row = S * 16 + lane % 16;
                            let at = (half * $rows + row) * 8 + ((K * 2 + lane / 16) ^ row % 8);
                            let row = S * 16 + if t % 2 == 1 { g + 8 } else { g };
                            unsafe {
                                let its = ldmatrix_x4(&raw const ROOM[at] as *const u32);
                                let of_x = X_SCALES[(half * $rows + row) * 4 + K] as u32;
                                gate[S] = mma_codes(gate[S], its, two_1, of_x, of_1);
                                up[S] = mma_codes(up[S], its, two_3, of_x, of_3);
                            }
                        });
                    });
                    thread::sync_threads();
                    step += 1;
                }

                let results = unsafe { &raw mut ROOM[0] as *mut f32 };
                each!(HALF in [0 1 2 3] {
                    let row = g + HALF * 8;
                    if HALF * 8 < $rows && row < some {
                        let (gate, up) = (gate[HALF / 2], up[HALF / 2]);
                        let to = row * 32 + warp * 8 + t * 2;
                        unsafe {
                            *results.add(to) = gated_unit(gate[HALF % 2 * 2], up[HALF % 2 * 2]);
                            *results.add(to + 1) = gated_unit(gate[HALF % 2 * 2 + 1], up[HALF % 2 * 2 + 1]);
                        }
                    }
                });
                thread::sync_threads();
                // A warp writes the 32 results of a row.
                let mut row = warp;
                while row < some {
                    let value = unsafe { *results.add(row * 32 + lane) };
                    write_codes(&mut codes, &mut scales, (first_row + row) * n + first_column, lane, value);
                    row += 4;
                }
            }
        }
    };
}
gated_tile!(gate_16_rows, 16 rows [0]);
gated_tile!(gate_32_rows, 32 rows [0 1]);

/// Asks for 64 bytes of some rows. Those from `inside` on count as zeros. The four parts of a row change places from
/// row to row.
///
/// # Safety `to` has shared memory for all rows, and nobody touches it until the copies have arrived.
#[inline(always)]
unsafe fn ask_rows(to: *mut u128, rows: usize, from: &[u128], first: usize, inside: usize, thread: usize, policy: u64) {
    let mut at = thread;
    while at < rows * 4 {
        let (row, k) = (at / 4, at % 4);
        unsafe {
            let to = to.add(row * 4 + (k ^ row % 4));
            if row < inside {
                copy_16(to as *mut u32, &from[first + row * (HIDDEN / 16) + k], policy);
            } else {
                *to = 0;
            }
        }
        at += 256;
    }
}

#[cuda_module]
pub mod shared {
    use super::*;

    /// The rows and outputs of a tile, and the steps that shared memory has room for.
    const ROWS: usize = 128;
    const COLUMNS: usize = 64;
    const STAGES: usize = 3;

    /// `rt_shared_w1w3_swiglu_quant_kernel` (:520): the same for a tile of 128 rows and 64 outputs, 64 of the inner
    /// elements at a time. The kernel multiplies one step while the next two arrive.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        x.len() == 2 * x_scale.len(), 2 * codes.len() == scales.len(), w1.len() == w3.len(), n <= 64 * grid.x,
        m <= 128 * grid.y,
    ))]
    pub fn gate_128_rows(
        x: &[u128], x_scale: &[u8], w1: &[u128], s1: &[u8], w3: &[u128], s3: &[u8],
        mut codes: DisjointSlice<u128, Grid>, mut scales: DisjointSlice<u8, Grid>, m: u32, n: u32,
    ) {
        const STEPS: usize = BLOCKS / 2;
        const ROW: usize = HIDDEN / 16;
        const W: usize = STAGES * ROWS * 4;
        static mut ROOM: SharedArray<u128, 3072> = SharedArray::UNINIT;
        static mut X_SCALES: SharedArray<u16, 384> = SharedArray::UNINIT;
        static mut W_SCALES: SharedArray<u16, 12> = SharedArray::UNINIT;
        let _ = launch;
        let (m, n) = (m as usize, n as usize);

        // The blocks go down 8 rows of tiles before they go to the right.
        let across = thread::gridDim_x() as usize;
        let block = thread::blockIdx_y() as usize * across + thread::blockIdx_x() as usize;
        let band = block / (8 * across);
        let high = (thread::gridDim_y() as usize - band * 8).min(8);
        let rest = block - band * 8 * across;
        let first_row = (band * 8 + rest % high) * ROWS;
        let first_column = rest / high * COLUMNS;

        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let (g, t) = (lane / 4, lane % 4);
        let (top, half) = (warp / 2 * 32, warp % 2);
        let (first, last) = (evict_first(), evict_last());
        let (rows, columns) = (m.saturating_sub(first_row), n.saturating_sub(first_column));
        macro_rules! ask {
            ($step:expr) => {
                let step: usize = $step;
                let stage = step % STAGES;
                let from_w = first_column * ROW + step * 4;
                unsafe {
                    let to = &raw mut ROOM[stage * ROWS * 4];
                    ask_rows(to, ROWS, x, first_row * ROW + step * 4, rows, thread, last);
                    let to = &raw mut ROOM[W + stage * COLUMNS * 4];
                    ask_rows(to, COLUMNS, w1, from_w, columns, thread, last);
                    ask_rows(to.add(STAGES * COLUMNS * 4), COLUMNS, w3, from_w, columns, thread, last);
                    cp_async_commit_group();
                }
                let two = |from: &[u8], at: usize| from[at] as u16 | (from[at + 1] as u16) << 8;
                if thread < ROWS {
                    let row = first_row + thread;
                    let its = if thread < rows { two(x_scale, row * BLOCKS + step * 2) } else { 0x7F7F };
                    unsafe { X_SCALES[stage * ROWS + thread] = its };
                }
                if thread < 2 {
                    let (mut its_1, mut its_3) = (0x7F7F, 0x7F7F);
                    if thread * 32 < columns {
                        let from = (first_column / 32 + thread) * BLOCKS + step * 2;
                        (its_1, its_3) = (two(s1, from), two(s3, from));
                    }
                    unsafe {
                        W_SCALES[stage * 4 + thread] = its_1;
                        W_SCALES[stage * 4 + 2 + thread] = its_3;
                    }
                }
            };
        }
        let (mut gate, mut up) = ([[[0.0f32; 4]; 4]; 2], [[[0.0f32; 4]; 4]; 2]);
        ask!(0);
        ask!(1);
        let mut step = 0usize;
        while step < STEPS {
            let stage = step % STAGES;
            if step + 2 < STEPS {
                ask!(step + 2);
                unsafe { cp_async_wait_group(2) };
            } else if step + 1 < STEPS {
                unsafe { cp_async_wait_group(1) };
            } else {
                unsafe { cp_async_wait_all() };
            }
            thread::sync_threads();
            let mut of_rows = [0u32; 2];
            each!(I in [0 1] {
                let row = top + I * 16 + if t % 2 == 1 { g + 8 } else { g };
                of_rows[I] = unsafe { X_SCALES[stage * ROWS + row] } as u32;
            });
            let (of_1, of_3) = unsafe { (W_SCALES[stage * 4 + half] as u32, W_SCALES[stage * 4 + 2 + half] as u32) };
            each!(K in [0 1] {
                let scale = |both: u32| both >> (K * 8) & 0xFF;
                let mut of_x = [[0u32; 4]; 2];
                each!(I in [0 1] {
                    let row = top + I * 16 + lane % 16;
                    let at = (stage * ROWS + row) * 4 + ((K * 2 + lane / 16) ^ row % 4);
                    of_x[I] = unsafe { ldmatrix_x4(&raw const ROOM[at] as *const u32) };
                });
                each!(J in [0 1] {
                    let row = half * 32 + J * 16 + lane / 16 * 8 + lane % 8;
                    let at = W + (stage * COLUMNS + row) * 4 + ((K * 2 + lane / 8 % 2) ^ row % 4);
                    let its_1 = unsafe { ldmatrix_x4(&raw const ROOM[at] as *const u32) };
                    let its_3 = unsafe { ldmatrix_x4(&raw const ROOM[at + STAGES * COLUMNS * 4] as *const u32) };
                    each!(I in [0 1] {
                        let of_row = scale(of_rows[I]);
                        each!(L in [0 1] {
                            let (two_1, two_3) = ([its_1[L * 2], its_1[L * 2 + 1]], [its_3[L * 2], its_3[L * 2 + 1]]);
                            unsafe {
                                gate[I][J * 2 + L] = mma_codes(gate[I][J * 2 + L], of_x[I], two_1, of_row, scale(of_1));
                                up[I][J * 2 + L] = mma_codes(up[I][J * 2 + L], of_x[I], two_3, of_row, scale(of_3));
                            }
                        });
                    });
                });
            });
            thread::sync_threads();
            step += 1;
        }

        // A group of four lanes has 32 results of a row.
        let results = unsafe { &raw mut ROOM[0] as *mut u16 };
        each!(H in [0 1 2 3] {
            let row = top + H * 8 + g;
            let (gate, up) = (&gate[H / 2], &up[H / 2]);
            let mut values = [[0.0f32; 2]; 4];
            let mut most = 0.0f32;
            each!(J in [0 1 2 3] {
                each!(E in [0 1] { values[J][E] = gated_unit(gate[J][H % 2 * 2 + E], up[J][H % 2 * 2 + E]); });
                most = most.max(values[J][0].abs().max(values[J][1].abs()));
            });
            each!(FAR in [1 2] { most = most.max(warp::shuffle_xor_f32_sync(u32::MAX, most, FAR as u32)); });
            let scale = scale_for(most);
            let by = inverse(scale);
            each!(J in [0 1 2 3] {
                let two = code(values[J][0] * by) | code(values[J][1] * by) << 8;
                unsafe { *results.add(row * (COLUMNS / 2) + half * 16 + J * 4 + t) = two as u16 };
            });
            if t == 0 && row < rows {
                put!(scales, ((first_row + row) * n + first_column) / 32 + half, scale as u8);
            }
        });
        thread::sync_threads();
        let mut at = thread;
        while at < ROWS * 4 {
            let row = at / 4;
            if row < rows {
                let to = ((first_row + row) * n + first_column) / 16 + at % 4;
                assert!(to < codes.len());
                store_16(unsafe { codes.get_unchecked_mut(to) }, unsafe { *(results as *const u128).add(at) }, first);
            }
            at += 256;
        }
    }

    /// `rt_shared_swiglu_clamp_bf16_kernel` (:981): the gated unit for `count` pairs of numbers.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        gate.len() == count, up.len() == count, y.len() == count, count <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(gate, up, y), disjoint_writes(y))]
    pub fn gate_all(gate: &[f32], up: &[f32], y: &mut [u16], count: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < count as usize {
            y[at] = convert::f32_to_bf16_rne(gated_unit!(gate[at], up[at]));
        }
    }

    /// `rt_moe_canonical_combine_kernel` (:998): adds up the results of a row's experts, the least expert first, on top
    /// of those of the shared expert, if there are any. `pairs_of` has the six pairs of each row, or -1.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        pairs.len() == 1280 * count, pairs_of.len() == 6 * m, y.len() == 1280 * m, 5 <= grid.x, m <= grid.y,
    ))]
    pub fn add_experts(
        pairs: &[u128], pairs_of: &[u32], shared: &[u128], mut y: DisjointSlice<u128, Grid>, m: u32, count: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y() as usize;
        let column = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= m as usize || column >= 1280 {
            return;
        }
        let to = row * 1280 + column;
        let mut sum = if to < shared.len() { words(shared[to]) } else { [0; 4] };
        each!(K in [0 1 2 3 4 5] {
            let pair = pairs_of[row * 6 + K];
            if pair < count {
                let its = words(pairs[pair as usize * 1280 + column]);
                each!(E in [0 1 2 3] { sum[E] = (f32::from_bits(sum[E]) + f32::from_bits(its[E])).to_bits(); });
            }
        });
        put!(y, to, whole(sum));
    }

    /// Direct-MR `Sent::Placed` variant of `add_experts`: sums each row's 6 routed experts onto
    /// `shared` in exact canonical 0-ULP order AND stores FP32 results straight into the ring's
    /// RDMA TX slab (`st.global.cg.v4.b32`), ringing the RDMA doorbell from the last CTA via
    /// `wire::Out::done` — eliminating 40 `stage_floats` launches + 40 full-hidden HBM round-trips
    /// per decode step!
    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        pairs.len() == 1280 * count, pairs_of.len() == 6 * m, 5 <= grid.x, m <= grid.y,
    ))]
    pub fn add_experts_direct(
        pairs: &[u128],
        pairs_of: &[u32],
        shared: &[u128],
        m: u32,
        count: u32,
        control: &[Control],
        state: &[State],
        waves: &[Waves],
        slab: &[Word<u8>],
        op_code: u32,
        flags: u32,
    ) {
        let _ = launch;
        let out = Out::new(control, state, waves, slab, 0, op_code, flags, true);
        out.wait();
        wait_for_kernel(true);
        let row = thread::blockIdx_y() as usize;
        let column = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row < m as usize && column < 1280 && !state.is_empty() && state[0].failed.get() == 0 {
            let to = row * 1280 + column;
            let mut sum = if to < shared.len() { words(shared[to]) } else { [0; 4] };
            each!(K in [0 1 2 3 4 5] {
                let pair = pairs_of[row * 6 + K];
                if pair < count {
                    let its = words(pairs[pair as usize * 1280 + column]);
                    each!(E in [0 1 2 3] {
                        sum[E] = (f32::from_bits(sum[E]) + f32::from_bits(its[E])).to_bits();
                    });
                }
            });
            let slot = state[0].slot_of(state[0].seq.get().wrapping_add(1));
            let send = Slab(slab).at(state[0].send[slot].get()).cast::<Quad>();
            send.store(to, Quad(sum[0], sum[1], sum[2], sum[3]));
        }
        out.done(0, m as usize, HIDDEN, thread::threadIdx_x() as usize);
    }
}
