//! The experts, one task or tile at a time, as ds41-fast's src/runtime/13_moe_decode.cuh and 15_moe_exact_shared.cuh
//! run them where the decoders of `experts` and `burst` don't. The lines below are of these files. An expert has two
//! layers `w1` and `w3`, whose product under the gate becomes e4m3 codes, and a layer `w2` that multiplies these. The
//! weights are e2m1 with a scale for 32 of them. `starts` says where the rows of each expert begin, and `active` which
//! expert it is. `pairs` has the results of the last layer, `width` for each, which is a multiple of 256.

use crate::each;
use crate::experts::{Packed, Place, array_of, eight, gated, row_scales};
use crate::tools::*;
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::wmma::ldmatrix_x4;
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract,
    programmatic_dependent_launch, ptx_asm, thread, warp,
};
use ds41_common::{Grid, HIDDEN, put};

/// Blocks of 32 inner elements of the first layers. A row of the weights has as many times 16 bytes.
const BLOCKS: usize = HIDDEN / 32;
/// Blocks of 32 inner elements that the last layer has at most where shared memory takes whole rows of codes.
const MOST: usize = 18;

/// Two numbers as eight bytes.
#[inline(always)]
fn both(a: f32, b: f32) -> u64 {
    a.to_bits() as u64 | (b.to_bits() as u64) << 32
}

/// One of five words of scales: the one with block `k`.
#[inline(always)]
fn of_block(scales: [u32; 5], k: usize) -> u32 {
    let mut its = scales[4];
    each!(Q in [0 1 2 3] {
        if k / 4 == Q {
            its = scales[Q];
        }
    });
    its >> (k % 4 * 8) & 0xFF
}

/// One of four words of scales (16 blocks): the one with block `k < 16`.
#[inline(always)]
fn of_block4(scales: [u32; 4], k: usize) -> u32 {
    let mut its = scales[3];
    each!(Q in [0 1 2] {
        if k / 4 == Q {
            its = scales[Q];
        }
    });
    its >> (k % 4 * 8) & 0xFF
}

/// `rt_moe_tc_decode_w1w3_kernel` (13_moe_decode.cuh:431): the first two layers. The blocks take tiles of an expert and
/// 32 outputs from a counter, and run the expert's rows `$rows` at a time. A step takes 512 of the inner elements.
macro_rules! up_tiles {
    ($name:ident, $rows:literal rows $subs:tt, at least $blocks:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $blocks)]
            // Any grid: a block takes tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                x.len() == 2 * x_scale.len(), rows.len() == shares.len(), codes.len() == 32 * scales.len(),
                w1.len() == s1.len(), w3.len() == s3.len(), w1.len() == w3.len(),
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u8], rows: &[u32], shares: &[f32], starts: &[u32], active: &[u32],
                w1: &[&[u128]], s1: &[&[u8]], o1: &[&[u32]], w3: &[&[u128]], s3: &[&[u8]], o3: &[&[u32]],
                mut codes: DisjointSlice<u8>, mut scales: DisjointSlice<u8>, inner: u32, count: &[u32],
                counts: &[DeviceAtomicU32],
            ) {
                const W: usize = $rows * 32;
                static mut ROOM: SharedArray<u128, { $rows * 32 + 1024 }> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u8, { $rows * 16 }> = SharedArray::UNINIT;
                static mut ROWS: SharedArray<u32, $rows> = SharedArray::UNINIT;
                static mut SHARES: SharedArray<f32, $rows> = SharedArray::UNINIT;
                static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let inner = inner as usize;
                let parts = inner / 32;
                let tasks = (count[0] as i32).max(0) as usize * parts;
                if tasks == 0 {
                    return;
                }
                let Place { thread, warp, lane, g, t } = Place::here();
                let (first, last) = (evict_first(), evict_last());
                loop {
                    if thread == 0 {
                        unsafe { TASK[0] = counts[0].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    let task = unsafe { TASK[0] } as usize;
                    if task >= tasks {
                        break;
                    }
                    let part = task % parts;
                    let (from, count) = rows_of(starts, task / parts);
                    let expert = active[task / parts] as usize;
                    let column = part * 32 + warp * 8 + g;
                    let of_1 = Packed::begin(s1[expert], array_of(o1, expert), column);
                    let of_3 = Packed::begin(s3[expert], array_of(o3, expert), column);
                    let (w1, w3) = (w1[expert], w3[expert]);
                    let mut done = 0usize;
                    while done < count {
                        let some = (count - done).min($rows);
                        let policy = if done + $rows >= count { first } else { last };
                        if thread < $rows {
                            let inside = thread < some;
                            let row = if inside { rows[from + done + thread] } else { 0 };
                            let share = if inside { shares[from + done + thread] } else { 0.0 };
                            unsafe {
                                ROWS[thread] = row;
                                SHARES[thread] = share;
                            }
                        }
                        // Rows past the end count as zeros.
                        let mut at = some * 32 + thread;
                        while at < $rows * 32 {
                            unsafe { ROOM[at] = 0 };
                            at += 128;
                        }
                        let mut at = some * 16 + thread;
                        while at < $rows * 16 {
                            unsafe { X_SCALES[at] = 127 };
                            at += 128;
                        }
                        thread::sync_threads();

                        let (mut gate, mut up) = ([[0.0f32; 4]; $rows / 16], [[0.0f32; 4]; $rows / 16]);
                        let mut step = 0usize;
                        while step < BLOCKS / 16 {
                            let mut at = thread;
                            while at < some * 32 {
                                let (row, k) = (at / 32, at % 32);
                                let of_x = unsafe { ROWS[row] } as usize;
                                let its = x[of_x * (2 * BLOCKS) + step * 32 + k];
                                unsafe { ROOM[row * 32 + (k ^ row % 8)] = its };
                                at += 128;
                            }
                            let mut at = thread;
                            while at < some * 16 {
                                let of_x = unsafe { ROWS[at / 16] } as usize;
                                let its = x_scale[of_x * BLOCKS + step * 16 + at % 16];
                                unsafe { X_SCALES[at] = its };
                                at += 128;
                            }
                            // Half a warp loads 256 bytes of a row at once.
                            each!(R in [0 1 2 3] {
                                let row = warp * 8 + R * 2 + lane / 16;
                                let k = lane % 16;
                                let of_w = (part * 32 + row) * BLOCKS + step * 16 + k;
                                let (its_1, its_3) = (load_16(&w1[of_w], policy), load_16(&w3[of_w], policy));
                                let to = W + row * 16 + (k ^ row % 8);
                                unsafe {
                                    ROOM[to] = whole(its_1);
                                    ROOM[to + 512] = whole(its_3);
                                }
                            });
                            let (four_1, four_3) = (of_1.read(step * 16 + t * 4), of_3.read(step * 16 + t * 4));
                            thread::sync_threads();

                            let (mut its_1, mut its_3) = ([0u32; 4], [0u32; 4]);
                            each!(Q in [0 1 2 3] { its_1[Q] = warp::shuffle(four_1, (g * 4 + Q) as u32); });
                            each!(Q in [0 1 2 3] { its_3[Q] = warp::shuffle(four_3, (g * 4 + Q) as u32); });
                            each!(K in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] {
                                let at = W + (warp * 8 + g) * 16 + (K ^ g);
                                let (two_1, two_3) = unsafe {
                                    let (one, three) = (&raw const ROOM[at], &raw const ROOM[at + 512]);
                                    (eight(one as *const u32, t), eight(three as *const u32, t))
                                };
                                let scale_1 = its_1[K / 4] >> (K % 4 * 8) & 0xFF;
                                let scale_3 = its_3[K / 4] >> (K % 4 * 8) & 0xFF;
                                each!(S in $subs {
                                    let row = S * 16 + lane % 16;
                                    let at = row * 32 + ((K * 2 + lane / 16) ^ row % 8);
                                    let row = S * 16 + if t % 2 == 1 { g + 8 } else { g };
                                    unsafe {
                                        let of_x = X_SCALES[row * 16 + K] as u32;
                                        let its = ldmatrix_x4(&raw const ROOM[at] as *const u32);
                                        gate[S] = mma_mixed(gate[S], its, two_1, [of_x, scale_1], 0);
                                        up[S] = mma_mixed(up[S], its, two_3, [of_x, scale_3], 0);
                                    }
                                });
                            });
                            thread::sync_threads();
                            step += 1;
                        }

                        let results = unsafe { &raw mut ROOM[0] as *mut f32 };
                        each!(H in [0 1 2 3] {
                            let row = H * 8 + g;
                            if H * 8 < $rows && row < some {
                                let (gate, up) = (gate[H / 2], up[H / 2]);
                                let to = row * 32 + warp * 8 + t * 2;
                                unsafe {
                                    let share = SHARES[row];
                                    *results.add(to) = gated(gate[H % 2 * 2], up[H % 2 * 2], share);
                                    *results.add(to + 1) = gated(gate[H % 2 * 2 + 1], up[H % 2 * 2 + 1], share);
                                }
                            }
                        });
                        thread::sync_threads();
                        let mut row = warp;
                        while row < some {
                            let value = unsafe { *results.add(row * 32 + lane) };
                            let to = (from + done + row) * inner + part * 32;
                            write_codes(&mut codes, &mut scales, to, lane, value);
                            row += 4;
                        }
                        done += $rows;
                        if done < count {
                            thread::sync_threads();
                        }
                    }
                    thread::sync_threads();
                }
            }
        }
    };
}
up_tiles!(up_tiles_16, 16 rows [0], at least 4);
up_tiles!(up_tiles_32, 32 rows [0 1], at least 3);

/// `rt_moe_tc_decode_w2_fast576_kernel` (13_moe_decode.cuh:977): the last layer for codes of 576 columns. The blocks
/// take tiles of an expert and 128 outputs from a counter, 32 of the outputs at a time.
macro_rules! down_tiles {
    ($name:ident, $rows:literal rows $subs:tt, at least $blocks:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $blocks)]
            // Any grid: a block takes tasks until there are none.
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                codes.len() == 2 * scales.len(), w.len() == s.len(),
            ))]
            pub fn $name(
                codes: &[u128], scales: &[u8], starts: &[u32], active: &[u32], count: &[u32], w: &[&[u128]],
                s: &[&[u8]], o: &[&[u32]], mut pairs: DisjointSlice<u128>, width: u32,
                counts: &[DeviceAtomicU32],
            ) {
                const ROW: usize = 2 * MOST;
                static mut CODES: SharedArray<u128, { $rows * 40 }> = SharedArray::UNINIT;
                static mut SCALES: SharedArray<u8, { $rows * 20 }> = SharedArray::UNINIT;
                static mut W: SharedArray<u128, { 32 * 19 }> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u32, 640> = SharedArray::UNINIT;
                static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let width = width as usize;
                let parts = width / 128;
                let tasks = (count[0] as i32).max(0) as usize * parts;
                if tasks == 0 {
                    return;
                }
                let Place { thread, warp, lane, g, t } = Place::here();
                let (first, last) = (evict_first(), evict_last());
                loop {
                    if thread == 0 {
                        unsafe { TASK[0] = counts[0].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    let task = unsafe { TASK[0] } as usize;
                    if task >= tasks {
                        break;
                    }
                    let first_column = task % parts * 128;
                    let (from, count) = rows_of(starts, task / parts);
                    let expert = active[task / parts] as usize;
                    let w = w[expert];
                    let its = row_scales::<MOST>(s[expert], array_of(o, expert), false, first_column + thread);
                    each!(Q in [0 1 2 3 4] {
                        unsafe { W_SCALES[thread * 5 + Q] = its[Q] };
                    });
                    let mut done = 0usize;
                    while done < count {
                        let some = (count - done).min($rows);
                        let policy = if done + $rows >= count { first } else { last };
                        let mut at = thread;
                        while at < some * ROW {
                            let (row, k) = (at / ROW, at % ROW);
                            unsafe { CODES[row * 40 + (k ^ row % 8)] = codes[(from + done + row) * ROW + k] };
                            at += 128;
                        }
                        let mut at = some * 40 + thread;
                        while at < $rows * 40 {
                            unsafe { CODES[at] = 0 };
                            at += 128;
                        }
                        let mut at = thread;
                        while at < $rows * MOST {
                            let (row, k) = (at / MOST, at % MOST);
                            let its = if row < some { scales[(from + done + row) * MOST + k] } else { 127 };
                            unsafe { SCALES[row * 20 + k] = its };
                            at += 128;
                        }
                        let mut part = 0usize;
                        while part < 4 {
                            let of_w = (first_column + part * 32) * MOST + thread;
                            let mut held = [[0u32; 4]; 5];
                            each!(I in [0 1 2 3 4] {
                                if I < 4 || thread < 64 {
                                    held[I] = load_16(&w[of_w + I * 128], policy);
                                }
                            });
                            if part > 0 {
                                thread::sync_threads();
                            }
                            each!(I in [0 1 2 3 4] {
                                let at = I * 128 + thread;
                                if I < 4 || thread < 64 {
                                    unsafe { W[at / MOST * 19 + at % MOST] = whole(held[I]) };
                                }
                            });
                            thread::sync_threads();

                            let mut sums = [[0.0f32; 4]; $rows / 16];
                            let mut of_w = [0u32; 5];
                            let row = warp * 8 + g;
                            each!(Q in [0 1 2 3 4] {
                                of_w[Q] = unsafe { W_SCALES[(part * 32 + row) * 5 + Q] };
                            });
                            let mut two = 0usize;
                            while two < MOST {
                                each!(J in [0 1] {
                                    let k = two + J;
                                    let its = unsafe { eight(&raw const W[row * 19 + k] as *const u32, t) };
                                    let scale = of_block(of_w, k);
                                    each!(S in $subs {
                                        let row = S * 16 + lane % 16;
                                        let at = row * 40 + ((k * 2 + lane / 16) ^ row % 8);
                                        let row = S * 16 + if t % 2 == 1 { g + 8 } else { g };
                                        unsafe {
                                            let x = ldmatrix_x4(&raw const CODES[at] as *const u32);
                                            let of_x = SCALES[row * 20 + k] as u32;
                                            sums[S] = mma_mixed(sums[S], x, its, [of_x, scale], 0);
                                        }
                                    });
                                });
                                two += 2;
                            }

                            // The results take the place of the weights, so that eight threads write a row's 128 bytes.
                            let results = unsafe { &raw mut W[0] };
                            each!(S in $subs {
                                if some > S * 16 {
                                    thread::sync_threads();
                                    let to = g * 32 + warp * 8 + t * 2;
                                    unsafe {
                                        let results = results as *mut f32;
                                        *results.add(to) = sums[S][0];
                                        *results.add(to + 1) = sums[S][1];
                                        *results.add(to + 256) = sums[S][2];
                                        *results.add(to + 257) = sums[S][3];
                                    }
                                    thread::sync_threads();
                                    let row = S * 16 + thread / 8;
                                    if row < some {
                                        let to = (from + done + row) * (width / 4) + (first_column + part * 32) / 4;
                                        put!(pairs, to + thread % 8, *results.add(thread));
                                    }
                                }
                            });
                            part += 1;
                        }
                        done += $rows;
                        if done < count {
                            thread::sync_threads();
                        }
                    }
                    thread::sync_threads();
                }
            }
        }
    };
}
down_tiles!(down_tiles_16, 16 rows [0], at least 4);
down_tiles!(down_tiles_32, 32 rows [0 1], at least 3);

/// Specialized persistent work-stealing W2 decode kernel for TP2 (`INNER = 1152` = 36 blocks of 32),
/// keeping all 1152 FP8 activations resident in 28.3 KiB SMEM across all 4 output parts (128 columns)
/// at 3 CTAs/SM, streaming W in exact 16-block (4 x 128 coalesced) chunks with vectorized u128 stores.
#[cuda_module]
pub mod down_tiles_16_1152 {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 3)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        codes.len() == 2 * scales.len(), w.len() == s.len(),
    ))]
    pub fn down_tiles_16_1152(
        codes: &[u128], scales: &[u8], starts: &[u32], active: &[u32], count: &[u32], w: &[&[u128]],
        s: &[&[u8]], o: &[&[u32]], mut pairs: DisjointSlice<u128>, width: u32,
        counts: &[DeviceAtomicU32],
    ) {
        const BLOCKS_TP2: usize = 36;
        const ROW_TP2: usize = 2 * BLOCKS_TP2;
        static mut CODES: SharedArray<u128, { 16 * ROW_TP2 }> = SharedArray::UNINIT;
        static mut SCALES: SharedArray<u8, { 16 * 40 }> = SharedArray::UNINIT;
        static mut W: SharedArray<u128, { 32 * 17 }> = SharedArray::UNINIT;
        static mut W_SCALES: SharedArray<u32, { 32 * 4 }> = SharedArray::UNINIT;
        static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let width = width as usize;
        let parts = width / 128;
        let tasks = (count[0] as i32).max(0) as usize * parts;
        if tasks == 0 {
            return;
        }
        let Place { thread, warp, lane, g, t } = Place::here();
        let (first, last) = (evict_first(), evict_last());
        loop {
            if thread == 0 {
                unsafe { TASK[0] = counts[0].fetch_add(1, Relaxed) };
            }
            thread::sync_threads();
            let task = unsafe { TASK[0] } as usize;
            if task >= tasks {
                break;
            }
            let first_column = task % parts * 128;
            let (from, count) = rows_of(starts, task / parts);
            let expert = active[task / parts] as usize;
            let (w_exp, s_exp, o_exp) = (w[expert], s[expert], array_of(o, expert));
            let mut done = 0usize;
            while done < count {
                let some = (count - done).min(16);
                let policy = if done + 16 >= count { first } else { last };
                let mut at = thread;
                while at < some * ROW_TP2 {
                    let (row, k) = (at / ROW_TP2, at % ROW_TP2);
                    unsafe { CODES[row * ROW_TP2 + (k ^ row % 8)] = codes[(from + done + row) * ROW_TP2 + k] };
                    at += 128;
                }
                let mut at = some * ROW_TP2 + thread;
                while at < 16 * ROW_TP2 {
                    unsafe { CODES[at] = 0 };
                    at += 128;
                }
                let mut at = thread;
                while at < 16 * BLOCKS_TP2 {
                    let (row, k) = (at / BLOCKS_TP2, at % BLOCKS_TP2);
                    let its = if row < some { scales[(from + done + row) * BLOCKS_TP2 + k] } else { 127 };
                    unsafe { SCALES[row * 40 + k] = its };
                    at += 128;
                }
                thread::sync_threads();

                let mut part = 0usize;
                while part < 4 {
                    let base_col = first_column + part * 32;
                    let mut sums = [0.0f32; 4];
                    let mut k0 = 0usize;
                    while k0 < BLOCKS_TP2 {
                        let k_len = (BLOCKS_TP2 - k0).min(16);
                        let mut held = [[0u32; 4]; 4];
                        each!(I in [0 1 2 3] {
                            let idx = I * 128 + thread;
                            let (r, ki) = (idx / 16, idx % 16);
                            if ki < k_len {
                                held[I] = load_16(&w_exp[(base_col + r) * BLOCKS_TP2 + k0 + ki], policy);
                            }
                        });
                        let (sr, sq) = (thread / 4, thread % 4);
                        let sk = k0 + sq * 4;
                        let sc = if sk < BLOCKS_TP2 {
                            four_scales(s_exp, o_exp, base_col + sr, sk, BLOCKS_TP2)
                        } else {
                            0x7F7F_7F7F
                        };
                        unsafe { W_SCALES[sr * 4 + sq] = sc };
                        each!(I in [0 1 2 3] {
                            let idx = I * 128 + thread;
                            let (r, ki) = (idx / 16, idx % 16);
                            if ki < k_len {
                                unsafe { W[r * 17 + ki] = whole(held[I]) };
                            }
                        });
                        thread::sync_threads();

                        let row = warp * 8 + g;
                        let mut of_w = [0u32; 4];
                        each!(Q in [0 1 2 3] {
                            of_w[Q] = unsafe { W_SCALES[row * 4 + Q] };
                        });
                        let mut ki = 0usize;
                        while ki < k_len {
                            let k = k0 + ki;
                            let its = unsafe { eight(&raw const W[row * 17 + ki] as *const u32, t) };
                            let scale = of_block4(of_w, ki);
                            let r = lane % 16;
                            let at = r * ROW_TP2 + ((k * 2 + lane / 16) ^ r % 8);
                            let r_sc = if t % 2 == 1 { g + 8 } else { g };
                            unsafe {
                                let x = ldmatrix_x4(&raw const CODES[at] as *const u32);
                                let of_x = SCALES[r_sc * 40 + k] as u32;
                                sums = mma_mixed(sums, x, its, [of_x, scale], 0);
                            }
                            ki += 1;
                        }
                        thread::sync_threads();
                        k0 += 16;
                    }

                    let results = unsafe { &raw mut W[0] };
                    let to = g * 32 + warp * 8 + t * 2;
                    unsafe {
                        let results = results as *mut f32;
                        *results.add(to) = sums[0];
                        *results.add(to + 1) = sums[1];
                        *results.add(to + 256) = sums[2];
                        *results.add(to + 257) = sums[3];
                    }
                    thread::sync_threads();
                    let row = thread / 8;
                    if row < some {
                        let to = (from + done + row) * (width / 4) + base_col / 4;
                        put!(pairs, to + thread % 8, *results.add(thread));
                    }
                    thread::sync_threads();
                    part += 1;
                }
                done += 16;
            }
            thread::sync_threads();
        }
    }
}

/// Masked `COLD_BESIDE` variant of `up_tiles_16`: executes ONLY hot experts (`run_cold == 0`)
/// while CPU NVMe loads cold experts, then ONLY cold experts (`run_cold == 1`) after
/// `doorbell_wait_done`, exiting immediately (`< 0.5 us`) on all-hit layers when `run_cold == 1`.
#[cuda_module]
pub mod up_tiles_16_masked {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 3)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        x.len() == 2 * x_scale.len(), rows.len() == shares.len(), codes.len() == 32 * scales.len(),
        w1.len() == s1.len(), w3.len() == s3.len(), w1.len() == w3.len(), cold_state.len() >= 16,
    ))]
    pub fn up_tiles_16_masked(
        x: &[u128], x_scale: &[u8], rows: &[u32], shares: &[f32], starts: &[u32], active: &[u32],
        w1: &[&[u128]], s1: &[&[u8]], o1: &[&[u32]], w3: &[&[u128]], s3: &[&[u8]], o3: &[&[u32]],
        mut codes: DisjointSlice<u8>, mut scales: DisjointSlice<u8>, inner: u32, count: &[u32],
        counts: &[DeviceAtomicU32], cold_state: &[u32], run_cold: u32,
    ) {
        const W: usize = 16 * 32;
        static mut ROOM: SharedArray<u128, { 16 * 32 + 1024 }> = SharedArray::UNINIT;
        static mut X_SCALES: SharedArray<u8, { 16 * 16 }> = SharedArray::UNINIT;
        static mut ROWS: SharedArray<u32, 16> = SharedArray::UNINIT;
        static mut SHARES: SharedArray<f32, 16> = SharedArray::UNINIT;
        static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
        let _ = launch;
        if run_cold != 0 && cold_state[12] == 0 {
            return;
        }
        let inner = inner as usize;
        let parts = inner / 32;
        let tasks = (count[0] as i32).max(0) as usize * parts;
        if tasks == 0 {
            return;
        }
        let Place { thread, warp, lane, g, t } = Place::here();
        let (first, last) = (evict_first(), evict_last());
        loop {
            if thread == 0 {
                unsafe { TASK[0] = counts[0].fetch_add(1, Relaxed) };
            }
            thread::sync_threads();
            let task = unsafe { TASK[0] } as usize;
            if task >= tasks {
                break;
            }
            let part = task % parts;
            let (from, count) = rows_of(starts, task / parts);
            let expert = active[task / parts] as usize;
            let is_cold = (cold_state[expert >> 5] >> (expert & 31)) & 1;
            if is_cold != run_cold {
                thread::sync_threads();
                continue;
            }
            let column = part * 32 + warp * 8 + g;
            let of_1 = Packed::begin(s1[expert], array_of(o1, expert), column);
            let of_3 = Packed::begin(s3[expert], array_of(o3, expert), column);
            let (w1, w3) = (w1[expert], w3[expert]);
            let mut done = 0usize;
            while done < count {
                let some = (count - done).min(16);
                let policy = if done + 16 >= count { first } else { last };
                if thread < 16 {
                    let inside = thread < some;
                    let row = if inside { rows[from + done + thread] } else { 0 };
                    let share = if inside { shares[from + done + thread] } else { 0.0 };
                    unsafe {
                        ROWS[thread] = row;
                        SHARES[thread] = share;
                    }
                }
                let mut at = some * 32 + thread;
                while at < 16 * 32 {
                    unsafe { ROOM[at] = 0 };
                    at += 128;
                }
                let mut at = some * 16 + thread;
                while at < 16 * 16 {
                    unsafe { X_SCALES[at] = 127 };
                    at += 128;
                }
                thread::sync_threads();

                let (mut gate, mut up) = ([[0.0f32; 4]; 1], [[0.0f32; 4]; 1]);
                let mut step = 0usize;
                while step < BLOCKS / 16 {
                    let mut at = thread;
                    while at < some * 32 {
                        let (row, k) = (at / 32, at % 32);
                        let of_x = unsafe { ROWS[row] } as usize;
                        let its = x[of_x * (2 * BLOCKS) + step * 32 + k];
                        unsafe { ROOM[row * 32 + (k ^ row % 8)] = its };
                        at += 128;
                    }
                    let mut at = thread;
                    while at < some * 16 {
                        let of_x = unsafe { ROWS[at / 16] } as usize;
                        let its = x_scale[of_x * BLOCKS + step * 16 + at % 16];
                        unsafe { X_SCALES[at] = its };
                        at += 128;
                    }
                    each!(R in [0 1 2 3] {
                        let row = warp * 8 + R * 2 + lane / 16;
                        let k = lane % 16;
                        let of_w = (part * 32 + row) * BLOCKS + step * 16 + k;
                        let (its_1, its_3) = (load_16(&w1[of_w], policy), load_16(&w3[of_w], policy));
                        let to = W + row * 16 + (k ^ row % 8);
                        unsafe {
                            ROOM[to] = whole(its_1);
                            ROOM[to + 512] = whole(its_3);
                        }
                    });
                    let (four_1, four_3) = (of_1.read(step * 16 + t * 4), of_3.read(step * 16 + t * 4));
                    thread::sync_threads();

                    let (mut its_1, mut its_3) = ([0u32; 4], [0u32; 4]);
                    each!(Q in [0 1 2 3] { its_1[Q] = warp::shuffle(four_1, (g * 4 + Q) as u32); });
                    each!(Q in [0 1 2 3] { its_3[Q] = warp::shuffle(four_3, (g * 4 + Q) as u32); });
                    each!(K in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] {
                        let at = W + (warp * 8 + g) * 16 + (K ^ g);
                        let (two_1, two_3) = unsafe {
                            let (one, three) = (&raw const ROOM[at], &raw const ROOM[at + 512]);
                            (eight(one as *const u32, t), eight(three as *const u32, t))
                        };
                        let scale_1 = its_1[K / 4] >> (K % 4 * 8) & 0xFF;
                        let scale_3 = its_3[K / 4] >> (K % 4 * 8) & 0xFF;
                        let row = lane % 16;
                        let at = row * 32 + ((K * 2 + lane / 16) ^ row % 8);
                        let row = if t % 2 == 1 { g + 8 } else { g };
                        unsafe {
                            let of_x = X_SCALES[row * 16 + K] as u32;
                            let its = ldmatrix_x4(&raw const ROOM[at] as *const u32);
                            gate[0] = mma_mixed(gate[0], its, two_1, [of_x, scale_1], 0);
                            up[0] = mma_mixed(up[0], its, two_3, [of_x, scale_3], 0);
                        }
                    });
                    thread::sync_threads();
                    step += 1;
                }

                let results = unsafe { &raw mut ROOM[0] as *mut f32 };
                each!(H in [0 1] {
                    let row = H * 8 + g;
                    if row < some {
                        let to = row * 32 + warp * 8 + t * 2;
                        unsafe {
                            let share = SHARES[row];
                            *results.add(to) = gated(gate[0][H * 2], up[0][H * 2], share);
                            *results.add(to + 1) = gated(gate[0][H * 2 + 1], up[0][H * 2 + 1], share);
                        }
                    }
                });
                thread::sync_threads();
                let mut row = warp;
                while row < some {
                    let value = unsafe { *results.add(row * 32 + lane) };
                    let to = (from + done + row) * inner + part * 32;
                    write_codes(&mut codes, &mut scales, to, lane, value);
                    row += 4;
                }
                thread::sync_threads();
                done += 16;
            }
        }
    }
}

/// Software-pipelined PDL + dense `some_of` variant of `down_tiles_16_1152` (TP2 `inner = 1152`):
/// executes ONLY the dense `some_of[0..count[0]]` subset (hot experts while CPU NVMe loads cold,
/// then cold experts after `doorbell_wait_done`), overlaps `k0 + 16` `load_16_past_l1` global
/// DRAM fetches with Tensor Core MMAs across `k0 = 0, 16, 32`, and chains PDL (`wait_for_kernel` /
/// `start_next_kernel`) directly between W1+W3 (`first_*_early`) and `add_experts_direct`.
#[cuda_module]
pub mod down_tiles_16_1152_masked {
    use super::*;

    #[programmatic_dependent_launch]
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 3)]
    // Any grid: a block takes tasks until there are none.
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        codes.len() == 2 * scales.len(), w.len() == s.len(),
    ))]
    pub fn down_tiles_16_1152_masked(
        codes: &[u128], scales: &[u8], starts: &[u32], active: &[u32], count: &[u32], w: &[&[u128]],
        s: &[&[u8]], o: &[&[u32]], mut pairs: DisjointSlice<u128>, width: u32,
        counts: &[DeviceAtomicU32], some_of: &[u32],
    ) {
        const BLOCKS_TP2: usize = 36;
        const ROW_TP2: usize = 2 * BLOCKS_TP2;
        static mut CODES: SharedArray<u128, { 16 * ROW_TP2 }> = SharedArray::UNINIT;
        static mut SCALES: SharedArray<u8, { 16 * 40 }> = SharedArray::UNINIT;
        static mut W: SharedArray<u128, { 32 * 17 }> = SharedArray::UNINIT;
        static mut W_SCALES: SharedArray<u32, { 32 * 4 }> = SharedArray::UNINIT;
        static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
        let _ = launch;
        wait_for_kernel(true);
        let experts = count[0] as i32;
        if experts <= 0 {
            start_next_kernel(true);
            return;
        }
        let width = width as usize;
        let parts = width / 128;
        let tasks = experts as usize * parts;
        let Place { thread, warp, lane, g, t } = Place::here();
        let (first, last) = (evict_first(), evict_last());
        let (sr, sq) = (thread / 4, thread % 4);
        let mut task = thread::blockIdx_x() as usize;
        while task < tasks {
            let first_column = task % parts * 128;
            let at = if some_of.len() > 0 { some_of[task / parts] as usize } else { task / parts };
            let (from, row_count) = rows_of(starts, at);
            if row_count > 0 {
                let expert = active[at] as usize;
                let (w_exp, s_exp, o_exp) = (w[expert], s[expert], array_of(o, expert));
                let mut done = 0usize;
                while done < row_count {
                    let some = (row_count - done).min(16);
                    let policy = if done + 16 >= row_count { first } else { last };
                    let mut idx_c = thread;
                    while idx_c < some * ROW_TP2 {
                        let (row, k) = (idx_c / ROW_TP2, idx_c % ROW_TP2);
                        unsafe { CODES[row * ROW_TP2 + (k ^ row % 8)] = codes[(from + done + row) * ROW_TP2 + k] };
                        idx_c += 128;
                    }
                    let mut idx_c = some * ROW_TP2 + thread;
                    while idx_c < 16 * ROW_TP2 {
                        unsafe { CODES[idx_c] = 0 };
                        idx_c += 128;
                    }
                    let mut idx_c = thread;
                    while idx_c < 16 * BLOCKS_TP2 {
                        let (row, k) = (idx_c / BLOCKS_TP2, idx_c % BLOCKS_TP2);
                        let its = if row < some { scales[(from + done + row) * BLOCKS_TP2 + k] } else { 127 };
                        unsafe { SCALES[row * 40 + k] = its };
                        idx_c += 128;
                    }
                    thread::sync_threads();

                    let mut part = 0usize;
                    while part < 4 {
                        let base_col = first_column + part * 32;
                        let mut sums = [0.0f32; 4];
                        // Prefetch k0 = 0 weights + scales into registers before the pipelined K loop.
                        let mut held = [[0u32; 4]; 4];
                        each!(I in [0 1 2 3] {
                            let idx = I * 128 + thread;
                            let (r, ki) = (idx / 16, idx % 16);
                            held[I] = load_16_past_l1(&w_exp[(base_col + r) * BLOCKS_TP2 + ki], policy);
                        });
                        let mut held_sc = four_scales(s_exp, o_exp, base_col + sr, sq * 4, BLOCKS_TP2);
                        let mut k0 = 0usize;
                        while k0 < BLOCKS_TP2 {
                            let k_len = (BLOCKS_TP2 - k0).min(16);
                            each!(I in [0 1 2 3] {
                                let idx = I * 128 + thread;
                                let (r, ki) = (idx / 16, idx % 16);
                                if ki < k_len {
                                    unsafe { W[r * 17 + ki] = whole(held[I]) };
                                }
                            });
                            unsafe { W_SCALES[sr * 4 + sq] = held_sc };
                            thread::sync_threads();

                            // Software-pipeline k0 + 16 global loads into registers while Tensor Cores run k0!
                            let k0_next = k0 + 16;
                            let mut next_w = [[0u32; 4]; 4];
                            let mut next_sc = 0x7F7F_7F7Fu32;
                            if k0_next < BLOCKS_TP2 {
                                let next_len = (BLOCKS_TP2 - k0_next).min(16);
                                each!(I in [0 1 2 3] {
                                    let idx = I * 128 + thread;
                                    let (r, ki) = (idx / 16, idx % 16);
                                    if ki < next_len {
                                        next_w[I] = load_16_past_l1(
                                            &w_exp[(base_col + r) * BLOCKS_TP2 + k0_next + ki],
                                            policy,
                                        );
                                    }
                                });
                                let sk_next = k0_next + sq * 4;
                                if sk_next < BLOCKS_TP2 {
                                    next_sc = four_scales(s_exp, o_exp, base_col + sr, sk_next, BLOCKS_TP2);
                                }
                            }

                            let row = warp * 8 + g;
                            let mut of_w = [0u32; 4];
                            each!(Q in [0 1 2 3] {
                                of_w[Q] = unsafe { W_SCALES[row * 4 + Q] };
                            });
                            let mut ki = 0usize;
                            while ki < k_len {
                                let k = k0 + ki;
                                let its = unsafe { eight(&raw const W[row * 17 + ki] as *const u32, t) };
                                let scale = of_block4(of_w, ki);
                                let r = lane % 16;
                                let at = r * ROW_TP2 + ((k * 2 + lane / 16) ^ r % 8);
                                let r_sc = if t % 2 == 1 { g + 8 } else { g };
                                unsafe {
                                    let x = ldmatrix_x4(&raw const CODES[at] as *const u32);
                                    let of_x = SCALES[r_sc * 40 + k] as u32;
                                    sums = mma_mixed(sums, x, its, [of_x, scale], 0);
                                }
                                ki += 1;
                            }
                            held = next_w;
                            held_sc = next_sc;
                            thread::sync_threads();
                            k0 = k0_next;
                        }

                        let results = unsafe { &raw mut W[0] };
                        let to = g * 32 + warp * 8 + t * 2;
                        unsafe {
                            let results = results as *mut f32;
                            *results.add(to) = sums[0];
                            *results.add(to + 1) = sums[1];
                            *results.add(to + 256) = sums[2];
                            *results.add(to + 257) = sums[3];
                        }
                        thread::sync_threads();
                        let row = thread / 8;
                        if row < some {
                            let to = (from + done + row) * (width / 4) + base_col / 4;
                            put!(pairs, to + thread % 8, *results.add(thread));
                        }
                        thread::sync_threads();
                        part += 1;
                    }
                    done += 16;
                }
            }
            thread::sync_threads();
            if thread == 0 {
                unsafe { TASK[0] = thread::gridDim_x() + counts[0].fetch_add(1, Relaxed) };
            }
            thread::sync_threads();
            task = unsafe { TASK[0] } as usize;
        }
        start_next_kernel(true);
    }
}

/// Generalized persistent work-stealing W2 decode kernel for any TP `inner` multiple of 32
/// (`576`, `768`, `1152`, `2304`), streaming 16-block (512-element) chunks in 17.7 KiB SMEM (4 CTAs/SM)
/// for `$rows = 16` or 26.1 KiB SMEM (3 CTAs/SM) for `$rows = 32`, with vectorized u128 stores.
macro_rules! down_tiles_chunked {
    ($name:ident, $rows:literal rows $subs:tt, at least $blocks:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, $blocks)]
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
                codes.len() == 2 * scales.len(), w.len() == s.len(),
            ))]
            pub fn $name(
                codes: &[u128], scales: &[u8], starts: &[u32], active: &[u32], count: &[u32], w: &[&[u128]],
                s: &[&[u8]], o: &[&[u32]], mut pairs: DisjointSlice<u128>, inner: u32, width: u32,
                counts: &[DeviceAtomicU32],
            ) {
                static mut CODES: SharedArray<u128, { $rows * 32 }> = SharedArray::UNINIT;
                static mut SCALES: SharedArray<u8, { $rows * 16 }> = SharedArray::UNINIT;
                static mut W: SharedArray<u128, { 32 * 17 }> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u32, { 32 * 4 }> = SharedArray::UNINIT;
                static mut TASK: SharedArray<u32, 1> = SharedArray::UNINIT;
                let _ = launch;
                let (blocks, width) = (inner as usize / 32, width as usize);
                let row_u128 = 2 * blocks;
                let parts = width / 128;
                let tasks = (count[0] as i32).max(0) as usize * parts;
                if tasks == 0 {
                    return;
                }
                let Place { thread, warp, lane, g, t } = Place::here();
                let (first, last) = (evict_first(), evict_last());
                loop {
                    if thread == 0 {
                        unsafe { TASK[0] = counts[0].fetch_add(1, Relaxed) };
                    }
                    thread::sync_threads();
                    let task = unsafe { TASK[0] } as usize;
                    if task >= tasks {
                        break;
                    }
                    let first_column = task % parts * 128;
                    let (from, count) = rows_of(starts, task / parts);
                    let expert = active[task / parts] as usize;
                    let (w_exp, s_exp, o_exp) = (w[expert], s[expert], array_of(o, expert));
                    let mut done = 0usize;
                    while done < count {
                        let some = (count - done).min($rows);
                        let policy = if done + $rows >= count { first } else { last };
                        let mut part = 0usize;
                        while part < 4 {
                            let base_col = first_column + part * 32;
                            let mut sums = [[0.0f32; 4]; $rows / 16];
                            let mut k0 = 0usize;
                            while k0 < blocks {
                                let k_len = (blocks - k0).min(16);
                                let mut at = thread;
                                while at < $rows * 32 {
                                    let (row, kk) = (at / 32, at % 32);
                                    let its = if row < some && kk < 2 * k_len {
                                        codes[(from + done + row) * row_u128 + k0 * 2 + kk]
                                    } else {
                                        0
                                    };
                                    unsafe { CODES[row * 32 + (kk ^ row % 8)] = its };
                                    at += 128;
                                }
                                let mut at = thread;
                                while at < $rows * 16 {
                                    let (row, ki) = (at / 16, at % 16);
                                    let its = if row < some && ki < k_len {
                                        scales[(from + done + row) * blocks + k0 + ki]
                                    } else {
                                        127
                                    };
                                    unsafe { SCALES[row * 16 + ki] = its };
                                    at += 128;
                                }
                                let mut held = [[0u32; 4]; 4];
                                each!(I in [0 1 2 3] {
                                    let idx = I * 128 + thread;
                                    let (r, ki) = (idx / 16, idx % 16);
                                    if ki < k_len {
                                        held[I] = load_16(&w_exp[(base_col + r) * blocks + k0 + ki], policy);
                                    }
                                });
                                let (sr, sq) = (thread / 4, thread % 4);
                                let sk = k0 + sq * 4;
                                let sc = if sk < blocks {
                                    four_scales(s_exp, o_exp, base_col + sr, sk, blocks)
                                } else {
                                    0x7F7F_7F7F
                                };
                                unsafe { W_SCALES[sr * 4 + sq] = sc };
                                each!(I in [0 1 2 3] {
                                    let idx = I * 128 + thread;
                                    let (r, ki) = (idx / 16, idx % 16);
                                    if ki < k_len {
                                        unsafe { W[r * 17 + ki] = whole(held[I]) };
                                    }
                                });
                                thread::sync_threads();

                                let row = warp * 8 + g;
                                let mut of_w = [0u32; 4];
                                each!(Q in [0 1 2 3] {
                                    of_w[Q] = unsafe { W_SCALES[row * 4 + Q] };
                                });
                                let mut ki = 0usize;
                                while ki < k_len {
                                    let its = unsafe { eight(&raw const W[row * 17 + ki] as *const u32, t) };
                                    let scale = of_block4(of_w, ki);
                                    each!(S in $subs {
                                        let r = S * 16 + lane % 16;
                                        let at = r * 32 + ((ki * 2 + lane / 16) ^ r % 8);
                                        let r_sc = S * 16 + if t % 2 == 1 { g + 8 } else { g };
                                        unsafe {
                                            let x = ldmatrix_x4(&raw const CODES[at] as *const u32);
                                            let of_x = SCALES[r_sc * 16 + ki] as u32;
                                            sums[S] = mma_mixed(sums[S], x, its, [of_x, scale], 0);
                                        }
                                    });
                                    ki += 1;
                                }
                                thread::sync_threads();
                                k0 += 16;
                            }

                            let results = unsafe { &raw mut W[0] };
                            each!(S in $subs {
                                if some > S * 16 {
                                    let to = g * 32 + warp * 8 + t * 2;
                                    unsafe {
                                        let results = results as *mut f32;
                                        *results.add(to) = sums[S][0];
                                        *results.add(to + 1) = sums[S][1];
                                        *results.add(to + 256) = sums[S][2];
                                        *results.add(to + 257) = sums[S][3];
                                    }
                                    thread::sync_threads();
                                    let row = S * 16 + thread / 8;
                                    if row < some {
                                        let to = (from + done + row) * (width / 4) + base_col / 4;
                                        put!(pairs, to + thread % 8, *results.add(thread));
                                    }
                                    thread::sync_threads();
                                }
                            });
                            part += 1;
                        }
                        done += $rows;
                    }
                    thread::sync_threads();
                }
            }
        }
    };
}
down_tiles_chunked!(down_tiles_16_chunked, 16 rows [0], at least 4);
down_tiles_chunked!(down_tiles_32_chunked, 32 rows [0 1], at least 3);

/// Puts all codes of up to `$rows` rows into shared memory, a row to `$stride` times 16 bytes, and their scales. With
/// `mixed` the parts of a row change places from row to row, so that the lanes of a warp read from different banks.
macro_rules! whole_rows {
    ($way:ident, $room:ident, $scales_room:ident, $rows:literal by $stride:literal, $codes:ident, $scales:ident,
        $blocks:ident,
     $first:expr, $some:ident, $thread:ident) => {
        let mut at = $thread;
        while at < $some * (2 * $blocks) {
            let (row, k) = (at / (2 * $blocks), at % (2 * $blocks));
            let its = $codes[($first + row) * (2 * $blocks) + k];
            unsafe { $room[row * $stride + whole_rows!(@$way row, k)] = its };
            at += 128;
        }
        let mut at = $some * $stride + $thread;
        while at < $rows * $stride {
            unsafe { $room[at] = 0 };
            at += 128;
        }
        let mut at = $thread;
        while at < $rows * $blocks {
            let (row, k) = (at / $blocks, at % $blocks);
            let its = if row < $some { $scales[($first + row) * $blocks + k] } else { 127 };
            unsafe { $scales_room[row * 20 + k] = its };
            at += 128;
        }
    };
    (@mixed $row:ident, $k:ident) => {
        $k ^ $row % 8
    };
    (@plain $row:ident, $k:ident) => {
        $k
    };
}

#[cuda_module]
pub mod down_some {
    use super::*;

    /// `rt_moe_tc_decode_w2_kernel<1>` (13_moe_decode.cuh:785): the last layer for codes of up to 576 columns, 16 rows
    /// at a time and 64 outputs in two turns. A warp loads the weights of its 8 outputs into shared memory of its own.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 4)]
    // No grid in the contract for the experts: only the launch says how many places have one.
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        codes.len() == 2 * scales.len(), w.len() == s.len(), width <= 64 * grid.x,
    ))]
    pub fn down_some(
        codes: &[u128], scales: &[u8], starts: &[u32], active: &[u32], w: &[&[u128]], s: &[&[u8]], o: &[&[u32]],
        mut pairs: DisjointSlice<u64, Grid>, inner: u32, width: u32,
    ) {
        static mut CODES: SharedArray<u128, 640> = SharedArray::UNINIT;
        static mut SCALES: SharedArray<u8, 320> = SharedArray::UNINIT;
        static mut W: SharedArray<u128, 768> = SharedArray::UNINIT;
        static mut W_SCALES: SharedArray<u32, 160> = SharedArray::UNINIT;
        let _ = launch;
        let (blocks, width) = (inner as usize / 32, width as usize);
        let expert = thread::blockIdx_y() as usize;
        let first_column = thread::blockIdx_x() as usize * 64;
        let (from, count) = rows_of(starts, expert);
        if first_column >= width || count == 0 {
            return;
        }
        let expert = active[expert] as usize;
        let (w, s, o) = (w[expert], s[expert], array_of(o, expert));
        let Place { thread, warp, lane, g, t } = Place::here();
        let (first, last) = (evict_first(), evict_last());
        let mut done = 0usize;
        while done < count {
            let some = (count - done).min(16);
            let policy = if done + 16 >= count { first } else { last };
            whole_rows!(mixed, CODES, SCALES, 16 by 40, codes, scales, blocks, from + done, some, thread);
            thread::sync_threads();
            let mut turn = 0usize;
            while turn < 2 {
                let column = first_column + turn * 32 + warp * 8;
                each!(R in [0 1 2 3] {
                    let row = R * 2 + lane / 16;
                    each!(I in [0 1] {
                        let k = I * 16 + lane % 16;
                        if k < blocks {
                            let its = load_16(&w[(column + row) * blocks + k], policy);
                            unsafe { W[(warp * 8 + row) * 24 + (k ^ row)] = whole(its) };
                        }
                    });
                });
                let four = if t * 4 < blocks { four_scales(s, o, column + g, t * 4, blocks) } else { 0x7F7F_7F7F };
                unsafe { W_SCALES[(warp * 8 + g) * 5 + t] = four };
                if t == 0 {
                    let four = if blocks > 16 { four_scales(s, o, column + g, 16, blocks) } else { 0x7F7F_7F7F };
                    unsafe { W_SCALES[(warp * 8 + g) * 5 + 4] = four };
                }
                warp::sync_mask(u32::MAX);

                let mut sums = [0.0f32; 4];
                let mut k = 0usize;
                while k < blocks {
                    let row = lane % 16;
                    let at = row * 40 + ((k * 2 + lane / 16) ^ row % 8);
                    let of_x = if t % 2 == 1 { g + 8 } else { g };
                    unsafe {
                        let its = eight(&raw const W[(warp * 8 + g) * 24 + (k ^ g)] as *const u32, t);
                        let scale = W_SCALES[(warp * 8 + g) * 5 + k / 4] >> (k % 4 * 8) & 0xFF;
                        let x = ldmatrix_x4(&raw const CODES[at] as *const u32);
                        sums = mma_mixed(sums, x, its, [SCALES[of_x * 20 + k] as u32, scale], 0);
                    }
                    k += 1;
                }
                each!(H in [0 1] {
                    if H * 8 + g < some {
                        let to = (from + done + H * 8 + g) * width + column + t * 2;
                        put!(pairs, to / 2, both(sums[H * 2], sums[H * 2 + 1]));
                    }
                });
                warp::sync_mask(u32::MAX);
                turn += 1;
            }
            done += 16;
            if done < count {
                thread::sync_threads();
            }
        }
    }
}

/// The products of two e4m3 and two e2m1 codes, which f16 holds without rounding.
#[inline(always)]
fn two_products(x: u32, w: u32) -> f32 {
    let (x, w) = (convert::cvt_rn_f16x2_e4m3x2(x as u16), w as u16 & 0xFF);
    let two: u32;
    unsafe {
        ptx_asm!(
            "{ .reg .b8 low, high; .reg .b32 two; mov.b16 {low, high}, %2; cvt.rn.f16x2.e2m1x2 two, low;
                mul.f16x2 %0, %1, two; }",
            out("=r") two, in("r") x, in("h") w, options(register_only)
        );
    }
    let (a, b) = convert::cvt_f32x2_f16x2(two);
    a + b
}

/// Products of 32 pairs of codes, added up: `dev_dot32_e4m3_e2m1_exact` (01_device_primitives.cuh:121).
#[inline(always)]
fn dot(a: [u32; 4], b: [u32; 4], w: [u32; 4]) -> f32 {
    let four = |x: u32, w: u32| two_products(x, w) + two_products(x >> 16, w >> 8);
    let eight = |x: u32, y: u32, w: u32| four(x, w) + four(y, w >> 16);
    (eight(a[0], a[1], w[0]) + eight(a[2], a[3], w[1])) + (eight(b[0], b[1], w[2]) + eight(b[2], b[3], w[3]))
}

/// A sum over the lanes of a warp, in the first of them.
#[inline(always)]
fn over_warp(mut sum: f32) -> f32 {
    each!(FAR in [16 8 4 2 1] { sum += warp::shuffle_down_f32(sum, FAR as u32); });
    sum
}

/// A sum over 16 lanes, in the first of them.
#[inline(always)]
fn over_half(mut sum: f32) -> f32 {
    each!(FAR in [8 4 2 1] { sum += warp::shuffle_down_f32(sum, FAR as u32); });
    sum
}

/// What a lane needs of a row of one of the first layers for one product.
#[derive(Clone, Copy)]
struct Column<'a> {
    w: &'a [u128],
    s: &'a [u8],
    o: &'a [u32],
    row: usize,
}

impl Column<'_> {
    /// Block `k` and its scale.
    #[inline(always)]
    fn get(&self, k: usize, policy: u64) -> ([u32; 4], u32) {
        (load_16(&self.w[self.row * BLOCKS + k], policy), one_scale(self.s, self.o, self.row, k, BLOCKS))
    }
}

#[cuda_module]
pub mod rows_alone {
    use super::*;

    /// `rt_moe_exact1214_w1w3_gemv_kernel` (13_moe_decode.cuh:12): the first two layers without tensor cores. A block
    /// has 32 outputs of an expert, and each warp takes 8 of them one after another, for up to four rows at a time.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 4)]
    // No grid in the contract for the experts: only the launch says how many places have one.
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        x.len() == 2 * x_scale.len(), rows.len() == shares.len(), codes.len() == 32 * scales.len(),
        w1.len() == s1.len(), w3.len() == s3.len(), w1.len() == w3.len(), inner <= 32 * grid.x,
    ))]
    pub fn up_rows(
        x: &[u128], x_scale: &[u8], rows: &[u32], shares: &[f32], starts: &[u32], active: &[u32], w1: &[&[u128]],
        s1: &[&[u8]], o1: &[&[u32]], w3: &[&[u128]], s3: &[&[u8]], o3: &[&[u32]], mut codes: DisjointSlice<u8, Grid>,
        mut scales: DisjointSlice<u8, Grid>, inner: u32,
    ) {
        static mut RESULTS: SharedArray<f32, 128> = SharedArray::UNINIT;
        let _ = launch;
        let inner = inner as usize;
        let expert = thread::blockIdx_y() as usize;
        let first_column = thread::blockIdx_x() as usize * 32;
        let (from, count) = rows_of(starts, expert);
        if first_column >= inner || count == 0 {
            return;
        }
        let expert = active[expert] as usize;
        let (warp, lane) = (thread::threadIdx_x() as usize / 32, thread::threadIdx_x() as usize % 32);
        let (first, last) = (evict_first(), evict_last());
        let of_1 = Column { w: w1[expert], s: s1[expert], o: array_of(o1, expert), row: first_column + warp * 8 };
        let of_3 = Column { w: w3[expert], s: s3[expert], o: array_of(o3, expert), row: first_column + warp * 8 };
        if count == 1 {
            let of_x = rows[from] as usize * BLOCKS;
            let share = shares[from];
            let get = |k: usize| (words(x[(of_x + k) * 2]), words(x[(of_x + k) * 2 + 1]), x_scale[of_x + k] as u32);
            let mut column = 0usize;
            while column < 8 {
                let (of_1, of_3) =
                    (Column { row: of_1.row + column, ..of_1 }, Column { row: of_3.row + column, ..of_3 });
                let (mut gate, mut up) = (0.0f32, 0.0f32);
                let (mut its_1, mut its_3, mut its) = (of_1.get(lane, first), of_3.get(lane, first), get(lane));
                let mut k = lane;
                while k < BLOCKS {
                    // The next blocks are on their way while these are multiplied.
                    let next = k + 32;
                    let (mut next_1, mut next_3, mut next_x) = (([0; 4], 127), ([0; 4], 127), ([0; 4], [0; 4], 127));
                    if next < BLOCKS {
                        (next_1, next_3, next_x) = (of_1.get(next, first), of_3.get(next, first), get(next));
                    }
                    let scale = of_scale(its.2);
                    gate = dot(its.0, its.1, its_1.0).mul_add(of_scale(its_1.1) * scale, gate);
                    up = dot(its.0, its.1, its_3.0).mul_add(of_scale(its_3.1) * scale, up);
                    (its_1, its_3, its) = (next_1, next_3, next_x);
                    k = next;
                }
                let (gate, up) = (over_warp(gate), over_warp(up));
                if lane == 0 {
                    unsafe { RESULTS[warp * 8 + column] = gated(gate, up, share) };
                }
                column += 1;
            }
            thread::sync_threads();
            if warp == 0 {
                write_codes(&mut codes, &mut scales, from * inner + first_column, lane, unsafe { RESULTS[lane] });
            }
            return;
        }

        let mut done = 0usize;
        while done < count {
            let some = (count - done).min(4);
            let policy = if done + 4 >= count { first } else { last };
            let (mut of_x, mut share) = ([0usize; 4], [0.0f32; 4]);
            each!(I in [0 1 2 3] {
                if I < some {
                    of_x[I] = rows[from + done + I] as usize * BLOCKS;
                    share[I] = shares[from + done + I];
                }
            });
            let mut column = 0usize;
            while column < 8 {
                let (of_1, of_3) =
                    (Column { row: of_1.row + column, ..of_1 }, Column { row: of_3.row + column, ..of_3 });
                let (mut gate, mut up) = ([0.0f32; 4], [0.0f32; 4]);
                let mut k = lane;
                while k < BLOCKS {
                    let (its_1, its_3) = (of_1.get(k, policy), of_3.get(k, policy));
                    let (scale_1, scale_3) = (of_scale(its_1.1), of_scale(its_3.1));
                    each!(I in [0 1 2 3] {
                        if I < some {
                            let at = of_x[I] + k;
                            let (a, b) = (words(x[at * 2]), words(x[at * 2 + 1]));
                            let scale = of_scale(x_scale[at] as u32);
                            gate[I] = dot(a, b, its_1.0).mul_add(scale_1 * scale, gate[I]);
                            up[I] = dot(a, b, its_3.0).mul_add(scale_3 * scale, up[I]);
                        }
                    });
                    k += 32;
                }
                each!(I in [0 1 2 3] {
                    if I < some {
                        let (gate, up) = (over_warp(gate[I]), over_warp(up[I]));
                        if lane == 0 {
                            unsafe { RESULTS[I * 32 + warp * 8 + column] = gated(gate, up, share[I]) };
                        }
                    }
                });
                column += 1;
            }
            thread::sync_threads();
            if warp < some {
                let to = (from + done + warp) * inner + first_column;
                write_codes(&mut codes, &mut scales, to, lane, unsafe { RESULTS[warp * 32 + lane] });
            }
            thread::sync_threads();
            done += 4;
        }
    }

    /// `rt_moe_exact1214_w2_gemv_kernel` (13_moe_decode.cuh:224): the last layer without tensor cores. A block has 64
    /// outputs of an expert, and each half of a warp takes 8 of them one after another, for up to four rows at a time.
    /// Codes of up to 576 columns go to shared memory first.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 6)]
    // No grid in the contract for the experts: only the launch says how many places have one.
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        codes.len() == 2 * scales.len(), w.len() == s.len(), width <= 64 * grid.x,
    ))]
    pub fn down_rows(
        codes: &[u128], scales: &[u8], starts: &[u32], active: &[u32], w: &[&[u128]], s: &[&[u8]], o: &[&[u32]],
        mut pairs: DisjointSlice<f32, Grid>, inner: u32, width: u32,
    ) {
        static mut CODES: SharedArray<u128, { 4 * 2 * MOST }> = SharedArray::UNINIT;
        static mut SCALES: SharedArray<u8, { 4 * MOST }> = SharedArray::UNINIT;
        let _ = launch;
        let (blocks, width) = (inner as usize / 32, width as usize);
        let expert = thread::blockIdx_y() as usize;
        let first_column = thread::blockIdx_x() as usize * 64;
        let (from, count) = rows_of(starts, expert);
        if first_column >= width || count == 0 {
            return;
        }
        let expert = active[expert] as usize;
        let (w, s, o) = (w[expert], s[expert], array_of(o, expert));
        let thread = thread::threadIdx_x() as usize;
        let (half, lane) = (thread / 16, thread % 16);
        let (first, last) = (evict_first(), evict_last());
        let near = blocks <= MOST;
        let get = |row: usize, k: usize, policy: u64| {
            (load_16(&w[row * blocks + k], policy), one_scale(s, o, row, k, blocks))
        };
        if count == 1 {
            if near {
                let mut at = thread;
                while at < 2 * blocks {
                    unsafe { CODES[at] = codes[from * 2 * blocks + at] };
                    at += 128;
                }
                if thread < blocks {
                    unsafe { SCALES[thread] = scales[from * blocks + thread] };
                }
                thread::sync_threads();
            }
            let x = |k: usize| {
                if near {
                    unsafe { (words(CODES[k * 2]), words(CODES[k * 2 + 1]), of_scale(SCALES[k] as u32)) }
                } else {
                    let at = from * blocks + k;
                    (words(codes[at * 2]), words(codes[at * 2 + 1]), of_scale(scales[at] as u32))
                }
            };
            let of = |turn: usize| first_column + turn * 8 + half;
            if blocks == MOST {
                // The next output's weights are on their way while this one's are multiplied.
                let none = ([0u32; 4], 127u32);
                let (x_0, mut x_1) = (x(lane), ([0u32; 4], [0u32; 4], 0.0f32));
                let (mut its_0, mut its_1) = (get(of(0), lane, first), none);
                if lane < 2 {
                    x_1 = x(16 + lane);
                    its_1 = get(of(0), 16 + lane, first);
                }
                let mut turn = 0usize;
                while turn < 8 {
                    let (mut next_0, mut next_1) = (none, none);
                    if turn + 1 < 8 {
                        next_0 = get(of(turn + 1), lane, first);
                        if lane < 2 {
                            next_1 = get(of(turn + 1), 16 + lane, first);
                        }
                    }
                    let mut sum = dot(x_0.0, x_0.1, its_0.0) * (of_scale(its_0.1) * x_0.2);
                    if lane < 2 {
                        sum = dot(x_1.0, x_1.1, its_1.0).mul_add(of_scale(its_1.1) * x_1.2, sum);
                    }
                    let sum = over_half(sum);
                    if lane == 0 {
                        put!(pairs, from * width + of(turn), sum);
                    }
                    (its_0, its_1) = (next_0, next_1);
                    turn += 1;
                }
                return;
            }
            let mut turn = 0usize;
            while turn < 8 {
                let mut sum = 0.0f32;
                let mut k = lane;
                while k < blocks {
                    let its = get(of(turn), k, first);
                    let (a, b, scale) = x(k);
                    sum = dot(a, b, its.0).mul_add(of_scale(its.1) * scale, sum);
                    k += 16;
                }
                let sum = over_half(sum);
                if lane == 0 {
                    put!(pairs, from * width + of(turn), sum);
                }
                turn += 1;
            }
            return;
        }

        let mut done = 0usize;
        while done < count {
            let some = (count - done).min(4);
            let policy = if done + 4 >= count { first } else { last };
            if near {
                let mut at = thread;
                while at < some * 2 * blocks {
                    let (row, k) = (at / (2 * blocks), at % (2 * blocks));
                    unsafe { CODES[row * (2 * MOST) + k] = codes[(from + done + row) * 2 * blocks + k] };
                    at += 128;
                }
                let mut at = thread;
                while at < some * blocks {
                    let (row, k) = (at / blocks, at % blocks);
                    unsafe { SCALES[row * MOST + k] = scales[(from + done + row) * blocks + k] };
                    at += 128;
                }
                thread::sync_threads();
            }
            let mut turn = 0usize;
            while turn < 8 {
                let column = first_column + turn * 8 + half;
                let mut sums = [0.0f32; 4];
                let mut k = lane;
                while k < blocks {
                    let its = get(column, k, policy);
                    let of_w = of_scale(its.1);
                    each!(I in [0 1 2 3] {
                        if I < some {
                            let (a, b, scale) = if near {
                                let at = I * (2 * MOST) + k * 2;
                                let scale = unsafe { SCALES[I * MOST + k] } as u32;
                                unsafe { (words(CODES[at]), words(CODES[at + 1]), of_scale(scale)) }
                            } else {
                                let at = (from + done + I) * blocks + k;
                                (words(codes[at * 2]), words(codes[at * 2 + 1]), of_scale(scales[at] as u32))
                            };
                            sums[I] = dot(a, b, its.0).mul_add(of_w * scale, sums[I]);
                        }
                    });
                    k += 16;
                }
                each!(I in [0 1 2 3] {
                    if I < some {
                        let sum = over_half(sums[I]);
                        if lane == 0 {
                            put!(pairs, (from + done + I) * width + column, sum);
                        }
                    }
                });
                turn += 1;
            }
            if near {
                thread::sync_threads();
            }
            done += 4;
        }
    }
}

/// `rt_moe_exact1214_w1w3_swiglu_quant_kernel` (15_moe_exact_shared.cuh:11): the first two layers for a block of
/// `$warps` x 8 outputs of an expert, `$rows` rows at a time. A step takes 128 of the inner elements. The kernel
/// multiplies one step while it loads the next. A lane has a block of the weights itself, and passes it to its group.
macro_rules! up_steps {
    ($name:ident, $rows:literal rows $subs:tt, $warps:literal warps, $threads:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            // No grid in the contract for the experts: only the launch says how many places have one.
            #[launch_contract(domain = 2, coordinates = u32, block = ($threads, 1, 1), requires = (
                x.len() == 8 * x_scale.len(), rows.len() == shares.len(), codes.len() == 32 * scales.len(),
                w1.len() == s1.len(), w3.len() == s3.len(), w1.len() == w3.len(), inner <= $warps * 8 * grid.x,
            ))]
            pub fn $name(
                x: &[u128], x_scale: &[u32], rows: &[u32], shares: &[f32], starts: &[u32], active: &[u32],
                w1: &[&[u128]], s1: &[&[u8]], o1: &[&[u32]], w3: &[&[u128]], s3: &[&[u8]], o3: &[&[u32]],
                mut codes: DisjointSlice<u8, Grid>, mut scales: DisjointSlice<u8, Grid>, inner: u32,
            ) {
                const STEPS: usize = BLOCKS / 4;
                const NO_ROW: u32 = u32::MAX;
                static mut ROOM: SharedArray<u128, { 2 * $rows * 8 }> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u32, { 2 * $rows }> = SharedArray::UNINIT;
                static mut ROWS: SharedArray<u32, $rows> = SharedArray::UNINIT;
                static mut SHARES: SharedArray<f32, $rows> = SharedArray::UNINIT;
                let _ = launch;
                let inner = inner as usize;
                let expert = thread::blockIdx_y() as usize;
                let first_column = thread::blockIdx_x() as usize * ($warps * 8);
                let (from, count) = rows_of(starts, expert);
                if count == 0 {
                    return;
                }
                let expert = active[expert] as usize;
                let Place { thread, warp, lane, g, t } = Place::here();
                let column = first_column + warp * 8 + g;
                let inside = column < inner;
                let (w1, s1, o1) = (w1[expert], s1[expert], array_of(o1, expert));
                let (w3, s3, o3) = (w3[expert], s3[expert], array_of(o3, expert));
                let (first, last) = (evict_first(), evict_last());
                // A lane's part of a step: a block of each layer, and the group's scales in its first lane.
                let part = |step: usize, policy: u64| {
                    let (mut its_1, mut its_3) = ([0u32; 4], [0u32; 4]);
                    let (mut of_1, mut of_3) = (0x7F7F_7F7F, 0x7F7F_7F7F);
                    if inside {
                        let at = column * BLOCKS + step * 4 + t;
                        its_1 = load_16(&w1[at], policy);
                        its_3 = load_16(&w3[at], policy);
                        if t == 0 {
                            of_1 = four_scales(s1, o1, column, step * 4, BLOCKS);
                            of_3 = four_scales(s3, o3, column, step * 4, BLOCKS);
                        }
                    }
                    (its_1, its_3, of_1, of_3)
                };
                macro_rules! load {
                    ($step:expr, $half:expr) => {
                        let (step, half): (usize, usize) = ($step, $half);
                        let mut at = thread;
                        while at < $rows * 8 {
                            let (row, k) = (at / 8, at % 8);
                            let of_x = unsafe { ROWS[row] };
                            let mut its = [0u32; 4];
                            if of_x != NO_ROW {
                                its = load_16(&x[of_x as usize * (2 * BLOCKS) + step * 8 + k], last);
                            }
                            unsafe { ROOM[(half * $rows + row) * 8 + (k ^ row % 8)] = whole(its) };
                            at += $threads;
                        }
                        if thread < $rows {
                            let of_x = unsafe { ROWS[thread] };
                            let mut its = 0x7F7F_7F7F;
                            if of_x != NO_ROW {
                                its = x_scale[of_x as usize * STEPS + step];
                            }
                            unsafe { X_SCALES[half * $rows + thread] = its };
                        }
                    };
                }
                let mut done = 0usize;
                while done < count {
                    let some = (count - done).min($rows);
                    let policy = if done + $rows >= count { first } else { last };
                    if thread < $rows {
                        let (mut row, mut share) = (NO_ROW, 0.0);
                        if thread < some {
                            (row, share) = (rows[from + done + thread], shares[from + done + thread]);
                        }
                        unsafe {
                            ROWS[thread] = row;
                            SHARES[thread] = share;
                        }
                    }
                    thread::sync_threads();
                    let (mut gate, mut up) = ([[0.0f32; 4]; $rows / 16], [[0.0f32; 4]; $rows / 16]);
                    load!(0, 0);
                    let mut now = part(0, policy);
                    thread::sync_threads();
                    let mut step = 0usize;
                    while step < STEPS {
                        let half = step % 2;
                        let mut next = ([0u32; 4], [0u32; 4], 0x7F7F_7F7F, 0x7F7F_7F7F);
                        if step + 1 < STEPS {
                            load!(step + 1, half ^ 1);
                            next = part(step + 1, policy);
                        }
                        each!(K in [0 1 2 3] {
                            let (two_1, two_3) = (eight_of(now.0, g, t, K), eight_of(now.1, g, t, K));
                            let (of_1, of_3) = (now.2 >> (K * 8) & 0xFF, now.3 >> (K * 8) & 0xFF);
                            each!(S in $subs {
                                let (row, below) = (S * 16 + g, S * 16 + g + 8);
                                let word = |row: usize, k: usize| unsafe {
                                    word_of(&raw const ROOM[(half * $rows + row) * 8 + ((K * 2 + k) ^ row % 8)], t)
                                };
                                let its = [word(row, 0), word(below, 0), word(row, 1), word(below, 1)];
                                let of_x = unsafe { X_SCALES[half * $rows + if t % 2 == 1 { below } else { row }] };
                                let of_x = of_x >> (K * 8) & 0xFF;
                                unsafe {
                                    gate[S] = mma_mixed(gate[S], its, two_1, [of_x, of_1], 0);
                                    up[S] = mma_mixed(up[S], its, two_3, [of_x, of_3], 0);
                                }
                            });
                        });
                        now = next;
                        thread::sync_threads();
                        step += 1;
                    }

                    let results = unsafe { &raw mut ROOM[0] as *mut f32 };
                    each!(S in $subs {
                        each!(H in [0 1] {
                            let row = S * 16 + H * 8 + g;
                            if row < some {
                                let to = row * 64 + warp * 8 + t * 2;
                                unsafe {
                                    let share = SHARES[row];
                                    *results.add(to) = gated(gate[S][H * 2], up[S][H * 2], share);
                                    *results.add(to + 1) = gated(gate[S][H * 2 + 1], up[S][H * 2 + 1], share);
                                }
                            }
                        });
                    });
                    thread::sync_threads();
                    let part = warp / 4 * 32;
                    if first_column + part < inner {
                        let mut row = warp % 4;
                        while row < some {
                            let value = unsafe { *results.add(row * 64 + part + lane) };
                            let to = (from + done + row) * inner + first_column + part;
                            write_codes(&mut codes, &mut scales, to, lane, value);
                            row += 4;
                        }
                    }
                    thread::sync_threads();
                    done += $rows;
                }
            }
        }
    };
}
up_steps!(up_steps_16, 16 rows [0], 4 warps, 128);
up_steps!(up_steps_32, 32 rows [0 1], 8 warps, 256);
up_steps!(up_steps_64, 64 rows [0 1 2 3], 8 warps, 256);

/// Writes a lane's four sums of a tile of 16 rows and 8 outputs.
macro_rules! keep_pairs {
    ($pairs:ident[$width:ident], $sums:expr, $row:expr, $some:ident, $first:expr, $column:expr, $g:ident) => {
        each!(H in [0 1] {
            let row = $row + H * 8 + $g;
            if row < $some {
                let to = ($first + row) * $width + $column;
                put!($pairs, to, $sums[H * 2]);
                put!($pairs, to + 1, $sums[H * 2 + 1]);
            }
        });
    };
}

/// `rt_moe_exact1214_w2_resident_kernel` (15_moe_exact_shared.cuh:246): the last layer for codes of up to 576 columns,
/// for a block of 256 outputs of an expert in 8 turns, `$rows` rows at a time. The rows of codes are in shared memory
/// for all turns.
macro_rules! down_whole {
    ($name:ident, $rows:literal rows $subs:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            // No grid in the contract for the experts: only the launch says how many places have one.
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                codes.len() == 2 * scales.len(), w.len() == s.len(), width <= 256 * grid.x,
            ))]
            pub fn $name(
                codes: &[u128], scales: &[u8], starts: &[u32], active: &[u32], w: &[&[u128]], s: &[&[u8]], o: &[&[u32]],
                mut pairs: DisjointSlice<f32, Grid>, inner: u32, width: u32,
            ) {
                static mut CODES: SharedArray<u128, { $rows * 37 }> = SharedArray::UNINIT;
                static mut SCALES: SharedArray<u8, { $rows * 20 }> = SharedArray::UNINIT;
                let _ = launch;
                let (blocks, width) = (inner as usize / 32, width as usize);
                let expert = thread::blockIdx_y() as usize;
                let first_column = thread::blockIdx_x() as usize * 256;
                let (from, count) = rows_of(starts, expert);
                if count == 0 {
                    return;
                }
                let expert = active[expert] as usize;
                let (w, s, o) = (w[expert], s[expert], array_of(o, expert));
                let Place { thread, warp, g, t, .. } = Place::here();
                let (first, last) = (evict_first(), evict_last());
                let mut done = 0usize;
                while done < count {
                    let some = (count - done).min($rows);
                    let policy = if done + $rows >= count { first } else { last };
                    whole_rows!(plain, CODES, SCALES, $rows by 37, codes, scales, blocks, from + done, some, thread);
                    thread::sync_threads();
                    let mut turn = 0usize;
                    while turn < 8 {
                        let column = first_column + turn * 32 + warp * 8;
                        let part = |k: usize| {
                            let mut its = ([0u32; 4], 0x7F7F_7F7Fu32);
                            if k + t < blocks {
                                its.0 = load_16(&w[(column + g) * blocks + k + t], policy);
                            }
                            if t == 0 && k < blocks {
                                its.1 = four_scales(s, o, column + g, k, blocks);
                            }
                            its
                        };
                        let mut sums = [[0.0f32; 4]; $rows / 16];
                        let mut now = part(0);
                        let mut four = 0usize;
                        while four < blocks {
                            let next = part(four + 4);
                            let mut at = 0usize;
                            while at < (blocks - four).min(4) {
                                let two = eight_of(now.0, g, t, at);
                                let of_w = now.1 >> (at * 8) & 0xFF;
                                let k = four + at;
                                each!(S in $subs {
                                    let (row, below) = (S * 16 + g, S * 16 + g + 8);
                                    let word =
                                        |row: usize, k: usize| unsafe { word_of(&raw const CODES[row * 37 + k], t) };
                                    let its = [word(row, k * 2), word(below, k * 2), word(row, k * 2 + 1),
                                        word(below, k * 2 + 1)];
                                    let of_x = unsafe { SCALES[if t % 2 == 1 { below } else { row } * 20 + k] } as u32;
                                    sums[S] = unsafe { mma_mixed(sums[S], its, two, [of_x, of_w], 0) };
                                });
                                at += 1;
                            }
                            now = next;
                            four += 4;
                        }
                        each!(S in $subs {
                            keep_pairs!(pairs[width], sums[S], S * 16, some, from + done, column + t * 2, g);
                        });
                        turn += 1;
                    }
                    thread::sync_threads();
                    done += $rows;
                }
            }
        }
    };
}
down_whole!(down_whole_16, 16 rows [0]);
down_whole!(down_whole_32, 32 rows [0 1]);
down_whole!(down_whole_64, 64 rows [0 1 2 3]);

/// `rt_moe_exact1214_w2_kernel` (15_moe_exact_shared.cuh:391): the same for codes of any width, of which shared memory
/// has 128 columns at a time.
macro_rules! down_steps {
    ($name:ident, $rows:literal rows $subs:tt) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            // No grid in the contract for the experts: only the launch says how many places have one.
            #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
                codes.len() == 2 * scales.len(), w.len() == s.len(), width <= 256 * grid.x,
            ))]
            pub fn $name(
                codes: &[u128], scales: &[u8], starts: &[u32], active: &[u32], w: &[&[u128]], s: &[&[u8]], o: &[&[u32]],
                mut pairs: DisjointSlice<f32, Grid>, inner: u32, width: u32,
            ) {
                static mut CODES: SharedArray<u128, { $rows * 8 }> = SharedArray::UNINIT;
                static mut SCALES: SharedArray<u8, { $rows * 4 }> = SharedArray::UNINIT;
                let _ = launch;
                let (blocks, width) = (inner as usize / 32, width as usize);
                let expert = thread::blockIdx_y() as usize;
                let first_column = thread::blockIdx_x() as usize * 256;
                let (from, count) = rows_of(starts, expert);
                if count == 0 {
                    return;
                }
                let expert = active[expert] as usize;
                let (w, s, o) = (w[expert], s[expert], array_of(o, expert));
                let Place { thread, warp, g, t, .. } = Place::here();
                let policy = evict_first();
                let mut done = 0usize;
                while done < count {
                    let some = (count - done).min($rows);
                    let mut turn = 0usize;
                    while turn < 8 {
                        let column = first_column + turn * 32 + warp * 8;
                        let mut sums = [[0.0f32; 4]; $rows / 16];
                        let mut four = 0usize;
                        while four < blocks {
                            let have = (blocks - four).min(4);
                            let mut at = thread;
                            while at < $rows * (have * 2) {
                                let (row, k) = (at / (have * 2), at % (have * 2));
                                let mut its = 0;
                                if row < some {
                                    its = codes[((from + done + row) * blocks + four) * 2 + k];
                                }
                                unsafe { CODES[row * 8 + k] = its };
                                at += 128;
                            }
                            if thread < $rows {
                                each!(K in [0 1 2 3] {
                                    let mut its = 127;
                                    if thread < some && K < have {
                                        its = scales[(from + done + thread) * blocks + four + K];
                                    }
                                    unsafe { SCALES[thread * 4 + K] = its };
                                });
                            }
                            thread::sync_threads();
                            let mut mine = [0u32; 4];
                            if t < have {
                                mine = load_16(&w[(column + g) * blocks + four + t], policy);
                            }
                            let scales = if t == 0 { four_scales(s, o, column + g, four, blocks) } else { 0x7F7F_7F7F };
                            let mut k = 0usize;
                            while k < have {
                                let two = eight_of(mine, g, t, k);
                                let of_w = scales >> (k * 8) & 0xFF;
                                each!(S in $subs {
                                    let (row, below) = (S * 16 + g, S * 16 + g + 8);
                                    let word =
                                        |row: usize, k: usize| unsafe { word_of(&raw const CODES[row * 8 + k], t) };
                                    let its = [word(row, k * 2), word(below, k * 2), word(row, k * 2 + 1),
                                        word(below, k * 2 + 1)];
                                    let of_x = unsafe { SCALES[if t % 2 == 1 { below } else { row } * 4 + k] } as u32;
                                    sums[S] = unsafe { mma_mixed(sums[S], its, two, [of_x, of_w], 0) };
                                });
                                k += 1;
                            }
                            thread::sync_threads();
                            four += 4;
                        }
                        each!(S in $subs {
                            keep_pairs!(pairs[width], sums[S], S * 16, some, from + done, column + t * 2, g);
                        });
                        turn += 1;
                    }
                    done += $rows;
                }
            }
        }
    };
}
down_steps!(down_steps_16, 16 rows [0]);
down_steps!(down_steps_32, 32 rows [0 1]);
down_steps!(down_steps_64, 64 rows [0 1 2 3]);
