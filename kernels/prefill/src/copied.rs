//! The first half of the experts where the threads copy the weights themselves.
//!
//! The paths and lines are those of ds41-fast's include.

use crate::experts::*;
use crate::prim::{copy4, evict_first, evict_last, fp8_pair, mma_mixed, scale_for_fp8, store1, store4};
use crate::{each, place};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::thread::Index1D;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
    wmma,
};
use ds41_common::{Grid, HIDDEN, NOTHING, Quad, inverse};

/// 128 of the inner elements make a step.
const STEPS: usize = HIDDEN / 128;
/// Pieces of 16 bytes in a row of e2m1 weights.
const HALF_CODES: usize = CODES / 2;

/// The shared memory for `STAGES` steps. The outputs, and then the largest value of each row in each 16 columns, take
/// the place of `x` once the products are done.
#[repr(C, align(128))]
struct Room<const ROWS: usize, const COLUMNS: usize, const STAGES: usize> {
    x: [[[Quad; 8]; ROWS]; STAGES],
    w: [[[[Quad; 4]; COLUMNS]; STAGES]; 2],
}

/// An expert multiplies the rows that picked it, e4m3 codes, by two layers of e2m1 weights, and writes the gated
/// product in e4m3 with a scale for each 32 columns.
///
/// A block has `$rows` rows and `$columns` columns, and twelve warps, of which `$across` share the same rows. A warp
/// has the fragments `$subs` of 16 rows, and `$js` of 8 columns. The latter are the pairs `$pairs`. `$stages` steps are
/// in shared memory at once. A thread copies the parts `$asks` of `x`, and `$halves` of the weights. The threads from
/// `$of_x` on load the scales of `x`. `$kept` says whether what is known of the weights' scales stays in shared
/// memory. `$place` finds the number of the columns, of the expert and of its first row. `$keep` says whether the
/// weights stay in L2, by how many rows the expert has.
macro_rules! copied {
    (
        $(#[$doc:meta])* $name:ident, $rows:tt x $columns:tt, $stages:tt, $bytes:literal, $asks:tt, $halves:tt,
        $subs:tt, $js:tt, $pairs:tt, $across:literal, $of_x:literal, $kept:literal, $domain:tt $space:ident,
        $count:ident, $width:ident, ($($task:tt)*), ($($need:tt)*), $place:expr, |$its:ident, $first_row:ident| $keep:expr
    ) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            const COLUMNS: usize = $columns;
            const STAGES: usize = $stages;
            const ACROSS: usize = $across;
            /// Fragments of rows, and 16 columns, of a warp.
            const LIVE: usize = $rows * ACROSS / 12 / 16;
            const PAIRS: usize = COLUMNS / ACROSS / 16;
            const KEPT: usize = if $kept { 2 * COLUMNS } else { 1 };
            type Shared = Room<$rows, $columns, $stages>;
            const _: () = assert!(size_of::<Shared>() == $bytes);

            $(#[$doc])*
            #[kernel(launch_context = launch)]
            #[launch_bounds(384)]
            // No grid in the contract for the tasks: their number is on the GPU, in the only element of the count.
            #[launch_contract(
                domain = $domain, coordinates = u32, block = (384, 1, 1), dynamic_shared = $bytes,
                requires = ($count.len() == 1, shares.len() == rows.len(), w1.len() == w3.len(), $($need)*)
            )]
            pub fn $name(
                x: &[Quad], x_scales: &[u32], rows: &[i32], shares: &[f32], starts: &[i32], active: &[u32],
                $($task)* $count: &[u32], w1: &[&[Quad]], w1_scales: &[&[u8]], w1_offsets: &[&[u32]], w3: &[&[Quad]],
                w3_scales: &[&[u8]], w3_offsets: &[&[u32]],
                mut codes: DisjointSlice<Quad, $space>, mut scales: DisjointSlice<u8, $space>, $width: u32,
            ) {
                static mut OF_X: SharedArray<[u32; $rows], STAGES> = SharedArray::UNINIT;
                static mut OF_W: SharedArray<[[u32; COLUMNS]; 2], STAGES> = SharedArray::UNINIT;
                static mut LINES: SharedArray<KeptScales, KEPT> = SharedArray::UNINIT;
                static mut ROWS: SharedArray<i32, $rows> = SharedArray::UNINIT;
                static mut SHARES: SharedArray<f32, $rows> = SharedArray::UNINIT;
                let _ = launch;
                let (part, nth, $first_row): (usize, usize, i32) = $place;
                let start = starts[nth];
                let $its = starts[nth + 1] - start;
                if $first_row >= $its {
                    return;
                }
                let from = (start + $first_row) as usize;
                let here = ($its - $first_row).min($rows) as usize;
                let expert = active[nth] as usize;
                let thread = thread::threadIdx_x() as usize;
                let (warp, lane) = (thread / 32, thread % 32);
                let (g, t) = (lane / 4, lane % 4);
                let (top, left) = (warp / ACROSS * (LIVE * 16), warp % ACROSS * (PAIRS * 16));
                let width = $width as usize;
                let first_column = part * COLUMNS;
                let (first, last) = (evict_first(), evict_last());
                let x_policy = if first_column + COLUMNS < width { last } else { first };
                let w_policy = if $keep { last } else { first };
                let room = DynamicSharedArray::<Shared, 128>::get();

                let mut from_w = [[core::ptr::null::<Quad>(); 2]; 2];
                each!(I in $halves {
                    let at = (first_column + (thread + I * 384) / 4) * HALF_CODES;
                    from_w[0][I] = &raw const w1[expert][at..at + HALF_CODES][0];
                    from_w[1][I] = &raw const w3[expert][at..at + HALF_CODES][0];
                });
                if thread < $rows {
                    unsafe {
                        ROWS[thread] = if thread < here { rows[from + thread] } else { -1 };
                        SHARES[thread] = if thread < here { shares[from + thread] } else { 0.0 };
                    }
                }
                // A fragment has 16 rows. Those of the last one that aren't there are zero.
                let mut at = thread + here * 8;
                while at < here.next_multiple_of(16).min($rows) * 8 {
                    let (row, part) = (at / 8, at % 8 ^ at / 8 % 8);
                    each!(STAGE in [0 1 2] {
                        if STAGE < STAGES {
                            unsafe { (*room).x[STAGE][row][part] = NOTHING };
                        }
                    });
                    at += 384;
                }
                let mut its_scales = if thread < COLUMNS {
                    RowScales::row(w1_scales[expert], array_of(w1_offsets, expert), first_column + thread)
                } else if thread < 2 * COLUMNS {
                    RowScales::row(w3_scales[expert], array_of(w3_offsets, expert), first_column + thread - COLUMNS)
                } else {
                    RowScales::none()
                };
                if $kept {
                    unsafe { LINES[thread] = its_scales.kept() };
                }
                thread::sync_threads();

                let mut from_x = [core::ptr::null::<Quad>(); 3];
                each!(I in $asks {
                    if thread + I * 384 < here * 8 {
                        let at = unsafe { ROWS[thread / 8 + I * 48] } as usize * CODES;
                        from_x[I] = &raw const x[at..at + CODES][0];
                    }
                });
                let of_x = $of_x..$of_x + $rows;
                let mut x_row = -1;
                if of_x.contains(&thread) {
                    x_row = unsafe { ROWS[thread - $of_x] };
                }

                // Asks for the step's elements.
                macro_rules! ask {
                    ($stage:expr, $step:expr) => {
                        let (stage, step): (usize, usize) = ($stage, $step);
                        // SAFETY: the rows are checked above, and the step is one of theirs.
                        unsafe {
                            each!(I in $asks {
                                if thread + I * 384 < here * 8 {
                                    let (row, part) = (thread / 8 + I * 48, thread % 8);
                                    let to = &raw mut (*room).x[stage][row][part ^ row % 8];
                                    copy4(to, &*from_x[I].add(step * 8 + part), x_policy);
                                }
                            });
                            each!(I in $halves {
                                let (column, part) = ((thread + I * 384) / 4, thread % 4);
                                let to = part ^ column / 2 % 4;
                                each!(L in [0 1] {
                                    let from = &*from_w[L][I].add(step * 4 + part);
                                    copy4(&raw mut (*room).w[L][stage][column][to], from, w_policy);
                                });
                            });
                            cp_async_commit_group();
                            if thread < 2 * COLUMNS {
                                let its = if $kept {
                                    KeptScales::of_step((&raw const LINES).cast::<KeptScales>().add(thread), step)
                                } else {
                                    its_scales.of_step(step)
                                };
                                OF_W[stage][thread / COLUMNS][thread % COLUMNS] = its;
                            }
                            if of_x.contains(&thread) {
                                let its = if x_row >= 0 { x_scales[x_row as usize * STEPS + step] } else { ONES };
                                OF_X[stage][thread - $of_x] = its;
                            }
                        }
                    };
                }

                // How many of the warp's fragments of 16 rows have any.
                let live = ((here + 15).saturating_sub(top) / 16).min(LIVE);
                let mut sums = [[[[0.0f32; 4]; 6]; 4]; 2];
                ask!(0, 0);
                if STAGES == 3 {
                    ask!(1, 1);
                }
                let mut stage = 0usize;
                let mut step = 0usize;
                while step < STEPS {
                    // All but the next step's copies have to be there.
                    if STAGES == 3 && step + 1 < STEPS {
                        unsafe { cp_async_wait_group(1) };
                    } else {
                        unsafe { cp_async_wait_group(0) };
                    }
                    thread::sync_threads();
                    if step + STAGES - 1 < STEPS {
                        ask!(if stage == 0 { STAGES - 1 } else { stage - 1 }, step + STAGES - 1);
                    }
                    if live > 0 {
                        let mut of_x = [0u32; 4];
                        let mut of_w = [[0u32; 6]; 2];
                        each!(I in $subs { of_x[I] = unsafe { OF_X[stage][top + I * 16 + g + t % 2 * 8] }; });
                        each!(L in [0 1] {
                            each!(J in $js { of_w[L][J] = unsafe { OF_W[stage][L][left + J * 8 + g] }; });
                        });
                        each!(BLOCK in [0 1 2 3] {
                            let mut a = [[0u32; 4]; 4];
                            each!(I in $subs {
                                if I < live {
                                    let row = top + I * 16 + lane % 16;
                                    let part = (BLOCK * 2 + lane / 16) ^ row % 8;
                                    let its = unsafe { &raw const (*room).x[stage][row][part] };
                                    a[I] = unsafe { wmma::ldmatrix_x4(its as *const u32) };
                                }
                            });
                            each!(L in [0 1] { each!(J in $js {
                                let column = left + J * 8 + g;
                                let its = unsafe { &raw const (*room).w[L][stage][column][BLOCK ^ column / 2 % 4] };
                                let b = unsafe { eight(its, t) };
                                each!(I in $subs {
                                    if I < live {
                                        let sum = &mut sums[L][I][J];
                                        *sum = unsafe { mma_mixed(*sum, a[I], b, [of_x[I], of_w[L][J]], BLOCK as u16) };
                                    }
                                });
                            }); });
                        });
                    }
                    stage = if stage + 1 == STAGES { 0 } else { stage + 1 };
                    step += 1;
                }
                thread::sync_threads();

                let out: *mut [[u8; COLUMNS]; $rows] = room.cast();
                let most: *mut [[f32; COLUMNS / 16]; $rows] = unsafe { out.add(1).cast() };
                let mut values = [[[0.0f32; 12]; 2]; 4];
                each!(I in $subs {
                    if I < live {
                        each!(HALF in [0 1] {
                            let row = top + I * 16 + g + HALF * 8;
                            let share = if row < here { unsafe { SHARES[row] } } else { 0.0 };
                            each!(PAIR in $pairs {
                                let mut largest = 0.0f32;
                                each!(J in [0 1] { each!(K in [0 1] {
                                    let (at, from) = (PAIR * 2 + J, HALF * 2 + K);
                                    let its = gated_share(sums[0][I][at][from], sums[1][I][at][from], share);
                                    values[I][HALF][at * 2 + K] = its;
                                    largest = largest.max(its.abs());
                                }); });
                                largest = largest.max(warp::shuffle_xor_f32(largest, 1));
                                largest = largest.max(warp::shuffle_xor_f32(largest, 2));
                                if t == 0 && row < here {
                                    unsafe { (*most)[row][warp % ACROSS * PAIRS + PAIR] = largest };
                                }
                            });
                        });
                    }
                });
                thread::sync_threads();
                // A scale is for 32 columns, two of these.
                each!(I in $subs {
                    if I < live {
                        each!(HALF in [0 1] {
                            let row = top + I * 16 + g + HALF * 8;
                            if row < here {
                                each!(PAIR in $pairs {
                                    let place = warp % ACROSS * PAIRS + PAIR;
                                    let two = unsafe { [(*most)[row][place & !1], (*most)[row][place | 1]] };
                                    let scale = scale_for_fp8(two[0].max(two[1]));
                                    let by = inverse(scale);
                                    each!(J in [0 1] {
                                        let its = &values[I][HALF];
                                        let at = PAIR * 2 + J;
                                        let pair = fp8_pair(its[at * 2] * by, its[at * 2 + 1] * by);
                                        unsafe {
                                            let to = &raw mut (*out)[row][left + at * 8 + t * 2];
                                            *(to as *mut u16) = pair;
                                        }
                                    });
                                    if place % 2 == 0 && t == 0 {
                                        let at = (from + row) * (width / 32) + first_column / 32 + place / 2;
                                        unsafe { store1(place!(scales, at, 1), scale as u8, first) };
                                    }
                                });
                            }
                        });
                    }
                });
                thread::sync_threads();
                const LINE: usize = COLUMNS / 16;
                let mut at = thread;
                while at < here * LINE {
                    let (row, part) = (at / LINE, at % LINE);
                    let to = place!(codes, ((from + row) * width + first_column) / 16 + part, 1);
                    unsafe { store4(to, *(&raw const (*out)[row] as *const Quad).add(part), first) };
                    at += 384;
                }
            }
        }
    };
}

/// The same where a tile of rows is a row of blocks: each has its columns, and a task its expert and first row.
macro_rules! by_columns {
    ($(#[$doc:meta])* $name:ident, $($how:tt)*) => {
        by_columns!(@ [$(#[$doc])* $name] $($how)*);
    };
    (@ [$($name:tt)*] $size:tt x $columns:tt, $stages:tt, $bytes:literal, $($how:tt),*) => {
        copied!(
            $($name)*, $size x $columns, $stages, $bytes, $($how),*, 2 Grid, count, width,
            (task_experts: &[u32], task_rows: &[i32],), (task_experts.len() == task_rows.len(), width <= $columns * grid.x),
            {
                let task = thread::blockIdx_y() as usize;
                if task >= count[0] as usize {
                    return;
                }
                (thread::blockIdx_x() as usize, task_experts[task] as usize, task_rows[task])
            },
            |its, first_row| first_row + $size < its
        );
    };
}
by_columns!(
    /// `rt_prefill_moe_w1w3_a4_opt_kernel` (ds41_prefill_opt.cuh:1591) with 128 rows. A task is a tile of rows, and
    /// each block has other columns of it.
    copied_128, 128 x 96, 2, 57344, [0 1 2], [0], [0 1 2 3], [0 1], [0], 6, 256, false
);
by_columns!(
    /// `rt_prefill_moe_w1w3_a4_opt_kernel` (ds41_prefill_opt.cuh:1591) with 64 rows.
    copied_64, 64 x 96, 2, 40960, [0 1], [0], [0 1], [0 1], [0], 6, 256, false
);
by_columns!(
    /// `rt_prefill_moe_w1w3_p15l_ldmat_kernel` (ds41_prefill_ldmatrix_moe.cuh:251) with 96 rows and 192 columns.
    copied_96, 96 x 192, 2, 73728, [0 1], [0 1], [0 1], [0 1 2 3 4 5], [0 1 2], 4, 0, true
);

/// The same where each block has a task of its own, and three steps are in shared memory. `tasks` has the number of the
/// expert, that of the columns above it, and the first row.
macro_rules! by_task {
    ($(#[$doc:meta])* $name:ident, $rows:tt, $bytes:literal, $asks:tt, $subs:tt) => {
        copied!(
            $(#[$doc])* $name, $rows x 96, 3, $bytes, $asks, [0], $subs, [0 1], [0], 6, 256, false, 1 Index1D, count,
            width, (tasks: &[[u32; 2]],), (),
            {
                let task = thread::blockIdx_x() as usize;
                if task >= count[0] as usize {
                    return;
                }
                let [what, first_row] = tasks[task];
                ((what >> 16) as usize, (what & 0xFFFF) as usize, first_row as i32)
            },
            |its, _first_row| its > $rows
        );
    };
}
by_task!(
    /// `rt_prefill_moe_w1w3_p16a_kernel` (ds41_prefill_w1w3_warp_tma.cuh:473) with 128 rows.
    copied_ahead_128, 128, 86016, [0 1 2], [0 1 2 3]
);
by_task!(
    /// `rt_prefill_moe_w1w3_p16a_kernel` (ds41_prefill_w1w3_warp_tma.cuh:473) with 64 rows.
    copied_ahead_64, 64, 61440, [0 1], [0 1]
);
