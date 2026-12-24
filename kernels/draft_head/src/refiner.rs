//! The causal refiner: a small recurrent network that corrects the drafter's query for each next token. A step takes
//! the last token and the drafter's five hidden states, and updates a state of 512 numbers for each draft.
//!
//! The paths and lines are those of include/ds41_causal_refiner.cuh of ds41-fast, at the commit in upstreams.json.
//! The matrices are int8 with a scale for each row, or bf16. Either way a kernel gets them as words of sixteen bytes.
//! `$m` is how many drafts, or rows, a block has at once.

use crate::values::{dot, from_bf16, of_bf16, to_bf16};
use core::f32::consts::LOG2_E;
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, float, kernel, launch_bounds, launch_contract, prmt, ptx_asm, thread, warp,
};
use ds41_common::{Grid, put, take};

/// Values of a hidden state of the model.
const HIDDEN: usize = 5120;
/// Values of a draft's state.
const STATE: usize = 512;
/// Values between the two products of a feed-forward layer.
const INNER: usize = 1024;
/// Values of a token in the Markov head, and of one that `project` made shorter.
const MARKOV: usize = 320;
const SHORT: usize = 256;
/// Hidden states that a draft starts from.
const SLOTS: usize = 5;

/// Rows of a state in the block's memory.
type States<const M: usize> = SharedArray<[f32; STATE], M, 16>;

/// `__expf`: the instruction's approximation of e to `x`.
#[inline(always)]
fn exp(x: f32) -> f32 {
    float::ex2_approx_f32(x * LOG2_E)
}

/// `sigmoid_dev` (:911).
#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (exp(-x) + 1.0)
}

/// `warp_sum` (:903).
#[inline(always)]
fn sum(mut value: f32) -> f32 {
    let mut by = 16;
    while by > 0 {
        value += warp::shuffle_xor_f32(value, by);
        by >>= 1;
    }
    value
}

/// `unpack_i8x4` (:922): four int8 as f32, by way of f16. A byte without its sign, in the low bits of 1024 as f16, is
/// 1152 more than the number.
#[inline(always)]
fn four(word: u32) -> [f32; 4] {
    let word = word ^ 0x8080_8080;
    let (low, high) = (prmt::prmt(word, 0x6400_6400, 0x5150), prmt::prmt(word, 0x6400_6400, 0x5352));
    let two = |halves: u32| {
        let (a, b): (f32, f32);
        unsafe {
            ptx_asm!(
                "{ .reg .b32 it; .reg .f16 low, high; sub.f16x2 it, %2, %3; mov.b32 {low, high}, it; \
                 cvt.f32.f16 %0, low; cvt.f32.f16 %1, high; }",
                out("=f") a, out("=f") b, in("r") halves, in("r") 0x6480_6480u32, options(register_only),
            )
        };
        (a, b)
    };
    let ((a, b), (c, d)) = (two(low), two(high));
    [a, b, c, d]
}

/// Sixteen int8 as f32.
#[inline(always)]
fn sixteen(it: u128) -> [[f32; 8]; 2] {
    let ([a, b, c, d], [e, f, g, h]) = (four(it as u32), four((it >> 32) as u32));
    let ([i, j, k, l], [m, n, o, p]) = (four((it >> 64) as u32), four((it >> 96) as u32));
    [[a, b, c, d, e, f, g, h], [i, j, k, l, m, n, o, p]]
}

/// Eight bf16 as f32.
#[inline(always)]
fn eight(it: u128) -> [f32; 8] {
    from_bf16(it as u32, (it >> 32) as u32, (it >> 64) as u32, (it >> 96) as u32)
}

/// Eight numbers of a row in the block's memory, from `at` on, in two loads. The row and `at` are multiples of sixteen
/// bytes.
#[inline(always)]
fn part<const N: usize>(row: &[f32; N], at: usize) -> [f32; 8] {
    assert!(at + 8 <= N && at % 4 == 0);
    let from = &raw const row[at] as *const u128;
    let (a, b) = unsafe { (*from, *from.add(1)) };
    let it = |from: u128, k: u32| f32::from_bits((from >> (32 * k)) as u32);
    [it(a, 0), it(a, 1), it(a, 2), it(a, 3), it(b, 0), it(b, 1), it(b, 2), it(b, 3)]
}

/// `dot_512_i8_f32` (:944) and `dot_512_bf16_f32` (:973): adds this lane's part of 512 products to the sum of each
/// draft. The matrix's row starts at word `from`.
#[inline(always)]
fn dot_512<const M: usize, const INT8: bool>(
    mut sums: [f32; M], matrix: &[u128], from: usize, x: &States<M>, drafts: usize, lane: usize,
) -> [f32; M] {
    if INT8 {
        let [low, high] = sixteen(matrix[from + lane]);
        let mut i = 0;
        while i < M {
            if i < drafts {
                sums[i] = dot(sums[i], low, part(&x[i], lane * 16));
                sums[i] = dot(sums[i], high, part(&x[i], lane * 16 + 8));
            }
            i += 1;
        }
    } else {
        let mut half = 0;
        while half < 2 {
            let row = eight(matrix[from + half * 32 + lane]);
            let mut i = 0;
            while i < M {
                if i < drafts {
                    sums[i] = dot(sums[i], row, part(&x[i], half * 256 + lane * 8));
                }
                i += 1;
            }
            half += 1;
        }
    }
    sums
}

/// `old + total * scale`, rounded once, but twice for the last draft of a tile: nvcc has it so for int8, and ptxas
/// leaves that product apart. `mul.rn` keeps LLVM and ptxas from fusing it here.
macro_rules! add_scaled {
    ($int8:literal, $last:expr, $old:expr, $total:expr, $scale:expr) => {{
        let (total, scale) = ($total, $scale);
        if !$int8 {
            $old + total
        } else if $last {
            $old + float::mul_rn_f32(total, scale)
        } else {
            total.mul_add(scale, $old)
        }
    }};
}

/// Words of sixteen bytes that `n` numbers of a matrix take.
#[inline(always)]
const fn words(int8: bool, n: usize) -> usize {
    if int8 { n / 16 } else { n / 8 }
}

/// Four words of a matrix at once. In bf16, sixteen bytes are eight numbers.
#[inline(always)]
fn quad(words: &[u32], at: usize) -> u128 {
    assert!(4 * at + 4 <= words.len());
    unsafe { *(words.as_ptr().add(4 * at) as *const u128) }
}

/// The kernels that make int8 of a matrix. Each row gets a scale that takes its greatest magnitude to 127.
macro_rules! shorten {
    ($original:literal, $name:ident, $module:ident, $value:ty, $load:expr) => {
        #[cuda_module]
        pub mod $module {
            use super::*;

            #[doc = $original]
            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (rows <= grid.x))]
            pub fn $name(
                from: &[$value], mut out: DisjointSlice<i8>, mut scales: DisjointSlice<f32>, rows: u32, columns: u32,
            ) {
                static mut MOST: SharedArray<f32, 256> = SharedArray::UNINIT;
                let _ = launch;
                let (row, thread) = (thread::blockIdx_x() as usize, thread::threadIdx_x() as usize);
                if row >= rows as usize {
                    return;
                }
                let columns = columns as usize;
                let load = $load;
                let mut most = 1e-8f32;
                let mut at = thread;
                while at < columns {
                    let size = load(from[row * columns + at]).abs();
                    if size > most {
                        most = size;
                    }
                    at += 256;
                }
                unsafe { MOST[thread] = most };
                thread::sync_threads();
                let mut apart = 128;
                while apart > 0 {
                    if thread < apart {
                        unsafe {
                            if MOST[thread + apart] > MOST[thread] {
                                MOST[thread] = MOST[thread + apart];
                            }
                        }
                    }
                    thread::sync_threads();
                    apart /= 2;
                }
                let scale = unsafe { MOST[0] } / 127.0;
                if thread == 0 {
                    put!(scales, row, scale);
                }
                let mut at = thread;
                while at < columns {
                    let near = (load(from[row * columns + at]) / scale).round_ties_even() as i32;
                    put!(out, row * columns + at, near.max(-127).min(127) as i8);
                    at += 256;
                }
            }
        }
    };
}

shorten!(
    "`k_quant_row_sym_int8_bf16` (:660): makes int8 of a bf16 matrix.", shorten_rows, from_rows, u16, |it| of_bf16(it)
);
shorten!(
    "`k_quant_row_sym_int8_f32` (:697): makes int8 of an f32 matrix.", shorten_rows_f32, from_rows_f32, f32, |it| it
);

/// `k_bf16_in_k5120_gemv_m1` (:1078): a row of the table of embeddings times the matrix, for a single draft. A warp
/// takes a row of the matrix. A token that isn't in the table gives zeros.
macro_rules! project_one {
    ($name:ident, $module:ident, $int8:literal) => {
        #[cuda_module]
        pub mod $module {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(128, 4)]
            #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (rows <= 4 * grid.x))]
            pub fn $name(
                table: &[u128], tokens: &[i32], matrix: &[u128], scales: &[f32], mut out: DisjointSlice<f32>, rows: u32,
            ) {
                let _ = launch;
                let thread = thread::threadIdx_x() as usize;
                let (row, lane) = (thread::blockIdx_x() as usize * 4 + thread / 32, thread % 32);
                if row >= rows as usize {
                    return;
                }
                let token = tokens[0];
                if token < 0 || token as usize >= table.len() / (HIDDEN / 8) {
                    if lane == 0 {
                        put!(out, row, 0.0);
                    }
                    return;
                }
                let x = &table[token as usize * (HIDDEN / 8)..(token as usize + 1) * (HIDDEN / 8)];
                let from = row * words($int8, HIDDEN);
                let mut total = 0.0f32;
                let mut at = lane;
                while at < words($int8, HIDDEN) {
                    let it = matrix[from + at];
                    if $int8 {
                        let [low, high] = sixteen(it);
                        total = dot(total, low, eight(x[2 * at]));
                        total = dot(total, high, eight(x[2 * at + 1]));
                    } else {
                        total = dot(total, eight(it), eight(x[at]));
                    }
                    at += 32;
                }
                let mut total = sum(total);
                if $int8 {
                    total *= scales[row];
                }
                if lane == 0 {
                    put!(out, row, total);
                }
            }
        }
    };
}

project_one!(project1, one, true);
project_one!(project1_bf16, one_bf16, false);

/// `k_bf16_in_k5120_gemv` (:1165): `$m` rows of bf16 times the matrix. The rows are those that `tokens` names, with
/// zeros for a token that isn't in the table, or if there are no tokens the first ones. The block loads 1024 values of
/// them at a time, and a warp takes a row of the matrix.
macro_rules! project {
    ($name:ident, $module:ident, $m:literal, $int8:literal) => {
        #[cuda_module]
        pub mod $module {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                rows <= 8 * grid.x, all <= $m * grid.y,
            ))]
            pub fn $name(
                table: &[u128], tokens: &[i32], matrix: &[u128], scales: &[f32], mut out: DisjointSlice<f32, Grid>,
                all: u32, rows: u32,
            ) {
                static mut X: SharedArray<[u128; 128], $m, 16> = SharedArray::UNINIT;
                static mut FROM: SharedArray<i32, $m> = SharedArray::UNINIT;
                let _ = launch;
                let (all, rows) = (all as usize, rows as usize);
                let first = thread::blockIdx_y() as usize * $m;
                if first >= all {
                    return;
                }
                let drafts = if all - first < $m { all - first } else { $m };
                let thread = thread::threadIdx_x() as usize;
                let (row, lane) = (thread::blockIdx_x() as usize * 8 + thread / 32, thread % 32);
                if thread < $m {
                    let mut from = -1;
                    if thread < drafts {
                        from = (first + thread) as i32;
                        if tokens.len() > 0 {
                            let token = tokens[first + thread];
                            let there = token >= 0 && (token as usize) < table.len() / (HIDDEN / 8);
                            from = if there { token } else { -1 };
                        }
                    }
                    unsafe { FROM[thread] = from };
                }
                thread::sync_threads();

                let mut sums = [0.0f32; $m];
                let mut chunk = 0;
                while chunk < HIDDEN / 1024 {
                    let mut at = thread;
                    while at < drafts * 128 {
                        let from = unsafe { FROM[at / 128] };
                        let it = if from >= 0 {
                            table[from as usize * (HIDDEN / 8) + chunk * 128 + at % 128]
                        } else {
                            0
                        };
                        unsafe { X[at / 128][at % 128] = it };
                        at += 256;
                    }
                    thread::sync_threads();
                    if row < rows {
                        let from = row * words($int8, HIDDEN) + chunk * words($int8, 1024);
                        let mut step = 0;
                        #[unroll]
                        while step < words($int8, 1024) / 32 {
                            let at = step * 32 + lane;
                            let it = matrix[from + at];
                            let ([low, high], values) = if $int8 {
                                (sixteen(it), [0.0; 8])
                            } else {
                                ([[0.0; 8]; 2], eight(it))
                            };
                            let mut i = 0;
                            #[unroll]
                            while i < $m {
                                if i < drafts {
                                    if $int8 {
                                        let (a, b) = unsafe { (X[i][2 * at], X[i][2 * at + 1]) };
                                        sums[i] = dot(dot(sums[i], low, eight(a)), high, eight(b));
                                    } else {
                                        sums[i] = dot(sums[i], values, eight(unsafe { X[i][at] }));
                                    }
                                }
                                i += 1;
                            }
                            step += 1;
                        }
                    }
                    thread::sync_threads();
                    chunk += 1;
                }
                if row < rows {
                    let scale = if $int8 { scales[row] } else { 1.0 };
                    let mut i = 0;
                    #[unroll]
                    while i < $m {
                        if i < drafts {
                            let mut total = sum(sums[i]);
                            if $int8 {
                                total *= scale;
                            }
                            if lane == 0 {
                                put!(out, (first + i) * rows + row, total);
                            }
                        }
                        i += 1;
                    }
                }
            }
        }
    };
}

project!(project4, four_rows, 4, true);
project!(project5, five_rows, 5, true);
project!(project8, eight_rows, 8, true);
project!(project4_bf16, four_rows_bf16, 4, false);
project!(project5_bf16, five_rows_bf16, 5, false);
project!(project8_bf16, eight_rows_bf16, 8, false);

/// The kernels of a step after `project`, for tiles of `$m` drafts.
macro_rules! step {
    ($module:ident, $m:literal, $int8:literal,
     $fuse:ident, $gate:ident, $update:ident, $widen:ident, $narrow:ident, $query:ident) => {
        #[cuda_module]
        pub mod $module {
            use super::*;

            /// The drafts of the block's tile: the first, how many, and what a thread needs of its place. A block of a
            /// row of the grid that has no drafts ends.
            macro_rules! tile {
                ($drafts:ident => $first:ident, $here:ident, $thread:ident, $row:ident, $lane:ident) => {
                    let $first = thread::blockIdx_y() as usize * $m;
                    if $first >= $drafts as usize {
                        return;
                    }
                    let $here = if $drafts as usize - $first < $m { $drafts as usize - $first } else { $m };
                    let $thread = thread::threadIdx_x() as usize;
                    let ($row, $lane) = (thread::blockIdx_x() as usize * 8 + $thread / 32, $thread % 32);
                };
            }

            /// Copies the drafts' states, two values a thread. `$at` is where the row of a draft starts.
            macro_rules! load {
                ($to:ident, $from:ident, $first:ident, $here:ident, $thread:ident, |$draft:ident| $at:expr) => {
                    let mut i = 0;
                    while i < $m {
                        if i < $here {
                            let $draft = $first + i;
                            let from = $at + $thread;
                            unsafe {
                                $to[i][$thread] = $from[from];
                                $to[i][$thread + 256] = $from[from + 256];
                            }
                        }
                        i += 1;
                    }
                };
            }

            /// `cta_load_and_rmsnorm_512` (:1028): loads the drafts' states, each divided by the root of its mean
            /// square and multiplied with `$weights`.
            macro_rules! load_even {
                ($to:ident, $squares:ident, $over:ident, $from:ident, $weights:ident, $first:ident, $here:ident,
                 $thread:ident, $lane:ident) => {
                    let mut i = 0;
                    while i < $m {
                        let mut square = 0.0f32;
                        if i < $here {
                            let from = ($first + i) * STATE + $thread;
                            let (a, b) = ($from[from], $from[from + 256]);
                            unsafe {
                                $to[i][$thread] = a;
                                $to[i][$thread + 256] = b;
                            }
                            square = a.mul_add(a, b * b);
                        }
                        square = sum(square);
                        if $lane == 0 {
                            unsafe { $squares[i][$thread / 32] = square };
                        }
                        i += 1;
                    }
                    thread::sync_threads();
                    if $thread < $here {
                        let mut total = 0.0f32;
                        let mut i = 0;
                        while i < 8 {
                            total += unsafe { $squares[$thread][i] };
                            i += 1;
                        }
                        let mean = total.mul_add(1.0 / STATE as f32, 1e-6);
                        unsafe { $over[$thread] = float::rsqrt_approx_f32(mean) };
                    }
                    thread::sync_threads();
                    let (a, b) = ($weights[$thread], $weights[$thread + 256]);
                    let mut i = 0;
                    while i < $m {
                        if i < $here {
                            unsafe {
                                let over = $over[i];
                                $to[i][$thread] *= a * over;
                                $to[i][$thread + 256] *= b * over;
                            }
                        }
                        i += 1;
                    }
                    thread::sync_threads();
                };
            }

            /// `k_input_fuse` (:1318): what the step starts from: the draft's five hidden states, weighed for this
            /// depth, what belongs to the depth, and two products of the last token. A warp takes a value of the state.
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                64 <= grid.x, drafts <= $m * grid.y,
            ))]
            pub fn $fuse(
                hidden: &[f32], slots: &[f32], places: &[f32], tokens: &[i32], markov: &[u128], short: &[f32],
                markov_in: &[u32], markov_scales: &[f32], short_in: &[u32], short_scales: &[f32],
                mut out: DisjointSlice<f32, Grid>, drafts: u32, depth: u32,
            ) {
                static mut TOKEN: SharedArray<[f32; MARKOV], $m, 16> = SharedArray::UNINIT;
                static mut WORD: SharedArray<[f32; SHORT], $m, 16> = SharedArray::UNINIT;
                static mut SLOT: SharedArray<f32, SLOTS> = SharedArray::UNINIT;
                let _ = launch;
                tile!(drafts => first, here, thread, row, lane);
                let depth = depth as usize;
                if thread < SLOTS {
                    unsafe { SLOT[thread] = slots[depth * SLOTS + thread] };
                }
                let mut at = thread;
                while at < here * (MARKOV / 8) {
                    let (draft, part) = (at / (MARKOV / 8), at % (MARKOV / 8));
                    let token = tokens[first + draft];
                    let there = token >= 0 && (token as usize) < markov.len() / (MARKOV / 8);
                    let it = eight(if there { markov[token as usize * (MARKOV / 8) + part] } else { 0 });
                    let mut i = 0;
                    #[unroll]
                    while i < 8 {
                        unsafe { TOKEN[draft][8 * part + i] = it[i] };
                        i += 1;
                    }
                    at += 256;
                }
                let mut i = 0;
                while i < here {
                    unsafe { WORD[i][thread] = short[(first + i) * SHORT + thread] };
                    i += 1;
                }
                thread::sync_threads();
                if row >= STATE {
                    return;
                }

                let (mut by_token, mut by_word) = ([0.0f32; $m], [0.0f32; $m]);
                if $int8 {
                    let mut at = lane;
                    while at < MARKOV / 4 {
                        let weights = four(markov_in[row * (MARKOV / 4) + at]);
                        let mut i = 0;
                        #[unroll]
                        while i < $m {
                            if i < here {
                                let x = unsafe { &TOKEN[i] };
                                by_token[i] = weights[0].mul_add(x[4 * at], by_token[i]);
                                by_token[i] = weights[1].mul_add(x[4 * at + 1], by_token[i]);
                                by_token[i] = weights[2].mul_add(x[4 * at + 2], by_token[i]);
                                by_token[i] = weights[3].mul_add(x[4 * at + 3], by_token[i]);
                            }
                            i += 1;
                        }
                        at += 32;
                    }
                } else {
                    let mut at = lane;
                    while at < MARKOV / 8 {
                        let weights = eight(quad(markov_in, row * (MARKOV / 8) + at));
                        let mut i = 0;
                        #[unroll]
                        while i < $m {
                            if i < here {
                                by_token[i] = dot(by_token[i], weights, part(unsafe { &TOKEN[i] }, 8 * at));
                            }
                            i += 1;
                        }
                        at += 32;
                    }
                }
                let weights = if $int8 {
                    let at = 2 * (row * (SHORT / 8) + lane);
                    let ([a, b, c, d], [e, f, g, h]) = (four(short_in[at]), four(short_in[at + 1]));
                    [a, b, c, d, e, f, g, h]
                } else {
                    eight(quad(short_in, row * (SHORT / 8) + lane))
                };
                let (token_scale, word_scale) =
                    if $int8 { (markov_scales[row], short_scales[row]) } else { (1.0, 1.0) };
                let place = places[depth * STATE + row];
                let mut i = 0;
                #[unroll]
                while i < $m {
                    if i < here {
                        by_word[i] = dot(by_word[i], weights, part(unsafe { &WORD[i] }, 8 * lane));
                        let (token, word) = (sum(by_token[i]), sum(by_word[i]));
                        if lane == 0 {
                            let from = (first + i) * SLOTS * STATE + row;
                            let slot = |k: usize| unsafe { SLOT[k] };
                            let mut value = slot(0) * hidden[from];
                            value = slot(1).mul_add(hidden[from + STATE], value);
                            value = slot(2).mul_add(hidden[from + 2 * STATE], value);
                            value = slot(3).mul_add(hidden[from + 3 * STATE], value);
                            value = slot(4).mul_add(hidden[from + 4 * STATE], value);
                            value = add_scaled!($int8, i + 1 == $m, value + place, token, token_scale);
                            value = add_scaled!($int8, i + 1 == $m, value, word, word_scale);
                            put!(out, (first + i) * STATE + row, value);
                        }
                    }
                    i += 1;
                }
            }

            /// `k_gru_zr` (:1500): the two gates of the recurrent unit, from the input and the old state: how much of
            /// the state to renew, and how much of it the new one may see, here already multiplied with the state. The
            /// first block also keeps the input that it normalized. Before the first token the state is zero.
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                128 <= grid.x, drafts <= $m * grid.y,
            ))]
            pub fn $gate(
                input: &[f32], norm: &[f32], state: &[f32], matrix: &[u128], scales: &[f32], bias: &[f32],
                mut even: DisjointSlice<f32, Grid>, mut renew: DisjointSlice<f32, Grid>,
                mut seen: DisjointSlice<f32, Grid>, drafts: u32, fresh: u32,
            ) {
                static mut X: States<$m> = SharedArray::UNINIT;
                static mut OLD: States<$m> = SharedArray::UNINIT;
                static mut SQUARES: SharedArray<[f32; 8], $m> = SharedArray::UNINIT;
                static mut OVER: SharedArray<f32, $m> = SharedArray::UNINIT;
                let _ = launch;
                tile!(drafts => first, here, thread, row, lane);
                load_even!(X, SQUARES, OVER, input, norm, first, here, thread, lane);
                if thread::blockIdx_x() == 0 {
                    let mut i = 0;
                    while i < here {
                        let to = (first + i) * STATE + thread;
                        put!(even, to, X[i][thread]);
                        put!(even, to + 256, X[i][thread + 256]);
                        i += 1;
                    }
                }
                if fresh == 0 {
                    load!(OLD, state, first, here, thread, |draft| draft * STATE);
                    thread::sync_threads();
                }
                if row >= 2 * STATE {
                    return;
                }
                let from = row * words($int8, 2 * STATE);
                let mut sums = [0.0f32; $m];
                sums = dot_512::<$m, $int8>(sums, matrix, from, unsafe { &*(&raw const X) }, here, lane);
                if fresh == 0 {
                    let from = from + words($int8, STATE);
                    sums = dot_512::<$m, $int8>(sums, matrix, from, unsafe { &*(&raw const OLD) }, here, lane);
                }
                let scale = if $int8 { scales[row] } else { 1.0 };
                let bias = bias[row];
                let mut i = 0;
                #[unroll]
                while i < $m {
                    if i < here {
                        let total = sum(sums[i]);
                        let total = if $int8 { total.mul_add(scale, bias) } else { total + bias };
                        if lane == 0 {
                            let gate = sigmoid(total);
                            let to = (first + i) * STATE;
                            if row < STATE {
                                put!(renew, to + row, gate);
                            } else {
                                let old = if fresh == 0 { unsafe { OLD[i][row - STATE] } } else { 0.0 };
                                put!(seen, to + row - STATE, gate * old);
                            }
                        }
                    }
                    i += 1;
                }
            }

            /// `k_gru_n_update` (:1597): the new state, a mix of the old one and of the tanh of a product, as `renew`
            /// says. It is also what the layers after this start from.
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                64 <= grid.x, drafts <= $m * grid.y,
            ))]
            pub fn $update(
                even: &[f32], seen: &[f32], renew: &[f32], matrix: &[u128], scales: &[f32], bias: &[f32],
                mut state: DisjointSlice<f32, Grid>, mut out: DisjointSlice<f32, Grid>, drafts: u32, fresh: u32,
            ) {
                static mut X: States<$m> = SharedArray::UNINIT;
                static mut OLD: States<$m> = SharedArray::UNINIT;
                let _ = launch;
                tile!(drafts => first, here, thread, row, lane);
                load!(X, even, first, here, thread, |draft| draft * STATE);
                if fresh == 0 {
                    load!(OLD, seen, first, here, thread, |draft| draft * STATE);
                }
                thread::sync_threads();
                if row >= STATE {
                    return;
                }
                let from = row * words($int8, 2 * STATE);
                let mut sums = [0.0f32; $m];
                sums = dot_512::<$m, $int8>(sums, matrix, from, unsafe { &*(&raw const X) }, here, lane);
                if fresh == 0 {
                    let from = from + words($int8, STATE);
                    sums = dot_512::<$m, $int8>(sums, matrix, from, unsafe { &*(&raw const OLD) }, here, lane);
                }
                let scale = if $int8 { scales[row] } else { 1.0 };
                let bias = bias[row];
                let mut i = 0;
                #[unroll]
                while i < $m {
                    if i < here {
                        let total = sum(sums[i]);
                        let total = if $int8 { total.mul_add(scale, bias) } else { total + bias };
                        if lane == 0 {
                            let at = (first + i) * STATE + row;
                            let renew = renew[at];
                            let old = if fresh == 0 { take!(state, at) } else { 0.0 };
                            let new = (1.0 - renew).mul_add(old, renew * total.tanh());
                            put!(state, at, new);
                            put!(out, at, new);
                        }
                    }
                    i += 1;
                }
            }

            /// `k_swiglu_gate_up` (:1678): the first half of a feed-forward layer: a product of the normalized state,
            /// times the SiLU of another.
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                128 <= grid.x, drafts <= $m * grid.y,
            ))]
            pub fn $widen(
                from: &[f32], norm: &[f32], gate: &[u128], gate_scales: &[f32], up: &[u128], up_scales: &[f32],
                mut out: DisjointSlice<f32, Grid>, drafts: u32,
            ) {
                static mut X: States<$m> = SharedArray::UNINIT;
                static mut SQUARES: SharedArray<[f32; 8], $m> = SharedArray::UNINIT;
                static mut OVER: SharedArray<f32, $m> = SharedArray::UNINIT;
                let _ = launch;
                tile!(drafts => first, here, thread, row, lane);
                load_even!(X, SQUARES, OVER, from, norm, first, here, thread, lane);
                if row >= INNER {
                    return;
                }
                let x = unsafe { &*(&raw const X) };
                let start = row * words($int8, STATE);
                let gates = dot_512::<$m, $int8>([0.0; $m], gate, start, x, here, lane);
                let ups = dot_512::<$m, $int8>([0.0; $m], up, start, x, here, lane);
                let (gate_scale, up_scale) = if $int8 { (gate_scales[row], up_scales[row]) } else { (1.0, 1.0) };
                let mut i = 0;
                #[unroll]
                while i < $m {
                    if i < here {
                        let (mut gate, mut up) = (sum(gates[i]), sum(ups[i]));
                        if $int8 {
                            gate *= gate_scale;
                            up *= up_scale;
                        }
                        if lane == 0 {
                            put!(out, (first + i) * INNER + row, gate / (exp(-gate) + 1.0) * up);
                        }
                    }
                    i += 1;
                }
            }

            /// `k_ff_down_res` (:1743): the second half of the layer: adds the product of what `widen` made.
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                64 <= grid.x, drafts <= $m * grid.y,
            ))]
            pub fn $narrow(
                from: &[f32], matrix: &[u128], scales: &[f32], mut out: DisjointSlice<f32, Grid>, drafts: u32,
            ) {
                static mut LOW: States<$m> = SharedArray::UNINIT;
                static mut HIGH: States<$m> = SharedArray::UNINIT;
                let _ = launch;
                tile!(drafts => first, here, thread, row, lane);
                load!(LOW, from, first, here, thread, |draft| draft * INNER);
                load!(HIGH, from, first, here, thread, |draft| draft * INNER + STATE);
                thread::sync_threads();
                if row >= STATE {
                    return;
                }
                let from = row * words($int8, INNER);
                let mut sums = [0.0f32; $m];
                sums = dot_512::<$m, $int8>(sums, matrix, from, unsafe { &*(&raw const LOW) }, here, lane);
                let from = from + words($int8, STATE);
                sums = dot_512::<$m, $int8>(sums, matrix, from, unsafe { &*(&raw const HIGH) }, here, lane);
                let scale = if $int8 { scales[row] } else { 1.0 };
                let mut i = 0;
                #[unroll]
                while i < $m {
                    if i < here {
                        let total = sum(sums[i]);
                        if lane == 0 {
                            let at = (first + i) * STATE + row;
                            let old = take!(out, at);
                            put!(out, at, add_scaled!($int8, i + 1 == $m, old, total, scale));
                        }
                    }
                    i += 1;
                }
            }

            /// `k_w_out_bs_conf` (:1809): the corrected query for the Markov head, in bf16. The block after those of
            /// the query has a warp for each draft: what the logits are to be multiplied with, and how sure the
            /// drafter is, if `sure` has room for it.
            #[kernel(launch_context = launch)]
            #[launch_bounds(256, 2)]
            #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
                41 <= grid.x, drafts <= $m * grid.y,
            ))]
            pub fn $query(
                from: &[f32], norm: &[f32], matrix: &[u128], scales: &[f32], bias: &[f32], markov_scales: &[f32],
                logit_scales: &[f32], scale_weights: &[f32], scale_bias: &[f32], sure_weights: &[f32],
                sure_bias: &[f32], tokens: &[i32], markov: &[u16], mut out: DisjointSlice<u16, Grid>,
                mut logit_scale: DisjointSlice<f32, Grid>, mut sure: DisjointSlice<f32, Grid>, drafts: u32, depth: u32,
                scale: f32,
            ) {
                static mut X: States<$m> = SharedArray::UNINIT;
                static mut SQUARES: SharedArray<[f32; 8], $m> = SharedArray::UNINIT;
                static mut OVER: SharedArray<f32, $m> = SharedArray::UNINIT;
                let _ = launch;
                tile!(drafts => first, here, thread, row, lane);
                let there = |token: i32| token >= 0 && (token as usize) < markov.len() / MARKOV;
                if thread::blockIdx_x() as usize == MARKOV / 8 {
                    let warp = thread / 32;
                    if warp >= here {
                        return;
                    }
                    let draft = first + warp;
                    let (mut by_scale, mut by_sure) = (0.0f32, 0.0f32);
                    let mut k = 0;
                    #[unroll]
                    while k < STATE / 32 {
                        let at = k * 32 + lane;
                        let value = from[draft * STATE + at];
                        by_scale = value.mul_add(scale_weights[at], by_scale);
                        by_sure = value.mul_add(sure_weights[at], by_sure);
                        k += 1;
                    }
                    let token = tokens[draft];
                    if sure.len() > 0 && there(token) {
                        let mut k = 0;
                        #[unroll]
                        while k < MARKOV / 32 {
                            let at = k * 32 + lane;
                            let value = of_bf16(markov[token as usize * MARKOV + at]);
                            by_sure = value.mul_add(sure_weights[STATE + at], by_sure);
                            k += 1;
                        }
                    }
                    let (by_scale, by_sure) = (sum(by_scale), sum(by_sure));
                    if lane == 0 {
                        let base = logit_scales[depth as usize];
                        let it = (by_scale + scale_bias[0]).tanh().mul_add(0.5, base);
                        put!(logit_scale, draft, it.max(0.0).min(1.5) * scale);
                        if sure.len() > 0 {
                            put!(sure, draft, sigmoid(by_sure + sure_bias[0]));
                        }
                    }
                    return;
                }
                load_even!(X, SQUARES, OVER, from, norm, first, here, thread, lane);
                if row >= MARKOV {
                    return;
                }
                let start = row * words($int8, STATE);
                let x = unsafe { &*(&raw const X) };
                let sums = dot_512::<$m, $int8>([0.0; $m], matrix, start, x, here, lane);
                let row_scale = if $int8 { scales[row] } else { 1.0 };
                let (bias, by) = (bias[row], markov_scales[depth as usize]);
                let mut i = 0;
                #[unroll]
                while i < $m {
                    if i < here {
                        let total = sum(sums[i]);
                        let total = if $int8 { total.mul_add(row_scale, bias) } else { total + bias };
                        if lane == 0 {
                            let token = tokens[first + i];
                            let value = if there(token) { of_bf16(markov[token as usize * MARKOV + row]) } else { 0.0 };
                            put!(out, (first + i) * MARKOV + row, to_bf16(by.mul_add(value, total)));
                        }
                    }
                    i += 1;
                }
            }
        }
    };
}

step!(step1, 1, true, fuse1, gate1, update1, widen1, narrow1, query1);
step!(step4, 4, true, fuse4, gate4, update4, widen4, narrow4, query4);
step!(step8, 8, true, fuse8, gate8, update8, widen8, narrow8, query8);
step!(step1_bf16, 1, false, fuse1_bf16, gate1_bf16, update1_bf16, widen1_bf16, narrow1_bf16, query1_bf16);
step!(step4_bf16, 4, false, fuse4_bf16, gate4_bf16, update4_bf16, widen4_bf16, narrow4_bf16, query4_bf16);
step!(step8_bf16, 8, false, fuse8_bf16, gate8_bf16, update8_bf16, widen8_bf16, narrow8_bf16, query8_bf16);
