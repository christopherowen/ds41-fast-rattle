//! The vision encoder: a ViT of 32 layers, the aligner, and the rows that an image becomes.
//!
//! The paths and lines are those of ds41-fast's vision/ds41_vision_kernels.cu.

use ds41_common::{Grid, HIDDEN, difference, put, take};
use crate::tools::whole;
use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_all};
use cuda_device::wmma::{ldmatrix_x4, ldmatrix_x4_trans, mma_m16n8k16_f32_bf16, mma_m16n8k16_f32_f16};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, device, float, kernel, launch_bounds, launch_contract, thread,
    verify, warp,
};

/// A patch's width.
const WIDTH: usize = 1024;
/// A head's width.
const HEAD: usize = 64;

/// Rounds a sum to bf16 and gives it back in f32, as the encoder does after each step.
macro_rules! rounded {
    ($value:expr) => {
        convert::bf16_to_f32(convert::f32_to_bf16_rne($value))
    };
}

/// A value plus its column's bias, if there is one.
macro_rules! biased {
    ($value:expr, $bias:ident, $at:expr) => {{
        let value = $value;
        let at = $at;
        if at < $bias.len() { rounded!(value + convert::bf16_to_f32($bias[at])) } else { value }
    }};
}

/// Adds up a warp in the order of `warp_sum_f32`. All lanes get the total.
macro_rules! warp_sum {
    ($sum:ident) => {
        $sum += warp::shuffle_xor_f32($sum, 16);
        $sum += warp::shuffle_xor_f32($sum, 8);
        $sum += warp::shuffle_xor_f32($sum, 4);
        $sum += warp::shuffle_xor_f32($sum, 2);
        $sum += warp::shuffle_xor_f32($sum, 1);
    };
}

/// The first and the second half of a pair, turned by the angle of its patch.
macro_rules! turned {
    ($a:ident, $b:ident, $c:ident, $s:ident) => {
        (
            convert::f32_to_bf16_rne(difference!($a, $c, $b, $s)),
            convert::f32_to_bf16_rne($a.mul_add($s, $b * $c)),
        )
    };
}

#[cuda_module]
pub mod maps {
    use super::*;

    /// `cast_f32_to_bf16_kernel` (:51). The host launches a block for each 256 values, however many there are. The C++
    /// stops at 65,535 blocks and loops over the rest, but x may go up to 2^31 - 1.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (from.len() == to.len()))]
    #[verify(no_oob_idx(from, to), disjoint_writes(to), writes_all_elems(to))]
    pub fn cast(from: &[f32], to: &mut [u16]) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < to.len() {
            to[at] = convert::f32_to_bf16_rne(from[at]);
        }
    }

    /// `add_bias_bf16_kernel` (:63). The C++ has a grid of rows by blocks of 256 columns. This one and the four like it
    /// take the values in one line, so that Lean sees that no two threads share one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        bias.len() >= 1, values.len() <= 256 * grid.x, values.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(values, bias), disjoint_writes(values))]
    pub fn add_bias(values: &mut [u16], bias: &[u16]) {
        let _ = launch;
        let at = thread::blockIdx_x() * 256 + thread::threadIdx_x();
        let column = (at % bias.len() as u32) as usize;
        if (at as usize) < values.len() && column < bias.len() {
            let value = convert::bf16_to_f32(values[at as usize]) + convert::bf16_to_f32(bias[column]);
            values[at as usize] = convert::f32_to_bf16_rne(value);
        }
    }

    /// `add_bias_residual_bf16_kernel` (:76): adds a branch, with its bias if there is one, to the patches.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        branch.len() == to.len(), columns >= 1, to.len() <= 256 * grid.x, to.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(to, branch, bias), disjoint_writes(to))]
    pub fn add_branch(to: &mut [u16], branch: &[u16], bias: &[u16], columns: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() * 256 + thread::threadIdx_x();
        let column = (at % columns) as usize;
        let at = at as usize;
        if at < to.len() {
            let value = biased!(convert::bf16_to_f32(branch[at]), bias, column);
            to[at] = convert::f32_to_bf16_rne(convert::bf16_to_f32(to[at]) + value);
        }
    }

    /// `cast_f32_add_bias_bf16_kernel` (:140).
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        from.len() == to.len(), columns >= 1, to.len() <= 256 * grid.x, to.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(from, bias, to), disjoint_writes(to))]
    pub fn cast_add_bias(from: &[f32], bias: &[u16], to: &mut [u16], columns: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() * 256 + thread::threadIdx_x();
        let column = (at % columns) as usize;
        let at = at as usize;
        if at < to.len() {
            to[at] = convert::f32_to_bf16_rne(biased!(rounded!(from[at]), bias, column));
        }
    }

    /// `rope_cos_sin_2d_1214_kernel` (:158): the cosines and sines of each patch, 16 for its row and 16 for its column.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        cosines.len() == sines.len(), wide >= 1, cosines.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(cosines, sines), disjoint_writes(cosines, sines))]
    pub fn patch_angles(cosines: &mut [f32], sines: &mut [f32], wide: u32, theta: f32) {
        let _ = launch;
        let thread = thread::threadIdx_x();
        let patch = thread::blockIdx_x() * 8 + thread / 32;
        let place = thread % 32;
        let at = patch as usize * 32 + place as usize;
        if at >= cosines.len() {
            return;
        }
        let row = patch / wide;
        let column = patch.wrapping_sub(row.wrapping_mul(wide));
        let turn = if place < 16 { place } else { place - 16 };
        let step = (1.0 / (theta as f64).powf((2 * turn) as f64 / 32.0)) as f32;
        let angle = (if place < 16 { row } else { column }) as f32 * step;
        cosines[at] = angle.cos();
        sines[at] = angle.sin();
    }

    /// `swiglu_split_bf16_kernel` (:550): `up` times the SiLU of `gate`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        gate.len() == out.len(), up.len() == out.len(),
    ))]
    #[verify(no_oob_idx(gate, up, out), disjoint_writes(out), writes_all_elems(out))]
    pub fn swiglu_split(gate: &[u16], up: &[u16], out: &mut [u16]) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if at < out.len() {
            let gate = convert::bf16_to_f32(gate[at]);
            out[at] = convert::f32_to_bf16_rne(gate / (1.0 + (-gate).exp()) * convert::bf16_to_f32(up[at]));
        }
    }

    /// `swiglu_bf16_kernel` (:534): the same with the row of `up` behind that of `gate`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        both.len() == 2 * out.len(), columns >= 1, out.len() <= 256 * grid.x, out.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(both, out), disjoint_writes(out))]
    pub fn swiglu(both: &[u16], out: &mut [u16], columns: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() * 256 + thread::threadIdx_x();
        let first = (at + (at / columns).wrapping_mul(columns)) as usize;
        let second = first + columns as usize;
        if (at as usize) < out.len() && second < both.len() {
            let gate = convert::bf16_to_f32(both[first]);
            let up = convert::bf16_to_f32(both[second]);
            out[at as usize] = convert::f32_to_bf16_rne(gate / (1.0 + (-gate).exp()) * up);
        }
    }

    /// `gelu_erf_bias_inplace_kernel` (:602): the exact GELU, after a bias if there is one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        columns >= 1, values.len() <= 256 * grid.x, values.len() <= 256 * grid.x,
    ))]
    #[verify(no_oob_idx(values, bias), disjoint_writes(values))]
    pub fn gelu(values: &mut [u16], bias: &[u16], columns: u32) {
        let _ = launch;
        let at = thread::blockIdx_x() * 256 + thread::threadIdx_x();
        let column = (at % columns) as usize;
        let at = at as usize;
        if at < values.len() {
            let value = biased!(convert::bf16_to_f32(values[at]), bias, column);
            let erf = libm::erff(value * core::f32::consts::FRAC_1_SQRT_2);
            values[at] = convert::f32_to_bf16_rne(0.5 * value * (1.0 + erf));
        }
    }

    /// `assemble_image_span_kernel` (:618): the rows of an image, which are a start, for each line its tiles and a
    /// newline, and an end.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        start.len() == 5120, newline.len() == 5120, end.len() == 5120, tiles.len() == 5120 * count,
        out.len() == 5120 * rows, 20 <= grid.x, rows <= grid.y,
    ))]
    #[verify(no_oob_idx(tiles, start, newline, end, out), disjoint_writes(out))]
    pub fn assemble(
        tiles: &[u16], start: &[u16], newline: &[u16], end: &[u16], out: &mut [u16], rows: u32, count: u32, wide: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_y();
        let column = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if row >= rows || column >= HIDDEN {
            return;
        }
        let value = if row == 0 {
            start[column]
        } else if row + 1 == rows {
            end[column]
        } else {
            let line = (row - 1) / (wide + 1);
            let place = (row - 1).wrapping_sub(line.wrapping_mul(wide + 1));
            // A line has its newline last, so each line before this one adds one row that is no tile.
            let tile = row - 1 - line;
            if place == wide {
                newline[column]
            } else if tile < count {
                tiles[tile as usize * HIDDEN + column]
            } else {
                0
            }
        };
        out[row as usize * HIDDEN + column] = value;
    }
}

/// One over the root mean square of a patch, from the threads' sums of squares. The first warp adds up the warps' sums.
macro_rules! inverse_rms {
    ($sum:ident, $thread:ident, $epsilon:ident) => {{
        static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        warp_sum!($sum);
        if $thread % 32 == 0 {
            unsafe { SUMS[$thread / 32] = $sum };
        }
        thread::sync_threads();
        if $thread < 32 {
            let mut total = if $thread < 8 { unsafe { SUMS[$thread] } } else { 0.0 };
            warp_sum!(total);
            if $thread == 0 {
                unsafe { SUMS[0] = float::rsqrt_approx_f32(total / WIDTH as f32 + $epsilon) };
            }
        }
        thread::sync_threads();
        unsafe { SUMS[0] }
    }};
}

#[cuda_module]
pub mod shapes {
    use super::*;

    /// `aligner_unfold_3x3_kernel` (:566): a row for each 3 x 3 patches, with zeros for those past the right and the
    /// bottom edge.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        out.len() == 9216 * tiles, tiles_wide >= 1, tiles <= grid.x,
    ))]
    pub fn unfold(
        patches: &[u16], mut out: DisjointSlice<u16>, high: u32, wide: u32, tiles: u32, tiles_wide: u32,
    ) {
        let _ = launch;
        let tile = thread::blockIdx_x();
        if tile >= tiles {
            return;
        }
        let (down, right) = (tile / tiles_wide * 3, tile % tiles_wide * 3);
        let mut column = thread::threadIdx_x();
        while column < 9216 {
            let place = column % 9;
            let (row, across) = (down + place / 3, right + place % 3);
            let value = if row < high && across < wide {
                patches[(row as usize * wide as usize + across as usize) * WIDTH + column as usize / 9]
            } else {
                0
            };
            put!(out, tile as usize * 9216 + column as usize, value);
            column += 256;
        }
    }

    /// `rmsnorm_bf16_kernel` (:184): a patch over its root mean square, times the norm's weights. The C++ adds the
    /// warps' sums in the first warp alone. So does this one.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        patches.len() == out.len(), norm.len() == 1024, out.len() <= 1024 * grid.x,
    ))]
    pub fn patch_norm(patches: &[u16], norm: &[u16], mut out: DisjointSlice<u16>, epsilon: f32) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if row >= out.len() / WIDTH {
            return;
        }
        let mut sum = 0.0f32;
        let mut step = 0usize;
        while step < 4 {
            let value = convert::bf16_to_f32(patches[row * WIDTH + step * 256 + lane]);
            sum = value.mul_add(value, sum);
            step += 1;
        }
        let scale = inverse_rms!(sum, lane, epsilon);
        let mut step = 0usize;
        while step < 4 {
            let at = step * 256 + lane;
            let value = convert::bf16_to_f32(patches[row * WIDTH + at]) * scale;
            put!(out, row * WIDTH + at, convert::f32_to_bf16_rne(value * convert::bf16_to_f32(norm[at])));
            step += 1;
        }
    }

    /// `add_f32_bias_residual_rmsnorm_bf16_kernel` (:93): adds a branch in f32, with its bias if there is one, to the
    /// patches, and gives them normalized for the next branch.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        patches.len() == out.len(), branch.len() == out.len(), norm.len() == 1024, out.len() <= 1024 * grid.x,
    ))]
    pub fn add_and_norm(
        mut patches: DisjointSlice<u16>, branch: &[f32], bias: &[u16], norm: &[u16],
        mut out: DisjointSlice<u16>, epsilon: f32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if row >= out.len() / WIDTH {
            return;
        }
        let mut sum = 0.0f32;
        let mut step = 0usize;
        while step < 4 {
            let at = step * 256 + lane;
            let value = biased!(rounded!(branch[row * WIDTH + at]), bias, at);
            let bits = convert::f32_to_bf16_rne(convert::bf16_to_f32(take!(patches, row * WIDTH + at)) + value);
            put!(patches, row * WIDTH + at, bits);
            let value = convert::bf16_to_f32(bits);
            sum = value.mul_add(value, sum);
            step += 1;
        }
        let scale = inverse_rms!(sum, lane, epsilon);
        let mut step = 0usize;
        while step < 4 {
            let at = step * 256 + lane;
            let value = convert::bf16_to_f32(take!(patches, row * WIDTH + at)) * scale;
            put!(out, row * WIDTH + at, convert::f32_to_bf16_rne(value * convert::bf16_to_f32(norm[at])));
            step += 1;
        }
    }
}

#[cuda_module]
pub mod attention {
    use super::*;

    /// `qkv_bias_split_rope_1214_kernel` (:216) and `qkv_bias_split_rope_sharded_kernel` (:263): adds the bias, if
    /// there is one, to a patch's queries, keys and values, turns the queries and the keys by the patch's angles,
    /// and puts each head apart. The first kernel is the second with 16 heads.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        cosines.len() == 32 * patches, sines.len() == 32 * patches, q.len() == k.len(), q.len() == v.len(),
        from.len() == 3 * q.len(), patches <= grid.x,
    ))]
    pub fn split_heads(
        from: &[u16], bias: &[u16], cosines: &[f32], sines: &[f32], mut q: DisjointSlice<u16>,
        mut k: DisjointSlice<u16>, mut v: DisjointSlice<u16>, patches: u32, heads: u32,
    ) {
        let _ = launch;
        let (patch, patches, heads) = (thread::blockIdx_x() as usize, patches as usize, heads as usize);
        if patch >= patches {
            return;
        }
        let width = heads * HEAD;
        let row = patch * (3 * width);
        let mut at = thread::threadIdx_x() as usize;
        while at < heads * 32 {
            let (head, pair) = (at / 32, at % 32);
            let first = head * HEAD + pair;
            let (cosine, sine) = (cosines[patch * 32 + pair], sines[patch * 32 + pair]);
            let load = |of: usize| biased!(convert::bf16_to_f32(from[row + of]), bias, of);
            let (q1, q2) = (load(first), load(first + 32));
            let (k1, k2) = (load(width + first), load(width + first + 32));
            let (v1, v2) = (load(2 * width + first), load(2 * width + first + 32));
            let to = (head * patches + patch) * HEAD + pair;
            let (q1, q2) = turned!(q1, q2, cosine, sine);
            let (k1, k2) = turned!(k1, k2, cosine, sine);
            put!(q, to, q1);
            put!(q, to + 32, q2);
            put!(k, to, k1);
            put!(k, to + 32, k2);
            put!(v, to, convert::f32_to_bf16_rne(v1));
            put!(v, to + 32, convert::f32_to_bf16_rne(v2));
            at += 256;
        }
    }

    /// `qkv_bias_split_rope_parts_sharded_kernel` (:320): the same from three buffers with a bias each.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        cosines.len() == 32 * patches, sines.len() == 32 * patches, q.len() == k.len(), q.len() == v.len(),
        q_from.len() == q.len(), k_from.len() == q.len(), v_from.len() == q.len(), patches <= grid.x,
    ))]
    pub fn split_heads_parts(
        q_from: &[u16], k_from: &[u16], v_from: &[u16], q_bias: &[u16], k_bias: &[u16], v_bias: &[u16],
        cosines: &[f32], sines: &[f32], mut q: DisjointSlice<u16>, mut k: DisjointSlice<u16>,
        mut v: DisjointSlice<u16>, patches: u32, heads: u32,
    ) {
        let _ = launch;
        let (patch, patches, heads) = (thread::blockIdx_x() as usize, patches as usize, heads as usize);
        if patch >= patches {
            return;
        }
        let row = patch * (heads * HEAD);
        let mut at = thread::threadIdx_x() as usize;
        while at < heads * 32 {
            let (head, pair) = (at / 32, at % 32);
            let first = head * HEAD + pair;
            let second = first + 32;
            let (cosine, sine) = (cosines[patch * 32 + pair], sines[patch * 32 + pair]);
            let q1 = biased!(convert::bf16_to_f32(q_from[row + first]), q_bias, first);
            let q2 = biased!(convert::bf16_to_f32(q_from[row + second]), q_bias, second);
            let k1 = biased!(convert::bf16_to_f32(k_from[row + first]), k_bias, first);
            let k2 = biased!(convert::bf16_to_f32(k_from[row + second]), k_bias, second);
            let v1 = biased!(convert::bf16_to_f32(v_from[row + first]), v_bias, first);
            let v2 = biased!(convert::bf16_to_f32(v_from[row + second]), v_bias, second);
            let to = (head * patches + patch) * HEAD + pair;
            let (q1, q2) = turned!(q1, q2, cosine, sine);
            let (k1, k2) = turned!(k1, k2, cosine, sine);
            put!(q, to, q1);
            put!(q, to + 32, q2);
            put!(k, to, k1);
            put!(k, to + 32, k2);
            put!(v, to, convert::f32_to_bf16_rne(v1));
            put!(v, to + 32, convert::f32_to_bf16_rne(v2));
            at += 256;
        }
    }

    /// `vit_attn_mma_d64_kernel` (v0.18.0, :601): each patch attends to all of them, on the tensor cores. The launch has
    /// the patches from `begin` to `end`, a block 128 of them with one head, and 64 keys at a time. The next keys are on
    /// their way while it computes with these. A patch's row doesn't depend on which launch has it. If its sum isn't above
    /// zero, which only a NaN gives, it is zeros.
    ///
    /// The weights are f16 and 2^15 times as large as they are, since bf16 would round too much of them away and small
    /// ones would be subnormal. The sum has the same factor.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        q.len() == k.len(), q.len() == v.len(), out.len() == 4 * q.len(), end <= patches, end <= begin + 128 * grid.x,
        heads <= grid.y,
    ))]
    pub fn attend_patches(
        q: &[u128], k: &[u128], v: &[u128], mut out: DisjointSlice<u32, Grid>, patches: u32, heads: u32, begin: u32,
        end: u32,
    ) {
        static mut TILES: SharedArray<u128, { 2 * TILE }, 16> = SharedArray::UNINIT;
        let _ = launch;
        let (head, patches, heads) = (thread::blockIdx_y() as usize, patches as usize, heads as usize);
        let (from, end) = (begin as usize + thread::blockIdx_x() as usize * 128, end as usize);
        if head >= heads || from >= end {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let (warp, lane) = (thread / 32, thread % 32);
        let (group, column) = (lane / 4, lane % 4);
        let tiles = &raw mut TILES as *mut u128;
        let first = head * patches * ROW;
        // The queries pass through the second half while the first keys load into the first one.
        unsafe { ask_keys(tiles, k, v, first, patches, thread) };
        let lines = (end - from).min(128) * ROW;
        #[unroll]
        for step in 0..8usize {
            let at = step * 128 + thread;
            unsafe {
                let to = tiles.add(TILE + at);
                if at < lines {
                    cp_async_cg_16(to as *mut u32, &raw const q[first + from * ROW + at] as *const u32);
                } else {
                    *to = 0;
                }
            }
        }
        unsafe {
            cp_async_commit_group();
            take_keys(tiles, thread);
        }
        thread::sync_threads();
        // Where a lane's row of a tile is that `ldmatrix` turns into an operand: of queries and values, and of keys.
        let tall = lane % 16 * ROW + lane / 16;
        let wide = (lane % 8 + lane / 16 * 8) * ROW + lane / 8 % 2;
        let mut queries = [[[0u32; 4]; 4]; 2];
        #[unroll]
        for half in 0..2usize {
            #[unroll]
            for part in 0..4usize {
                unsafe {
                    let at = tiles.add(TILE + tall + (warp * 32 + half * 16) * ROW + part * 2);
                    queries[half][part] = ldmatrix_x4(at as *const u32);
                }
            }
        }
        thread::sync_threads();
        // Of rows `group` and `group + 8` of each half: the largest score, the sum of the weights, and of the values.
        let mut most = [[f32::MIN; 2]; 2];
        let mut sum = [[0.0f32; 2]; 2];
        let mut values = [[[0.0f32; 4]; 8]; 2];
        let mut stage = 0usize;
        let mut key = 0usize;
        while key < patches {
            let keys = patches - key;
            let more = keys > 64;
            if more {
                unsafe { ask_keys(tiles.add((stage ^ 1) * TILE), k, v, first + (key + 64) * ROW, keys - 64, thread) };
            }
            let tile = unsafe { tiles.add(stage * TILE) as *const u128 };
            let mut scores = [[[0.0f32; 4]; 8]; 2];
            #[unroll]
            for part in 0..4usize {
                #[unroll]
                for pair in 0..4usize {
                    unsafe {
                        let by = ldmatrix_x4(tile.add(wide + pair * 16 * ROW + part * 2) as *const u32);
                        #[unroll]
                        for half in 0..2usize {
                            let (one, two) = (scores[half][pair * 2], scores[half][pair * 2 + 1]);
                            scores[half][pair * 2] = mma_m16n8k16_f32_bf16(one, queries[half][part], [by[0], by[1]]);
                            scores[half][pair * 2 + 1] = mma_m16n8k16_f32_bf16(two, queries[half][part], [by[2], by[3]]);
                        }
                    }
                }
            }
            if keys < 64 {
                #[unroll]
                for eight in 0..8usize {
                    let at = eight * 8 + column * 2;
                    #[unroll]
                    for half in 0..2usize {
                        if at >= keys {
                            scores[half][eight][0] = f32::MIN;
                            scores[half][eight][2] = f32::MIN;
                        }
                        if at + 1 >= keys {
                            scores[half][eight][1] = f32::MIN;
                            scores[half][eight][3] = f32::MIN;
                        }
                    }
                }
            }
            // The four lanes of a group have a row's keys, so they agree on the largest. Their sums stay apart for now.
            #[unroll]
            for half in 0..2usize {
                #[unroll]
                for row in 0..2usize {
                    let mut high = most[half][row];
                    #[unroll]
                    for eight in 0..8usize {
                        high = high.max(scores[half][eight][2 * row].max(scores[half][eight][2 * row + 1]));
                    }
                    high = high.max(warp::shuffle_xor_f32(high, 1));
                    high = high.max(warp::shuffle_xor_f32(high, 2));
                    let keep = float::ex2_approx_ftz_f32((most[half][row] - high) * TO_BITS);
                    let shift = (-high).mul_add(TO_BITS, 15.0);
                    let mut all = 0.0f32;
                    #[unroll]
                    for eight in 0..8usize {
                        let one = float::ex2_approx_ftz_f32(scores[half][eight][2 * row].mul_add(TO_BITS, shift));
                        let two = float::ex2_approx_ftz_f32(scores[half][eight][2 * row + 1].mul_add(TO_BITS, shift));
                        scores[half][eight][2 * row] = one;
                        scores[half][eight][2 * row + 1] = two;
                        all = if eight == 0 { sum[half][row].mul_add(keep, one) } else { all + one };
                        all += two;
                    }
                    most[half][row] = high;
                    sum[half][row] = all;
                    #[unroll]
                    for eight in 0..8usize {
                        values[half][eight][2 * row] *= keep;
                        values[half][eight][2 * row + 1] *= keep;
                    }
                }
            }
            // The scores of sixteen keys lie in the lanes as the weights of the same keys have to.
            #[unroll]
            for sixteen in 0..4usize {
                let mut weights = [[0u32; 4]; 2];
                #[unroll]
                for half in 0..2usize {
                    let (one, two) = (scores[half][sixteen * 2], scores[half][sixteen * 2 + 1]);
                    weights[half] = [
                        convert::cvt_f16x2_f32(one[0], one[1]),
                        convert::cvt_f16x2_f32(one[2], one[3]),
                        convert::cvt_f16x2_f32(two[0], two[1]),
                        convert::cvt_f16x2_f32(two[2], two[3]),
                    ];
                }
                #[unroll]
                for pair in 0..4usize {
                    unsafe {
                        let by = tile.add(TILE / 2 + tall + sixteen * 16 * ROW + pair * 2);
                        let by = ldmatrix_x4_trans(by as *const u32);
                        #[unroll]
                        for half in 0..2usize {
                            let (one, two) = (values[half][pair * 2], values[half][pair * 2 + 1]);
                            values[half][pair * 2] = mma_m16n8k16_f32_f16(one, weights[half], [by[0], by[1]]);
                            values[half][pair * 2 + 1] = mma_m16n8k16_f32_f16(two, weights[half], [by[2], by[3]]);
                        }
                    }
                }
            }
            if more {
                stage ^= 1;
                unsafe { take_keys(tiles.add(stage * TILE), thread) };
                thread::sync_threads();
            }
            key += 64;
        }
        #[unroll]
        for half in 0..2usize {
            #[unroll]
            for row in 0..2usize {
                let mut all = sum[half][row];
                all += warp::shuffle_xor_f32(all, 1);
                all += warp::shuffle_xor_f32(all, 2);
                let patch = from + warp * 32 + half * 16 + row * 8 + group;
                if patch < end {
                    let summed = all > 0.0;
                    let by = if summed { 1.0 / all } else { 0.0 };
                    let to = (patch * heads + head) * (HEAD / 2) + column;
                    #[unroll]
                    for eight in 0..8usize {
                        let (a, b) = (values[half][eight][2 * row], values[half][eight][2 * row + 1]);
                        let (a, b) = if summed { (a * by, b * by) } else { (0.0, 0.0) };
                        put!(out, to + eight * 4, convert::cvt_bf16x2_f32(a, b));
                    }
                }
            }
        }
    }
}

/// Words of 16 bytes: a head's row, and 64 keys with their values.
const ROW: usize = HEAD / 8;
const TILE: usize = 2 * 64 * ROW;
/// The scores get divided by the root of 64, and this is for `ex2`: log2(e) / 8.
const TO_BITS: f32 = 0.125 * 1.442_695_040_888_963_4;

/// Starts to copy 64 keys and then their values to `to`. There are `left` more, and the others are zeros.
///
/// # Safety
/// `to` has room for a tile. Nobody touches it until all threads of the block have called `take_keys` and met.
#[device]
#[inline(always)]
unsafe fn ask_keys(to: *mut u128, k: &[u128], v: &[u128], first: usize, left: usize, thread: usize) {
    let lines = left.min(64) * ROW;
    #[unroll]
    for step in 0..4usize {
        let at = step * 128 + thread;
        unsafe {
            let (key, value) = (to.add(at), to.add(TILE / 2 + at));
            if at < lines {
                cp_async_cg_16(key as *mut u32, &raw const k[first + at] as *const u32);
                cp_async_cg_16(value as *mut u32, &raw const v[first + at] as *const u32);
            } else {
                *key = 0;
                *value = 0;
            }
        }
    }
    unsafe { cp_async_commit_group() };
}

/// Waits for the thread's own copies, and turns its values into f16. Whoever reads them has to meet with it first.
///
/// # Safety
/// `of` has a tile that `ask_keys` asked for.
#[device]
#[inline(always)]
unsafe fn take_keys(of: *mut u128, thread: usize) {
    unsafe { cp_async_wait_all() };
    #[unroll]
    for step in 0..4usize {
        unsafe {
            let at = of.add(TILE / 2 + step * 128 + thread) as *mut [u32; 4];
            let mut words = *at;
            #[unroll]
            for word in 0..4usize {
                let (low, high) = convert::cvt_f32x2_bf16x2(words[word]);
                words[word] = convert::cvt_f16x2_f32(low, high);
            }
            *(at as *mut u128) = whole(words);
        }
    }
}
