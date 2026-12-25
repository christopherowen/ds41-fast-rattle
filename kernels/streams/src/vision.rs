//! The vision encoder: a ViT of 32 layers, the aligner, and the rows that an image becomes.
//!
//! The paths and lines are those of ds41-fast's vision/ds41_vision_kernels.cu.

use ds41_common::{Grid, HIDDEN, difference, put, take};
use cuda_device::{
    DisjointSlice, SharedArray, convert, cuda_module, float, kernel, launch_bounds, launch_contract, thread, verify,
    warp,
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

    /// `flash_attn_noncausal_d64_kernel` (:387) and `flash_attn_noncausal_d64_sharded_kernel` (:460): each patch
    /// attends to all of them. A warp has one query, and a lane two of its values. The keys and values come 32 at a
    /// time through shared memory. The kernels differ for a query whose sum isn't above zero, which only a NaN gives:
    /// the first leaves its row as it was, and the second, with `clears`, writes zeros.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        q.len() == k.len(), q.len() == v.len(), q.len() == out.len(), patches <= 4 * grid.x, heads <= grid.y,
    ))]
    pub fn attend_patches(
        q: &[u16], k: &[u16], v: &[u16], mut out: DisjointSlice<u16, Grid>, patches: u32, heads: u32, clears: u32,
    ) {
        static mut KEYS: SharedArray<u16, 2048> = SharedArray::UNINIT;
        static mut VALUES: SharedArray<u16, 2048> = SharedArray::UNINIT;
        let _ = launch;
        let (head, patches, heads) = (thread::blockIdx_y() as usize, patches as usize, heads as usize);
        if head >= heads {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let lane = thread % 32;
        let query = thread::blockIdx_x() as usize * 4 + thread / 32;
        let first = head * patches * HEAD;
        let (mut q0, mut q1) = (0.0f32, 0.0f32);
        if query < patches {
            q0 = convert::bf16_to_f32(q[first + query * HEAD + lane]);
            q1 = convert::bf16_to_f32(q[first + query * HEAD + lane + 32]);
        }
        let mut most = f32::MIN;
        let (mut sum, mut a, mut b) = (0.0f32, 0.0f32, 0.0f32);
        let mut tile = 0usize;
        while tile < patches {
            let rows = (patches - tile).min(32);
            let mut at = thread;
            while at < rows * HEAD {
                unsafe {
                    KEYS[at] = k[first + tile * HEAD + at];
                    VALUES[at] = v[first + tile * HEAD + at];
                }
                at += 128;
            }
            thread::sync_threads();
            if query < patches {
                let mut row = 0usize;
                while row < rows {
                    let at = row * HEAD + lane;
                    let (k0, k1) = unsafe { (convert::bf16_to_f32(KEYS[at]), convert::bf16_to_f32(KEYS[at + 32])) };
                    let mut dot = q0.mul_add(k0, q1 * k1);
                    warp_sum!(dot);
                    let dot = dot * 0.125;
                    let more = most.max(dot);
                    let keep = if most == f32::MIN { 0.0 } else { (most - more).exp() };
                    let share = (dot - more).exp();
                    sum = sum.mul_add(keep, share);
                    let (v0, v1) = unsafe { (convert::bf16_to_f32(VALUES[at]), convert::bf16_to_f32(VALUES[at + 32])) };
                    a = a.mul_add(keep, share * v0);
                    b = b.mul_add(keep, share * v1);
                    most = more;
                    row += 1;
                }
            }
            thread::sync_threads();
            tile += 32;
        }
        let summed = sum > 0.0;
        if query < patches && (summed || clears != 0) {
            let by = if summed { 1.0 / sum } else { 0.0 };
            let to = (query * heads + head) * HEAD + lane;
            put!(out, to, convert::f32_to_bf16_rne(if summed { a * by } else { 0.0 }));
            put!(out, to + 32, convert::f32_to_bf16_rne(if summed { b * by } else { 0.0 }));
        }
    }
}
