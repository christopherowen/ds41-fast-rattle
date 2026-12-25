//! Layers whose columns are shared out among the ranks: each multiplies its own, and `join` puts what they gather next
//! to each other. The lines are those of ds41-fast's include/ds41_sharded_reads.cuh. Its launches of the joins give up
//! to 48 blocks a chunk of 8 bf16 for each thread, and all widths are multiples of 8, so they have only its path for
//! whole chunks.

use crate::span::{Sink, Span};
use cuda_device::{DisjointSlice, SharedArray, convert, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm};
use cuda_device::{thread, wmma};
use ds41_common::{HIDDEN, NOTHING, Quad, put};

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `rt_unpack_rowshard_bf16` (line 545): `gathered` has `rows` rows of `width` chunks from each rank in turn, and
    /// `out` gets rows with the four parts side by side.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        gathered.len() == 4 * rows * width, out.len() == 4 * rows * width,
    ))]
    pub fn join_rows(gathered: &[Quad], mut out: DisjointSlice<Quad>, rows: u32, width: u32) {
        let _ = launch;
        let (gathered, out) = (Span::of(gathered), Sink::of(&mut out));
        deal!(i in 0, (4 * rows * width) as usize => {
            let at = i as u32;
            let (row, rest) = (at / (4 * width), at % (4 * width));
            let (rank, column) = (rest / width, rest % width);
            out.put(i, gathered.get(((rank * rows + row) * width + column) as usize));
        });
    }

    /// `rt_unpack_qkv_ag_bf16` (line 468): each rank gathered `rows` rows of `q_width` chunks and then as many of
    /// `kv_width`. `q` and `kv` get rows with the four parts side by side.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        q.len() == 4 * rows * q_width, kv.len() == 4 * rows * kv_width, gathered.len() == q.len() + kv.len(),
    ))]
    pub fn join_q_and_kv(
        gathered: &[Quad], mut q: DisjointSlice<Quad>, mut kv: DisjointSlice<Quad>, rows: u32, q_width: u32,
        kv_width: u32,
    ) {
        let _ = launch;
        let (gathered, q, kv) = (Span::of(gathered), Sink::of(&mut q), Sink::of(&mut kv));
        let (q_part, kv_part) = (rows * q_width, rows * kv_width);
        let part = q_part + kv_part;
        deal!(i in 0, (4 * part) as usize => {
            let at = i as u32;
            if at < 4 * q_part {
                let (rank, rest) = (at / q_part, at % q_part);
                let (row, column) = (rest / q_width, rest % q_width);
                let it = gathered.get((rank * part + rest) as usize);
                q.put(((row * 4 + rank) * q_width + column) as usize, it);
            } else {
                let at = at - 4 * q_part;
                let (rank, rest) = (at / kv_part, at % kv_part);
                let (row, column) = (rest / kv_width, rest % kv_width);
                let it = gathered.get((rank * part + q_part + rest) as usize);
                kv.put(((row * 4 + rank) * kv_width + column) as usize, it);
            }
        });
    }
}

/// Loads 16 bytes that the second-level cache may drop first, because they are read once.
#[inline(always)]
fn load_once(from: &Quad, policy: u64) -> Quad {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: it reads the element.
    unsafe {
        ptx_asm!("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;", out("=r") a, out("=r") b, out("=r") c,
            out("=r") d, in("l") from as *const Quad, in("l") policy);
    }
    Quad(a, b, c, d)
}

/// `rt_fused_qkv_shard_mxfp8_kernel` (line 208): up to `$rows` rows of activations in e4m3 times this rank's columns of
/// two weights, `q_width` columns from row `q_first` of `q` on, and `kv_width` from row `kv_first` of `kv` on. Both
/// widths and both first rows are multiples of 32. A block multiplies `$columns` columns of one of them, `$step` scales
/// of 32 inner elements at a time. `out` gets the bf16 of the first weight for all rows, and then those of the second.
macro_rules! multiply_q_and_kv {
    ($name:ident, $threads:literal, $rows:literal, $columns:literal, $step:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds($threads, 4)]
            #[launch_contract(domain = 1, coordinates = u32, block = ($threads, 1, 1), requires = (
                16 * x.len() == 5120 * rows, 32 * x_scales.len() == 5120 * rows,
                2 * out.len() == rows * (q_width + kv_width), rows <= $rows, q_width + kv_width <= $columns * grid.x,
            ))]
            pub fn $name(
                x: &[Quad], x_scales: &[u8], q: &[Quad], q_scales: &[u8], kv: &[Quad], kv_scales: &[u8],
                mut out: DisjointSlice<u32>, rows: u32, q_width: u32, kv_width: u32, q_first: u32, kv_first: u32,
            ) {
                // Each row of `X` and of `W` has its 16 bytes in another order, so that the threads read other banks.
                static mut X: SharedArray<Quad, { $rows * 2 * $step }, 16> = SharedArray::UNINIT;
                static mut W: SharedArray<Quad, { $columns * 2 * $step }, 16> = SharedArray::UNINIT;
                static mut X_SCALES: SharedArray<u8, { $rows * $step }> = SharedArray::UNINIT;
                static mut W_SCALES: SharedArray<u8, { $columns / 8 * $step }> = SharedArray::UNINIT;
                const PARTS: usize = 2 * $step;
                const SCALES: usize = HIDDEN / 32;
                let _ = launch;
                let (rows, q_width, kv_width) = (rows as usize, q_width as usize, kv_width as usize);
                let column = thread::blockIdx_x() as usize * $columns;
                if rows == 0 || column >= q_width + kv_width {
                    return;
                }
                let second = column >= q_width;
                let (w, scales) = if second { (kv, kv_scales) } else { (q, q_scales) };
                let (column, width, to) =
                    if second { (column - q_width, kv_width, rows * q_width) } else { (column, q_width, 0) };
                let from = column + if second { kv_first } else { q_first } as usize;

                let me = thread::threadIdx_x() as usize;
                let (warp, lane) = (me / 32, me % 32);
                let (down, across) = (warp / ($columns / 8), warp % ($columns / 8));
                let (g, t) = (lane / 4, lane % 4);
                let policy: u64;
                // SAFETY: it only makes a number.
                unsafe { ptx_asm!("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;", out("=l") policy) };

                // Rows past the end.
                let mut i = rows * PARTS + me;
                while i < $rows * PARTS {
                    unsafe { X[i] = NOTHING };
                    i += $threads;
                }
                let mut i = rows * $step + me;
                while i < $rows * $step {
                    unsafe { X_SCALES[i] = 127 };
                    i += $threads;
                }

                let mut sums = [0.0f32; 4];
                let mut at = 0;
                while at < SCALES {
                    let mut i = me;
                    while i < rows * PARTS {
                        let (row, part) = (i / PARTS, i % PARTS);
                        unsafe { X[row * PARTS + (part ^ row % 8)] = x[row * (HIDDEN / 16) + 2 * at + part] };
                        i += $threads;
                    }
                    let mut i = me;
                    while i < rows * $step {
                        unsafe { X_SCALES[i] = x_scales[i / $step * SCALES + at + i % $step] };
                        i += $threads;
                    }
                    let mut row = me / 16;
                    while row < $columns {
                        let mut part = me % 16;
                        while part < PARTS {
                            let it = load_once(&w[(from + row) * (HIDDEN / 16) + 2 * at + part], policy);
                            unsafe { W[row * PARTS + (part ^ row % 8)] = it };
                            part += 16;
                        }
                        row += $threads / 16;
                    }
                    if me < $columns / 8 * $step {
                        let it = scales[(from + me / $step * 8) / 32 * SCALES + at + me % $step];
                        unsafe { W_SCALES[me] = it };
                    }
                    thread::sync_threads();

                    let (row, of_w) = (down * 16 + lane % 16, across * 8 + g);
                    let x_scale = (down * 16 + g + t % 2 * 8) * $step;
                    let mut k = 0;
                    while k < $step {
                        // SAFETY: the 16 bytes are in the arrays, and nobody writes them before the next barrier.
                        let (a, b) = unsafe {
                            let a = &raw const X[row * PARTS + (2 * k + lane / 16 ^ row % 8)];
                            let b0 = &raw const W[of_w * PARTS + (2 * k ^ of_w % 8)];
                            let b1 = &raw const W[of_w * PARTS + (2 * k + 1 ^ of_w % 8)];
                            (wmma::ldmatrix_x4(a.cast()), [*b0.cast::<u32>().add(t), *b1.cast::<u32>().add(t)])
                        };
                        let of_a = unsafe { X_SCALES[x_scale + k] } as u32;
                        let of_b = unsafe { W_SCALES[across * $step + k] } as u32;
                        // SAFETY: all lanes of the warp get here.
                        sums = unsafe { wmma::mma_m16n8k32_mxf8f6f4_f32_e4m3_e4m3(sums, a, b, of_a, 0, 0, of_b, 0, 0) };
                        k += 1;
                    }
                    thread::sync_threads();
                    at += $step;
                }

                let (row, column) = (down * 16 + g, column + across * 8 + 2 * t);
                if row < rows {
                    put!(out, (to + row * width + column) / 2, convert::cvt_bf16x2_f32(sums[0], sums[1]));
                }
                if row + 8 < rows {
                    put!(out, (to + (row + 8) * width + column) / 2, convert::cvt_bf16x2_f32(sums[2], sums[3]));
                }
            }
        }
    };
}
multiply_q_and_kv!(multiply_q_and_kv_16, 32, 16, 8, 16);
multiply_q_and_kv!(multiply_q_and_kv_16_wide, 64, 16, 16, 16);
multiply_q_and_kv!(multiply_q_and_kv_32, 128, 32, 16, 8);
