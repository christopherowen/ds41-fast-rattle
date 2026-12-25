//! Copies and sums between a buffer and the mapped memory of the links. The engine launches them where it doesn't use
//! the ring, with one of up to 256 blocks for each 1024 floats. The lines are those of ds41-fast's
//! src/engine/02_comm_kernels.cuh.
//!
//! They move 16 bytes at a time, and then the up to three floats that are left.

use crate::span::{Sink, Span};
use cuda_device::{DisjointSlice, convert, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread};
use ds41_common::{Grid, Quad};

/// Four sums.
#[inline(always)]
pub fn add(a: Quad, b: Quad) -> Quad {
    let one = |a: u32, b: u32| (f32::from_bits(a) + f32::from_bits(b)).to_bits();
    Quad(one(a.0, b.0), one(a.1, b.1), one(a.2, b.2), one(a.3, b.3))
}

/// Four floats as two pairs of bf16.
#[inline(always)]
pub fn narrow(it: Quad) -> u64 {
    let one = |it: u32| convert::f32_to_bf16_rne(f32::from_bits(it)) as u64;
    one(it.0) | one(it.1) << 16 | one(it.2) << 32 | one(it.3) << 48
}

/// A bf16 as a float, with `cvt.f32.bf16`. Unlike a shift it makes a signalling NaN a quiet one.
#[inline(always)]
pub fn widen_one(it: u16) -> f32 {
    let wide: f32;
    // SAFETY: it only computes.
    unsafe { ptx_asm!("cvt.f32.bf16 %0, %1;", out("=f") wide, in("h") it, options(register_only)) };
    wide
}

/// Four bf16 as floats.
#[inline(always)]
pub fn widen(it: u64) -> Quad {
    let one = |shift: u32| widen_one((it >> shift) as u16).to_bits();
    Quad(one(0), one(16), one(32), one(48))
}

/// Copies floats.
macro_rules! copy {
    ($to:expr, $from:expr) => {{
        let (to, from) = ($to, $from);
        let n = from.len();
        let (to4, from4) = (to.cast::<Quad>(), from.cast::<Quad>());
        deal!(i in 0, n / 4 => { to4.put(i, from4.get(i)) });
        deal!(i in n / 4 * 4, n => { to.put(i, from.get(i)) });
    }};
}

/// Turns bf16 into floats.
macro_rules! copy_wide {
    ($to:expr, $from:expr) => {{
        let (to, from) = ($to, $from);
        let n = from.len();
        let (to4, from4) = (to.cast::<Quad>(), from.cast::<u64>());
        deal!(i in 0, n / 4 => { to4.put(i, widen(from4.get(i))) });
        deal!(i in n / 4 * 4, n => { to.put(i, widen_one(from.get(i))) });
    }};
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `ds41_ar_copy_f4_kernel` (line 11): copies floats.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (to.len() == from.len()))]
    pub fn copy_floats(from: &[f32], mut to: DisjointSlice<f32>) {
        let _ = launch;
        copy!(Sink::of(&mut to), Span::of(from));
    }

    /// `ds41_ar_add_mapped_f32_kernel` (line 29): the sums of two buffers.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        a.len() == to.len(), b.len() == to.len(),
    ))]
    pub fn add_floats(a: &[f32], b: &[f32], mut to: DisjointSlice<f32>) {
        let _ = launch;
        let (a, b, to) = (Span::of(a), Span::of(b), Sink::of(&mut to));
        let n = a.len();
        let (a4, b4, to4) = (a.cast::<Quad>(), b.cast::<Quad>(), to.cast::<Quad>());
        deal!(i in 0, n / 4 => { to4.put(i, add(a4.get(i), b4.get(i))) });
        deal!(i in n / 4 * 4, n => { to.put(i, a.get(i) + b.get(i)) });
    }

    /// `ds41_ar_f32_to_bf16_kernel` (line 110): rounds floats to bf16.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (to.len() == from.len()))]
    pub fn floats_to_bf16(from: &[f32], mut to: DisjointSlice<u16>) {
        let _ = launch;
        let (from, to) = (Span::of(from), Sink::of(&mut to));
        let n = from.len();
        let (from4, to4) = (from.cast::<Quad>(), to.cast::<u64>());
        deal!(i in 0, n / 4 => { to4.put(i, narrow(from4.get(i))) });
        deal!(i in n / 4 * 4, n => { to.put(i, convert::f32_to_bf16_rne(from.get(i))) });
    }

    /// `ds41_ar_bf16_to_f32_kernel` (line 134): turns bf16 into floats.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (to.len() == from.len()))]
    pub fn bf16_to_floats(from: &[u16], mut to: DisjointSlice<f32>) {
        let _ = launch;
        copy_wide!(Sink::of(&mut to), Span::of(from));
    }

    /// `ds41_ar_add_mapped_f32_to_bf16_kernel` (line 156): the sums of two buffers, rounded to bf16.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        a.len() == to.len(), b.len() == to.len(),
    ))]
    pub fn add_floats_to_bf16(a: &[f32], b: &[f32], mut to: DisjointSlice<u16>) {
        let _ = launch;
        let (a, b, to) = (Span::of(a), Span::of(b), Sink::of(&mut to));
        let n = a.len();
        let (a4, b4, to4) = (a.cast::<Quad>(), b.cast::<Quad>(), to.cast::<u64>());
        deal!(i in 0, n / 4 => { to4.put(i, narrow(add(a4.get(i), b4.get(i)))) });
        deal!(i in n / 4 * 4, n => { to.put(i, convert::f32_to_bf16_rne(a.get(i) + b.get(i))) });
    }

    /// `ds41_ar_copy_bytes_kernel` (line 185): copies bytes, by the largest of 16, 4 and 1 that both buffers are
    /// aligned to.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (to.len() == from.len()))]
    pub fn copy_bytes(from: &[u8], mut to: DisjointSlice<u8>) {
        let _ = launch;
        let (from, to) = (Span::of(from), Sink::of(&mut to));
        let n = from.len();
        let mut done = 0;
        if from.aligned(16) && to.aligned(16) {
            done = n / 16 * 16;
            let (from, to) = (from.cast::<Quad>(), to.cast::<Quad>());
            deal!(i in 0, n / 16 => { to.put(i, from.get(i)) });
        } else if from.aligned(4) && to.aligned(4) {
            done = n / 4 * 4;
            let (from, to) = (from.cast::<u32>(), to.cast::<u32>());
            deal!(i in 0, n / 4 => { to.put(i, from.get(i)) });
        }
        deal!(i in done, n => { to.put(i, from.get(i)) });
    }

    /// `ds41_ar_copy3_f4_kernel` (line 212): copies three buffers of floats, one for each row of blocks.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        to0.len() == from0.len(), to1.len() == from1.len(), to2.len() == from2.len(), 3 <= grid.y,
    ))]
    pub fn copy_three(
        from0: &[f32], from1: &[f32], from2: &[f32],
        mut to0: DisjointSlice<f32, Grid>, mut to1: DisjointSlice<f32, Grid>, mut to2: DisjointSlice<f32, Grid>,
    ) {
        let _ = launch;
        let (to, from) = match thread::blockIdx_y() {
            0 => (Sink::of(&mut to0), Span::of(from0)),
            1 => (Sink::of(&mut to1), Span::of(from1)),
            _ => (Sink::of(&mut to2), Span::of(from2)),
        };
        copy!(to, from);
    }

    /// `ds41_ar_unpack3_from_rx_kernel<true>` (line 300): `copy_three` for bf16 that become floats. `<false>` is
    /// `copy_three` itself.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1), requires = (
        to0.len() == from0.len(), to1.len() == from1.len(), to2.len() == from2.len(), 3 <= grid.y,
    ))]
    pub fn widen_three(
        from0: &[u16], from1: &[u16], from2: &[u16],
        mut to0: DisjointSlice<f32, Grid>, mut to1: DisjointSlice<f32, Grid>, mut to2: DisjointSlice<f32, Grid>,
    ) {
        let _ = launch;
        let (to, from) = match thread::blockIdx_y() {
            0 => (Sink::of(&mut to0), Span::of(from0)),
            1 => (Sink::of(&mut to1), Span::of(from1)),
            _ => (Sink::of(&mut to2), Span::of(from2)),
        };
        copy_wide!(to, from);
    }

    /// `ds41_ar_add4_and_bcast3_kernel<false>` (line 238): adds what three ranks sent to this one's `sum`, and puts the
    /// result into the three send buffers too. The order is (rank 0 + rank 1) + (rank 2 + rank 3) on every rank, so
    /// `mate` is from the other rank of this one's pair.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        mate.len() == sum.len(), far0.len() == sum.len(), far1.len() == sum.len(),
        send0.len() == sum.len(), send1.len() == sum.len(), send2.len() == sum.len(),
    ))]
    pub fn add_four(
        mate: &[f32], far0: &[f32], far1: &[f32], mut sum: DisjointSlice<f32>,
        mut send0: DisjointSlice<f32>, mut send1: DisjointSlice<f32>, mut send2: DisjointSlice<f32>,
    ) {
        let _ = launch;
        let (mate, far0, far1, sum) = (Span::of(mate), Span::of(far0), Span::of(far1), Sink::of(&mut sum));
        let send = [Sink::of(&mut send0), Sink::of(&mut send1), Sink::of(&mut send2)];
        let n = mate.len();
        {
            let (mate, far0, far1) = (mate.cast::<Quad>(), far0.cast::<Quad>(), far1.cast::<Quad>());
            let sum = sum.cast::<Quad>();
            let send = [send[0].cast::<Quad>(), send[1].cast::<Quad>(), send[2].cast::<Quad>()];
            deal!(i in 0, n / 4 => {
                let it = add(add(sum.get(i), mate.get(i)), add(far0.get(i), far1.get(i)));
                sum.put(i, it);
                send[0].put(i, it);
                send[1].put(i, it);
                send[2].put(i, it);
            });
        }
        deal!(i in n / 4 * 4, n => {
            let it = (sum.get(i) + mate.get(i)) + (far0.get(i) + far1.get(i));
            sum.put(i, it);
            send[0].put(i, it);
            send[1].put(i, it);
            send[2].put(i, it);
        });
    }

    /// `ds41_ar_add4_and_bcast3_kernel<true>` (line 238): `add_four`, but it sends the sums as bf16.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    // Any grid: the blocks go round until all is done.
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        mate.len() == sum.len(), far0.len() == sum.len(), far1.len() == sum.len(),
        send0.len() == sum.len(), send1.len() == sum.len(), send2.len() == sum.len(),
    ))]
    pub fn add_four_send_bf16(
        mate: &[f32], far0: &[f32], far1: &[f32], mut sum: DisjointSlice<f32>,
        mut send0: DisjointSlice<u16>, mut send1: DisjointSlice<u16>, mut send2: DisjointSlice<u16>,
    ) {
        let _ = launch;
        let (mate, far0, far1, sum) = (Span::of(mate), Span::of(far0), Span::of(far1), Sink::of(&mut sum));
        let send = [Sink::of(&mut send0), Sink::of(&mut send1), Sink::of(&mut send2)];
        let n = mate.len();
        {
            let (mate, far0, far1) = (mate.cast::<Quad>(), far0.cast::<Quad>(), far1.cast::<Quad>());
            let sum = sum.cast::<Quad>();
            let send = [send[0].cast::<u64>(), send[1].cast::<u64>(), send[2].cast::<u64>()];
            deal!(i in 0, n / 4 => {
                let it = add(add(sum.get(i), mate.get(i)), add(far0.get(i), far1.get(i)));
                sum.put(i, it);
                let it = narrow(it);
                send[0].put(i, it);
                send[1].put(i, it);
                send[2].put(i, it);
            });
        }
        deal!(i in n / 4 * 4, n => {
            let it = (sum.get(i) + mate.get(i)) + (far0.get(i) + far1.get(i));
            sum.put(i, it);
            let it = convert::f32_to_bf16_rne(it);
            send[0].put(i, it);
            send[1].put(i, it);
            send[2].put(i, it);
        });
    }

    /// `ds41_bound_padded_rows_kernel` (src/engine/03_host_runtime.cuh:561): zeros the rows past the first `rows`, a
    /// block for each.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        rows.len() == 1, out.len() <= width * grid.x,
    ))]
    pub fn clear_unused_rows(rows: &[i32], mut out: DisjointSlice<f32>, width: u32) {
        let _ = launch;
        let (row, width) = (thread::blockIdx_x() as usize, width as usize);
        if (row + 1) * width > out.len() || (row as i32) < rows[0] {
            return;
        }
        let out = Sink::of(&mut out);
        let mut at = thread::threadIdx_x() as usize;
        while at < width {
            out.put(row * width + at, 0.0);
            at += 256;
        }
    }
}
