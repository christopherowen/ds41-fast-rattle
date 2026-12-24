//! ds41-fast's first kernels in Rust, and their check.
//!
//! - `act_quant_mxfp8` ports `ds41_act_quant_mxfp8_kernel`: e4m3 activations with a ue8m0 scale for
//!   each 32 of them.
//! - `mxfp8_mxfp4_tile` ports the step at the centre of the MoE kernels: `dev_expand_8fp4_to_mxf8f6f4_b`,
//!   and then `dev_mma_m16n8k32_e4m3_e2m1`, on one 16 x 8 tile of 32 inner elements.
//! - `slots` has the kernels that copy and check a slot's state.
//! - `small` has small ones of the embedding, the quantizers and the MoE router.
//! - `mhc` has the four streams' mixes, before and after a layer.
//! - `head` has the choice of a token from the logits, and the checks of them.
//!
//! `check` compares each with a reference on the CPU, bit for bit. With a folder it also writes the inputs and outputs
//! there, for `tests/kernel_parity.cu` to compare with the C++ kernels.

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, DeviceCopy, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, convert, cuda_module, kernel, launch_bounds, launch_contract, prmt, thread, verify, warp,
    wmma,
};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;

pub mod head;
pub mod mhc;
pub mod slots;
pub mod small;

ds41_common::programs! {
    first = kernels,
    head = head::kernels,
    mhc = mhc::kernels,
    mix_and_norm = mhc::mix_and_norm,
    mix_and_norm_early = mhc::mix_and_norm_early,
    slots = slots::kernels,
    small = small::kernels,
}

/// Four words that the GPU loads and stores at once, which it does only for elements aligned to 16 bytes.
/// Lean takes a kernel that copies or writes a whole one. One that reads a field looks to it like a cast, so
/// the kernels that do take `u128`.
#[repr(C, align(16))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Quad(pub u32, pub u32, pub u32, pub u32);

impl Quad {
    /// From a chunk of four.
    fn of(words: &[u32]) -> Self {
        Self(words[0], words[1], words[2], words[3])
    }
}

/// Threads in a block of `act_quant_mxfp8`: 4 warps.
const QUANT_BLOCK: u32 = 128;
/// Threads in a block of `mxfp8_mxfp4_tile`: 1 warp.
const TILE_BLOCK: u32 = 32;

// `requires` relates the buffers' lengths, and the host checks it once for each launch. With `verify`,
// Lean proves from it that no access is out of bounds, and the compiler drops the checks that Rust
// adds. Every lane runs every shuffle and `mma`. A lane past the end works on zeros and writes nothing.
#[cuda_module]
pub mod kernels {
    use super::*;

    /// The least ue8m0 scale that brings `amax` within e4m3's 448: its exponent, rounded up.
    ///
    /// The C++ also guards exponents of 0 and 254. No `amax` gives either, as `check_scale` tests, and
    /// each branch here would double the paths that Lean follows.
    #[inline(always)]
    pub fn scale_for(amax: f32) -> u32 {
        ((amax.max(1e-4) * (1.0 / 448.0)).to_bits() + 0x7F_FFFF) >> 23
    }

    /// One over a ue8m0 scale.
    #[inline(always)]
    pub fn inverse(scale: u32) -> f32 {
        f32::from_bits((if scale >= 254 { 1 } else { 254 - scale }) << 23)
    }

    /// One warp quantizes 32 values, and its first lane writes their scale.
    ///
    /// Lean proves the reads and writes. `writes_all_elems` takes it too long here, so that each value
    /// is written rests on `check_quantizer`.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (128, 1, 1),
        requires = (input.len() >= fp8.len(), fp8.len() == 32 * scales.len(), fp8.len() <= 128 * grid.x),
    )]
    #[verify(no_oob_idx(input, fp8), disjoint_writes(fp8), uniform_barriers)]
    pub fn act_quant_mxfp8(
        input: &[f32],
        mut fp8: DisjointSlice<u8>,
        mut scales: DisjointSlice<u8, thread::WarpIndex>,
    ) {
        let thread = thread::index_1d();
        let at = thread.get();
        let value = if at < fp8.len() { input[at] } else { 0.0 };
        let scale = scale_for(warp::reduce_max_f32(value.abs()));
        let scaled = (value * inverse(scale)).min(448.0).max(-448.0);
        let code = convert::cvt_rn_satfinite_e4m3x2_f32(scaled, scaled) as u8;
        if let Some(slot) = fp8.get_mut(thread) {
            *slot = code;
        }
        if let Some(warp) = thread::warp_index()
            && let Some(slot) = scales.get_mut(warp)
        {
            *slot = scale as u8;
        }
    }

    /// One warp multiplies one tile. Each lane has 4 words of A, 8 packed e2m1 values of B, and the
    /// scales that the instruction reads from it, and writes 4 sums.
    ///
    /// Lean proves that every access is in bounds, that each lane alone writes its sums and none is
    /// left out, and that all 32 lanes run the `mma`. So it needs no `unsafe` and no bounds checks.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(
        domain = 1,
        coordinates = u32,
        block = (32, 1, 1),
        requires = (
            a.len() == b_packed.len(),
            scale_a.len() == b_packed.len(),
            scale_b.len() == b_packed.len(),
            out.len() == b_packed.len(),
        ),
    )]
    #[verify(
        no_oob_idx(a, b_packed, scale_a, scale_b, out),
        disjoint_writes(out),
        writes_all_elems(out),
        uniform_barriers,
    )]
    pub fn mxfp8_mxfp4_tile(
        a: &[[u32; 4]],
        b_packed: &[u32],
        scale_a: &[u32],
        scale_b: &[u32],
        out: &mut [[f32; 4]],
    ) {
        let thread = thread::index_1d_u32(launch);
        let lane = thread.get() as usize;
        let (words, packed, of_a, of_b) = if lane < b_packed.len() {
            (a[lane], b_packed[lane], scale_a[lane], scale_b[lane])
        } else {
            ([0; 4], 0, 0, 0)
        };
        // Each e2m1 value goes into bits 2 to 5 of a byte.
        let low = (packed & 0x0F0F_0F0F) << 2;
        let high = (packed & 0xF0F0_F0F0) >> 2;
        let b = [prmt::prmt(low, high, 0x5140), prmt::prmt(low, high, 0x7362)];
        let sum = wmma::mma_m16n8k32_mxf8f6f4_f32_e4m3_e2m1([0.0; 4], words, b, of_a, 0, 0, of_b, 0, 0);
        if lane < out.len() {
            out[lane] = sum;
        }
    }
}

/// xorshift64*, so that each run has the same inputs.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    fn below(&mut self, limit: u32) -> u32 {
        self.next() % limit
    }
}

/// e4m3 of a value from -448 to 448, rounding to nearest and ties to even.
fn e4m3(value: f32) -> u8 {
    let sign = if value.is_sign_negative() { 0x80 } else { 0 };
    let bits = value.abs().to_bits();
    let exponent = (bits >> 23) as i32 - 127;
    if exponent < -6 {
        return sign | (value.abs() * 512.0).round_ties_even() as u8;
    }
    let (kept, rest) = ((bits >> 20) & 7, bits & 0xF_FFFF);
    let up = rest > 0x8_0000 || (rest == 0x8_0000 && kept & 1 == 1);
    sign | ((((exponent + 7) as u32) << 3) + kept + up as u32) as u8
}

/// The value of an e4m3 code that is no NaN.
fn of_e4m3(code: u8) -> f32 {
    let (exponent, rest) = ((code >> 3 & 15) as i32, (code & 7) as f32);
    let size = if exponent == 0 { rest / 512.0 } else { (1.0 + rest / 8.0) * 2.0f32.powi(exponent - 7) };
    if code & 0x80 == 0 { size } else { -size }
}

/// Four words as one number.
fn join(words: &[u32]) -> u128 {
    words.iter().rev().fold(0, |all, &word| all << 32 | word as u128)
}

fn float(bf16: u16) -> f32 {
    f32::from_bits((bf16 as u32) << 16)
}

/// bf16 of a value that is no NaN, rounding to nearest and ties to even.
fn bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits >> 16) + ((bits & 0xFFFF) + (bits >> 16 & 1) > 0x8000) as u32) as u16
}

/// What the checks of `slots` and `small` share: random inputs, the folder and the result so far.
struct Check<'a> {
    stream: Arc<CudaStream>,
    folder: Option<&'a Path>,
    random: Random,
    passed: bool,
}

/// A value as its bytes in memory.
trait Plain: DeviceCopy {
    fn put(self, bytes: &mut Vec<u8>);
}

macro_rules! plain {
    ($($number:ty)+) => {
        $(impl Plain for $number {
            fn put(self, bytes: &mut Vec<u8>) {
                bytes.extend(self.to_le_bytes());
            }
        })+
    };
}

plain!(u8 u16 u32 u64 u128 f32 f64);

impl Plain for Quad {
    fn put(self, bytes: &mut Vec<u8>) {
        [self.0, self.1, self.2, self.3].into_iter().for_each(|word| word.put(bytes));
    }
}

impl Plain for slots::Candidate {
    fn put(self, bytes: &mut Vec<u8>) {
        self.0.put(bytes);
        self.1.put(bytes);
        self.2.put(bytes);
    }
}

fn plain_bytes<T: Plain>(values: &[T]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(size_of_val(values));
    values.iter().for_each(|value| value.put(&mut bytes));
    bytes
}

impl Check<'_> {
    fn words(&mut self, count: usize) -> Vec<u32> {
        (0..count).map(|_| self.random.next()).collect()
    }

    fn halves(&mut self, count: usize) -> Vec<u16> {
        (0..count).map(|_| self.random.next() as u16).collect()
    }

    fn longs(&mut self, count: usize) -> Vec<u64> {
        (0..count).map(|_| (self.random.next() as u64) << 32 | self.random.next() as u64).collect()
    }

    fn quads(&mut self, count: usize) -> Vec<Quad> {
        self.words(4 * count).chunks(4).map(Quad::of).collect()
    }

    fn write(&self, name: &str, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
        self.folder.map_or(Ok(()), |folder| Ok(std::fs::write(folder.join(name), bytes)?))
    }

    /// Puts an input on the GPU and in the folder.
    fn give<T: Plain>(&self, name: &str, values: &[T]) -> Result<DeviceBuffer<T>, Box<dyn Error>> {
        self.write(name, &plain_bytes(values))?;
        Ok(DeviceBuffer::from_host(&self.stream, values)?)
    }

    /// Compares an output with the CPU's byte for byte, and puts it in the folder.
    fn same<T: Plain>(&mut self, name: &str, on_gpu: &DeviceBuffer<T>, expected: &[T]) -> Result<(), Box<dyn Error>> {
        let (got, expected) = (plain_bytes(&on_gpu.to_host_vec(&self.stream)?), plain_bytes(expected));
        let wrong = got.iter().zip(&expected).filter(|(one, other)| one != other).count();
        println!("{name}: {} bytes, {wrong} differ from the CPU's", got.len());
        self.passed &= wrong == 0 && got.len() == expected.len();
        self.write(name, &got)
    }

    /// The same for numbers that depend on a logarithm or an exponential, whose last bits differ between the
    /// libraries of the GPU and the CPU. `tests/kernel_parity.cu` still compares their bytes with the C++ kernel's.
    fn near<T: Plain + Into<f64>>(
        &mut self, name: &str, on_gpu: &DeviceBuffer<T>, expected: &[T], error: f64,
    ) -> Result<(), Box<dyn Error>> {
        let got = on_gpu.to_host_vec(&self.stream)?;
        let far = |&(&one, &other): &(&T, &T)| {
            let (one, other): (f64, f64) = (one.into(), other.into());
            one != other && !((one - other).abs() <= error * other.abs())
        };
        let wrong = got.iter().zip(expected).filter(far).count();
        println!("{name}: {} numbers, {wrong} not within {error} of the CPU's", got.len());
        self.passed &= wrong == 0 && got.len() == expected.len();
        self.write(name, &plain_bytes(&got))
    }
}

/// The scale by the C++ kernel's rule.
fn scale_of(amax: f32) -> u32 {
    let bits = (amax.max(1e-4) * (1.0 / 448.0)).to_bits();
    let mut exponent = (bits >> 23) & 0xFF;
    if bits & 0x7F_FFFF != 0 && exponent < 254 {
        exponent += 1;
    }
    exponent.max(1)
}

/// The kernel's shorter rule against the C++ one, on every `amax` from the least that matters up.
fn check_scale() -> bool {
    let wrong = (1e-4f32.to_bits()..=f32::INFINITY.to_bits())
        .map(f32::from_bits)
        .filter(|&amax| kernels::scale_for(amax) != scale_of(amax))
        .count();
    println!("scale_for: {wrong} inputs differ from the C++ rule");
    wrong == 0
}

/// What `act_quant_mxfp8` should give for one block of 32.
fn quantized(block: &[f32]) -> (Vec<u8>, u8) {
    let scale = scale_of(block.iter().fold(0.0f32, |most, it| most.max(it.abs())));
    let inverse = f32::from_bits((if scale >= 254 { 1 } else { 254 - scale }) << 23);
    (block.iter().map(|it| e4m3((it * inverse).min(448.0).max(-448.0))).collect(), scale as u8)
}

fn bytes<T: Copy>(values: &[T], each: impl Fn(T) -> Vec<u8>) -> Vec<u8> {
    values.iter().flat_map(|&it| each(it)).collect()
}

fn check_quantizer(ctx: &Arc<CudaContext>, folder: Option<&Path>) -> Result<bool, Box<dyn Error>> {
    const ROWS: usize = 257;
    const COLS: usize = 5120;
    let mut random = Random(0x1214);
    let mut input: Vec<f32> = (0..ROWS * COLS)
        .map(|at| {
            // Each block has its own range, from far below the least scale to far above.
            let range = f32::from_bits(((90 + (at as u32 / 32 * 7) % 90) << 23) | 0x1_2345);
            (random.next() as f32 / u32::MAX as f32 * 2.0 - 1.0) * range
        })
        .collect();
    for (at, special) in [0.0, -0.0, f32::MIN_POSITIVE, 448.0, -448.0, 449.0, 1e-4, f32::MAX].into_iter().enumerate() {
        input[at * 32 + at] = special;
    }
    input[8 * 32..9 * 32].fill(0.0);

    let stream = ctx.default_stream();
    // SAFETY: the module is the one built from this file's `kernels`.
    let module = unsafe { kernels::load(ctx) }?;
    let device_input = DeviceBuffer::from_host(&stream, &input)?;
    let mut fp8 = DeviceBuffer::<u8>::zeroed(&stream, ROWS * COLS)?;
    let mut scales = DeviceBuffer::<u8>::zeroed(&stream, ROWS * COLS / 32)?;
    let shape = LaunchConfig1D::new((ROWS * COLS).div_ceil(QUANT_BLOCK as usize) as u32, QUANT_BLOCK, 0);
    let launch = module.prepare_act_quant_mxfp8(shape)?;
    module.act_quant_mxfp8(&stream, &launch, &device_input, &mut fp8, &mut scales)?;
    let (fp8, scales) = (fp8.to_host_vec(&stream)?, scales.to_host_vec(&stream)?);

    let mut wrong = 0;
    for (block, values) in input.chunks(32).enumerate() {
        let (codes, scale) = quantized(values);
        wrong += (scales[block] != scale) as usize;
        wrong += codes.iter().zip(&fp8[block * 32..]).filter(|(one, other)| one != other).count();
    }
    println!("act_quant_mxfp8: {} values, {wrong} differ from the CPU's", fp8.len() + scales.len());
    if let Some(folder) = folder {
        std::fs::write(folder.join("quant.input"), bytes(&input, |it| it.to_le_bytes().to_vec()))?;
        std::fs::write(folder.join("quant.fp8"), &fp8)?;
        std::fs::write(folder.join("quant.scales"), &scales)?;
    }
    Ok(wrong == 0)
}

fn check_tile(ctx: &Arc<CudaContext>, folder: Option<&Path>) -> Result<bool, Box<dyn Error>> {
    const TILES: usize = 4096;
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut random = Random(0x41);
    let (mut a, mut b) = (vec![[0u32; 4]; TILES * 32], vec![0u32; TILES * 32]);
    let (mut scale_a, mut scale_b) = (vec![0u32; TILES * 32], vec![0u32; TILES * 32]);
    let mut expected = vec![0.0f32; TILES * 128];
    for tile in 0..TILES {
        // Small integers and one scale to a row or a column keep each sum exact, so its order can't matter.
        let left: Vec<i32> = (0..16 * 32).map(|_| random.below(17) as i32 - 8).collect();
        let right: Vec<u32> = (0..32 * 8).map(|_| random.below(16)).collect();
        let of_row: Vec<u32> = (0..16).map(|_| 117 + random.below(21)).collect();
        let of_col: Vec<u32> = (0..8).map(|_| 117 + random.below(21)).collect();
        for lane in 0..32 {
            let (group, place, at) = (lane / 4, lane % 4, tile * 32 + lane);
            for byte in 0..16 {
                let row = group + if (byte / 4) % 2 == 0 { 0 } else { 8 };
                let k = place * 4 + byte % 4 + if byte >= 8 { 16 } else { 0 };
                a[at][byte / 4] |= (e4m3(left[row * 32 + k] as f32) as u32) << (8 * (byte % 4));
            }
            for value in 0..8 {
                let k = place * 4 + value % 4 + if value >= 4 { 16 } else { 0 };
                b[at] |= right[k * 8 + group] << (4 * value);
            }
            scale_a[at] = of_row[if place % 2 == 0 { group } else { group + 8 }];
            scale_b[at] = of_col[group];
            for element in 0..4 {
                let row = group + if element < 2 { 0 } else { 8 };
                let col = place * 2 + element % 2;
                let sum: f32 = (0..32)
                    .map(|k| {
                        let code = right[k * 8 + col];
                        let value = E2M1[code as usize & 7];
                        left[row * 32 + k] as f32 * if code & 8 == 0 { value } else { -value }
                    })
                    .sum();
                let power = of_row[row] as i32 + of_col[col] as i32 - 254;
                expected[at * 4 + element] = sum * 2.0f32.powi(power);
            }
        }
    }

    let stream = ctx.default_stream();
    // SAFETY: the module is the one built from this file's `kernels`.
    let module = unsafe { kernels::load(ctx) }?;
    let mut out = DeviceBuffer::<[f32; 4]>::zeroed(&stream, TILES * 32)?;
    let launch = module.prepare_mxfp8_mxfp4_tile(LaunchConfig1D::new(TILES as u32, TILE_BLOCK, 0))?;
    let (on_a, on_b) = (DeviceBuffer::from_host(&stream, &a)?, DeviceBuffer::from_host(&stream, &b)?);
    let (on_sa, on_sb) = (DeviceBuffer::from_host(&stream, &scale_a)?, DeviceBuffer::from_host(&stream, &scale_b)?);
    module.mxfp8_mxfp4_tile(&stream, &launch, &on_a, &on_b, &on_sa, &on_sb, &mut out)?;
    let out = out.to_host_vec(&stream)?.into_flattened();
    // `==` lets a zero have either sign, since the CPU's sum starts from another zero.
    let wrong = out.iter().zip(&expected).filter(|(one, other)| one != other).count();
    println!("mxfp8_mxfp4_tile: {} elements, {wrong} differ from the CPU's", out.len());
    if let Some(folder) = folder {
        std::fs::write(folder.join("tile.a"), bytes(a.as_flattened(), |it| it.to_le_bytes().to_vec()))?;
        for (name, words) in [("tile.b", &b), ("tile.scale_a", &scale_a), ("tile.scale_b", &scale_b)] {
            std::fs::write(folder.join(name), bytes(words, |it| it.to_le_bytes().to_vec()))?;
        }
        std::fs::write(folder.join("tile.out"), bytes(&out, |it| it.to_bits().to_le_bytes().to_vec()))?;
    }
    Ok(wrong == 0)
}

/// Runs every kernel of this crate on the GPU and compares it with the CPU's reference.
pub fn check(folder: Option<&Path>) -> Result<(), Box<dyn Error>> {
    let scales_agree = check_scale();
    let ctx = CudaContext::new(0)?;
    let version = ctx.compute_capability()?;
    if !matches!(version, (12, 0 | 1)) {
        return Err(format!("the tile needs sm_120 or sm_121, and this GPU is sm_{}{}", version.0, version.1).into());
    }
    let mut check = Check { stream: ctx.default_stream(), folder, random: Random(0x35), passed: true };
    slots::check(&ctx, &mut check)?;
    small::check(&ctx, &mut check)?;
    mhc::check(&ctx, &mut check)?;
    head::check(&ctx, &mut check)?;
    let passed = [scales_agree, check_quantizer(&ctx, folder)?, check_tile(&ctx, folder)?, check.passed];
    if passed.contains(&false) { Err("a kernel differs".into()) } else { Ok(()) }
}
