//! What cuda_device lacks.

use cuda_device::bf16x2::Bf16x2;
use cuda_device::prmt::prmt;
use cuda_device::{float, ptx_asm};

/// A product that LLVM doesn't fuse with the sum it goes into, but that ptxas may, as nvcc leaves it: neither names a
/// rounding mode. It fuses a product with only one use. `float::mul_rn_f32` is for those that it leaves apart.
#[inline(always)]
pub fn times(a: f32, b: f32) -> f32 {
    let it: f32;
    unsafe { ptx_asm!("mul.f32 %0, %1, %2;", out("=f") it, in("f") a, in("f") b, options(register_only)) };
    it
}

/// The same for f64.
#[inline(always)]
pub fn times_f64(a: f64, b: f64) -> f64 {
    let it: f64;
    unsafe { ptx_asm!("mul.f64 %0, %1, %2;", out("=d") it, in("d") a, in("d") b, options(register_only)) };
    it
}

/// Repeats a block for each number. The number is a constant, so that the arrays it indexes stay in registers.
macro_rules! each {
    ($i:ident in [$($n:literal)*] $body:block) => {
        $({
            #[allow(dead_code)]
            const $i: usize = $n;
            $body
        })*
    };
}

/// A hint for `load_16`: the L2 cache may drop the line first, because it is read once.
#[inline(always)]
pub fn evict_first() -> u64 {
    let policy: u64;
    unsafe { ptx_asm!("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;", out("=l") policy) };
    policy
}

/// Loads 16 bytes with a hint.
#[inline(always)]
pub fn load_16(from: &u128, policy: u64) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") from as *const u128 as u64, in("l") policy,
        )
    };
    [a, b, c, d]
}

/// Loads two words with a hint.
#[inline(always)]
pub fn load_8(from: &u64, policy: u64) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;",
            out("=r") a, out("=r") b, in("l") from as *const u64 as u64, in("l") policy,
        )
    };
    [a, b]
}

/// Loads a word with a hint.
#[inline(always)]
pub fn load_4(from: &u32, policy: u64) -> u32 {
    let word: u32;
    unsafe {
        ptx_asm!(
            "ld.global.L2::cache_hint.u32 %0, [%1], %2;",
            out("=r") word, in("l") from as *const u32 as u64, in("l") policy,
        )
    };
    word
}

/// The four words of 16 bytes.
#[inline(always)]
pub fn words(it: u128) -> [u32; 4] {
    [it as u32, (it >> 32) as u32, (it >> 64) as u32, (it >> 96) as u32]
}

/// A part of the block's shared memory. An access past its end stops the kernel. That no thread touches what another
/// one writes before the next barrier is what `tests/ptx` checks.
pub struct Shared<T> {
    start: *mut T,
    len: usize,
}

impl<T> Clone for Shared<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Shared<T> {}

impl<T: Copy> Shared<T> {
    /// # Safety
    /// `start` is where shared memory has `len` elements.
    #[inline(always)]
    pub unsafe fn new(start: *mut T, len: usize) -> Self {
        Self { start, len }
    }

    #[inline(always)]
    pub fn start(self) -> *mut T {
        self.start
    }

    #[inline(always)]
    pub fn get(self, at: usize) -> T {
        assert!(at < self.len);
        unsafe { *self.start.add(at) }
    }

    #[inline(always)]
    pub fn set(self, at: usize, value: T) {
        assert!(at < self.len);
        unsafe { *self.start.add(at) = value }
    }

    /// Several elements that one load can read, as a wider type.
    #[inline(always)]
    pub fn get_as<U: Copy>(self, at: usize) -> U {
        let count = size_of::<U>() / size_of::<T>();
        assert!(at % count == 0 && at + count <= self.len);
        unsafe { *(self.start.add(at) as *const U) }
    }

    /// Where a matrix load takes 8 bytes for each of 8 lanes, or 16.
    #[inline(always)]
    pub fn matrix(self, at: usize) -> *const u32 {
        assert!(at < self.len);
        unsafe { self.start.add(at) as *const u32 }
    }
}

/// `N` elements of a table from `start` on, whose place is checked once.
#[inline(always)]
pub fn line<T, const N: usize>(of: &[T], start: usize) -> &[T; N] {
    assert!(start <= of.len() && of.len() - start >= N);
    unsafe { &*(of.as_ptr().add(start) as *const [T; N]) }
}

/// Four words as 16 bytes.
#[inline(always)]
pub fn joined(it: [u32; 4]) -> u128 {
    it[0] as u128 | (it[1] as u128) << 32 | (it[2] as u128) << 64 | (it[3] as u128) << 96
}

/// Two bf16 values from the lower two of a word's i8 values: `i8x2_packed_to_bf16x2` (ds41_dspark_int8_head.cuh:149).
#[inline(always)]
pub fn pair_of_i8(word: u32) -> u32 {
    let low = prmt(word, 0x4343, 0x5140);
    Bf16x2::from_bits(low & 0xFF7F_FF7F).sub(Bf16x2::from_bits(low & 0xFF80_FF80)).to_bits()
}

/// Sixteen i8 values as bf16.
#[inline(always)]
pub fn of_i8(it: [u32; 4]) -> [u128; 2] {
    [
        joined([pair_of_i8(it[0]), pair_of_i8(it[0] >> 16), pair_of_i8(it[1]), pair_of_i8(it[1] >> 16)]),
        joined([pair_of_i8(it[2]), pair_of_i8(it[2] >> 16), pair_of_i8(it[3]), pair_of_i8(it[3] >> 16)]),
    ]
}

/// Eight i8 codes as f32.
#[inline(always)]
pub fn floats(codes: [u32; 2]) -> [f32; 8] {
    let mut out = [0.0f32; 8];
    each!(I in [0 1 2 3 4 5 6 7] {
        out[I] = (codes[I / 4] >> (I % 4 * 8)) as i8 as f32;
    });
    out
}

/// Eight weights times eight bf16 values, added up from the last product to the first.
#[inline(always)]
pub fn dot_8(weights: [f32; 8], x: u128) -> f32 {
    let x = words(x);
    let mut sum = 0.0f32;
    each!(J in [3 2 1 0] {
        let (a, b) = Bf16x2::from_bits(x[J]).to_f32_pair();
        let last = weights[2 * J + 1];
        sum = weights[2 * J].mul_add(a, if J == 3 { float::mul_rn_f32(last, b) } else { last.mul_add(b, sum) });
    });
    sum
}
