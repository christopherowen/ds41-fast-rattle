//! The part of cuBLASLt that multiplies the rows of long prompts, loaded by its name. `SuperbatchCublasLtState` of
//! `include/ds41_prefill_superbatch.cuh`. `products.rs` says which products these are.
//!
//! The library stays loaded, and what it has made stays with it, until the mover ends.

use crate::check;
use crate::device::Stream;
use crate::error::{Error, Result};
use crate::memory::{Plain, Read, Write};
use cuda_core::sys::CUstream;
use std::ffi::{CStr, c_int, c_void};
use std::ptr::null_mut;

/// The room on the GPU that a product may use while it runs. `workspace_bytes`.
pub const ROOM: usize = 32 << 20;
/// The rows of a matrix whose scales are in one tile, and the scales of a row in it.
pub const TILE: [usize; 2] = [128, 4];
/// Where matrices have to start. The library finds its ways for that, unless it is told otherwise.
const ALIGNED: u64 = 256;
/// How many ways it is asked for, of which the first good one is taken.
const ASKED: usize = 16;

// The numbers of `cublas_api.h`, `cublasLt.h` and `driver_types.h` that are needed here.
const COMPUTE_IN_F32: c_int = 68;
const F32: c_int = 0;
const BF16: c_int = 14;
const FP8: c_int = 28;
const TRANSPOSED: c_int = 1;
const AS_IT_IS: c_int = 0;
const SCALE_FOR_32: c_int = 2;
const OF_A: c_int = 3;
const OF_B: c_int = 4;
const SCALES_OF_A: c_int = 17;
const SCALES_OF_B: c_int = 18;
const SCALING_OF_A: c_int = 31;
const SCALING_OF_B: c_int = 32;
const MOST_ROOM: c_int = 1;
const SPLIT_K: c_int = 2;
/// `CUBLASLT_ALGO_CONFIG_ID` and those after it, which say how a way multiplies.
const SETTINGS: std::ops::Range<c_int> = 0..9;

type Status = c_int;
type Set = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> Status;
type Algorithm = [u64; 8];

/// `cublasLtMatmulHeuristicResult_t`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Found {
    algorithm: Algorithm,
    room: usize,
    state: Status,
    waves: f32,
    reserved: [c_int; 4],
}
const _: () = assert!(size_of::<Found>() == 96);

/// The functions of the library, as `cublasLt.h` declares them. All of its handles are pointers to something unknown.
struct Calls {
    version: unsafe extern "C" fn() -> usize,
    start: unsafe extern "C" fn(*mut *mut c_void) -> Status,
    work: unsafe extern "C" fn(*mut *mut c_void, c_int, c_int) -> Status,
    set: Set,
    layout: unsafe extern "C" fn(*mut *mut c_void, c_int, u64, u64, i64) -> Status,
    wish: unsafe extern "C" fn(*mut *mut c_void) -> Status,
    set_wish: Set,
    #[allow(clippy::type_complexity)]
    find: unsafe extern "C" fn(
        *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, c_int, *mut Found,
        *mut c_int,
    ) -> Status,
    setting: unsafe extern "C" fn(*const Algorithm, c_int, *mut c_void, usize, *mut usize) -> Status,
    #[allow(clippy::type_complexity)]
    multiply: unsafe extern "C" fn(
        *mut c_void, *mut c_void, *const f32, *const c_void, *mut c_void, *const c_void, *mut c_void, *const f32,
        *const c_void, *mut c_void, *mut c_void, *mut c_void, *const Algorithm, *mut c_void, usize, CUstream,
    ) -> Status,
}

/// What is multiplied: `rows` rows of `reads` numbers, with a matrix that has a row of as many for each of the `makes`
/// numbers of a result. Both are in fp8 with a scale for each 32 numbers of a row, or in bf16. The result is in bf16
/// or in f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    pub rows: usize,
    pub makes: usize,
    pub reads: usize,
    pub coded: bool,
    pub rounded: bool,
}

impl Shape {
    /// How many words the scales of `rows` rows take in tiles.
    pub fn tiles(self, rows: usize) -> usize {
        rows.next_multiple_of(TILE[0]) * (self.reads / 32).div_ceil(TILE[1])
    }

    /// The bytes of a number that goes in, and of one that comes out.
    fn bytes(self) -> [usize; 2] {
        [if self.coded { 1 } else { 2 }, if self.rounded { 2 } else { 4 }]
    }
}

/// The scales of a matrix and of the rows, in tiles.
pub struct Scales<'a> {
    pub matrix: Read<'a, u32>,
    pub rows: Read<'a, u32>,
}

/// How the library multiplies one shape. `CachedPlan`.
pub struct Way {
    shape: Shape,
    work: *mut c_void,
    /// Those of the matrix, of the rows and of the result.
    layouts: [*mut c_void; 3],
    algorithm: Algorithm,
    /// Its number and settings, which are the same on all ranks if they multiply the same way.
    pub settings: [u32; SETTINGS.end as usize],
}

pub struct Library {
    calls: Calls,
    handle: *mut c_void,
    pub version: usize,
}

fn good(status: Status, what: &str) -> Result<()> {
    if status == 0 { Ok(()) } else { Err(Error::new(format!("cuBLASLt: {what} ended with status {status}"))) }
}

/// Lets a function of the library make something, and gives the handle of it.
fn made(what: &str, make: impl FnOnce(*mut *mut c_void) -> Status) -> Result<*mut c_void> {
    let mut handle = null_mut();
    good(make(&mut handle), what)?;
    check!(!handle.is_null(), "cuBLASLt: {what} gave nothing");
    Ok(handle)
}

/// Sets an attribute to a value of its type.
///
/// # Safety
/// `of` is a handle that `set` is for, and the attribute `what` has the type `T`.
unsafe fn put<T>(set: Set, of: *mut c_void, what: c_int, value: T) -> Result<()> {
    // SAFETY: the library copies the value, which has as many bytes as it is told. The rest is up to the caller.
    good(unsafe { set(of, what, (&raw const value).cast(), size_of::<T>()) }, "an attribute")
}

/// A library that stays loaded until the process ends.
pub(crate) struct Loaded {
    library: *mut c_void,
    name: &'static CStr,
}

impl Loaded {
    pub(crate) fn open(name: &'static CStr, what_for: &str) -> Result<Self> {
        // SAFETY: loading one of CUDA's libraries runs nothing but its own start.
        let library = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        check!(!library.is_null(), "there is no {name:?}, which multiplies {what_for}");
        Ok(Self { library, name })
    }

    /// The address of a function.
    pub(crate) fn find(&self, name: &CStr) -> Result<*mut c_void> {
        // SAFETY: the library is open, and stays so.
        let found = unsafe { libc::dlsym(self.library, name.as_ptr()) };
        check!(!found.is_null(), "{:?} has no {name:?}", self.name);
        Ok(found)
    }
}

impl Library {
    /// A context of the GPU has to be bound to the thread, as `Device` leaves it.
    pub fn load() -> Result<Self> {
        let library = Loaded::open(c"libcublasLt.so.13", "the rows of long prompts")?;
        macro_rules! find {
            ($name:literal) => {{
                let found = library.find($name)?;
                // SAFETY: this is a function, and `Calls` has its type.
                unsafe { std::mem::transmute(found) }
            }};
        }
        let calls = Calls {
            version: find!(c"cublasLtGetVersion"),
            start: find!(c"cublasLtCreate"),
            work: find!(c"cublasLtMatmulDescCreate"),
            set: find!(c"cublasLtMatmulDescSetAttribute"),
            layout: find!(c"cublasLtMatrixLayoutCreate"),
            wish: find!(c"cublasLtMatmulPreferenceCreate"),
            set_wish: find!(c"cublasLtMatmulPreferenceSetAttribute"),
            find: find!(c"cublasLtMatmulAlgoGetHeuristic"),
            setting: find!(c"cublasLtMatmulAlgoConfigGetAttribute"),
            multiply: find!(c"cublasLtMatmul"),
        };
        // SAFETY: neither needs anything but room for its answer.
        let (version, handle) = unsafe { ((calls.version)(), made("its start", |to| (calls.start)(to))?) };
        Ok(Self { calls, handle, version })
    }

    /// The first way that doesn't split K, as the library puts them in order. With a split K the sums would have other
    /// bits. `get_or_build_mxfp8_plan` and `get_or_build_bf16_plan`. If there is none, the original uses a kernel of
    /// its own, and does so on this rank alone. The scales may still change, and `multiply` gets them again.
    pub fn way(&self, shape: Shape, scales: Option<&Scales<'_>>) -> Result<Way> {
        let Shape { rows, makes, reads, coded, rounded } = shape;
        check!(rows > 0 && makes > 0 && reads > 0 && reads.is_multiple_of(32), "cuBLASLt can't multiply {shape:?}");
        let (from, to) = (if coded { FP8 } else { BF16 }, if rounded { BF16 } else { F32 });
        let layout = |kind, high: usize, wide: usize| {
            // SAFETY: it only needs room for the handle.
            made("a layout", |to| unsafe { (self.calls.layout)(to, kind, high as u64, wide as u64, high as i64) })
        };
        let layouts = [layout(from, reads, makes)?, layout(from, reads, rows)?, layout(to, makes, rows)?];
        // SAFETY: the same.
        let work = made("a product", |to| unsafe { (self.calls.work)(to, COMPUTE_IN_F32, F32) })?;
        // SAFETY: `work` was made for this, and all of these attributes are enums, which are as large as `c_int`.
        unsafe {
            put(self.calls.set, work, OF_A, TRANSPOSED)?;
            put(self.calls.set, work, OF_B, AS_IT_IS)?;
            if coded {
                put(self.calls.set, work, SCALING_OF_A, SCALE_FOR_32)?;
                put(self.calls.set, work, SCALING_OF_B, SCALE_FOR_32)?;
            }
        }
        self.scale(work, shape, scales)?;
        // SAFETY: as for the others.
        let wish = made("a wish", |to| unsafe { (self.calls.wish)(to) })?;
        // SAFETY: `wish` was made for this, and the attribute is a `size_t`.
        unsafe { put(self.calls.set_wish, wish, MOST_ROOM, ROOM)? };

        let nothing = Found { algorithm: [0; 8], room: 0, state: -1, waves: 0.0, reserved: [0; 4] };
        let (mut found, mut count) = ([nothing; ASKED], 0);
        let [a, b, c] = layouts;
        // SAFETY: all handles are those that it asks for, and there is room for as many ways as it may give.
        let status = unsafe {
            (self.calls.find)(self.handle, work, a, b, c, c, wish, ASKED as c_int, found.as_mut_ptr(), &mut count)
        };
        let ways = found.iter().take(if status == 0 { count.max(0) as usize } else { 0 });
        for way in ways.filter(|way| way.state == 0 && way.room <= ROOM) {
            let mut settings = [0; SETTINGS.end as usize];
            for what in SETTINGS {
                settings[what as usize] = self.setting(&way.algorithm, what)?;
            }
            if settings[SPLIT_K as usize] == 1 {
                return Ok(Way { shape, work, layouts, algorithm: way.algorithm, settings });
            }
        }
        Err(Error::new(format!(
            "cuBLASLt {} has no way without a split K for {shape:?} (status {status}, {count} ways)", self.version
        )))
    }

    /// Says where the scales of a product are, if it has some.
    fn scale(&self, work: *mut c_void, shape: Shape, scales: Option<&Scales<'_>>) -> Result<()> {
        check!(shape.coded == scales.is_some(), "scales are for fp8, and not for {shape:?}");
        let Some(Scales { matrix, rows }) = scales else { return Ok(()) };
        check!(
            matrix.len() == shape.tiles(shape.makes) && rows.len() >= shape.tiles(shape.rows),
            "{} and {} scales in tiles aren't those of {shape:?}", matrix.len(), rows.len()
        );
        let starts = [matrix.cu_deviceptr(), rows.cu_deviceptr()];
        check!(starts.iter().all(|start| start.is_multiple_of(ALIGNED)), "scales of {shape:?} start at {starts:x?}");
        // SAFETY: these attributes are pointers, and `work` was made for them.
        unsafe {
            put(self.calls.set, work, SCALES_OF_A, starts[0])?;
            put(self.calls.set, work, SCALES_OF_B, starts[1])
        }
    }

    fn setting(&self, algorithm: &Algorithm, what: c_int) -> Result<u32> {
        let (mut value, mut written) = (0u32, 0);
        // SAFETY: there is room for the four bytes that each of these settings has, and it is told so.
        let status = unsafe {
            (self.calls.setting)(algorithm, what, (&raw mut value).cast(), size_of::<u32>(), &mut written)
        };
        good(status, "a setting")?;
        check!(written == size_of::<u32>(), "cuBLASLt: setting {what} has {written} bytes");
        Ok(value)
    }

    /// Multiplies. `launch_prefill_cublaslt_mxfp8_single` and `launch_prefill_cublaslt_bf16_single`. `room` has
    /// `ROOM` bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn multiply<W: Plain, X: Plain, Y: Plain>(
        &self, stream: &Stream, way: &mut Way, matrix: &Read<'_, W>, rows: &Read<'_, X>, scales: Option<&Scales<'_>>,
        to: &mut Write<'_, Y>, room: &mut Write<'_, u8>,
    ) -> Result<()> {
        let shape = way.shape;
        let [goes_in, comes_out] = shape.bytes();
        check!(
            matrix.num_bytes() == shape.makes * shape.reads * goes_in
                && rows.num_bytes() == shape.rows * shape.reads * goes_in
                && to.num_bytes() == shape.rows * shape.makes * comes_out
                && room.num_bytes() == ROOM,
            "{} bytes from a matrix of {} and rows of {}, with room for {}, aren't {shape:?}",
            to.num_bytes(), matrix.num_bytes(), rows.num_bytes(), room.num_bytes()
        );
        let starts = [matrix.cu_deviceptr(), rows.cu_deviceptr(), to.cu_deviceptr(), room.cu_deviceptr()];
        check!(starts.iter().all(|start| start.is_multiple_of(ALIGNED)), "a part of {shape:?} starts at {starts:x?}");
        self.scale(way.work, shape, scales)?;
        let ([a, b, c], one, zero) = (way.layouts, 1.0, 0.0);
        let at = |start: u64| start as usize as *mut c_void;
        // SAFETY: `way` was made for this shape, and all parts are as large as it and as well aligned, as was checked
        // above. They were borrowed for this stream, and what is written is nowhere else. The factors are read before
        // the call returns, since they are on the host, and so are the pointers to the scales.
        let status = unsafe {
            (self.calls.multiply)(
                self.handle,
                way.work,
                &one,
                at(starts[0]),
                a,
                at(starts[1]),
                b,
                &zero,
                at(starts[2]),
                c,
                at(starts[2]),
                c,
                &way.algorithm,
                at(starts[3]),
                ROOM,
                stream.raw(),
            )
        };
        good(status, "a product").map_err(|error| Error::new(format!("{error}, of {shape:?}")))
    }
}
