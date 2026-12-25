//! The part of cuBLAS that multiplies the image model's matrices, loaded by its name. `LazyCublasApi` of
//! `vision/ds41_vision_kernels.cu`. Only rank 0 loads it, and only if its pack has the image model.
//!
//! The library stays loaded, and what it has made stays with it, until the mover ends.

use crate::check;
use crate::device::Stream;
use crate::error::{Error, Result};
use crate::memory::{Read, Write};
use cuda_core::sys::CUstream;
use std::ffi::{CStr, c_int, c_void};
use std::ptr::null_mut;

// The numbers of `cublas_api.h` and `library_types.h` that are needed here.
const TRANSPOSED: c_int = 1;
const AS_IT_IS: c_int = 0;
const BF16: c_int = 14;
const COMPUTE_IN_F32: c_int = 68;
/// `CUBLAS_GEMM_DEFAULT_TENSOR_OP`.
const WITH_TENSOR_CORES: c_int = 99;

type Status = c_int;

/// The functions of the library, as `cublas_api.h` declares them. Its handle is a pointer to something unknown.
struct Calls {
    set_stream: unsafe extern "C" fn(*mut c_void, CUstream) -> Status,
    #[allow(clippy::type_complexity)]
    multiply: unsafe extern "C" fn(
        *mut c_void, c_int, c_int, c_int, c_int, c_int, *const f32, *const c_void, c_int, c_int, *const c_void, c_int,
        c_int, *const f32, *mut c_void, c_int, c_int, c_int, c_int,
    ) -> Status,
}

pub struct Library {
    calls: Calls,
    handle: *mut c_void,
}

/// The library while its products go to a stream.
pub struct Products<'a> {
    library: &'a mut Library,
    stream: &'a Stream,
}

fn good(status: Status, what: &str) -> Result<()> {
    if status == 0 { Ok(()) } else { Err(Error(format!("cuBLAS: {what} ended with status {status}"))) }
}

impl Library {
    /// A context of the GPU has to be bound to the thread, as `Device` leaves it.
    pub fn load() -> Result<Self> {
        const NAME: &CStr = c"libcublas.so.13";
        // SAFETY: loading the library runs nothing but its own start.
        let library = unsafe { libc::dlopen(NAME.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        check!(!library.is_null(), "there is no {NAME:?}, which multiplies the image model's matrices");
        macro_rules! find {
            ($name:literal) => {{
                // SAFETY: the library is open, and stays so.
                let found = unsafe { libc::dlsym(library, $name.as_ptr()) };
                check!(!found.is_null(), "{NAME:?} has no {:?}", $name);
                // SAFETY: this is a function, and the place it goes to has its type.
                unsafe { std::mem::transmute(found) }
            }};
        }
        let start: unsafe extern "C" fn(*mut *mut c_void) -> Status = find!(c"cublasCreate_v2");
        let calls = Calls { set_stream: find!(c"cublasSetStream_v2"), multiply: find!(c"cublasGemmEx") };
        let mut handle = null_mut();
        // SAFETY: it needs nothing but room for its answer.
        good(unsafe { start(&mut handle) }, "its start")?;
        check!(!handle.is_null(), "cuBLAS: its start gave nothing");
        Ok(Self { calls, handle })
    }

    pub fn on<'a>(&'a mut self, stream: &'a Stream) -> Result<Products<'a>> {
        // SAFETY: both are alive, and the handle keeps the stream only as long as `Products` borrows it: whoever wants
        // another product has to come by here again.
        good(unsafe { (self.calls.set_stream)(self.handle, stream.raw()) }, "another stream")?;
        Ok(Products { library: self, stream })
    }
}

impl Products<'_> {
    /// Multiplies `rows` rows with a matrix that has a row of as many numbers for each number of a result. All of them
    /// are in bf16. `gemm_bf16_rowmajor`.
    pub fn multiply(
        &mut self, rows: usize, from: &Read<'_, u16>, matrix: &Read<'_, u16>, to: &mut Write<'_, u16>,
    ) -> Result<()> {
        check!(rows > 0 && !from.is_empty() && !to.is_empty(), "a product of nothing");
        let (reads, makes) = (from.len() / rows, to.len() / rows);
        check!(
            from.len() == rows * reads && to.len() == rows * makes && matrix.len() == makes * reads,
            "{} numbers from a matrix of {} and {rows} rows of {}", to.len(), matrix.len(), from.len()
        );
        let small = |count: usize| c_int::try_from(count).map_err(|_| Error(format!("a side of {count} is too long")));
        let (rows, reads, makes) = (small(rows)?, small(reads)?, small(makes)?);
        let (Library { calls, handle }, one, zero) = (&*self.library, 1.0, 0.0);
        let at = |start: u64| start as usize as *mut c_void;
        // SAFETY: the three parts have the sizes that it is told, as was checked above. They were borrowed for the stream
        // that `on` has set, and what is written is nowhere else. The factors are read before the call returns, since
        // they are on the host.
        let status = unsafe {
            (calls.multiply)(
                *handle,
                TRANSPOSED,
                AS_IT_IS,
                makes,
                rows,
                reads,
                &one,
                at(matrix.cu_deviceptr()),
                BF16,
                reads,
                at(from.cu_deviceptr()),
                BF16,
                reads,
                &zero,
                at(to.cu_deviceptr()),
                BF16,
                makes,
                COMPUTE_IN_F32,
                WITH_TENSOR_CORES,
            )
        };
        good(status, &format!("a product of {rows} rows on {}", self.stream.name()))
    }
}
