//! Whether the driver has every function that the mover calls.
//!
//! `cuda-bindings` looks all functions up when the driver is opened, and leaves out those that aren't there: a call of one
//! gives `CUDA_ERROR_NOT_FOUND`, without its name, and not before it is needed. This asks for them at the start.

use crate::check;
use crate::error::Result;
use std::ffi::CStr;

const NAME: &CStr = c"libcuda.so.1";

/// Those of the sources of the mover, `cuda-core` and `cuda-host` that `tests/trace/driver.cpp` has too.
const CALLS: [&CStr; 74] = [
    c"cuCtxGetApiVersion",
    c"cuCtxGetCurrent",
    c"cuCtxGetLimit",
    c"cuCtxGetStreamPriorityRange",
    c"cuCtxSetCurrent",
    c"cuCtxSetFlags",
    c"cuCtxSetLimit",
    c"cuCtxSynchronize",
    c"cuDeviceGet",
    c"cuDeviceGetAttribute",
    c"cuDeviceGetCount",
    c"cuDeviceGetName",
    c"cuDevicePrimaryCtxGetState",
    c"cuDevicePrimaryCtxRelease_v2",
    c"cuDevicePrimaryCtxRetain",
    c"cuDevicePrimaryCtxSetFlags_v2",
    c"cuDeviceTotalMem_v2",
    c"cuDriverGetVersion",
    c"cuEventCreate",
    c"cuEventDestroy_v2",
    c"cuEventElapsedTime_v2",
    c"cuEventQuery",
    c"cuEventRecord",
    c"cuEventSynchronize",
    c"cuFuncGetAttribute",
    c"cuFuncSetAttribute",
    c"cuFuncSetCacheConfig",
    c"cuGetErrorName",
    c"cuGetErrorString",
    c"cuGraphDestroy",
    c"cuGraphExecDestroy",
    c"cuGraphInstantiateWithFlags",
    c"cuGraphLaunch",
    c"cuInit",
    c"cuLaunchHostFunc",
    c"cuLaunchKernel",
    c"cuLaunchKernelEx",
    c"cuMemAddressFree",
    c"cuMemAddressReserve",
    c"cuMemAllocHost_v2",
    c"cuMemAlloc_v2",
    c"cuMemCreate",
    c"cuMemFreeHost",
    c"cuMemFree_v2",
    c"cuMemGetAllocationGranularity",
    c"cuMemGetInfo_v2",
    c"cuMemHostAlloc",
    c"cuMemHostGetDevicePointer_v2",
    c"cuMemMap",
    c"cuMemRelease",
    c"cuMemSetAccess",
    c"cuMemUnmap",
    c"cuMemcpyDtoDAsync_v2",
    c"cuMemcpyDtoHAsync_v2",
    c"cuMemcpyDtoH_v2",
    c"cuMemcpyHtoDAsync_v2",
    c"cuMemcpyHtoD_v2",
    c"cuMemsetD8Async",
    c"cuMemsetD8_v2",
    c"cuModuleGetFunction",
    c"cuModuleGetGlobal_v2",
    c"cuModuleLoadData",
    c"cuModuleUnload",
    c"cuStreamBeginCapture_v2",
    c"cuStreamCreate",
    c"cuStreamCreateWithPriority",
    c"cuStreamDestroy_v2",
    c"cuStreamEndCapture",
    c"cuStreamGetPriority",
    c"cuStreamIsCapturing",
    c"cuStreamQuery",
    c"cuStreamSynchronize",
    c"cuStreamWaitEvent",
    c"cuTensorMapEncodeTiled",
];

pub fn is_whole() -> Result<()> {
    // SAFETY: loading the driver runs nothing but its own start. `cuda-bindings` opens the same one, by the same name.
    let driver = unsafe { libc::dlopen(NAME.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    check!(!driver.is_null(), "there is no {NAME:?}, the driver of the GPU");
    // SAFETY: the library is open, and stays so.
    let missing = |name: &&&CStr| unsafe { libc::dlsym(driver, name.as_ptr()) }.is_null();
    let missing: Vec<_> = CALLS.iter().filter(missing).collect();
    check!(missing.is_empty(), "{NAME:?} is too old: it has no {missing:?}");
    Ok(())
}
