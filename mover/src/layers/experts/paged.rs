//! Routed experts with unified TP1-TP4 residency and GPU-resident hit fast path.
//!
//! - `PagedResident`: unified TP1/TP2/TP3/TP4 path supporting device-side resident indirection
//!   (ZERO host `stream.finish()` on all-hit layers or GPU-doorbell cold paths, 100% CUDA-graph
//!   capturable when `graph_eligibility().graph_capturable`), `COLD_BESIDE` split dispatch,
//!   `WS_LOAN` reclaim guards before prefill workspace use, and batched rows beyond `m <= 3`.
//! - `PagedShort`: legacy synchronous short-prompt helper preserved for compatibility.

mod direct_tail;
mod hits;
mod paired_delta;
mod preclamp;
mod predict;
mod refill;
mod route_trace;
mod timing;
mod up_pipe;
mod waves;

use super::packed_sp;
use super::offload::{
    OffloadState, PagingGraphEligibility, PagingTelemetry, PromotionPlan, ResidencyMode, debug_small_cap_enabled,
    ShortSeed, prefill_seed_enabled_env, prefill_seed_max_env, ws_loan_enabled_env,
};
use super::{CHOSEN, Experts, Form, HIDDEN, Halves, INNER, LEAST, On, PARTED, Parts, Rows, SCALED};
use crate::check;
use crate::device::{Device, Event};
use crate::error::{During, Error, Result};
use crate::experts::ExpertPool;
use crate::long::experts::{PROCESSORS, TASKS, TILES};
use crate::memory::{Buffer, MatrixSlots, Pinned, Words, WorkspaceLoans, apply_mapped_replacements};
use mover_paging::ws_loan::tp2::{LoanPlane, PLANE};
use crate::model::{EXPERTS, LAYERS};
use crate::pack::{ExpbIoInfo, ExpertFile};
use crate::ring::{Band, Columns, Sent};
use crate::tiles::Tile;
use crate::weights::{FeedForward, PagedExperts, Weights};
use cuda_core::{CudaContext, IntoResult, sys};
use ds41_ring::state::SLOTS as RING_SLOTS;
use mover_disk::memory::{Memory, Pages, bytes as disk_bytes};
use mover_disk::rules::outside;
use mover_disk::uring::{Uring, Work};
use mover_paging::budget::{
    CapProfile, MAX_TOTAL_SLOTS, approve_moe_budget, cap_profile_weights_ppm, compute_layer_caps_for_total_slots,
    PrefillCaps, balance_prefill_tail, long_prefill_caps, mib_ceil,
};
use mover_paging::prefetch::{MultiHopPrefetcher, resolve_lookahead_max};
use mover_paging::prefill_reads::{
    GUESS_ROWS, PairedSeedCounts, PrefillRoutes, guess_retained_with_budget, promotion_split, resume_after_hit,
    routed_only, speculative_layers, stage_misses, staging_order,
};
use mover_paging::read_prefix::{
    DemandStripe, ReadPrefix, UP_SLOTS, UpSlots, demand_plane_range, demand_read_bytes, irq_padding, plane_prefix_skip,
};
use mover_paging::router_read;
use mover_paging::{ABS_MIN_FREE_RAM_MIB, BITMAP_WORDS, WorldSize};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Doorbell word count (`kernels/moe/src/router.rs::doorbell_wait_cold`, supports all 384 experts).
const DOORBELL_WORDS: usize = 800;
/// How often a kernel looks whether the CPU has answered, before it gives up.
const DOORBELL_LOOKS: u32 = 400_000_000;
const DOORBELL_HINT_EIDS_BASE: usize = 8 + EXPERTS;
const DOORBELL_HINT_LAYER_WORD: usize = DOORBELL_HINT_EIDS_BASE + EXPERTS;
const DOORBELL_HINT_N_WORD: usize = DOORBELL_HINT_LAYER_WORD + 1;
const DOORBELL_HIT_EXPERTS_WORD: usize = DOORBELL_HINT_N_WORD + 1;
/// Maximum decode rows routed through the zero-`stream.finish()` GPU doorbell (`C = 1..=8`,
/// `8 * 6 = 48` verify rows inside 100% captured CUDA graphs!).
const DOORBELL_MAX_ROWS: usize = 48;
/// Transient overflow slots reserved in `staging[256..384]` when `32 < rows <= 48` (`C = 6..=8`)
/// so even a worst-case 288-unique-expert layer never exceeds `min_eff_cap (198) + 128 = 326 >= 288`.
const DOORBELL_OVERFLOW_SLOTS: usize = 128;
/// Bounded recycled RAM prefetch cache for `MultiHopPrefetcher` (`24 * 8.44 MiB = ~202 MiB` max).
const PREFETCH_CACHE_MAX: usize = 24;
/// Experts per pinned DMA chunk inside `DoorbellProxy` (`8 * 3 * 2.81 MiB = 67.5 MiB` pinned host RAM;
/// chunked cleanly for arbitrary cold misses `k <= 384` across `C = 1..=8` with TRUE async DMA!).
const DOORBELL_DMA_CHUNK: usize = 8;
const _: () = assert!(2 * UP_SLOTS == DOORBELL_DMA_CHUNK);

/// RAII wrapper for a `cuMemHostAlloc` pinned host buffer owned by the `DoorbellProxy` thread so
/// `cuMemcpyHtoDAsync_v2` runs as true hardware Copy-Engine async DMA (zero pageable bounce copy!).
struct ProxyPinnedBuf {
    ptr: *mut u8,
    len: usize,
}

impl ProxyPinnedBuf {
    fn alloc(bytes: usize) -> Result<Self> {
        let mut raw: *mut std::ffi::c_void = null_mut();
        // SAFETY: CUDA context is bound on this thread; `raw` receives host-pinned allocation.
        unsafe { sys::cuMemHostAlloc(&mut raw, bytes, 0) }
            .result()
            .during("alloc DoorbellProxy pinned DMA buffer")?;
        Ok(Self { ptr: raw.cast::<u8>(), len: bytes })
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is uniquely owned and valid for `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for ProxyPinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated by `cuMemHostAlloc` above and no longer in use after stream sync.
            let _ = unsafe { sys::cuMemFreeHost(self.ptr.cast()) };
        }
    }
}

/// Outer-shareable DMA coherence fence ensuring host/NVMe `O_DIRECT` writes into `HOST_NUMA` VMM
/// unified memory are globally visible to Blackwell GPU DMA/kernels across Grace-Blackwell C2C
/// (matches Knapcio `host_to_gpu_dma_fence()` in `ds41_tp2_expert_cache.hpp:54`).
#[inline(always)]
fn host_to_gpu_dma_fence() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("dmb osh", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::sync::atomic::fence(Ordering::Release);
}

fn vmm_location(kind: sys::CUmemLocationType, id: i32) -> sys::CUmemLocation {
    // SAFETY: plain POD struct.
    let mut loc: sys::CUmemLocation = unsafe { std::mem::zeroed() };
    loc.type_ = kind;
    sys::set_mem_location_id(&mut loc, id);
    loc
}

/// RAII Grace-Blackwell `CU_MEM_LOCATION_TYPE_HOST_NUMA` VMM allocation (`2 MiB`-aligned hugepages):
/// directly compatible with BOTH Linux `O_DIRECT` (`io_uring` `READ_FIXED` & `pread`) AND GPU
/// `cuMemcpyDtoDAsync_v2` at full `200+ GB/s` C2C bandwidth with ZERO pageable bounce copies!
struct HostNumaVmm {
    ctx: Arc<CudaContext>,
    start: sys::CUdeviceptr,
    handle: sys::CUmemGenericAllocationHandle,
    alloc_bytes: usize,
    req_bytes: usize,
}

// SAFETY: `HostNumaVmm` owns a unique VA range and frees it cleanly on `Drop`.
unsafe impl Send for HostNumaVmm {}
unsafe impl Sync for HostNumaVmm {}

// SAFETY: `alloc` mapped `alloc_bytes >= req_bytes` at 2 MiB alignment and keeps it mapped until `Drop`.
unsafe impl Memory for HostNumaVmm {
    fn start(&self) -> *mut u8 {
        self.start as *mut u8
    }

    fn len(&self) -> usize {
        self.req_bytes
    }
}

impl HostNumaVmm {
    fn alloc(ctx: &Arc<CudaContext>, req_bytes: usize) -> Result<Self> {
        check!(req_bytes > 0, "HostNumaVmm requires non-zero size");
        ctx.bind_to_thread()?;
        let gpu = ctx.cu_device();
        let mut node = 0i32;
        unsafe {
            sys::cuDeviceGetAttribute(&mut node, sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, gpu)
        }
        .result()
        .during("query HOST_NUMA_ID for HostNumaVmm")?;
        let host_loc = vmm_location(sys::CUmemLocationType_enum_CU_MEM_LOCATION_TYPE_HOST_NUMA, node.max(0));
        let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = sys::CUmemAllocationType_enum_CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = host_loc;
        let mut gran = 0usize;
        unsafe {
            sys::cuMemGetAllocationGranularity(
                &mut gran,
                &prop,
                sys::CUmemAllocationGranularity_flags_enum_CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        }
        .result()
        .during("query granularity for HostNumaVmm")?;
        check!(gran > 0 && gran.is_multiple_of(4096), "invalid HostNumaVmm granularity {gran}");
        let alloc_bytes = req_bytes
            .checked_add(gran - 1)
            .map(|n| (n / gran) * gran)
            .ok_or_else(|| Error::new("HostNumaVmm size overflow"))?;
        let (mut handle, mut start): (sys::CUmemGenericAllocationHandle, sys::CUdeviceptr) = (0, 0);
        unsafe { sys::cuMemCreate(&mut handle, alloc_bytes, &prop, 0) }
            .result()
            .during("cuMemCreate HostNumaVmm")?;
        if let Err(e) = unsafe { sys::cuMemAddressReserve(&mut start, alloc_bytes, gran, 0, 0) }
            .result()
            .during("cuMemAddressReserve HostNumaVmm")
        {
            let _ = unsafe { sys::cuMemRelease(handle) };
            return Err(e);
        }
        if let Err(e) = unsafe { sys::cuMemMap(start, alloc_bytes, 0, handle, 0) }
            .result()
            .during("cuMemMap HostNumaVmm")
        {
            let _ = unsafe { sys::cuMemAddressFree(start, alloc_bytes) };
            let _ = unsafe { sys::cuMemRelease(handle) };
            return Err(e);
        }
        let flags = sys::CUmemAccess_flags_enum_CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        let dev_loc = vmm_location(sys::CUmemLocationType_enum_CU_MEM_LOCATION_TYPE_DEVICE, gpu);
        let set_access = |h_loc| {
            let desc = [
                sys::CUmemAccessDesc { location: h_loc, flags },
                sys::CUmemAccessDesc { location: dev_loc, flags },
            ];
            unsafe { sys::cuMemSetAccess(start, alloc_bytes, desc.as_ptr(), desc.len()) }.result()
        };
        if let Err(e) = set_access(host_loc)
            .or_else(|_| set_access(vmm_location(sys::CUmemLocationType_enum_CU_MEM_LOCATION_TYPE_HOST, 0)))
            .during("cuMemSetAccess HostNumaVmm")
        {
            let _ = unsafe { sys::cuMemUnmap(start, alloc_bytes) };
            let _ = unsafe { sys::cuMemRelease(handle) };
            let _ = unsafe { sys::cuMemAddressFree(start, alloc_bytes) };
            return Err(e);
        }
        Ok(Self { ctx: Arc::clone(ctx), start, handle, alloc_bytes, req_bytes })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: mapped for `alloc_bytes >= req_bytes`.
        unsafe { std::slice::from_raw_parts(self.start as *const u8, self.req_bytes) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: uniquely owned and mapped for `alloc_bytes >= req_bytes`.
        unsafe { std::slice::from_raw_parts_mut(self.start as *mut u8, self.req_bytes) }
    }
}

impl Drop for HostNumaVmm {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        let _ = unsafe { sys::cuMemUnmap(self.start, self.alloc_bytes) };
        let _ = unsafe { sys::cuMemRelease(self.handle) };
        let _ = unsafe { sys::cuMemAddressFree(self.start, self.alloc_bytes) };
    }
}

/// Backing storage for `DoorbellUring::slot_buf`: prefers zero-copy `HostNumaVmm` (`O_DIRECT`
/// `READ_FIXED` -> `cuMemcpyDtoDAsync_v2` with zero CPU `memcpy`), falling back to `Pages`.
enum UringSlotBuf {
    Vmm(HostNumaVmm),
    Pages(Pages),
}

impl UringSlotBuf {
    fn as_memory(&self) -> &dyn Memory {
        match self {
            Self::Vmm(v) => v,
            Self::Pages(p) => p,
        }
    }

    fn is_vmm(&self) -> bool {
        matches!(self, Self::Vmm(_))
    }
}

fn gpu_doorbell_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_TP2_GPU_DOORBELL").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

fn verify_experts_list_env() -> bool {
    matches!(
        std::env::var("DS41_VERIFY_EXPERTS_LIST").ok().as_deref().map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

/// Use the very same choice for allocation and cross-rank agreement.
fn prefill_caps() -> PrefillCaps {
    static MODE: std::sync::OnceLock<PrefillCaps> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| PrefillCaps::parse(std::env::var("DS41_TP2_PREFILL_CAPS").ok().as_deref()))
}

/// Enable background overlapped next-layer NVMe prefill prefetch (`DS41_PREFILL_STREAM=1`, default ON).
fn prefill_stream_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_PREFILL_STREAM").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Minimum row count to activate background `DS41_PREFILL_STREAM=1` (`DS41_PREFILL_STREAM_MIN_ROWS`,
/// default 128 so `rows * 6 = 768` reliably enters `StagingFallback` and `C=1..8` batched decode
/// up to `48` rows never triggers wasted NVMe prefetch).
fn prefill_stream_min_rows_env() -> usize {
    std::env::var("DS41_PREFILL_STREAM_MIN_ROWS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.max(32))
        .unwrap_or(128)
}

/// Enable hot-first resident W1+W3 TMA overlapped with cold NVMe streaming on wide prefill
/// (`DS41_PREFILL_HOT_FIRST=1`, default ON; `=0` opt-out to unified post-upload W1+W3):
/// launches all ~267 resident hot experts on GPU BEFORE `pf.take_layer`, hiding ~45-50 ms/layer
/// of cold NVMe reads behind GPU compute, then runs cold-only W1+W3 + ONE single `down_1152` W2!
fn prefill_hot_first_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_PREFILL_HOT_FIRST").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Builds the exact `[first | more, ((column as u32) << 16) | (nth as u32)]` `u32` task list
/// matching `kernels/prefill/src/routes.rs::list_tiles_of_96` for the subset of active experts
/// satisfying `want(eid)`. Returns the number of `[u32; 2]` tasks appended (clamped to `max_tasks`).
fn build_up_tasks_for_subset(
    active: &[u32],
    active_counts: &[(u32, u32)],
    want: impl Fn(u32) -> bool,
    cols_192: usize,
    group: usize,
    max_tasks: usize,
    out: &mut Vec<u32>,
) -> usize {
    let step = (96 * group) as u32;
    let group_u32 = group as u32;
    let start_items = out.len() / 2;
    let mut added = 0usize;
    for (nth, &eid) in active.iter().enumerate() {
        if !want(eid) {
            continue;
        }
        let rows_e = active_counts.get(nth).map_or(0, |&(_, c)| c);
        if rows_e == 0 {
            continue;
        }
        let each = 1 + (rows_e - 1) / step;
        for column in 0..cols_192 {
            for tile in 0..each {
                if start_items + added >= max_tasks {
                    return added;
                }
                let first = tile * step;
                let left = (rows_e - 1 - first) / 96;
                let more = left.min(group_u32 - 1);
                out.push(first | more);
                out.push(((column as u32) << 16) | (nth as u32));
                added += 1;
            }
        }
    }
    added
}

/// Fills TMA descriptors for `addrs[..EXPERTS]`, serving unchanged `(eid, addr)` entries directly
/// from `cache` with ZERO `cuTensorMapEncodeTiled` driver calls.
fn fill_tma_descs_cached(
    tile_desc: Tile,
    inner: usize,
    addrs: &[[u64; 2]],
    cache: &mut [(u64, [u64; 16]); EXPERTS],
    dst: &mut [[u64; 16]],
) -> Result<()> {
    for ((d, &[addr, len]), c) in dst.iter_mut().zip(addrs.iter()).zip(cache.iter_mut()) {
        if len == 0 {
            *d = [0u64; 16];
        } else if c.0 == up_pipe::cache_key(addr, tile_desc) {
            *d = c.1;
        } else {
            let desc = tile_desc.of(addr, inner, HIDDEN / 2)?;
            *c = (up_pipe::cache_key(addr, tile_desc), desc);
            *d = desc;
        }
    }
    Ok(())
}

/// Fills TMA descriptors ONLY for cold experts flagged in `mask` (writes `[0; 16]` elsewhere so
/// resident `tma_cache` is never polluted by transient staging addresses).
fn fill_tma_descs_subset(
    tile_desc: Tile,
    inner: usize,
    addrs: &[[u64; 2]],
    mask: &[bool; EXPERTS],
    dst: &mut [[u64; 16]],
) -> Result<()> {
    for ((eid, d), &[addr, len]) in dst.iter_mut().enumerate().zip(addrs.iter()) {
        *d = if mask[eid] && len > 0 { tile_desc.of(addr, inner, HIDDEN / 2)? } else { [0u64; 16] };
    }
    Ok(())
}

/// Enable `DS41_TP2_DECODE_STREAM=1` direct-to-register fused W1+W3+SwiGLU+Quant+W2 decode MoE
/// (`kernels.moe.split_experts_1152_early`, porting Knapcio v0.19.0 `ds41_split_strips.cuh`,
/// default ON for `inner == 1152 && count <= 16`; `=0` opt-out to `first_*_early` + `down_tiles_16_1152_masked`).
fn decode_stream_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_TP2_DECODE_STREAM").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Keep the doorbell reset, hot schedule and cold schedule consistent across graph replays.
#[derive(Clone, Copy, Debug)]
struct StripPolicy {
    reset: bool,
    group4: bool,
    staged: bool,
    unrolled: bool,
    stride: bool,
    reuse: bool,
}

impl StripPolicy {
    fn select(reset: bool, group4: bool, mode: Option<&str>) -> Self {
        // Staging is a separate trial against the original strip scheduler. It
        // requires the full counters and has no precleared or grouped variant.
        let staged = matches!(mode, Some("1" | "unroll" | "stride" | "reuse")) && !reset && !group4;
        Self {
            reset,
            group4,
            staged,
            unrolled: staged && matches!(mode, Some("unroll" | "stride" | "reuse")),
            stride: staged && mode == Some("stride"),
            reuse: staged && mode == Some("reuse"),
        }
    }

    fn reuse_inputs(self, count: usize) -> bool {
        self.reuse && (1..=8).contains(&count)
    }

    fn compact(self, count: usize, external_compact: bool) -> bool {
        self.stride && (1..=8).contains(&count) && external_compact
    }

    fn get() -> Self {
        static POLICY: std::sync::OnceLock<StripPolicy> = std::sync::OnceLock::new();
        *POLICY.get_or_init(|| {
            let enabled = |key: &str| std::env::var(key).as_deref() == Ok("1");
            let mode = std::env::var("DS41_TP2_STRIP_STAGED").ok();
            let mode = mode.as_deref().map(str::trim);
            let policy = Self::select(enabled("DS41_TP2_STRIP_RESET"), enabled("DS41_TP2_STRIP_GROUP4"), mode);
            if matches!(mode, Some("1" | "unroll" | "stride" | "reuse")) && !policy.staged {
                eprintln!("TP2_STRIP_STAGED disabled because STRIP_RESET or STRIP_GROUP4 is enabled");
            }
            policy
        })
    }
}

/// Enable true `COLD_BESIDE` hot/cold decode overlap (`DS41_TP2_COLD_BESIDE=1`, default ON):
/// rings `doorbell_ring_cold` non-blocking, computes ALL hot GPU-resident experts IN PARALLEL
/// with CPU NVMe cold reads, then waits in `doorbell_wait_done` and computes only the 1..4 cold
/// experts — 100% CUDA-graph capturable and 0-ULP bit-identical!
fn cold_beside_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_TP2_COLD_BESIDE").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Enable direct-MR `add_experts_direct` (`Sent::Placed`) writing MoE sums straight into the RDMA
/// TX slab (eliminating 40 `stage_floats` launches + 40 HBM round-trips/step, default ON).
fn moe_direct_mr_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_TP2_MOE_DIRECT_MR").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Enable fused PDL `shared_and_router_16_early` + decode-specialized `decode_16x32` Shared W2
/// on `side.aux` for `M = 1..=16` decode (`DS41_MOE_FUSED_SHARED_ROUTER=1` default ON, `=0` fallback
/// to `begin_short`). Completes the 80/80 continuous end-to-end PDL chain across all 40 layers
/// while keeping 0-ULP bit-exactness across all `m in 1..=16` (`K=0`, `K=1..15`, `--c1-tree`)!
fn fused_shared_router_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_MOE_FUSED_SHARED_ROUTER").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Enable `io_uring` `O_DIRECT` `READ_FIXED` + 128 KiB MDTS chunking + mod-8 pad + 7 ms APST
/// keepalive inside `DoorbellProxy` (`DS41_TP2_URING=1` default ON on Linux; automatic fallback
/// to `pread` on macOS or if `io_uring_setup` is unavailable).
fn doorbell_uring_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_TP2_URING").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Best-effort pinning of `DoorbellProxy` onto a Cortex-X925 P-core (`DS41_TP2_NVME_PIN_CPU`,
/// default `nprocs - 1` on Linux, `-1`/`off`/`none` disables) to prevent ARM big.LITTLE migration.
fn pin_doorbell_thread() {
    #[cfg(target_os = "linux")]
    {
        let nprocs = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
        if nprocs <= 0 {
            return;
        }
        let auto_cpu = (nprocs - 1) as usize;
        let target = match std::env::var("DS41_TP2_NVME_PIN_CPU").ok().as_deref().map(str::trim) {
            None | Some("") | Some("auto") | Some("AUTO") => Some(auto_cpu),
            Some("-1" | "off" | "OFF" | "none" | "NONE") => None,
            Some(raw) => raw.parse::<usize>().ok().map(|c| c.min(auto_cpu)).or(Some(auto_cpu)),
        };
        if let Some(cpu) = target {
            // SAFETY: valid `cpu_set_t` for calling thread (`pid = 0`), `cpu < CPU_SETSIZE`.
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_ZERO(&mut set);
                libc::CPU_SET(cpu, &mut set);
                let _ = libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set);
            }
        }
    }
}

/// Hardware NVMe MDTS chunk (`128 KiB` on Samsung GB10 NVMe), lookahead preemption quantum
/// (`512 KiB` = `~80 us` max preemption latency), and APST PS0 keepalive (`7 ms < 25 ms` cliff).
const URING_MDTS_BYTES: usize = 128 * 1024;
const URING_LOOKAHEAD_QUANTUM_BYTES: usize = 512 * 1024;
const URING_CQ_SPIN_DURATION: Duration = Duration::from_millis(8);
const URING_ENTER_TIMEOUT: Duration = Duration::from_secs(15);
const URING_APST_KEEPALIVE: Duration = Duration::from_millis(7);
const URING_PAD_TAG: u64 = u64::MAX;

/// Submits all `total_sqes` previously pushed SQEs (retrying on `EINTR`) and fails closed on error.
fn submit_uring_all(uring: &mut Uring, total_sqes: usize, faulted: &mut bool) -> Result<()> {
    uring.publish();
    let mut remaining = total_sqes;
    while remaining > 0 {
        match uring.enter(remaining as u32, 0, false, URING_ENTER_TIMEOUT) {
            Ok(0) => {
                *faulted = true;
                return Err(Error::new("io_uring submit returned 0 with pending SQEs"));
            }
            Ok(n) => {
                remaining = remaining.saturating_sub(n as usize);
            }
            Err(e) if e.raw_os_error() == Some(libc::EINTR) => continue,
            Err(e) => {
                *faulted = true;
                return Err(Error(format!("io_uring submit failed: {e}")));
            }
        }
    }
    Ok(())
}

/// Reaps `expected` CQEs using an 8 ms zero-syscall userspace spin followed by bounded
/// `IORING_ENTER_GETEVENTS` (15 s fail-closed timeout). Always drains remaining in-flight CQEs
/// on error before returning so registered buffers stay 100% free of dangling kernel DMA!
fn reap_uring_batch<F>(
    uring: &mut Uring,
    last_io: &mut Instant,
    faulted: &mut bool,
    expected: usize,
    mut on_cqe: F,
) -> Result<()>
where
    F: FnMut(u64, u32) -> Result<()>,
{
    let mut done = 0usize;
    let mut first_err: Option<Error> = None;
    let spin_deadline = Instant::now() + URING_CQ_SPIN_DURATION;
    while done < expected {
        if let Some(ans) = uring.next_answer() {
            done += 1;
            if first_err.is_none()
                && let Err(e) = on_cqe(ans.name, ans.got)
            {
                first_err = Some(e);
            }
            continue;
        }
        if Instant::now() < spin_deadline {
            std::hint::spin_loop();
        } else {
            match uring.enter(0, 1, false, URING_ENTER_TIMEOUT) {
                Ok(_) => {}
                Err(e) if e.raw_os_error() == Some(libc::EINTR) => continue,
                Err(e) => {
                    *faulted = true;
                    return Err(Error(format!("io_uring reap wait failed: {e}")));
                }
            }
        }
    }
    *last_io = Instant::now();
    if let Some(err) = first_err {
        *faulted = true;
        return Err(err);
    }
    Ok(())
}

/// Only a complete demand batch can wake the cold up projection. Called after
/// every newly ready plane (including a resumed prefix) has queued its DMA.
/// Once W2 is complete the normal final signal suffices.
fn w13_has_tail(remaining: &[[u32; 3]], misses: usize) -> bool {
    remaining.len() == misses
        && remaining.iter().all(|[w1, w3, _]| *w1 == 0 && *w3 == 0)
        && remaining.iter().any(|[_, _, w2]| *w2 != 0)
}

/// Pure-Rust Linux `io_uring` `O_DIRECT` `READ_FIXED` engine owned exclusively by `DoorbellProxy`.
///
/// Field drop order invariant: `uring` MUST be declared BEFORE `slot_buf` / `pad_buf` /
/// `prefetch_buf` so the `io_uring` fd is closed (releasing kernel fixed-buffer references)
/// strictly BEFORE the backing `HostNumaVmm` / `Pages` allocations are unmapped/freed!
struct DoorbellUring {
    uring: Uring,
    slot_buf: UringSlotBuf,
    pad_buf: Pages,
    prefetch_buf: Pages,
    // Only the proxy thread can touch this registered buffer and its prefix.
    resume_enabled: bool,
    stripe: DemandStripe,
    pending: Option<ReadPrefix>,
    up_slots: Option<UpSlots>,
    up_bytes: u64,
    up_reused: u64,
    full: hits::FullForecasts,
    io: ExpbIoInfo,
    slot_io_bytes: usize,
    w2_max_aligned: usize,
    max_sub_batch: usize,
    last_io: Instant,
    faulted: bool,
}

impl DoorbellUring {
    fn try_new(ctx: &Arc<CudaContext>, file: &ExpertFile, plane_bytes: usize, world_size: u8) -> Option<Self> {
        if !doorbell_uring_enabled_env() {
            return None;
        }
        let io = file.expb_io_info()?;
        if io.w_bytes != plane_bytes || plane_bytes == 0 || io.total_file_bytes < 4096 {
            return None;
        }
        let uring = Uring::new(1024).ok()?;
        let w2_max_aligned = (io.w_bytes + 4096).next_multiple_of(4096);
        let slot_io_bytes = (2 * io.w_bytes + w2_max_aligned).next_multiple_of(4096);
        let total_slot_bytes = DOORBELL_DMA_CHUNK.checked_mul(slot_io_bytes)?;
        // Enforce Linux `<= 1 GiB` per `IORING_REGISTER_BUFFERS` iovec.
        if total_slot_bytes > (1usize << 30) {
            return None;
        }
        // Up to seven mod-8 pads can be in flight together. Give each its own page.
        let pad_buf = Pages::new(7 * 4096, 0).ok()?;
        let prefetch_buf = Pages::new(slot_io_bytes, 0).ok()?;
        // Prefer zero-copy GB10 `HostNumaVmm` (`O_DIRECT` `READ_FIXED` -> `cuMemcpyDtoDAsync_v2`
        // with ZERO CPU `memcpy`!); transparently fall back to `Pages` if VMM or `register` fails.
        let slot_buf = if let Ok(vmm) = HostNumaVmm::alloc(ctx, total_slot_bytes) {
            let regs: [&dyn Memory; 3] = [&vmm, &pad_buf, &prefetch_buf];
            // SAFETY: `uring` is dropped strictly before `slot_buf`/`pad_buf`/`prefetch_buf`.
            if unsafe { uring.register(&regs) }.is_ok() {
                UringSlotBuf::Vmm(vmm)
            } else {
                drop(vmm);
                let pages = Pages::new(total_slot_bytes, 0).ok()?;
                let regs: [&dyn Memory; 3] = [&pages, &pad_buf, &prefetch_buf];
                if unsafe { uring.register(&regs) }.is_err() {
                    return None;
                }
                UringSlotBuf::Pages(pages)
            }
        } else {
            let pages = Pages::new(total_slot_bytes, 0).ok()?;
            let regs: [&dyn Memory; 3] = [&pages, &pad_buf, &prefetch_buf];
            if unsafe { uring.register(&regs) }.is_err() {
                return None;
            }
            UringSlotBuf::Pages(pages)
        };
        let sqes_per_expert =
            2 * io.w_bytes.div_ceil(URING_MDTS_BYTES) + w2_max_aligned.div_ceil(URING_MDTS_BYTES);
        // Repartition the existing allocation. Four slots remain available
        // for demand even if every read-ahead prediction is wrong.
        let up = world_size == 2 && std::env::var("DS41_TP2_LOOKAHEAD_W13").as_deref() == Ok("1");
        let maximum = if up { UP_SLOTS } else { DOORBELL_DMA_CHUNK };
        let max_sub_batch = (960 / sqes_per_expert.max(1)).clamp(1, maximum);
        Some(Self {
            uring,
            slot_buf,
            pad_buf,
            prefetch_buf,
            stripe: DemandStripe::resolve(world_size, std::env::var("DS41_TP2_NVME_STRIPE_POLICY").ok().as_deref()),
            resume_enabled: world_size == 2 && !matches!(
                std::env::var("DS41_TP2_LOOKAHEAD_RESUME").ok().as_deref().map(str::trim),
                Some("0" | "false" | "FALSE" | "no" | "NO")
            ),
            pending: None,
            up_slots: up.then(UpSlots::default),
            up_bytes: 0,
            up_reused: 0,
            full: hits::FullForecasts::default(),
            io,
            slot_io_bytes,
            w2_max_aligned,
            max_sub_batch,
            last_io: Instant::now(),
            faulted: false,
        })
    }

    /// Computes 4K-aligned `(aligned_start, aligned_len, skip)` for an expert's W2 plane.
    fn w2_covering(&self, base: u64) -> Result<(u64, usize, usize)> {
        let start = base + self.io.off_w2 as u64;
        let skip = (start % 4096) as usize;
        let first = start - skip as u64;
        let len = (skip + self.io.w_bytes).next_multiple_of(4096);
        check!(
            len <= self.w2_max_aligned && first + len as u64 <= self.io.total_file_bytes,
            "io_uring W2 covering {first}..+{len} out of bounds"
        );
        Ok((first, len, skip))
    }

    /// Submits registered reads per plane or role (W13, W2). Pad the combined
    /// batch by estimated device commands, even when one large SQE covers
    /// multiple commands. Invoke on_plane_ready when each plane
    /// finishes — overlapping `W1`+`W3` GPU DMA behind `W2` NVMe reads with ZERO CPU `memcpy` when
    /// `slot_buf` is `HostNumaVmm`! Calls `on_sub_batch_end()` whenever another sub-batch will
    /// reuse `slot_buf` so in-flight GPU DMA drains before overwriting `slot_buf`.
    /// A matching prefix stays in its original registered buffer for the suffix.
    /// Returns the byte count already read by lookahead.
    fn read_demand_pipelined<F, G, H>(
        &mut self,
        file: &ExpertFile,
        layer: usize,
        miss_eids: &[u32],
        mut on_plane_ready: F,
        mut on_sub_batch_end: G,
        mut try_publish_w13: Option<H>,
    ) -> Result<usize>
    where
        F: FnMut(usize, usize, &[u8], bool) -> Result<()>,
        G: FnMut() -> Result<()>,
        H: FnMut() -> Result<bool>,
    {
        check!(!self.faulted, "DoorbellUring is faulted");
        let w_bytes = self.io.w_bytes;
        let fd = self.io.fd;
        let is_vmm = self.slot_buf.is_vmm();
        let mut reused = 0;
        let mut base_idx = 0usize;
        while base_idx < miss_eids.len() {
            let sub_end = (base_idx + self.max_sub_batch).min(miss_eids.len());
            let sub_len = sub_end - base_idx;
            let mut rem_plane = [[0u32; 3]; DOORBELL_DMA_CHUNK];
            let mut w2_skips = [0usize; DOORBELL_DMA_CHUNK];
            let mut commands = 0usize;
            let mut total_sqes = 0usize;
            let mut dedicated = None;
            let mut physical: [usize; DOORBELL_DMA_CHUNK] = std::array::from_fn(|i| i);
            let mut prefixes = [0usize; DOORBELL_DMA_CHUNK];
            // Resolve and validate every file range before adding any SQE.
            let mut regions = [(0u64, 0u64, 0usize); DOORBELL_DMA_CHUNK];
            for local in 0..sub_len {
                let eid = miss_eids[base_idx + local];
                let base = file.expb_entry_offset(layer, eid as usize)?;
                let (w2_first, w2_len, w2_skip) = self.w2_covering(base)?;
                regions[local] = (base, w2_first, w2_len);
                w2_skips[local] = w2_skip;
                let prefix = if let Some(up) = &mut self.up_slots {
                    if let Some((slot, bytes)) = up.take(layer, eid) {
                        check!(
                            (UP_SLOTS..DOORBELL_DMA_CHUNK).contains(&slot)
                                && sub_len <= UP_SLOTS
                                && bytes <= 2 * w_bytes,
                            "invalid forecast slot or prefix"
                        );
                        physical[local] = slot;
                        self.up_reused += bytes as u64;
                        bytes
                    } else {
                        0
                    }
                } else {
                    let bytes = ReadPrefix::take_matching(&mut self.pending, layer, eid);
                    if bytes != 0 {
                        dedicated = Some(local);
                    }
                    bytes
                };
                if prefix != 0 {
                    check!(
                        prefix < 2 * w_bytes + w2_len && prefix.is_multiple_of(4096),
                        "invalid lookahead prefix"
                    );
                    prefixes[local] = prefix;
                    reused += prefix;
                }
            }
            let early = try_publish_w13.is_some() && sub_len == miss_eids.len();
            for (local, tag) in self.stripe.reads(&prefixes[..sub_len], w_bytes, early) {
                let (base, w2_first, w2_len) = regions[local];
                let planes = demand_plane_range(tag);
                let offset = planes.start * w_bytes;
                // expb_io_info requires W1 at 0, W3 at w_bytes. Only W2 has
                // a scale gap and possibly a leading partial page.
                let (from, size) = if tag == 2 {
                    (w2_first, w2_len)
                } else {
                    (base + offset as u64, planes.len() * w_bytes)
                };
                let (slot, slot_off, buffer) = if dedicated == Some(local) {
                    (self.prefetch_buf.start(), 0, 2)
                } else {
                    (
                        self.slot_buf.as_memory().start(),
                        physical[local] * self.slot_io_bytes,
                        0,
                    )
                };
                let mut off = plane_prefix_skip(prefixes[local], offset, size);
                while off < size {
                    let len = demand_read_bytes(
                        self.stripe != DemandStripe::Mdts, early && tag == 2, size - off, URING_MDTS_BYTES,
                    );
                    commands += len.div_ceil(URING_MDTS_BYTES);
                    let name = ((local as u64) << 34) | ((tag as u64) << 32) | (len as u64);
                    // SAFETY: each (slot, plane) occurs once. The suffix and prefix are disjoint.
                    // Slot capacity includes the leading and trailing W2 covering bytes.
                    let ok = unsafe {
                        self.uring.push(
                            Work::Read {
                                file: fd,
                                from: from + off as u64,
                                to: slot.add(slot_off + offset + off),
                                len: len as u32,
                                buffer: Some(buffer),
                            },
                            name,
                        )
                    };
                    check!(ok, "io_uring SQ full pushing demand tag {tag}");
                    for plane in planes.clone() {
                        rem_plane[local][plane] += 1;
                    }
                    total_sqes += 1;
                    off += len;
                }
            }
            // CQEs track submitted SQEs. Only IRQ coalescing counts MDTS units.
            let pad_needed = irq_padding(commands);
            for pad in 0..pad_needed {
                // SAFETY: registered buffer 1 has seven disjoint 4 KiB pages.
                let ok = unsafe {
                    self.uring.push(
                        Work::Read {
                            file: fd,
                            from: 0,
                            to: self.pad_buf.start().add(pad * 4096),
                            len: 4096,
                            buffer: Some(1),
                        },
                        URING_PAD_TAG,
                    )
                };
                check!(ok, "io_uring SQ full pushing mod-8 pad read");
                total_sqes += 1;
            }
            submit_uring_all(&mut self.uring, total_sqes, &mut self.faulted)?;

            let slot_io_bytes = self.slot_io_bytes;
            let slot_mem = self.slot_buf.as_memory();
            let lookahead: &dyn Memory = &self.prefetch_buf;
            let source = |local: usize| {
                if dedicated == Some(local) {
                    (lookahead, 0, false)
                } else {
                    (slot_mem, physical[local] * slot_io_bytes, is_vmm)
                }
            };
            // Launch complete planes while the suffix is being read. Even
            // on a callback error we must drain all outstanding CQEs. W2
            // always has a nonempty suffix, so at least one CQE follows.
            let mut ready_error = None;
            'ready: for local in 0..sub_len {
                for plane in 0..(prefixes[local] / w_bytes).min(2) {
                    let (mem, offset, direct) = source(local);
                    let start = offset + plane * w_bytes;
                    if direct {
                        host_to_gpu_dma_fence();
                    }
                    // SAFETY: lookahead reaped the complete plane. Suffix
                    // SQEs and the other slots are disjoint from it.
                    let data = unsafe { disk_bytes(mem, start..start + w_bytes) };
                    if let Err(err) = on_plane_ready(base_idx + local, plane, data, direct) {
                        ready_error = Some(err);
                        break 'ready;
                    }
                }
            }
            // All W1/W3 payloads can already be queued when every miss is
            // prefetched. In that case start the address DMA before W2 CQEs.
            if ready_error.is_none()
                && let Some(poll) = try_publish_w13.as_mut()
                && w13_has_tail(&rem_plane[..sub_len], miss_eids.len())
            {
                match poll() {
                    Ok(true) => try_publish_w13 = None,
                    Ok(false) => {}
                    Err(err) => ready_error = Some(err),
                }
            }
            reap_uring_batch(
                &mut self.uring,
                &mut self.last_io,
                &mut self.faulted,
                total_sqes,
                |name, got| {
                    if let Some(err) = ready_error.take() {
                        return Err(err);
                    }
                    if name == URING_PAD_TAG {
                        check!(got as i32 == 4096, "io_uring mod-8 pad read failed: {}", got as i32);
                        return Ok(());
                    }
                    let local = (name >> 34) as usize;
                    let tag = ((name >> 32) & 3) as usize;
                    check!(local < sub_len, "unexpected demand CQE slot={local}");
                    let planes = demand_plane_range(tag);
                    let joined = self.stripe == DemandStripe::Roles && prefixes[local] < w_bytes;
                    check!(
                        (tag == 2 || (tag == 3) == joined)
                            && planes.clone().all(|p| rem_plane[local][p] > 0),
                        "unexpected demand CQE slot={local} tag={tag}"
                    );
                    let expected_len = (name & 0xFFFF_FFFF) as i32;
                    check!(
                        expected_len > 0 && got as i32 == expected_len,
                        "io_uring demand read failed/short: got={} expected={expected_len}",
                        got as i32
                    );
                    for plane in planes.clone() {
                        rem_plane[local][plane] -= 1;
                        if rem_plane[local][plane] != 0 {
                            continue;
                        }
                        let (mem, slot_off, direct) = source(local);
                        if direct {
                            host_to_gpu_dma_fence();
                        }
                        let byte_off = match plane {
                            0 => slot_off,
                            1 => slot_off + w_bytes,
                            _ => slot_off + 2 * w_bytes + w2_skips[local],
                        };
                        // SAFETY: all SQEs for `(local, plane)` have completed and no other thread touches this slot.
                        let slice = unsafe { disk_bytes(mem, byte_off..byte_off + w_bytes) };
                        on_plane_ready(base_idx + local, plane, slice, direct)?;
                    }
                    // No extra synchronization. Poll only while draining the W2 tail.
                    if let Some(poll) = try_publish_w13.as_mut()
                        && (tag == 2 || rem_plane[local][planes.start] == 0)
                        && w13_has_tail(&rem_plane[..sub_len], miss_eids.len())
                        && poll()?
                    {
                        try_publish_w13 = None;
                    }
                    Ok(())
                },
            )?;
            if sub_end < miss_eids.len() {
                on_sub_batch_end()?;
            }
            base_idx = sub_end;
        }
        Ok(reused)
    }

    /// Leave W1/W3 directly in registered demand memory. Every new batch
    /// starts after the prior batch's GPU synchronization, so no slot can
    /// still be in use by a previous promotion.
    fn predict_up(
        &mut self,
        file: &ExpertFile,
        layer: usize,
        eid: u32,
        doorbell: &[AtomicU32],
        req: u32,
        stop: &AtomicBool,
    ) -> Result<()> {
        check!(!self.faulted, "faulted W1/W3 forecast reader");
        // Starting an invalidated job would evict a useful future slot even
        // if the first submission were already too late.
        if doorbell[0].load(Ordering::Acquire) != req
            || stop.load(Ordering::Acquire)
            || hits::reached(doorbell, layer)
        {
            return Ok(());
        }
        let start = file.expb_entry_offset(layer, eid as usize)?;
        let len = self.io.w_bytes * 2;
        let up = self.up_slots.as_mut().expect("W1/W3 lane configured");
        let (slot, mut completed) = up.start(layer, eid);
        while completed < len {
            if doorbell[0].load(Ordering::Acquire) != req
                || stop.load(Ordering::Acquire)
                || hits::reached(doorbell, layer)
            {
                break;
            }
            let n = (len - completed).min(URING_LOOKAHEAD_QUANTUM_BYTES);
            let mut offset = 0;
            let mut sqes = 0;
            while offset < n {
                let size = demand_read_bytes(self.stripe != DemandStripe::Mdts, false, n - offset, URING_MDTS_BYTES);
                let at = completed + offset;
                // SAFETY: the lane has exclusive access to one slot in
                // [4,8). Offsets are within the first two contiguous planes.
                let ok = unsafe {
                    self.uring.push(
                        Work::Read {
                            file: self.io.fd,
                            from: start + at as u64,
                            to: self.slot_buf.as_memory().start().add(slot * self.slot_io_bytes + at),
                            len: size as u32,
                            buffer: Some(0),
                        },
                        size as u64,
                    )
                };
                check!(ok, "W1/W3 forecast queue full");
                offset += size;
                sqes += 1;
            }
            submit_uring_all(&mut self.uring, sqes, &mut self.faulted)?;
            reap_uring_batch(
                &mut self.uring,
                &mut self.last_io,
                &mut self.faulted,
                sqes,
                |expected, got| {
                    check!(u64::from(got) == expected, "short W1/W3 prediction: {}", got as i32);
                    Ok(())
                },
            )?;
            completed += n;
            self.up_bytes += n as u64;
        }
        up.save(slot, ReadPrefix { layer, eid, completed });
        Ok(())
    }

    /// Preemptible lookahead read in `512 KiB` (`4 x 128 KiB` `READ_FIXED`, `~80 us`) quanta:
    /// checks `doorbell_host[0] != last_req` BEFORE every `512 KiB` quantum so a real GPU demand
    /// miss NEVER blocks behind an in-flight `9 MiB` lookahead read! Returns `Ok(true)` if the
    /// whole expert finished unpreempted, or `Ok(false)` if preempted cleanly.
    /// Only the negotiated ordered ring has reliable all-hit progress.
    fn read_lookahead_preemptible<const ORDERED: bool>(
        &mut self,
        file: &ExpertFile,
        layer: usize,
        eid: u32,
        dst: &mut [Vec<u8>; 3],
        doorbell_host: &[std::sync::atomic::AtomicU32],
        last_req: u32,
        stop: &AtomicBool,
    ) -> Result<bool> {
        if self.faulted {
            return Ok(false);
        }
        let base = file.expb_entry_offset(layer, eid as usize)?;
        let (w2_first, w2_len, w2_skip) = self.w2_covering(base)?;
        let w_bytes = self.io.w_bytes;
        let fd = self.io.fd;
        let regions: [(u64, usize, usize); 2] = [(base, 0, 2 * w_bytes), (w2_first, 2 * w_bytes, w2_len)];
        // Claim this buffer before submitting any writes, including on error paths.
        let prefix = ReadPrefix::take_matching(&mut self.pending, layer, eid);
        self.pending = None;
        for (file_start, buf_start, region_len) in regions {
            let mut off = plane_prefix_skip(prefix, buf_start, region_len);
            while off < region_len {
                if stop.load(Ordering::Acquire) {
                    return Ok(false);
                }
                // No in-flight requests here. A stale prefix is discarded, never
                // published to demand. An earlier hit cannot suppress a real miss.
                if ORDERED
                    && self
                        .full
                        .stale(doorbell_host, layer, buf_start + off, 2 * w_bytes + w2_len)
                {
                    return Ok(false);
                }
                if doorbell_host[0].load(Ordering::Acquire) != last_req {
                    if self.resume_enabled {
                        if ORDERED {
                            self.full.demand_yields += 1;
                        }
                        // Only completed, length-checked quanta can be handed to demand.
                        let completed = buf_start + off;
                        if completed > 0 {
                            self.pending = Some(ReadPrefix { layer, eid, completed });
                        }
                        return Ok(false);
                    }
                    // Legacy mode finishes matching predictions at the speculative queue depth.
                    // If so, finish the last 1-2 MiB instead of throwing away 70-85% already read!
                    let req_layer = doorbell_host[3].load(Ordering::Relaxed) as usize;
                    let mut wanted_now = false;
                    if req_layer == layer {
                        let req_n = (doorbell_host[4].load(Ordering::Relaxed) as usize).min(EXPERTS);
                        for k in 0..req_n {
                            if doorbell_host[8 + k].load(Ordering::Relaxed) == eid {
                                wanted_now = true;
                                break;
                            }
                        }
                    }
                    if !wanted_now {
                        if ORDERED {
                            self.full.demand_yields += 1;
                        }
                        return Ok(false);
                    }
                }
                let q_len = URING_LOOKAHEAD_QUANTUM_BYTES.min(region_len - off);
                let mut sqes = 0usize;
                let mut sub = 0usize;
                while sub < q_len {
                    let len = URING_MDTS_BYTES.min(q_len - sub);
                    let to = unsafe { self.prefetch_buf.start().add(buf_start + off + sub) };
                    // SAFETY: `prefetch_buf` is registered at buffer 2 and uniquely owned here.
                    let ok = unsafe {
                        self.uring.push(
                            Work::Read {
                                file: fd,
                                from: file_start + (off + sub) as u64,
                                to,
                                len: len as u32,
                                buffer: Some(2),
                            },
                            len as u64,
                        )
                    };
                    check!(ok, "io_uring SQ full pushing lookahead read");
                    sqes += 1;
                    sub += len;
                }
                submit_uring_all(&mut self.uring, sqes, &mut self.faulted)?;
                reap_uring_batch(&mut self.uring, &mut self.last_io, &mut self.faulted, sqes, |name, got| {
                    check!(got as i32 == name as i32, "io_uring lookahead read failed: {}", got as i32);
                    Ok(())
                })?;
                if ORDERED {
                    self.full.read_bytes += q_len as u64;
                }
                off += q_len;
            }
        }
        if ORDERED {
            // The final quantum may have raced an all-hit. Avoid the full
            // host copy but leave the cache path intact for a matching miss.
            let total = 2 * w_bytes + w2_len;
            if self.full.stale(doorbell_host, layer, total, total) {
                return Ok(false);
            }
            self.full.finished += 1;
        }
        // SAFETY: all lookahead SQEs have completed and `prefetch_buf` is exclusively owned here.
        unsafe {
            let mem: &dyn Memory = &self.prefetch_buf;
            dst[0].copy_from_slice(disk_bytes(mem, 0..w_bytes));
            dst[1].copy_from_slice(disk_bytes(mem, w_bytes..2 * w_bytes));
            dst[2].copy_from_slice(disk_bytes(mem, 2 * w_bytes + w2_skip..2 * w_bytes + w2_skip + w_bytes));
        }
        Ok(true)
    }

    /// Keeps GB10 NVMe in PS0 active state (`7 ms < 25 ms` Stage-1 APST sleep cliff).
    fn maybe_apst_keepalive(&mut self) {
        if self.faulted || self.last_io.elapsed() < URING_APST_KEEPALIVE {
            return;
        }
        // SAFETY: `pad_buf` is registered at buffer 1 (4 KiB).
        let ok = unsafe {
            self.uring.push(
                Work::Read { file: self.io.fd, from: 0, to: self.pad_buf.start(), len: 4096, buffer: Some(1) },
                URING_PAD_TAG,
            )
        };
        if !ok {
            return;
        }
        if submit_uring_all(&mut self.uring, 1, &mut self.faulted).is_ok() {
            let _ = reap_uring_batch(&mut self.uring, &mut self.last_io, &mut self.faulted, 1, |_, _| Ok(()));
        }
    }
}

/// Parallel `O_DIRECT` pread worker count for `PrefillStreamWorker` (`DS41_PREFILL_IO_WORKERS`, default 32
/// matching Odin's measured 6.41 GB/s sweet spot in `#212`; direct `O_DIRECT` into aligned plane buffers
/// keeps per-worker scratch at only ~3 MiB = ~96 MiB total!).
fn prefill_io_workers_env() -> usize {
    std::env::var("DS41_PREFILL_IO_WORKERS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 32))
        .unwrap_or(32)
}

/// Enable compiled SM121a prefill MoE kernels (`copied_64`/`copied_128` W1+W3 and
/// `down_32_by_64_1152`/`down_by_expert_1152` W2) for batched prefill `count >= 32` (default ON).
fn prefill_fast_kernels_env() -> bool {
    !matches!(
        std::env::var("DS41_PREFILL_FAST_KERNELS").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Enable SM121a hardware-TMA warp-specialized prefill W1+W3 (`up_96` for `512..4096` rows,
/// `up_team` for `>= 4096` rows; `DS41_TP2_PREFILL_TMA=1` default ON, `=0` fallback to `copied_128`).
fn prefill_tma_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_TP2_PREFILL_TMA").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Enable 128-row double-buffered `cp.async` prefill W2 (`kernels.prefill.down_1152`, matching
/// Knapcio `rt_prefill_moe_w2_p24a_kernel<I=1152>`) with L2-grouped band accumulation for
/// `count > 512 && inner == 1152` (`DS41_TP2_PREFILL_W2_P24A=1` default ON, `=0` fallback to
/// `down_by_expert_1152`). Halves W2 weight DRAM reads vs 64-row `down_by_expert_1152`!
fn prefill_w2_p24a_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_TP2_PREFILL_W2_P24A").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Requested only for full-SP prefill. Other MoE paths leave the original
/// owner reduction in charge of rows.output.
pub(super) struct OwnerOutput {
    destination: std::ops::Range<usize>,
    split: [u32; 5],
    complete: bool,
}

/// Sub-batch size for cancellable speculative prefill NVMe streaming (`32` experts = ~`276 MiB`
/// = `~43 ms` at 6.4 GB/s, saturating all 32 parallel `O_DIRECT` workers!).
const PREFILL_STREAM_CHUNK: usize = 32;

enum PrefillPlaneBuf {
    Empty,
    Vmm(HostNumaVmm),
    Heap(Vec<u8>),
}

impl PrefillPlaneBuf {
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Vmm(v) => v.req_bytes,
            Self::Heap(v) => v.len(),
        }
    }

    fn is_vmm(&self) -> bool {
        matches!(self, Self::Vmm(_))
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Empty => &[],
            Self::Vmm(v) => v.as_slice(),
            Self::Heap(v) => v.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Empty => &mut [],
            Self::Vmm(v) => v.as_mut_slice(),
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

/// Reusable zero-alloc `HostNumaVmm` (`2 MiB`-aligned hugepages, falling back to `64 KiB`-aligned
/// `Vec<u8>`) flat host plane buffers (`[w1, w3, w2]`) ping-ponged between the main thread and
/// `PrefillStreamWorker` so `O_DIRECT` reads land straight in GPU-accessible `HOST_NUMA` memory
/// and upload via hardware `cuMemcpyDtoDAsync_v2` at `~200 GB/s` (eliminating pageable bounce!).
struct PrefillStreamBank {
    ctx: Option<Arc<CudaContext>>,
    // Registered ring drops BEFORE its planes, including on worker shutdown.
    fixed: Option<Uring>,
    planes: [PrefillPlaneBuf; 3],
    offsets: [usize; 3],
    w_bytes: usize,
    pending_w2: Option<refill::PendingW2>,
}

impl PrefillStreamBank {
    const ALIGN: usize = 65536;

    fn new(ctx: Option<Arc<CudaContext>>, w_bytes: usize) -> Self {
        Self {
            ctx,
            fixed: None,
            planes: [PrefillPlaneBuf::Empty, PrefillPlaneBuf::Empty, PrefillPlaneBuf::Empty],
            offsets: [0; 3],
            w_bytes,
            pending_w2: None,
        }
    }

    // Planes grow and fall back independently. Recompute after any delta repair.
    fn vmm_planes(&self) -> [bool; 3] {
        self.planes.each_ref().map(PrefillPlaneBuf::is_vmm)
    }

    fn publish_reads(&self) {
        if self.vmm_planes().contains(&true) {
            host_to_gpu_dma_fence();
        }
    }

    fn ensure_experts(&mut self, count: usize) -> Result<()> {
        self.ensure_experts_preserving(0, count)
    }

    // A decoder bank left by the preceding pass may be much larger than a
    // wave. Retire it before allocating the other half of the pair.
    fn limit_for_waves(&mut self) {
        let room = waves::BANK * self.w_bytes + Self::ALIGN;
        if self.planes.iter().any(|plane| plane.len() > room) {
            self.release();
        }
    }

    /// Ensures each plane holds at least `count` experts while preserving the first
    /// `keep_experts` already-read experts if the buffer must grow.
    fn ensure_experts_preserving(&mut self, keep_experts: usize, count: usize) -> Result<()> {
        check!(
            self.pending_w2.is_none(),
            "cannot resize prefill bank during W2 transfer"
        );
        let need = count
            .checked_mul(self.w_bytes)
            .ok_or_else(|| Error::new("prefill bank size overflow"))?;
        if need == 0 {
            return Ok(());
        }
        let keep_bytes = keep_experts
            .min(count)
            .checked_mul(self.w_bytes)
            .ok_or_else(|| Error::new("prefill bank keep size overflow"))?;
        let alloc_heap = need.checked_add(Self::ALIGN).ok_or_else(|| Error::new("prefill bank align overflow"))?;
        for (plane, off) in self.planes.iter_mut().zip(self.offsets.iter_mut()) {
            let have = plane.len().saturating_sub(*off);
            if have >= need {
                continue;
            }
            self.fixed = None; // Never move or free a registered plane.
            if keep_bytes == 0 {
                // Drop old allocation first when nothing needs preserving so peak RAM never doubles.
                *plane = PrefillPlaneBuf::Empty;
                *off = 0;
            }
            let mut next_off = 0usize;
            let mut next_plane = if let Some(ctx) = &self.ctx
                && let Ok(vmm) = HostNumaVmm::alloc(ctx, need)
            {
                // `HostNumaVmm` is >= 2 MiB aligned (strictly a multiple of `Self::ALIGN = 64 KiB`).
                PrefillPlaneBuf::Vmm(vmm)
            } else {
                let buf = vec![0u8; alloc_heap];
                next_off = buf.as_ptr().align_offset(Self::ALIGN);
                PrefillPlaneBuf::Heap(buf)
            };
            if keep_bytes > 0 && have >= keep_bytes {
                next_plane.as_mut_slice()[next_off..next_off + keep_bytes]
                    .copy_from_slice(&plane.as_slice()[*off..*off + keep_bytes]);
            }
            *plane = next_plane;
            *off = next_off;
        }
        Ok(())
    }

    fn aligned_slices_mut(&mut self, count: usize) -> [&mut [u8]; 3] {
        self.aligned_slices_at_mut(0, count)
    }

    fn aligned_slices_at_mut(&mut self, start_idx: usize, count: usize) -> [&mut [u8]; 3] {
        let base = start_idx * self.w_bytes;
        let need = count * self.w_bytes;
        let [p0, p1, p2] = &mut self.planes;
        let [o0, o1, o2] = self.offsets;
        [
            &mut p0.as_mut_slice()[o0 + base..o0 + base + need],
            &mut p1.as_mut_slice()[o1 + base..o1 + base + need],
            &mut p2.as_mut_slice()[o2 + base..o2 + base + need],
        ]
    }

    fn plane_slice(&self, plane: usize, idx: usize) -> &[u8] {
        debug_assert!(plane != 2 || self.pending_w2.is_none());
        let start = self.offsets[plane] + idx * self.w_bytes;
        &self.planes[plane].as_slice()[start..start + self.w_bytes]
    }

    /// Releases the ~1.05 GiB flat prefill bank back to the OS (`cuMemUnmap`/`cuMemRelease` or
    /// `Vec` free) when switching to decode passes so steady-state decode keeps maximum free RAM!
    fn release(&mut self) {
        self.fixed = None;
        for plane in &mut self.planes {
            *plane = PrefillPlaneBuf::Empty;
        }
        self.offsets = [0; 3];
    }
}

fn prefill_cold_slices<'a>(
    bank: Option<&'a PrefillStreamBank>,
    fallback: &'a HashMap<u32, [Vec<u8>; 3]>,
    positions: &'a [usize; EXPERTS],
    plane: usize,
    ids: &'a [u32],
) -> impl Iterator<Item = (u32, &'a [u8])> {
    ids.iter().copied().map(move |eid| {
        let slot = positions[eid as usize];
        let data = match bank {
            Some(bank) if slot != usize::MAX => bank.plane_slice(plane, slot),
            _ => fallback[&eid][plane].as_slice(),
        };
        (eid, data)
    })
}

enum PrefillJob {
    Read {
        layer: usize,
        cold_ids: Vec<u32>,
        bank: PrefillStreamBank,
        routes: Option<Arc<PrefillRoutes>>,
    },
    Stop,
}

struct PrefillReady {
    layer: usize,
    cold_ids: Vec<u32>,
    bank: PrefillStreamBank,
    result: Result<()>,
    pruned: usize,
    nvme_us: u64,
    parked_us: u64,
    before_exact: usize,
}

/// Enable double-buffered `PrefillStreamBank` ping-pong (`DS41_PREFILL_DOUBLE_BANK`, auto-enabled
/// when `>= 5.5 GiB` RAM is free, `=0` forces single bank) so `PrefillStreamWorker` starts reading
/// layer `L+1` the microsecond `take_layer(L)` pops `bank_a`, eliminating the `upload_done` SSD gap!
fn prefill_double_bank_enabled() -> bool {
    match std::env::var("DS41_PREFILL_DOUBLE_BANK").ok().as_deref().map(str::trim) {
        Some("0" | "false" | "FALSE" | "no" | "NO") => false,
        Some("1" | "true" | "TRUE" | "yes" | "YES") => true,
        _ => read_mem_available_mib().is_some_and(|avail| avail >= 5500),
    }
}

/// Enable `io_uring` `O_DIRECT` `128 KiB` MDTS streaming inside `PrefillStreamWorker`
/// (`DS41_PREFILL_URING=1` default ON on Linux; automatic fallback to `pread` on macOS/error).
fn prefill_uring_enabled_env() -> bool {
    !matches!(
        std::env::var("DS41_PREFILL_URING").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

/// Prefill has its own stripe policy so decode A/Bs keep identical prompt I/O.
/// Keep the existing sub-batch cap, including the unaligned W2 scratch space.
struct PrefillUring {
    uring: Uring,
    fixed: refill::Fixed,
    pad_buf: Pages,
    w2_scratch: Pages,
    io: ExpbIoInfo,
    w2_max_aligned: usize,
    max_batch: usize,
    large: bool,
    last_io: Instant,
    faulted: bool,
}

impl PrefillUring {
    fn try_new(file: &ExpertFile, w_bytes: usize, world_size: u8) -> Option<Self> {
        if !prefill_uring_enabled_env() {
            return None;
        }
        let io = file.expb_io_info()?;
        if io.w_bytes != w_bytes || w_bytes == 0 || !w_bytes.is_multiple_of(4096) || io.off_w1 != 0 || io.off_w3 != w_bytes {
            return None;
        }
        let uring = Uring::new(1024).ok()?;
        let pad_buf = Pages::new(7 * 4096, 0).ok()?;
        let w2_max_aligned = (io.w_bytes + 4096).next_multiple_of(4096);
        let sqes_per_expert = 2 * io.w_bytes.div_ceil(URING_MDTS_BYTES) + w2_max_aligned.div_ceil(URING_MDTS_BYTES);
        let max_batch = (960 / sqes_per_expert.max(1)).clamp(1, 12);
        let w2_scratch_bytes = if io.off_w2.is_multiple_of(4096) { 4096 } else { max_batch * w2_max_aligned };
        let w2_scratch = Pages::new(w2_scratch_bytes, 0).ok()?;
        Some(Self {
            uring,
            fixed: refill::Fixed::requested(world_size, std::env::var("DS41_TP2_PREFILL_FIXED").ok().as_deref()),
            pad_buf,
            w2_scratch,
            io,
            w2_max_aligned,
            max_batch,
            large: world_size == 2
                && std::env::var("DS41_TP2_PREFILL_STRIPE_POLICY").as_deref() == Ok("large"),
            last_io: Instant::now(),
            faulted: false,
        })
    }

    fn read_chunk_into_planes(
        &mut self,
        file: &ExpertFile,
        layer: usize,
        eids: &[u32],
        planes: &mut [&mut [u8]; 3],
    ) -> Result<()> {
        check!(!self.faulted, "PrefillUring is faulted");
        let w_bytes = self.io.w_bytes;
        let fd = self.io.fd;
        let direct_w2 = self.io.off_w2.is_multiple_of(4096);
        // Aligned packs only allocate a dummy scratch page. Never use it
        // as a fallback for a misaligned destination.
        check!(
            planes.iter().all(|p| p.len() / w_bytes >= eids.len())
                && planes[..if direct_w2 { 3 } else { 2 }].iter()
                    .all(|p| (p.as_ptr() as usize).is_multiple_of(4096)),
            "PrefillUring requires sufficiently large, aligned plane slices"
        );
        let mut base_idx = 0usize;
        while base_idx < eids.len() {
            let sub_end = (base_idx + self.max_batch).min(eids.len());
            let sub_len = sub_end - base_idx;
            let mut w2_skips = [0usize; 12];
            let mut commands = 0usize;
            let mut total_sqes = 0usize;
            for local in 0..sub_len {
                let global = base_idx + local;
                let eid = eids[global];
                let base = file.expb_entry_offset(layer, eid as usize)?;
                let dst_off = global * w_bytes;
                // Plane 0 (`W1`) & Plane 1 (`W3`): direct 4K-aligned `IORING_OP_READ`.
                for plane in 0..2usize {
                    let f_base = base + (plane * w_bytes) as u64;
                    let p_ptr = unsafe { planes[plane].as_mut_ptr().add(dst_off) };
                    let mut off = 0usize;
                    while off < w_bytes {
                        let len = demand_read_bytes(self.large, false, w_bytes - off, URING_MDTS_BYTES);
                        commands += len.div_ceil(URING_MDTS_BYTES);
                        let ok = unsafe {
                            self.uring.push(
                                Work::Read {
                                    file: fd,
                                    from: f_base + off as u64,
                                    to: p_ptr.add(off),
                                    len: len as u32,
                                    buffer: None,
                                },
                                len as u64,
                            )
                        };
                        check!(ok, "PrefillUring SQ full pushing W1/W3");
                        total_sqes += 1;
                        off += len;
                    }
                }
                // Plane 2 (`W2`): direct when 4K-aligned, else via aligned `w2_scratch`.
                let w2_start = base + self.io.off_w2 as u64;
                let (w2_first, w2_len, w2_skip) = if direct_w2 {
                    (w2_start, w_bytes, 0usize)
                } else {
                    let skip = (w2_start % 4096) as usize;
                    let first = w2_start - skip as u64;
                    let len = (skip + w_bytes).next_multiple_of(4096);
                    check!(
                        len <= self.w2_max_aligned && first + len as u64 <= self.io.total_file_bytes,
                        "PrefillUring W2 covering out of bounds"
                    );
                    (first, len, skip)
                };
                w2_skips[local] = w2_skip;
                let w2_dst = if direct_w2 {
                    unsafe { planes[2].as_mut_ptr().add(dst_off) }
                } else {
                    unsafe { self.w2_scratch.start().add(local * self.w2_max_aligned) }
                };
                let mut off = 0usize;
                while off < w2_len {
                    let len = demand_read_bytes(self.large, false, w2_len - off, URING_MDTS_BYTES);
                    commands += len.div_ceil(URING_MDTS_BYTES);
                    let ok = unsafe {
                        self.uring.push(
                            Work::Read {
                                file: fd,
                                from: w2_first + off as u64,
                                to: w2_dst.add(off),
                                len: len as u32,
                                buffer: None,
                            },
                            len as u64,
                        )
                    };
                    check!(ok, "PrefillUring SQ full pushing W2");
                    total_sqes += 1;
                    off += len;
                }
            }
            let pad_needed = irq_padding(commands);
            for pad in 0..pad_needed {
                // Mod-8 padding needs at most seven disjoint destinations.
                let ok = unsafe {
                    self.uring.push(
                        Work::Read {
                            file: fd,
                            from: 0,
                            to: self.pad_buf.start().add(pad * 4096),
                            len: 4096,
                            buffer: None,
                        },
                        URING_PAD_TAG,
                    )
                };
                check!(ok, "PrefillUring SQ full pushing mod-8 pad");
                total_sqes += 1;
            }
            submit_uring_all(&mut self.uring, total_sqes, &mut self.faulted)?;
            reap_uring_batch(&mut self.uring, &mut self.last_io, &mut self.faulted, total_sqes, |name, got| {
                if name == URING_PAD_TAG {
                    check!(got as i32 == 4096, "PrefillUring mod-8 pad failed: {}", got as i32);
                    return Ok(());
                }
                check!(got as i32 == name as i32, "PrefillUring read failed: got={} expected={}", got as i32, name);
                Ok(())
            })?;
            if !direct_w2 {
                let scratch_mem: &dyn Memory = &self.w2_scratch;
                for local in 0..sub_len {
                    let dst_off = (base_idx + local) * w_bytes;
                    let src_off = local * self.w2_max_aligned + w2_skips[local];
                    let src = unsafe { disk_bytes(scratch_mem, src_off..src_off + w_bytes) };
                    planes[2][dst_off..dst_off + w_bytes].copy_from_slice(src);
                }
            }
            base_idx = sub_end;
        }
        Ok(())
    }
}

struct PrefillGuess {
    kept: [usize; LAYERS],
    threshold: usize,
    budget: usize,
    ids: Pinned<u32>,
    /// Layer and length of the D2H copy queued alongside the current CSR.
    queued: Option<(usize, usize)>,
    next: Option<(usize, Arc<PrefillRoutes>)>,
}

/// Cancellable background `O_DIRECT` next-layer cold-expert prefetcher (`DS41_PREFILL_STREAM=1`)
/// with double-buffered `PrefillStreamBank` ping-pong (`bank` + `spare_bank`) and zero-spawn
/// `PrefillUring` (`io_uring` `128 KiB` MDTS + mod-8 pad directly into `HostNumaVmm`).
struct PrefillStreamWorker {
    ctx: Arc<CudaContext>,
    tx: Option<mpsc::Sender<PrefillJob>>,
    rx: mpsc::Receiver<PrefillReady>,
    thread: Option<JoinHandle<()>>,
    cancel: Arc<AtomicBool>,
    bank: Option<PrefillStreamBank>,
    spare_bank: Option<PrefillStreamBank>,
    in_flight_layer: Option<usize>,
    prune_enabled: bool,
    trace_rank: Option<usize>,
    guess: Option<PrefillGuess>,
    routes: Option<Arc<PrefillRoutes>>,
    pruned: usize,
    staging_seen: bool,
    wave_layers: usize,
    double_until: usize,
    plan: Vec<Vec<u32>>,
    w_bytes: usize,
}

impl PrefillStreamWorker {
    fn start(device: &Device, path: &Path, rank: usize, world_size: u8, w_bytes: usize) -> Result<Self> {
        let ctx = Arc::clone(device.context());
        let ctx_bg = Arc::clone(&ctx);
        let mut file = ExpertFile::open(path, rank, world_size as usize)?;
        let workers = prefill_io_workers_env();
        let prune_enabled = world_size == 2
            && !matches!(
                std::env::var("DS41_TP2_PREFILL_PRUNE").ok().as_deref().map(str::trim),
                Some("0" | "false" | "FALSE" | "no" | "NO")
            );
        // Opt in with the minimum number of sampled rows selecting an expert.
        let threshold = std::env::var("DS41_PREFILL_STREAM_GUESS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let guess = if prune_enabled && threshold > 0 {
            // Only scratch after the exact CSR has been built. Bound host
            // storage to one 16K chunk, even when the input is longer.
            let budget = std::env::var("DS41_TP2_GUESS_ROWS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(GUESS_ROWS)
                .clamp(GUESS_ROWS, 16_384);
            Some(PrefillGuess {
                budget,
                kept: [0; LAYERS],
                threshold,
                ids: device.pinned("h_prefill_guess_ids", budget * CHOSEN)?,
                queued: None,
                next: None,
            })
        } else {
            None
        };
        let (job_tx, job_rx) = mpsc::channel::<PrefillJob>();
        let (done_tx, done_rx) = mpsc::channel::<PrefillReady>();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let handle = std::thread::Builder::new()
            .name(format!("tp{world_size}-r{rank}-prefill-stream"))
            .spawn(move || {
                let _ = ctx_bg.bind_to_thread();
                let mut pf_uring = PrefillUring::try_new(&file, w_bytes, world_size);
                let refill = refill::enabled(world_size, pf_uring.as_ref());
                let split_w13 = refill && std::env::var("DS41_TP2_PREFILL_SPLIT_W13").as_deref() == Ok("1");
                if world_size == 2 {
                    let stripe = match &pf_uring {
                        Some(u) if u.large => "large",
                        Some(_) => "mdts128k",
                        None => "pread",
                    };
                    eprintln!("TP2_PREFILL_IO rank={rank} stripe={stripe} refill={refill} split_w13={split_w13}");
                }
                let track_reads = mover_engram::store::track_bank_reads(world_size as u32);
                let mut scratch: Vec<Vec<u8>> = (0..workers).map(|_| Vec::new()).collect();
                while let Ok(job) = job_rx.recv() {
                    match job {
                        PrefillJob::Stop => break,
                        PrefillJob::Read {
                            layer,
                            mut cold_ids,
                            mut bank,
                            mut routes,
                        } => {
                            let mut pruned = 0;
                            let mut before_exact = None;
                            let t0 = Instant::now();
                            let mut parked = Duration::ZERO;
                            let mut done = 0usize;
                            let mut down_start = None;
                            let mut result = bank.ensure_experts(cold_ids.len());
                            if result.is_ok() && refill {
                                let mode = if split_w13 {
                                    refill::Read::SplitUp
                                } else {
                                    refill::Read::Full
                                };
                                result = pf_uring
                                    .as_mut()
                                    .expect("refill requires uring")
                                    .read_replenished(
                                        &file,
                                        layer,
                                        &mut cold_ids,
                                        &mut bank,
                                        &mut routes,
                                        &cancel_bg,
                                        track_reads,
                                        &mut done,
                                        &mut before_exact,
                                        &mut pruned,
                                        &mut parked,
                                        mode,
                                    )
                                    .map(|start| down_start = start);
                            } else if result.is_ok() {
                                while done < cold_ids.len() {
                                    if cancel_bg.load(Ordering::Acquire) {
                                        break;
                                    }
                                    if let Some(r) = &routes {
                                        parked += r.wait_for_suffix(done, Duration::from_secs(1));
                                        if cancel_bg.load(Ordering::Acquire) {
                                            break;
                                        }
                                    }
                                    // Recheck routing between uring submissions. Never move a slot
                                    // that has already been filled or cancel a routed read.
                                    if let Some(skipped) = routes.as_ref().and_then(|r| r.prune(&mut cold_ids, done)) {
                                        before_exact = Some(done);
                                        pruned = skipped;
                                        routes = None;
                                        if done == cold_ids.len() {
                                            break;
                                        }
                                    }
                                    let batch = if let Some(r) = &routes {
                                        r.batch_size(done, pf_uring.as_ref().map_or(PREFILL_STREAM_CHUNK, |u| u.max_batch))
                                    } else {
                                        PREFILL_STREAM_CHUNK
                                    };
                                    let chunk_end = (done + batch).min(cold_ids.len());
                                    let chunk = &cold_ids[done..chunk_end];
                                    let mut slices = bank.aligned_slices_at_mut(done, chunk.len());
                                    let reading = track_reads.then(|| mover_engram::store::BankRead::begin_at(layer));
                                    let step_res = if let Some(u) = pf_uring.as_mut() {
                                        u.read_chunk_into_planes(&file, layer, chunk, &mut slices)
                                    } else {
                                        file.read_many_into_planes(layer, chunk, &mut slices, &mut scratch, true)
                                    };
                                    drop(reading);
                                    if let Err(err) = step_res {
                                        result = Err(err);
                                        break;
                                    }
                                    done = chunk_end;
                                }
                            }
                            bank.publish_reads();
                            let nvme_us = t0.elapsed().saturating_sub(parked).as_micros() as u64;
                            let read_eids = cold_ids[..done].to_vec();
                            let down = down_start.map(|start| (start, bank.defer_w2(layer, done - start)));
                            if done_tx
                                .send(PrefillReady {
                                    layer,
                                    cold_ids: read_eids,
                                    bank,
                                    result,
                                    pruned,
                                    nvme_us,
                                    parked_us: parked.as_micros() as u64,
                                    before_exact: before_exact.unwrap_or(done),
                                })
                                .is_err()
                            {
                                break;
                            }
                            if let Some((start, (third, tx))) = down {
                                cold_ids.truncate(done);
                                let read = pf_uring.as_mut().expect("refill requires uring").finish_down(
                                    &file,
                                    layer,
                                    &mut cold_ids,
                                    third,
                                    start,
                                    track_reads,
                                );
                                // An abandoned consumer can drop the result. All CQEs
                                // are already drained or the DMA storage quarantined.
                                let _ = tx.send(read);
                            }
                        }
                    }
                }
                drop(pf_uring);
            })
            .during("spawn PrefillStreamWorker")?;
        Ok(Self {
            ctx: Arc::clone(&ctx),
            tx: Some(job_tx),
            rx: done_rx,
            thread: Some(handle),
            cancel,
            bank: Some(PrefillStreamBank::new(Some(Arc::clone(&ctx)), w_bytes)),
            spare_bank: None,
            in_flight_layer: None,
            prune_enabled,
            trace_rank: (world_size == 2 && std::env::var("DS41_TP2_PREFILL_TIMING").as_deref() == Ok("layers"))
                .then_some(rank),
            guess,
            routes: None,
            pruned: 0,
            staging_seen: false,
            wave_layers: 0,
            double_until: 0,
            plan: Vec::new(),
            w_bytes,
        })
    }

    fn cancel_read(&self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(routes) = &self.routes {
            routes.release();
        }
    }

    fn guess_rows(&self, layer: usize) -> Option<(usize, usize)> {
        let guess = self.guess.as_ref()?;
        let kept = *guess.kept.get(layer + 1)?;
        (kept != 0 && self.in_flight_layer == Some(layer) && !self.plan.get(layer + 1)?.is_empty())
            .then_some((kept, guess.budget))
    }

    /// Called after the existing CSR synchronization, before either bank
    /// starts the next layer. Ignore stale samples from a previous chunk.
    fn apply_guess(&mut self, layer: usize) -> Result<()> {
        if let Some(guess) = &mut self.guess
            && let Some((target, n)) = guess.queued.take()
            && target == layer + 1
            && let Some(cold) = self.plan.get_mut(target)
        {
            let ids = guess.ids.values(..n)?;
            let routes = PrefillRoutes::sampled(cold, &ids, guess.threshold);
            guess.next = Some((target, Arc::new(routes)));
        }
        Ok(())
    }

    fn drain(&mut self) {
        if self.in_flight_layer.take().is_some() {
            self.cancel_read();
            if let Ok(mut ready) = self.rx.recv() {
                let _ = ready.bank.join_w2(self.trace_rank);
                self.bank = Some(ready.bank);
            }
        }
        self.cancel.store(false, Ordering::Release);
        self.staging_seen = false;
        self.wave_layers = 0;
        self.double_until = 0;
        self.plan.clear();
        self.routes = None;
        if let Some(guess) = &mut self.guess {
            guess.queued = None;
            guess.next = None;
        }
        self.pruned = 0;
    }

    fn release_bank_if_idle(&mut self) {
        if self.in_flight_layer.is_none() {
            if let Some(bank) = &mut self.bank {
                bank.release();
            }
            if let Some(spare) = &mut self.spare_bank {
                spare.release();
            }
            self.spare_bank = None;
        }
    }

    fn begin_prefill(&mut self, cold_by_layer: Vec<Vec<u32>>, waves_enabled: bool) {
        self.drain();
        let mut max_cold = cold_by_layer.iter().map(Vec::len).max().unwrap_or(0);
        if waves_enabled && max_cold > 0 {
            self.wave_layers = mover_paging::ENCODER_LAYERS.min(cold_by_layer.len());
            max_cold = max_cold.min(waves::BANK);
        }
        self.plan = cold_by_layer;
        self.staging_seen = false;
        // Two small banks are required for encoder waves. Do not silently
        // grow both into full decoder banks on memory-constrained ranks.
        self.double_until = if prefill_double_bank_enabled() {
            self.plan.len()
        } else {
            self.wave_layers
        };
        let mut bank = self
            .bank
            .take()
            .unwrap_or_else(|| PrefillStreamBank::new(Some(Arc::clone(&self.ctx)), self.w_bytes));
        if self.wave_layers != 0 {
            bank.limit_for_waves();
            if let Some(spare) = self.spare_bank.as_mut() {
                spare.limit_for_waves();
            }
        }
        let _ = bank.ensure_experts(max_cold);
        if self.double_until > 0 && max_cold > 0 {
            let mut spare = self
                .spare_bank
                .take()
                .unwrap_or_else(|| PrefillStreamBank::new(Some(Arc::clone(&self.ctx)), self.w_bytes));
            if spare.ensure_experts(max_cold).is_ok() {
                self.spare_bank = Some(spare);
            }
        } else if let Some(mut spare) = self.spare_bank.take() {
            spare.release();
        }
        self.kick_from(0, bank);
    }

    fn kick_from(&mut self, start_layer: usize, bank: PrefillStreamBank) {
        for next_l in start_layer..self.plan.len() {
            if !self.plan[next_l].is_empty() {
                if next_l >= self.double_until {
                    self.spare_bank = None;
                }
                if let Some(tx) = &self.tx {
                    self.cancel.store(false, Ordering::Release);
                    let mut cold_ids = self.plan[next_l].clone();
                    if next_l < self.wave_layers {
                        // Bound the speculative window. Continuations are exact
                        // and take priority over guesses for the following layer.
                        cold_ids.truncate(waves::BANK);
                    }
                    self.routes = self.guess.as_mut()
                        .and_then(|g| g.next.take())
                        .filter(|(layer, _)| *layer == next_l)
                        .map(|(_, routes)| routes)
                        .or_else(|| self.prune_enabled.then(|| Arc::new(PrefillRoutes::default())));
                    let routes = self.routes.clone();
                    if tx
                        .send(PrefillJob::Read {
                            layer: next_l,
                            cold_ids,
                            bank,
                            routes,
                        })
                        .is_ok()
                    {
                        self.in_flight_layer = Some(next_l);
                        return;
                    }
                }
                // Channel closed; recreate empty bank so we stay consistent.
                self.bank = Some(PrefillStreamBank::new(Some(Arc::clone(&self.ctx)), self.w_bytes));
                self.in_flight_layer = None;
                return;
            }
        }
        self.bank = Some(bank);
        self.in_flight_layer = None;
    }

    /// Returns `bank` after layer `completed_layer`'s GPU DMA (`upload_done`) finishes:
    /// in 2-bank ping-pong mode layer `completed_layer + 1` is ALREADY reading in `spare_bank`, so
    /// `bank` parks cleanly as the next `spare_bank`; in 1-bank mode it immediately kicks `L+1`.
    fn kick_after(&mut self, completed_layer: usize, bank: PrefillStreamBank) {
        self.staging_seen = true;
        if let Some(next) = self.in_flight_layer {
            if next < self.double_until {
                self.spare_bank = Some(bank);
            }
        } else if completed_layer + 1 >= self.plan.len() {
            if self.bank.is_none() {
                self.bank = Some(bank);
            } else {
                self.spare_bank = Some(bank);
            }
        } else {
            self.kick_from(completed_layer + 1, bank);
        }
    }

    /// Short prefill layers have no speculative job. Reuse the worker's aligned
    /// bank and uring queue, submitting only the cold IDs from the completed CSR.
    fn read_routed(&mut self, layer: usize, cold_ids: &[u32]) -> Result<()> {
        check!(layer >= self.plan.len(), "routed layer {layer} overlaps speculative plan");
        if self.in_flight_layer.is_some() {
            self.drain();
        }
        let bank = self.bank.take().unwrap_or_else(|| PrefillStreamBank::new(Some(Arc::clone(&self.ctx)), self.w_bytes));
        let tx = self.tx.as_ref().ok_or_else(|| Error::new("prefill worker stopped"))?;
        self.cancel.store(false, Ordering::Release);
        self.routes = None;
        tx.send(PrefillJob::Read { layer, cold_ids: cold_ids.to_vec(), bank, routes: None })
            .map_err(|_| Error::new("prefill worker exited during routed read"))?;
        self.in_flight_layer = Some(layer);
        Ok(())
    }

    /// Report SSD service separately from time parked for the exact router and
    /// main-thread wait. The latter overlaps GPU work during a hot-first launch.
    fn trace_bank(&self, ready: &PrefillReady, wait_us: u64) {
        let Some(rank) = self.trace_rank else { return };
        let read = ready.cold_ids.len();
        let mut before = ready.before_exact;
        let useful = if let Some(routes) = &self.routes {
            routes.useful(&ready.cold_ids[..before])
        } else if ready.layer >= self.plan.len() || ready.layer < self.wave_layers {
            // A routed-only job has an exact list at submission.
            before = 0;
            Some(0)
        } else {
            // Pruning disabled. There is no exact mask to compare against.
            None
        };
        let unused = useful.map_or(-1, |n| (before - n) as i64);
        let vmm_planes =
            ready.bank.vmm_planes().into_iter().filter(|&v| v).count() + usize::from(ready.bank.pending_vmm());
        eprintln!(
            "TP2_PREFILL_BANK rank={rank} layer={} read={read} before_exact={before} unused={unused} \
             pruned={} ssd_us={} parked_us={} wait_us={wait_us} bytes={} vmm={} vmm_planes={vmm_planes} down_later={}",
            ready.layer,
            ready.pruned,
            ready.nvme_us,
            ready.parked_us,
            read * 3 * self.w_bytes,
            vmm_planes == 3,
            ready.bank.pending_w2.is_some(),
        );
    }

    /// Consume the routed bank. Short passes without route pruning can cancel speculation
    /// and repair the missing IDs on demand. A spare bank starts the next layer immediately.
    fn take_layer(
        &mut self,
        layer: usize,
        cancel_spec: bool,
        early_up: bool,
    ) -> Result<Option<(Vec<u32>, PrefillStreamBank, u64, u64)>> {
        self.receive_layer(layer, cancel_spec, early_up, true)
    }

    fn receive_layer(
        &mut self,
        layer: usize,
        cancel_spec: bool,
        early_up: bool,
        advance: bool,
    ) -> Result<Option<(Vec<u32>, PrefillStreamBank, u64, u64)>> {
        self.staging_seen = true;
        while let Some(in_flight) = self.in_flight_layer {
            if in_flight > layer {
                return Ok(None);
            }
            if (cancel_spec && !self.prune_enabled) || in_flight < layer {
                self.cancel_read();
            }
            let t_wait = Instant::now();
            let mut ready = self
                .rx
                .recv()
                .map_err(|_| Error::new("PrefillStreamWorker exited unexpectedly"))?;
            let wait_us = t_wait.elapsed().as_micros() as u64;
            self.in_flight_layer = None;
            if ready.layer == layer {
                self.trace_bank(&ready, wait_us);
                self.pruned += ready.pruned;
                if let Err(err) = ready.result {
                    self.bank = Some(ready.bank);
                    return Err(err);
                }
                if advance && let Some(spare) = self.spare_bank.take() {
                    self.kick_from(layer + 1, spare);
                }
                let (ssd, wait) = if early_up {
                    (0, 0)
                } else {
                    ready.bank.join_w2(self.trace_rank)?
                };
                return Ok(Some((ready.cold_ids, ready.bank, ready.nvme_us + ssd, wait_us + wait)));
            }
            // Stale earlier layer: reclaim bank and loop (no further in-flight).
            ready.bank.join_w2(self.trace_rank)?;
            self.bank = Some(ready.bank);
        }
        Ok(None)
    }

    /// Called when `layer` did not consume its prefetched batch (e.g. `AllResidentHit`):
    /// cancel unrouted reads, reclaim the current bank and continue a wide TP2 plan.
    fn advance_if_skipped(&mut self, layer: usize, tp2_prefill: bool) {
        if let Some(in_flight) = self.in_flight_layer
            && in_flight <= layer
        {
            self.cancel_read();
            if resume_after_hit(tp2_prefill, self.staging_seen, layer) {
                let started = self.trace_rank.map(|_| Instant::now());
                if let Ok(mut ready) = self.rx.recv() {
                    if let Some(started) = started {
                        self.trace_bank(&ready, started.elapsed().as_micros() as u64);
                    }
                    let _ = ready.bank.join_w2(self.trace_rank);
                    self.in_flight_layer = None;
                    self.pruned += ready.pruned;
                    self.kick_from(layer + 1, ready.bank);
                }
            } else {
                // Pass is executing via AllResidentHit / small PromoteInPlace: cancel further
                // prefetching without kicking layer+1 so we never pay a blocking NVMe storm!
                self.drain();
            }
        }
    }
}

impl Drop for PrefillStreamWorker {
    fn drop(&mut self) {
        self.cancel_read();
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(PrefillJob::Stop);
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// Fixed head and doorbell allocations in MiB. The Engram cache is budgeted separately.
const FIXED_RUNTIME_OVERHEAD_MIB: u64 = 18;
/// Per-rank slack for allocations after the post-weights snapshot. Without this,
/// one TP2 rank could lose its entire Engram cache while its peer got 300 MiB.
const TP2_ENGRAM_MARGIN_MIB: u64 = 350;
/// Approximate per-row GPU activation/scratch footprint (KiB/row) across `Rows`, `Pairs`,
/// `Attention`, and `Engram` pinned staging (`~115 KiB/row` -> `460 MiB` @ 4K, `920 MiB` @ 8K,
/// `1840 MiB` @ 16K).
const PER_ROW_RUNTIME_KIB: u64 = 115;
/// Post-runtime OS headroom (MiB) for decode-sized budgets (`max_rows <= 4096`, where `PrefillStream`
/// bank is released to `0 MiB` during decode). Combined with `staging_mib + runtime_reserve_mib`,
/// `requested_floor_mib` remains strictly `>= ABS_MIN_FREE_RAM_MIB (3072 MiB)` for AnTT admission.
/// Wide prefill (`max_rows > 4096`) retains the full `ABS_MIN_FREE_RAM_MIB (3072 MiB)` OS floor.
const DECODE_OS_FLOOR_MIB: u64 = 2048;

/// Exact staging slot capacity required for `(world, max_rows, min_layer_cap)`:
/// on TP2 (`min_layer_cap = 192`), at most `384 - 192 = 192` experts can EVER be cold in any
/// layer (and `DOORBELL_OVERFLOW_SLOTS = 128 <= 192`), reclaiming `192` wasted staging slots
/// (`1,620 MiB`) directly into permanent `routed` base residency!
pub(crate) fn staging_slots_for(world: WorldSize, max_rows: usize, min_layer_cap: u32) -> usize {
    if !world.uses_nvme_offload() {
        return 1;
    }
    let max_possible = (max_rows.max(1) * CHOSEN).min(EXPERTS);
    let max_cold = EXPERTS.saturating_sub(min_layer_cap as usize);
    max_cold.max(DOORBELL_OVERFLOW_SLOTS).min(max_possible).max(1)
}

/// TP2 reserves the configured Engram cache before assigning resident experts. An explicit
/// `DS41_TP2_RUNTIME_RESERVE_MIB` already covers all runtime allocations.
pub(crate) fn runtime_reserve_mib_for(
    world: WorldSize, max_rows: usize, override_env: Option<&str>, cache_override_mib: Option<u64>,
) -> u64 {
    if let Some(raw) = override_env.map(str::trim).filter(|s| !s.is_empty())
        && let Ok(val) = raw.parse::<u64>()
    {
        return val;
    }
    let rows_mib = (max_rows.max(1) as u64).saturating_mul(PER_ROW_RUNTIME_KIB).div_ceil(1024);
    let cache_mib = if world == WorldSize::Two {
        mover_engram::rules::offload_cache_target_mib(2, cache_override_mib)
    } else {
        mover_engram::rules::OFFLOAD_ENGRAM_CACHE_MIB
    };
    let margin = if world == WorldSize::Two && cache_mib > 0 { TP2_ENGRAM_MARGIN_MIB } else { 0 };
    FIXED_RUNTIME_OVERHEAD_MIB
        .saturating_add(cache_mib)
        .saturating_add(margin)
        .saturating_add(rows_mib)
}

/// Parses Linux `/proc/meminfo` `MemAvailable:` in MiB (integer floor division by 1024).
pub(crate) fn parse_mem_available_mib(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

/// Reads live `MemAvailable` (MiB) from `/proc/meminfo` on Linux.
fn read_mem_available_mib() -> Option<u64> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_mem_available_mib(&raw)
}

/// Deterministic AnTT-backed per-layer residency capacity solver (`mover_paging::budget`).
///
/// Precedence:
/// 1. `DS41_TP2_RESIDENT_CAP=<N>` (numeric): uniform `[N; 40]` override.
/// 2. `DS41_TP2_AVG_CAP=<N>`: deterministic non-uniform profile (`routed` default) with `total = 40 * N`.
/// 3. Default / `DS41_TP2_RESIDENT_CAP=auto`: live `/proc/meminfo` `MemAvailable` via fail-closed
///    `approve_moe_budget` (respecting `ABS_MIN_FREE_RAM_MIB = 3072 MiB` + staging + runtime headroom)
///    and `compute_layer_caps_for_total_slots` with `CapProfile::Routed` (~260–268 avg/layer on 128 GiB GB10).
///    TP2 can pin a previously observed total with `DS41_TP2_TOTAL_SLOTS` inside this budget.
pub(crate) fn solve_caps_from_budget(
    world_size: u8,
    observed_avail_mib: Option<u64>,
    max_rows: usize,
    extra_reserve_mib: u64,
    cap_env: Option<&str>,
    avg_cap_env: Option<&str>,
    profile_env: Option<&str>,
    min_free_mib_env: Option<&str>,
) -> Result<([u32; LAYERS], CapProfile)> {
    let world = WorldSize::try_from(world_size)?;
    let mode = ResidencyMode::for_world_size(world_size)?;
    let profile = CapProfile::parse(profile_env, world)?;
    if !world.uses_nvme_offload() {
        return Ok(([EXPERTS as u32; LAYERS], profile));
    }

    let min_cap = if debug_small_cap_enabled() { 1 } else { world.min_layer_cap() };
    let weights_ppm = cap_profile_weights_ppm(profile);
    let requested = if world == WorldSize::Two {
        let value = std::env::var("DS41_TP2_TOTAL_SLOTS").ok();
        replay_slots(value.as_deref(), cap_env, avg_cap_env, min_cap)?
    } else {
        None
    };

    if let Some(raw) = cap_env.map(str::trim).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto")) {
        let cap: u32 = raw
            .parse()
            .map_err(|_| Error(format!("invalid DS41_TP2_RESIDENT_CAP={raw:?} (expected integer or 'auto')")))?;
        check!(
            (min_cap..=EXPERTS as u32).contains(&cap),
            "DS41_TP2_RESIDENT_CAP={cap} outside [{min_cap}..={EXPERTS}] for TP{world_size}"
        );
        return Ok(([cap; LAYERS], profile));
    }

    if let Some(raw) = avg_cap_env.map(str::trim).filter(|s| !s.is_empty()) {
        let avg: u32 = raw
            .parse()
            .map_err(|_| Error(format!("invalid DS41_TP2_AVG_CAP={raw:?}")))?;
        check!(
            (min_cap..=EXPERTS as u32).contains(&avg),
            "DS41_TP2_AVG_CAP={avg} outside [{min_cap}..={EXPERTS}] for TP{world_size}"
        );
        let caps = compute_layer_caps_for_total_slots(avg * LAYERS as u32, &weights_ppm, min_cap)?;
        return Ok((caps, profile));
    }

    let expert_slot_bytes = 3u64 * (HIDDEN * mode.inner_per_rank() / 2) as u64;
    let stage_slots = staging_slots_for(world, max_rows, min_cap) as u64;
    let staging_mib = mib_ceil(stage_slots * expert_slot_bytes);
    let os_floor_mib = match min_free_mib_env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let v: u64 = raw
                .parse()
                .map_err(|_| Error(format!("invalid DS41_TP2_MIN_FREE_MIB={raw:?}")))?;
            v.max(ABS_MIN_FREE_RAM_MIB)
        }
        None if max_rows <= 4096 => DECODE_OS_FLOOR_MIB,
        None => ABS_MIN_FREE_RAM_MIB,
    };
    let runtime_reserve_env = std::env::var("DS41_TP2_RUNTIME_RESERVE_MIB").ok();
    let runtime_reserve_mib = runtime_reserve_mib_for(
        world,
        max_rows,
        runtime_reserve_env.as_deref(),
        mover_engram::store::cache_override_mib(),
    );
    let requested_floor_mib = os_floor_mib
        .saturating_add(staging_mib)
        .saturating_add(runtime_reserve_mib)
        .saturating_add(extra_reserve_mib);

    match observed_avail_mib {
        Some(avail_mib) => {
            let approval = approve_moe_budget(
                world,
                avail_mib,
                true,
                expert_slot_bytes,
                requested_floor_mib,
                0,
                MAX_TOTAL_SLOTS,
            );
            check!(
                approval.approved,
                "TP{world_size} auto budget rejected ({}): MemAvailable={avail_mib} MiB, \
                 required_floor={} MiB (os={os_floor_mib} + staging={staging_mib} + runtime={runtime_reserve_mib})",
                approval.reason,
                approval.effective_floor_mib
            );
            let total = approved_replay_slots(requested, approval.approved_total_slots)?;
            let caps = compute_layer_caps_for_total_slots(total, &weights_ppm, min_cap)?;
            Ok((caps, profile))
        }
        None => {
            check!(
                requested.is_none(),
                "DS41_TP2_TOTAL_SLOTS requires a live MemAvailable budget"
            );
            // Non-Linux fallback (e.g. macOS unit tests without /proc/meminfo).
            let fallback_avg = match world_size {
                1 => min_cap,
                2 => 208,
                _ => EXPERTS as u32,
            };
            let caps = compute_layer_caps_for_total_slots(fallback_avg * LAYERS as u32, &weights_ppm, min_cap)?;
            Ok((caps, profile))
        }
    }
}

/// A measured budget often isn't a multiple of forty. Turning it into an
/// average changes the resident set, loan boundaries and cold/hot dispatch.
/// Pin the exact total before physical allocation. A per-rank replay can
/// reproduce asymmetry too. The regular lockstep clamp still applies.
fn replay_slots(value: Option<&str>, cap: Option<&str>, avg: Option<&str>, floor: u32) -> Result<Option<u32>> {
    let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    check!(
        cap.is_none_or(|c| c.trim().is_empty() || c.trim().eq_ignore_ascii_case("auto"))
            && avg.is_none_or(|c| c.trim().is_empty()),
        "DS41_TP2_TOTAL_SLOTS requires auto resident caps and no DS41_TP2_AVG_CAP"
    );
    let slots = raw
        .parse::<u32>()
        .map_err(|_| Error(format!("invalid DS41_TP2_TOTAL_SLOTS={raw:?}")))?;
    let min = floor * LAYERS as u32;
    check!(
        (min..=MAX_TOTAL_SLOTS).contains(&slots),
        "DS41_TP2_TOTAL_SLOTS={slots} outside [{min}..={MAX_TOTAL_SLOTS}]"
    );
    Ok(Some(slots))
}

fn approved_replay_slots(requested: Option<u32>, approved: u32) -> Result<u32> {
    let total = requested.unwrap_or(approved);
    check!(
        total <= approved,
        "DS41_TP2_TOTAL_SLOTS={total} exceeds the approved TP2 budget of {approved} slots"
    );
    Ok(total)
}

/// Keep the scale tables and the pool from the same open rank pack together.
pub struct PagedShort {
    weights: Weights<PagedExperts>,
    experts: Experts<Paged>,
}

/// Per-pass paging telemetry accumulated across layers `0..LAYERS`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassPagingStats {
    pub rows: u32,
    pub hit_layers: u32,
    pub promoted_layers: u32,
    pub staging_fallback_layers: u32,
    pub hot_experts: u32,
    pub cold_experts: u32,
    pub prefetch_hits: u32,
    pub resumed_bytes: u64,
    pub w13_early_layers: u32,
    pub prefill_seeded: u32,
    pub prefill_pruned: usize,
    pub staged_hits: u32,
    pub direct_w2_layers: u32,
    pub loan_slots: u32,
    pub doorbell_layers: u32,
    pub nvme_us: u64,
    pub prefill_bg_nvme_us: u64,
    pub gpu_put_us: u64,
}

/// Cumulative GPU counters. Unlike the latest all-hit hint, these include every layer
/// even when the proxy was busy reading ahead or a CUDA graph bypassed the host launch.
fn doorbell_counts(words: Option<&[AtomicU32]>) -> (u32, u32, u32) {
    let Some(words) = words else {
        return (0, 0, 0);
    };
    (
        words[5].load(Ordering::Relaxed),
        words[6].load(Ordering::Relaxed),
        words[DOORBELL_HIT_EXPERTS_WORD].load(Ordering::Relaxed),
    )
}

/// Lock-free shadow of `PassPagingStats` shared with the doorbell proxy.
#[derive(Default)]
struct AtomicPassPagingStats {
    rows: AtomicU32,
    hit_layers: AtomicU32,
    promoted_layers: AtomicU32,
    staging_fallback_layers: AtomicU32,
    hot_experts: AtomicU32,
    cold_experts: AtomicU32,
    prefetch_hits: AtomicU32,
    resumed_bytes: AtomicU64,
    w13_early_layers: AtomicU32,
    prefill_seeded: AtomicU32,
    staged_hits: AtomicU32,
    direct_w2_layers: AtomicU32,
    loan_slots: AtomicU32,
    nvme_us: AtomicU64,
    prefill_bg_nvme_us: AtomicU64,
    gpu_put_us: AtomicU64,
    start_hit_layers: AtomicU32,
    start_miss_layers: AtomicU32,
    start_hit_experts: AtomicU32,
}

impl AtomicPassPagingStats {
    fn reset(&self, rows: u32, loan_slots: u32, doorbell: Option<&[AtomicU32]>) {
        self.rows.store(rows, Ordering::Relaxed);
        self.hit_layers.store(0, Ordering::Relaxed);
        self.promoted_layers.store(0, Ordering::Relaxed);
        self.staging_fallback_layers.store(0, Ordering::Relaxed);
        self.hot_experts.store(0, Ordering::Relaxed);
        self.cold_experts.store(0, Ordering::Relaxed);
        self.prefetch_hits.store(0, Ordering::Relaxed);
        self.resumed_bytes.store(0, Ordering::Relaxed);
        self.w13_early_layers.store(0, Ordering::Relaxed);
        self.prefill_seeded.store(0, Ordering::Relaxed);
        self.staged_hits.store(0, Ordering::Relaxed);
        self.direct_w2_layers.store(0, Ordering::Relaxed);
        self.loan_slots.store(loan_slots, Ordering::Relaxed);
        self.nvme_us.store(0, Ordering::Relaxed);
        self.prefill_bg_nvme_us.store(0, Ordering::Relaxed);
        self.gpu_put_us.store(0, Ordering::Relaxed);
        let (hits, misses, experts) = doorbell_counts(doorbell);
        self.start_hit_layers.store(hits, Ordering::Relaxed);
        self.start_miss_layers.store(misses, Ordering::Relaxed);
        self.start_hit_experts.store(experts, Ordering::Relaxed);
    }

    fn snapshot(&self, doorbell: Option<&[AtomicU32]>) -> PassPagingStats {
        // The host already accounts for mixed hot/cold layers and non-doorbell paths.
        // Only add lookups from layers that never posted a demand request.
        let (hits, misses, experts) = doorbell_counts(doorbell);
        let hits = hits.wrapping_sub(self.start_hit_layers.load(Ordering::Relaxed));
        let misses = misses.wrapping_sub(self.start_miss_layers.load(Ordering::Relaxed));
        let experts = experts.wrapping_sub(self.start_hit_experts.load(Ordering::Relaxed));
        PassPagingStats {
            rows: self.rows.load(Ordering::Relaxed),
            hit_layers: self.hit_layers.load(Ordering::Relaxed) + hits,
            promoted_layers: self.promoted_layers.load(Ordering::Relaxed),
            staging_fallback_layers: self.staging_fallback_layers.load(Ordering::Relaxed),
            hot_experts: self.hot_experts.load(Ordering::Relaxed) + experts,
            cold_experts: self.cold_experts.load(Ordering::Relaxed),
            prefetch_hits: self.prefetch_hits.load(Ordering::Relaxed),
            resumed_bytes: self.resumed_bytes.load(Ordering::Relaxed),
            w13_early_layers: self.w13_early_layers.load(Ordering::Relaxed),
            prefill_seeded: self.prefill_seeded.load(Ordering::Relaxed),
            prefill_pruned: 0,
            staged_hits: self.staged_hits.load(Ordering::Relaxed),
            direct_w2_layers: self.direct_w2_layers.load(Ordering::Relaxed),
            loan_slots: self.loan_slots.load(Ordering::Relaxed),
            doorbell_layers: hits + misses,
            nvme_us: self.nvme_us.load(Ordering::Relaxed),
            prefill_bg_nvme_us: self.prefill_bg_nvme_us.load(Ordering::Relaxed),
            gpu_put_us: self.gpu_put_us.load(Ordering::Relaxed),
        }
    }
}

/// Shared state synchronized cleanly between the main stream thread (between passes / prefill)
/// and the background `DoorbellProxy` thread (during zero-`stream.finish()` GPU-doorbell decode).
struct ProxyShared {
    /// A warmup clamp may grow an empty staging plane before the first pass.
    /// Copy these descriptors under the same lock as the logical loan plan.
    staging_ptrs: [(u64, u64, usize, usize); 3],
    /// Dense logical slots before the staging prefix. The stream thread
    /// owns the physical allocations and switches the lease between passes.
    workspace: Arc<[[u64; 3]]>,
    offload: OffloadState,
    host_addrs: Vec<[Vec<[u64; 2]>; 3]>,
    prefetcher: MultiHopPrefetcher,
    router_reads: Option<router_read::Observer<'static>>,
    route_trace: Option<route_trace::Trace>,
    prefetched: HashMap<(usize, u32), [Vec<u8>; 3]>,
    prefetch_order: VecDeque<(usize, u32)>,
    /// Recycled `[w1, w3, w2]` weight buffers so `MultiHopPrefetcher` never `malloc`/`free`s
    /// `8.44 MiB` per lookahead prefetch/hit during steady-state decode!
    prefetch_free_pool: Vec<[Vec<u8>; 3]>,
    lookahead_max: usize,
    /// Disjoint transient overflow window inside `staging[overflow_base_slot..overflow_base_slot + overflow_cap]`
    /// for `33..=48`-row `C = 6..=8` decode layers whose `active.len() > effective_cap`.
    overflow_base_slot: usize,
    overflow_cap: usize,
    /// Currently mapped transient overflow `(layer, eids)` that MUST be cleared back to `nowhere`
    /// in `resident_layers[layer].addresses` before reusing `staging[overflow_base_slot..]` or
    /// starting the next pass.
    active_overflow: Option<(usize, Vec<u32>)>,
    atomic_stats: Arc<AtomicPassPagingStats>,
}

impl ProxyShared {
    fn take_prefetched(&mut self, layer: usize, eid: u32) -> Option<[Vec<u8>; 3]> {
        let got = self.prefetched.remove(&(layer, eid))?;
        self.prefetch_order.retain(|&k| k != (layer, eid));
        Some(got)
    }

    fn alloc_prefetch_buf(&mut self, bytes: usize) -> [Vec<u8>; 3] {
        if let Some(mut buf) = self.prefetch_free_pool.pop() {
            for plane in &mut buf {
                if plane.len() != bytes {
                    plane.resize(bytes, 0);
                }
            }
            return buf;
        }
        [vec![0u8; bytes], vec![0u8; bytes], vec![0u8; bytes]]
    }

    fn recycle_prefetch_buf(&mut self, buf: [Vec<u8>; 3]) {
        if self.prefetch_free_pool.len() < PREFETCH_CACHE_MAX {
            self.prefetch_free_pool.push(buf);
        }
    }

    /// Inserts prefetched `(layer, eid)` while protecting the active `current_layer + 1..=current_layer + 3`
    /// multi-hop lookahead window from eviction (`L+2`/`L+3` entries are NEVER clobbered by `L+1`!).
    fn insert_prefetched(&mut self, current_layer: usize, layer: usize, eid: u32, data: [Vec<u8>; 3]) {
        if self.prefetched.contains_key(&(layer, eid)) {
            self.recycle_prefetch_buf(data);
            return;
        }
        let protect_lo = current_layer.saturating_add(1);
        let protect_hi = current_layer.saturating_add(3);
        while self.prefetch_order.len() >= PREFETCH_CACHE_MAX {
            let evict_pos = self
                .prefetch_order
                .iter()
                .position(|&(l, _)| !(protect_lo..=protect_hi).contains(&l))
                .unwrap_or(0);
            if let Some(old) = self.prefetch_order.remove(evict_pos)
                && let Some(evicted) = self.prefetched.remove(&old)
            {
                self.recycle_prefetch_buf(evicted);
            }
        }
        self.prefetch_order.push_back((layer, eid));
        self.prefetched.insert((layer, eid), data);
    }

    /// Observe only the ordered GPU path. A prefill can train the statistical
    /// predictor, but it never consumes a decode forecast.
    fn plan_proxy(&mut self, layer: usize, active: &[u32], cold: &[u32], nvme_us: u64) -> Vec<(usize, u32)> {
        if let Some(trace) = &mut self.route_trace {
            trace.visit(layer, active, cold, nvme_us);
        }
        let forecast = self
            .router_reads
            .as_mut()
            .map_or_else(router_read::Guess::default, |reads| {
                reads.visit(layer, cold, |l, e| self.offload.is_resident(l, e))
            });
        self.plan_with_forecast(layer, active, cold, forecast)
    }

    fn plan_lookahead(&mut self, layer: usize, active: &[u32], cold: &[u32]) -> Vec<(usize, u32)> {
        self.plan_with_forecast(layer, active, cold, router_read::Guess::default())
    }

    /// Plans deep-runway `L+2` -> `L+3` -> `L+1` cold lookahead targets: prioritizing `L+2`/`L+3`
    /// gives each `1.35 ms` NVMe read `1.4–2.6 ms` of GPU runway to finish BEFORE its target layer!
    fn plan_with_forecast(
        &mut self,
        layer: usize,
        active: &[u32],
        cold: &[u32],
        forecast: router_read::Guess,
    ) -> Vec<(usize, u32)> {
        if self.lookahead_max == 0 {
            return Vec::new();
        }
        let mut bitmap = [0u64; BITMAP_WORDS];
        for &eid in active {
            if (eid as usize) < EXPERTS {
                bitmap[(eid as usize) >> 6] |= 1u64 << ((eid as usize) & 63);
            }
        }
        let cold_u16: Vec<u16> = cold.iter().copied().filter(|&e| (e as usize) < EXPERTS).map(|e| e as u16).collect();
        let offload = &self.offload;
        let plan = self.prefetcher.on_request_fused_with(
            layer,
            &bitmap,
            &cold_u16,
            if forecast.target == layer + 1 {
                forecast.ids()
            } else {
                &[]
            },
            |l, e| offload.is_resident(l, e),
            self.lookahead_max,
        );
        let mut to_fetch = Vec::with_capacity(self.lookahead_max);
        // Keep the original storage budget. Hints have already been filtered
        // by residency under this same lock. The exact cache is unchanged.
        for &eid in forecast.ids() {
            let key = (forecast.target, u32::from(eid));
            if to_fetch.len() < self.lookahead_max && !self.prefetched.contains_key(&key) {
                to_fetch.push(key);
            }
        }
        for hop in [&plan.hop2, &plan.hop3, &plan.hop1] {
            for &eid in &hop.eids[..hop.count] {
                if to_fetch.len() >= self.lookahead_max {
                    return to_fetch;
                }
                let key = (hop.layer, u32::from(eid));
                if !to_fetch.contains(&key)
                    && !self.prefetched.contains_key(&key)
                    && !self.offload.is_resident(hop.layer, eid)
                {
                    to_fetch.push(key);
                }
            }
        }
        to_fetch
    }
}

/// Preserve the history of every all-hit layer while keeping demand ahead of
/// speculation. Only the newest prediction can start a background read.
#[derive(Default)]
struct HitUpdates {
    last: u32,
    applied: u64,
    max_pending: u32,
}

impl HitUpdates {
    fn advance(
        &mut self,
        words: &[AtomicU32],
        published: u32,
        shared: &Mutex<ProxyShared>,
        before_miss: Option<usize>,
    ) -> Result<(usize, Vec<(usize, u32)>)> {
        self.max_pending = self.max_pending.max(published.wrapping_sub(self.last));
        let mut latest = (0, Vec::new());
        let mut apply = |layer: usize, active: &[u32]| -> Result<()> {
            let mut guard = shared
                .lock()
                .map_err(|_| Error::new("doorbell history lock poisoned"))?;
            // The legacy hint payload can be overwritten between two CPU
            // polls. It may order SSD reads, but using it for eviction would
            // change recency, co-routing and the next loan on each peer.
            if hits::updates_eviction(guard.offload.mode() == ResidencyMode::Tp2Offload, words.len()) {
                guard.offload.touch_all_hit(layer, active);
            }
            latest = (layer, guard.plan_proxy(layer, active, &[], 0));
            self.applied += 1;
            Ok(())
        };
        if words.len() >= hits::WORDS {
            hits::drain(words, &mut self.last, published, |layer, active| {
                check!(
                    before_miss.is_none_or(|m| layer < m),
                    "out-of-order hit at layer {layer} before {before_miss:?}"
                );
                apply(layer, active)
            })?;
        } else {
            // Legacy single hint. Leave a later hint for the idle path.
            let layer = words[DOORBELL_HINT_LAYER_WORD].load(Ordering::Relaxed) as usize;
            if before_miss.is_none_or(|m| layer < m && layer < LAYERS) {
                self.last = published;
                let n = (words[DOORBELL_HINT_N_WORD].load(Ordering::Relaxed) as usize).min(EXPERTS);
                let ids: Vec<_> = words[DOORBELL_HINT_EIDS_BASE..DOORBELL_HINT_EIDS_BASE + n]
                    .iter()
                    .map(|x| x.load(Ordering::Relaxed))
                    .collect();
                apply(layer, &ids)?;
            }
        }
        Ok(latest)
    }
}

/// Dedicated background NVMe + `s_promo` DMA proxy servicing GPU `doorbell_wait_cold` requests
/// and asynchronous `MultiHopPrefetcher` (`LOOKAHEAD_MAX=4`) lookahead reads with zero main-thread stalls.
struct DoorbellProxy {
    doorbell: Words,
    predictor: Option<predict::Predictor>,
    early_w13: bool,
    shared: Arc<Mutex<ProxyShared>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for DoorbellProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl DoorbellProxy {
    #[allow(clippy::too_many_arguments)]
    fn start(
        device: &Device,
        path: &Path,
        rank: usize,
        world_size: u8,
        resident_layers: &[[MatrixSlots; 3]],
        shared: Arc<Mutex<ProxyShared>>,
    ) -> Result<Self> {
        // Capture the policy once. Replays use the same two doorbell addresses and
        // obtain the current sequence from cold_state, never from the host graph.
        let early_w13 = world_size == 2 && cold_beside_enabled_env() && doorbell_uring_enabled_env()
            && std::env::var("DS41_TP2_EARLY_W13").as_deref() == Ok("1");
        let predictor = predict::Predictor::new(device, world_size, &shared)?;
        let ordered = hits::ordered(
            world_size,
            std::env::var("DS41_TP2_ORDERED_HITS").ok().as_deref(),
            predictor.is_some() || std::env::var_os("DS41_TP2_ROUTE_TRACE").is_some(),
        );
        let report_history = world_size == 2 && (ordered || std::env::var_os("DS41_TP2_DECODE_TIMING").is_some());
        let words = if ordered {
            hits::WORDS
        } else if early_w13 {
            2 * DOORBELL_WORDS
        } else {
            DOORBELL_WORDS
        };
        let doorbell = device.words("h_tp2_doorbell", words)?;
        let doorbell_host = doorbell.host_words();
        let w13 = early_w13.then(|| &doorbell_host[DOORBELL_WORDS..2 * DOORBELL_WORDS]);
        let ctx = Arc::clone(device.context());
        let resident_ptrs: Vec<[(u64, u64, usize, usize); 3]> = resident_layers
            .iter()
            .map(|l| [l[0].raw_device_ptrs(), l[1].raw_device_ptrs(), l[2].raw_device_ptrs()])
            .collect();
        let mut proxy_file = ExpertFile::open(path, rank, world_size as usize)?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let shared_bg = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name(format!("tp{world_size}-doorbell-r{rank}"))
            .spawn(move || {
                pin_doorbell_thread();
                let fault = || {
                    doorbell_host[2].store(2, Ordering::Release);
                    if let Some(w) = w13 {
                        w[2].store(2, Ordering::Release);
                    }
                };
                if let Err(e) = ctx.bind_to_thread() {
                    eprintln!("[tp2_doorbell] bind_to_thread failed: {e}");
                    fault();
                    return;
                }
                let mut promo_stream: sys::CUstream = null_mut();
                let flags = sys::CUstream_flags_enum_CU_STREAM_NON_BLOCKING;
                if let Err(e) = unsafe { sys::cuStreamCreateWithPriority(&mut promo_stream, flags, 0) }.result() {
                    eprintln!("[tp2_doorbell] create s_promo failed: {e}");
                    fault();
                    return;
                }
                let plane_bytes = resident_ptrs.first().map_or(0, |l| l[0].3);
                let mut dma_data = match ProxyPinnedBuf::alloc(DOORBELL_DMA_CHUNK * 3 * plane_bytes.max(16)) {
                    Ok(buf) => buf,
                    Err(e) => {
                        eprintln!("[tp2_doorbell] alloc pinned DMA data failed: {e}");
                        fault();
                        let _ = unsafe { sys::cuStreamDestroy_v2(promo_stream) };
                        return;
                    }
                };
                let mut dma_addrs = match ProxyPinnedBuf::alloc(3 * EXPERTS * size_of::<[u64; 2]>()) {
                    Ok(buf) => buf,
                    Err(e) => {
                        eprintln!("[tp2_doorbell] alloc pinned DMA addrs failed: {e}");
                        fault();
                        let _ = unsafe { sys::cuStreamDestroy_v2(promo_stream) };
                        return;
                    }
                };
                let mut uring = DoorbellUring::try_new(&ctx, &proxy_file, plane_bytes, world_size);
                if world_size == 2 {
                    let stripe = match uring.as_ref().map(|u| u.stripe) {
                        Some(DemandStripe::Roles) => "roles",
                        Some(DemandStripe::Large) => "large",
                        Some(DemandStripe::Mdts) => "mdts128k",
                        None => "pread",
                    };
                    let flags = match proxy_file.expert_open_flags() {
                        Ok(f) => format!("direct={} open_flags={f:#x}", f & libc::O_DIRECT != 0),
                        Err(e) => format!("direct=unknown open_flags_error={e:?}"),
                    };
                    let up = uring.as_ref().is_some_and(|u| u.up_slots.is_some());
                    let vmm = uring.as_ref().is_some_and(|u| u.slot_buf.is_vmm());
                    eprintln!("TP2_DEMAND_IO rank={rank} stripe={stripe} early_w13={early_w13} ordered_hits={ordered} lookahead_w13={up} vmm={vmm} {flags}");
                    let StripPolicy { reset, group4, staged, unrolled, stride, reuse } = StripPolicy::get();
                    let enabled = decode_stream_enabled_env() && cold_beside_enabled_env();
                    eprintln!("TP2_STRIPS rank={rank} enabled={enabled} reset={reset} group4={group4} staged={staged} unrolled={unrolled} stride_requested={stride} reuse_requested={reuse}");
                }
                let mut proxy_scratch: Vec<Vec<u8>> = (0..DOORBELL_DMA_CHUNK).map(|_| Vec::new()).collect();
                let mut last_req = 0u32;
                let mut history = HitUpdates::default();
                let mut idle_spins = 0u32;

                while !stop_bg.load(Ordering::Acquire) {
                    let req = doorbell_host[0].load(Ordering::Acquire);
                    if req != last_req {
                        idle_spins = 0;
                        let layer = doorbell_host[3].load(Ordering::Relaxed) as usize;
                        // Drain any preceding all-hit layer hint (`h_layer < layer`) BEFORE servicing
                        // `layer`'s miss so `prev_layer + 1 == layer` holds across `Hit(L) -> Miss(L+1)`
                        // transitions and `MultiHopPrefetcher` actually learns & scores those misses!
                        let hit = doorbell_host[7].load(Ordering::Acquire);
                        if hit != history.last
                            && let Err(e) = history.advance(doorbell_host, hit, &shared_bg, Some(layer))
                        {
                            eprintln!("[tp2_doorbell] invalid history before layer {layer}: {e}");
                            fault();
                            break;
                        }
                        let n = (doorbell_host[4].load(Ordering::Relaxed) as usize).min(EXPERTS);
                        let mut active = Vec::with_capacity(n);
                        for k in 0..n {
                            active.push(doorbell_host[8 + k].load(Ordering::Relaxed));
                        }
                        let lookahead_targets = match service_doorbell_miss(
                            &shared_bg,
                            &mut proxy_file,
                            uring.as_mut(),
                            &mut proxy_scratch,
                            promo_stream,
                            &mut dma_data,
                            &mut dma_addrs,
                            &resident_ptrs,
                            layer,
                            &active,
                            w13.map(|w| (&w[1], req)),
                        ) {
                            Ok(targets) => targets,
                            Err(e) => {
                                eprintln!("[tp2_doorbell] miss fault layer={layer}: {e}");
                                // An error can follow an already queued prefix DMA in either
                                // mode. Never recycle or drop that slot while it is a source.
                                let _ = unsafe { sys::cuStreamSynchronize(promo_stream) };
                                fault();
                                break;
                            }
                        };
                        last_req = req;
                        // Publish completed DMA to the GPU before either sequence.
                        // On Grace the outer-shareable barrier is needed in both modes.
                        host_to_gpu_dma_fence();
                        if let Some(w) = w13 {
                            // Fallback for prefetched hits, split batches, or a short W2 tail.
                            w[1].store(req, Ordering::Release);
                        }
                        doorbell_host[1].store(req, Ordering::Release);
                        if (!lookahead_targets.is_empty()
                            || uring.as_ref().and_then(|u| u.pending?.next_target(layer)).is_some())
                            && doorbell_host[0].load(Ordering::Acquire) == last_req
                            && !stop_bg.load(Ordering::Acquire)
                        {
                            prefetch_targets_parallel(
                                &shared_bg,
                                &mut proxy_file,
                                uring.as_mut(),
                                &mut proxy_scratch,
                                plane_bytes,
                                layer,
                                &lookahead_targets,
                                doorbell_host,
                                last_req,
                                &stop_bg,
                            );
                        }
                        continue;
                    }

                    let hit = doorbell_host[7].load(Ordering::Acquire);
                    if hit != history.last {
                        idle_spins = 0;
                        let (h_layer, targets) = match history.advance(doorbell_host, hit, &shared_bg, None) {
                            Ok(latest) => latest,
                            Err(e) => {
                                eprintln!("[tp2_doorbell] invalid idle history: {e}");
                                fault();
                                break;
                            }
                        };
                        if (!targets.is_empty() || uring.as_ref().and_then(|u| u.pending?.next_target(h_layer)).is_some())
                            && (!ordered || (doorbell_host[0].load(Ordering::Acquire) == last_req
                                && doorbell_host[7].load(Ordering::Acquire) == hit))
                        {
                            prefetch_targets_parallel(
                                &shared_bg,
                                &mut proxy_file,
                                uring.as_mut(),
                                &mut proxy_scratch,
                                plane_bytes,
                                h_layer,
                                &targets,
                                doorbell_host,
                                last_req,
                                &stop_bg,
                            );
                        }
                        continue;
                    }

                    if let Some(u) = uring.as_mut() {
                        u.maybe_apst_keepalive();
                    }
                    idle_spins = idle_spins.saturating_add(1);
                    if idle_spins < 200_000 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::sleep(Duration::from_micros(50));
                    }
                }
                if report_history {
                    let produced = doorbell_host[7].load(Ordering::Acquire);
                    eprintln!(
                        "TP2_HIT_HISTORY rank={rank} ordered={ordered} produced={produced} applied={} max_pending={} outstanding={}",
                        history.applied, history.max_pending, produced.wrapping_sub(history.last)
                    );
                }
                if ordered && let Some(u) = &uring && u.up_slots.is_none() {
                    let s = &u.full;
                    eprintln!(
                        "TP2_LOOKAHEAD_FULL rank={rank} read_bytes={} finished={} demand_yields={} \
                         stale_before={} stale_partial={} stale_before_copy={} stale_tail_bytes={}",
                        s.read_bytes, s.finished, s.demand_yields, s.stale_before,
                        s.stale_partial, s.stale_before_copy, s.stale_tail_bytes,
                    );
                }
                if let Some(u) = &uring && u.up_slots.is_some() {
                    eprintln!(
                        "TP2_LOOKAHEAD_W13 rank={rank} read_bytes={} used_bytes={}",
                        u.up_bytes, u.up_reused
                    );
                }
                drop(uring);
                drop(dma_data);
                drop(dma_addrs);
                let _ = unsafe { sys::cuStreamDestroy_v2(promo_stream) };
            })
            .map_err(|e| Error(format!("failed to spawn doorbell proxy thread: {e}")))?;
        Ok(Self {
            doorbell,
            predictor,
            early_w13,
            shared,
            stop,
            thread: Some(thread),
        })
    }

    fn fault_code(&self) -> u32 {
        let primary = self.doorbell[2].load(Ordering::Acquire);
        let w13 = if self.early_w13 {
            self.doorbell[DOORBELL_WORDS + 2].load(Ordering::Acquire)
        } else {
            0
        };
        primary | w13
    }

    /// Waits for any in-flight doorbell request to complete and fails closed on any sticky fault.
    fn drain_and_check(&self) -> Result<()> {
        let req = self.doorbell[0].load(Ordering::Acquire);
        let deadline = Instant::now() + Duration::from_secs(10);
        while self.doorbell[1].load(Ordering::Acquire) != req || hits::pending(&self.doorbell) {
            let fault = self.fault_code();
            check!(fault == 0, "GPU doorbell proxy faulted (code {fault})");
            check!(Instant::now() < deadline, "timed out draining GPU doorbell proxy");
            std::hint::spin_loop();
        }
        let fault = self.fault_code();
        check!(fault == 0, "GPU doorbell proxy faulted (code {fault})");
        Ok(())
    }
}

/// Prefetches predicted next-layer/2-hop cold experts using zero-alloc recycled buffers and
/// preemptible `512 KiB` (`~80 us`) `io_uring` `READ_FIXED` chunks (falling back cleanly to
/// `read_many_into_planes`), yielding immediately on any new GPU demand miss!
#[allow(clippy::too_many_arguments)]
fn prefetch_targets_parallel(
    shared: &Arc<Mutex<ProxyShared>>,
    file: &mut ExpertFile,
    mut uring: Option<&mut DoorbellUring>,
    proxy_scratch: &mut [Vec<u8>],
    plane_bytes: usize,
    current_layer: usize,
    targets: &[(usize, u32)],
    doorbell_host: &[std::sync::atomic::AtomicU32],
    last_req: u32,
    stop: &AtomicBool,
) {
    if plane_bytes == 0 {
        return;
    }
    // If an intervening miss interrupted a future layer, continue it before a
    // new guess can overwrite its pages. Keep the original speculation budget.
    let resume = uring.as_ref().and_then(|u| u.pending?.next_target(current_layer));
    let fresh = targets.iter().copied().filter(|&target| Some(target) != resume);
    // With no fresh guesses the interrupted read still has its original
    // budget. Do not discard that runway on an intervening demand or hit.
    for (t_layer, eid) in resume.into_iter().chain(fresh).take(targets.len().max(1)) {
        if doorbell_host[0].load(Ordering::Acquire) != last_req || stop.load(Ordering::Acquire) {
            break;
        }
        if let Some(u) = uring.as_deref_mut().filter(|u| u.up_slots.is_some()) {
            // Targets were filtered under the proxy lock. Even a redundant
            // read cannot alter the resident set or publish a pointer.
            if let Err(error) = u.predict_up(file, t_layer, eid, doorbell_host, last_req, stop) {
                u.faulted = true;
                eprintln!("[tp2_doorbell] W1/W3 forecast fault: {error}");
                break;
            }
            continue;
        }
        // Skip a late target before taking the cache lock or allocating three
        // planes. Other targets in this plan may still be ahead of the GPU.
        let ordered = doorbell_host.len() >= hits::WORDS;
        if ordered
            && let Some(u) = uring.as_deref_mut()
            && u.full.skip_target(doorbell_host, t_layer, eid, &mut u.pending)
        {
            continue;
        }
        let mut buf = match shared.lock() {
            Ok(mut guard) => {
                if guard.prefetched.contains_key(&(t_layer, eid)) || guard.offload.is_resident(t_layer, eid as u16) {
                    continue;
                }
                guard.alloc_prefetch_buf(plane_bytes)
            }
            Err(_) => break,
        };
        let completed = if let Some(u) = uring.as_deref_mut() {
            // Specialize once per target. No extra polls or counters per
            // quantum on the legacy single-hint path.
            if ordered {
                u.read_lookahead_preemptible::<true>(file, t_layer, eid, &mut buf, doorbell_host, last_req, stop)
            } else {
                u.read_lookahead_preemptible::<false>(file, t_layer, eid, &mut buf, doorbell_host, last_req, stop)
            }
            .unwrap_or(false)
        } else {
            let [p0, p1, p2] = &mut buf;
            let mut slices = [p0.as_mut_slice(), p1.as_mut_slice(), p2.as_mut_slice()];
            file.read_many_into_planes(t_layer, &[eid], &mut slices, proxy_scratch, false).is_ok()
        };
        if completed {
            if let Ok(mut guard) = shared.lock() {
                guard.insert_prefetched(current_layer, t_layer, eid, buf);
            }
        } else if let Ok(mut guard) = shared.lock() {
            guard.recycle_prefetch_buf(buf);
        }
    }
}

/// Clears any previously mapped transient overflow experts from `resident_layers[prev_l].addresses`
/// on `promo_stream` before overwriting `staging[overflow_base_slot..]`.
fn clear_active_overflow_on_stream(
    guard: &mut ProxyShared,
    promo_stream: sys::CUstream,
    dma_addrs: &mut ProxyPinnedBuf,
    resident_ptrs: &[[(u64, u64, usize, usize); 3]],
) -> Result<()> {
    let Some((prev_l, prev_eids)) = guard.active_overflow.take() else {
        return Ok(());
    };
    if prev_eids.is_empty() || prev_l >= resident_ptrs.len() {
        return Ok(());
    }
    let empty: [u64; 2] = [std::ptr::dangling::<u128>() as u64, 0];
    for &eid in &prev_eids {
        if (eid as usize) < EXPERTS {
            for plane in 0..3 {
                guard.host_addrs[prev_l][plane][eid as usize] = empty;
            }
        }
    }
    let addr_bytes = EXPERTS * size_of::<[u64; 2]>();
    {
        let pinned = dma_addrs.as_mut_slice();
        for plane in 0..3 {
            let src_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    guard.host_addrs[prev_l][plane].as_ptr().cast::<u8>(),
                    guard.host_addrs[prev_l][plane].len() * size_of::<[u64; 2]>(),
                )
            };
            pinned[plane * addr_bytes..(plane + 1) * addr_bytes].copy_from_slice(src_bytes);
        }
    }
    for plane in 0..3 {
        let addr_ptr = resident_ptrs[prev_l][plane].1;
        let src_ptr = unsafe { dma_addrs.ptr.add(plane * addr_bytes) };
        unsafe { sys::cuMemcpyHtoDAsync_v2(addr_ptr, src_ptr.cast(), addr_bytes, promo_stream) }
            .result()
            .during("doorbell clear transient overflow addrs")?;
    }
    unsafe { sys::cuStreamSynchronize(promo_stream) }
        .result()
        .during("doorbell clear transient overflow sync")?;
    Ok(())
}

/// Services one synchronous GPU doorbell cold-miss request on `s_promo` using zero-allocation
/// `O_DIRECT` reads directly into pinned `ProxyPinnedBuf` (`dma_data`, chunked cleanly up to
/// `k <= 384` for `C = 1..=8` batched speculative decode up to `48` verify rows!).
/// If a `33..=48`-row `C = 6..=8` layer ever exceeds `effective_cap`, cold experts beyond
/// `effective_cap` spill cleanly into disjoint transient slots `staging[overflow_base_slot..]`
/// and are strictly cleared before any subsequent reuse or pass.
#[allow(clippy::too_many_arguments)]
fn service_doorbell_miss(
    shared: &Arc<Mutex<ProxyShared>>,
    file: &mut ExpertFile,
    mut uring: Option<&mut DoorbellUring>,
    proxy_scratch: &mut [Vec<u8>],
    promo_stream: sys::CUstream,
    dma_data: &mut ProxyPinnedBuf,
    dma_addrs: &mut ProxyPinnedBuf,
    resident_ptrs: &[[(u64, u64, usize, usize); 3]],
    layer: usize,
    active: &[u32],
    w13: Option<(&AtomicU32, u32)>,
) -> Result<Vec<(usize, u32)>> {
    check!(layer < LAYERS, "doorbell invalid layer {layer}");
    let staging_ptrs;
    let (replacements, overflow_eids, active_for_commit, telemetry, loan_meta, overflow_meta, prefetched_hits) = {
        let mut guard = shared.lock().map_err(|_| Error::new("doorbell mutex poisoned"))?;
        staging_ptrs = guard.staging_ptrs;
        clear_active_overflow_on_stream(&mut guard, promo_stream, dma_addrs, resident_ptrs)?;
        let loan_meta = if guard.offload.is_loan_active() && guard.offload.loaned_caps()[layer] > 0 {
            Some((guard.offload.loan_offsets()[layer], guard.offload.loaned_caps()[layer] as usize))
        } else {
            None
        };
        let overflow_meta = (guard.overflow_base_slot, guard.overflow_cap);
        match guard.offload.plan_in_place_promotions(layer, active)? {
            PromotionPlan::AllResidentHit(tel) => {
                guard.atomic_stats.hit_layers.fetch_add(1, Ordering::Relaxed);
                guard.atomic_stats.hot_experts.fetch_add(tel.layer_hits, Ordering::Relaxed);
                let targets = guard.plan_proxy(layer, active, &[], 0);
                return Ok(targets);
            }
            PromotionPlan::PromoteInPlace { replacements, telemetry } => {
                let mut hits: Vec<Option<[Vec<u8>; 3]>> = Vec::with_capacity(replacements.len());
                for r in &replacements {
                    if let Some(hit) = guard.take_prefetched(layer, r.new_eid) {
                        guard.atomic_stats.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                        hits.push(Some(hit));
                    } else {
                        hits.push(None);
                    }
                }
                (replacements, Vec::new(), active.to_vec(), telemetry, loan_meta, overflow_meta, hits)
            }
            PromotionPlan::StagingFallback(telemetry) => {
                // Rare `C = 6..=8` (`33..=48` rows) layer where `active.len() > effective_cap`:
                // promote as many cold experts as fit into non-active resident/loan slots, and spill
                // the remainder into disjoint `staging[overflow_base_slot..overflow_base_slot + overflow_cap]`.
                let eff_cap = guard.offload.base_caps()[layer] as usize
                    + if guard.offload.is_loan_active() {
                        guard.offload.loaned_caps()[layer] as usize
                    } else {
                        0
                    };
                let mut resident_active = Vec::with_capacity(active.len());
                let mut cold_active = Vec::new();
                for &eid in active {
                    if guard.offload.is_resident(layer, eid as u16) {
                        resident_active.push(eid);
                    } else {
                        cold_active.push(eid);
                    }
                }
                let can_promote = eff_cap.saturating_sub(resident_active.len());
                let split_at = cold_active.len().min(can_promote);
                let mut active_fitting = resident_active;
                active_fitting.extend_from_slice(&cold_active[..split_at]);
                let overflow_eids = cold_active[split_at..].to_vec();
                check!(
                    overflow_eids.len() <= overflow_meta.1,
                    "doorbell layer {layer} overflow {} > transient staging cap {} (active={}, eff_cap={eff_cap})",
                    overflow_eids.len(),
                    overflow_meta.1,
                    active.len()
                );
                let replacements = match guard.offload.plan_in_place_promotions(layer, &active_fitting)? {
                    PromotionPlan::PromoteInPlace { replacements, .. } => replacements,
                    PromotionPlan::AllResidentHit(_) => Vec::new(),
                    PromotionPlan::StagingFallback(_) => {
                        return Err(Error(format!("doorbell active_fitting {} exceeded eff_cap {eff_cap}", active_fitting.len())));
                    }
                };
                let mut hits: Vec<Option<[Vec<u8>; 3]>> = Vec::with_capacity(replacements.len() + overflow_eids.len());
                for r in &replacements {
                    if let Some(hit) = guard.take_prefetched(layer, r.new_eid) {
                        guard.atomic_stats.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                        hits.push(Some(hit));
                    } else {
                        hits.push(None);
                    }
                }
                for &eid in &overflow_eids {
                    if let Some(hit) = guard.take_prefetched(layer, eid) {
                        guard.atomic_stats.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                        hits.push(Some(hit));
                    } else {
                        hits.push(None);
                    }
                }
                (replacements, overflow_eids, active_fitting, telemetry, loan_meta, overflow_meta, hits)
            }
        }
    };

    let meta: Vec<(usize, Option<u32>, u32)> = replacements.iter().map(|r| (r.slot, r.old_eid, r.new_eid)).collect();
    // Startup agreement can shrink the logical base without reallocating the three device slabs.
    // Promotion and reclaim must agree on the very first workspace-backed slot.
    let (mut next_hosts, agreed_base, workspace, w13) = {
        let guard = shared.lock().map_err(|_| Error::new("doorbell mutex poisoned"))?;
        let w13 = w13.filter(|_| guard.atomic_stats.rows.load(Ordering::Relaxed) <= 16);
        (
            guard.host_addrs[layer].clone(),
            guard.offload.base_caps()[layer] as usize,
            Arc::clone(&guard.workspace),
            w13,
        )
    };
    let bytes = resident_ptrs[layer][0].3;
    for plane in 0..3 {
        let (base_ptr, _, base_cap, p_bytes) = resident_ptrs[layer][plane];
        check!(p_bytes == bytes, "plane byte mismatch");
        let bank = LoanPlane {
            tails: &workspace,
            plane,
            staging_base: staging_ptrs[plane].0,
            staging_slots: overflow_meta.0.min(staging_ptrs[plane].2),
        };
        let loan_backing = loan_meta.map(|(start, cap)| (bank, start, cap));
        apply_mapped_replacements(
            &mut next_hosts[plane],
            base_ptr,
            bytes,
            base_cap,
            agreed_base,
            loan_backing,
            &meta,
        )?;
        // Append any transient overflow mappings into disjoint `staging[overflow_base_slot..]`.
        if !overflow_eids.is_empty() {
            let (ov_base_slot, ov_cap) = overflow_meta;
            let stage_base = staging_ptrs[plane].0;
            let stage_cap = staging_ptrs[plane].2;
            check!(ov_base_slot + overflow_eids.len() <= stage_cap && overflow_eids.len() <= ov_cap, "overflow out of staging bounds");
            for (j, &eid) in overflow_eids.iter().enumerate() {
                let slot = ov_base_slot + j;
                let off = slot * bytes;
                let addr = stage_base + off as u64;
                next_hosts[plane][eid as usize] = [addr, (bytes / 16) as u64];
            }
        }
    }

    let mut all_new_eids: Vec<u32> = Vec::with_capacity(replacements.len() + overflow_eids.len());
    for r in &replacements {
        all_new_eids.push(r.new_eid);
    }
    all_new_eids.extend_from_slice(&overflow_eids);

    // Only new cold experts and their inactive victims change. Keep the pinned
    // entries immutable through both DMA phases and never rewrite a published plane.
    let addr_bytes = EXPERTS * size_of::<[u64; 2]>();
    let entry_bytes = size_of::<[u64; 2]>();
    let mut dirty_eids: Vec<usize> = Vec::with_capacity(replacements.len() * 2 + overflow_eids.len());
    for r in &replacements {
        if let Some(old) = r.old_eid {
            dirty_eids.push(old as usize);
        }
        dirty_eids.push(r.new_eid as usize);
    }
    for &eid in &overflow_eids {
        dirty_eids.push(eid as usize);
    }
    dirty_eids.sort_unstable();
    dirty_eids.dedup();
    {
        let pinned = dma_addrs.as_mut_slice();
        for plane in 0..3 {
            for &eid in &dirty_eids {
                let words = next_hosts[plane][eid];
                let off = plane * addr_bytes + eid * entry_bytes;
                pinned[off..off + 8].copy_from_slice(&words[0].to_le_bytes());
                pinned[off + 8..off + 16].copy_from_slice(&words[1].to_le_bytes());
            }
        }
    }
    let publish_addresses = |planes: std::ops::Range<usize>| -> Result<()> {
        for plane in planes {
            let addr_ptr = resident_ptrs[layer][plane].1;
            for &eid in &dirty_eids {
                let entry_off = eid * entry_bytes;
                let src_ptr = unsafe { dma_addrs.ptr.add(plane * addr_bytes + entry_off) };
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(addr_ptr + entry_off as u64, src_ptr.cast(), entry_bytes, promo_stream)
                }
                .result()
                .during("doorbell s_promo pinned addr entry copy")?;
            }
        }
        Ok(())
    };
    let mut w13_queued = false;
    let mut w13_published = false;

    // Stream chunks of `DOORBELL_DMA_CHUNK` (8 experts = 67.5 MiB) directly from `O_DIRECT` NVMe
    // (reusing persistent `proxy_scratch`, ZERO per-expert `Vec` allocs!) straight into pinned
    // `dma_data` and launch async hardware DMA on `promo_stream`!
    let mut nvme_us = 0u64;
    let mut resumed_bytes = 0u64;
    let mut put_us = 0u64;
    let k_total = all_new_eids.len();
    let plane_stride = DOORBELL_DMA_CHUNK * bytes;
    for chunk_start in (0..k_total).step_by(DOORBELL_DMA_CHUNK) {
        let chunk_end = (chunk_start + DOORBELL_DMA_CHUNK).min(k_total);
        let mut miss_eids: Vec<u32> = Vec::with_capacity(chunk_end - chunk_start);
        let mut miss_global_idx: Vec<usize> = Vec::with_capacity(chunk_end - chunk_start);
        let mut hit_global_idx: Vec<usize> = Vec::new();
        for global_idx in chunk_start..chunk_end {
            if prefetched_hits[global_idx].is_some() {
                hit_global_idx.push(global_idx);
            } else {
                miss_eids.push(all_new_eids[global_idx]);
                miss_global_idx.push(global_idx);
            }
        }
        let miss_len = miss_eids.len();
        let mut misses_dma_launched = false;
        if miss_len > 0 {
            let t_nvme = Instant::now();
            if let Some(u) = uring.as_deref_mut() {
                // True `io_uring` `READ_FIXED` (per-plane or W13/W2 + mod-8 pad, skipping ~600 KiB
                // scales) with per-plane early DMA pipelining (`W1` -> `W3` -> `W2`): fires
                // zero-copy `cuMemcpyDtoDAsync_v2` straight from `HostNumaVmm` the exact microsecond
                // each plane completes (ZERO CPU `memcpy`!), or pinned `dma_data` bounce fallback.
                // Mixed hits and multiple batches share the ordinary final barrier.
                // For a single demand batch W1/W3 transfers all precede this callback.
                let early = w13.filter(|_| miss_len == k_total && overflow_eids.is_empty());
                resumed_bytes += u.read_demand_pipelined(
                    file,
                    layer,
                    &miss_eids,
                    |dma_slot, plane, slice, is_vmm| {
                        let global_idx = miss_global_idx[dma_slot];
                        let dst = next_hosts[plane][all_new_eids[global_idx] as usize][0];
                        if is_vmm {
                            // SAFETY: `slice` lives in `HostNumaVmm` (`slot_buf`), fenced with `dmb osh`,
                            // and stays untouched until `on_sub_batch_end` or final `cuStreamSynchronize`.
                            unsafe {
                                sys::cuMemcpyDtoDAsync_v2(dst, slice.as_ptr() as u64, bytes, promo_stream)
                            }
                            .result()
                            .during("doorbell s_promo zero-copy VMM plane D2D")?;
                        } else {
                            let pinned = dma_data.as_mut_slice();
                            let off = plane * plane_stride + dma_slot * bytes;
                            pinned[off..off + bytes].copy_from_slice(slice);
                            // SAFETY: `pinned` backs `dma_data` (host-pinned) and stays untouched until sync.
                            let src_ptr = unsafe { pinned.as_ptr().add(off) };
                            unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src_ptr.cast(), bytes, promo_stream) }
                                .result()
                                .during("doorbell s_promo pipelined uring plane copy")?;
                        }
                        Ok(())
                    },
                    || {
                        unsafe { sys::cuStreamSynchronize(promo_stream) }
                            .result()
                            .during("doorbell s_promo sub-batch sync")
                    },
                    early.map(|(ready, req)| {
                        let queued = &mut w13_queued;
                        let published = &mut w13_published;
                        let publish = &publish_addresses;
                        move || -> Result<bool> {
                            if !*queued {
                                publish(0..2)?;
                                *queued = true;
                            }
                            // SAFETY: this thread exclusively owns the promotion stream.
                            // Query success covers every W1/W3 payload AND pointer DMA.
                            match unsafe { sys::cuStreamQuery(promo_stream) } {
                                sys::cudaError_enum_CUDA_SUCCESS => {
                                    host_to_gpu_dma_fence();
                                    ready.store(req, Ordering::Release);
                                    *published = true;
                                    Ok(true)
                                }
                                sys::cudaError_enum_CUDA_ERROR_NOT_READY => Ok(false),
                                other => Err(cuda_core::DriverError(other).into()),
                            }
                        }
                    }),
                )? as u64;
                misses_dma_launched = true;
            } else {
                let pinned = dma_data.as_mut_slice();
                let (p0, rest) = pinned.split_at_mut(plane_stride);
                let (p1, p2) = rest.split_at_mut(plane_stride);
                let mut plane_slices = [
                    &mut p0[..miss_len * bytes],
                    &mut p1[..miss_len * bytes],
                    &mut p2[..miss_len * bytes],
                ];
                file.read_many_into_planes(layer, &miss_eids, &mut plane_slices, proxy_scratch, false)?;
            }
            nvme_us += t_nvme.elapsed().as_micros() as u64;
        }
        let t_put = Instant::now();
        if !hit_global_idx.is_empty() {
            let pinned = dma_data.as_mut_slice();
            for (h_pos, &global_idx) in hit_global_idx.iter().enumerate() {
                let dma_slot = miss_len + h_pos;
                let hit = prefetched_hits[global_idx].as_ref().expect("checked is_some");
                for plane in 0..3 {
                    check!(hit[plane].len() == bytes, "prefetched weight len mismatch");
                    let off = plane * plane_stride + dma_slot * bytes;
                    pinned[off..off + bytes].copy_from_slice(hit[plane].as_slice());
                }
            }
        }
        for plane in 0..3 {
            let start_slot = if misses_dma_launched { miss_len } else { 0 };
            let iter_indices: &[usize] = if misses_dma_launched { &[] } else { &miss_global_idx };
            for (local_pos, &global_idx) in iter_indices.iter().chain(hit_global_idx.iter()).enumerate() {
                let dma_slot = start_slot + local_pos;
                let dst = next_hosts[plane][all_new_eids[global_idx] as usize][0];
                let off = plane * plane_stride + dma_slot * bytes;
                // SAFETY: `dma_data` is pinned and stays untouched until `cuStreamSynchronize` below.
                let src_ptr = unsafe { dma_data.ptr.add(off) };
                unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src_ptr.cast(), bytes, promo_stream) }
                    .result()
                    .during("doorbell s_promo pinned slot copy")?;
            }
        }
        if chunk_end < k_total {
            // Drain chunk before reusing `dma_data` for the next chunk (`k > 8` only).
            unsafe { sys::cuStreamSynchronize(promo_stream) }
                .result()
                .during("doorbell s_promo chunk sync")?;
        }
        put_us += t_put.elapsed().as_micros() as u64;
    }

    let t_addr = Instant::now();
    publish_addresses((if w13_queued { 2 } else { 0 })..3)?;
    unsafe { sys::cuStreamSynchronize(promo_stream) }
        .result()
        .during("doorbell s_promo sync")?;
    put_us += t_addr.elapsed().as_micros() as u64;

    let mut guard = shared.lock().map_err(|_| Error::new("doorbell mutex poisoned"))?;
    for buf in prefetched_hits.into_iter().flatten() {
        guard.recycle_prefetch_buf(buf);
    }
    guard.host_addrs[layer] = next_hosts;
    if !overflow_eids.is_empty() {
        guard.active_overflow = Some((layer, overflow_eids));
    }
    guard.offload.commit_in_place_promotions(layer, &active_for_commit, &replacements)?;
    guard.atomic_stats.promoted_layers.fetch_add(1, Ordering::Relaxed);
    guard.atomic_stats.hot_experts.fetch_add(telemetry.layer_hits, Ordering::Relaxed);
    guard.atomic_stats.cold_experts.fetch_add(k_total as u32, Ordering::Relaxed);
    guard.atomic_stats.nvme_us.fetch_add(nvme_us, Ordering::Relaxed);
    if w13_published {
        guard.atomic_stats.w13_early_layers.fetch_add(1, Ordering::Relaxed);
    }
    if resumed_bytes != 0 {
        guard.atomic_stats.resumed_bytes.fetch_add(resumed_bytes, Ordering::Relaxed);
    }
    guard.atomic_stats.gpu_put_us.fetch_add(put_us, Ordering::Relaxed);
    let targets = guard.plan_proxy(layer, active, &all_new_eids, nvme_us);
    Ok(targets)
}

/// Number of cold experts staged per plane in pinned host memory for zero-stall stream-ordered
/// `replace_slots_async` (covers 100% of single-token decode misses `k <= 6` with ~50 MiB total).
const PINNED_COLD_SLOTS: usize = CHOSEN;

/// Tracks which cold experts for `layer` are already uploaded in `staging[0..used_slots]` so
/// `2×16K L0..L19` Layer-Major Prefill Chunk 1 reuses Chunk 0's staged cold weights with `0.00 ms`
/// NVMe & DMA!
struct StagedLayerCache {
    layer: usize,
    slot_of: [usize; EXPERTS],
    used_slots: usize,
}

/// Deferred GPU-to-GPU `DS41_TP2_PREFILL_SEED=1` payload flushed from `staging -> resident_layers[layer]`
/// right before `staging` is overwritten by the next layer (or at final layer `LAYERS - 1`), keeping
/// ALL 384 experts of `layer` resident across Chunk 0 + Chunk 1 of Layer-Major Prefill!
struct PendingPrefillSeed {
    layer: usize,
    max_seed: usize,
    active_counts: Vec<(u32, u32)>,
    cold_staging_slot: [usize; EXPERTS],
}

pub(super) struct Paged {
    device: Device,
    world_size: u8,
    inner: usize,
    max_rows: usize,
    pool: ExpertPool,
    /// Per-layer persistent GPU-resident `MatrixSlots` (`resident_layers[layer]`), populated at load
    /// and updated in-place via `corouted-next` / LRU slot promotion + `WS_LOAN`.
    resident_layers: Vec<[MatrixSlots; 3]>,
    /// Separate transient staging `MatrixSlots` for wide-prefill fallback (`active.len() > cap`),
    /// loaned out as free resident slots during decode (`WS_LOAN`).
    matrices: [MatrixSlots; 3],
    /// Stream-ordered pinned host staging buffers for non-doorbell async slot replacement.
    cold_stage: Option<[Pinned<u8>; 3]>,
    addr_stage: Option<[Pinned<[u64; 2]>; 3]>,
    /// Single-sync pinned D2H buffers replacing 3 synchronous `device.get_now` calls on non-doorbell paths.
    h_actives: Option<Pinned<u32>>,
    h_active: Option<Pinned<u32>>,
    /// CSR `p.starts` pinned D2H buffer (`EXPERTS + 1`) for zero-overhead `DS41_TP2_PREFILL_SEED` histograms.
    h_starts: Option<Pinned<u32>>,
    /// Shared lockstep offload state (`OffloadState` + `MultiHopPrefetcher` + `host_addrs`).
    shared: Option<Arc<Mutex<ProxyShared>>>,
    /// Lock-free atomic paging stats (`last_pass_stats()` never touches `shared.lock()`!).
    atomic_stats: Arc<AtomicPassPagingStats>,
    /// Background GPU-doorbell + `MultiHopPrefetcher` proxy (active when `DS41_TP2_GPU_DOORBELL=1`).
    proxy: Option<DoorbellProxy>,
    /// Keep physical workspace owners alive until the proxy has joined.
    workspace: WorkspaceLoans,
    /// 16-word GPU cold-beside state (`cold_bitmap[0..12]`, `cold_count[12]`, `pending_seq[13]`,
    /// `hot_count[14]`) plus dense `hot_indices` / `cold_indices` (`384` u32 each) enabling
    /// software-pipelined PDL `first_*_early` + `down_tiles_16_1152_masked` overlap.
    cold_state: Option<Buffer<u32>>,
    hot_indices: Option<Buffer<u32>>,
    cold_indices: Option<Buffer<u32>>,
    /// Dedicated scratch for fused PDL `shared_and_router_16_early` (`2 * inner * 16` f32 = 144 KiB
    /// + `inner / 32` u32 = 144 B self-resetting barrier counters), completing the 80/80 PDL chain!
    shared_sums: Option<Buffer<f32>>,
    shared_arrived: Option<Buffer<u32>>,
    /// Self-resetting per-group barrier & mod-4 strip counters (`3,648` u32s = `14.6 KiB`) for
    /// `DS41_TP2_DECODE_STREAM=1` (`split_experts_1152_early`).
    strip_counters: Option<Buffer<u32>>,
    /// Dynamic 128-byte TMA descriptors (`2 * 384` experts = 96 KiB each: `0..EXPERTS` for HOT /
    /// unified, `EXPERTS..2*EXPERTS` for COLD) + pinned staging & per-layer host descriptor cache
    /// (`0 B` GPU VRAM) for zero-stall hot-first overlapped SM121a prefill W1+W3 (`up_96` / `up_team`).
    tma_w1: Option<Buffer<[u64; 16]>>,
    tma_w3: Option<Buffer<[u64; 16]>>,
    h_tma_w1: Option<Pinned<[u64; 16]>>,
    h_tma_w3: Option<Pinned<[u64; 16]>>,
    pf_count: Option<Buffer<u32>>,
    h_pf_tasks: Option<Pinned<u32>>,
    h_pf_count: Option<Pinned<u32>>,
    tma_cache: Vec<[[(u64, [u64; 16]); EXPERTS]; 2]>,
    /// Persistent zero-alloc 32-worker `O_DIRECT` scratch for routed-only `missing_needed` prefill reads.
    prefill_delta_scratch: Vec<Vec<u8>>,
    /// Background zero-alloc `O_DIRECT` next-layer cold prefetcher (`DS41_PREFILL_STREAM=1`).
    prefill_stream: Option<PrefillStreamWorker>,
    tp2_prefill: bool,
    paired_prefill: bool,
    /// Event recorded right after prefill cold-expert uploads (`replace_slots`/`put_merged`) so
    /// layer `L` GPU MoE launches IMMEDIATELY without `stream.finish()`, and host waits ONLY on
    /// `upload_done` before returning `PrefillStreamBank` to `PrefillStreamWorker` for layer `L+1`!
    upload_done: Event,
    /// Sender and consumer completion events, reused only after the corresponding slot is free.
    w2_events: Vec<(Event, Event)>,
    timeline: timing::Timeline,
    /// Same-layer `staging` reuse cache for `2×16K L0..L19` Layer-Major Prefill (`0.00 ms` Chunk 1!).
    staged_cache: Option<StagedLayerCache>,
    /// Deferred post-MoE GPU-to-GPU `prefill_seed` flushed before `staging` is overwritten by `L+1`.
    pending_seed: Option<PendingPrefillSeed>,
    /// Encoder seed counts survive an all-hit chunk even without a staged bank.
    paired_seed: Option<PairedSeedCounts>,
    pass_index: u64,
}

enum PrefillSubset {
    Hot,
    /// Resident and already-staged experts from the first encoder chunk.
    Ready,
    Staged(usize),
    Promoted(usize),
}

impl Paged {
    /// Both launches use the original GPU CSR and write disjoint rows. The cold
    /// launch starts at the hot task count and uses separate pinned/GPU descriptor
    /// and count ranges, so the host never rewrites an outstanding hot transfer.
    #[allow(clippy::too_many_arguments)]
    fn launch_prefill_subset(
        &mut self,
        on: On<'_>,
        p: &mut crate::long::experts::Pairs,
        rows: &Rows,
        experts: &PagedExperts,
        layer: usize,
        count: usize,
        active: &[u32],
        active_counts: &[(u32, u32)],
        cold_mask: &[bool; EXPERTS],
        subset: PrefillSubset,
    ) -> Result<usize> {
        let On { kernels, stream, .. } = on;
        self.timeline.mark(stream, layer, "up_setup");
        let (cold, staged, offset) = match subset {
            PrefillSubset::Hot => (false, false, 0),
            PrefillSubset::Ready => (false, true, 0),
            PrefillSubset::Staged(hot_n) => (true, true, hot_n),
            PrefillSubset::Promoted(hot_n) => (true, false, hot_n),
        };
        let pairs = count * CHOSEN;
        let inner = self.inner;
        let up = up_pipe::Plan::new(self.world_size, inner, count);
        let room = if up.persistent { up_pipe::ROOM } else { TASKS };
        let mut tasks = Vec::with_capacity(2 * 4096);
        // Allow one extra task to detect overflow instead of silently truncating.
        let n = build_up_tasks_for_subset(
            active,
            active_counts,
            |eid| cold_mask[eid as usize] == cold,
            inner / 192,
            up.group,
            room + 1 - offset,
            &mut tasks,
        );
        check!(offset + n <= room, "prefill task overflow: {offset} + {n} > {room}");
        if n == 0 {
            return Ok(0);
        }

        let resident = &self.resident_layers[layer];
        let weights = if staged { &self.matrices } else { resident };
        let slot = usize::from(cold);
        let desc = slot * EXPERTS..(slot + 1) * EXPERTS;
        let tile_desc = up.descriptor;
        let tma_w1 = self.tma_w1.as_mut().expect("checked is_some");
        let tma_w3 = self.tma_w3.as_mut().expect("checked is_some");
        let h_w1 = self.h_tma_w1.as_mut().expect("checked is_some");
        let h_w3 = self.h_tma_w3.as_mut().expect("checked is_some");
        for (plane, (tma, host)) in [(&mut *tma_w1, h_w1), (&mut *tma_w3, h_w3)].into_iter().enumerate() {
            let addrs = weights[plane].host_addresses();
            {
                let mut dst = host.rewrite(stream, desc.clone())?;
                if cold {
                    fill_tma_descs_subset(tile_desc, inner, addrs, cold_mask, &mut dst)?;
                } else if staged {
                    // This is a transient merged table. Never put its addresses
                    // in the persistent per-layer resident descriptor cache.
                    fill_tma_descs_subset(tile_desc, inner, addrs, &[true; EXPERTS], &mut dst)?;
                } else if let Some(cache) = self.tma_cache.get_mut(layer) {
                    fill_tma_descs_cached(tile_desc, inner, addrs, &mut cache[plane], &mut dst)?;
                } else {
                    fill_tma_descs_subset(tile_desc, inner, addrs, &[true; EXPERTS], &mut dst)?;
                }
            }
            stream.put(tma, desc.start, host, desc.clone())?;
        }
        let pf_count = self.pf_count.as_mut().expect("checked is_some");
        let h_pf_tasks = self.h_pf_tasks.as_mut().expect("checked is_some");
        let h_pf_count = self.h_pf_count.as_mut().expect("checked is_some");
        let task_words = 2 * offset..2 * (offset + n);
        h_pf_tasks.rewrite(stream, task_words.clone())?.copy_from_slice(&tasks);
        stream.put(&mut p.tasks, task_words.start, h_pf_tasks, task_words.clone())?;
        h_pf_count.rewrite(stream, slot..slot + 1)?[0] = n as u32;
        stream.put(pf_count, slot, h_pf_count, slot..slot + 1)?;
        let _w1_track = weights[0].read_with_loan(stream, staged.then_some(&resident[0]))?;
        let _w3_track = weights[1].read_with_loan(stream, staged.then_some(&resident[1]))?;
        if up.persistent {
            up_pipe::launch(
                on,
                p,
                rows,
                count,
                experts,
                [tma_w1, tma_w3],
                desc,
                [&_w1_track, &_w3_track],
                task_words,
                Some((pf_count, slot)),
            )?;
            self.timeline.pipelined();
        } else if count >= 4096 {
            let program = &kernels.prefill.up_team;
            program.up_team(
                stream,
                &*kernels.one_sharing(n, 512, 90368, |s| program.prepare_up_team(s))?,
                &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                &*stream.nothing()?,
                &*stream.nothing()?,
                &*stream.nothing()?,
                &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                [u32::MAX; 3],
                (HIDDEN / 16) as u32,
                &*stream.read(&p.rows, ..pairs)?,
                &*stream.read(&p.weights, ..pairs)?.of()?,
                &*stream.read(&p.starts, ..)?.of()?,
                &*stream.read(&p.active, ..)?,
                &*stream.tiles_of_buffer(tma_w1, desc.clone())?,
                &*stream.places(&experts.w1.scales)?,
                &*stream.places(&experts.w1.rows)?,
                &*stream.tiles_of_buffer(tma_w3, desc.clone())?,
                &*stream.places(&experts.w3.scales)?,
                &*stream.places(&experts.w3.rows)?,
                false,
                &mut *stream.write(&mut p.codes, ..pairs * inner)?.of()?,
                &mut *stream.write(&mut p.scales, ..pairs * inner / SCALED)?,
                inner as u32,
                &*stream.read(&p.tasks, task_words.clone())?.of()?,
                &*stream.read(pf_count, slot..slot + 1)?,
                true,
            )?;
        } else {
            let program = &kernels.prefill.up_96;
            program.up_96(
                stream,
                &*kernels.one_sharing(n, 384, 79616, |s| program.prepare_up_96(s))?,
                &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                &*stream.nothing()?,
                &*stream.nothing()?,
                &*stream.nothing()?,
                &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                [u32::MAX; 3],
                (HIDDEN / 16) as u32,
                &*stream.read(&p.rows, ..pairs)?,
                &*stream.read(&p.weights, ..pairs)?.of()?,
                &*stream.read(&p.starts, ..)?.of()?,
                &*stream.read(&p.active, ..)?,
                &*stream.tiles_of_buffer(tma_w1, desc.clone())?,
                &*stream.places(&experts.w1.scales)?,
                &*stream.places(&experts.w1.rows)?,
                &*stream.tiles_of_buffer(tma_w3, desc.clone())?,
                &*stream.places(&experts.w3.scales)?,
                &*stream.places(&experts.w3.rows)?,
                false,
                &mut *stream.write(&mut p.codes, ..pairs * inner)?.of()?,
                &mut *stream.write(&mut p.scales, ..pairs * inner / SCALED)?,
                inner as u32,
                &*stream.read(&p.tasks, task_words.clone())?.of()?,
                &*stream.read(pf_count, slot..slot + 1)?,
            )?;
        }
        self.timeline.mark(stream, layer, if cold { "cold_up" } else { "hot_up" });
        Ok(n)
    }

    /// Flushes any deferred GPU-to-GPU `DS41_TP2_PREFILL_SEED=1` from `staging` -> `resident_layers`
    /// on `stream` before `staging` is overwritten by the next layer, and clears `staged_cache`.
    fn flush_pending_seed(&mut self, stream: &crate::device::Stream) -> Result<()> {
        self.staged_cache = None;
        let Some(pending) = self.pending_seed.take() else {
            return Ok(());
        };
        if pending.layer >= self.resident_layers.len() {
            return Ok(());
        }
        let Some(shared) = self.shared.as_ref().cloned() else {
            return Ok(());
        };
        let seed_repls = {
            let mut g = shared.lock().map_err(|_| Error::new("offload lock poisoned"))?;
            let rows = self.atomic_stats.rows.load(Ordering::Relaxed) as usize;
            if routed_only(self.tp2_prefill, rows) && ShortSeed::get() == ShortSeed::Repeat {
                g.offload
                    .plan_staged_seed(pending.layer, &pending.active_counts, pending.max_seed, true)?
            } else {
                g.offload
                    .plan_prefill_seed(pending.layer, &pending.active_counts, pending.max_seed)?
            }
        };
        if !seed_repls.is_empty() {
            let repl_slots: Vec<(usize, Option<u32>, u32, usize)> = seed_repls
                .iter()
                .map(|r| {
                    let src_slot = pending.cold_staging_slot[r.new_eid as usize];
                    check!(
                        src_slot != usize::MAX,
                        "deferred prefill_seed missing staging slot for cold expert {}",
                        r.new_eid
                    );
                    Ok((r.slot, r.old_eid, r.new_eid, src_slot))
                })
                .collect::<Result<Vec<_>>>()?;
            let layer_slots = &mut self.resident_layers[pending.layer];
            for (plane, slots) in layer_slots.iter_mut().enumerate() {
                let addr_stage = self.addr_stage.as_mut().map(|a| &mut a[plane]);
                slots.replace_slots_from_staging_on_stream(
                    stream,
                    &self.matrices[plane],
                    addr_stage,
                    &repl_slots,
                )?;
            }
            let mut g = shared.lock().map_err(|_| Error::new("offload lock poisoned"))?;
            for plane in 0..3 {
                g.host_addrs[pending.layer][plane] = layer_slots[plane].host_addresses_clone();
            }
            g.offload.commit_prefill_seed(pending.layer, &seed_repls)?;
            self.atomic_stats
                .prefill_seeded
                .fetch_add(seed_repls.len() as u32, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// Unified TP1-TP4 resident/offloaded routed experts with GPU-resident hit fast path.
///
/// Eliminates the per-layer host `stream.finish()` barrier and `!recording()` CUDA-graph
/// blocker whenever all routed experts hit in GPU-resident slots (or use the GPU doorbell
/// cold-beside path), and enforces strict `WS_LOAN` reclamation before prefill workspace use.
pub struct PagedResident {
    // An invalid packet is replaced with safe sentinels by unpack_activations
    // and must fail the request after the stream drains, even on all-hot ranks.
    packed_bad: Option<Words>,
    packed_rows_sent: usize,
    weights: Weights<PagedExperts>,
    experts: Experts<Paged>,
}

impl PagedResident {
    fn packed_bad_word(device: &Device, world_size: u8, max_rows: usize) -> Result<Option<Words>> {
        (world_size == 2 && max_rows >= packed_sp::MIN && packed_sp::enabled())
            .then(|| device.words("h_tp2_prefill_bad_packet", 1))
            .transpose()
    }

    pub(crate) fn check_packed_rows(&self) -> Result<()> {
        if let Some(bad) = &self.packed_bad {
            let row = bad[0].swap(0, Ordering::Acquire);
            check!(row == 0, "invalid TP2 prefill packet at one-based row {row}");
        }
        Ok(())
    }

    /// Default per-layer GPU-resident expert capacities backed by `mover_paging::budget`
    /// (`routed` profile + live `/proc/meminfo` `MemAvailable` auto-budgeting, or explicit
    /// `DS41_TP2_RESIDENT_CAP=<N>` / `DS41_TP2_AVG_CAP=<N>` overrides; all 384 on TP3/TP4).
    pub fn default_caps(world_size: u8) -> Result<[u32; LAYERS]> {
        let cap_env = std::env::var("DS41_TP2_RESIDENT_CAP").ok();
        let avg_env = std::env::var("DS41_TP2_AVG_CAP").ok();
        let prof_env = std::env::var("DS41_TP2_CAP_PROFILE").ok();
        let floor_env = std::env::var("DS41_TP2_MIN_FREE_MIB").ok();
        let pre_weights_reserve_mib = match world_size {
            1 => 36_864,
            2 => 22_528,
            _ => 0,
        };
        let (caps, _) = solve_caps_from_budget(
            world_size,
            read_mem_available_mib(),
            EXPERTS,
            pre_weights_reserve_mib,
            cap_env.as_deref(),
            avg_env.as_deref(),
            prof_env.as_deref(),
            floor_env.as_deref(),
        )?;
        Ok(caps)
    }

    /// Loads `Weights` FIRST so `rank{r}.ds41` + decoded scales are already reflected in Linux
    /// `/proc/meminfo` `MemAvailable`, then solves the AnTT-proved `mover_paging::budget` per-layer
    /// `routed` capacity profile (~260–268 avg/layer on 128 GiB GB10) before allocating GPU slabs.
    pub fn load_auto(
        on: On<'_>,
        path: &Path,
        rank: usize,
        world_size: u8,
        max_rows: usize,
        gpu_doorbell: bool,
        cold_beside: bool,
    ) -> Result<Self> {
        Self::load_auto_with_caps(on, path, rank, world_size, max_rows, gpu_doorbell, cold_beside, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_auto_with_caps(
        on: On<'_>,
        path: &Path,
        rank: usize,
        world_size: u8,
        max_rows: usize,
        gpu_doorbell: bool,
        cold_beside: bool,
        exchange: Option<&mut crate::mover::CapExchange<'_>>,
    ) -> Result<Self> {
        let mode = ResidencyMode::for_world_size(world_size)?;
        check!(max_rows >= 1, "max_rows must be >= 1");
        let device = on.stream.device();
        let (weights, file) = Weights::load_paged_for_world(device, on.kernels, path, rank, world_size as usize)?;
        let cap_env = std::env::var("DS41_TP2_RESIDENT_CAP").ok();
        let avg_env = std::env::var("DS41_TP2_AVG_CAP").ok();
        let prof_env = std::env::var("DS41_TP2_CAP_PROFILE").ok();
        let floor_env = std::env::var("DS41_TP2_MIN_FREE_MIB").ok();
        let avail_post_weights = read_mem_available_mib();
        let (base_caps, profile) = solve_caps_from_budget(
            world_size,
            avail_post_weights,
            max_rows,
            0,
            cap_env.as_deref(),
            avg_env.as_deref(),
            prof_env.as_deref(),
            floor_env.as_deref(),
        )?;
        let base_caps = if world_size == 2 && prefill_caps() != PrefillCaps::Off {
            let mut caps = long_prefill_caps(base_caps)?;
            let full = mover_paging::budget::TAIL_FIRST_LAYER;
            let before: u32 = base_caps[..full].iter().sum();
            let after: u32 = caps[..full].iter().sum();
            if prefill_caps() == PrefillCaps::Balanced {
                let moved = balance_prefill_tail(&mut caps)?;
                let final_full: u32 = caps[..full].iter().sum();
                eprintln!(
                    "TP2_PREFILL_CAPS rank={rank} mode=balanced full_before={before} full_after={final_full} \
                     to_full={} to_tail={moved}",
                    after - before
                );
            } else {
                eprintln!(
                    "TP2_PREFILL_CAPS rank={rank} full_before={before} full_after={after} moved={}",
                    after - before
                );
            }
            caps
        } else {
            base_caps
        };
        let cap_order = std::env::var_os("DS41_TP2_CAP_ORDER").filter(|_| world_size == 2);
        check!(cap_order.is_none() || exchange.is_some(), "TP2 cap calibration requires a shared startup budget");
        // A later logical clamp cannot free the tail of a MatrixSlots allocation.
        // Keep Start's independent checks for capacities, bindings and staging.
        let base_caps = if let Some(exchange) = exchange {
            check!(world_size == 2, "boot cap exchange requires TP2");
            let peers = exchange(&base_caps)?;
            let floor = if debug_small_cap_enabled() {
                1
            } else {
                mode.min_layer_cap()
            };
            let agreed = preclamp::agreed(rank, base_caps, &peers, floor, EXPERTS as u32).map_err(Error::new)?;
            let approved: u32 = base_caps.iter().sum();
            let skipped = approved - agreed.iter().sum::<u32>();
            let bytes = skipped as usize * 3 * HIDDEN * mode.inner_per_rank() / 2;
            eprintln!(
                "TP2_PRECLAMP rank={rank} local_slots={approved} skipped_slots={skipped} avoided_resident_bytes={bytes}"
            );
            if let Some(path) = cap_order {
                use mover_paging::cap_order::{BYTES, CapOrder, unanimous, vote};
                use std::io::Read;
                let path = Path::new(&path);
                let ready = (|| -> Result<_> {
                    // Join the veto exchange even if only one peer requested
                    // mutually exclusive prompt and decode profiles.
                    check!(prefill_caps() == PrefillCaps::Off, "TP2_CAP_ORDER conflicts with TP2_PREFILL_CAPS");
                    let mut bytes = Vec::with_capacity(BYTES + 1);
                    std::fs::File::open(path)
                        .during(path.display())?
                        .take(BYTES as u64 + 1)
                        .read_to_end(&mut bytes)
                        .during(path.display())?;
                    let order = CapOrder::parse(&bytes).during(path.display())?;
                    Ok((order.assign(agreed)?, order.digest, order.runs, order.frames))
                })();
                let words = vote(ready.as_ref().ok().map(|(caps, digest, ..)| (caps, *digest)));
                let peers = exchange(&words)?;
                let (caps, digest, runs, frames) = ready?;
                check!(unanimous(&words, &peers), "TP2 peers disagree on the calibrated caps or profile");
                let moved: u32 = caps.iter().zip(agreed).map(|(&a, b)| a.saturating_sub(b)).sum();
                eprintln!(
                    "TP2_CAP_ORDER rank={rank} runs={runs} frames={frames} digest={digest:016x} moved={moved}"
                );
                caps
            } else {
                agreed
            }
        } else {
            base_caps
        };
        let total: u32 = base_caps.iter().sum();
        let min_c = base_caps.iter().copied().min().unwrap_or(0);
        let max_c = base_caps.iter().copied().max().unwrap_or(0);
        eprintln!(
            "[tp{world_size}_paging r{rank}] profile={} total_slots={total} avg={:.1} range={min_c}..={max_c} \
             post_weights_mem_avail_mib={:?}",
            profile.as_str(),
            f64::from(total) / LAYERS as f64,
            avail_post_weights
        );
        let gpu_doorbell = gpu_doorbell || (mode.uses_nvme_offload() && gpu_doorbell_enabled_env());
        let offload = OffloadState::new(mode, base_caps, gpu_doorbell, cold_beside)?;
        let pool = ExpertPool::new(file, EXPERTS)?;
        let experts =
            Experts::new_paged_resident(device, pool, path, rank, world_size, max_rows, mode.inner_per_rank(), offload)?;
        let packed_bad = Self::packed_bad_word(device, world_size, max_rows)?;
        device.settle()?;
        Ok(Self {
            weights,
            experts,
            packed_bad,
            packed_rows_sent: 0,
        })
    }

    pub fn load(
        on: On<'_>,
        path: &Path,
        rank: usize,
        world_size: u8,
        base_caps: [u32; LAYERS],
        max_rows: usize,
        gpu_doorbell: bool,
        cold_beside: bool,
    ) -> Result<Self> {
        let mode = ResidencyMode::for_world_size(world_size)?;
        let offload = OffloadState::new(mode, base_caps, gpu_doorbell, cold_beside)?;
        check!(max_rows >= 1, "max_rows must be >= 1");
        let device = on.stream.device();
        let (weights, file) = Weights::load_paged_for_world(device, on.kernels, path, rank, world_size as usize)?;
        // Keep the host cold-miss ExpertPool bounded to EXPERTS (384) and do NOT populate it during boot.
        let pool = ExpertPool::new(file, EXPERTS)?;
        let experts =
            Experts::new_paged_resident(device, pool, path, rank, world_size, max_rows, mode.inner_per_rank(), offload)?;
        let packed_bad = Self::packed_bad_word(device, world_size, max_rows)?;
        device.settle()?;
        Ok(Self {
            weights,
            experts,
            packed_bad,
            packed_rows_sent: 0,
        })
    }

    pub fn weights(&self) -> &Weights<PagedExperts> {
        &self.weights
    }

    pub fn base_caps(&self) -> [u32; LAYERS] {
        self.experts
            .few
            .shared
            .as_ref()
            .and_then(|s| s.lock().ok().map(|g| *g.offload.base_caps()))
            .unwrap_or([0; LAYERS])
    }

    pub(crate) fn boot_bindings(&self) -> Result<(Vec<u8>, usize, u32)> {
        let shared = self
            .experts
            .few
            .shared
            .as_ref()
            .ok_or_else(|| Error::new("missing offload state"))?;
        let mut guard = shared.lock().map_err(|_| Error::new("offload lock poisoned"))?;
        let (bindings, reordered) = guard.offload.boot_bindings()?;
        let promotion = guard.offload.promotion_policy(prefill_seed_enabled_env(), prefill_seed_max_env());
        let prior = std::env::var("DS41_TP2_BOOT_PRIOR").as_deref() == Ok("1")
            && std::env::var_os("DS41_TP2_BOOT_PROFILE").is_some()
            && guard.offload.seed_boot_support()?;
        Ok((bindings, reordered, self.paging_policy(promotion) | (u32::from(prior) << 14)))
    }

    pub(crate) fn staging_capacity(&self) -> usize {
        self.experts.few.matrices[0].raw_device_ptrs().2
    }

    /// The last pass has no successor to drain its ordered hit cursor.
    pub(crate) fn finish_doorbell(&self) -> Result<()> {
        if let Some(proxy) = &self.experts.few.proxy {
            proxy.drain_and_check()?;
            if let Some(predictor) = &proxy.predictor {
                predictor.report(self.weights.rank, &proxy.shared)?;
            }
            let mut guard = proxy
                .shared
                .lock()
                .map_err(|_| Error::new("route trace lock poisoned"))?;
            if let Some(trace) = guard.route_trace.take() {
                trace.finish()?;
            }
        }
        Ok(())
    }

    fn paging_policy(&self, promotion: u16) -> u32 {
        if self.world_size() != 2 {
            return 0;
        }
        let enabled = ws_loan_enabled_env();
        let balance = enabled && std::env::var("DS41_TP2_LOAN_BALANCE").as_deref() == Ok("1");
        let tails = enabled && std::env::var("DS41_TP2_WS_LOAN_TAILS").as_deref() == Ok("1");
        let proxy = self.experts.few.proxy.as_ref();
        let ordered = proxy.is_some_and(|p| p.doorbell.len() >= hits::WORDS);
        let read_mode = proxy.and_then(|p| p.predictor.as_ref()).map_or(0, |p| p.mode as u32);
        u32::from(enabled)
            | (u32::from(balance) << 1)
            | (u32::from(tails) << 2)
            | (u32::from(ordered) << 3)
            | (u32::from(proxy.is_some()) << 4)
            | (u32::from(waves::enabled()) << 5)
            | ((ShortSeed::get() as u32) << 6)
            | (read_mode << 8)
            | prefill_caps().agreement_bits()
            // An older peer with a single-slot mailbox trains eviction on
            // hints it can lose. Never mix its policy with forecast-only.
            | (u32::from(proxy.is_some() && !ordered) << 11)
            | (u32::from(std::env::var_os("DS41_TP2_BOOT_PROFILE").is_some()) << 12)
            | (u32::from(tails && std::env::var("DS41_TP2_WS_LOAN_ARENA").as_deref() == Ok("1")) << 13)
            | (u32::from(promotion) << 16)
    }

    /// Register physical addresses only after the last boot allocation change.
    /// Keep draft and decode scratch reserved when lending the optional arena gaps.
    pub(crate) fn prepare_workspace(
        &mut self, rows: &Rows, attention: &crate::layers::attention::Attention,
    ) -> Result<usize> {
        let few = &mut self.experts.few;
        if few.world_size != 2 || std::env::var("DS41_TP2_WS_LOAN_TAILS").as_deref() != Ok("1") {
            return Ok(0);
        }
        check!(
            few.pass_index == 0 && ws_loan_enabled_env(),
            "TP2 workspace tails require WS_LOAN at startup"
        );
        let shared = few
            .shared
            .as_ref()
            .ok_or_else(|| Error::new("TP2 workspace tails require residency"))?;
        let mut guard = shared.lock().map_err(|_| Error::new("offload lock poisoned"))?;
        if guard.offload.base_caps().iter().all(|&c| c as usize == EXPERTS) {
            return Ok(0);
        }
        check!(
            few.proxy.is_some()
                && few.resident_layers.len() == LAYERS
                && (0..LAYERS).all(|l| guard.offload.is_layer_materialized(l))
                && guard.staging_ptrs.iter().all(|p| p.3 == PLANE),
            "TP2 workspace tails require fully materialized GPU doorbell paging"
        );
        let arena = (std::env::var("DS41_TP2_WS_LOAN_ARENA").as_deref() == Ok("1"))
            .then_some((&self.experts.pairs, attention));
        (few.workspace, guard.workspace) = WorkspaceLoans::new(rows, arena)?;
        Ok(guard.workspace.len())
    }

    /// Clamps logical resident caps to cross-rank agreed `min(rank0, rank1, ...)` at startup
    /// and clears any clamped experts from `resident_layers` device pointer tables so subsequent
    /// in-place promotions maintain exact 1:1 bijection.
    pub fn agree_lockstep_caps(&mut self, device: &Device, agreed: &[u32; LAYERS]) -> Result<()> {
        check!(
            self.experts.few.pass_index == 0,
            "cannot change resident caps after the first pass"
        );
        self.experts.few.staged_cache = None;
        self.experts.few.pending_seed = None;
        if let Some(proxy) = &self.experts.few.proxy {
            proxy.drain_and_check()?;
        }
        if let Some(shared) = &self.experts.few.shared {
            let mut guard = shared.lock().map_err(|_| Error::new("offload lock poisoned"))?;
            let evicted = guard.offload.lockstep_clamp_caps(agreed)?;
            let world = WorldSize::try_from(self.experts.few.world_size)?;
            let min_cap = *agreed.iter().min().unwrap();
            let needed = staging_slots_for(world, self.experts.few.max_rows, min_cap);
            // Every physical staging slot can be required when a wide prompt
            // requests all experts in the layer with the smallest agreed cap.
            for (plane, matrix) in self.experts.few.matrices.iter_mut().enumerate() {
                matrix.grow_empty_staging(device, needed)?;
                guard.staging_ptrs[plane] = matrix.raw_device_ptrs();
            }
            let mut cleared_any = false;
            for (layer, eids) in evicted.iter().enumerate() {
                if !eids.is_empty() && layer < self.experts.few.resident_layers.len() {
                    for plane in 0..3 {
                        self.experts.few.resident_layers[layer][plane]
                            .set_host_addresses(guard.host_addrs[layer][plane].clone());
                        self.experts.few.resident_layers[layer][plane].clear_experts(device, eids)?;
                        guard.host_addrs[layer][plane] =
                            self.experts.few.resident_layers[layer][plane].host_addresses_clone();
                    }
                    cleared_any = true;
                }
            }
            if cleared_any {
                device.settle()?;
            }
        }
        Ok(())
    }

    pub fn world_size(&self) -> usize {
        self.experts.few.world_size as usize
    }

    /// True iff every layer has all 384 experts resident in GPU memory.
    pub fn all_resident(&self) -> bool {
        self.experts.few.shared.as_ref().is_some_and(|s| {
            s.lock()
                .ok()
                .is_some_and(|g| g.offload.base_caps().iter().all(|&c| c as usize >= EXPERTS))
        })
    }

    pub fn graph_eligibility(&self, all_resident_hit: bool) -> PagingGraphEligibility {
        match &self.experts.few.shared {
            Some(shared) => shared
                .lock()
                .ok()
                .map(|g| g.offload.graph_eligibility(all_resident_hit))
                .unwrap_or_else(|| PagingGraphEligibility::new(false, false, false, 0)),
            None => PagingGraphEligibility::new(false, false, false, 0),
        }
    }

    /// Drain prior doorbells and lend the staging prefix plus any registered
    /// row tails for small decode passes. Reclaim before reusing either buffer.
    pub fn before_pass(&mut self, rows: u32, split: bool, sliced: bool) -> Result<()> {
        self.experts.few.timeline = timing::Timeline::default();
        self.experts.few.tp2_prefill = false;
        self.experts.few.paired_prefill = false;
        self.before_pass_layers(rows, split, sliced, LAYERS)
    }

    pub(crate) fn prefill_mark(&self, on: On<'_>, layer: usize, phase: &'static str) {
        self.experts.few.timeline.mark(on.stream, layer, phase);
    }

    /// A CED stop can skip the next MoE and the usual final-layer flush.
    /// For a pair, call this only after *both* encoder chunks have run.
    pub(crate) fn finish_prefill_chunk(&mut self, on: On<'_>) -> Result<()> {
        let few = &mut self.experts.few;
        if few.tp2_prefill && few.pending_seed.is_some() {
            few.flush_pending_seed(on.stream)?;
        }
        Ok(())
    }

    pub(crate) fn report_prefill(&mut self) {
        let sent = std::mem::take(&mut self.packed_rows_sent);
        if sent != 0 {
            eprintln!(
                "TP2_PREFILL_PACKED rank={} rows_sent={sent} bytes_per_row={} saved_tx_bytes={}",
                self.weights.rank,
                super::PACKED,
                sent * (HIDDEN * size_of::<u16>() - super::PACKED)
            );
        }
        let few = &mut self.experts.few;
        few.timeline.report(self.weights.rank, few.paired_prefill, few.pass_index);
    }

    /// Pass kind is explicit: a short prompt must reclaim WS_LOAN just like a long one.
    pub fn before_prefill(&mut self, rows: u32, halves: &[Halves], paired: bool) -> Result<()> {
        let tp2 = self.experts.few.world_size == 2;
        self.packed_rows_sent = 0;
        self.experts.few.timeline = timing::Timeline::begin(tp2);
        self.experts.few.tp2_prefill = tp2;
        self.experts.few.paired_prefill = paired;
        if let Some(guess) = self.experts.few.prefill_stream.as_mut().and_then(|pf| pf.guess.as_mut()) {
            guess.kept.fill(0);
            for half in halves {
                // Paired L19 starts the read from chunk zero. Only chunk one goes on to L20.
                if !paired || half.layer != mover_paging::ENCODER_LAYERS {
                    guess.kept[half.layer] = half.kept();
                }
            }
        }
        let limit = speculative_layers(tp2, halves.iter().map(|h| h.kept()));
        self.before_pass_layers(rows, false, false, limit)
    }

    /// Same as `before_pass` with an explicit `layer_limit` (`TRIMS = 20` on non-final prefill
    /// chunks, `LAYERS = 40` on final chunks) so `DS41_PREFILL_STREAM=1` never wastes NVMe I/O
    /// prefetching skipped layers `layer_limit..LAYERS`!
    fn before_pass_layers(&mut self, rows: u32, split: bool, sliced: bool, layer_limit: usize) -> Result<()> {
        self.experts.few.staged_cache = None;
        self.experts.few.pending_seed = None;
        self.experts.few.paired_seed =
            (self.experts.few.paired_prefill && prefill_seed_enabled_env()).then(PairedSeedCounts::default);
        if let Some(proxy) = &self.experts.few.proxy {
            proxy.drain_and_check()?;
        }
        if let Some(pf) = &mut self.experts.few.prefill_stream {
            pf.drain();
        }
        self.experts.few.pass_index += 1;
        let device = self.experts.few.device.clone();
        let stage_slots = self.experts.few.matrices[0].raw_device_ptrs().2;
        let mut prefill_plan: Option<Vec<Vec<u32>>> = None;
        let plan_layers = layer_limit.min(LAYERS);
        if let Some(shared) = &self.experts.few.shared {
            let mut guard = shared.lock().map_err(|_| Error::new("offload lock poisoned"))?;
            // The previous pass's ordered hits have drained before changing runs.
            guard.offload.begin_support_pass(self.experts.few.tp2_prefill);
            // Strictly clear any transient `C=6..=8` overflow pointers from the prior pass BEFORE
            // changing `WS_LOAN` or launching the next pass!
            if let Some((ov_layer, ov_eids)) = guard.active_overflow.take()
                && !ov_eids.is_empty()
                && ov_layer < self.experts.few.resident_layers.len()
            {
                for plane in 0..3 {
                    self.experts.few.resident_layers[ov_layer][plane]
                        .set_host_addresses(guard.host_addrs[ov_layer][plane].clone());
                    self.experts.few.resident_layers[ov_layer][plane].clear_experts(&device, &ov_eids)?;
                    guard.host_addrs[ov_layer][plane] =
                        self.experts.few.resident_layers[ov_layer][plane].host_addresses_clone();
                }
                device.settle()?;
            }
            let is_decode_pass = !self.experts.few.tp2_prefill && !split && !sliced && (rows as usize) <= DOORBELL_MAX_ROWS;
            // At most 32 rows need 192 experts, which fit the TP2 minimum base cap.
            // For 33..48 rows reserve a disjoint overflow suffix for the transient experts.
            let overflow_slots = if is_decode_pass && (rows as usize) > 32 {
                stage_slots.min(DOORBELL_OVERFLOW_SLOTS)
            } else {
                0
            };
            let staging_prefix = stage_slots.saturating_sub(overflow_slots);
            let loan_budget = staging_prefix + guard.workspace.len();
            check!(
                !self.experts.few.workspace.active() || guard.offload.is_loan_active(),
                "previous TP2 workspace reclaim failed"
            );
            // Reclaim before lending a smaller prefix so no loan overlaps the overflow suffix.
            let need_reclaim_for_budget_shrink =
                is_decode_pass && guard.offload.is_loan_active() && (guard.offload.total_loaned_slots() as usize) > loan_budget;
            if (!is_decode_pass || need_reclaim_for_budget_shrink) && guard.offload.is_loan_active() {
                self.experts.few.workspace.check_idle()?;
                // `reclaim_ws_loan_keep_hot` (exact Knapcio `reclaim_loan_keep_hot` parity!):
                // evicts ONLY the coldest slots across `0..base+loan` and moves surviving hot loaned
                // experts into freed base slots via GPU-to-GPU `cuMemcpyDtoDAsync_v2` (~3-5 ms total),
                // preserving 100% of the freshly warmed domain working set across prompts!
                let (loan_moves, evicted) = guard.offload.reclaim_ws_loan_keep_hot()?;
                let mut moves_by_layer: Vec<Vec<(usize, usize, u32)>> = vec![Vec::new(); LAYERS];
                for mv in loan_moves {
                    moves_by_layer[mv.layer].push((mv.from_staging_slot, mv.to_base_slot, mv.eid));
                }
                let mut touched_any = false;
                for layer in 0..self.experts.few.resident_layers.len() {
                    let mv = &moves_by_layer[layer];
                    let ev = &evicted[layer];
                    if !mv.is_empty() || !ev.is_empty() {
                        for plane in 0..3 {
                            self.experts.few.resident_layers[layer][plane]
                                .set_host_addresses(guard.host_addrs[layer][plane].clone());
                            self.experts.few.resident_layers[layer][plane].move_from_loan_and_clear(
                                &device,
                                &self.experts.few.matrices[plane],
                                &guard.workspace,
                                plane,
                                mv,
                                ev,
                            )?;
                            guard.host_addrs[layer][plane] =
                                self.experts.few.resident_layers[layer][plane].host_addresses_clone();
                        }
                        touched_any = true;
                    }
                }
                if touched_any || self.experts.few.workspace.active() {
                    device.settle()?;
                }
                self.experts.few.workspace.release();
            }
            if is_decode_pass && ws_loan_enabled_env() {
                self.experts.few.workspace.activate()?;
                if guard.offload.activate_ws_loan(loan_budget) == 0 {
                    self.experts.few.workspace.release();
                }
                guard.overflow_base_slot = staging_prefix;
                guard.overflow_cap = overflow_slots;
            } else if is_decode_pass {
                guard.overflow_base_slot = 0;
                guard.overflow_cap = overflow_slots;
            } else {
                guard.overflow_base_slot = 0;
                guard.overflow_cap = 0;
            }
            // Kick cancellable `DS41_PREFILL_STREAM=1` BEFORE layer 0 Attention/Router ONLY for
            // `0..plan_layers` when the pass is wide enough to trigger cold paging. For `rows < 4096`,
            // cap speculative prefetch per layer at `rows * CHOSEN` so small prompts never over-read!
            let min_cap = guard.offload.base_caps().iter().copied().min().unwrap_or(EXPERTS as u32) as usize;
            if (rows as usize) >= prefill_stream_min_rows_env()
                && (rows as usize).saturating_mul(CHOSEN) > min_cap
                && plan_layers > 0
                && prefill_stream_enabled_env()
                && guard.offload.mode().uses_nvme_offload()
                && self.experts.few.prefill_stream.is_some()
            {
                let spec_cap = if (rows as usize) < 4096 {
                    (rows as usize).saturating_mul(CHOSEN).min(EXPERTS)
                } else {
                    EXPERTS
                };
                let mut plan = Vec::with_capacity(plan_layers);
                for l in 0..plan_layers {
                    let cold: Vec<u32> = (0..EXPERTS as u32)
                        .filter(|&eid| !guard.offload.is_resident(l, eid as u16))
                        .take(spec_cap)
                        .collect();
                    plan.push(cold);
                }
                prefill_plan = Some(plan);
            }
            let doorbell = self.experts.few.proxy.as_ref().map(|p| p.doorbell.host_words());
            let loan_slots = guard.offload.total_loaned_slots();
            self.experts.few.atomic_stats.reset(rows, loan_slots, doorbell);
            if let ProxyShared {
                route_trace: Some(trace),
                offload,
                ..
            } = &mut *guard
            {
                trace.end_pass()?;
                if !self.experts.few.tp2_prefill
                    && (1..=16).contains(&rows)
                    && offload.base_caps().iter().any(|&cap| (cap as usize) < EXPERTS)
                {
                    trace.begin(
                        self.experts.few.pass_index,
                        rows,
                        |layer| offload.base_caps()[layer]
                            + if offload.is_loan_active() { offload.loaned_caps()[layer] } else { 0 },
                        |layer, id| offload.is_resident(layer, id),
                    )?;
                }
            }
        }
        if let Some(pf) = &mut self.experts.few.prefill_stream {
            if let Some(plan) = prefill_plan {
                let wave = waves::eligible(self.experts.few.tp2_prefill, waves::enabled(), 0, rows as usize);
                pf.begin_prefill(plan, wave);
            } else if !split && !sliced && (rows as usize) <= DOORBELL_MAX_ROWS {
                // Release the ~1.05 GiB flat prefill bank + delta scratch back to Linux during decode!
                pf.release_bank_if_idle();
                self.experts.few.prefill_delta_scratch.clear();
            }
        }
        Ok(())
    }

    /// 100% lock-free snapshot of the current/last pass paging stats (ZERO `ProxyShared` mutex lock!).
    pub fn last_pass_stats(&self) -> PassPagingStats {
        let doorbell = self.experts.few.proxy.as_ref().map(|p| p.doorbell.host_words());
        let mut stats = self.experts.few.atomic_stats.snapshot(doorbell);
        if let Some(pf) = &self.experts.few.prefill_stream {
            stats.prefill_pruned = pf.pruned;
        }
        stats
    }

    /// Runs one MoE layer on the GPU-resident hit fast path (ZERO host `stream.finish()`,
    /// CUDA-graph capturable when `all_resident_hit || gpu_doorbell_cold`) WITHOUT calling
    /// `rows.sum_and_share`, returning `Some(Sent::Placed { .. })` when `add_experts_direct` wrote
    /// directly into the RDMA TX slab so `PagedDecode::run_decode` can run fused PDL
    /// `rows.sum_and_go_on` across all 39 MoE layer boundaries!
    pub fn run_layer_sent(
        &mut self,
        on: On<'_>,
        half: Halves,
        images: Option<&Buffer<u8>>,
        rows: &mut Rows,
        all_resident_hit: bool,
    ) -> Result<Option<Sent>> {
        let (_, sent) = self.run_layer_inner(on, half, images, rows, all_resident_hit, None, None)?;
        crate::decode_timing::mark(on.kernels, on.stream, half.layer, "moe_finish")?;
        self.log_pass_stats_if_last(on, half.layer);
        Ok(sent)
    }

    /// Runs one MoE layer on the GPU-resident hit fast path and completes the collective sum via
    /// `rows.sum_and_share` (preserved 100% compatible for prefill & existing callers).
    pub fn run_layer(
        &mut self,
        on: On<'_>,
        half: Halves,
        images: Option<&Buffer<u8>>,
        rows: &mut Rows,
        all_resident_hit: bool,
    ) -> Result<PagingTelemetry> {
        let (tel, sent) = self.run_layer_inner(on, half, images, rows, all_resident_hit, None, None)?;
        crate::decode_timing::mark(on.kernels, on.stream, half.layer, "moe_finish")?;
        let layer = &self.weights.layers[half.layer];
        let mix = (half.form == Form::Many && half.is_parted()).then_some(&layer.forward_mix);
        rows.sum_and_share(on, mix, half.kept(), sent)?;
        self.log_pass_stats_if_last(on, half.layer);
        Ok(tel)
    }

    /// The startup vote and the dispatch must agree on the path that owns
    /// the reduction. Only the P24A branch can publish direct owner rows.
    pub(crate) fn prefill_one_w2_enabled(&self) -> bool {
        self.world_size() == 2
            && prefill_fast_kernels_env()
            && prefill_w2_p24a_enabled_env()
            && std::env::var("DS41_TP2_PREFILL_ONE_W2").as_deref() == Ok("1")
    }

    /// Returns true when the W2 bands already reduced into the caller's owner rows.
    pub fn run_layer_sp(
        &mut self,
        on: On<'_>,
        half: Halves,
        images: Option<&Buffer<u8>>,
        rows: &mut Rows,
        all_resident_hit: bool,
        destination: std::ops::Range<usize>,
        ping_pong: bool,
    ) -> Result<bool> {
        self.run_layer_sp_packet(on, half, images, rows, all_resident_hit, destination, ping_pong, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_layer_sp_packet(
        &mut self,
        on: On<'_>,
        half: Halves,
        images: Option<&Buffer<u8>>,
        rows: &mut Rows,
        all_resident_hit: bool,
        destination: std::ops::Range<usize>,
        ping_pong: bool,
        packet: Option<packed_sp::Layout>,
    ) -> Result<bool> {
        check!(
            packet.is_none() || (!ping_pong && images.is_none()),
            "packed FFN requires single-batch text SP"
        );
        let mut output = mover_exec::prefill::tp2_w2_split(half.kept(), ping_pong)
            .filter(|_| {
                self.prefill_one_w2_enabled() && on.ring.world_size() == 2 && on.ring.capabilities().gpu_direct
            })
            .map(|split| OwnerOutput {
                destination,
                split,
                complete: false,
            });
        let (_, sent) = self.run_layer_inner(on, half, images, rows, all_resident_hit, output.as_mut(), packet)?;
        check!(
            sent.is_none(),
            "unexpected direct-MR Sent on full-SP prefill layer {}",
            half.layer
        );
        self.log_pass_stats_if_last(on, half.layer);
        Ok(output.is_some_and(|out| out.complete))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_inner(
        &mut self,
        on: On<'_>,
        half: Halves,
        images: Option<&Buffer<u8>>,
        rows: &mut Rows,
        all_resident_hit: bool,
        owner: Option<&mut OwnerOutput>,
        packet: Option<packed_sp::Layout>,
    ) -> Result<(PagingTelemetry, Option<Sent>)> {
        self.prefill_mark(on, half.layer, "pre_moe");
        let elig = self.graph_eligibility(all_resident_hit);
        if on.stream.device().recording() {
            check!(
                elig.graph_capturable,
                "cannot record CUDA graph on non-resident host-sync paging fallback"
            );
        }
        let layer = self.weights.layers.get(half.layer).ok_or_else(|| Error(format!("no layer {}", half.layer)))?;
        let weights = &layer.forward;
        let images = images.filter(|_| weights.image_bias.is_some());
        let count = half.kept();
        let mut deferred_shared = None;
        if let Some(packet) = packet {
            let bad = self
                .packed_bad
                .as_ref()
                .ok_or_else(|| Error::new("missing packed FFN status"))?;
            check!(
                self.experts.few.tp2_prefill
                    && packet.rows().len() * 2 == count
                    && packet.rows().start == self.weights.rank * (count / 2),
                "inconsistent packed FFN owner"
            );
            self.experts.begin_packed_sp(on, weights, rows, count, packet, bad)?;
            self.packed_rows_sent += packet.rows().len();
        } else if images.is_none()
            && count <= 16
            && fused_shared_router_enabled_env()
            && self.experts.few.shared_sums.is_some()
            && self.experts.few.shared_arrived.is_some()
        {
            // Keep the verified router and forecast on the main stream. Only the
            // nonblocking TP2 cold split can start shared work after ringing.
            static FIRST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let router_only = *FIRST
                .get_or_init(|| std::env::var("DS41_TP2_DOORBELL_FIRST").as_deref() == Ok("1"))
                && self.world_size() == 2
                && self.experts.few.inner == 1152
                && half.form == Form::Few
                && (1..=8).contains(&count)
                && !self.experts.few.tp2_prefill
                && !all_resident_hit
                && elig.gpu_doorbell_cold
                && self.experts.few.proxy.is_some()
                && cold_beside_enabled_env();
            self.experts
                .begin_fused_decode_pdl(on, weights, count, rows, router_only)?;
            deferred_shared = router_only.then_some(weights);
        } else {
            self.experts.begin_short(on, weights, half, images, rows)?;
        }
        crate::decode_timing::mark(on.kernels, on.stream, half.layer, "shared_router")?;
        self.prefill_mark(on, half.layer, "router");
        // Pick/list has consumed all scores. Reuse that scratch, preserving
        // the actual gate's IDs, CSR, scales, shared product and input.
        if !self.experts.few.tp2_prefill
            && !all_resident_hit
            && images.is_none()
            && (1..=router_read::MAX_ROWS).contains(&count)
            && let Some(pred) = self.experts.few.proxy.as_ref().and_then(|p| p.predictor.as_ref())
            && let Some(target) = pred.mode.target(half.layer)
        {
            pred.launch(
                on,
                half.layer,
                count,
                &self.weights.layers[target].forward,
                rows,
                &mut self.experts.pairs.scores,
            )?;
            crate::decode_timing::mark(on.kernels, on.stream, half.layer, "router_forecast")?;
        }
        // After scatter_pairs, the unsorted IDs, shares and scores are scratch.
        // Verification still needs the original IDs. The next gate sees this
        // layer's input solely to schedule SSD reads, never for the model output.
        if self.experts.few.tp2_prefill
            && count >= 512
            && !all_resident_hit
            && !on.stream.device().recording()
            && let Some((kept, budget)) = self.experts.few.prefill_stream.as_ref().and_then(|pf| pf.guess_rows(half.layer))
            && !verify_experts_list_env()
            && let Some(next) = self.weights.layers.get(half.layer + 1)
        {
            let mut at = 0;
            let available = packed_sp::forecast_window(count, kept, packet);
            for sample in guess_retained_with_budget(available.len(), available.len(), budget) {
                let range = available.start + sample.start..available.start + sample.end;
                let end = at + range.len();
                self.experts.score(on, &next.forward, range, rows)?;
                self.experts.pick(on, &next.forward, at..end, None, None)?;
                at = end;
            }
            if at != 0
                && let Some(guess) = self
                    .experts
                    .few
                    .prefill_stream
                    .as_mut()
                    .and_then(|pf| pf.guess.as_mut())
            {
                let n = at * CHOSEN;
                on.stream.get(&mut guess.ids, 0, &self.experts.pairs.ids, ..n)?;
                guess.queued = Some((half.layer + 1, n));
            }
        }
        self.experts.paged_with_fast_path(
            on,
            &weights.experts,
            deferred_shared,
            half.layer,
            count,
            rows,
            all_resident_hit,
            owner,
        )
    }

    fn log_pass_stats_if_last(&self, on: On<'_>, layer_idx: usize) {
        if layer_idx + 1 == LAYERS && self.weights.rank == 0 && !on.stream.device().recording() && paging_stats_enabled() {
            let s = self.last_pass_stats();
            let idx = self.experts.few.pass_index;
            let ws = self.experts.few.world_size;
            eprintln!(
                "[tp{ws}_paging] pass#{idx} rows={} doorbell={} loan={} hit_layers={}/{LAYERS} \
                 promoted={} fallback={} seeded={} pruned={} staged_hits={} cold={} pf_hits={} nvme_ms={:.2} bg_nvme_ms={:.2} put_ms={:.2}",
                s.rows,
                s.doorbell_layers,
                s.loan_slots,
                s.hit_layers,
                s.promoted_layers,
                s.staging_fallback_layers,
                s.prefill_seeded,
                s.prefill_pruned,
                s.staged_hits,
                s.cold_experts,
                s.prefetch_hits,
                s.nvme_us as f64 / 1000.0,
                s.prefill_bg_nvme_us as f64 / 1000.0,
                s.gpu_put_us as f64 / 1000.0,
            );
        }
    }
}

fn paging_stats_enabled() -> bool {
    !matches!(
        std::env::var("DS41_TP2_PAGING_STATS").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

impl PagedShort {
    /// The host can retain more than a batch. Only one batch at a time goes to the device.
    pub fn load(on: On<'_>, path: &Path, rank: usize, capacity: usize) -> Result<Self> {
        check!(((LEAST - 1) * CHOSEN..=LAYERS * EXPERTS).contains(&capacity), "bad host capacity {capacity}");
        let device = on.stream.device();
        let (weights, file) = Weights::load_paged(device, on.kernels, path, rank)?;
        let pool = ExpertPool::new(file, capacity)?;
        let experts = Experts::new_paged(device, pool, LEAST - 1)?;
        device.settle()?;
        Ok(Self { weights, experts })
    }

    pub fn weights(&self) -> &Weights<PagedExperts> {
        &self.weights
    }

    pub fn world_size(&self) -> usize {
        self.experts.few.world_size as usize
    }

    /// True iff every layer has all 384 experts resident in GPU memory.
    pub fn all_resident(&self) -> bool {
        self.experts.few.shared.as_ref().is_some_and(|s| {
            s.lock()
                .ok()
                .is_some_and(|g| g.offload.base_caps().iter().all(|&c| c as usize >= EXPERTS))
        })
    }

    /// Like `Experts::run` for one to three prompt rows, including the shared product and the rank sum.
    pub fn run(&mut self, on: On<'_>, half: Halves, images: Option<&Buffer<u8>>, rows: &mut Rows) -> Result<()> {
        check!(!on.stream.device().recording(), "cannot page experts in a graph");
        check!(
            half.form == Form::Many && half.from <= half.first && half.first < half.end && half.kept() < LEAST,
            "paged experts need one to three prompt rows"
        );
        let layer = self.weights.layers.get(half.layer).ok_or_else(|| Error(format!("no layer {}", half.layer)))?;
        let weights = &layer.forward;
        let images = images.filter(|_| weights.image_bias.is_some());
        self.experts.begin_short(on, weights, half, images, rows)?;
        self.experts.paged(on, &weights.experts, half.layer, half.kept(), rows)?;
        rows.sum_and_share(on, half.is_parted().then_some(&layer.forward_mix), half.kept(), None)
    }
}

fn check_list(ids: &[u32], active: &[u32]) -> Result<()> {
    check!(
        !ids.is_empty() && ids.chunks(CHOSEN).all(|row| { row.len() == CHOSEN && row.windows(2).all(|w| w[0] < w[1]) }),
        "invalid expert choices"
    );
    check!(
        !active.is_empty()
            && active.len() <= ids.len()
            && active.windows(2).all(|w| w[0] < w[1])
            && active.iter().all(|&id| (id as usize) < EXPERTS)
            && outside(ids, active).is_empty()
            && outside(active, ids).is_empty(),
        "invalid active expert list"
    );
    Ok(())
}

impl Experts<Paged> {
    pub(super) fn new_paged(device: &Device, pool: ExpertPool, most: usize) -> Result<Self> {
        check!((1..LEAST).contains(&most), "invalid paged row capacity {most}");
        // down_tiles_16 is specialized to 576. Wider shards use down_steps_16.
        check!(INNER == 576, "paged short prompts need 576 inner columns");
        let slots = |name| MatrixSlots::new(device, name, most * CHOSEN, HIDDEN * INNER / 2, EXPERTS);
        Self::allocate(device, most, || {
            Ok(Paged {
                device: device.clone(),
                world_size: 1,
                inner: INNER,
                max_rows: most,
                pool,
                resident_layers: Vec::new(),
                matrices: [slots("paged.w1")?, slots("paged.w3")?, slots("paged.w2")?],
                cold_stage: None,
                addr_stage: None,
                h_actives: None,
                h_active: None,
                h_starts: None,
                shared: None,
                atomic_stats: Arc::new(AtomicPassPagingStats::default()),
                proxy: None,
                workspace: WorkspaceLoans::default(),
                cold_state: None,
                hot_indices: None,
                cold_indices: None,
                shared_sums: None,
                shared_arrived: None,
                strip_counters: None,
                tma_w1: None,
                tma_w3: None,
                h_tma_w1: None,
                h_tma_w3: None,
                pf_count: None,
                h_pf_tasks: None,
                h_pf_count: None,
                tma_cache: Vec::new(),
                prefill_delta_scratch: Vec::new(),
                prefill_stream: None,
                tp2_prefill: false,
                paired_prefill: false,
                upload_done: device.event("ev_paged_upload_done")?,
                w2_events: Vec::new(),
                timeline: timing::Timeline::default(),
                staged_cache: None,
                pending_seed: None,
                paired_seed: None,
                pass_index: 0,
            })
        })
    }

    /// Allocates per-layer resident GPU `MatrixSlots` (`resident_layers[0..LAYERS]`) sized to
    /// `offload.base_caps()[l]`, materializes every initial resident expert shard onto the GPU,
    /// allocates `staging` (also loaned during decode via `WS_LOAN`), and starts the background
    /// `DoorbellProxy` + `MultiHopPrefetcher` when `gpu_doorbell` is enabled.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_paged_resident(
        device: &Device,
        mut pool: ExpertPool,
        path: &Path,
        rank: usize,
        world_size: u8,
        most: usize,
        inner: usize,
        mut offload: OffloadState,
    ) -> Result<Self> {
        check!(
            matches!(inner, 576 | 768 | 1152 | 2304),
            "unsupported TP inner width {inner}"
        );
        let boot_profile = if world_size == 2
            && let Some(path) = std::env::var_os("DS41_TP2_BOOT_PROFILE")
        {
            use mover_paging::boot::{BYTES, BootOrder};
            use std::io::Read;
            let path = Path::new(&path);
            let file = std::fs::File::open(path).during(path.display())?;
            let mut bytes = Vec::with_capacity(BYTES + 1);
            file.take(BYTES as u64 + 1)
                .read_to_end(&mut bytes)
                .during(path.display())?;
            let order = BootOrder::parse(&bytes).during(path.display())?;
            eprintln!(
                "TP2_BOOT_PROFILE rank={rank} runs={} frames={} digest={:016x}",
                order.runs, order.frames, order.digest
            );
            Some(order)
        } else {
            None
        };
        if world_size == 2 {
            let sorted = boot_profile.is_some() || pool.ranked_boot();
            let ranked = match std::env::var("DS41_TP2_BOOT_RANK").as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => sorted,
            };
            offload.set_ranked_boot(ranked);
            let eviction = offload.eviction_policy();
            let short_seed = ShortSeed::get();
            eprintln!(
                "TP2_EVICTION rank={rank} policy={eviction:?} sorted={sorted} ranked_boot={ranked} short_seed={short_seed:?}"
            );
        }
        let route_trace = if world_size == 2
            && let Some(path) = std::env::var_os("DS41_TP2_ROUTE_TRACE")
        {
            check!(
                offload.gpu_doorbell() && cold_beside_enabled_env(),
                "TP2 route trace requires cold doorbells"
            );
            (rank == 0)
                .then(|| route_trace::Trace::open(Path::new(&path)))
                .transpose()?
        } else {
            None
        };
        let bytes = HIDDEN * inner / 2;
        let base_caps = *offload.base_caps();
        let mut resident_layers = Vec::with_capacity(LAYERS);
        // Zero-alloc 32-worker direct `O_DIRECT` boot bank (270 MiB + 96 MiB scratch, dropped right
        // after boot): eliminates ~95 GB of per-expert `Vec` allocations/page-faults and cuts TP2
        // boot preload from ~47.9s -> ~18-21s (matching Knapcio's 21.47s)!
        const BOOT_CHUNK: usize = 32;
        let boot_workers = prefill_io_workers_env();
        let mut boot_bank = PrefillStreamBank::new(None, bytes);
        boot_bank.ensure_experts(BOOT_CHUNK)?;
        let mut boot_scratch: Vec<Vec<u8>> = (0..boot_workers).map(|_| Vec::new()).collect();
        for (layer, &cap) in base_caps.iter().enumerate() {
            let cap_usize = cap as usize;
            let mut layer_slots = [
                MatrixSlots::new(device, &format!("resident.l{layer}.w1"), cap_usize, bytes, EXPERTS)?,
                MatrixSlots::new(device, &format!("resident.l{layer}.w3"), cap_usize, bytes, EXPERTS)?,
                MatrixSlots::new(device, &format!("resident.l{layer}.w2"), cap_usize, bytes, EXPERTS)?,
            ];
            let initial_ids = match &boot_profile {
                Some(profile) => profile.prefix(layer, cap)?,
                None => pool.boot_experts(layer, cap)?,
            };
            let mut batches = [
                layer_slots[0].begin_put(),
                layer_slots[1].begin_put(),
                layer_slots[2].begin_put(),
            ];
            for (chunk_idx, chunk) in initial_ids.chunks(BOOT_CHUNK).enumerate() {
                let slot_base = chunk_idx * BOOT_CHUNK;
                {
                    let mut slices = boot_bank.aligned_slices_mut(chunk.len());
                    pool.read_uncached_many_into_planes(layer, chunk, &mut slices, &mut boot_scratch, true)?;
                }
                let chunk_bytes = chunk.len() * bytes;
                for (plane, (slots, put_batch)) in layer_slots.iter_mut().zip(batches.iter_mut()).enumerate() {
                    let off = boot_bank.offsets[plane];
                    slots.put_chunk_contiguous(
                        put_batch,
                        device,
                        slot_base,
                        chunk,
                        &boot_bank.planes[plane].as_slice()[off..off + chunk_bytes],
                    )?;
                }
            }
            for (slots, put_batch) in layer_slots.iter_mut().zip(batches) {
                slots.finish_put(put_batch, device)?;
            }
            for (slot_idx, &eid) in initial_ids.iter().enumerate() {
                offload.record_gpu_loaded(layer, eid, slot_idx as u16)?;
            }
            offload.mark_layer_materialized(layer)?;
            resident_layers.push(layer_slots);
        }
        drop(boot_bank);
        drop(boot_scratch);
        device.settle()?;

        let world = WorldSize::try_from(world_size)?;
        let min_base_cap = base_caps.iter().copied().min().unwrap_or(0);
        let stage_slots = staging_slots_for(world, most, min_base_cap);
        let staging = [
            MatrixSlots::new(device, "staging.w1", stage_slots, bytes, EXPERTS)?,
            MatrixSlots::new(device, "staging.w3", stage_slots, bytes, EXPERTS)?,
            MatrixSlots::new(device, "staging.w2", stage_slots, bytes, EXPERTS)?,
        ];
        let cold_stage = [
            device.pinned("h_cold_stage.w1", PINNED_COLD_SLOTS * bytes)?,
            device.pinned("h_cold_stage.w3", PINNED_COLD_SLOTS * bytes)?,
            device.pinned("h_cold_stage.w2", PINNED_COLD_SLOTS * bytes)?,
        ];
        let addr_stage = [
            device.pinned("h_addr_stage.w1", EXPERTS)?,
            device.pinned("h_addr_stage.w3", EXPERTS)?,
            device.pinned("h_addr_stage.w2", EXPERTS)?,
        ];
        let h_actives = device.pinned("h_paged_actives", 1)?;
        let h_active = device.pinned("h_paged_active", EXPERTS)?;
        let h_starts = device.pinned("h_paged_starts", EXPERTS + 1)?;
        let host_addrs: Vec<[Vec<[u64; 2]>; 3]> = resident_layers
            .iter()
            .map(|l| [l[0].host_addresses_clone(), l[1].host_addresses_clone(), l[2].host_addresses_clone()])
            .collect();
        let lookahead_env = std::env::var("DS41_TP2_LOOKAHEAD_MAX").ok();
        let lookahead_max = resolve_lookahead_max(lookahead_env.as_deref(), true, world);
        let enable_proxy = offload.gpu_doorbell() && offload.mode().uses_nvme_offload();
        let enable_prefill_stream = offload.mode().uses_nvme_offload() && prefill_stream_enabled_env();
        let atomic_stats = Arc::new(AtomicPassPagingStats::default());
        let shared = Arc::new(Mutex::new(ProxyShared {
            staging_ptrs: staging.each_ref().map(MatrixSlots::raw_device_ptrs),
            workspace: Arc::default(),
            offload,
            host_addrs,
            prefetcher: MultiHopPrefetcher::new(),
            router_reads: None,
            route_trace,
            prefetched: HashMap::new(),
            prefetch_order: VecDeque::new(),
            prefetch_free_pool: Vec::new(),
            lookahead_max,
            overflow_base_slot: 0,
            overflow_cap: 0,
            active_overflow: None,
            atomic_stats: Arc::clone(&atomic_stats),
        }));
        let proxy = if enable_proxy {
            Some(DoorbellProxy::start(
                device,
                path,
                rank,
                world_size,
                &resident_layers,
                Arc::clone(&shared),
            )?)
        } else {
            None
        };
        let (cold_state, hot_indices, cold_indices) = if enable_proxy {
            (
                Some(device.zeros("d_tp2_cold_state", 16)?),
                Some(device.zeros("d_tp2_hot_indices", EXPERTS)?),
                Some(device.zeros("d_tp2_cold_indices", EXPERTS)?),
            )
        } else {
            (None, None, None)
        };
        let shared_sums = Some(device.zeros("d_paged_sh_sums", 2 * 16 * inner)?);
        let shared_arrived = Some(device.zeros("d_paged_sh_arrived", inner / SCALED)?);
        let strip_counters = if enable_proxy && inner == 1152 {
            Some(device.zeros("d_paged_strip_ctrs", ds41_moe::strips::COUNTER_WORDS)?)
        } else {
            None
        };
        let (tma_w1, tma_w3, h_tma_w1, h_tma_w3, pf_count, h_pf_tasks, h_pf_count, tma_cache) =
            if inner.is_multiple_of(192) {
                (
                    Some(device.unwritten("d_paged_tma_w1", 2 * EXPERTS)?),
                    Some(device.unwritten("d_paged_tma_w3", 2 * EXPERTS)?),
                    Some(device.pinned("h_paged_tma_w1", 2 * EXPERTS)?),
                    Some(device.pinned("h_paged_tma_w3", 2 * EXPERTS)?),
                    Some(device.zeros("d_paged_pf_count", 2)?),
                    Some(device.pinned("h_paged_pf_tasks", 2 * TASKS)?),
                    Some(device.pinned("h_paged_pf_count", 2)?),
                    vec![[[(0u64, [0u64; 16]); EXPERTS]; 2]; LAYERS],
                )
            } else {
                (None, None, None, None, None, None, None, Vec::new())
            };
        let prefill_stream = if enable_prefill_stream {
            Some(PrefillStreamWorker::start(device, path, rank, world_size, bytes)?)
        } else {
            None
        };
        Self::allocate_with_inner(device, most, inner, || {
            Ok(Paged {
                device: device.clone(),
                world_size,
                inner,
                max_rows: most,
                pool,
                resident_layers,
                matrices: staging,
                cold_stage: Some(cold_stage),
                addr_stage: Some(addr_stage),
                h_actives: Some(h_actives),
                h_active: Some(h_active),
                h_starts: Some(h_starts),
                shared: Some(shared),
                atomic_stats,
                proxy,
                workspace: WorkspaceLoans::default(),
                cold_state,
                hot_indices,
                cold_indices,
                shared_sums,
                shared_arrived,
                strip_counters,
                tma_w1,
                tma_w3,
                h_tma_w1,
                h_tma_w3,
                pf_count,
                h_pf_tasks,
                h_pf_count,
                tma_cache,
                prefill_delta_scratch: Vec::new(),
                prefill_stream,
                tp2_prefill: false,
                paired_prefill: false,
                upload_done: device.event("ev_paged_upload_done")?,
                w2_events: Vec::new(),
                timeline: timing::Timeline::default(),
                staged_cache: None,
                pending_seed: None,
                paired_seed: None,
                pass_index: 0,
            })
        })
    }

    /// For 1–16 rows, run the fused gate and shared up projection, fork
    /// shared down onto the auxiliary stream and pick the routed experts.
    /// In router-only mode, the caller defers both shared projections until
    /// after the doorbell so that SSD reads can overlap the up projection.
    fn begin_fused_decode_pdl(
        &mut self,
        on: On<'_>,
        weights: &FeedForward<PagedExperts>,
        count: usize,
        rows: &mut Rows,
        router_only: bool,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        // shared_and_router's first 48 CTAs only read the gate and BF16
        // input. inner=0 trims the grid to just those CTAs and passes empty
        // shared output slices, including the per-tile completion counters.
        let inner = if router_only { 0 } else { self.few.inner };
        let shared_sums = self.few.shared_sums.as_mut().expect("checked is_some");
        let shared_arrived = self.few.shared_arrived.as_mut().expect("checked is_some");
        let grid = (inner + 192) / 4;
        // P17E uses 16 K groups per step for up to eight rows. Both variants accumulate in ascending K.
        static SHARED_8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        macro_rules! launch {
            ($name:ident, $prepare:ident) => {{
                let prog = &kernels.streams.$name;
                prog.$name(
                    stream,
                    &*kernels.one(grid, 128, |s| prog.$prepare(s))?,
                    &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                    &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?,
                    &*stream.read(&weights.shared.w1.weight, ..)?.of()?,
                    &*stream.read(&weights.shared.w1.scale, ..)?,
                    &*stream.read(&weights.shared.w3.weight, ..)?.of()?,
                    &*stream.read(&weights.shared.w3.scale, ..)?,
                    &mut *stream.write(shared_sums, ..2 * count * inner)?,
                    &*stream.write(shared_arrived, ..inner / SCALED)?.shared()?,
                    &mut *stream.write(&mut self.pairs.shared_codes, ..count * inner)?,
                    &mut *stream.write(&mut self.pairs.shared_scales, ..count * inner / SCALED)?,
                    inner as u32,
                    &*stream.read(&rows.input, ..count * HIDDEN)?.of()?,
                    &*stream.read(&weights.gate, ..)?.of()?,
                    &mut *stream.write(&mut self.pairs.scores, ..count * EXPERTS)?,
                    count as u32,
                    (HIDDEN / SCALED) as u32,
                )?;
            }};
        }
        if tp2_beside_1152_applies(
            self.few.world_size,
            inner,
            count,
            router_only,
            tp2_beside_1152_enabled(),
        ) {
            let prog = &kernels.moe.score_and_gate_1152_early;
            prog.score_and_gate_1152_early(
                stream,
                &*kernels.one(tp2_beside_1152_grid(), 128, |s| {
                    prog.prepare_score_and_gate_1152_early(s)
                })?,
                &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?,
                &*stream.read(&weights.shared.w1.weight, ..)?.of()?,
                &*stream.read(&weights.shared.w1.scale, ..)?,
                &*stream.read(&weights.shared.w3.weight, ..)?.of()?,
                &*stream.read(&weights.shared.w3.scale, ..)?,
                &mut *stream.write(shared_sums, ..2 * count * inner)?,
                &*stream.write(shared_arrived, ..inner / SCALED)?.shared()?,
                &mut *stream.write(&mut self.pairs.shared_codes, ..count * inner)?,
                &mut *stream.write(&mut self.pairs.shared_scales, ..count * inner / SCALED)?,
                &*stream.read(&rows.input, ..count * HIDDEN)?.of()?,
                &*stream.read(&weights.gate, ..)?.of()?,
                &mut *stream.write(&mut self.pairs.scores, ..count * EXPERTS)?,
                count as u32,
            )?;
        } else if self.few.world_size == 2
            && self.few.inner == 1152
            && (1..=8).contains(&count)
            && *SHARED_8.get_or_init(|| std::env::var("DS41_TP2_SHARED_8").as_deref() == Ok("1"))
        {
            launch!(shared_and_router_8_early, prepare_shared_and_router_8_early);
        } else {
            launch!(
                shared_and_router_16_early,
                prepare_shared_and_router_16_early
            );
        }
        if !router_only {
            self.launch_shared_decode_aux(on, weights, count, rows, false)?;
        }
        self.pick_and_list_few(on, weights, count, None)
    }

    /// The event is recorded after the fused gate or, when deferred, after
    /// doorbell_ring_cold_v2. Both cases join at shared_made before combine.
    fn launch_shared_decode_aux(
        &mut self,
        on: On<'_>,
        weights: &FeedForward<PagedExperts>,
        count: usize,
        rows: &mut Rows,
        include_up: bool,
    ) -> Result<()> {
        let On {
            kernels, stream, side, ..
        } = on;
        let inner = self.few.inner;
        stream.record(&self.begins)?;
        side.aux.wait_for(&self.begins)?;
        let aux = &side.aux;
        if include_up {
            // Same shared_part and ascending 160 MMA groups as the fused
            // kernel. No PDL edge crosses streams. X is read-only on both.
            let sums = self.few.shared_sums.as_mut().expect("fused shared scratch");
            let arrived = self.few.shared_arrived.as_mut().expect("fused shared counters");
            let prog = &kernels.streams.shared_8;
            prog.shared_8(
                aux,
                &*kernels.one(inner / 4, 128, |s| prog.prepare_shared_8(s))?,
                &*aux.read(&rows.codes, ..count * HIDDEN)?.of()?,
                &*aux.read(&rows.scales, ..count * HIDDEN / SCALED)?,
                &*aux.read(&weights.shared.w1.weight, ..)?.of()?,
                &*aux.read(&weights.shared.w1.scale, ..)?,
                &*aux.read(&weights.shared.w3.weight, ..)?.of()?,
                &*aux.read(&weights.shared.w3.scale, ..)?,
                &mut *aux.write(sums, ..2 * count * inner)?,
                &*aux.write(arrived, ..inner / SCALED)?.shared()?,
                &mut *aux.write(&mut self.pairs.shared_codes, ..count * inner)?,
                &mut *aux.write(&mut self.pairs.shared_scales, ..count * inner / SCALED)?,
                count as u32,
                inner as u32,
                (HIDDEN / SCALED) as u32,
            )?;
        }
        {
            let prog = &kernels.moe.decode_16x32;
            let to = Parts::of(rows, count).shared;
            let k = (inner / SCALED) as u32;
            prog.decode_16x32(
                aux,
                &*kernels.two([HIDDEN / 32, count.div_ceil(16)], [128, 1], |s| prog.prepare_decode_16x32(s))?,
                &*aux.read(&self.pairs.shared_codes, ..count * inner)?.of()?,
                &*aux.read(&self.pairs.shared_scales, ..count * inner / SCALED)?,
                &*aux.read(&weights.shared.w2.weight, ..)?.of()?,
                &*aux.read(&weights.shared.w2.scale, ..)?,
                &mut *aux.write(&mut rows.shared, to)?.of()?,
                count as u32,
                HIDDEN as u32,
                k,
                0,
                0,
                k,
                k,
                0,
                HIDDEN as u32,
                0,
                0,
            )?;
            aux.record(&self.shared_made)?;
        }
        Ok(())
    }

    /// p21b left the normalized BF16 rows and the first 330 quads of each
    /// local packet. Score only those BF16 rows, then append the exact six
    /// IDs and shares. Reconstruct both halves before scratch can be reused
    /// by the shared expert or CSR. No BF16 peer row is valid on this path.
    fn begin_packed_sp(
        &mut self,
        on: On<'_>,
        weights: &FeedForward<PagedExperts>,
        rows: &mut Rows,
        count: usize,
        layout: packed_sp::Layout,
        bad: &Words,
    ) -> Result<()> {
        let On {
            kernels,
            stream,
            side,
            ring,
            ..
        } = on;
        self.score(on, weights, layout.rows(), rows)?;
        self.pick(
            on,
            weights,
            layout.rows(),
            None,
            Some((&mut rows.shared, layout.packet())),
        )?;
        ring.gather(stream, &mut stream.write(&mut rows.shared, layout.all())?)?;
        let words = packed_sp::QUADS;
        let program = &kernels.streams.rows;
        program.unpack_activations(
            stream,
            &*kernels.one((count * words).div_ceil(256), 256, |shape| program.prepare_unpack_activations(shape))?,
            &*stream.read(&rows.shared, layout.all())?.of()?,
            &mut *stream.write(&mut rows.codes, ..count * HIDDEN)?.of()?,
            &mut *stream.write(&mut rows.scales, ..count * HIDDEN / SCALED)?.of()?,
            &mut *stream.write(&mut self.pairs.ids, ..count * CHOSEN)?,
            &mut *stream.write(&mut self.pairs.shares, ..count * CHOSEN)?.of()?,
            &*bad.read(..)?,
            count as u32,
            words as u32,
            (count / 2) as u32,
            u32::MAX, // p21b wrote only the packet, so unpack local codes too
        )?;
        stream.record(&self.begins)?;
        side.aux.wait_for(&self.begins)?;
        let beside = On {
            stream: &side.aux,
            ..on
        };
        self.gate_shared(beside, &weights.shared, count, rows)?;
        self.end_shared(beside, &weights.shared, count, rows)?;
        side.aux.record(&self.shared_made)?;
        self.list(on, count, 0, rows)
    }

    /// Unified fast-path execution:
    /// - When `all_resident_hit` OR all-resident TP3/TP4: binds `resident_layers[layer]` directly
    ///   with **ZERO host `stream.finish()`**.
    /// - When `count <= DOORBELL_MAX_ROWS (8)` and `DoorbellProxy` is active: launches the 1-warp
    ///   `doorbell_wait_cold` GPU kernel on `stream` — **ZERO host `stream.finish()`**, **0.8 us**
    ///   on all-hit layers, sub-microsecond background `s_promo` + `MultiHopPrefetcher` + `WS_LOAN`
    ///   promotion on cold misses, **100% CUDA Graph capture compatible**!
    /// - Otherwise (prefill or `DS41_TP2_GPU_DOORBELL=0`): single-sync `Pinned<u32>` D2H copy
    ///   (ZERO `device.get_now`), `corouted-next` in-place promotion, and wide-prefill `StagingFallback`.
    pub(super) fn paged_with_fast_path(
        &mut self,
        on: On<'_>,
        experts: &PagedExperts,
        deferred_shared: Option<&FeedForward<PagedExperts>>,
        layer: usize,
        count: usize,
        rows: &mut Rows,
        all_resident_hit: bool,
        owner: Option<&mut OwnerOutput>,
    ) -> Result<(PagingTelemetry, Option<Sent>)> {
        let On { kernels, stream, ring, .. } = on;
        let device = stream.device();
        check!((1..=self.few.max_rows).contains(&count), "invalid paged row count {count}");
        check!(layer < LAYERS, "invalid layer {layer}");
        let pairs = count * CHOSEN;
        let p = &mut self.pairs;

        let (is_all_resident_mode, materialized, loan_active) = match &self.few.shared {
            Some(shared) => {
                let g = shared.lock().map_err(|_| Error::new("offload lock poisoned"))?;
                (!g.offload.mode().uses_nvme_offload(), g.offload.is_layer_materialized(layer), g.offload.is_loan_active())
            }
            None => (false, false, false),
        };
        let gpu_hit_fast_path = all_resident_hit || is_all_resident_mode;
        let short_prefill = routed_only(self.few.tp2_prefill, count);
        let use_doorbell = !gpu_hit_fast_path
            && !short_prefill
            && count <= DOORBELL_MAX_ROWS
            && materialized
            && layer < self.few.resident_layers.len()
            && self.few.proxy.is_some();
        if self.few.workspace.active() {
            check!(
                loan_active && (use_doorbell || gpu_hit_fast_path),
                "workspace loan requires resident or doorbell decode"
            );
            self.few.workspace.read(stream)?;
        }
        let use_cold_beside = use_doorbell
            && cold_beside_enabled_env()
            && self.few.inner == 1152
            && count <= 16
            && self.few.cold_state.is_some()
            && self.few.hot_indices.is_some()
            && self.few.cold_indices.is_some();
        check!(
            deferred_shared.is_none() || (use_cold_beside && (1..=8).contains(&count)),
            "deferred shared expert requires the short TP2 cold split"
        );
        let use_decode_stream = use_cold_beside && decode_stream_enabled_env() && self.few.strip_counters.is_some();
        let strip_policy = StripPolicy::get();
        let reset_strips = use_decode_stream && strip_policy.reset;

        let use_prefill_w1w3 = prefill_fast_kernels_env() && count >= 32 && self.few.inner.is_multiple_of(96);
        let use_prefill_w1w3_tma = use_prefill_w1w3
            && prefill_tma_enabled_env()
            && count >= 512
            && self.few.inner.is_multiple_of(192)
            && self.few.tma_w1.is_some()
            && self.few.tma_w3.is_some()
            && self.few.h_tma_w1.is_some()
            && self.few.h_tma_w3.is_some();
        let use_prefill_w2_1152 = prefill_fast_kernels_env() && self.few.inner == 1152 && count >= 32;

        let mut pending_upload: Option<(Option<PrefillStreamBank>, HashMap<u32, [Vec<u8>; 3]>)> = None;
        let mut direct_bank = None;
        let mut direct_seed = None;
        let mut hot_first_w1w3_done = false;
        let (use_resident_layer, telemetry) = if gpu_hit_fast_path {
            check!(
                materialized && layer < self.few.resident_layers.len(),
                "fail-closed: layer {layer} resident GPU slabs are not materialized for all-hit fast path"
            );
            (true, PagingTelemetry::from_counts(pairs as u32, 0))
        } else if use_cold_beside {
            // TRUE `COLD_BESIDE` OVERLAP: non-blocking `doorbell_ring_cold` snapshots dense
            // `hot_indices` / `cold_indices` and wakes CPU NVMe reads immediately while GPU runs
            // software-pipelined PDL hot resident experts IN PARALLEL!
            let proxy = self.few.proxy.as_ref().expect("checked is_some");
            let cold_state = self.few.cold_state.as_mut().expect("checked is_some");
            let hot_indices = self.few.hot_indices.as_mut().expect("checked is_some");
            let cold_indices = self.few.cold_indices.as_mut().expect("checked is_some");
            let program = &kernels.moe.doorbell_ring_cold;
            let w1_ref = &self.few.resident_layers[layer][0];
            let mut ready = if reset_strips {
                let counters = self.few.strip_counters.as_mut().expect("checked is_some");
                stream.write(counters, ..2 * ds41_moe::strips::MAX_GROUPS)?
            } else {
                stream.nothing_mut()?
            };
            program.doorbell_ring_cold_v2(
                stream,
                &*kernels.one(1, 32, |shape| program.prepare_doorbell_ring_cold_v2(shape))?,
                &*stream.read(&p.active, ..)?,
                &*stream.read(&p.actives, ..)?,
                &*w1_ref.read(stream)?,
                &*proxy.doorbell.read(..)?,
                &mut *stream.write(cold_state, ..16)?,
                &mut *stream.write(&mut p.next, ..4)?,
                &mut *ready,
                &mut *stream.write(hot_indices, ..)?,
                &mut *stream.write(cold_indices, ..)?,
                layer as u32,
            )?;
            (true, PagingTelemetry::from_counts(pairs as u32, 0))
        } else if use_doorbell {
            // ZERO host `stream.finish()`, ZERO `device.get_now()`, 100% CUDA Graph capturable!
            let proxy = self.few.proxy.as_ref().expect("checked is_some");
            let program = &kernels.moe.doorbell_wait_cold;
            let w1_ref = &self.few.resident_layers[layer][0];
            let control = if ring.world_size() >= 2 { ring.memory()?.control()? } else { stream.nothing()? };
            program.doorbell_wait_cold(
                stream,
                &*kernels.one(1, 32, |shape| program.prepare_doorbell_wait_cold(shape))?,
                &*stream.read(&p.active, ..)?,
                &*stream.write(&mut p.actives, ..)?.shared()?,
                &*w1_ref.read(stream)?,
                &*proxy.doorbell.read(..)?,
                layer as u32,
                &*control,
                DOORBELL_LOOKS,
            )?;
            (true, PagingTelemetry::from_counts(pairs as u32, 0))
        } else {
            check!(
                !device.recording(),
                "cannot record CUDA graph on non-doorbell host-sync paging path (count={count})"
            );
            if let Some(proxy) = &self.few.proxy {
                proxy.drain_and_check()?;
            }
            // Single stream-ordered pinned D2H read (eliminates 3 synchronous `device.get_now` default_stream stalls
            // and captures CSR `p.starts` for zero-overhead `DS41_TP2_PREFILL_SEED` token histograms).
            let max_active = pairs.min(EXPERTS);
            let (active, active_counts): (Vec<u32>, Vec<(u32, u32)>) = if let (Some(h_actives), Some(h_active)) =
                (&mut self.few.h_actives, &mut self.few.h_active)
            {
                stream.get(h_actives, 0, &p.actives, ..1)?;
                stream.get(h_active, 0, &p.active, ..max_active)?;
                if let Some(h_starts) = &mut self.few.h_starts {
                    stream.get(h_starts, 0, &p.starts, ..max_active + 1)?;
                }
                stream.finish()?;
                let n = h_actives.values(..1)?[0] as usize;
                check!((1..=max_active).contains(&n), "invalid number of active experts {n}");
                let act = h_active.values(..n)?.to_vec();
                let counts = if let Some(h_starts) = &self.few.h_starts {
                    let st = h_starts.values(..n + 1)?;
                    act.iter().enumerate().map(|(i, &e)| (e, st[i + 1].saturating_sub(st[i]))).collect()
                } else {
                    act.iter().map(|&e| (e, 1)).collect()
                };
                (act, counts)
            } else {
                stream.finish()?;
                let n = device.get_now(&p.actives, ..1)?[0] as usize;
                check!((1..=pairs).contains(&n), "invalid number of active experts {n}");
                let act = device.get_now(&p.active, ..n)?;
                let counts = act.iter().map(|&e| (e, 1)).collect();
                (act, counts)
            };
            self.few.timeline.mark(stream, layer, "csr_host");
            // The second layer-major chunk can find the NEXT layer already in flight.
            // Publish only to this job. A later chunk repairs any additional IDs from disk.
            if let Some(pf) = &mut self.few.prefill_stream
                && pf.in_flight_layer == Some(layer)
                && let Some(routes) = &pf.routes
            {
                routes.publish(&active);
                pf.apply_guess(layer)?;
            }
            if verify_experts_list_env() {
                check_list(&device.get_now(&p.ids, ..pairs)?, &active)?;
            }

            let (plan, loan_meta, agreed_base) = match &self.few.shared {
                Some(shared) => {
                    let mut g = shared.lock().map_err(|_| Error::new("offload lock poisoned"))?;
                    // Sync host_addrs from proxy before any main-thread replacement.
                    if layer < self.few.resident_layers.len() {
                        for plane in 0..3 {
                            self.few.resident_layers[layer][plane]
                                .set_host_addresses(g.host_addrs[layer][plane].clone());
                        }
                    }
                    // Changing resident slots between paired chunks invalidates the
                    // merged addresses and forces a second round of promotions.
                    // Seed-only prefill must bypass in-place planning, which records decode demand.
                    let stage = stage_misses(self.few.tp2_prefill, self.few.paired_prefill, layer, count)
                        || waves::eligible(self.few.tp2_prefill, waves::enabled(), layer, count)
                        || (self.few.tp2_prefill && g.offload.prefill_seed_only());
                    let plan = if stage && materialized {
                        // A prompt may touch hundreds of experts only once. Keep the decode
                        // directory, frequency counters and victim order completely unchanged.
                        check!(!loan_active, "prefill staging aliases a live workspace loan");
                        let mut hits = 0;
                        for &eid in &active {
                            check!((eid as usize) < EXPERTS, "invalid routed expert {eid}");
                            hits += u32::from(g.offload.is_resident(layer, eid as u16));
                        }
                        let misses = active.len() as u32 - hits;
                        let tel = PagingTelemetry::from_counts(hits, misses);
                        if misses == 0 {
                            PromotionPlan::AllResidentHit(tel)
                        } else {
                            PromotionPlan::StagingFallback(tel)
                        }
                    } else {
                        g.offload.plan_in_place_promotions(layer, &active)?
                    };
                    let lm = if g.offload.is_loan_active() && g.offload.loaned_caps()[layer] > 0 {
                        Some((g.offload.loan_offsets()[layer], g.offload.loaned_caps()[layer] as usize))
                    } else {
                        None
                    };
                    (plan, lm, g.offload.base_caps()[layer] as usize)
                }
                None => (PromotionPlan::StagingFallback(PagingTelemetry::from_counts(0, active.len() as u32)), None, 0),
            };
            let can_split = use_prefill_w1w3_tma
                && prefill_hot_first_enabled_env()
                && layer < self.few.resident_layers.len()
                && self.few.h_actives.is_some()
                && self.few.h_active.is_some()
                && self.few.h_starts.is_some()
                && self.few.pf_count.is_some()
                && self.few.h_pf_tasks.is_some()
                && self.few.h_pf_count.is_some();
            // A first-chunk miss already owns a pending seed, including when
            // chunk one is all hits. If only chunk one misses, carry the same
            // combined counts to its new staging allocation below.
            let mut paired_counts = self
                .few
                .paired_seed
                .as_mut()
                .and_then(|pair| pair.observe(layer, &active_counts));
            if let Some(pending) = &mut self.few.pending_seed
                && pending.layer == layer
                && let Some(counts) = paired_counts.take()
            {
                pending.active_counts = counts;
            }
            match plan {
                PromotionPlan::AllResidentHit(tel) => {
                    if let Some(pf) = &mut self.few.prefill_stream {
                        pf.advance_if_skipped(layer, self.few.tp2_prefill);
                    }
                    self.few.atomic_stats.hit_layers.fetch_add(1, Ordering::Relaxed);
                    self.few.atomic_stats.hot_experts.fetch_add(tel.layer_hits, Ordering::Relaxed);
                    (true, tel)
                }
                PromotionPlan::PromoteInPlace { replacements, telemetry: tel } => {
                    // Flush/invalidate any prior layer's staged cache before in-place resident mutation.
                    if self.few.pending_seed.as_ref().is_some_and(|s| s.layer == layer) {
                        self.few.pending_seed = None;
                        self.few.staged_cache = None;
                    } else if self.few.pending_seed.is_some() || self.few.staged_cache.is_some() {
                        self.few.flush_pending_seed(stream)?;
                    }
                    // The promotion planner never evicts an active resident. Queue those
                    // experts while SSD reads finish, before any resident table changes.
                    let split = if can_split && materialized && !loan_active
                        && let Some(mask) = promotion_split(
                            self.few.tp2_prefill,
                            layer,
                            self.few.prefill_stream.as_ref().and_then(|pf| pf.in_flight_layer),
                            &active,
                            replacements.iter().map(|r| r.new_eid),
                        )
                    {
                        let hot_n = self.few.launch_prefill_subset(
                            on, p, rows, experts, layer, count, &active, &active_counts, &mask, PrefillSubset::Hot,
                        )?;
                        Some((mask, hot_n))
                    } else {
                        None
                    };
                    // Consume background `DS41_PREFILL_STREAM=1` flat bank whenever active on wide
                    // prefills (`rows >= 128`, where 29/40 layers at 1K hit `PromoteInPlace`!),
                    // uploading directly from `bank` and immediately kicking layer `L+1` before GPU MoE!
                    let streamed = match &mut self.few.prefill_stream {
                        Some(pf) => pf.take_layer(layer, count < 96, false)?,
                        None => None,
                    };
                    if let Some((ready_eids, mut bank, bg_us, wait_us)) = streamed {
                        let mut stream_pos = [usize::MAX; EXPERTS];
                        for (idx, &eid) in ready_eids.iter().enumerate() {
                            if (eid as usize) < EXPERTS {
                                stream_pos[eid as usize] = idx;
                            }
                        }
                        let delta_ids: Vec<u32> = replacements
                            .iter()
                            .map(|r| r.new_eid)
                            .filter(|&eid| stream_pos[eid as usize] == usize::MAX)
                            .collect();
                        let mut nvme_us = wait_us;
                        if !delta_ids.is_empty() {
                            let t_d = Instant::now();
                            let workers = prefill_io_workers_env();
                            if self.few.prefill_delta_scratch.len() < workers {
                                self.few.prefill_delta_scratch.resize_with(workers, Vec::new);
                            }
                            let base_idx = ready_eids.len();
                            bank.ensure_experts_preserving(base_idx, base_idx + delta_ids.len())?;
                            {
                                let mut slices = bank.aligned_slices_at_mut(base_idx, delta_ids.len());
                                self.few.pool.read_uncached_many_into_planes(
                                    layer,
                                    &delta_ids,
                                    &mut slices,
                                    &mut self.few.prefill_delta_scratch,
                                    true,
                                )?;
                            }
                            for (offset, &eid) in delta_ids.iter().enumerate() {
                                stream_pos[eid as usize] = base_idx + offset;
                            }
                            bank.publish_reads();
                            nvme_us += t_d.elapsed().as_micros() as u64;
                        }
                        self.few.timeline.mark(stream, layer, "bank_gap");
                        let t_put = Instant::now();
                        check!(loan_meta.is_none(), "unexpected WS_LOAN active during PrefillStream PromoteInPlace");
                        let layer_slots = &mut self.few.resident_layers[layer];
                        let bank_vmm = bank.vmm_planes();
                        let upload_res: Result<()> = (|| {
                            for (plane, slots) in layer_slots.iter_mut().enumerate() {
                                let repl_ptrs: Vec<(usize, Option<u32>, u32, *const u8)> = replacements
                                    .iter()
                                    .map(|r| {
                                        let idx = stream_pos[r.new_eid as usize];
                                        (r.slot, r.old_eid, r.new_eid, bank.plane_slice(plane, idx).as_ptr())
                                    })
                                    .collect();
                                slots.replace_slots_from_ptr_on_stream(stream, &repl_ptrs, bank_vmm[plane])?;
                            }
                            Ok(())
                        })();
                        if let Err(err) = upload_res {
                            let _ = stream.finish();
                            return Err(err);
                        }
                        if let Err(err) = stream.record(&self.few.upload_done) {
                            let _ = stream.finish();
                            return Err(err);
                        }
                        let put_us = t_put.elapsed().as_micros() as u64;
                        self.few.timeline.mark(stream, layer, "upload");
                        pending_upload = Some((Some(bank), HashMap::new()));
                        if let Some(shared) = &self.few.shared
                            && let Ok(mut g) = shared.lock()
                        {
                            for plane in 0..3 {
                                g.host_addrs[layer][plane] =
                                    self.few.resident_layers[layer][plane].host_addresses_clone();
                            }
                            if let Err(err) = g.offload.commit_in_place_promotions(layer, &active, &replacements) {
                                // The pending bank still backs the queued upload on this path.
                                let _ = stream.finish();
                                return Err(err);
                            }
                            self.few.atomic_stats.promoted_layers.fetch_add(1, Ordering::Relaxed);
                            self.few.atomic_stats.hot_experts.fetch_add(tel.layer_hits, Ordering::Relaxed);
                            self.few.atomic_stats.cold_experts.fetch_add(tel.layer_misses, Ordering::Relaxed);
                            self.few.atomic_stats.nvme_us.fetch_add(nvme_us, Ordering::Relaxed);
                            self.few.atomic_stats.prefill_bg_nvme_us.fetch_add(bg_us, Ordering::Relaxed);
                            self.few.atomic_stats.gpu_put_us.fetch_add(put_us, Ordering::Relaxed);
                        }
                        if let Some((mask, hot_n)) = split {
                            // Only now are the promoted address tables valid. The same
                            // stream orders hot W1/W3, replacement DMA, cold W1/W3 and W2.
                            if let Err(err) = self.few.launch_prefill_subset(
                                on, p, rows, experts, layer, count, &active, &active_counts, &mask,
                                PrefillSubset::Promoted(hot_n),
                            ) {
                                let _ = stream.finish();
                                return Err(err);
                            }
                            hot_first_w1w3_done = true;
                        }
                        (true, tel)
                    } else {
                        let mut cold_weights: Vec<Option<[Vec<u8>; 3]>> = Vec::with_capacity(replacements.len());
                        let mut missing = Vec::new();
                        if let Some(shared) = &self.few.shared
                            && let Ok(mut g) = shared.lock()
                        {
                            for (idx, r) in replacements.iter().enumerate() {
                                if let Some(hit) = g.take_prefetched(layer, r.new_eid) {
                                    self.few.atomic_stats.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                                    cold_weights.push(Some(hit));
                                } else {
                                    cold_weights.push(None);
                                    missing.push((idx, r.new_eid));
                                }
                            }
                        } else {
                            for (idx, r) in replacements.iter().enumerate() {
                                cold_weights.push(None);
                                missing.push((idx, r.new_eid));
                            }
                        }
                        let t_nvme = Instant::now();
                        if !missing.is_empty() {
                            let eids: Vec<u32> = missing.iter().map(|&(_, e)| e).collect();
                            let loaded = self.few.pool.read_uncached_many(layer, &eids)?;
                            for ((idx, _), w) in missing.into_iter().zip(loaded.into_iter()) {
                                cold_weights[idx] = Some(w);
                            }
                        }
                        let nvme_us = t_nvme.elapsed().as_micros() as u64;

                        self.few.timeline.mark(stream, layer, "bank_gap");
                        let t_put = Instant::now();
                        let layer_slots = &mut self.few.resident_layers[layer];
                        if let (Some(cold_stage), Some(addr_stage)) =
                            (&mut self.few.cold_stage, &mut self.few.addr_stage)
                        {
                            // Chunk in batches of `PINNED_COLD_SLOTS` (6) so both `k <= 6` and multi-row
                            // speculative decode (`k <= 48` with `WS_LOAN=1` and `DS41_TP2_GPU_DOORBELL=0`)
                            // run via stream-ordered async DMA with ZERO `device.settle()`!
                            for chunk_start in (0..replacements.len()).step_by(PINNED_COLD_SLOTS) {
                                let chunk_end = (chunk_start + PINNED_COLD_SLOTS).min(replacements.len());
                                for plane in 0..3 {
                                    let repl_slices: Vec<(usize, Option<u32>, u32, &[u8])> = replacements
                                        [chunk_start..chunk_end]
                                        .iter()
                                        .enumerate()
                                        .map(|(local_k, r)| {
                                            (
                                                r.slot,
                                                r.old_eid,
                                                r.new_eid,
                                                cold_weights[chunk_start + local_k].as_ref().expect("loaded")[plane]
                                                    .as_slice(),
                                            )
                                        })
                                        .collect();
                                    let lt = loan_meta.map(|(start, cap)| (&mut self.few.matrices[plane], start, cap));
                                    layer_slots[plane].replace_slots_with_loan_async(
                                        stream,
                                        agreed_base,
                                        lt,
                                        &mut cold_stage[plane],
                                        &mut addr_stage[plane],
                                        &repl_slices,
                                    )?;
                                }
                            }
                        } else {
                            check!(loan_meta.is_none(), "unexpected WS_LOAN active without pinned cold_stage");
                            for (plane, slots) in layer_slots.iter_mut().enumerate() {
                                let repl_slices: Vec<(usize, Option<u32>, u32, &[u8])> = replacements
                                    .iter()
                                    .enumerate()
                                    .map(|(k, r)| {
                                        (
                                            r.slot,
                                            r.old_eid,
                                            r.new_eid,
                                            cold_weights[k].as_ref().expect("loaded")[plane].as_slice(),
                                        )
                                    })
                                    .collect();
                                slots.replace_slots(device, &repl_slices)?;
                            }
                            device.settle()?;
                        }
                        let put_us = t_put.elapsed().as_micros() as u64;

                        if let Some(shared) = &self.few.shared
                            && let Ok(mut g) = shared.lock()
                        {
                            for plane in 0..3 {
                                g.host_addrs[layer][plane] =
                                    self.few.resident_layers[layer][plane].host_addresses_clone();
                            }
                            g.offload.commit_in_place_promotions(layer, &active, &replacements)?;
                            self.few.atomic_stats.promoted_layers.fetch_add(1, Ordering::Relaxed);
                            self.few.atomic_stats.hot_experts.fetch_add(tel.layer_hits, Ordering::Relaxed);
                            self.few.atomic_stats.cold_experts.fetch_add(tel.layer_misses, Ordering::Relaxed);
                            self.few.atomic_stats.nvme_us.fetch_add(nvme_us, Ordering::Relaxed);
                            self.few.atomic_stats.gpu_put_us.fetch_add(put_us, Ordering::Relaxed);
                        }
                        (true, tel)
                    }
                }
                PromotionPlan::StagingFallback(tel) => {
                    // Wide prefill (`active.len() > cap`):
                    // 0. Same-layer staging reuse (`2×16K L0..L19` Layer-Major Prefill Chunk 1):
                    //    when `staged_cache.layer == layer`, cold experts uploaded by Chunk 0 are
                    //    ALREADY in `staging` (`0.00 ms` NVMe + `0.00 ms` DMA, skipping `take_layer`
                    //    so `PrefillStreamWorker` keeps prefetching `layer + 1` undisturbed!).
                    // 1. Hot-first overlapped resident W1+W3 TMA (`DS41_PREFILL_HOT_FIRST=1`):
                    //    launch ALL ~267 resident hot experts on GPU BEFORE `pf.take_layer` so
                    //    `PrefillUring` cold NVMe reads hide behind GPU compute!
                    // 2. Consume background `DS41_PREFILL_STREAM=1` zero-alloc `HostNumaVmm` bank
                    //    (in 2-bank mode `take_layer` immediately kicks `L+1` into `spare_bank`).
                    // 3. Upload in bank order. Paired chunks can retain additional
                    //    prefix reads without changing the exact routing or seed counts.
                    // 4. Launch COLD-only W1+W3 TMA + ONE single `down_1152` W2, and defer
                    //    `DS41_TP2_PREFILL_SEED=1` GPU-to-GPU D2D until the next layer overwrites
                    //    `staging` (or layer `LAYERS - 1`) so Chunk 1 reuses all 384 experts!
                    let cold_ids: Vec<u32> = if let Some(shared) = &self.few.shared
                        && let Ok(g) = shared.lock()
                    {
                        active.iter().copied().filter(|&e| !g.offload.is_resident(layer, e as u16)).collect()
                    } else {
                        active.clone()
                    };

                    let same_layer_reuse = layer < self.few.resident_layers.len()
                        && self.few.staged_cache.as_ref().is_some_and(|c| c.layer == layer);
                    if same_layer_reuse {
                        let (missing_cold, start_slot) = {
                            let cache = self.few.staged_cache.as_ref().expect("checked is_some");
                            let miss: Vec<u32> = cold_ids
                                .iter()
                                .copied()
                                .filter(|&eid| cache.slot_of[eid as usize] == usize::MAX)
                                .collect();
                            (miss, cache.used_slots)
                        };
                        let capacity = self.few.matrices[0].raw_device_ptrs().2;
                        check!(start_slot + missing_cold.len() <= capacity, "paired staging union exceeds capacity");
                        self.few.atomic_stats.staged_hits.fetch_add(
                            (cold_ids.len() - missing_cold.len()) as u32, Ordering::Relaxed,
                        );
                        if let Some(rank) = self.few.prefill_stream.as_ref().and_then(|pf| pf.trace_rank) {
                            eprintln!(
                                "TP2_PREFILL_REUSE rank={rank} layer={layer} staged={start_slot} hits={} delta={}",
                                cold_ids.len() - missing_cold.len(),
                                missing_cold.len(),
                            );
                        }
                        let mut nvme_us = 0u64;
                        let mut put_us = 0u64;
                        if !missing_cold.is_empty() {
                            // A paired second chunk can launch all of its ready
                            // experts while the CPU fetches the exact delta.
                            let split = if can_split && self.few.paired_prefill && !loan_active {
                                let mut mask = [false; EXPERTS];
                                for &eid in &missing_cold {
                                    mask[eid as usize] = true;
                                }
                                let ready = self.few.launch_prefill_subset(
                                    on,
                                    p,
                                    rows,
                                    experts,
                                    layer,
                                    count,
                                    &active,
                                    &active_counts,
                                    &mask,
                                    PrefillSubset::Ready,
                                )?;
                                Some((mask, ready))
                            } else {
                                None
                            };
                            if let Some((read, put)) =
                                self.few
                                    .try_paired_delta(stream, layer, start_slot, &missing_cold, split.is_some())?
                            {
                                nvme_us = read;
                                put_us = put;
                            } else {
                                let t_nvme = Instant::now();
                                let loaded = self.few.pool.read_uncached_many(layer, &missing_cold)?;
                                nvme_us = t_nvme.elapsed().as_micros() as u64;
                                let mut extra_map: HashMap<u32, [Vec<u8>; 3]> =
                                    HashMap::with_capacity(missing_cold.len());
                                for (&eid, w) in missing_cold.iter().zip(loaded.into_iter()) {
                                    extra_map.insert(eid, w);
                                }
                                self.few.timeline.mark(stream, layer, "bank_gap");
                                let t_put = Instant::now();
                                let append_res: Result<()> = (|| {
                                    for plane in 0..3 {
                                        let items = missing_cold
                                            .iter()
                                            .copied()
                                            .map(|eid| (eid, extra_map[&eid][plane].as_slice()));
                                        self.few.matrices[plane].append_cold_on_stream(stream, start_slot, items)?;
                                    }
                                    Ok(())
                                })();
                                if let Err(err) = append_res {
                                    let _ = stream.finish();
                                    return Err(err);
                                }
                                if let Err(err) = stream.record(&self.few.upload_done) {
                                    let _ = stream.finish();
                                    return Err(err);
                                }
                                put_us = t_put.elapsed().as_micros() as u64;
                                self.few.timeline.mark(stream, layer, "upload");
                                pending_upload = Some((None, extra_map));
                            }
                            if let Some((mask, ready)) = split {
                                if let Err(err) = self.few.launch_prefill_subset(
                                    on,
                                    p,
                                    rows,
                                    experts,
                                    layer,
                                    count,
                                    &active,
                                    &active_counts,
                                    &mask,
                                    PrefillSubset::Staged(ready),
                                ) {
                                    let _ = stream.finish();
                                    return Err(err);
                                }
                                hot_first_w1w3_done = true;
                            }
                            if let Some(cache) = &mut self.few.staged_cache {
                                for (off, &eid) in missing_cold.iter().enumerate() {
                                    cache.slot_of[eid as usize] = start_slot + off;
                                }
                                cache.used_slots += missing_cold.len();
                            }
                            if let Some(pending) = &mut self.few.pending_seed
                                && pending.layer == layer
                            {
                                for (off, &eid) in missing_cold.iter().enumerate() {
                                    pending.cold_staging_slot[eid as usize] = start_slot + off;
                                }
                            }
                        }
                        if let Some(shared) = &self.few.shared
                            && let Ok(mut g) = shared.lock()
                            && !(self.few.tp2_prefill && g.offload.prefill_seed_only())
                        {
                            let _ = g.plan_lookahead(layer, &active, &cold_ids);
                        }
                        self.few.atomic_stats.staging_fallback_layers.fetch_add(1, Ordering::Relaxed);
                        self.few.atomic_stats.hot_experts.fetch_add(tel.layer_hits, Ordering::Relaxed);
                        self.few
                            .atomic_stats
                            .cold_experts
                            .fetch_add(missing_cold.len() as u32, Ordering::Relaxed);
                        self.few.atomic_stats.nvme_us.fetch_add(nvme_us, Ordering::Relaxed);
                        self.few.atomic_stats.gpu_put_us.fetch_add(put_us, Ordering::Relaxed);
                        (false, tel)
                    } else if can_split
                        && !cold_ids.is_empty()
                        && self.few.prefill_stream.as_ref().is_some_and(|pf| pf.can_wave(layer))
                        && waves::eligible(self.few.tp2_prefill, waves::enabled(), layer, count)
                    {
                        self.few.prefill_waves(
                            on,
                            p,
                            rows,
                            experts,
                            layer,
                            count,
                            &active,
                            &active_counts,
                            &cold_ids,
                            paired_counts,
                            tel.layer_hits,
                        )?;
                        hot_first_w1w3_done = true;
                        (false, tel)
                    } else {
                        // Moving to a new layer: flush prior layer's deferred GPU-to-GPU D2D seed
                        // BEFORE `staging` is overwritten (zero NVMe reads, zero `stream.finish()`!).
                        self.few.flush_pending_seed(stream)?;
                        let split = if can_split && !cold_ids.is_empty() {
                            let mut mask = [false; EXPERTS];
                            for &eid in &cold_ids {
                                mask[eid as usize] = true;
                            }
                            let hot_n = self.few.launch_prefill_subset(
                                on, p, rows, experts, layer, count, &active, &active_counts, &mask, PrefillSubset::Hot,
                            )?;
                            Some((mask, hot_n))
                        } else {
                            None
                        };

                        let trace_rank = self.few.prefill_stream.as_ref().and_then(|pf| pf.trace_rank);
                        let streamed = match &mut self.few.prefill_stream {
                            Some(pf) if short_prefill => {
                                pf.read_routed(layer, &cold_ids)?;
                                pf.take_layer(layer, false, false)?
                            }
                            Some(pf) => pf.take_layer(layer, count < 96, split.is_some())?,
                            None => None,
                        };
                        let (mut nvme_us, mut bg_nvme_us, mut streamed_bank, stream_pos, fallback_batch) =
                            if let Some((ready_eids, mut bank, bg_us, wait_us)) = streamed {
                                let mut pos = [usize::MAX; EXPERTS];
                                for (idx, &eid) in ready_eids.iter().enumerate() {
                                    if (eid as usize) < EXPERTS {
                                        pos[eid as usize] = idx;
                                    }
                                }
                                let delta_ids: Vec<u32> = cold_ids
                                    .iter()
                                    .copied()
                                    .filter(|&eid| pos[eid as usize] == usize::MAX)
                                    .collect();
                                let mut extra_wait = wait_us;
                                let mut bg_us = bg_us;
                                if !delta_ids.is_empty() {
                                    // Delta repair grows and borrows all three planes.
                                    let (ssd, wait) = bank.join_w2(trace_rank)?;
                                    extra_wait += wait;
                                    bg_us += ssd;
                                    let t_d = Instant::now();
                                    let workers = prefill_io_workers_env();
                                    if self.few.prefill_delta_scratch.len() < workers {
                                        self.few.prefill_delta_scratch.resize_with(workers, Vec::new);
                                    }
                                    let base_idx = ready_eids.len();
                                    bank.ensure_experts_preserving(base_idx, base_idx + delta_ids.len())?;
                                    {
                                        let mut slices = bank.aligned_slices_at_mut(base_idx, delta_ids.len());
                                        self.few.pool.read_uncached_many_into_planes(
                                            layer,
                                            &delta_ids,
                                            &mut slices,
                                            &mut self.few.prefill_delta_scratch,
                                            true,
                                        )?;
                                    }
                                    for (offset, &eid) in delta_ids.iter().enumerate() {
                                        pos[eid as usize] = base_idx + offset;
                                    }
                                    bank.publish_reads();
                                    extra_wait += t_d.elapsed().as_micros() as u64;
                                }
                                (extra_wait, bg_us, Some(bank), pos, HashMap::new())
                            } else {
                                let t_nvme = Instant::now();
                                let loaded = self.few.pool.read_uncached_many(layer, &cold_ids)?;
                                let elapsed = t_nvme.elapsed().as_micros() as u64;
                                let mut map: HashMap<u32, [Vec<u8>; 3]> = HashMap::with_capacity(cold_ids.len());
                                for (&eid, w) in cold_ids.iter().zip(loaded.into_iter()) {
                                    map.insert(eid, w);
                                }
                                (elapsed, elapsed, None, [usize::MAX; EXPERTS], map)
                            };

                        self.few.timeline.mark(stream, layer, "bank_gap");
                        let t_put = Instant::now();
                        let mut down_wait = 0;
                        if layer < self.few.resident_layers.len() {
                            // Adjacent source and destination slots become one DMA.
                            // Preserve unused reads for a paired second chunk if the
                            // physical capacity covers every possible cold expert.
                            let upload = if streamed_bank.is_some() && self.few.tp2_prefill {
                                check!(
                                    cold_ids
                                        .iter()
                                        .all(|&id| (id as usize) < EXPERTS && stream_pos[id as usize] != usize::MAX),
                                    "missing exact expert in prefill bank"
                                );
                                if self.few.paired_prefill
                                    && layer < mover_paging::ENCODER_LAYERS
                                    && let Some(shared) = &self.few.shared
                                {
                                    let guard =
                                        shared.lock().map_err(|_| Error::new("paired prefill lock poisoned"))?;
                                    let capacity = self.few.matrices[0].raw_device_ptrs().2;
                                    staging_order(&cold_ids, &stream_pos, Some(capacity), |id| {
                                        guard.offload.is_resident(layer, id)
                                    })
                                } else {
                                    staging_order(&cold_ids, &stream_pos, None, |_| false)
                                }
                            } else {
                                cold_ids.clone()
                            };
                            if streamed_bank.is_some()
                                && let Some(rank) = self.few.prefill_stream.as_ref().and_then(|pf| pf.trace_rank)
                            {
                                let runs = |ids: &[u32]| {
                                    usize::from(!ids.is_empty())
                                        + ids
                                            .windows(2)
                                            .filter(|pair| {
                                                stream_pos[pair[0] as usize].checked_add(1)
                                                    != Some(stream_pos[pair[1] as usize])
                                            })
                                            .count()
                                };
                                eprintln!(
                                    "TP2_PREFILL_UPLOAD rank={rank} layer={layer} exact={} staged={} original_runs={} runs={}",
                                    cold_ids.len(),
                                    upload.len(),
                                    runs(&cold_ids),
                                    runs(&upload),
                                );
                            }
                            if self.few.tp2_prefill
                                && self.few.world_size == 2
                                && direct_tail::enabled(layer, count)
                                && use_prefill_w2_1152
                                && materialized && !loan_active && !device.recording()
                                && deferred_shared.is_none() && owner.is_none()
                                && (!use_prefill_w1w3_tma || split.is_some())
                                && !cold_ids.is_empty()
                                && self.few.addr_stage.is_some()
                                && streamed_bank.as_ref().is_some_and(direct_tail::can_map)
                            {
                                let bank = streamed_bank.take().unwrap();
                                direct_bank = Some(direct_tail::Lease::new(stream, bank, &upload, &stream_pos)?);
                                if let Some(rank) = trace_rank {
                                    eprintln!("TP2_PREFILL_DIRECT_TAIL rank={rank} layer={layer} experts={}", upload.len());
                                }
                            }
                            let upload_res: Result<()> = (|| {
                                if let Some(lease) = &direct_bank {
                                    return lease.bind(
                                        &mut self.few.matrices,
                                        &self.few.resident_layers[layer],
                                        self.few.addr_stage.as_mut().unwrap(),
                                    );
                                }
                                for plane in 0..3 {
                                    if plane == 2
                                        && let Some(bank) = &mut streamed_bank
                                        && bank.pending_w2.is_some()
                                    {
                                        // W1 and W3 are already queued. Their addresses and
                                        // the CSR do not depend on the detached W2 plane.
                                        let (mask, offset) =
                                            split.as_ref().ok_or_else(|| Error::new("missing prefill split"))?;
                                        self.few.timeline.mark(stream, layer, "upload");
                                        self.few.launch_prefill_subset(
                                            on,
                                            p,
                                            rows,
                                            experts,
                                            layer,
                                            count,
                                            &active,
                                            &active_counts,
                                            mask,
                                            PrefillSubset::Staged(*offset),
                                        )?;
                                        hot_first_w1w3_done = true;
                                        let (ssd, wait) = bank.join_w2(trace_rank)?;
                                        bg_nvme_us += ssd;
                                        nvme_us += wait;
                                        down_wait = wait;
                                        self.few.timeline.mark(stream, layer, "bank_gap");
                                    }
                                    let bank = streamed_bank.as_ref();
                                    self.few.matrices[plane].put_merged_with_resident_on_stream(
                                        stream,
                                        &self.few.resident_layers[layer][plane],
                                        prefill_cold_slices(bank, &fallback_batch, &stream_pos, plane, &upload),
                                        bank.is_some_and(|b| b.planes[plane].is_vmm()),
                                    )?;
                                }
                                Ok(())
                            })();
                            if let Err(err) = upload_res {
                                if let Some(lease) = direct_bank.take() {
                                    lease.finish(&mut self.few.matrices, None)?;
                                } else {
                                    let _ = stream.finish();
                                }
                                return Err(err);
                            }
                            if direct_bank.is_none() && let Err(err) = stream.record(&self.few.upload_done) {
                                let _ = stream.finish();
                                return Err(err);
                            }
                            self.few.timeline.mark(stream, layer, "upload");
                            let mut cold_staging_slot = [usize::MAX; EXPERTS];
                            if direct_bank.is_some() {
                                // Only exact routes may reference this bank. No cross-layer cache.
                                for &eid in &upload {
                                    cold_staging_slot[eid as usize] = stream_pos[eid as usize];
                                }
                            } else {
                                pending_upload = Some((streamed_bank, fallback_batch));
                                for (slot_idx, &eid) in upload.iter().enumerate() {
                                    cold_staging_slot[eid as usize] = slot_idx;
                                }
                                self.few.staged_cache = Some(StagedLayerCache {
                                    layer,
                                    slot_of: cold_staging_slot,
                                    used_slots: upload.len(),
                                });
                            }
                            if !cold_ids.is_empty() && self.few.shared.is_some() && prefill_seed_enabled_env() {
                                let mut max_seed = prefill_seed_max_env();
                                if short_prefill {
                                    max_seed = ShortSeed::get().limit(
                                        self.few.atomic_stats.rows.load(Ordering::Relaxed) as usize,
                                        count,
                                        max_seed,
                                    );
                                }
                                if max_seed > 0 {
                                    let seed = Some(PendingPrefillSeed {
                                        layer,
                                        max_seed,
                                        active_counts: paired_counts.unwrap_or_else(|| active_counts.clone()),
                                        cold_staging_slot,
                                    });
                                    if direct_bank.is_some() {
                                        direct_seed = seed;
                                    } else {
                                        self.few.pending_seed = seed;
                                    }
                                }
                            }
                            if !hot_first_w1w3_done && let Some((mask, hot_n)) = split {
                                if let Err(err) = self.few.launch_prefill_subset(
                                    on, p, rows, experts, layer, count, &active, &active_counts, &mask,
                                    PrefillSubset::Staged(hot_n),
                                ) {
                                    if let Some(lease) = direct_bank.take() {
                                        lease.finish(&mut self.few.matrices, None)?;
                                    } else {
                                        let _ = stream.finish();
                                    }
                                    return Err(err);
                                }
                                hot_first_w1w3_done = true;
                            }
                        } else {
                            for (plane, slots) in self.few.matrices.iter_mut().enumerate() {
                                slots.put(
                                    device,
                                    prefill_cold_slices(
                                        streamed_bank.as_ref(),
                                        &fallback_batch,
                                        &stream_pos,
                                        plane,
                                        &cold_ids,
                                    ),
                                )?;
                            }
                            device.settle()?;
                            if let (Some(pf), Some(bank)) = (&mut self.few.prefill_stream, streamed_bank) {
                                pf.kick_after(layer, bank);
                            }
                        }
                        let put_us = (t_put.elapsed().as_micros() as u64).saturating_sub(down_wait);

                        if let Some(shared) = &self.few.shared
                            && let Ok(mut g) = shared.lock()
                        {
                            if !short_prefill && !(self.few.tp2_prefill && g.offload.prefill_seed_only()) {
                                let _ = g.plan_lookahead(layer, &active, &cold_ids);
                            }
                        }
                        self.few.atomic_stats.staging_fallback_layers.fetch_add(1, Ordering::Relaxed);
                        self.few.atomic_stats.hot_experts.fetch_add(tel.layer_hits, Ordering::Relaxed);
                        self.few.atomic_stats.cold_experts.fetch_add(cold_ids.len() as u32, Ordering::Relaxed);
                        self.few.atomic_stats.nvme_us.fetch_add(nvme_us, Ordering::Relaxed);
                        self.few.atomic_stats.prefill_bg_nvme_us.fetch_add(bg_nvme_us, Ordering::Relaxed);
                        self.few.atomic_stats.gpu_put_us.fetch_add(put_us, Ordering::Relaxed);
                        (false, tel)
                    }
                }
            }
        };

        if let Some(weights) = deferred_shared {
            self.launch_shared_decode_aux(on, weights, count, rows, true)?;
        }
        let launch_res: Result<(PagingTelemetry, Option<Sent>)> = (|| {
            let p = &mut self.pairs;
            let inner = self.few.inner;
        let [w1, w3, w2] = if use_resident_layer {
            &self.few.resident_layers[layer]
        } else {
            &self.few.matrices
        };
        // Track reads on the secondary backing buffer: `staging` during `WS_LOAN` or `33..=48`-row
        // transient overflow decode, OR `resident_layers[layer]` during merged `StagingFallback` prefill!
        let aux_backing = if use_resident_layer && (loan_active || count > 32) {
            Some(&self.few.matrices)
        } else if !use_resident_layer && layer < self.few.resident_layers.len() {
            Some(&self.few.resident_layers[layer])
        } else {
            None
        };
        // TRUE `COLD_BESIDE` HOT/COLD OVERLAP PATH (`inner == 1152 && count <= 16 && use_doorbell`):
        // 1. Run ALL hot GPU-resident experts (`hot_indices[0..cold_state[14]]`) at 2 CTAs/SM (`96` blocks)
        //    using software-pipelined register-prefetch PDL W1+W3 (`first_*_early`) + PDL W2
        //    (`down_tiles_16_1152_masked`) IN PARALLEL with CPU NVMe cold reads.
        // 2. Wait ONLY for any remaining NVMe delta in `doorbell_wait_done` (0.3 us on all-hit).
        // 3. Run ONLY the 1..4 newly promoted cold experts (`cold_indices[0..cold_state[12]]`, instant
        //    `0.3 us` early exit on all-hit layers), chaining PDL straight into `add_experts_direct`!
        if use_cold_beside {
            let cold_state = self.few.cold_state.as_mut().expect("checked is_some");
            let hot_indices = self.few.hot_indices.as_ref().expect("checked is_some");
            let cold_indices = self.few.cold_indices.as_ref().expect("checked is_some");
            let proxy = self.few.proxy.as_ref().expect("checked is_some");
            // 2 CTAs/SM (`96` blocks on 48-SM GB10) maximizes LPDDR5X DRAM streaming (`255-260 GB/s`)!
            const DECODE_BLOCKS: usize = 2 * PROCESSORS;
            let parts = Parts::of(rows, count);

            macro_rules! launch_first_subset {
                ($indices:expr, $cnt_range:expr, $taken_range:expr) => {{
                    macro_rules! go_first {
                        ($k:ident, $prep:ident) => {{
                            let prog = &kernels.moe.$k;
                            prog.$k(
                                stream,
                                &*kernels.one(DECODE_BLOCKS, 128, |s| prog.$prep(s))?,
                                &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                                &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                                &*stream.read(&p.rows, ..pairs)?,
                                &*stream.read(&p.weights, ..pairs)?.of()?,
                                &*stream.read(&p.starts, ..)?,
                                &*stream.read(&p.active, ..)?,
                                &*w1.read_with_loan(stream, aux_backing.map(|m| &m[0]))?,
                                &*stream.places(&experts.w1.scales)?,
                                &*stream.places(&experts.w1.rows)?,
                                &*w3.read_with_loan(stream, aux_backing.map(|m| &m[1]))?,
                                &*stream.places(&experts.w3.scales)?,
                                &*stream.places(&experts.w3.rows)?,
                                &mut *stream.write(&mut p.codes, ..pairs * inner)?,
                                &mut *stream.write(&mut p.scales, ..pairs * inner / SCALED)?,
                                inner as u32,
                                &*stream.read(cold_state, $cnt_range)?,
                                &*stream.write(&mut p.next, $taken_range)?.shared()?,
                                &*stream.read($indices, ..)?,
                            )?
                        }};
                    }
                    match count {
                        1 => go_first!(first_16_short_early, prepare_first_16_short_early),
                        2..=8 => go_first!(first_8_early, prepare_first_8_early),
                        _ => go_first!(first_16_early, prepare_first_16_early),
                    }
                }};
            }

            macro_rules! launch_strips {
                ($indices:expr, $cnt_range:expr, $ctr_range:expr, $offset:expr, $kernel:ident, $prepare:ident) => {{
                    let strip_counters = self.few.strip_counters.as_mut().expect("checked is_some");
                    let prog = &kernels.moe.$kernel;
                    prog.$kernel(
                        stream,
                        &*kernels.one_sharing(DECODE_BLOCKS, 128, 44032, |s| prog.$prepare(s))?,
                        &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                        &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                        &*stream.read(&p.rows, ..pairs)?,
                        &*stream.read(&p.weights, ..pairs)?.of()?,
                        &*stream.read(&p.starts, ..)?,
                        &*stream.read(&p.active, ..)?,
                        &*stream.read($indices, ..)?,
                        &*stream.read(cold_state, $cnt_range)?,
                        &*w1.read_with_loan(stream, aux_backing.map(|m| &m[0]))?,
                        &*stream.places(&experts.w1.scales)?,
                        &*stream.places(&experts.w1.rows)?,
                        &*w3.read_with_loan(stream, aux_backing.map(|m| &m[1]))?,
                        &*stream.places(&experts.w3.scales)?,
                        &*stream.places(&experts.w3.rows)?,
                        &*w2.read_with_loan(stream, aux_backing.map(|m| &m[2]))?,
                        &*stream.places(&experts.w2.scales)?,
                        &*stream.places(&experts.w2.rows)?,
                        &mut *stream.write(&mut p.codes, ..pairs * inner)?,
                        &mut *stream.write(&mut p.scales, ..pairs * inner / SCALED)?,
                        &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                        &*stream.write(&mut p.next, $ctr_range)?.shared()?,
                        &*stream.write(strip_counters, $offset..ds41_moe::strips::COUNTER_WORDS)?.shared()?,
                    )?;
                }};
            }

            macro_rules! launch_strip_subset {
                ($indices:expr, $cnt:expr, $ctr:expr, $offset:expr) => {{
                    if reset_strips {
                        launch_strips!(
                            $indices, $cnt, $ctr, $offset,
                            split_experts_1152_precleared, prepare_split_experts_1152_precleared
                        );
                    } else {
                        launch_strips!($indices, $cnt, $ctr, 0, split_experts_1152_early, prepare_split_experts_1152_early);
                    }
                }};
            }

            crate::decode_timing::mark(kernels, stream, layer, "doorbell")?;
            // Pass 1: HOT experts (`hot_indices`) overlap 100% with DoorbellProxy NVMe + DMA!
            if use_decode_stream {
                // The GPU checks the actual hot count on every replay. Cold subsets
                // keep the original schedule and both paths use the same reset policy.
                if strip_policy.reuse_inputs(count) {
                    launch_strips!(
                        hot_indices, 14..15, 0..2, 0,
                        split_experts_1152_reuse, prepare_split_experts_1152_reuse
                    );
                } else if strip_policy.compact(count, experts.compact_strides()) {
                    launch_strips!(
                        hot_indices, 14..15, 0..2, 0,
                        split_experts_1152_stride, prepare_split_experts_1152_stride
                    );
                } else if strip_policy.unrolled {
                    launch_strips!(
                        hot_indices, 14..15, 0..2, 0,
                        split_experts_1152_unrolled, prepare_split_experts_1152_unrolled
                    );
                } else if strip_policy.staged {
                    launch_strips!(
                        hot_indices, 14..15, 0..2, 0,
                        split_experts_1152_staged, prepare_split_experts_1152_staged
                    );
                } else if strip_policy.group4 {
                    if reset_strips {
                        launch_strips!(
                            hot_indices, 14..15, 0..2, 0,
                            split_experts_1152_group4_precleared, prepare_split_experts_1152_group4_precleared
                        );
                    } else {
                        launch_strips!(
                            hot_indices, 14..15, 0..2, 0,
                            split_experts_1152_group4, prepare_split_experts_1152_group4
                        );
                    }
                } else {
                    launch_strip_subset!(hot_indices, 14..15, 0..2, 0);
                }
            } else {
                launch_first_subset!(hot_indices, 14..15, 0..1);
                let down_prog = &kernels.moe.down_tiles_16_1152_masked;
                down_prog.down_tiles_16_1152_masked(
                    stream,
                    &*kernels.one(DECODE_BLOCKS, 128, |s| down_prog.prepare_down_tiles_16_1152_masked(s))?,
                    &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                    &*stream.read(&p.scales, ..pairs * inner / SCALED)?,
                    &*stream.read(&p.starts, ..)?,
                    &*stream.read(&p.active, ..)?,
                    &*stream.read(cold_state, 14..15)?,
                    &*w2.read_with_loan(stream, aux_backing.map(|m| &m[2]))?,
                    &*stream.places(&experts.w2.scales)?,
                    &*stream.places(&experts.w2.rows)?,
                    &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                    HIDDEN as u32,
                    &*stream.write(&mut p.next, 1..2)?.shared()?,
                    &*stream.read(hot_indices, ..)?,
                )?;
            }

            crate::decode_timing::mark(kernels, stream, layer, "moe_hot")?;
            // Both waits use the GPU's current request sequence. All-hit layers
            // return immediately from both waits because cold_state[12] is zero.
            // After a fault they set it to zero, so that no expert without its weights is computed, and stop the ring.
            let wait_for_planes = |start: usize, cold_state: &mut Buffer<u32>| -> Result<()> {
                let wait_prog = &kernels.moe.doorbell_wait_done;
                let control = if ring.world_size() >= 2 { ring.memory()?.control()? } else { stream.nothing()? };
                wait_prog.doorbell_wait_done(
                    stream,
                    &*kernels.one(1, 32, |s| wait_prog.prepare_doorbell_wait_done(s))?,
                    &*proxy.doorbell.read(start..start + DOORBELL_WORDS)?,
                    &*stream.write(cold_state, ..16)?.shared()?,
                    &*control,
                    DOORBELL_LOOKS,
                )?;
                crate::decode_timing::mark(kernels, stream, layer, "cold_wait")
            };
            let early_w13 = proxy.early_w13;
            if early_w13 {
                wait_for_planes(DOORBELL_WORDS, cold_state)?;
                launch_first_subset!(cold_indices, 12..13, 2..3);
                crate::decode_timing::mark(kernels, stream, layer, "moe_cold")?;
            }
            // W2 always waits for the original full completion, including on replay.
            wait_for_planes(0, cold_state)?;
            if use_decode_stream && !early_w13 {
                launch_strip_subset!(cold_indices, 12..13, 2..4, ds41_moe::strips::MAX_GROUPS);
            } else {
                if !early_w13 {
                    launch_first_subset!(cold_indices, 12..13, 2..3);
                }
                let down_prog = &kernels.moe.down_tiles_16_1152_masked;
                down_prog.down_tiles_16_1152_masked(
                    stream,
                    &*kernels.one(DECODE_BLOCKS, 128, |s| down_prog.prepare_down_tiles_16_1152_masked(s))?,
                    &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                    &*stream.read(&p.scales, ..pairs * inner / SCALED)?,
                    &*stream.read(&p.starts, ..)?,
                    &*stream.read(&p.active, ..)?,
                    &*stream.read(cold_state, 12..13)?,
                    &*w2.read_with_loan(stream, aux_backing.map(|m| &m[2]))?,
                    &*stream.places(&experts.w2.scales)?,
                    &*stream.places(&experts.w2.rows)?,
                    &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                    HIDDEN as u32,
                    &*stream.write(&mut p.next, 3..4)?.shared()?,
                    &*stream.read(cold_indices, ..)?,
                )?;
            }

            crate::decode_timing::mark(kernels, stream, layer, "moe_cold")?;
            stream.wait_for(&self.shared_made)?;
            let program = &kernels.moe.shared;
            if moe_direct_mr_enabled_env() && ring.world_size() >= 2 && let Ok(memory) = ring.memory() {
                let way = ring.way_for(count * HIDDEN, false)?;
                program.add_experts_direct(
                    stream,
                    &*kernels.two([HIDDEN / 1024, count], [256, 1], |shape| program.prepare_add_experts_direct(shape))?,
                    &*stream.read(&rows.shared, parts.pairs)?.of()?,
                    &*stream.read(&self.places, ..pairs)?,
                    &*stream.read(&rows.shared, parts.shared)?.of()?,
                    count as u32,
                    pairs as u32,
                    &*memory.control()?,
                    &*memory.state()?,
                    &*memory.waves()?,
                    &*memory.slab()?,
                    way.op,
                    way.flags,
                )?;
                return Ok((telemetry, Some(Sent::placed(way))));
            }
            program.add_experts(
                stream,
                &*kernels.two([HIDDEN / 1024, count], [256, 1], |shape| program.prepare_add_experts(shape))?,
                &*stream.read(&rows.shared, parts.pairs)?.of()?,
                &*stream.read(&self.places, ..pairs)?,
                &*stream.read(&rows.shared, parts.shared)?.of()?,
                &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
                count as u32,
                pairs as u32,
            )?;
            return Ok((telemetry, None));
        }

        self.few.timeline.mark(stream, layer, "plan");
        if hot_first_w1w3_done {
            // Hot and staged/promoted W1+W3 launches populated the original pair
            // positions in `p.codes` and `p.scales`. Run W2 once over the full CSR.
        } else if use_prefill_w1w3_tma {
            // SM121a hardware-TMA warp-specialized prefill W1+W3 (`up_96` for `512..4096` rows,
            // `up_team` for `>= 4096` rows — 192-column tiles halve `x` HBM traffic vs `copied_128`!).
            let up = up_pipe::Plan::new(self.few.world_size, inner, count);
            let tile_desc = up.descriptor;
            let (tma_w1, tma_w3, h_tma_w1, h_tma_w3) = (
                self.few.tma_w1.as_mut().expect("checked is_some"),
                self.few.tma_w3.as_mut().expect("checked is_some"),
                self.few.h_tma_w1.as_mut().expect("checked is_some"),
                self.few.h_tma_w3.as_mut().expect("checked is_some"),
            );
            let w1_addrs = if use_resident_layer {
                self.few.resident_layers[layer][0].host_addresses()
            } else {
                self.few.matrices[0].host_addresses()
            };
            let w3_addrs = if use_resident_layer {
                self.few.resident_layers[layer][1].host_addresses()
            } else {
                self.few.matrices[1].host_addresses()
            };
            {
                let mut dst1 = h_tma_w1.rewrite(stream, ..EXPERTS)?;
                if layer < self.few.tma_cache.len() {
                    fill_tma_descs_cached(tile_desc, inner, w1_addrs, &mut self.few.tma_cache[layer][0], &mut dst1)?;
                } else {
                    for (d, &[addr, len]) in dst1.iter_mut().zip(w1_addrs.iter()) {
                        *d = if len > 0 { tile_desc.of(addr, inner, HIDDEN / 2)? } else { [0u64; 16] };
                    }
                }
            }
            stream.put(tma_w1, 0, h_tma_w1, ..EXPERTS)?;
            {
                let mut dst3 = h_tma_w3.rewrite(stream, ..EXPERTS)?;
                if layer < self.few.tma_cache.len() {
                    fill_tma_descs_cached(tile_desc, inner, w3_addrs, &mut self.few.tma_cache[layer][1], &mut dst3)?;
                } else {
                    for (d, &[addr, len]) in dst3.iter_mut().zip(w3_addrs.iter()) {
                        *d = if len > 0 { tile_desc.of(addr, inner, HIDDEN / 2)? } else { [0u64; 16] };
                    }
                }
            }
            stream.put(tma_w3, 0, h_tma_w3, ..EXPERTS)?;

            let [w1_t, w3_t, _] = if use_resident_layer {
                &self.few.resident_layers[layer]
            } else {
                &self.few.matrices
            };
            let aux_t = if use_resident_layer && (loan_active || count > 32) {
                Some(&self.few.matrices)
            } else if !use_resident_layer && layer < self.few.resident_layers.len() {
                Some(&self.few.resident_layers[layer])
            } else {
                None
            };
            // Mark both primary & aux weight slabs as read on `stream` for `Order` safety.
            let _w1_track = w1_t.read_with_loan(stream, aux_t.map(|m| &m[0]))?;
            let _w3_track = w3_t.read_with_loan(stream, aux_t.map(|m| &m[1]))?;

            let cols_192 = inner / 192;
            let group_tiles = up.group;
            let room = if up.persistent { up_pipe::ROOM } else { TASKS };
            let list = &kernels.prefill.lists;
            list.list_tiles_of_96(
                stream,
                &*kernels.one(1, 384, |s| list.prepare_list_tiles_of_96(s))?,
                &*stream.read(&p.starts, ..)?,
                &*stream.read(&p.actives, ..)?,
                &mut *stream.write(&mut p.tasks, ..2 * room)?.of()?,
                &mut *stream.write(&mut p.count, ..)?,
                &mut *stream.nothing_mut()?,
                &mut *stream.nothing_mut()?,
                &mut *stream.nothing_mut()?,
                cols_192 as u32,
                false,
                false,
                -1,
                group_tiles as u32,
                up.persistent,
            )?;
            let blocks = ((pairs.div_ceil(96 * group_tiles) + EXPERTS) * cols_192).min(room);
            if up.persistent {
                up_pipe::launch(
                    on,
                    p,
                    rows,
                    count,
                    experts,
                    [tma_w1, tma_w3],
                    0..EXPERTS,
                    [&_w1_track, &_w3_track],
                    0..2 * room,
                    None,
                )?;
                self.few.timeline.pipelined();
            } else if count >= 4096 {
                let program = &kernels.prefill.up_team;
                program.up_team(
                    stream,
                    &*kernels.one_sharing(blocks, 512, 90368, |s| program.prepare_up_team(s))?,
                    &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                    [u32::MAX; 3],
                    (HIDDEN / 16) as u32,
                    &*stream.read(&p.rows, ..pairs)?,
                    &*stream.read(&p.weights, ..pairs)?.of()?,
                    &*stream.read(&p.starts, ..)?.of()?,
                    &*stream.read(&p.active, ..)?,
                    &*stream.tiles_of_buffer(tma_w1, ..EXPERTS)?,
                    &*stream.places(&experts.w1.scales)?,
                    &*stream.places(&experts.w1.rows)?,
                    &*stream.tiles_of_buffer(tma_w3, ..EXPERTS)?,
                    &*stream.places(&experts.w3.scales)?,
                    &*stream.places(&experts.w3.rows)?,
                    false,
                    &mut *stream.write(&mut p.codes, ..pairs * inner)?.of()?,
                    &mut *stream.write(&mut p.scales, ..pairs * inner / SCALED)?,
                    inner as u32,
                    &*stream.read(&p.tasks, ..2 * TASKS)?.of()?,
                    &*stream.read(&p.count, ..)?,
                    true,
                )?;
            } else {
                let program = &kernels.prefill.up_96;
                program.up_96(
                    stream,
                    &*kernels.one_sharing(blocks, 384, 79616, |s| program.prepare_up_96(s))?,
                    &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                    [u32::MAX; 3],
                    (HIDDEN / 16) as u32,
                    &*stream.read(&p.rows, ..pairs)?,
                    &*stream.read(&p.weights, ..pairs)?.of()?,
                    &*stream.read(&p.starts, ..)?.of()?,
                    &*stream.read(&p.active, ..)?,
                    &*stream.tiles_of_buffer(tma_w1, ..EXPERTS)?,
                    &*stream.places(&experts.w1.scales)?,
                    &*stream.places(&experts.w1.rows)?,
                    &*stream.tiles_of_buffer(tma_w3, ..EXPERTS)?,
                    &*stream.places(&experts.w3.scales)?,
                    &*stream.places(&experts.w3.rows)?,
                    false,
                    &mut *stream.write(&mut p.codes, ..pairs * inner)?.of()?,
                    &mut *stream.write(&mut p.scales, ..pairs * inner / SCALED)?,
                    inner as u32,
                    &*stream.read(&p.tasks, ..2 * TASKS)?.of()?,
                    &*stream.read(&p.count, ..)?,
                )?;
            }
        } else if use_prefill_w1w3 {
            // High-throughput SM121a tiled prefill W1+W3 (`copied_64` for 32..=1024 rows,
            // `copied_128` for >1024 rows) directly against `MatrixSlots` GPU slabs!
            let tile_rows = if count <= 1024 { 64 } else { 128 };
            let most_tiles = (pairs / tile_rows + EXPERTS).min(TILES);
            let list = &kernels.prefill.lists;
            list.list_tiles_in_order(
                stream,
                &*kernels.one(1, 384, |shape| list.prepare_list_tiles_in_order(shape))?,
                &*stream.read(&p.starts, ..EXPERTS)?,
                &*stream.read(&p.starts, 1..)?,
                &*stream.read(&p.actives, ..)?,
                &mut *stream.write(&mut p.tile_expert, ..)?,
                &mut *stream.write(&mut p.tile_first, ..)?,
                &mut *stream.write(&mut p.tiles, ..)?,
                &mut *stream.write(&mut p.next, ..32)?,
                tile_rows as u32,
            )?;
            let shape = [inner / 96, most_tiles];
            let w1_q = w1.read_quads_with_loan(stream, aux_backing.map(|m| &m[0]))?;
            let w3_q = w3.read_quads_with_loan(stream, aux_backing.map(|m| &m[1]))?;
            if tile_rows == 64 {
                let program = &kernels.prefill.copied_64;
                program.copied_64(
                    stream,
                    &*kernels.two_sharing(shape, [384, 1], 40960, |s| program.prepare_copied_64(s))?,
                    &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                    &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                    &*stream.read(&p.rows, ..pairs)?.of()?,
                    &*stream.read(&p.weights, ..pairs)?.of()?,
                    &*stream.read(&p.starts, ..)?.of()?,
                    &*stream.read(&p.active, ..)?,
                    &*stream.read(&p.tile_expert, ..)?,
                    &*stream.read(&p.tile_first, ..)?.of()?,
                    &*stream.read(&p.tiles, ..)?,
                    &*w1_q,
                    &*stream.places(&experts.w1.scales)?,
                    &*stream.places(&experts.w1.rows)?,
                    &*w3_q,
                    &*stream.places(&experts.w3.scales)?,
                    &*stream.places(&experts.w3.rows)?,
                    &mut *stream.write(&mut p.codes, ..pairs * inner)?.of()?,
                    &mut *stream.write(&mut p.scales, ..pairs * inner / SCALED)?,
                    inner as u32,
                )?;
            } else {
                let program = &kernels.prefill.copied_128;
                program.copied_128(
                    stream,
                    &*kernels.two_sharing(shape, [384, 1], 57344, |s| program.prepare_copied_128(s))?,
                    &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                    &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                    &*stream.read(&p.rows, ..pairs)?.of()?,
                    &*stream.read(&p.weights, ..pairs)?.of()?,
                    &*stream.read(&p.starts, ..)?.of()?,
                    &*stream.read(&p.active, ..)?,
                    &*stream.read(&p.tile_expert, ..)?,
                    &*stream.read(&p.tile_first, ..)?.of()?,
                    &*stream.read(&p.tiles, ..)?,
                    &*w1_q,
                    &*stream.places(&experts.w1.scales)?,
                    &*stream.places(&experts.w1.rows)?,
                    &*w3_q,
                    &*stream.places(&experts.w3.scales)?,
                    &*stream.places(&experts.w3.rows)?,
                    &mut *stream.write(&mut p.codes, ..pairs * inner)?.of()?,
                    &mut *stream.write(&mut p.scales, ..pairs * inner / SCALED)?,
                    inner as u32,
                )?;
            }
        } else {
            if count >= PARTED {
                stream.fill(&mut p.next, ..2, 0)?;
            }
            let program = &kernels.moe.up_tiles_16;
            let blocks = (pairs * (inner / 32)).min(192);
            program.up_tiles_16(
                stream,
                &*kernels.one(blocks, 128, |shape| program.prepare_up_tiles_16(shape))?,
                &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
                &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
                &*stream.read(&p.rows, ..pairs)?,
                &*stream.read(&p.weights, ..pairs)?.of()?,
                &*stream.read(&p.starts, ..)?,
                &*stream.read(&p.active, ..)?,
                &*w1.read_with_loan(stream, aux_backing.map(|m| &m[0]))?,
                &*stream.places(&experts.w1.scales)?,
                &*stream.places(&experts.w1.rows)?,
                &*w3.read_with_loan(stream, aux_backing.map(|m| &m[1]))?,
                &*stream.places(&experts.w3.scales)?,
                &*stream.places(&experts.w3.rows)?,
                &mut *stream.write(&mut p.codes, ..pairs * inner)?,
                &mut *stream.write(&mut p.scales, ..pairs * inner / SCALED)?,
                inner as u32,
                &*stream.read(&p.actives, ..)?,
                &*stream.write(&mut p.next, ..1)?.shared()?,
            )?;
        }

        let parts = Parts::of(rows, count);
        self.few.timeline.mark(stream, layer, "unified_up");
        if use_prefill_w2_1152 {
            // Compiled SM121a fused prefill W2 (`CHUNKS = 2` for `inner = 1152`): folds `outside`
            // (`rows.shared[parts.shared]`) directly into slot 0 and writes final FP32 outputs into
            // `rows.output[..count * HIDDEN]`, skipping `add_experts` and 6x pair staging!
            stream.wait_for(&self.shared_made)?;
            let band_bytes = count * HIDDEN * size_of::<f32>();
            let band_range = parts.pairs.start..parts.pairs.start + band_bytes;
            let w2_q = w2.read_quads_with_loan(stream, aux_backing.map(|m| &m[2]))?;
            if count <= 512 {
                let list = &kernels.prefill.lists;
                list.list_tiles_in_order(
                    stream,
                    &*kernels.one(1, 384, |shape| list.prepare_list_tiles_in_order(shape))?,
                    &*stream.read(&p.starts, ..EXPERTS)?,
                    &*stream.read(&p.starts, 1..)?,
                    &*stream.read(&p.actives, ..)?,
                    &mut *stream.write(&mut p.tile_expert, ..)?,
                    &mut *stream.write(&mut p.tile_first, ..)?,
                    &mut *stream.write(&mut p.tiles, ..)?,
                    &mut *stream.write(&mut p.next, ..32)?,
                    32,
                )?;
                let ([outside], [band]) = stream.parts(&mut rows.shared, [parts.shared], [band_range])?;
                let program = &kernels.prefill.down_32_by_64_1152;
                program.down_32_by_64_1152(
                    stream,
                    &*kernels.one(3 * PROCESSORS, 128, |s| program.prepare_down_32_by_64_1152(s))?,
                    &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                    &*stream.read(&p.scales, ..pairs * inner / SCALED)?.of()?,
                    &*stream.read(&p.rows, ..pairs)?,
                    &*stream.read(&p.slots, ..pairs)?,
                    &*stream.read(&p.starts, ..)?,
                    &*stream.read(&p.active, ..)?,
                    &*stream.read(&p.tile_expert, ..TILES)?,
                    &*stream.read(&p.tile_first, ..TILES)?,
                    &*stream.read(&p.tiles, ..)?,
                    &*w2_q,
                    &*stream.places(&experts.w2.scales)?,
                    &*stream.places(&experts.w2.rows)?,
                    &*outside.of()?,
                    false,
                    &mut *band.of()?,
                    &*stream.write(&mut p.turns, ..count * (HIDDEN / 64))?.shared()?,
                    &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
                    &*stream.write(&mut p.next, ..1)?.shared()?,
                    HIDDEN as u32,
                    0,
                    HIDDEN as u32,
                    // `turn = u32::MAX` (-1i32) routes all `0..count` rows directly to rank 0 (`own`).
                    [count as u32, 0, 0, 0, u32::MAX],
                    &*stream.nothing()?,
                    0,
                    &mut *stream.nothing_mut()?,
                    32,
                    false,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                )?;
            } else if prefill_w2_p24a_enabled_env() {
                // Compiled SM121a 128-row double-buffered `cp.async` W2 (`down_1152`, matching
                // Knapcio `rt_prefill_moe_w2_p24a_kernel<I=1152>`) with L2-resident `group` bands
                // (`group` strictly divides `20` tiles so every `turns` counter resets to `0`!).
                let list = &kernels.prefill.lists;
                list.list_tiles_in_order(
                    stream,
                    &*kernels.one(1, 384, |s| list.prepare_list_tiles_in_order(s))?,
                    &*stream.read(&p.starts, ..EXPERTS)?,
                    &*stream.read(&p.starts, 1..)?,
                    &*stream.read(&p.actives, ..)?,
                    &mut *stream.write(&mut p.tile_expert, ..)?,
                    &mut *stream.write(&mut p.tile_first, ..)?,
                    &mut *stream.write(&mut p.tiles, ..)?,
                    &mut *stream.write(&mut p.next, ..32)?,
                    128,
                )?;
                let group: usize = if count >= 12288 {
                    1
                } else if count >= 6144 {
                    2
                } else {
                    4
                };
                let p24a_band_bytes = count * group * 256 * size_of::<f32>();
                let p24a_band_range = parts.pairs.start..parts.pairs.start + p24a_band_bytes;
                let program = &kernels.prefill.down_1152;
                let direct = owner.is_some();
                // Match long::bands::send_from_main. A TP2 band is 6 to 8 MiB per peer,
                // so it always uses explicit receive credit. Each send stores its own
                // sequence for the side stream instead of looking up the latest one.
                let overlap = direct && std::env::var("DS41_TP2_PREFILL_W2_OVERLAP").as_deref() != Ok("0");
                let events = &mut self.few.w2_events;
                if overlap && events.is_empty() {
                    *events = (0..RING_SLOTS)
                        .map(|i| {
                            Ok((
                                device.event(&format!("tp2_w2_sent[{i}]"))?,
                                device.event(&format!("tp2_w2_taken[{i}]"))?,
                            ))
                        })
                        .collect::<Result<_>>()?;
                }
                let hints = direct && std::env::var("DS41_TP2_PREFILL_W2_HINTS").as_deref() != Ok("0");
                let (launches, tiles, stride, values, split) = if let Some(out) = &owner {
                    check!(
                        group == 1 && out.destination.len() == count / 2 * HIDDEN,
                        "invalid TP2 W2 owner layout"
                    );
                    (HIDDEN / 256, 1, 256, count / 2 * 256, out.split)
                } else {
                    (
                        1,
                        HIDDEN / 256,
                        HIDDEN,
                        count * HIDDEN,
                        [count as u32, 0, 0, 0, u32::MAX],
                    )
                };
                // list_tiles_in_order zeroed all 32 counters. Each direct launch
                // finishes one band, returning the per-row turns to zero.
                for tile in 0..launches {
                    let slot = tile % RING_SLOTS;
                    // The local buffers match the ring's lifetime. Neither the
                    // producer nor the consumer can alias a still-live band.
                    let offset = if overlap { slot * values } else { 0 };
                    let own = offset..offset + values;
                    if overlap && tile >= RING_SLOTS {
                        stream.wait_for(&events[slot].1)?;
                    }
                    let (reserved, mut slab) = if direct {
                        let band = Band {
                            at: 0,
                            values,
                            empty: values,
                            empties: 0,
                            ranks: 0,
                            // Slots counts from the next send. GPU reserve maps zero to seq + 1.
                            ahead: 0,
                        };
                        ring.reserve_band(stream, band, &mut stream.write(&mut rows.output, own.clone())?)?;
                        // SAFETY: reservation 0 is signaled by the same stream.
                        // A side-stream consumer has its own saved sequence.
                        unsafe { ring.memory()?.for_a_band() }?
                    } else {
                        (stream.nothing()?, stream.nothing_mut()?)
                    };
                    let ([outside], [band]) =
                        stream.parts(&mut rows.shared, [parts.shared.clone()], [p24a_band_range.clone()])?;
                    // Leave two SMs for the concurrent receive and reduction.
                    let blocks = if overlap && tile > 0 { PROCESSORS - 2 } else { PROCESSORS };
                    program.down_1152(
                        stream,
                        &*kernels.one_sharing(blocks, 512, 65536, |s| program.prepare_down_1152(s))?,
                        &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                        &*stream.read(&p.scales, ..pairs * inner / SCALED)?.of()?,
                        &*stream.read(&p.rows, ..pairs)?,
                        &*stream.read(&p.slots, ..pairs)?,
                        &*stream.read(&p.starts, ..)?,
                        &*stream.nothing()?,
                        &*stream.read(&p.active, ..)?,
                        &*stream.read(&p.tile_expert, ..TILES)?,
                        &*stream.read(&p.tile_first, ..TILES)?,
                        &*stream.read(&p.tiles, ..)?,
                        &*w2_q,
                        &*stream.places(&experts.w2.scales)?,
                        &*stream.places(&experts.w2.rows)?,
                        &*outside.of()?,
                        count as u32,
                        false,
                        &mut *band.of()?,
                        &*stream.write(&mut p.turns, ..count * group)?.shared()?,
                        &mut *stream.write(&mut rows.output, own.clone())?.of()?,
                        false,
                        &*stream.write(&mut p.next, tile..tile + 1)?.shared()?,
                        tile as u32,
                        tiles as u32,
                        group as u32,
                        HIDDEN as u32,
                        stride as u32,
                        (tile * 256) as u32,
                        0,
                        split,
                        &*reserved,
                        0,
                        &mut *slab,
                        0,
                        0,
                        0,
                        false,
                        !hints,
                        true,
                        hints,
                        false,
                        false,
                        true,
                        &*stream.nothing()?,
                        &*stream.nothing()?,
                        &*stream.nothing()?,
                        &*stream.nothing()?,
                        0,
                        &mut *stream.nothing_mut()?,
                        &mut *stream.nothing_mut()?,
                    )?;
                    if let Some(out) = &owner {
                        let columns = Columns { row: HIDDEN, count: 256, from: tile * 256, split: 0, lag: 0 };
                        if overlap {
                            let comm = &on.side.comm;
                            let (sent, taken) = &events[slot];
                            // The first operation after the final band may be small.
                            // Ensure one intervening send after freeing its slot.
                            if tile + 1 == launches {
                                stream.wait_for(&events[(slot + 1) % RING_SLOTS].1)?;
                            }
                            ring.send_band_in(stream, values, 0, slot)?;
                            stream.record(sent)?;
                            comm.wait_for(sent)?;
                            ring.sum_band_in(
                                comm,
                                &comm.read(&rows.output, own)?,
                                &mut comm.write(&mut rows.next, out.destination.clone())?,
                                columns,
                                slot,
                            )?;
                            comm.record(taken)?;
                            if tile + 1 == launches {
                                stream.wait_for(taken)?;
                            }
                        } else {
                            ring.send_band(stream, values, 0)?;
                            ring.sum_band(
                                stream,
                                &stream.read(&rows.output, own)?,
                                values,
                                &mut stream.write(&mut rows.next, out.destination.clone())?,
                                columns,
                            )?;
                        }
                    }
                }
                if let Some(out) = owner {
                    self.few.atomic_stats.direct_w2_layers.fetch_add(1, Ordering::Relaxed);
                    out.complete = true;
                }
            } else {
                stream.fill(&mut p.next, ..1, 0)?;
                let ([outside], [band]) = stream.parts(&mut rows.shared, [parts.shared], [band_range])?;
                let program = &kernels.prefill.down_by_expert_1152;
                program.down_by_expert_1152(
                    stream,
                    &*kernels.one_sharing(PROCESSORS, 512, 96848, |s| program.prepare_down_by_expert_1152(s))?,
                    &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                    &*stream.read(&p.scales, ..pairs * inner / SCALED)?.of()?,
                    &*stream.read(&p.rows, ..pairs)?,
                    &*stream.read(&p.slots, ..pairs)?,
                    &*stream.read(&p.starts, ..)?,
                    &*stream.nothing()?,
                    &*stream.read(&p.active, ..)?,
                    0,
                    &*w2_q,
                    &*stream.places(&experts.w2.scales)?,
                    &*stream.places(&experts.w2.rows)?,
                    &*outside.of()?,
                    &mut *band.of()?,
                    &*stream.write(&mut p.turns, ..count * (HIDDEN / 256))?.shared()?,
                    &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
                    &*stream.write(&mut p.next, ..1)?.shared()?,
                    &*stream.nothing()?,
                    0,
                    [count as u32, 0, 0, 0, u32::MAX],
                    0,
                    &mut *stream.nothing_mut()?,
                    0,
                    (HIDDEN / 256) as u32,
                    HIDDEN as u32,
                    0,
                    false,
                    false,
                )?;
            }
            return Ok((telemetry, None));
        }

        let down_blocks = (pairs * (HIDDEN / 128)).min(192);
        let w2_read = w2.read_with_loan(stream, aux_backing.map(|m| &m[2]))?;
        if inner == 576 {
            let program = &kernels.moe.down_tiles_16;
            program.down_tiles_16(
                stream,
                &*kernels.one(down_blocks, 128, |shape| program.prepare_down_tiles_16(shape))?,
                &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                &*stream.read(&p.scales, ..pairs * inner / SCALED)?,
                &*stream.read(&p.starts, ..)?,
                &*stream.read(&p.active, ..)?,
                &*stream.read(&p.actives, ..)?,
                &*w2_read,
                &*stream.places(&experts.w2.scales)?,
                &*stream.places(&experts.w2.rows)?,
                &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                HIDDEN as u32,
                &*stream.write(&mut p.next, 1..2)?.shared()?,
            )?;
        } else if inner == 1152 && count <= 16 {
            let program = &kernels.moe.down_tiles_16_1152;
            program.down_tiles_16_1152(
                stream,
                &*kernels.one(down_blocks, 128, |shape| program.prepare_down_tiles_16_1152(shape))?,
                &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                &*stream.read(&p.scales, ..pairs * inner / SCALED)?,
                &*stream.read(&p.starts, ..)?,
                &*stream.read(&p.active, ..)?,
                &*stream.read(&p.actives, ..)?,
                &*w2_read,
                &*stream.places(&experts.w2.scales)?,
                &*stream.places(&experts.w2.rows)?,
                &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                HIDDEN as u32,
                &*stream.write(&mut p.next, 1..2)?.shared()?,
            )?;
        } else if count <= 16 {
            let program = &kernels.moe.down_tiles_16_chunked;
            program.down_tiles_16_chunked(
                stream,
                &*kernels.one(down_blocks, 128, |shape| program.prepare_down_tiles_16_chunked(shape))?,
                &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                &*stream.read(&p.scales, ..pairs * inner / SCALED)?,
                &*stream.read(&p.starts, ..)?,
                &*stream.read(&p.active, ..)?,
                &*stream.read(&p.actives, ..)?,
                &*w2_read,
                &*stream.places(&experts.w2.scales)?,
                &*stream.places(&experts.w2.rows)?,
                &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                inner as u32,
                HIDDEN as u32,
                &*stream.write(&mut p.next, 1..2)?.shared()?,
            )?;
        } else {
            let program = &kernels.moe.down_tiles_32_chunked;
            program.down_tiles_32_chunked(
                stream,
                &*kernels.one(down_blocks, 128, |shape| program.prepare_down_tiles_32_chunked(shape))?,
                &*stream.read(&p.codes, ..pairs * inner)?.of()?,
                &*stream.read(&p.scales, ..pairs * inner / SCALED)?,
                &*stream.read(&p.starts, ..)?,
                &*stream.read(&p.active, ..)?,
                &*stream.read(&p.actives, ..)?,
                &*w2_read,
                &*stream.places(&experts.w2.scales)?,
                &*stream.places(&experts.w2.rows)?,
                &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
                inner as u32,
                HIDDEN as u32,
                &*stream.write(&mut p.next, 1..2)?.shared()?,
            )?;
        }

        stream.wait_for(&self.shared_made)?;
        let program = &kernels.moe.shared;
        if count <= 16 && moe_direct_mr_enabled_env() && ring.world_size() >= 2 && let Ok(memory) = ring.memory() {
            let way = ring.way_for(count * HIDDEN, false)?;
            program.add_experts_direct(
                stream,
                &*kernels.two([HIDDEN / 1024, count], [256, 1], |shape| program.prepare_add_experts_direct(shape))?,
                &*stream.read(&rows.shared, parts.pairs)?.of()?,
                &*stream.read(&self.places, ..pairs)?,
                &*stream.read(&rows.shared, parts.shared)?.of()?,
                count as u32,
                pairs as u32,
                &*memory.control()?,
                &*memory.state()?,
                &*memory.waves()?,
                &*memory.slab()?,
                way.op,
                way.flags,
            )?;
            return Ok((telemetry, Some(Sent::placed(way))));
        }
            program.add_experts(
                stream,
                &*kernels.two([HIDDEN / 1024, count], [256, 1], |shape| program.prepare_add_experts(shape))?,
                &*stream.read(&rows.shared, parts.pairs)?.of()?,
                &*stream.read(&self.places, ..pairs)?,
                &*stream.read(&rows.shared, parts.shared)?.of()?,
                &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
                count as u32,
                pairs as u32,
            )?;
            Ok((telemetry, None))
        })();

        // On the final layer (`LAYERS - 1`), flush deferred post-MoE GPU-to-GPU `prefill_seed`
        // immediately after W2 on `stream`; on earlier layers `0..LAYERS - 1`, defer flushing until
        // the next distinct layer enters `StagingFallback` (so `2×16K L0..L19` Layer-Major Chunk 1
        // reuses ALL 384 experts of `layer` at `0.00 ms` NVMe & DMA!).
        self.few.timeline.mark(stream, layer, "down_and_direct");
        if let Some(lease) = direct_bank {
            // Keep only potential deferred seed sources. All device work,
            // including partial failures, must drain before bank recycling.
            let pending = if launch_res.is_ok() {
                direct_seed.as_mut().map(|seed| (&self.few.resident_layers[layer], seed))
            } else {
                None
            };
            let bank = lease.finish(&mut self.few.matrices, pending)?;
            let result = launch_res?;
            self.few.timeline.mark(stream, layer, "tail_drain");
            self.few.pending_seed = direct_seed;
            if let Some(pf) = &mut self.few.prefill_stream {
                pf.kick_after(layer, bank);
            }
            return Ok(result);
        }
        let seed_res: Result<()> = if launch_res.is_ok() && layer + 1 == LAYERS {
            self.few.flush_pending_seed(stream)
        } else {
            Ok(())
        };

        // Wait ONLY for the `upload_done` event (NOT `stream.finish()`, so layer `L` cold W1+W3 +
        // W2 + post-MoE seed keep running uninterrupted!) before handing `bank` back to
        // `PrefillStreamWorker` or dropping `fallback_batch`.
        if let Some((bank_opt, _fallback_batch)) = pending_upload {
            let t_wait = Instant::now();
            let reach_res = device.reach(&self.few.upload_done);
            let wait_us = t_wait.elapsed().as_micros() as u64;
            if !hot_first_w1w3_done {
                self.few.atomic_stats.gpu_put_us.fetch_add(wait_us, Ordering::Relaxed);
            }
            if let (Some(pf), Some(bank)) = (&mut self.few.prefill_stream, bank_opt)
                && reach_res.is_ok()
            {
                pf.kick_after(layer, bank);
            }
            if reach_res.is_err() {
                let _ = stream.finish();
            }
            reach_res?;
        }
        seed_res?;
        launch_res
    }

    /// The list kernel has cleared next[0..2]. Use the original expert numbers in all nine tables,
    /// and the original positions of the pairs for the ordered sum.
    pub(super) fn paged(
        &mut self, on: On<'_>, experts: &PagedExperts, layer: usize, count: usize, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let device = stream.device();
        check!((1..LEAST).contains(&count), "invalid paged row count {count}");
        let pairs = count * CHOSEN;
        let p = &mut self.pairs;
        stream.finish()?;
        let n = device.get_now(&p.actives, ..1)?[0] as usize;
        check!((1..=pairs).contains(&n), "invalid number of active experts {n}");
        let active = device.get_now(&p.active, ..n)?;
        check_list(&device.get_now(&p.ids, ..pairs)?, &active)?;
        let batch = self.few.pool.load(layer, &active)?;
        for (i, slots) in self.few.matrices.iter_mut().enumerate() {
            slots.put(device, active.iter().copied().zip(batch.iter().map(|w| w[i].as_slice())))?;
        }
        device.settle()?;

        let [w1, w3, w2] = &self.few.matrices;
        let program = &kernels.moe.up_tiles_16;
        let blocks = (pairs * (INNER / 32)).min(192);
        program.up_tiles_16(
            stream,
            &*kernels.one(blocks, 128, |shape| program.prepare_up_tiles_16(shape))?,
            &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
            &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
            &*stream.read(&p.rows, ..pairs)?,
            &*stream.read(&p.weights, ..pairs)?.of()?,
            &*stream.read(&p.starts, ..)?,
            &*stream.read(&p.active, ..)?,
            &*w1.read(stream)?,
            &*stream.places(&experts.w1.scales)?,
            &*stream.places(&experts.w1.rows)?,
            &*w3.read(stream)?,
            &*stream.places(&experts.w3.scales)?,
            &*stream.places(&experts.w3.rows)?,
            &mut *stream.write(&mut p.codes, ..pairs * INNER)?,
            &mut *stream.write(&mut p.scales, ..pairs * INNER / SCALED)?,
            INNER as u32,
            &*stream.read(&p.actives, ..)?,
            &*stream.write(&mut p.next, ..1)?.shared()?,
        )?;

        let parts = Parts::of(rows, count);
        let program = &kernels.moe.down_tiles_16;
        let blocks = (pairs * (HIDDEN / 128)).min(192);
        program.down_tiles_16(
            stream,
            &*kernels.one(blocks, 128, |shape| program.prepare_down_tiles_16(shape))?,
            &*stream.read(&p.codes, ..pairs * INNER)?.of()?,
            &*stream.read(&p.scales, ..pairs * INNER / SCALED)?,
            &*stream.read(&p.starts, ..)?,
            &*stream.read(&p.active, ..)?,
            &*stream.read(&p.actives, ..)?,
            &*w2.read(stream)?,
            &*stream.places(&experts.w2.scales)?,
            &*stream.places(&experts.w2.rows)?,
            &mut *stream.write(&mut rows.shared, parts.pairs.clone())?.of()?,
            HIDDEN as u32,
            &*stream.write(&mut p.next, 1..2)?.shared()?,
        )?;

        stream.wait_for(&self.shared_made)?;
        let program = &kernels.moe.shared;
        program.add_experts(
            stream,
            &*kernels.two([HIDDEN / 1024, count], [256, 1], |shape| program.prepare_add_experts(shape))?,
            &*stream.read(&rows.shared, parts.pairs)?.of()?,
            &*stream.read(&self.places, ..pairs)?,
            &*stream.read(&rows.shared, parts.shared)?.of()?,
            &mut *stream.write(&mut rows.output, ..count * HIDDEN)?.of()?,
            count as u32,
            pairs as u32,
        )?;
        Ok(())
    }
}

/// TP2 shared-expert intermediate width per rank (`2304 / 2 = 1152`).
const TP2_SHARED_INNER: usize = 1152;

fn parse_tp2_beside_1152(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

/// Enable TP2 `score_and_gate_1152_early` (32B reg-pipelined `router_shared_ldg256` port, 336 CTAs)
/// for decode steps up to 8 rows (`DS41_TP2_BESIDE_1152=1`, default OFF).
fn tp2_beside_1152_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| parse_tp2_beside_1152(std::env::var("DS41_TP2_BESIDE_1152").ok().as_deref()))
}

/// 1D block grid for `score_and_gate_1152_early`: 48 router CTAs + 144 W1 CTAs + 144 W3 CTAs = 336.
fn tp2_beside_1152_grid() -> usize {
    EXPERTS / 8 + 2 * (TP2_SHARED_INNER / 8)
}

fn tp2_beside_1152_applies(
    world_size: u8,
    inner: usize,
    count: usize,
    router_only: bool,
    enabled: bool,
) -> bool {
    enabled && !router_only && world_size == 2 && inner == TP2_SHARED_INNER && (1..=8).contains(&count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_strips_never_consume_precleared_or_grouped_counters() {
        for bits in 0..4 {
            for mode in [
                None,
                Some("0"),
                Some("1"),
                Some("unroll"),
                Some("stride"),
                Some("reuse"),
                Some("other"),
            ] {
                let policy = StripPolicy::select(bits & 1 != 0, bits & 2 != 0, mode);
                assert_eq!(policy.reset, bits & 1 != 0);
                assert_eq!(policy.group4, bits & 2 != 0);
                assert_eq!(
                    policy.staged,
                    bits == 0 && matches!(mode, Some("1" | "unroll" | "stride" | "reuse"))
                );
                assert_eq!(policy.unrolled, bits == 0 && matches!(mode, Some("unroll" | "stride" | "reuse")));
                for count in 0..=16 {
                    assert_eq!(
                        policy.reuse_inputs(count),
                        bits == 0 && mode == Some("reuse") && (1..=8).contains(&count)
                    );
                    assert!(!policy.compact(count, false));
                    assert_eq!(
                        policy.compact(count, true),
                        bits == 0 && mode == Some("stride") && (1..=8).contains(&count)
                    );
                }
            }
        }
    }

    #[test]
    fn early_w13_needs_all_up_planes_in_one_batch_and_outstanding_w2() {
        // A complete prefix needs no new CQEs for either up plane.
        assert!(w13_has_tail(&[[0, 0, 1]], 1));
        assert!(!w13_has_tail(&[[0, 0, 1]], 2));
        assert!(!w13_has_tail(&[[0, 0, 0]], 1));
        for slots in 1..=DOORBELL_DMA_CHUNK {
            for tail in 0..slots {
                let mut cqes = vec![[0, 0, 0]; slots];
                cqes[tail][2] = 1;
                assert!(w13_has_tail(&cqes, slots));
                for expert in 0..slots {
                    for plane in 0..2 {
                        cqes[expert][plane] = 1;
                        assert!(!w13_has_tail(&cqes, slots));
                        cqes[expert][plane] = 0;
                    }
                }
            }
        }
    }

    #[test]
    fn replay_counts_all_hit_experts_and_mixed_layers_once() {
        let words = [const { AtomicU32::new(0) }; DOORBELL_WORDS];
        let stats = AtomicPassPagingStats::default();
        // Counters persist across passes and may wrap independently.
        for word in [5, 6, DOORBELL_HIT_EXPERTS_WORD] {
            words[word].store(u32::MAX, Ordering::Relaxed);
        }
        stats.reset(6, 192, Some(&words));
        for n in [17, 21] {
            words[5].fetch_add(1, Ordering::Relaxed);
            words[DOORBELL_HIT_EXPERTS_WORD].fetch_add(n, Ordering::Relaxed);
        }
        words[6].fetch_add(1, Ordering::Relaxed);
        stats.hot_experts.fetch_add(16, Ordering::Relaxed);
        stats.cold_experts.fetch_add(2, Ordering::Relaxed);
        let pass = stats.snapshot(Some(&words));
        assert_eq!((pass.doorbell_layers, pass.hit_layers), (3, 2));
        assert_eq!((pass.hot_experts, pass.cold_experts), (54, 2));
        assert_eq!(stats.snapshot(Some(&words)), pass);

        stats.reset(1, 192, Some(&words));
        words[5].fetch_add(40, Ordering::Relaxed);
        words[DOORBELL_HIT_EXPERTS_WORD].fetch_add(240, Ordering::Relaxed);
        let all_hot = stats.snapshot(Some(&words));
        assert_eq!((all_hot.doorbell_layers, all_hot.hit_layers), (40, 40));
        assert_eq!((all_hot.hot_experts, all_hot.cold_experts), (240, 0));
    }

    #[test]
    fn host_only_paging_keeps_its_own_counts() {
        let stats = AtomicPassPagingStats::default();
        stats.reset(512, 0, None);
        stats.hit_layers.fetch_add(1, Ordering::Relaxed);
        stats.hot_experts.fetch_add(120, Ordering::Relaxed);
        let pass = stats.snapshot(None);
        assert_eq!((pass.doorbell_layers, pass.hit_layers, pass.hot_experts), (0, 1, 120));
    }

    #[test]
    fn only_the_union_of_the_rows_can_be_loaded() {
        let ids = [0, 1, 2, 4, 5, 383, 0, 1, 2, 3, 4, 5];
        assert!(check_list(&ids, &[0, 1, 2, 3, 4, 5, 383]).is_ok());
        for active in [
            &[][..],
            &[0, 1, 2, 4, 5, 383],
            &[0, 1, 2, 3, 4, 5, 6, 383],
            &[0, 1, 2, 3, 4, 5, 5, 383],
            &[0, 1, 2, 4, 3, 5, 383],
            &[0, 1, 2, 3, 4, 5, 382],
        ] {
            assert!(check_list(&ids, active).is_err());
        }
        for row in [[0, 1, 2, 3, 4, 384], [0, 1, 2, 2, 3, 4], [0, 2, 1, 3, 4, 5]] {
            assert!(check_list(&row, &row).is_err());
        }
    }

    #[test]
    fn replay_slot_count_matches_the_original_unequal_quick_layout() {
        let weights = cap_profile_weights_ppm(CapProfile::Routed);
        let local = |value| {
            let n = replay_slots(Some(value), Some(" AUTO "), None, 192).unwrap();
            let total = approved_replay_slots(n, 11_600).unwrap();
            compute_layer_caps_for_total_slots(total, &weights, 192).unwrap()
        };
        let (a, b) = (local("11590"), local("11527"));
        let agreed: [u32; LAYERS] = std::array::from_fn(|l| a[l].min(b[l]));
        assert_eq!(agreed, b);
        let digest = |caps: &[u32; LAYERS]| {
            caps.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &c| (h ^ u64::from(c)).wrapping_mul(0x100_0000_01b3))
        };
        assert_eq!(digest(&agreed), 0xb8fd_dd15_c72d_ed6c);
        assert_eq!(digest(&local("11587")), 0xc491_c9ec_110f_3b78);
        assert_eq!(approved_replay_slots(None, 11_587).unwrap(), 11_587);
        assert!(approved_replay_slots(Some(11_527), 11_526).is_err());
        for bad in ["0", "-1", "7679", "15361", "11.5k"] {
            assert!(replay_slots(Some(bad), None, None, 192).is_err());
        }
        assert!(replay_slots(Some("11527"), Some("267"), None, 192).is_err());
        assert!(replay_slots(Some("11527"), None, Some("267"), 192).is_err());
    }

    #[test]
    fn meminfo_parser_and_auto_routed_budget_target_gb10_parity() {
        let sample = "MemTotal:       128000000 kB\nMemFree:         90000000 kB\nMemAvailable:   102912000 kB\n";
        assert_eq!(parse_mem_available_mib(sample), Some(100_500));

        // Reserve 300 MiB of Engram rows plus 350 MiB of slack before assigning slots.
        let (caps, profile) =
            solve_caps_from_budget(2, Some(100_500), 4096, 0, None, None, None, None).unwrap();
        assert_eq!(profile, CapProfile::Routed);
        let total: u32 = caps.iter().sum();
        assert!((11_250..=11_550).contains(&total), "expected ~11,300 base slots, got total={total}");
        assert!(caps.iter().all(|&c| (192..=384).contains(&c)));
        assert!(caps[0] >= 360, "L0 hot layer should get high routed allocation, got {}", caps[0]);
        assert!(caps[0] > caps[9], "routed profile weights L0 above L9");

        // Wide 16K prefill budget retains full 3072 MiB OS floor + 192 staging + 2508 MiB runtime.
        let (caps16k, _) =
            solve_caps_from_budget(2, Some(100_500), 16384, 0, None, None, None, None).unwrap();
        let total16k: u32 = caps16k.iter().sum();
        assert!((11_000..=11_300).contains(&total16k), "expected ~11,100 base slots @16K, got {total16k}");
        assert_eq!(staging_slots_for(WorldSize::Two, 4096, 192), 192);
        assert_eq!(staging_slots_for(WorldSize::Two, 16384, 192), 192);
        assert_eq!(staging_slots_for(WorldSize::Four, 16384, 384), 1);
        // The rank with the larger minimum originally allocated fewer staging
        // slots. Recompute from the agreed minimum before lending any of them.
        assert_eq!(staging_slots_for(WorldSize::Two, 8192, 239), 145);
        assert_eq!(staging_slots_for(WorldSize::Two, 8192, 238), 146);
        for local in 192..=384 {
            for peer in 192..=local {
                for rows in [1, 9, 48, 512, 8192, 16384] {
                    let before = staging_slots_for(WorldSize::Two, rows, local);
                    let after = staging_slots_for(WorldSize::Two, rows, local.min(peer));
                    assert!(after >= before && after - before <= (local - peer) as usize);
                    assert!(after >= (rows * CHOSEN).min(EXPERTS - peer as usize));
                }
            }
        }

        // Row-scaled runtime reserve grows cleanly with max_rows (4K < 8K < 16K).
        assert_eq!(runtime_reserve_mib_for(WorldSize::One, 4096, None, None), 620);
        assert_eq!(runtime_reserve_mib_for(WorldSize::Two, 4096, None, None), 1128);
        assert_eq!(runtime_reserve_mib_for(WorldSize::Two, 8192, None, None), 1588);
        assert_eq!(runtime_reserve_mib_for(WorldSize::Two, 16384, None, None), 2508);
        assert_eq!(runtime_reserve_mib_for(WorldSize::Two, 4096, None, Some(142)), 970);
        assert_eq!(runtime_reserve_mib_for(WorldSize::Two, 4096, None, Some(384)), 1212);
        assert_eq!(runtime_reserve_mib_for(WorldSize::Two, 4096, Some("2048"), Some(384)), 2048);

        assert_eq!(runtime_reserve_mib_for(WorldSize::Two, 4096, None, Some(0)), 478);
        // At 8.4375 MiB per TP2 expert the margin trades 41 or 42 slots for the cache.
        let slot_bytes = 3 * (HIDDEN * 1152 / 2) as u64;
        let old_floor = DECODE_OS_FLOOR_MIB + mib_ceil(192 * slot_bytes) + 778;
        let before = approve_moe_budget(WorldSize::Two, 100_500, true, slot_bytes, old_floor, 0, MAX_TOTAL_SLOTS);
        assert!((41..=42).contains(&(before.approved_total_slots - total)));

        // Explicit DS41_TP2_AVG_CAP=267 -> exact 10,680 slots with deterministic routed profile.
        let (avg_caps, _) =
            solve_caps_from_budget(2, Some(100_500), 4096, 0, Some("auto"), Some("267"), Some("routed"), None).unwrap();
        assert_eq!(avg_caps.iter().sum::<u32>(), 267 * LAYERS as u32);
        assert!(avg_caps.iter().all(|&c| (192..=384).contains(&c)));

        // Explicit numeric DS41_TP2_RESIDENT_CAP=192 -> uniform [192; 40].
        let (fixed_caps, _) =
            solve_caps_from_budget(2, Some(100_500), 4096, 0, Some("192"), None, None, None).unwrap();
        assert_eq!(fixed_caps, [192; LAYERS]);

        // Fail-closed OOM rejection when MemAvailable cannot satisfy 40*192 + floor.
        assert!(solve_caps_from_budget(2, Some(20_000), 4096, 0, None, None, None, None).is_err());

        // TP3/TP4 always all-resident (384/layer).
        let (tp4_caps, _) = solve_caps_from_budget(4, Some(50_000), 4096, 0, None, None, None, None).unwrap();
        assert_eq!(tp4_caps, [EXPERTS as u32; LAYERS]);
    }

    #[test]
    fn interleaved_promotions_cover_each_csr_tile_once() {
        let active = [1, 3, 6, 47, 63, 69, 127, 256, 383];
        let counts = [1, 95, 96, 97, 191, 192, 287, 288, 289];
        let histogram: Vec<_> = active.into_iter().zip(counts).collect();
        let mask = promotion_split(true, 9, Some(9), &active, [256, 1, 63, 6].into_iter()).unwrap();
        for group in [1, 3] {
            let mut covered = vec![[0; 6]; counts.iter().sum::<u32>() as usize];
            for cold in [false, true] {
                let mut tasks = Vec::new();
                build_up_tasks_for_subset(
                    &active, &histogram, |e| mask[e as usize] == cold, 6, group, TASKS, &mut tasks,
                );
                for task in tasks.chunks_exact(2) {
                    let nth = (task[1] & 0xffff) as usize;
                    assert_eq!(mask[active[nth] as usize], cold);
                    let col = (task[1] >> 16) as usize;
                    let base = counts[..nth].iter().sum::<u32>() as usize;
                    let first = (task[0] & !31) as usize;
                    let tiles = (task[0] & 31) as usize + 1;
                    assert!(tiles <= group);
                    let end = (first + 96 * tiles).min(counts[nth] as usize);
                    for row in &mut covered[base + first..base + end] {
                        row[col] += 1;
                    }
                }
            }
            assert!(covered.iter().all(|row| row == &[1; 6]));
        }
    }

    #[test]
    fn paired_ready_and_delta_preserve_every_full_width_csr_tile() {
        // A sparse first pass stages some bank-only experts too. The next pass
        // uses a different, interleaved CSR order and needs an exact suffix.
        let resident = |e: u16| e % 3 != 0;
        let mut positions = [usize::MAX; EXPERTS];
        let mut first = Vec::new();
        for eid in (0..EXPERTS).step_by(3) {
            if eid % 5 != 0 {
                positions[eid] = EXPERTS - 1 - eid;
                if eid % 7 != 0 {
                    first.push(eid as u32);
                }
            }
        }
        let staged = staging_order(&first, &positions, Some(EXPERTS / 3), resident);
        assert!(staged.len() > first.len());
        let missing = |eid: u32| !resident(eid as u16) && !staged.contains(&eid);
        let active: Vec<_> = (0..EXPERTS).map(|i| ((i * 137) % EXPERTS) as u32).collect();
        for rows in [8192, 12_288, 16_384] {
            let mut histogram: Vec<_> = active.iter().map(|&e| (e, 0u32)).collect();
            for row in 0..rows {
                for k in 0..CHOSEN {
                    // Three popular experts and three changing experts per row.
                    let nth = if k < 3 { k } else { 3 + (row * 3 + k) % (EXPERTS - 3) };
                    histogram[nth].1 += 1;
                }
            }
            let mut tasks = Vec::new();
            let ready = build_up_tasks_for_subset(&active, &histogram, |e| !missing(e), 6, 3, TASKS, &mut tasks);
            let delta = build_up_tasks_for_subset(&active, &histogram, missing, 6, 3, TASKS, &mut tasks);
            let expected = histogram
                .iter()
                .map(|&(_, n)| n.div_ceil(288) as usize * 6)
                .sum::<usize>();
            assert!(ready > 0 && delta > 0);
            assert_eq!(ready + delta, expected);
            let mut covered: Vec<_> = histogram.iter().map(|&(_, n)| vec![0u8; n as usize]).collect();
            for (i, t) in tasks.chunks_exact(2).enumerate() {
                let nth = (t[1] & 0xffff) as usize;
                assert_eq!(missing(active[nth]), i >= ready);
                let bit = 1 << (t[1] >> 16);
                let first = (t[0] & !31) as usize;
                let end = (first + 96 * (1 + (t[0] & 31) as usize)).min(covered[nth].len());
                for mask in &mut covered[nth][first..end] {
                    assert_eq!(*mask & bit, 0);
                    *mask |= bit;
                }
            }
            assert!(covered.iter().flatten().all(|&mask| mask == 0b11_1111));
        }
    }

    #[test]
    fn hot_cold_up_tasks_partition_matches_list_tiles_of_96() {
        let active: Vec<u32> = (0..EXPERTS as u32).collect();
        // Mix of small (<96), medium (97..288), and wide (>288) expert row counts.
        let active_counts: Vec<(u32, u32)> =
            active.iter().map(|&e| (e, 1 + ((e * 137) % 520))).collect();
        let is_cold = |eid: u32| eid >= 267;

        for (cols_192, group) in [(6usize, 3usize), (6, 1), (12, 3)] {
            let mut all = Vec::new();
            let all_n = build_up_tasks_for_subset(&active, &active_counts, |_| true, cols_192, group, TASKS, &mut all);
            let mut hot = Vec::new();
            let hot_n =
                build_up_tasks_for_subset(&active, &active_counts, |e| !is_cold(e), cols_192, group, TASKS, &mut hot);
            let mut cold = Vec::new();
            let cold_n = build_up_tasks_for_subset(
                &active,
                &active_counts,
                is_cold,
                cols_192,
                group,
                TASKS - hot_n,
                &mut cold,
            );
            assert_eq!(hot_n + cold_n, all_n);
            assert_eq!(hot.len(), 2 * hot_n);
            assert_eq!(cold.len(), 2 * cold_n);
            // Hot (`0..267`) followed by cold (`267..384`) matches the exact unified task sequence 1:1.
            let mut combined = hot;
            combined.extend_from_slice(&cold);
            assert_eq!(combined, all);
            // Every task encodes valid `first` (multiple of 96*group), `more < group`, and `column < cols_192`.
            let step = (96 * group) as u32;
            for pair in combined.chunks_exact(2) {
                let (task, what) = (pair[0], pair[1]);
                let more = task & 0x1F;
                let first = task & !0x1F;
                let nth = (what & 0xFFFF) as usize;
                let col = (what >> 16) as usize;
                assert!(more < group as u32);
                assert_eq!(first % step, 0);
                assert!(col < cols_192);
                assert!(first < active_counts[nth].1);
            }
        }
    }

    #[test]
    fn tp2_beside_1152_flag_guard_and_grid_math() {
        assert!(!parse_tp2_beside_1152(None));
        assert!(!parse_tp2_beside_1152(Some("")));
        assert!(!parse_tp2_beside_1152(Some("0")));
        assert!(!parse_tp2_beside_1152(Some("true")));
        assert!(parse_tp2_beside_1152(Some("1")));
        assert!(parse_tp2_beside_1152(Some(" 1 ")));

        assert_eq!(tp2_beside_1152_grid(), 336);
        assert_eq!(tp2_beside_1152_grid(), (TP2_SHARED_INNER + 192) / 4);

        // Eligible: TP2, inner=1152, 1..=8 rows, non-router-only, enabled.
        for count in 1..=8 {
            assert!(tp2_beside_1152_applies(2, 1152, count, false, true));
        }
        // Ineligible: disabled, router_only, TP4 (world_size=4 / inner=576), count=0 or >8.
        assert!(!tp2_beside_1152_applies(2, 1152, 6, false, false));
        assert!(!tp2_beside_1152_applies(2, 1152, 6, true, true));
        assert!(!tp2_beside_1152_applies(2, 0, 6, true, true));
        assert!(!tp2_beside_1152_applies(4, 576, 6, false, true));
        assert!(!tp2_beside_1152_applies(2, 576, 6, false, true));
        assert!(!tp2_beside_1152_applies(2, 1152, 0, false, true));
        assert!(!tp2_beside_1152_applies(2, 1152, 9, false, true));
    }
}
