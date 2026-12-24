//! The memory that the ring's kernels, the CPU and the network cards all use, and the GPU's own state of the ring:
//! `allocate_ring_slab` and `sync_dev_state` of `gpu_direct_ring.cpp`.
//!
//! The C++ takes another kind of memory if it can't have this one, or goes on without a ring, and says so only in its
//! log. The mover stops.

use crate::check;
use crate::device::Device;
use crate::error::{During, Result};
use crate::memory::Open;
use cuda_core::IntoResult;
use cuda_core::sys::{self, CUdeviceptr};
use ds41_ring::state::{SLOTS, State};
use mover_common::memory::Memory;
use mover_ring::layout::{PEERS, SLAB, incoming, outgoing, sums};
use mover_ring::rounds::{AREA, BOTH_RAILS};
use mover_ring::slab::Slab;
use std::mem::offset_of;
use std::sync::Arc;

/// Memory of the host that the GPU uses at the same address. It stays until the process ends: nobody knows when the
/// last kernel or card is done with it after an error.
struct Shared {
    start: *mut u8,
}

// SAFETY: this is only an address. Who may touch the bytes and when is up to `mover_ring::slab`.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

// SAFETY: `new` mapped that many bytes there, and nothing unmaps them.
unsafe impl Memory for Shared {
    fn start(&self) -> *mut u8 {
        self.start
    }

    fn len(&self) -> usize {
        SLAB
    }
}

fn place(kind: sys::CUmemLocationType, id: i32) -> sys::CUmemLocation {
    // SAFETY: it is plain numbers, and zeros are fine for them.
    let mut place: sys::CUmemLocation = unsafe { std::mem::zeroed() };
    place.type_ = kind;
    sys::set_mem_location_id(&mut place, id);
    place
}

impl Shared {
    /// `SLAB` bytes: `allocate_raw`, its first way.
    fn new(device: &Device) -> Result<Self> {
        device.context().bind_to_thread()?;
        let gpu = device.context().cu_device();
        let mut node = 0;
        // SAFETY: the call writes one number.
        unsafe {
            sys::cuDeviceGetAttribute(&mut node, sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, gpu)
        }
        .result()
        .during("ask for the memory next to the GPU")?;
        let host = sys::CUmemLocationType_enum_CU_MEM_LOCATION_TYPE_HOST_NUMA;
        // A computer without such nodes says -1, and then all its memory is in the first.
        let node = place(host, node.max(0));
        // SAFETY: it is plain numbers and an address, and zeros are fine for all of them.
        let mut wish: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        wish.type_ = sys::CUmemAllocationType_enum_CU_MEM_ALLOCATION_TYPE_PINNED;
        wish.location = node;
        let mut granule = 0;
        let least = sys::CUmemAllocationGranularity_flags_enum_CU_MEM_ALLOC_GRANULARITY_MINIMUM;
        // SAFETY: the call reads `wish` and writes one number.
        unsafe { sys::cuMemGetAllocationGranularity(&mut granule, &wish, least) }
            .result()
            .during("ask how the ring's memory can be mapped")?;
        check!(granule > 0 && granule.is_multiple_of(4096), "the ring's memory can't be mapped in pages");
        let bytes = SLAB.next_multiple_of(granule);
        let (mut handle, mut start): (_, CUdeviceptr) = (0, 0);
        // SAFETY: the call reads `wish` and writes a number.
        unsafe { sys::cuMemCreate(&mut handle, bytes, &wish, 0) }
            .result()
            .during(format_args!("get {bytes} bytes for the ring"))?;
        // SAFETY: the call writes an address.
        unsafe { sys::cuMemAddressReserve(&mut start, bytes, granule, 0, 0) }
            .result()
            .during("reserve addresses for the ring")?;
        // SAFETY: the memory and the addresses are new, and both have so many bytes.
        unsafe { sys::cuMemMap(start, bytes, 0, handle, 0) }.result().during("map the ring's memory")?;
        let flags = sys::CUmemAccess_flags_enum_CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        let gpu = place(sys::CUmemLocationType_enum_CU_MEM_LOCATION_TYPE_DEVICE, gpu);
        let show = |host| {
            let all = [host, gpu].map(|location| sys::CUmemAccessDesc { location, flags });
            // SAFETY: the bytes are mapped, and the call reads two descriptions.
            unsafe { sys::cuMemSetAccess(start, bytes, all.as_ptr(), all.len()) }.result()
        };
        // Some drivers know the host here by its nodes, and some as one place. It means the same.
        show(node)
            .or_else(|_| show(place(sys::CUmemLocationType_enum_CU_MEM_LOCATION_TYPE_HOST, 0)))
            .during("show the ring's memory to the CPU and the GPU")?;
        Ok(Self { start: start as *mut u8 })
    }
}

/// Makes the slab of a rank. Kernels get to it by the second of the two.
pub fn slab(device: &Device, rank: u32) -> Result<(Arc<Slab>, Open)> {
    let shared = Shared::new(device)?;
    let start = shared.start as CUdeviceptr;
    let slab = Slab::new(Box::new(shared), start, rank)?;
    // SAFETY: nothing unmaps these bytes. The CPU uses them by atomics, or at times when the flags in the slab say that
    // no kernel does, as `mover_ring::slab` has it.
    let open = unsafe { Open::at(device, "ring_control", start, SLAB) }?;
    Ok((Arc::new(slab), open))
}

/// The first state of a ring whose slab is there: `sync_dev_state`.
pub fn state(device: &Device, slab: &Slab, rank: u32) -> Result<Open> {
    let mut words = [0u32; size_of::<State>() / 4];
    let mut put = |at: usize, value: u64, wide: bool| {
        words[at / 4] = value as u32;
        if wide {
            words[at / 4 + 1] = (value >> 32) as u32;
        }
    };
    put(offset_of!(State, rank), u64::from(rank), false);
    put(offset_of!(State, balance_from), BOTH_RAILS, true);
    put(offset_of!(State, receive_bytes), AREA, true);
    // The first kernel copies these from the control block then.
    put(offset_of!(State, direct), u64::from(u32::MAX), false);
    put(offset_of!(State, balance), 1, false);
    let at = |offset: usize| slab.start() as u64 + offset as u64;
    for slot in 0..SLOTS {
        put(offset_of!(State, send) + 8 * slot, at(outgoing(slot)), true);
        put(offset_of!(State, aux) + 8 * slot, at(sums(slot)), true);
        for area in 0..PEERS {
            put(offset_of!(State, receive) + 8 * (PEERS * slot + area), at(incoming(slot, area)), true);
        }
    }
    let mut state = device.zeros::<u32>("ring_state", words.len())?;
    device.put_now(&mut state, 0, &words)?;
    device.settle()?;
    state.open()
}

/// Waits for all that the GPU was given, on every stream.
pub fn finish_all(device: &Device) -> Result<()> {
    device.context().bind_to_thread()?;
    // SAFETY: the context is current.
    unsafe { sys::cuCtxSynchronize() }.result().during("finish what the GPU has to do")
}
