//! Which CPU a thread runs on: `pin_proxy_thread` and `ds41_gb10_affinity.hpp`.

use crate::check;
use crate::error::Result;

/// The CPU that posts for the GPU, if the engine's own thread sits on `step`: `default_proxy_cpu`.
pub fn for_ring(step: usize) -> usize {
    if step == 6 { 5 } else { 6 }
}

/// Fast CPUs for the three helpers: none that the engine's thread, the ring's or the two that read ahead have.
pub fn for_helpers(step: usize, ring: usize) -> Option<[usize; 3]> {
    let taken = [7, 8, step, ring];
    let mut free = [5, 6, 7, 8, 9, 15, 16, 17, 18, 19].into_iter().filter(|cpu| !taken.contains(cpu) && may_use(*cpu));
    Some([free.next()?, free.next()?, free.next()?])
}

#[cfg(target_os = "linux")]
fn may_use(cpu: usize) -> bool {
    // SAFETY: the set is plain bits, the call writes no more than its size, and the CPU's number is below that of its
    // bits.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) == 0
            && cpu < libc::CPU_SETSIZE as usize
            && libc::CPU_ISSET(cpu, &set)
    }
}

#[cfg(not(target_os = "linux"))]
fn may_use(_cpu: usize) -> bool {
    false
}

/// Keeps this thread on one CPU.
#[cfg(target_os = "linux")]
pub fn stay_on(cpu: usize) -> Result<()> {
    check!(cpu < libc::CPU_SETSIZE as usize, "there is no CPU {cpu}");
    // SAFETY: the set is plain bits, and the CPU's number is below that of its bits.
    let failed = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set)
    };
    check!(failed == 0, "can't stay on CPU {cpu}: {}", std::io::Error::last_os_error());
    Ok(())
}

/// Keeps this thread on one CPU (unsupported on non-Linux hosts; returns an error so callers fall back cleanly).
#[cfg(not(target_os = "linux"))]
pub fn stay_on(cpu: usize) -> Result<()> {
    check!(false, "CPU affinity pinning to CPU {cpu} is only supported on Linux");
    Ok(())
}

/// Lets this thread go before all ordinary ones, if the system allows it.
#[cfg(target_os = "linux")]
pub fn go_first() {
    // SAFETY: the struct lives until the call returns.
    unsafe {
        let mut wish: libc::sched_param = std::mem::zeroed();
        wish.sched_priority = 50;
        libc::pthread_setschedparam(libc::pthread_self(), libc::SCHED_FIFO, &wish);
    }
}

/// Lets this thread go before all ordinary ones (no-op on non-Linux hosts).
#[cfg(not(target_os = "linux"))]
pub fn go_first() {}

/// Lets the other thread of a core run while this one looks again: `ring_cpu_pause`.
pub fn pause() {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a hint touches no memory and no register.
    unsafe {
        std::arch::asm!("yield", options(nomem, nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::hint::spin_loop();
}
