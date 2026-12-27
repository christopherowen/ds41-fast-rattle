//! The kernel that finds out which pages of 2 MiB the memory reads fast together: ds41-fast's
//! include/ds41_page_sort.cuh, at v0.20.2.

use crate::Quad;
use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32, DeviceAtomicU64};
use cuda_device::{cuda_module, debug, kernel, launch_bounds, launch_contract, warp};

/// Elements in a page of 2 MiB, and in one of its 1,024 rows, which a warp reads at once.
const PAGE: usize = 1 << 17;
const ROW: usize = 128;
/// `ReadShape::mul`: the order of the rows in a page. This one shows the kinds best.
const STEP: u32 = 511;
/// What a warp may see in the end by chance alone.
const RARE: u32 = 0x9E37_79B9;

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `read_tests_kernel` (:40): reads `tests` sets of `per_set` pages of `memory` whole, one set after the other, and
    /// measures how long each takes. `pages` has the numbers of the pages, set by set. `per_set` is a power of two.
    ///
    /// The warps take the rows from the counter `next`, first those of the first set. So there is no gap between two
    /// sets, and the pages of a set are read at the same time. The first warp to get a row of a later set adds the
    /// cycles since its start to `clocks[t]` for each set `t` that it leaves behind it: `clocks[t]` is where set `t`
    /// begins, summed over all warps. `sink` only keeps the compiler from leaving the reads out.
    ///
    /// A page that `memory` lacks counts as read. The mover asks for none.
    #[kernel(launch_context = launch)]
    #[launch_bounds(128)]
    // Any grid: the warps take rows until there are none.
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        per_set <= 128, tests <= 8192, pages.len() >= tests * per_set, next.len() >= 1, clocks.len() > tests,
        sink.len() >= 32,
    ))]
    pub fn read_sets(
        memory: &[Quad], pages: &[u32], next: &[DeviceAtomicU32], clocks: &[DeviceAtomicU64], sink: &[DeviceAtomicU32],
        tests: u32, per_set: u32,
    ) {
        let _ = launch;
        let start = debug::clock64();
        let lane = warp::lane_id();
        let log_pages = per_set.trailing_zeros();
        let log_rows = log_pages + 10;
        let all = tests << log_rows;
        let mut behind = 0u32;
        let mut seen = 0u32;
        // The next row for this warp. Its first lane also notes the sets that all rows are taken of.
        macro_rules! take {
            () => {{
                let mine = if lane == 0 { next[0].fetch_add(1, Relaxed) } else { 0 };
                let row = warp::shuffle(mine, 0);
                if lane == 0 {
                    let set = if row < all { row >> log_rows } else { tests };
                    if set > behind {
                        let cycles = debug::clock64().wrapping_sub(start);
                        while behind < set {
                            behind += 1;
                            clocks[behind as usize].fetch_add(cycles, Relaxed);
                        }
                    }
                }
                row
            }};
        }
        let mut row = take!();
        while row < all {
            let inside = row & ((1 << log_rows) - 1);
            let which = inside & ((1 << log_pages) - 1);
            let page = pages[((row >> log_rows << log_pages) + which) as usize] as usize;
            let at = page * PAGE + ((inside >> log_pages).wrapping_mul(STEP) & 1023) as usize * ROW + lane as usize;
            let there = at + 96 < memory.len();
            let its = if there {
                [memory[at], memory[at + 32], memory[at + 64], memory[at + 96]]
            } else {
                [Quad(0, 0, 0, 0); 4]
            };
            // The next number is on its way while the rows are.
            row = take!();
            seen ^= mixed(its[0]) ^ mixed(its[1]) ^ mixed(its[2]) ^ mixed(its[3]);
        }
        if seen == RARE {
            sink[lane as usize].swap(seen, Relaxed);
        }
    }

    #[inline(always)]
    fn mixed(it: Quad) -> u32 {
        it.0 ^ it.1 ^ it.2 ^ it.3
    }
}
