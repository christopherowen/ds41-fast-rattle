//! The searches of `search_keys` for long rows, which leave out most pages. Each page of 64 keys has a center and two
//! radii, for the lower and the upper half of the dimensions: no key is farther from the center than these. A query's
//! product with the center and the length of the query then bound the scores of all of the page's keys. A few pages
//! with high bounds are scored first, and after that only those whose bound isn't below the 512th best score.
//!
//! The paths and lines are those of ds41-fast's include/ds41_csa2_prefill_prune.cuh. Its kernels can also count the
//! pages that they left out, for its tests. These don't. For layer 20, which picks blocks, they aren't launched.

use crate::key_scores::{Index, KeyPage, Part, key_of_lane, products_16, scatter_16};
use crate::prim::{copy4, evict_last, fp4, largest, of_fp4, of_scale, scale_for_fp4, sync_any};
use crate::search_keys::{Best, Found, Lists, NONE, load_page, row_lengths, score_page, write_keys};
use crate::top_keys::{HEADS, PAGE, Query, SOURCES, TOP, set_bits};
use crate::{cast, place, shared};
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, cuda_module, float, kernel, launch_bounds, launch_contract, thread,
    warp,
};
use ds41_common::{NOTHING, Quad, inverse, put};

/// Pages whose centers are together in one `KeyPage`.
const GROUP: usize = 64;
/// Groups whose largest bound is kept, and pages whose own bound is.
const GROUPS: usize = 64;
const CACHED: usize = 1024;
/// Most pages that are scored first, and how many there are at least, so that each row has more than 512 keys of them.
const SEEDS: usize = 16;
const LEAST_SEEDS: usize = 10;
const INF: f32 = f32::INFINITY;
/// Room for new keys in a row's list.
const ROOM: usize = 256;

/// The next larger number.
#[inline(always)]
fn next_up(x: f32) -> f32 {
    if x == INF || x != x {
        x
    } else if x == 0.0 {
        f32::from_bits(1)
    } else if x > 0.0 {
        f32::from_bits(x.to_bits() + 1)
    } else {
        f32::from_bits(x.to_bits() - 1)
    }
}

/// The least bf16 that isn't below `x`, and infinity for what isn't a number.
#[inline(always)]
fn bf16_above(x: f32) -> u16 {
    let bits = x.to_bits();
    if !x.is_finite() {
        0x7F80
    } else if bits >> 31 == 0 && bits & 0xFFFF != 0 {
        (bits >> 16) as u16 + 1
    } else {
        (bits >> 16) as u16
    }
}

/// `csa2_build_page_certs_kernel` (:401): the center and the radii of page `first + block` of a slot's row of keys. The
/// center is the mean of the keys as e2m1 codes. A page that isn't there or isn't full gets infinite radii, and so does
/// one with a value that is no number.
#[cuda_module]
pub mod bound_pages {
    use super::*;

    #[kernel(launch_context = launch)]
    #[launch_bounds(128, 4)]
    // No grid in the contract: a block has one page from `first` on, and only the launch says how many are new.
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        source < 4, low.len() == high.len(), low.len() == 64 * centers.len(),
    ))]
    pub fn bound_pages(
        pages: &[i32], keys: &[KeyPage], mut centers: DisjointSlice<KeyPage>, mut low: DisjointSlice<f32>,
        mut high: DisjointSlice<f32>, slot: u32, source: u32, pages_per_slot: u32, total: u32, most_keys: u32,
        first: u32,
    ) {
        static mut VALUES: SharedArray<Quad, 256> = SharedArray::UNINIT;
        static mut SCALES: SharedArray<u32, 64> = SharedArray::UNINIT;
        static mut CENTER: SharedArray<f64, 128> = SharedArray::UNINIT;
        static mut SPREAD: SharedArray<f64, 128> = SharedArray::UNINIT;
        static mut LENGTH: SharedArray<f64, 128> = SharedArray::UNINIT;
        static mut BAD: SharedArray<u32, 1> = SharedArray::UNINIT;
        let _ = launch;
        let page = first + thread::blockIdx_x();
        let thread = thread::threadIdx_x() as usize;
        let row = page as usize % GROUP;
        let center: *mut KeyPage = place!(centers, page as usize / GROUP, 1);
        let entry = if page < total && (page + 1) * PAGE as u32 <= most_keys && page < pages_per_slot {
            pages[(slot as usize * SOURCES + source as usize) * pages_per_slot as usize + page as usize]
        } else {
            -1
        };
        if entry < 0 {
            if thread < 4 {
                unsafe { (*center).values[row][thread] = NOTHING };
            }
            if thread == 0 {
                unsafe { (*center).scales[row] = u32::MAX };
                put!(low, page as usize, INF);
                put!(high, page as usize, INF);
            }
            return;
        }
        let from = &keys[entry as usize];
        unsafe {
            if thread == 0 {
                BAD[0] = 0;
            }
            VALUES[thread] = from.values[thread >> 2][thread & 3];
            VALUES[128 + thread] = from.values[32 + (thread >> 2)][thread & 3];
            if thread < PAGE {
                SCALES[thread] = from.scales[thread];
            }
        }
        thread::sync_threads();

        // A thread has a dimension. A warp has the 32 that share a scale.
        let code_of = |key: usize, byte: usize| unsafe { (*cast!(VALUES, [u8; 64], 4, key))[byte] as u32 };
        let scale_of = |key: usize, part: usize| unsafe { SCALES[key] >> (part * 8) & 255 };
        let mut sum = 0.0f64;
        let mut bad = false;
        #[unroll(4)]
        for key in 0..PAGE {
            let code = code_of(key, thread >> 1) >> (thread as u32 & 1) * 4;
            let scale = scale_of(key, thread >> 5);
            let value = of_fp4(code) * of_scale(scale);
            bad |= scale == 255 || !value.is_finite();
            sum += value as f64;
        }
        if bad {
            set_bits::<1>(shared!(BAD), 0, 1);
        }
        let mean = (sum * (1.0 / 64.0)) as f32;
        let scale = scale_for_fp4(largest(mean));
        let code = fp4(mean * inverse(scale));
        let odd = warp::shuffle_xor(code, 1);
        unsafe {
            if thread & 1 == 0 {
                let bytes = (&raw mut (*center).values[row]) as *mut [u8; 64];
                (*bytes)[thread >> 1] = (code | odd << 4) as u8;
            }
            if thread & 31 == 0 {
                let bytes = (&raw mut (*center).scales[row]) as *mut [u8; 4];
                (*bytes)[thread >> 5] = scale as u8;
            }
            CENTER[thread] = (of_fp4(code) * of_scale(scale)) as f64;
        }
        thread::sync_threads();
        if unsafe { BAD[0] } != 0 {
            if thread == 0 {
                put!(low, page as usize, INF);
                put!(high, page as usize, INF);
            }
            return;
        }

        // Two threads have a key, one for each half of its dimensions.
        let (key, half) = (thread >> 1, thread & 1);
        let (scale_0, scale_1) = (of_scale(scale_of(key, half * 2)), of_scale(scale_of(key, half * 2 + 1)));
        let mut spread = 0.0f64;
        let mut length = 0.0f64;
        #[unroll(4)]
        for b in 0..32 {
            let byte = half * 32 + b;
            let two = code_of(key, byte);
            let scale = if b < 16 { scale_0 } else { scale_1 };
            let v0 = (of_fp4(two) * scale) as f64;
            let v1 = (of_fp4(two >> 4) * scale) as f64;
            let (d0, d1) = unsafe { (v0 - CENTER[byte * 2], v1 - CENTER[byte * 2 + 1]) };
            spread += d0.mul_add(d0, d1 * d1);
            length += v0.mul_add(v0, v1 * v1);
        }
        unsafe {
            SPREAD[half * PAGE + key] = spread;
            LENGTH[half * PAGE + key] = length;
        }
        thread::sync_threads();
        if thread < 64 {
            // A warp has a half.
            let (at, lane) = (thread >> 5 << 6 | thread & 31, thread & 31);
            let (mut spread, mut length, mut center) = unsafe {
                let (c0, c1) = (CENTER[at], CENTER[at + 32]);
                (SPREAD[at].max(SPREAD[at + 32]), LENGTH[at].max(LENGTH[at + 32]), c0.mul_add(c0, c1 * c1))
            };
            let mut by = 16;
            while by > 0 {
                spread = spread.max(warp::shuffle_xor_f64(spread, by));
                length = length.max(warp::shuffle_xor_f64(length, by));
                center += warp::shuffle_xor_f64(center, by);
                by >>= 1;
            }
            if lane == 0 {
                // What rounding adds in a product of 128 terms, and a little more.
                let error = f64::from_bits(0x3EE0_8008_8204_630A);
                let sizes = float::sqrt_rn_f64(length) + float::sqrt_rn_f64(center);
                let radius = sizes.mul_add(error, float::sqrt_rn_f64(spread)) * f64::from_bits(0x3FF0_0001_0C6F_7A0B);
                let radius = if radius.is_finite() { next_up(radius as f32) } else { INF };
                if thread == 0 {
                    put!(low, page as usize, radius);
                } else {
                    put!(high, page as usize, radius);
                }
            }
        }
    }
}

/// The larger of two bounds. One that is no number makes it infinite.
#[inline(always)]
fn larger(a: f32, b: f32) -> f32 {
    let sound = |x: f32| x.is_finite() || x == -INF;
    if sound(a) && sound(b) { a.max(b) } else { INF }
}

/// Whether all keys under `bound` are worse than the row's 512th.
#[inline(always)]
fn ruled_out(bound: f32, worst: Found) -> bool {
    worst.1 >= 0 && worst.0.is_finite() && bound.is_finite() && bound < worst.0
}

/// The radii of a group's pages for the lower and the upper half of the dimensions, and the lengths of a query's heads.
type Radii = *mut [[Quad; 16]; 2];
type Norms = *mut [[f32; HEADS]; 2];

/// The length of half `half` of a query's head `lane`, rounded up.
#[inline(always)]
fn head_length(query: &Query, half: usize) -> f32 {
    let lane = warp::lane_id() as usize;
    let scales = query.scales[lane] >> (half * 16);
    let (scale_0, scale_1) = (of_scale(scales & 255), of_scale(scales >> 8 & 255));
    let mut sum = 0.0f64;
    let mut word = 0;
    while word < 8 {
        let codes = query.values[lane][half * 8 + word];
        let scale = if word < 4 { scale_0 } else { scale_1 };
        let mut byte = 0;
        while byte < 4 {
            let two = codes >> (byte * 8);
            let v0 = (of_fp4(two) * scale) as f64;
            let v1 = (of_fp4(two >> 4) * scale) as f64;
            sum += v0.mul_add(v0, v1 * v1);
            byte += 1;
        }
        word += 1;
    }
    if sum.is_finite() {
        next_up((float::sqrt_rn_f64(sum) * f64::from_bits(0x3FF0_0001_0C6F_7A0B)) as f32)
    } else {
        INF
    }
}

/// The most that a head can add to the score of a page's key, and the size of that. `product` is the head's product
/// with the page's center.
#[inline(always)]
fn head_bound(product: f32, norms: (f32, f32), radii: (f32, f32), weight: f32) -> (f32, f32) {
    let radius = norms.0.mul_add(radii.0, norms.1 * radii.1).mul_add(1.00001, 1e-35);
    if !product.is_finite() || !radius.is_finite() || !weight.is_finite() {
        return (INF, INF);
    }
    let most = (product + radius).max(0.0);
    let bound = if weight > 0.0 {
        most * weight
    } else if weight < 0.0 {
        (product - radius).max(0.0) * weight
    } else {
        0.0
    };
    (bound, weight.abs() * most)
}

/// The bound of one of sixteen pages from `first` on, as `score_16` has the score of a key.
#[inline(always)]
fn bound_16<const N: usize, const M: usize>(
    part: &Part, values: *mut [Quad; N], scales: *mut [u32; M], buffer: usize, radii: Radii, norms: Norms, first: usize,
) -> f32 {
    let lane = warp::lane_id() as usize;
    let (g, t) = (lane >> 2, lane & 3);
    let [low_a, high_a, low_b, high_b] = products_16(part, values, scales, buffer, first);
    let norm = |head: usize| unsafe { ((*norms)[0][head], (*norms)[1][head]) };
    let of_heads = [norm(g), norm(g + 8), norm(g + 16), norm(g + 24)];
    let radii = radii as *mut [[f32; GROUP]; 2];
    let radius = |page: usize| unsafe { ((*radii)[0][page], (*radii)[1][page]) };
    let sum = |low: [f32; 4], high: [f32; 4], odd: usize, page: usize| {
        let r = radius(page);
        let (b0, a0) = head_bound(low[odd], of_heads[0], r, part.weights[0]);
        let (b1, a1) = head_bound(low[2 + odd], of_heads[1], r, part.weights[1]);
        let (b2, a2) = head_bound(high[odd], of_heads[2], r, part.weights[2]);
        let (b3, a3) = head_bound(high[2 + odd], of_heads[3], r, part.weights[3]);
        (b0 + b1 + b2 + b3, a0 + a1 + a2 + a3)
    };
    let (b0, a0) = sum(low_a, high_a, 0, first + 2 * t);
    let (b1, a1) = sum(low_a, high_a, 1, first + 2 * t + 1);
    let (b2, a2) = sum(low_b, high_b, 0, first + 8 + 2 * t);
    let (b3, a3) = sum(low_b, high_b, 1, first + 8 + 2 * t + 1);
    let bound = scatter_16(b0, b1, b2, b3);
    let size = scatter_16(a0, a1, a2, a3);
    if !bound.is_finite() || !size.is_finite() {
        return INF;
    }
    let bound = size.mul_add(2.0e-5, bound) + 1e-34;
    if bound.is_finite() { next_up(bound) } else { INF }
}

/// The two pages with the highest bounds that a lane has seen.
#[derive(Clone, Copy)]
struct Seeds(Found, Found);

impl Seeds {
    #[inline(always)]
    fn see(&mut self, bound: f32, page: i32) {
        if bound > self.0.0 {
            self.1 = self.0;
            self.0 = (bound, page);
        } else if bound > self.1.0 {
            self.1 = (bound, page);
        }
    }

    /// Takes the warp's best page away, and gives it.
    #[inline(always)]
    fn pick(&mut self) -> i32 {
        let (mut bound, mut page) = self.0;
        let mut by = 16;
        while by > 0 {
            let other = warp::shuffle_xor_f32(bound, by);
            let other_page = warp::shuffle_xor(page as u32, by) as i32;
            if other_page >= 0 && (page < 0 || other > bound || other == bound && other_page < page) {
                (bound, page) = (other, other_page);
            }
            by >>= 1;
        }
        if self.0.1 == page {
            self.0 = self.1;
        }
        page
    }
}

/// Lists the candidates, each once. If they are few, the first page and the last ones come too. One thread comes here.
#[inline(always)]
fn list_seeds<const N: usize>(from: *mut [i32; N], seeds: *mut [i32; SEEDS], pages: i32) -> u32 {
    let mut n = 0;
    let mut try_add = |page: i32| unsafe {
        if page < 0 || page >= pages || n >= SEEDS {
            return n;
        }
        let mut i = 0;
        while i < n {
            if (*seeds)[i] == page {
                return n;
            }
            i += 1;
        }
        (*seeds)[n] = page;
        n += 1;
        n
    };
    let mut count = 0;
    // The candidates, page 0, and then the pages from the last one on.
    let mut i = 0;
    while i < N as i32 + 1 + pages && (i < N as i32 || count < LEAST_SEEDS) {
        let page = if i < N as i32 {
            unsafe { (*from)[i as usize] }
        } else if i == N as i32 {
            0
        } else {
            pages + N as i32 - i
        };
        count = try_add(page);
        i += 1;
    }
    count as u32
}

/// The seeds among a group's pages, as bits.
#[inline(always)]
fn seeds_of(seeds: *mut [i32; SEEDS], count: usize, group: usize) -> u64 {
    let mut bits = 0;
    let mut i = 0;
    while i < count {
        let page = unsafe { (*seeds)[i] } as usize;
        if page / GROUP == group {
            bits |= 1u64 << (page % GROUP);
        }
        i += 1;
    }
    bits
}

/// A row's bounds in shared memory: of pages, as bf16, and the largest one of each group, for each of the row's two
/// warps.
#[repr(C)]
struct Bounds {
    cache: [u16; CACHED],
    most: [[f32; GROUPS]; 2],
    norms: [[f32; HEADS]; 2],
}

/// A row that is searched by two warps, of which this is `sub`. `pages` are those of the block's longest row.
#[derive(Clone, Copy)]
struct Row {
    active: bool,
    keys: i32,
    pages: i32,
    sub: usize,
    bounds: *mut Bounds,
}

impl Row {
    #[inline(always)]
    fn norms(self) -> Norms {
        unsafe { &raw mut (*self.bounds).norms }
    }

    /// Bounds the pages of a group, whose centers are in `buffer`.
    #[inline(always)]
    fn bound<const N: usize, const M: usize>(
        self, query: &Part, values: *mut [Quad; N], scales: *mut [u32; M], buffer: usize, radii: Radii, group: usize,
        seeds: &mut Seeds,
    ) {
        let lane = warp::lane_id() as usize;
        let mut most = -INF;
        let mut n = 0;
        while self.active && n < 2 {
            let first = self.sub * 32 + n * 16;
            let bound = bound_16(query, values, scales, buffer, radii, self.norms(), first);
            let page = group * GROUP + first + key_of_lane();
            if lane >> 2 & 1 == 0 && (page as i32) < self.pages {
                if page < CACHED {
                    unsafe { (*self.bounds).cache[page] = bf16_above(bound) };
                }
                if (page * PAGE) as i32 <= self.keys - 1 {
                    most = larger(most, bound);
                    // The last page, which isn't full, has no bound. It must not take the place of a good one.
                    if bound.is_finite() {
                        seeds.see(bound, page as i32);
                    }
                }
            }
            n += 1;
        }
        let mut by = 16;
        while by > 0 {
            most = larger(most, warp::shuffle_xor_f32(most, by));
            by >>= 1;
        }
        if lane == 0 && group < GROUPS {
            unsafe { (*self.bounds).most[self.sub][group] = most };
        }
    }

    /// Whether some page of a group may have a key that is good enough.
    #[inline(always)]
    fn needs(self, group: usize, worst: Found) -> bool {
        if !self.active || (group * GROUP * PAGE) as i32 >= self.keys {
            return false;
        }
        let most = |sub: usize| unsafe { (*self.bounds).most[sub][group] };
        !(group < GROUPS && ruled_out(larger(most(0), most(1)), worst))
    }

    /// Whether page `at` of a group has to be scored, if its bound is `bound`.
    #[inline(always)]
    fn needs_page(self, group: usize, at: usize, bound: f32, seeds: u64, worst: Found) -> bool {
        let page = (group * GROUP + at) as i32;
        page < self.pages && page << 6 < self.keys && seeds >> at & 1 == 0 && !ruled_out(bound, worst)
    }

    /// Which of the warp's 32 pages of a group have to be scored, by the bounds in the cache.
    #[inline(always)]
    fn screen(self, group: usize, needed: bool, seeds: u64, worst: Found) -> u32 {
        let at = self.sub * 32 + warp::lane_id() as usize;
        let keep = needed && {
            let bound = unsafe { (*self.bounds).cache[group * GROUP + at] };
            self.needs_page(group, at, f32::from_bits((bound as u32) << 16), seeds, worst)
        };
        warp::ballot(keep)
    }

    /// The same for a group beyond the cache, whose centers are in `buffer`.
    #[inline(always)]
    fn screen_again<const N: usize, const M: usize>(
        self, query: &Part, values: *mut [Quad; N], scales: *mut [u32; M], buffer: usize, radii: Radii, group: usize,
        needed: bool, seeds: u64, worst: Found,
    ) -> u32 {
        let mut keep = 0;
        let mut n = 0;
        while needed && n < 2 {
            let bound = bound_16(query, values, scales, buffer, radii, self.norms(), self.sub * 32 + n * 16);
            let at = n * 16 + key_of_lane();
            let has = warp::lane_id() >> 2 & 1 == 0;
            if has && self.needs_page(group, self.sub * 32 + at, bound, seeds, worst) {
                keep |= 1 << at;
            }
            n += 1;
        }
        warp::redux_sync_or(u32::MAX, keep)
    }
}

/// The pages of a group that some row needs, and those that row `mine` does.
#[inline(always)]
fn needed_by<const ROWS: usize>(needs: *mut [[u32; 2]; ROWS], mine: usize) -> (u64, u64) {
    let of = |q: usize| unsafe { (*needs)[q][0] as u64 | ((*needs)[q][1] as u64) << 32 };
    let mut all = 0;
    let mut q = 0;
    while q < ROWS {
        all |= of(q);
        q += 1;
    }
    (all, of(mine))
}

/// Four consecutive numbers of a slice of them in fours.
#[inline(always)]
fn load_radii(radii: Radii, low: &[Quad], high: &[Quad], group: usize, thread: usize) {
    if thread < 16 {
        unsafe {
            (*radii)[0][thread] = low[group * 16 + thread];
            (*radii)[1][thread] = high[group * 16 + thread];
        }
    }
}

/// Shared memory for `search_4_bounded`.
#[repr(C)]
struct Room {
    values: [Quad; 512],
    scales: [u32; 128],
    lists: Lists<4, ROOM>,
    bounds: [Bounds; 4],
    radii: [[Quad; 16]; 2],
    needs: [[u32; 2]; 4],
    candidates: [i32; 16],
    seeds: [i32; SEEDS],
    lengths: [i32; 4],
    count: [u32; 4],
}

/// `csa2_prefill_indexer_mxf4_pruned_q4_256t_kernel` (:689): the best keys of four rows of one slot. `centers`, `low`
/// and `high` are what `bound_pages` has made for the slot, for at least as many pages as the longest row has.
#[cuda_module]
pub mod search_4_bounded {
    use super::*;

    const _: () = assert!(size_of::<Room>() == 45264);

    #[kernel(launch_context = launch)]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), dynamic_shared = 45264, requires = (
        ratio >= 1, source < 4, queries.len() == positions.len(), slots.len() == positions.len(),
        weights.len() == 32 * positions.len(), top_counts.len() == positions.len(), low.len() == 16 * centers.len(),
        high.len() == low.len(), positions.len() <= 4 * grid.x,
    ))]
    pub fn search_4_bounded(
        queries: &[Query], weights: &[f32], slots: &[i32], positions: &[i32], pages: &[i32], keys: &[KeyPage],
        centers: &[KeyPage], low: &[Quad], high: &[Quad], mut tops: DisjointSlice<i32>,
        mut top_counts: DisjointSlice<i32>, source: u32, ratio: u32, pages_per_slot: u32,
    ) {
        let _ = launch;
        let rows = positions.len();
        let first = thread::blockIdx_x() as usize * 4;
        if first >= rows {
            return;
        }
        let index = Index { queries, weights, slots, positions, pages, keys, source, ratio, pages_per_slot };
        let room = DynamicSharedArray::<Room>::get();
        let (values, scales, lists, lengths) = unsafe {
            (&raw mut (*room).values, &raw mut (*room).scales, &raw mut (*room).lists, &raw mut (*room).lengths)
        };
        let (radii, needs, seeds) =
            unsafe { (&raw mut (*room).radii, &raw mut (*room).needs, &raw mut (*room).seeds) };
        let thread = thread::threadIdx_x() as usize;
        let (lane, warp) = (thread & 31, thread >> 5);
        let (mine, sub) = (warp >> 1, warp & 1);
        let longest = row_lengths(lengths, positions, ratio, first, thread);
        if longest <= TOP as i32 {
            let mut q = 0;
            while q < 4 {
                if first + q < rows {
                    let keys = unsafe { (*lengths)[q] };
                    write_keys::<256, _>(&mut tops, &mut top_counts, first + q, keys, thread, |i| i as i32);
                }
                q += 1;
            }
            return;
        }
        let all_pages = (longest + PAGE as i32 - 1) / PAGE as i32;
        let groups = (all_pages as usize + GROUP - 1) / GROUP;
        let mut q = 0;
        while q < 4 {
            Lists::row(lists, q).clear::<256>(thread);
            q += 1;
        }
        let at = first + mine;
        let length = unsafe { (*lengths)[mine] };
        let row = Row {
            active: at < rows && length > TOP as i32, keys: length, pages: all_pages, sub,
            bounds: unsafe { &raw mut (*room).bounds[mine] },
        };
        let best: Best<ROOM> = Lists::row(lists, mine);
        let mut query = Part::EMPTY;
        let mut norm = 0.0;
        if row.active {
            norm = head_length(&queries[at], sub);
            query = Part::load(&queries[at], &weights[at * HEADS..at * HEADS + HEADS]);
        }
        unsafe { (*row.norms())[sub][lane] = norm };
        thread::sync_threads();

        let table = index.table(first);
        let policy = evict_last();
        let load_centers = |group: usize, buffer: usize| {
            load_page::<512, 128, false>(values, scales, buffer, centers, group as i32, 64, thread, policy);
            unsafe { cp_async_commit_group() };
        };
        let load = |page: usize, buffer: usize| {
            let live = longest - (page * PAGE) as i32;
            load_page::<512, 128, false>(values, scales, buffer, keys, pages[table + page], live, thread, policy);
            unsafe { cp_async_commit_group() };
        };

        // Bound all pages.
        let mut good = Seeds(NONE, NONE);
        load_centers(0, 0);
        unsafe { cp_async_wait_group(0) };
        load_radii(radii, low, high, 0, thread);
        thread::sync_threads();
        let mut group = 0;
        while group < groups {
            let has_next = group + 1 < groups;
            if has_next {
                load_centers(group + 1, group + 1 & 1);
            }
            row.bound(&query, values, scales, group & 1, radii, group, &mut good);
            if has_next {
                unsafe { cp_async_wait_group(0) };
            }
            thread::sync_threads();
            if has_next {
                load_radii(radii, low, high, group + 1, thread);
                thread::sync_threads();
            }
            group += 1;
        }
        let mut rank = 0;
        while rank < 2 {
            let page = good.pick();
            if lane == 0 {
                unsafe { (*room).candidates[rank * 8 + warp] = page };
            }
            rank += 1;
        }
        thread::sync_threads();
        if thread == 0 {
            unsafe { (*room).count[0] = list_seeds(&raw mut (*room).candidates, seeds, all_pages) };
        }
        thread::sync_threads();
        let seed_count = unsafe { (*room).count[0] as usize };

        let score = |page: usize, buffer: usize, worst: Found| {
            let base = (page * PAGE) as i32;
            if row.active && base < length {
                score_page::<512, 128, ROOM, 2>(&query, values, scales, buffer, base, sub * 32, length, best, worst)
            } else {
                0
            }
        };
        // Merges the rows' lists if one is full, or all with new keys for `least` 1. No thread adds a key before all
        // have read how many there are.
        let merge = |count: usize, least: usize, worst: Found| {
            if !sync_any(count >= least || least == 1) {
                return worst;
            }
            let mut q = 0;
            while q < 4 {
                let list: Best<ROOM> = Lists::row(lists, q);
                if list.count() >= least {
                    list.merge::<256>(thread, true);
                }
                q += 1;
            }
            let worst = best.last();
            thread::sync_threads();
            worst
        };
        const FULL: usize = ROOM - PAGE + 1;
        let mut worst = NONE;

        // Score the seeds.
        let seed = |i: usize| unsafe { (*seeds)[i] as usize };
        load(seed(0), 0);
        unsafe { cp_async_wait_group(0) };
        thread::sync_threads();
        let mut i = 0;
        while i < seed_count {
            let has_next = i + 1 < seed_count;
            if has_next {
                load(seed(i + 1), i + 1 & 1);
            }
            let count = score(seed(i), i & 1, worst);
            if has_next {
                unsafe { cp_async_wait_group(0) };
            }
            worst = merge(count, if has_next { FULL } else { 1 }, worst);
            i += 1;
        }

        // Score the other pages that some row needs.
        let mut group = 0;
        while group < groups {
            let needed = row.needs(group, worst);
            if !sync_any(needed) {
                group += 1;
                continue;
            }
            let seeded = seeds_of(seeds, seed_count, group);
            let keep = if group * GROUP < CACHED {
                row.screen(group, needed, seeded, worst)
            } else {
                load_centers(group, 0);
                load_radii(radii, low, high, group, thread);
                unsafe { cp_async_wait_group(0) };
                thread::sync_threads();
                row.screen_again(&query, values, scales, 0, radii, group, needed, seeded, worst)
            };
            if lane == 0 {
                unsafe { (*needs)[mine][sub] = keep };
            }
            thread::sync_threads();
            let (mut left, own) = needed_by(needs, mine);
            if left != 0 {
                let mut now = left.trailing_zeros() as usize;
                left &= left - 1;
                load(group * GROUP + now, 0);
                unsafe { cp_async_wait_group(0) };
                thread::sync_threads();
                let mut buffer = 0;
                loop {
                    let has_next = left != 0;
                    let mut next = 0;
                    if has_next {
                        next = left.trailing_zeros() as usize;
                        left &= left - 1;
                        load(group * GROUP + next, buffer ^ 1);
                    }
                    let count = if own >> now & 1 != 0 { score(group * GROUP + now, buffer, worst) } else { 0 };
                    if has_next {
                        unsafe { cp_async_wait_group(0) };
                    }
                    worst = merge(count, FULL, worst);
                    if !has_next {
                        break;
                    }
                    now = next;
                    buffer ^= 1;
                }
            }
            group += 1;
        }
        let mut q = 0;
        while q < 4 {
            if first + q < rows {
                let list: Best<ROOM> = Lists::row(lists, q);
                let keys = unsafe { (*lengths)[q] };
                if keys > TOP as i32 {
                    if list.count() > 0 {
                        list.merge::<256>(thread, true);
                    }
                    list.finish::<256, _>(&mut tops, &mut top_counts, first + q, rows, keys, thread);
                } else {
                    write_keys::<256, _>(&mut tops, &mut top_counts, first + q, keys, thread, |i| i as i32);
                }
            }
            q += 1;
        }
    }
}

/// Shared memory for `search_pairs_bounded`: four pages, and the centers of a group.
#[repr(C)]
struct PairRoom {
    values: [Quad; 1280],
    scales: [u32; 320],
    lists: Lists<8, ROOM>,
    bounds: [Bounds; 8],
    radii: [[[Quad; 16]; 2]; 4],
    needs: [[u32; 2]; 8],
    candidates: [i32; 32],
    seeds: [i32; SEEDS],
    lengths: [i32; 8],
    count: [u32; 4],
}

/// Where `search_pairs_bounded` is among the pages that it scores: first the seeds, and then group by group what the
/// rows need. `left` has the pages of the group that some row needs, and `own` those that this row does.
#[derive(Clone, Copy)]
struct Walk {
    seed: usize,
    group: usize,
    left: u64,
    own: u64,
}

/// `csa2_prefill_indexer_mxf4_pruned_q8_512t_kernel` (:1254): the same for eight rows, two warps each, in the way of
/// `search_pairs`. The next pages are picked while the current ones are scored, also from one group to another.
#[cuda_module]
pub mod search_pairs_bounded {
    use super::*;

    const _: () = assert!(size_of::<PairRoom>() == 95824);

    #[kernel(launch_context = launch)]
    #[launch_bounds(512, 1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (512, 1, 1), dynamic_shared = 95824, requires = (
        ratio >= 1, source < 4, queries.len() == positions.len(), slots.len() == positions.len(),
        weights.len() == 32 * positions.len(), top_counts.len() == positions.len(), low.len() == 16 * centers.len(),
        high.len() == low.len(), positions.len() <= 8 * grid.x,
    ))]
    pub fn search_pairs_bounded(
        queries: &[Query], weights: &[f32], slots: &[i32], positions: &[i32], pages: &[i32], keys: &[KeyPage],
        centers: &[KeyPage], low: &[Quad], high: &[Quad], mut tops: DisjointSlice<i32>,
        mut top_counts: DisjointSlice<i32>, source: u32, ratio: u32, pages_per_slot: u32,
    ) {
        let _ = launch;
        let rows = positions.len();
        let first = thread::blockIdx_x() as usize * 8;
        if first >= rows {
            return;
        }
        let index = Index { queries, weights, slots, positions, pages, keys, source, ratio, pages_per_slot };
        let room = DynamicSharedArray::<PairRoom>::get();
        let (values, scales, lists, lengths) = unsafe {
            (&raw mut (*room).values, &raw mut (*room).scales, &raw mut (*room).lists, &raw mut (*room).lengths)
        };
        let (needs, seeds) = unsafe { (&raw mut (*room).needs, &raw mut (*room).seeds) };
        let radii = move |buffer: usize| unsafe { &raw mut (*room).radii[buffer] };
        let thread = thread::threadIdx_x() as usize;
        let (lane, warp) = (thread & 31, thread >> 5);
        let (mine, member) = (thread >> 6, thread & 63);
        let (sub, half) = (warp & 1, thread >> 8);
        let longest = row_lengths(lengths, positions, ratio, first, thread);
        let at = first + mine;
        let length = unsafe { (*lengths)[mine] };
        let best: Best<ROOM> = Lists::row(lists, mine);
        best.clear::<64>(member);
        if longest > TOP as i32 {
            let all_pages = (longest + PAGE as i32 - 1) / PAGE as i32;
            let groups = (all_pages as usize + GROUP - 1) / GROUP;
            let row = Row {
                active: at < rows && length > TOP as i32, keys: length, pages: all_pages, sub,
                bounds: unsafe { &raw mut (*room).bounds[mine] },
            };
            let mut query = Part::EMPTY;
            let mut norm = 0.0;
            if row.active {
                norm = head_length(&queries[at], sub);
                query = Part::load(&queries[at], &weights[at * HEADS..at * HEADS + HEADS]);
            }
            unsafe { (*row.norms())[sub][lane] = norm };
            thread::sync_threads();

            let table = index.table(first);
            let policy = evict_last();
            // 256 threads copy a group's centers and its radii.
            let load_centers = |group: usize, buffer: usize, radius_buffer: usize| {
                let entry = if group < groups { group as i32 } else { -1 };
                load_page::<1280, 320, true>(values, scales, buffer, centers, entry, 64, thread & 255, policy);
                let part = (thread & 255) >> 4;
                if group < groups && (part == 1 || part == 2) {
                    let from = if part == 1 { low } else { high };
                    let from = &from[group * 16 + (lane & 15)];
                    unsafe { copy4(&raw mut (*radii(radius_buffer))[part - 1][lane & 15], from, policy) };
                }
            };

            // Bound all pages, two groups at a time.
            let mut good = Seeds(NONE, NONE);
            load_centers(half, half, half);
            unsafe {
                cp_async_commit_group();
                cp_async_wait_group(0);
            }
            thread::sync_threads();
            let mut group = 0;
            while group < groups {
                let stage = group & 2;
                let has_next = group + 2 < groups;
                if has_next {
                    let buffer = (stage ^ 2) + half;
                    load_centers(group + 2 + half, buffer, buffer);
                    unsafe { cp_async_commit_group() };
                }
                let mut h = 0;
                while h < 2 {
                    if group + h < groups {
                        row.bound(&query, values, scales, stage + h, radii(stage + h), group + h, &mut good);
                    }
                    h += 1;
                }
                if has_next {
                    unsafe { cp_async_wait_group(0) };
                }
                thread::sync_threads();
                group += 2;
            }
            let mut rank = 0;
            while rank < 2 {
                let page = good.pick();
                if lane == 0 {
                    unsafe { (*room).candidates[rank * 16 + warp] = page };
                }
                rank += 1;
            }
            thread::sync_threads();
            if thread == 0 {
                unsafe { (*room).count[0] = list_seeds(&raw mut (*room).candidates, seeds, all_pages) };
            }
            thread::sync_threads();
            let seed_count = unsafe { (*room).count[0] as usize };

            // The next two pages, the same in all threads, or -1 after the last, and whether this row needs them. All
            // threads come here, since there are barriers.
            let next_pages = |walk: &mut Walk, seeding: bool, worst: Found| {
                let mut two = [(-1, false); 2];
                let mut h = 0;
                while h < 2 {
                    if seeding {
                        if walk.seed < seed_count {
                            two[h] = (unsafe { (*seeds)[walk.seed] }, true);
                            walk.seed += 1;
                        }
                    } else {
                        while walk.left == 0 && walk.group < groups {
                            let group = walk.group;
                            walk.group += 1;
                            let needed = row.needs(group, worst);
                            if !sync_any(needed) {
                                continue;
                            }
                            let seeded = seeds_of(seeds, seed_count, group);
                            let keep = if group * GROUP < CACHED {
                                row.screen(group, needed, seeded, worst)
                            } else {
                                if half == 0 {
                                    load_centers(group, 4, 0);
                                }
                                unsafe {
                                    cp_async_commit_group();
                                    cp_async_wait_group(0);
                                }
                                thread::sync_threads();
                                row.screen_again(&query, values, scales, 4, radii(0), group, needed, seeded, worst)
                            };
                            if lane == 0 {
                                unsafe { (*needs)[mine][sub] = keep };
                            }
                            thread::sync_threads();
                            // These are written again only after the barrier for the next group.
                            (walk.left, walk.own) = needed_by(needs, mine);
                        }
                        if walk.left != 0 {
                            let at = walk.left.trailing_zeros();
                            walk.left &= walk.left - 1;
                            two[h] = (((walk.group - 1) * GROUP) as i32 + at as i32, walk.own >> at & 1 != 0);
                        }
                    }
                    h += 1;
                }
                (two[0], two[1])
            };
            let load = |stage: usize, page: i32| {
                let entry = if page >= 0 { pages[table + page as usize] } else { -1 };
                let live = longest - (page << 6);
                load_page::<1280, 320, true>(
                    values, scales, stage * 2 + half, keys, entry, live, thread & 255, policy,
                );
                unsafe { cp_async_commit_group() };
            };
            let mut worst = NONE;
            let mut walk = Walk { seed: 0, group: 0, left: 0, own: 0 };
            let mut phase = 0;
            while phase < 2 {
                let (mut now_0, mut now_1) = next_pages(&mut walk, phase == 0, worst);
                phase += 1;
                if now_0.0 < 0 {
                    continue;
                }
                let mut stage = 0;
                load(0, if half == 1 { now_1.0 } else { now_0.0 });
                unsafe { cp_async_wait_group(0) };
                thread::sync_threads();
                loop {
                    let (next_0, next_1) = next_pages(&mut walk, phase == 1, worst);
                    let has_next = next_0.0 >= 0;
                    if has_next {
                        load(stage ^ 1, if half == 1 { next_1.0 } else { next_0.0 });
                    }
                    let mut count = 0;
                    let mut h = 0;
                    while h < 2 {
                        let (page, needed) = if h == 1 { now_1 } else { now_0 };
                        if row.active && needed && page >= 0 && page << 6 < length {
                            let n = score_page::<1280, 320, ROOM, 2>(
                                &query, values, scales, stage * 2 + h, page << 6, sub * 32, length, best, worst,
                            );
                            count = if n > count { n } else { count };
                        }
                        h += 1;
                    }
                    if has_next {
                        unsafe { cp_async_wait_group(0) };
                    }
                    // Also after the last seeds: they must set the bar before the other pages are screened.
                    if sync_any(count > ROOM - 2 * PAGE || !has_next) {
                        worst = best.merge::<64>(member, row.active && best.count() > 0);
                    }
                    if !has_next {
                        break;
                    }
                    (now_0, now_1) = (next_0, next_1);
                    stage ^= 1;
                }
            }
        }
        best.finish::<64, _>(&mut tops, &mut top_counts, at, rows, length, member);
    }
}
