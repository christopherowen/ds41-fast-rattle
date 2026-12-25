//! What comes before a draft: the batch's numbers, which the CPU sends in one piece, and the forms of the head's
//! matrix. The paths and lines are those of ds41-fast.

use crate::parts::Word;
use cuda_core::DeviceCopy;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_bounds, launch_contract, thread};
use ds41_common::{Quad, put};

/// Most drafts, rows of drafts and rows to commit.
const DRAFTS: usize = 64;
const ROWS: usize = 256;
const COMMITS: usize = 128;

/// `DsparkCoalescedMetaSlab` (include/ds41_dspark_fast_body.cuh:144), which the CPU fills.
#[repr(C, align(64))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Batch {
    pub slots: [i32; DRAFTS],
    pub firsts: [i32; DRAFTS],
    pub counts: [i32; DRAFTS],
    pub tokens: [i32; ROWS],
    pub positions: [i32; ROWS],
    pub tokens_once: [i32; DRAFTS + 1],
    pub last_tokens: [i32; DRAFTS],
    pub temperatures: [f32; DRAFTS],
    pub most_likely: [f32; DRAFTS],
    /// Zero, as the gaps would be between fields that don't fill their places.
    pub gap: u32,
    pub seeds: [u64; DRAFTS],
    pub steps: [u64; DRAFTS],
    pub commit_rows: [i32; COMMITS],
    pub commit_slots: [i32; COMMITS],
    pub commit_positions: [i32; COMMITS],
    pub rest: [u32; 14],
}

const _: () = {
    use core::mem::offset_of;
    assert!(offset_of!(Batch, tokens_once) == 2816 && offset_of!(Batch, seeds) == 3848);
    assert!(offset_of!(Batch, commit_rows) == 4872 && size_of::<Batch>() == 6464);
};

/// `Tile` (include/ds41_dspark_packed_head.hpp:47), for 512 values of the packed matrix: which of the 32 lanes have a
/// value that seven bits don't hold, and where the corrections start.
#[repr(C, align(8))]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Tile {
    pub mask: u32,
    pub offset: u32,
}

/// `Draft5Tile` (include/ds41_dspark_packed_head.hpp:96), 512 values of the draft matrix: 16 codes of four bits for
/// each lane, and its step, with one value that is exact and where that is.
#[repr(C, align(8))]
pub struct Draft5 {
    pub codes: [[Word<u32>; 2]; 32],
    pub meta: [Word<u16>; 32],
}

/// `quant4` (include/ds41_dspark_packed_head.hpp:113): the nearest multiple of `step`, from -8 to 7.
#[inline(always)]
fn nearest(value: i32, step: i32) -> i32 {
    let half = step / 2;
    ((value + if value < 0 { -half } else { half }) / step).clamp(-8, 7)
}

/// `spread`: gives each of four nibbles a byte.
#[inline(always)]
fn spread(x: u32) -> u32 {
    let x = (x | x << 8) & 0x00FF_00FF;
    (x | x << 4) & 0x0F0F_0F0F
}

/// Writes a thread's element of an array, if the kernel has one and it is long enough.
macro_rules! give {
    ($($to:ident[$at:ident] = $from:expr);* $(;)?) => {
        $(if $at < $to.len() {
            put!($to, $at, $from[$at]);
        })*
    };
}

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `dspark_unpack_meta_slab_kernel` (include/ds41_dspark_fast_body.cuh:242): copies the batch's numbers to an array
    /// each. An array that isn't there is empty.
    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        batch.len() == 1, slots.len() <= 64, tokens.len() <= 256, tokens_once.len() <= 65, commit_rows.len() <= 128,
    ))]
    pub fn unpack_batch(
        batch: &[Batch], mut slots: DisjointSlice<i32>, mut firsts: DisjointSlice<i32>, mut counts: DisjointSlice<i32>,
        mut tokens: DisjointSlice<i32>, mut positions: DisjointSlice<i32>, mut tokens_once: DisjointSlice<i32>,
        mut seeds: DisjointSlice<u64>, mut temperatures: DisjointSlice<f32>, mut steps: DisjointSlice<u64>,
        mut most_likely: DisjointSlice<f32>, mut last_tokens: DisjointSlice<i32>, mut commit_rows: DisjointSlice<i32>,
        mut commit_slots: DisjointSlice<i32>, mut commit_positions: DisjointSlice<i32>,
    ) {
        let _ = launch;
        let at = thread::threadIdx_x() as usize;
        let it = &batch[0];
        give! {
            slots[at] = it.slots;
            firsts[at] = it.firsts;
            counts[at] = it.counts;
            seeds[at] = it.seeds;
            temperatures[at] = it.temperatures;
            steps[at] = it.steps;
            most_likely[at] = it.most_likely;
            last_tokens[at] = it.last_tokens;
            tokens[at] = it.tokens;
            positions[at] = it.positions;
            tokens_once[at] = it.tokens_once;
            commit_rows[at] = it.commit_rows;
            commit_slots[at] = it.commit_slots;
            commit_positions[at] = it.commit_positions;
        }
    }

    /// `pack_draft5_kernel` (include/ds41_dspark_fast_body.cuh:780): makes the draft matrix from the int8 one. For each
    /// 16 values it takes the step from 1 to 16 with the least squared error, without that of the worst value, which is
    /// kept as it is.
    #[kernel(launch_context = launch)]
    #[launch_contract(domain = 1, coordinates = u32, block = (128, 1, 1), requires = (
        raw.len() == 32 * tiles.len(), raw.len() <= 128 * grid.x,
    ))]
    pub fn pack_draft(raw: &[Quad], tiles: &[Draft5]) {
        let _ = launch;
        let at = thread::blockIdx_x() as usize * 128 + thread::threadIdx_x() as usize;
        if at >= raw.len() {
            return;
        }
        let it = raw[at];
        let words = [it.0, it.1, it.2, it.3];
        let value = |k: usize| (words[k / 4] >> (8 * (k % 4))) as u8 as i8 as i32;
        let (mut least, mut step, mut exact) = (i32::MAX, 1, 0usize);
        let mut trial = 1;
        while trial <= 16 {
            let (mut sum, mut worst, mut worst_at) = (0, -1, 0usize);
            let mut k = 0usize;
            while k < 16 {
                let off = value(k) - trial * nearest(value(k), trial);
                sum += off * off;
                if off * off > worst {
                    (worst, worst_at) = (off * off, k);
                }
                k += 1;
            }
            if sum - worst < least {
                (least, step, exact) = (sum - worst, trial, worst_at);
                if least == 0 {
                    break;
                }
            }
            trial += 1;
        }
        let mut codes = [0u32; 2];
        let mut k = 0usize;
        while k < 16 {
            let code = (8 + if k == exact { 0 } else { nearest(value(k), step) }) as u32;
            codes[k / 4 % 2] |= code << (8 * (k % 4) + k / 8 * 4);
            k += 1;
        }
        let (tile, lane) = (&tiles[at / 32], at % 32);
        tile.codes[lane][0].set(codes[0]);
        tile.codes[lane][1].set(codes[1]);
        tile.meta[lane].set(((value(exact) as u32 & 255) << 8 | (exact as u32) << 4 | (step - 1) as u32) as u16);
    }

    /// `unpack_head7_kernel` (include/ds41_dspark_fast_body.cuh:843): the int8 matrix from the packed one of seven
    /// bits. `low` has six bits of each value, `seventh` the next one, and the top one is the same as that but where
    /// the tile says so.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        low.len() == 96 * tiles.len(), seventh.len() == 32 * tiles.len(), raw.len() == 32 * tiles.len(),
        raw.len() <= 256 * grid.x,
    ))]
    pub fn unpack_head(
        tiles: &[Tile], low: &[u32], seventh: &[u16], patches: &[u16], mut raw: DisjointSlice<Quad>,
    ) {
        let _ = launch;
        let place = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        if place >= raw.len() {
            return;
        }
        let (at, lane) = (place / 32, place % 32);
        let tile = tiles[at];
        let (a, b, c) = (low[at * 96 + lane], low[at * 96 + lane + 32], low[at * 96 + lane + 64]);
        let d = (a & 0xC0C0_C0C0) >> 6 | (b & 0xC0C0_C0C0) >> 4 | (c & 0xC0C0_C0C0) >> 2;
        let plane = spread(seventh[place] as u32);
        let mut patch = 0;
        if tile.mask >> lane & 1 != 0 {
            let before = (tile.mask & ((1u32 << lane) - 1)).count_ones();
            patch = spread(patches[(tile.offset + before) as usize] as u32);
        }
        let restore = |low: u32, word: u32| {
            let a = low | plane << (6 - word) & 0x4040_4040;
            (a | (a & 0x4040_4040) << 1) ^ (patch << (7 - word) & 0x8080_8080)
        };
        let six = 0x3F3F_3F3F;
        put!(raw, place, Quad(restore(a & six, 0), restore(b & six, 1), restore(c & six, 2), restore(d, 3)));
    }
}
