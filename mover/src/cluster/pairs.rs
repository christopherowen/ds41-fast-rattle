//! What a ring of cables does otherwise than ranks at a switch. No rank there reaches the opposite one without help, so
//! `mover_ring::rounds` has shorter routes for some operations, and the kernels have to go along.

use super::Cluster;
use super::launches::{LOOKS, Parts, for_words, launch};
use crate::device::Stream;
use crate::error::Result;
use ds41_ring::pairs::LAST;
use ds41_ring::state::{BALANCE, op};
use mover_ring::rounds::{LAST_ROWS, ONE_PHASE, Route, route};

/// `kRingFlagRing4Paired`: the numbers of a band go to the partner first, and then sums to the other neighbour.
const IN_PAIRS: u32 = 1 << 4;
/// `kRing4PairedSegments`: the partner's numbers come in so many parts.
const PARTS: u32 = 2;

impl Cluster {
    /// How `bytes` of each rank go to the others.
    fn route(&self, op: u32, flags: u32, bytes: usize) -> Route {
        route(op, flags | BALANCE, bytes as u64, bytes > ONE_PHASE as usize, self.cables.get())
    }

    /// Whether the ranks add up a band of so many numbers of each in pairs: `ring4_paired_rs`.
    pub fn is_in_pairs(&self, values: usize) -> bool {
        self.route(op::PREFILL_SCATTER, 0, 4 * values) == Route::InPairs
    }

    /// The flags for a band of so many numbers of each rank: `prefill_rs_flags`.
    pub(super) fn flags_in_pairs(&self, values: usize) -> u32 {
        if self.is_in_pairs(values) { IN_PAIRS } else { 0 }
    }

    /// The flags for the last rows of each rank, which not all others read.
    pub(super) fn flags_of_last_rows(&self) -> u32 {
        if self.cables.get() { LAST_ROWS } else { 0 }
    }

    /// The partners, as they come one after the other, if each rank sends so many bytes to all. What goes around comes
    /// from the opposite rank first: `ring4_ag_unpack_peer`.
    pub(super) fn in_order(&self, flags: u32, bytes: usize) -> [u32; 3] {
        if self.goes_around(flags, bytes) { [1, 0, 2] } else { [0, 1, 2] }
    }

    pub(super) fn goes_around(&self, flags: u32, bytes: usize) -> bool {
        self.route(op::GATHER_BYTES, flags, bytes) == Route::Around
    }

    /// Adds the partner's numbers to those for the other neighbour, if the band goes in pairs. It is the one that was
    /// sent last or, with a slot, the one whose number is there. The ring's thread waits for these sums within that
    /// operation. So nothing that waits for it, or for a later one, may come before them on this stream.
    /// `launch_ring4_paired_forward`.
    pub(super) fn add_partners(&self, on: &Stream, values: usize, slot: Option<usize>, most: usize) -> Result<()> {
        if !self.is_in_pairs(values) {
            return Ok(());
        }
        let (n, band) = (values as u64, slot.map_or(LAST, |slot| slot as u32));
        let (Parts { control, state, slab }, blocks) = (self.parts()?, for_words(values / PARTS as usize, most));
        for part in 0..=PARTS {
            launch!(self, on, 1 x 32, pairs.prepare_wait_for_partner,
                wait_for_partner(&control, &state, n, part, band, LOOKS));
            if part < PARTS {
                launch!(self, on, blocks x 256, pairs.prepare_add_partner, add_partner(&state, &slab, n, part, band));
            }
        }
        Ok(())
    }
}
