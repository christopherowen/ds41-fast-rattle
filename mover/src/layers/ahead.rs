//! What the kernels that wait for the ring read into the GPU's L2 cache until the sum is there: the weights that the
//! next half of a layer begins with. It changes no number, only when these are at hand. `arm_next_layer_wait_l2pf` of
//! `26_moe.cuh`, and the end of `run_attention_sublayer`.

use crate::error::Result;
use crate::kernels::On;
use crate::memory::Fixed;
use crate::model::{ENGRAM_LAYERS, HIDDEN, RANKS};
use crate::weights::{Layer, Weights};
use std::ops::Range;

/// With more rows, what is read ahead would push out of the cache what is still needed.
const MOST: usize = 42;
/// The most bytes of one part. `kSpanCapBytes`.
const PART: usize = 8 << 20;
/// Up to so many rows, the next layer begins with quarters of two matrices only. `kW1QkvMaxM`.
const QUARTERS: usize = 8;
/// From so many rows on, there is time for a third part. `kW1TailMinM`.
const THIRD: usize = 4;
/// How much that is, and how much of the head's first matrix. `kW1TailBytes` and `kHeadHintBytes`.
const END: usize = 6 << 20;
const HEAD: usize = 5_000_000;
/// Eight rows of that matrix, which are packed together. `kTileBytes`.
const HEAD_TILE: usize = 23040;
/// For so many rows the ring goes on reading after the sum, for so long. `kW1PostMinM` and `kPostBudgetNs`.
const GOES_ON: Range<usize> = 17..33;
const NANOSECONDS: u32 = 60_000;

/// Before the sum of attention's output: how experts are chosen, and the shared matrix.
pub fn before_forward<E>(on: On<'_>, layer: &Layer<E>, rows: usize) -> Result<()> {
    let (stream, weights) = (on.stream, &layer.forward);
    if rows > MOST {
        return Ok(());
    }
    on.ring.read_ahead(&stream.read(&weights.gate, ..)?.of()?, Some(&stream.read(&weights.shared.w1.weight, ..)?))
}

/// Before the sum of the experts' output: what attention in layer `next` makes the queries and keys with, or the head.
pub fn before_next<E>(on: On<'_>, weights: &Weights<E>, next: usize, rows: usize) -> Result<()> {
    before_next_for_world(on, weights, next, rows, true)
}

/// World-size-aware variant of `before_next` supporting TP2/TP3 local Q+KV attention weights (`down` + `keys`)
/// and optional Engram presence (`engram_active`).
pub fn before_next_for_world<E>(
    on: On<'_>, weights: &Weights<E>, next: usize, rows: usize, engram_active: bool,
) -> Result<()> {
    let On { stream, ring, .. } = on;
    if rows > MOST {
        return Ok(());
    }
    let has_third = (THIRD..=QUARTERS).contains(&rows);
    let Some(layer) = weights.layers.get(next) else {
        if has_third {
            let head_len = (HEAD / HEAD_TILE * HEAD_TILE / 2).min(weights.packed_head.coarse.len());
            let head = stream.read(&weights.packed_head.coarse, ..head_len)?;
            return ring.read_ahead(&head.of()?, None);
        }
        return Ok(());
    };
    let (down, up, keys) = (&layer.attention.down.weight, &layer.attention.up.weight, &layer.attention.keys.weight);
    // On TP4 (`ranks == RANKS`), Q+KV is quarter-sharded; on TP2/TP3, `run_few_for_world` runs local Q+KV
    // reading full `down` (`6.55 MiB <= 8 MiB PART`) and `keys` (`2.62 MiB`).
    let slice_qkv = |matrix: &Fixed<u8>| {
        if weights.ranks == RANKS {
            let bytes = matrix.len() / RANKS;
            weights.rank * bytes..(weights.rank + 1) * bytes
        } else {
            0..matrix.len().min(PART)
        }
    };
    let own_up = {
        let ranks = weights.ranks.max(1);
        let bytes = up.len() / ranks;
        weights.rank * bytes..((weights.rank + 1) * bytes).min(up.len())
    };
    let down = stream.read(down, slice_qkv(down))?;
    if rows > QUARTERS {
        ring.read_ahead(&down, Some(&stream.read(up, own_up.start..own_up.end.min(own_up.start + PART))?))?;
        // A graph waits for these reads at its end, so they don't go on into the next one.
        return if GOES_ON.contains(&rows) && (!engram_active || layer.engram.is_none()) {
            ring.read_after(NANOSECONDS)
        } else {
            Ok(())
        };
    }
    let keys = stream.read(keys, slice_qkv(keys))?;
    match &layer.engram {
        // The rows for layer 14 are made beside the layers before it.
        Some(engram) if engram_active && has_third && next == ENGRAM_LAYERS[0] => {
            let (table, row) = (&engram.table.weight, crate::engram::LOOKED);
            let ranks = weights.ranks.max(1);
            let bytes = table.len() / ranks;
            let from = weights.rank * bytes;
            let len = (PART / row * row).min(table.len().saturating_sub(from));
            ring.read_ahead(&stream.read(table, from..from + len)?, Some(&down))?;
            ring.read_ahead_too(&keys)
        }
        _ => {
            ring.read_ahead(&down, Some(&keys))?;
            if has_third {
                let row = 4 * HIDDEN / 16;
                let tail = (END / row * row).min(own_up.len());
                ring.read_ahead_too(&stream.read(up, own_up.end - tail..own_up.end)?)?;
            }
            Ok(())
        }
    }
}
