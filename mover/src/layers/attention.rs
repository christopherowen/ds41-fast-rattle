//! The first half of a layer: each row reads the last 128 tokens of its slot, and compressed entries that stand for
//! older ones. `src/runtime/25_attention.cuh`, and those parts of `23_cqsp_comm.cuh` and `24_engram_kv_write.cuh` that
//! it calls.

mod back;
mod bounds;
mod entries;
mod few;
mod index;
mod search;
mod shared;
mod whole;

pub use bounds::Certified;
pub(crate) use few::{tp2_shard_mhc_enabled, tp2_shard_qkv_enabled};

use super::plan::sp_stride_for_world;
use super::{Form, Halves, Rows};
use crate::check;
use crate::device::{Device, Event, Stream};
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::long::mixes::of;
use crate::long::{TOP, plan::Batch};
use crate::memory::{Buffer, Fixed, Read};
use crate::model::{HEADS, HEAD_WIDTH, HIDDEN, QUERY, RANKS, SOURCES, heads_for_world};
use crate::pass::{Pass, Text};
use crate::slots::{Slots, TABLE};
use crate::tiles::GROUPS;
use crate::weights::{self, Chooser, Layer, Weights};
use few::Few;
use index::Chosen;
use search::{Asking, BLOCKS, Places, Search};
use std::ops::Range;

/// The numbers of a row that its queries are made of, those of all its queries or outputs, and what is halfway back to
/// the row.
const HEADS_ROW: usize = HEADS * HEAD_WIDTH;
const JOINED: usize = 8192;
/// What the scores are scaled by: one over the root of 512.
const SCORE: f32 = f32::from_bits(0x3d3504f3);

/// Per-rank attention sharding geometry for TP1–TP4, supporting BOTH replicated
/// (64-head / 8192 o_mid) and rank-sharded (e.g. TP2 32-head / 4096 o_mid) weight packs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shard {
    pub own_heads: usize,
    pub heads_row: usize,
    pub own_groups: usize,
    pub part: usize,
    pub up_head_start: usize,
    pub sink_head_start: usize,
    pub join_group_start: usize,
    pub out_columns: usize,
    pub out_col_start: usize,
}

impl Shard {
    pub(super) fn of(rank: usize, ranks: usize, own: &weights::Attention) -> Result<Self> {
        Self::from_dims(rank, ranks, own.up.weight.len(), own.sink.len(), own.join.weight.len(), own.out.weight.len())
    }

    fn from_dims(
        rank: usize, ranks: usize, up_weight_len: usize, sink_len: usize, join_weight_len: usize, out_weight_len: usize,
    ) -> Result<Self> {
        let own_heads = heads_for_world(rank, ranks)
            .ok_or_else(|| Error::new(format!("invalid attention (rank={rank}, ranks={ranks})")))?;
        let mut head_offset = 0usize;
        for r in 0..rank {
            head_offset += heads_for_world(r, ranks).unwrap_or(0);
        }
        let own_groups = own_heads / (HEADS / GROUPS);
        let group_offset = head_offset / (HEADS / GROUPS);
        let part = own_groups * (JOINED / GROUPS);
        let part_offset = group_offset * (JOINED / GROUPS);
        let heads_row = own_heads * HEAD_WIDTH;

        let up_rows = up_weight_len / QUERY;
        let up_head_start = if up_rows == HEADS * HEAD_WIDTH {
            head_offset
        } else {
            check!(
                up_rows == heads_row,
                "wq_b rows {up_rows} matches neither full {} nor sharded {heads_row}",
                HEADS * HEAD_WIDTH
            );
            0
        };

        let sink_head_start = if sink_len == HEADS {
            head_offset
        } else {
            check!(
                sink_len == own_heads,
                "attn_sink len {sink_len} matches neither full {HEADS} nor sharded {own_heads}"
            );
            0
        };

        let join_cols = HEADS / GROUPS * HEAD_WIDTH;
        let join_rows = join_weight_len / join_cols;
        let join_group_start = if join_rows == JOINED {
            group_offset
        } else {
            check!(
                join_rows == part,
                "wo_a rows {join_rows} matches neither full {JOINED} nor sharded {part}"
            );
            0
        };

        let out_total_cols = out_weight_len / HIDDEN;
        let (out_columns, out_col_start) = if out_total_cols == JOINED {
            (JOINED, part_offset)
        } else {
            check!(
                out_total_cols == part,
                "wo_b cols {out_total_cols} matches neither full {JOINED} nor sharded {part}"
            );
            (part, 0)
        };

        Ok(Self {
            own_heads,
            heads_row,
            own_groups,
            part,
            up_head_start,
            sink_head_start,
            join_group_start,
            out_columns,
            out_col_start,
        })
    }
}

/// What attention has on the GPU for itself, such as `d_q_local` and `d_comp_topk`.
pub struct Attention {
    /// How many entries each row has chosen, and among how many. They start at zero with the row's token.
    /// `d_comp_topk_n` and `d_cand_count`.
    pub chosen: Buffer<u32>,
    /// These entries, by their number in the slot. `d_comp_topk`.
    pub tops: Buffer<i32>,
    pub candidates: Buffer<u32>,
    /// Where these entries are in `Slots::entries`, for the own rows of a long prompt. A source finds them once for all
    /// layers up to the next one. `d_cqsp64_topk_phys`.
    pub found: Buffer<i32>,
    /// Which rows these are.
    holds: Option<Holds>,
    /// The blocks of eight entries that layer 20 has chosen for each row. `d_cand_blocks`.
    blocks: Buffer<i32>,
    /// Where these blocks are for the own rows of fourths, if no rank knows those of the others.
    own_blocks: Option<(usize, To)>,
    dealt: Dealt,
    search: Search,
    few: Few,
    /// When a rank's keys of the window are ready, and when it has those of all.
    ready: Event,
    arrived: Event,
    /// How fast the pairs of numbers at the end of a query turn with the position: 32 for the first two layers, and 32
    /// for all others. `d_rope_freqs`.
    pub speeds: Fixed<f32>,
}

/// What a rank has for its own rows if it has every fourth one: the slots and the positions of these, and what they
/// have chosen as long as the other ranks have rows of their own.
struct Dealt {
    /// `d_c4_slot_sp` and `d_c4_pos_sp`.
    slots: Buffer<u32>,
    positions: Buffer<u32>,
    /// `d_c4_local_topk`, `d_c4_local_topk_n`, `d_c4_cblk_sp` and `d_c4_ccnt_sp`.
    tops: Buffer<i32>,
    chosen: Buffer<u32>,
    blocks: Buffer<i32>,
    candidates: Buffer<u32>,
}

impl Dealt {
    fn new(device: &Device, most: usize) -> Result<Self> {
        Ok(Self {
            slots: device.zeros("d_c4_slot_sp", most)?,
            positions: device.zeros("d_c4_pos_sp", most)?,
            tops: device.zeros("d_c4_local_topk", most * TOP)?,
            chosen: device.zeros("d_c4_local_topk_n", most)?,
            blocks: device.zeros("d_c4_cblk_sp", most * BLOCKS)?,
            candidates: device.zeros("d_c4_ccnt_sp", most)?,
        })
    }
}

/// From which row on some rows have what they choose: in the buffers for all rows of a pass, or in those of `Dealt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum To {
    Pass(usize),
    Own(usize),
}

impl To {
    fn after(self, rows: usize) -> Self {
        match self {
            Self::Pass(at) => Self::Pass(at + rows),
            Self::Own(at) => Self::Own(at + rows),
        }
    }
}

/// Which rows know what they read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spread {
    /// Each rank knows it for all rows, by their number in the pass.
    All,
    /// Each knows it for a block, by the same numbers, or for every fourth row. These have numbers of their own: row
    /// `n` of the pass is the one at `n / 4`. Their slots and positions are in `Dealt`, from the first row of a layer.
    Blocks,
    Fourths,
}

/// For which rows `Attention::found` holds, and where the numbers of these entries are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Holds {
    spread: Spread,
    rows: Range<usize>,
    tops: To,
    /// Whether `found` has room for that many rows.
    is_found: bool,
}

/// Rows for which a layer chooses entries.
struct Choosing<'a> {
    chooser: &'a Chooser,
    layer: usize,
    /// How the rows that know their entries afterwards are counted, and which ones of these choose now.
    spread: Spread,
    rows: Range<usize>,
    /// Which rows are of the same slot, counted from the first one, and the most entries that one of them can read.
    texts: Vec<(usize, Range<usize>)>,
    entries: usize,
    /// Where the 1280 numbers of the queries are in `Rows::codes`, and which rows of `Rows::input` it is.
    codes: usize,
    input: usize,
    /// This rank, if the others have the same rows.
    together: Option<usize>,
    tops: To,
    blocks: To,
}

const SPEEDS: usize = 32;

/// `build_rope_freqs`. The first layers turn as the model was made for, and the others as `yarn` does for sixteen times
/// the positions: slow pairs turn sixteen times slower, fast ones as before, and in between there is a ramp.
fn speeds() -> [f32; 2 * SPEEDS] {
    const LONGER: f64 = 16.0;
    let (width, base, made_for) = (2.0 * SPEEDS as f64, 160000f64, 65536.0);
    // The pair that turns so many times over as many positions as the model was made for.
    let pair = |turns: f64| width * (made_for / (turns * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
    let (low, high) = (pair(32.0).floor().max(0.0), pair(1.0).ceil().min(width - 1.0));
    std::array::from_fn(|i| {
        let at = (i % SPEEDS) as f64;
        if i < SPEEDS {
            return (1.0 / 10000f64.powf(2.0 * at / width)) as f32;
        }
        let speed = 1.0 / base.powf(2.0 * at / width);
        let fast = 1.0 - ((at - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
        (speed / LONGER * (1.0 - fast) + speed * fast) as f32
    })
}

impl Attention {
    /// Fixed allocations used only from row zero during TP2 decode.
    pub(crate) fn loan_buffers(&self) -> [(&Buffer<i32>, usize); 4] {
        [(&self.tops, TOP), (&self.blocks, BLOCKS), (&self.dealt.tops, TOP), (&self.dealt.blocks, BLOCKS)]
    }

    pub fn new<E>(device: &Device, on: On<'_>, weights: &Weights<E>, most: usize) -> Result<Self> {
        let most = (most + 3).next_multiple_of(4);
        let found_rows = if weights.ranks >= 2 { sp_stride_for_world(weights.ranks, most) } else { most / RANKS };
        Ok(Self {
            few: Few::new(device, on, weights)?,
            chosen: device.zeros("d_comp_topk_n", most)?,
            tops: device.zeros("d_comp_topk", most * TOP)?,
            candidates: device.zeros("d_cand_count", most)?,
            found: device.zeros("d_cqsp64_topk_phys", found_rows * TOP)?,
            holds: None,
            blocks: device.zeros("d_cand_blocks", most * BLOCKS)?,
            own_blocks: None,
            dealt: Dealt::new(device, most / RANKS)?,
            search: Search::new(device)?,
            ready: device.event("pp_ev_kv_ready")?,
            arrived: device.event("pp_ev_kv_done")?,
            speeds: device.fixed("d_rope_freqs", &speeds())?,
        })
    }

    /// The speeds of a layer.
    pub fn speeds_of(&self, on: &Stream, layer: usize) -> Result<Read<'_, f32>> {
        speeds_of(&self.speeds, on, layer)
    }

    /// Where the slots and the positions of rows are.
    fn places<'a>(&'a self, spread: Spread, pass: &'a Pass) -> Places<'a> {
        match spread {
            Spread::Fourths => Places::Own { slots: &self.dealt.slots, positions: &self.dealt.positions },
            _ => Places::Pass(pass),
        }
    }

    /// Which rows have their entries in `found`, for a pass that goes on after others have used it. It has to keep
    /// what is in the buffers itself.
    pub fn take_holds(&mut self) -> Option<Holds> {
        self.holds.take()
    }

    pub fn put_holds(&mut self, holds: Option<Holds>) {
        self.holds = holds;
    }

    /// Chooses up to 512 entries for each of some rows, and leaves their numbers at `Choosing::tops`.
    fn choose(
        &mut self, on: On<'_>, asks: &Choosing<'_>, slots: &mut Slots, pass: &Pass, rows: &mut Rows,
    ) -> Result<()> {
        let Self { chosen, tops, candidates, blocks, dealt, search, speeds, .. } = self;
        let places = match asks.spread {
            Spread::Fourths => Places::Own { slots: &dealt.slots, positions: &dealt.positions },
            _ => Places::Pass(pass),
        };
        let (tops, counts, at) = match asks.tops {
            To::Pass(at) => (tops, chosen, at),
            To::Own(at) => (&mut dealt.tops, &mut dealt.chosen, at),
        };
        let (blocks, block_counts, blocks_at) = match asks.blocks {
            To::Pass(at) => (blocks, candidates, at),
            To::Own(at) => (&mut dealt.blocks, &mut dealt.candidates, at),
        };
        let mut to = Chosen { tops, counts, at, blocks, block_counts, blocks_at };
        if asks.entries <= TOP {
            return index::all_of(on, places.positions(on.stream, asks.rows.clone())?, asks.layer, &mut to);
        }
        let speeds = speeds_of(speeds, on.stream, asks.layer)?;
        let queries = index::ask(on, asks, None, places, &speeds, rows)?;
        let asking = Asking {
            places,
            rows: asks.rows.clone(),
            texts: &asks.texts,
            queries,
            layer: asks.layer,
            source: source_for(asks.layer).unwrap_or(0),
            entries: asks.entries,
            together: asks.together,
        };
        search.prompts(on, &asking, slots, rows, &mut to)
    }

    /// Finds the chosen entries of some rows in `Slots::entries`, for this layer and those after it, which know these
    /// rows as `rows`.
    #[allow(clippy::too_many_arguments)]
    fn find(
        &mut self, on: On<'_>, layer: usize, spread: Spread, which: Range<usize>, rows: Range<usize>, tops: To,
        slots: &Slots, pass: &Pass,
    ) -> Result<()> {
        let room = which.len() * TOP;
        let is_found = room <= self.found.len();
        self.holds = Some(Holds { spread, rows, tops, is_found });
        if is_found { self.find_at(on, layer, spread, which, tops, 0..room, slots, pass) } else { Ok(()) }
    }

    #[allow(clippy::too_many_arguments)]
    fn find_at(
        &mut self, on: On<'_>, layer: usize, spread: Spread, which: Range<usize>, tops: To, places: Range<usize>,
        slots: &Slots, pass: &Pass,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (m, to, program) = (which.len(), places, &kernels.attention.find_entries);
        let Self { chosen, tops: all_tops, dealt, found, .. } = self;
        let (all_tops, counts, at) = match tops {
            To::Pass(at) => (&*all_tops, &*chosen, at..at + m),
            To::Own(at) => (&dealt.tops, &dealt.chosen, at..at + m),
        };
        let places = match spread {
            Spread::Fourths => Places::Own { slots: &dealt.slots, positions: &dealt.positions },
            _ => Places::Pass(pass),
        };
        program.find_entries(
            stream,
            &*kernels.one(m, 256, |shape| program.prepare_find_entries(shape))?,
            &*stream.read(all_tops, of(&at, TOP))?,
            &*stream.read(counts, at)?.of()?,
            &*places.slots(stream, which)?,
            &*stream.read(&slots.tables, ..)?,
            &mut *stream.write(found, to)?,
            source_for(layer).unwrap_or(0) as u32,
            TABLE as u32,
        )?;
        Ok(())
    }

    /// Where rows have the numbers of their entries, and the rows of `found` that have the entries themselves, if the
    /// last rows that chose had them too, and were spread in the same way.
    fn known(&self, spread: Spread, rows: &Range<usize>) -> (To, Option<Range<usize>>) {
        let holds = self.holds.as_ref().filter(|holds| holds.spread == spread);
        match holds.filter(|holds| holds.rows.start <= rows.start && rows.end <= holds.rows.end) {
            Some(holds) => {
                let first = rows.start - holds.rows.start;
                (holds.tops.after(first), holds.is_found.then(|| first..first + rows.len()))
            }
            None => (To::Pass(rows.start), None),
        }
    }

    /// The numbers of the entries of so many rows, and how many each has.
    fn best(&self, on: &Stream, at: To, rows: usize) -> Result<(Read<'_, i32>, Read<'_, i32>)> {
        let (tops, counts, at) = match at {
            To::Pass(at) => (&self.tops, &self.chosen, at..at + rows),
            To::Own(at) => (&self.dealt.tops, &self.dealt.chosen, at..at + rows),
        };
        Ok((on.read(tops, of(&at, TOP))?, on.read(counts, at)?.of()?))
    }

    /// A source layer of a long prompt makes entries of a batch, whose rows are in `rows.input`. Each rank makes those
    /// of its own rows, and the ring takes them to the others on `side.comm`. `run_kv_source_write` of
    /// `24_engram_kv_write.cuh`.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_batch<E>(
        &self, on: On<'_>, layer: &Layer<E>, number: usize, batch: &Batch, slots: &mut Slots, pass: &mut Pass,
        rows: &mut Rows,
    ) -> Result<()> {
        let (all, own) = (batch.rows.clone(), batch.own.start);
        self.compress_shared(on, layer, number, all, batch.rank, own, true, slots, pass, rows)
    }

    /// The own rows of a batch of a long prompt choose their entries in a source layer, and find them. Nobody else
    /// needs these. The part of `run_mb_cqsp64_attn_mhc_router_pack` for `is_index_source_layer`.
    #[allow(clippy::too_many_arguments)]
    pub fn choose_batch(
        &mut self, on: On<'_>, chooser: &Chooser, number: usize, batch: &Batch, slots: &mut Slots, pass: &Pass,
        rows: &mut Rows,
    ) -> Result<()> {
        let (own, to) = (batch.own.clone(), To::Pass(batch.own.start));
        let texts = pass.texts(own.clone());
        let asks = Choosing {
            chooser,
            layer: number,
            spread: Spread::Blocks,
            rows: own.clone(),
            // Every rank knows as much of the pages then.
            entries: index::entries(&pass.texts(batch.rows.clone()), number),
            texts: from_zero(texts, own.start),
            codes: batch.codes(QUERY).start,
            input: own.start,
            together: None,
            tops: to,
            blocks: to,
        };
        self.choose(on, &asks, slots, pass, rows)?;
        // Both batches find theirs in the same buffer, and each knows where. No layer of another form reads them.
        self.holds = None;
        self.find_at(on, number, Spread::Blocks, own, to, of(&batch.packed, TOP), slots, pass)
    }

    /// Reads `rows.codes` with `rows.scales`, and leaves the sum over all ranks in `rows.output`.
    /// `run_attention_sublayer`.
    pub fn run<E>(
        &mut self, on: On<'_>, half: Halves, weights: &Weights<E>, slots: &mut Slots, pass: &mut Pass, rows: &mut Rows,
    ) -> Result<()> {
        match half.form {
            Form::Many => self.run_whole(on, half, weights, slots, pass, rows),
            Form::Blocks | Form::Fourths => self.run_shared(on, half, weights, slots, pass, rows),
            form => Err(Error::new(format!("rows in {form:?} have attention of their own"))),
        }
    }

    /// Allocates transient per-chunk `found`/`chosen` buffers matching `self`'s exact capacities (`16.06 MiB` @ 16K TP2).
    pub(crate) fn new_layer_major_state(&self, device: &Device) -> Result<LayerMajorAttnState> {
        Ok(LayerMajorAttnState {
            found: device.zeros("d_lm_cqsp64_topk_phys", self.found.len())?,
            chosen: device.zeros("d_lm_comp_topk_n", self.chosen.len())?,
            holds: None,
        })
    }

    /// `O(1)` pointer swap of `found`, `chosen`, and `holds` between Chunk 0 and Chunk 1 (`0` bytes copied).
    pub(crate) fn swap_layer_major_state(&mut self, other: &mut LayerMajorAttnState) {
        std::mem::swap(&mut self.found, &mut other.found);
        std::mem::swap(&mut self.chosen, &mut other.chosen);
        std::mem::swap(&mut self.holds, &mut other.holds);
    }

    /// Compresses some rows of the pass for all layers from `TRIMS` on, whatever these go on with. This rank has its
    /// own ones in `input`: all, or a block if they are in blocks. `run_kv_source_write` of layer 20.
    #[allow(clippy::too_many_arguments)]
    pub fn compress<E>(
        &mut self, on: On<'_>, which: Range<usize>, form: Form, weights: &Weights<E>, slots: &mut Slots,
        pass: &mut Pass, rows: &mut Rows,
    ) -> Result<()> {
        const TRIMS: usize = super::plan::TRIMS;
        let layer = &weights.layers[TRIMS];
        if form != Form::Many {
            let input = super::plan::own(form, weights.rank, which.start, which.end).start;
            return self.compress_shared(on, layer, TRIMS, which, weights.rank, input, false, slots, pass, rows);
        }
        let input = which.start;
        self.compress_whole(on, layer, TRIMS, which, input, slots, pass, rows)
    }
}

/// Transient `found` + `chosen` + `holds` state (`16.06 MiB` at `16K` TP2) swapped in `O(1)` (`0 B` copy)
/// between Chunk 0 and Chunk 1 across `L0..L19` under TP2 2×16K Layer-Major Prefill and freed at Layer 19 exit.
pub(crate) struct LayerMajorAttnState {
    found: Buffer<i32>,
    chosen: Buffer<u32>,
    holds: Option<Holds>,
}

/// The number of the last source up to a layer. The first layers have no compressed entries yet.
fn source_for(layer: usize) -> Option<usize> {
    SOURCES.iter().rposition(|&source| source <= layer)
}

/// Rows of slots, counted from a row of the pass.
fn from_zero(texts: Vec<Text>, start: usize) -> Vec<(usize, Range<usize>)> {
    texts.into_iter().map(|text| (text.slot, text.rows.start - start..text.rows.end - start)).collect()
}

fn speeds_of<'a>(speeds: &'a Fixed<f32>, on: &Stream, layer: usize) -> Result<Read<'a, f32>> {
    on.read(speeds, if layer < SOURCES[0] { 0..SPEEDS } else { SPEEDS..2 * SPEEDS })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_geometry_replicated_and_sharded_tp1_to_tp4() {
        let join_cols = (HEADS / GROUPS) * HEAD_WIDTH;
        // TP2 sharded (Odin + Mimir live pack): 32 heads, wq_b [16384, 1280], sink [32], wo_a [4096, 4096], wo_b [5120, 4096].
        for rank in 0..2 {
            let s = Shard::from_dims(rank, 2, 16384 * QUERY, 32, 4096 * join_cols, HIDDEN * 4096).unwrap();
            assert_eq!(s.own_heads, 32);
            assert_eq!(s.heads_row, 16384);
            assert_eq!(s.own_groups, 4);
            assert_eq!(s.part, 4096);
            assert_eq!(s.up_head_start, 0);
            assert_eq!(s.sink_head_start, 0);
            assert_eq!(s.join_group_start, 0);
            assert_eq!(s.out_columns, 4096);
            assert_eq!(s.out_col_start, 0);
        }
        // TP2 replicated: 64 heads in pack, rank 1 slices offsets 32 / 4 / 4096.
        let r1 = Shard::from_dims(1, 2, HEADS * HEAD_WIDTH * QUERY, HEADS, JOINED * join_cols, HIDDEN * JOINED).unwrap();
        assert_eq!((r1.own_heads, r1.up_head_start, r1.sink_head_start, r1.join_group_start, r1.out_columns, r1.out_col_start),
            (32, 32, 32, 4, 8192, 4096));
        // TP4 replicated: bit-identical to original TP4 offsets.
        for rank in 0..4 {
            let s = Shard::from_dims(rank, 4, HEADS * HEAD_WIDTH * QUERY, HEADS, JOINED * join_cols, HIDDEN * JOINED).unwrap();
            assert_eq!((s.own_heads, s.part, s.up_head_start, s.sink_head_start, s.join_group_start, s.out_columns, s.out_col_start),
                (16, 2048, rank * 16, rank * 16, rank * 2, 8192, rank * 2048));
        }
        // TP3 sharded: 24, 24, 16 heads.
        let tp3_r2 = Shard::from_dims(2, 3, 16 * HEAD_WIDTH * QUERY, 16, 2048 * join_cols, HIDDEN * 2048).unwrap();
        assert_eq!((tp3_r2.own_heads, tp3_r2.own_groups, tp3_r2.part, tp3_r2.out_columns), (16, 2, 2048, 2048));
        // Invalid pack dimension fails closed.
        assert!(Shard::from_dims(0, 2, 1234 * QUERY, 32, 4096 * join_cols, HIDDEN * 4096).is_err());
    }
}
