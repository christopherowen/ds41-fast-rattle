//! What the layers of a pass have in common. `src/runtime/27_layer_forward.cuh`.

mod ahead;
pub mod attention;
pub mod experts;
pub mod mixes;
pub mod plan;
pub mod shared;

use crate::device::{Device, Event};
use crate::digests::Digests;
use crate::digests::dump::dump;
use crate::engram::{Engram, MADE};
use crate::error::Result;
use crate::kernels::On;
use crate::long::Long;
use crate::memory::Buffer;
use crate::model::{HIDDEN, RANKS, SCALED};
use crate::pass::Pass;
use crate::products::Large;
use crate::slots::Slots;
use crate::weights::{Layer, Weights};
use crate::work::LONGEST;
use std::ops::Range;
use attention::Attention;
use experts::Experts;
use mixes::{Half, PARTED};
pub use plan::{Form, Halves};

/// Up to so many rows of a decode pass, `Attention` finds its own mixes, which the ranks share. `kMaxRows` of
/// `include/ds41_mhc_sharded.hpp`.
pub const SHARES_MIXES: usize = 8;
/// The smallest epsilon of the norms. `kRmsNormEps`.
pub const EPSILON: f32 = 1e-20;

/// The rows of a pass on their way through the layers. The buffers have the names that ds41-fast gives them.
pub struct Rows {
    /// The four streams of each row, and where the next ones go. They change places after each half of a layer.
    /// `d_h4_a` and `d_h4_b`.
    pub streams: Buffer<u16>,
    pub next: Buffer<u16>,
    /// How the four are weighed for what comes next, and for what comes after that. `d_pre_mix_a` and `d_pre_mix_b`.
    pub weighed: Buffer<f32>,
    pub next_weighed: Buffer<f32>,
    /// The 24 numbers of a row from which its mixes are made, and these in 40 parts each, for up to `PARTED` rows.
    /// `d_hc_mixes` and `d_mhc_split_scratch`.
    pub mixes: Buffer<f32>,
    pub parts: Buffer<f32>,
    /// Whether the kernel that made the input of the next half has found these numbers of its mixes too.
    pub projected: bool,
    /// In decode passes another stream makes the mixes. `d_mhc_arrive_ctr` counts its blocks. The events say that the
    /// streams are there, and that the mixes of each `Half` are: `ev_mhc_fork`, `ev_mhc_join_attn` and
    /// `ev_mhc_join_ffn`.
    pub arrived: Buffer<u32>,
    pub fork: Event,
    pub mixed: [Event; 2],
    /// What each stream gets of the output of half a layer, and of each other stream. `d_hc_post` and `d_hc_comb`.
    pub shares: Buffer<f32>,
    pub crossed: Buffer<f32>,
    /// Which part of these two is attention's in a layer of `Form::Fourths`, 0 or 1. `attn_hc_bank`.
    pub turn: usize,
    /// One over the root mean square of a row's streams, and of its next ones. `d_mhc_rsqrt` and `d_mhc_rsqrt_b`.
    pub scale: Buffer<f32>,
    pub next_scale: Buffer<f32>,
    /// What goes into half a layer: rows in bf16, and in fp8 with a scale for each 32 numbers. `d_x_norm`,
    /// `d_act_fp8` and `d_act_scale`.
    pub input: Buffer<u16>,
    pub codes: Buffer<u8>,
    pub scales: Buffer<u8>,
    /// What comes out of it, in f32, or in bf16 in the first half of the bytes. `d_sub_out`.
    pub output: Buffer<f32>,
    /// The same in bf16 for the own rows of a long prompt, those of its first batch and then those of the second: of
    /// attention, and of the experts. `d_sub_out_bf16` and `d_sub_out_band_bf16`.
    pub attended: Buffer<u16>,
    pub made: Buffer<u16>,
    /// What the ring's kernels of `sum_and_go_on` keep for themselves. `d_pdl_epilogue_scratch`.
    pub scratch: Buffer<u8>,
    /// A quarter of what a few rows get, which this rank makes, and those of all ranks. `d_sharded_ag_tx` and
    /// `d_sharded_ag_buf`.
    pub quarter: Buffer<u16>,
    pub quarters: Buffer<u16>,
    /// What attention, the Engram and the experts take turns with. None of them finds anything in it. In the original
    /// each of them has its own names for parts of it: `ds41_scratch_arena.hpp`. The first is `d_q_local`.
    pub shared: Buffer<u8>,
    /// Which six experts each row of a decode pass got in the layers `ROUTED`, one layer after the other, with room for
    /// `ROUTES` rows each. Rank 0 only keeps them for up to so many rows. `d_tetris_eids`.
    pub routes: Buffer<u16>,
    /// What multiplies more rows than the kernels here do.
    pub large: Large,
    /// Only the program `digests` has it, and `traced` if it is asked to.
    pub digests: Option<Digests>,
}

/// The layers whose experts the engine gets to know, and of how many rows. `kTapLayers` and `kMaxTetrisM`.
pub const ROUTED: [usize; 4] = [8, 16, 24, 36];
pub const ROUTES: usize = 64;

/// What attention has in `Rows::shared` for each row, as it needs the most: the heads' queries and outputs, the halfway
/// points on the way back to a row and to the queries, a row's own key and value, and what it searches the index with.
const SHARED_ROW: usize = 32768 + 4096 + 2560 + 1024 + 8192 + 2176 + 128;
/// Where the parts of attention for the last ones of these start, for each row that there is room for.
/// `d_o_mid_local`, `d_qr` and `d_kv_win_cur`, and before them `d_o_local`, which only has a part of the outputs.
pub const SHARED_OUTPUTS: usize = 16384;
pub const SHARED_JOINED: usize = 32768;
pub const SHARED_QUERIES: usize = SHARED_JOINED + 4096;
pub const SHARED_KEYS: usize = SHARED_QUERIES + 2560;
/// What compresses the keys starts here, and later what searches: `d_comp_ckv`, `d_iq` and `d_flash_split_o`.
pub const SHARED_SEARCH: usize = SHARED_KEYS + 1024;
/// How well each entry of the longest text fits to 16 rows, and the best of each eight entries.
const SHARED_SCORES: usize = 16 * LONGEST as usize * 4 * 9 / 8;

/// Where the search writes these down, in `Rows::shared`. `d_lctx_ord_scores` and `d_lctx_blk_max`.
#[derive(Clone)]
pub struct Scores {
    pub all: Range<usize>,
    pub maxima: Range<usize>,
}

impl Scores {
    pub fn of(rows: &Rows) -> Self {
        let start = rows.scale.len() * SHARED_ROW;
        let split = start + SHARED_SCORES / 9 * 8;
        Self { all: start..split, maxima: split..start + SHARED_SCORES }
    }
}

impl Rows {
    /// What goes into half a layer, and how its output goes into the streams.
    pub fn dump_halfway(
        &self, on: On<'_>, half: &str, (rows, kept): (usize, usize), [first, mixes]: [usize; 2],
    ) -> Result<()> {
        let (stream, all) = (on.stream, first..first + rows);
        let of = |range: &Range<usize>, each: usize| range.start * each..range.end * each;
        let mixes = mixes..mixes + kept;
        dump(stream, &format!("{half}-codes"), &*stream.read(&self.codes, of(&all, HIDDEN))?)?;
        dump(stream, &format!("{half}-scales"), &*stream.read(&self.scales, of(&all, HIDDEN / SCALED))?)?;
        dump(stream, &format!("{half}-x"), &*stream.read(&self.input, of(&all, HIDDEN))?)?;
        let streams = if half == "in" { &self.streams } else { &self.next };
        dump(stream, &format!("{half}-streams"), &*stream.read(streams, of(&all, 4 * HIDDEN))?)?;
        dump(stream, &format!("{half}-post"), &*stream.read(&self.shares, of(&mixes, 4))?)?;
        dump(stream, &format!("{half}-comb"), &*stream.read(&self.crossed, of(&mixes, 16))?)
    }

    /// For passes of up to `most` rows. The original adds up to three rows to some passes, so that each rank has as
    /// many, and has eight more in `d_h4_b`.
    pub fn new(device: &Device, on: On<'_>, weights: &Weights, most: usize) -> Result<Self> {
        let large = Large::new(device, on, weights, most)?;
        let most = (most + 3).next_multiple_of(4);
        Ok(Self {
            large,
            digests: None,
            streams: device.zeros("d_h4_a", most * 4 * HIDDEN)?,
            next: device.zeros("d_h4_b", (most + 8) * 4 * HIDDEN)?,
            weighed: device.zeros("d_pre_mix_a", most * 4)?,
            routes: device.zeros("d_tetris_eids", ROUTED.len() * ROUTES * 6)?,
            next_weighed: device.zeros("d_pre_mix_b", most * 4)?,
            mixes: device.zeros("d_hc_mixes", most * 24)?,
            parts: device.zeros("d_mhc_split_scratch", 1 << 17)?,
            projected: false,
            arrived: device.zeros("d_mhc_arrive_ctr", 32)?,
            fork: device.event("ev_mhc_fork")?,
            mixed: [device.event("ev_mhc_join_attn")?, device.event("ev_mhc_join_ffn")?],
            scratch: device.zeros("d_pdl_epilogue_scratch", 31872)?,
            shares: device.zeros("d_hc_post", most * 4)?,
            crossed: device.zeros("d_hc_comb", most * 16)?,
            turn: 0,
            scale: device.zeros("d_mhc_rsqrt", most)?,
            next_scale: device.zeros("d_mhc_rsqrt_b", most)?,
            input: device.zeros("d_x_norm", most * HIDDEN)?,
            output: device.zeros("d_sub_out", most * HIDDEN)?,
            attended: device.zeros("d_sub_out_bf16", (most + 3) / RANKS * HIDDEN)?,
            made: device.zeros("d_sub_out_band_bf16", (most + 3) / RANKS * HIDDEN)?,
            // Attention joins heads here, which are wider than a row.
            codes: device.zeros("d_act_fp8", most * 8192)?,
            scales: device.zeros("d_act_scale", most * 256)?,
            quarter: device.zeros("d_sharded_ag_tx", plan::FEW * MADE / RANKS)?,
            quarters: device.zeros("d_sharded_ag_buf", plan::FEW * MADE)?,
            shared: device.zeros("d_q_local", most * SHARED_ROW + SHARED_SCORES)?,
        })
    }
}

/// The buffers of all layers.
pub struct Layers {
    pub rows: Rows,
    pub attention: Attention,
    pub experts: Experts,
    pub long: Long,
}

impl Layers {
    pub fn new(device: &Device, on: On<'_>, weights: &Weights, most: usize) -> Result<Self> {
        let mut rows = Rows::new(device, on, weights, most)?;
        device.settle()?;
        Large::warm(on, weights, &mut rows)?;
        Ok(Self {
            rows,
            attention: Attention::new(device, on, weights, most)?,
            experts: Experts::new(device, on, weights, most)?,
            long: Long::new(device, most)?,
        })
    }

    /// One layer. `forward_single_layer_impl`.
    pub fn run(
        &mut self, on: On<'_>, half: Halves, weights: &Weights, slots: &mut Slots, pass: &mut Pass, engram: &mut Engram,
    ) -> Result<()> {
        if half.form == Form::Two {
            return self.run_two(on, half, weights, slots, pass, engram);
        }
        let (number, count, kept) = (half.layer, half.rows(), half.kept());
        let (rows, layer) = (&mut self.rows, &weights.layers[number]);
        crate::digests::dump::layer(number);
        if layer.engram.is_some() {
            engram.run(on, half, weights, pass.images(), rows)?;
        }
        if half.form == Form::Few {
            return self.run_few(on, half, weights, slots, pass);
        }
        if half.form != Form::Many {
            return self.run_shared(on, half, weights, slots, pass);
        }
        let parted = half.is_parted();
        let whole = |layer: &Layer| layer.chooser.is_some();
        if half.starts && parted {
            rows.start(on, &layer.attention_mix, count, whole(layer))?;
        } else if half.starts {
            rows.start_wide(on, &layer.attention_mix, half.from, count, whole(layer))?;
        }
        if rows.projected && kept > 0 {
            rows.balance(on, &layer.attention_mix, half.first - half.from, 0, kept, false)?;
        } else if !parted && kept > 0 {
            rows.share(on, &layer.attention_mix, count, kept)?;
        }
        rows.dump_halfway(on, "in", (count, kept), [0, 0])?;
        self.attention.run(on, half, weights, slots, pass, rows)?;
        dump(on.stream, "attended", &*on.stream.read(&rows.output, ..kept * HIDDEN)?)?;
        if kept == 0 {
            return Ok(());
        }
        if parted {
            rows.go_on(on, &layer.forward_mix, count, true)?;
            self.experts.run(on, half, weights, pass.images(), rows)?;
        } else {
            rows.go_on_wide(on, &layer.forward_mix, half.first, 0, kept, true)?;
            rows.balance(on, &layer.forward_mix, 0, half.first, kept, false)?;
            rows.dump_halfway(on, "mid", (kept, kept), [0, half.first])?;
            self.experts.run(on, half, weights, pass.images(), rows)?;
        }
        dump(on.stream, "made", &*on.stream.read(&rows.output, ..kept * HIDDEN)?)?;
        if !half.goes_on {
            return rows.update(on, half.first, kept);
        }
        let next = &weights.layers[number + 1];
        if parted {
            rows.go_on(on, &next.attention_mix, count, whole(next))
        } else {
            rows.go_on_wide(on, &next.attention_mix, 0, half.first, kept, whole(next))
        }
    }

    /// The same for slots that write. The kernels that wait for the ring put the sums into the streams.
    fn run_few(
        &mut self, on: On<'_>, half: Halves, weights: &Weights, slots: &mut Slots, pass: &mut Pass,
    ) -> Result<()> {
        let (number, count, rows, layer) = (half.layer, half.rows(), &mut self.rows, &weights.layers[half.layer]);
        if half.starts {
            rows.start_few(on, &layer.attention_mix, count)?;
        }
        let sent = self.attention.run_few(on, half, weights, slots, pass, rows)?;
        ahead::before_forward(on, layer, count)?;
        rows.sum_and_go_on(on, &layer.forward_mix, Half::Attention, count, sent)?;
        rows.share_beside(on, &layer.forward_mix, Half::Forward, false, count)?;
        let sent = self.experts.run_few(on, half, weights, rows)?;
        ahead::before_next(on, weights, number + 1, count)?;
        if half.goes_on {
            let mix = &weights.layers[number + 1].attention_mix;
            return rows.sum_and_go_on(on, mix, Half::Forward, count, sent);
        }
        rows.sum(on, Half::Forward, count, sent)?;
        rows.update(on, 0, count)
    }
}
