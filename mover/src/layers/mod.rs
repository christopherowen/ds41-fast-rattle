//! What the layers of a pass have in common. `src/runtime/27_layer_forward.cuh`.

pub mod attention;
pub mod experts;
pub mod mixes;
pub mod plan;

use crate::device::Device;
use crate::engram::{Engram, MADE};
use crate::error::Result;
use crate::kernels::On;
use crate::memory::Buffer;
use crate::model::{HIDDEN, RANKS};
use crate::not_ported;
use crate::pass::Pass;
use crate::slots::Slots;
use crate::weights::{Layer, Weights};
use crate::work::LONGEST;
use attention::Attention;
use experts::Experts;
pub use plan::{Form, Halves};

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
    /// What each stream gets of the output of half a layer, and of each other stream. `d_hc_post` and `d_hc_comb`.
    pub shares: Buffer<f32>,
    pub crossed: Buffer<f32>,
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
    /// What the ring's kernels of `sum_and_go_on` keep for themselves. `d_pdl_epilogue_scratch`.
    pub scratch: Buffer<u8>,
    /// A quarter of what a few rows get, which this rank makes, and those of all ranks. `d_sharded_ag_tx` and
    /// `d_sharded_ag_buf`.
    pub quarter: Buffer<u16>,
    pub quarters: Buffer<u16>,
    /// What attention, the Engram and the experts take turns with. None of them finds anything in it. In the original
    /// each of them has its own names for parts of it: `ds41_scratch_arena.hpp`. The first is `d_q_local`.
    pub shared: Buffer<u8>,
}

/// What attention has in `Rows::shared` for each row, as it needs the most: the heads' queries and outputs, the halfway
/// points on the way back to a row and to the queries, a row's own key and value, and what it searches the index with.
const SHARED_ROW: usize = 32768 + 4096 + 2560 + 1024 + 8192 + 2176 + 128;
/// How well each entry of the longest text fits to 16 rows, and the best of each eight entries.
const SHARED_SCORES: usize = 16 * LONGEST as usize * 4 * 9 / 8;

impl Rows {
    /// For passes of up to `most` rows. The original adds up to three rows to some passes, so that each rank has as
    /// many, and has eight more in `d_h4_b`.
    pub fn new(device: &Device, most: usize) -> Result<Self> {
        let most = (most + 3).next_multiple_of(4);
        Ok(Self {
            streams: device.zeros("d_h4_a", most * 4 * HIDDEN)?,
            next: device.zeros("d_h4_b", (most + 8) * 4 * HIDDEN)?,
            weighed: device.zeros("d_pre_mix_a", most * 4)?,
            next_weighed: device.zeros("d_pre_mix_b", most * 4)?,
            mixes: device.zeros("d_hc_mixes", most * 24)?,
            parts: device.zeros("d_mhc_split_scratch", 1 << 17)?,
            projected: false,
            scratch: device.zeros("d_pdl_epilogue_scratch", 31872)?,
            shares: device.zeros("d_hc_post", most * 4)?,
            crossed: device.zeros("d_hc_comb", most * 16)?,
            scale: device.zeros("d_mhc_rsqrt", most)?,
            next_scale: device.zeros("d_mhc_rsqrt_b", most)?,
            input: device.zeros("d_x_norm", most * HIDDEN)?,
            output: device.zeros("d_sub_out", most * HIDDEN)?,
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
}

impl Layers {
    pub fn new(device: &Device, most: usize) -> Result<Self> {
        Ok(Self {
            rows: Rows::new(device, most)?,
            attention: Attention::new(device, most)?,
            experts: Experts::new(device, most)?,
        })
    }

    /// One layer. `forward_single_layer_impl`.
    pub fn run(
        &mut self, on: On<'_>, half: Halves, weights: &Weights, slots: &mut Slots, pass: &mut Pass,
        engram: &mut Engram,
    ) -> Result<()> {
        let (number, count, kept) = (half.layer, half.rows(), half.kept());
        let (rows, layer) = (&mut self.rows, &weights.layers[number]);
        if layer.engram.is_some() {
            engram.run(on, half, weights, pass.images(), rows)?;
        }
        if half.form == Form::Few {
            return self.run_few(on, half, weights, slots, pass);
        }
        if half.form != Form::Many {
            self.attention.run(on, half, weights, slots, pass, rows)?;
            self.experts.run(on, half, weights, pass, rows)?;
            return not_ported!("the ends of a layer for rows that the ranks share");
        }
        // For a few rows other kernels find the mixes after attention, in parts. They only do so if all rows go on.
        let parted = count <= mixes::PARTED && kept == count;
        let whole = |layer: &Layer| layer.chooser.is_some();
        if half.starts && parted {
            rows.start(on, &layer.attention_mix, count, whole(layer))?;
        } else if half.starts {
            rows.start_wide(on, &layer.attention_mix, half.from, count, whole(layer))?;
        }
        let projected = rows.projected;
        if projected && kept > 0 {
            rows.balance(on, &layer.attention_mix, half.first - half.from, 0, kept, false)?;
        } else if !parted && kept > 0 {
            rows.share(on, &layer.attention_mix, count, kept)?;
        }
        self.attention.run(on, half, weights, slots, pass, rows)?;
        if kept == 0 {
            return Ok(());
        }
        if parted {
            if !projected {
                rows.share(on, &layer.attention_mix, count, count)?;
            }
            rows.go_on(on, &layer.forward_mix, count, true)?;
            self.experts.run(on, half, weights, pass, rows)?;
            rows.share(on, &layer.forward_mix, count, count)?;
        } else {
            rows.go_on_wide(on, &layer.forward_mix, half.first, 0, kept, true)?;
            rows.balance(on, &layer.forward_mix, 0, half.first, kept, false)?;
            self.experts.run(on, half, weights, pass, rows)?;
        }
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
        let (count, rows, layer) = (half.rows(), &mut self.rows, &weights.layers[half.layer]);
        if half.starts {
            rows.start_few(on, &layer.attention_mix, count)?;
        }
        let sent = self.attention.run_few(on, half, weights, slots, pass, rows)?;
        rows.sum_and_go_on(on, &layer.forward_mix, count, sent, None)?;
        let sent = self.experts.run_few(on, half, weights, pass, rows)?;
        if half.goes_on {
            return rows.sum_and_go_on(on, &weights.layers[half.layer + 1].attention_mix, count, sent, None);
        }
        rows.sum(on, count, sent, None)?;
        rows.update(on, 0, count)
    }
}
