//! What the layers of a pass have in common. `src/runtime/27_layer_forward.cuh`.

pub mod attention;
pub mod experts;
pub mod mixes;

use crate::device::Device;
use crate::engram::Engram;
use crate::error::Result;
use crate::kernels::On;
use crate::memory::Buffer;
use crate::model::HIDDEN;
use crate::pass::Pass;
use crate::slots::Slots;
use crate::weights::Weights;
use attention::Attention;
use experts::Experts;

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
    /// The 24 numbers of a row from which its mixes are made. `d_hc_mixes`.
    pub mixes: Buffer<f32>,
    /// What each stream gets of the output of half a layer, and of each other stream. `d_hc_post` and `d_hc_comb`.
    pub shares: Buffer<f32>,
    pub crossed: Buffer<f32>,
    /// One over the root mean square of a row's streams. `d_mhc_rsqrt`.
    pub scale: Buffer<f32>,
    /// What goes into half a layer: rows in bf16, and in fp8 with a scale for each 32 numbers. `d_x_norm`,
    /// `d_act_fp8` and `d_act_scale`.
    pub input: Buffer<u16>,
    pub codes: Buffer<u8>,
    pub scales: Buffer<u8>,
    /// What comes out of it, in f32, or in bf16 in the first half of the bytes. `d_sub_out`.
    pub output: Buffer<f32>,
}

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
            shares: device.zeros("d_hc_post", most * 4)?,
            crossed: device.zeros("d_hc_comb", most * 16)?,
            scale: device.zeros("d_mhc_rsqrt", most)?,
            input: device.zeros("d_x_norm", most * HIDDEN)?,
            output: device.zeros("d_sub_out", most * HIDDEN)?,
            // Attention joins heads here, which are wider than a row.
            codes: device.zeros("d_act_fp8", most * 8192)?,
            scales: device.zeros("d_act_scale", most * 256)?,
        })
    }
}

/// What one half of a layer has to do.
#[derive(Clone, Copy, Debug)]
pub struct Halves {
    pub layer: usize,
    /// The rows that go in, and how many of the last ones come out. In the last layer of a prompt's end that is one,
    /// and in all others all.
    pub rows: usize,
    pub kept: usize,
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

    /// One layer for a few rows, as `forward_single_layer_impl` runs it if nothing is fused: for prompts of up to 1024
    /// rows. Decode passes run the ends of both halves inside of the ring's kernels, and long prompts share the rows
    /// among the ranks.
    pub fn run(
        &mut self, on: On<'_>, half: Halves, weights: &Weights, slots: &mut Slots, pass: &mut Pass,
        engram: &mut Engram,
    ) -> Result<()> {
        let (rows, layer) = (&mut self.rows, &weights.layers[half.layer]);
        if layer.engram.is_some() {
            engram.run(on, half.layer, weights, pass, rows)?;
        }
        rows.mix(on, &layer.attention_mix, half.rows, half.kept)?;
        self.attention.run(on, half, weights, slots, pass, rows)?;
        rows.update(on, half.kept)?;
        rows.mix(on, &layer.forward_mix, half.kept, half.kept)?;
        self.experts.run(on, Halves { rows: half.kept, ..half }, weights, pass, rows)?;
        rows.update(on, half.kept)
    }
}
