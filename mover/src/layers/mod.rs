//! What the layers of a pass have in common. `src/runtime/27_layer_forward.cuh`.

pub mod attention;
pub mod experts;
pub mod mixes;

use crate::device::Device;
use crate::engram::Engram;
use crate::error::Result;
use crate::kernels::On;
use crate::memory::Buffer;
use crate::model::{ENGRAM_LAYERS, HIDDEN, SOURCES};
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
    /// The 24 numbers of a row from which its mixes are made, and these in 40 parts each, for up to `PARTED` rows.
    /// `d_hc_mixes` and `d_mhc_split_scratch`.
    pub mixes: Buffer<f32>,
    pub parts: Buffer<f32>,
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
            parts: device.zeros("d_mhc_split_scratch", 1 << 17)?,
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

    /// One layer for up to 128 rows, as `forward_single_layer_impl` runs it for a prompt. The end of a layer already
    /// makes the input of the next one, but for `starts`. Decode passes run the ends of both halves inside of the
    /// ring's kernels, and prompts of more rows use other kernels.
    pub fn run(
        &mut self, on: On<'_>, half: Halves, weights: &Weights, slots: &mut Slots, pass: &mut Pass,
        engram: &mut Engram,
    ) -> Result<()> {
        let Halves { layer: number, rows: count, kept } = half;
        let (rows, layer) = (&mut self.rows, &weights.layers[number]);
        if layer.engram.is_some() {
            engram.run(on, number, weights, pass, rows)?;
        }
        if starts(number) {
            rows.start(on, &layer.attention_mix, count, layer.chooser.is_some())?;
        }
        if kept < count {
            rows.share(on, &layer.attention_mix, count, kept)?;
            self.attention.run(on, half, weights, slots, pass, rows)?;
            rows.go_on_last(on, &layer.forward_mix, count, kept)?;
            self.experts.run(on, half, weights, pass, rows)?;
            return rows.update(on, count - kept, kept);
        }
        self.attention.run(on, half, weights, slots, pass, rows)?;
        rows.share(on, &layer.attention_mix, count, count)?;
        rows.go_on(on, &layer.forward_mix, count, true)?;
        self.experts.run(on, half, weights, pass, rows)?;
        rows.share(on, &layer.forward_mix, count, count)?;
        match weights.layers.get(number + 1) {
            Some(next) if !starts(number + 1) => rows.go_on(on, &next.attention_mix, count, next.chooser.is_some()),
            _ => rows.update(on, 0, count),
        }
    }
}

/// Whether something else happens to the streams before a layer, so that the layer before it can't make its input: they
/// come from the tokens, the Engram adds to them, or layer 20 compresses them first.
pub fn starts(layer: usize) -> bool {
    layer == 0 || ENGRAM_LAYERS.contains(&layer) || layer == SOURCES[3]
}
