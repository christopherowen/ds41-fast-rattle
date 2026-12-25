//! The image model: a vision transformer of 32 layers over the patches of a picture, and two dense layers that make a
//! row of the text model from each 3 x 3 patches. `VisionEncoder1214` of `vision/ds41_vision_kernels.cu`.
//!
//! Every number is bf16 but for the patches and the angles. The products come from cuBLAS, and all else from the kernels
//! of `ds41_streams::vision`.

use super::{MOST_PATCHES, MOST_TILES, PATCH, Size, TILE};
use crate::check;
use crate::cublas::Library;
use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::memory::Buffer;
use crate::model::HIDDEN;
use crate::weights::{IMAGE_LAYERS, ImageHeads, ImageLayer, ImageModel};

/// How many parts its work has. Each has as many layers, and takes well under a second.
pub const PARTS: usize = 4;
const PART: usize = IMAGE_LAYERS / PARTS;
const _: () = assert!(PART * PARTS == IMAGE_LAYERS);

pub const WIDTH: usize = 1024;
/// The inner width of a layer's second half.
pub const INNER: usize = 2816;
/// The numbers of a tile: those of its patches, one after the other.
pub const TILED: usize = TILE * TILE * WIDTH;
const HEADS: usize = 16;
/// The angles of a patch.
const ANGLES: usize = 32;
const THETA: f32 = 10000.0;
const EPSILON: f32 = 1e-6;

/// Its room on the GPU, for the largest picture. `reserve_max_workspace`.
pub struct Encoder {
    library: Library,
    /// The bits of floats, as they came. `d_patch_stage`.
    patches: Buffer<u32>,
    /// A row for each patch, which each half of a layer adds to.
    rows: Buffer<u16>,
    /// What goes into a product, or comes out of one that ends a half.
    normed: Buffer<u16>,
    wide: Buffer<u16>,
    /// The three parts of the attention, or the inner rows, or the tiles.
    inner: Buffer<u16>,
    cosines: Buffer<f32>,
    sines: Buffer<f32>,
}

macro_rules! launch {
    (
        $on:ident, $blocks:expr, $threads:literal, $program:ident.$prepare:ident, $kernel:ident($($given:expr),+ $(,)?)
    ) => {{
        let program = &$on.kernels.streams.$program;
        let ready = $on.kernels.one($blocks, $threads, |shape| program.$prepare(shape))?;
        program.$kernel($on.stream, &*ready, $($given),+)?;
    }};
}

impl Encoder {
    pub fn new(device: &Device) -> Result<Self> {
        let most = |each: usize| each * MOST_PATCHES;
        Ok(Self {
            library: Library::load()?,
            patches: device.unwritten("d_vis_patches", most(PATCH))?,
            rows: device.unwritten("d_vis_x", most(WIDTH))?,
            normed: device.unwritten("d_vis_h", most(WIDTH))?,
            wide: device.unwritten("d_vis_big", most(2 * INNER).max(MOST_TILES * TILED))?,
            inner: device.unwritten("d_vis_aux", most(3 * WIDTH).max(MOST_TILES * 2 * HIDDEN))?,
            cosines: device.unwritten("d_vis_cos", most(ANGLES))?,
            sines: device.unwritten("d_vis_sin", most(ANGLES))?,
        })
    }

    /// One of its `PARTS`, all of which have to run, in their order. The last one writes the picture's rows.
    /// `encode_image_any` and `launch_assemble_image_span`.
    pub fn run(
        &mut self, on: On<'_>, model: &ImageModel, size: Size, patches: &[u32], part: usize, to: &mut Buffer<u16>,
    ) -> Result<()> {
        size.check()?;
        check!(patches.len() == size.patches() * PATCH, "{} numbers of a picture", patches.len());
        if part == 0 {
            self.embed(on, model, size, patches)?;
        }
        for layer in &model.layers[part * PART..(part + 1) * PART] {
            self.attend(on, layer, size.patches())?;
            self.forward(on, layer, size.patches())?;
        }
        if part + 1 == PARTS { self.finish(on, model, size, to) } else { Ok(()) }
    }

    /// A row from each patch, and the angles of its place.
    fn embed(&mut self, on: On<'_>, model: &ImageModel, size: Size, patches: &[u32]) -> Result<()> {
        let (stream, count) = (on.stream, size.patches());
        on.stream.device().put_now(&mut self.patches, 0, patches)?;
        launch!(on, patches.len().div_ceil(256), 256, vision_maps.prepare_cast, cast(
            &*stream.read(&self.patches, ..patches.len())?.of()?,
            &mut *stream.write(&mut self.normed, ..patches.len())?,
        ));
        self.library.on(stream)?.multiply(
            count,
            &stream.read(&self.normed, ..patches.len())?,
            &stream.read(&model.patch.weight, ..)?,
            &mut stream.write(&mut self.rows, ..count * WIDTH)?,
        )?;
        launch!(on, count * WIDTH / 256, 256, vision_maps.prepare_add_bias, add_bias(
            &mut *stream.write(&mut self.rows, ..count * WIDTH)?,
            &*stream.read(&model.patch.bias, ..)?,
        ));
        launch!(on, (count * ANGLES).div_ceil(256), 256, vision_maps.prepare_patch_angles, patch_angles(
            &mut *stream.write(&mut self.cosines, ..count * ANGLES)?,
            &mut *stream.write(&mut self.sines, ..count * ANGLES)?,
            size.wide,
            THETA,
        ));
        Ok(())
    }

    /// Norms the rows, and multiplies them into `wide`.
    fn widen(&mut self, on: On<'_>, norm: &Buffer<u16>, by: &Buffer<u16>, patches: usize) -> Result<()> {
        self.norm(on, norm, patches)?;
        self.library.on(on.stream)?.multiply(
            patches,
            &on.stream.read(&self.normed, ..patches * WIDTH)?,
            &on.stream.read(by, ..)?,
            &mut on.stream.write(&mut self.wide, ..by.len() / WIDTH * patches)?,
        )
    }

    fn norm(&mut self, on: On<'_>, norm: &Buffer<u16>, patches: usize) -> Result<()> {
        launch!(on, patches, 256, vision_shapes.prepare_patch_norm, patch_norm(
            &*on.stream.read(&self.rows, ..patches * WIDTH)?,
            &*on.stream.read(norm, ..)?,
            &mut *on.stream.write(&mut self.normed, ..patches * WIDTH)?,
            EPSILON,
        ));
        Ok(())
    }

    /// Adds what a half has made, and a bias if there is one.
    fn add(&mut self, on: On<'_>, bias: Option<&Buffer<u16>>, patches: usize) -> Result<()> {
        let bias = bias.map_or_else(|| on.stream.nothing(), |bias| on.stream.read(bias, ..))?;
        launch!(on, patches * WIDTH / 256, 256, vision_maps.prepare_add_branch, add_branch(
            &mut *on.stream.write(&mut self.rows, ..patches * WIDTH)?,
            &*on.stream.read(&self.normed, ..patches * WIDTH)?,
            &*bias,
            WIDTH as u32,
        ));
        Ok(())
    }

    /// Each patch reads all patches.
    fn attend(&mut self, on: On<'_>, layer: &ImageLayer, patches: usize) -> Result<()> {
        let (stream, each, ImageHeads { up, down }) = (on.stream, patches * WIDTH, &layer.heads);
        self.widen(on, &layer.attention_norm, &up.weight, patches)?;
        let [q, k, v] = [0, 1, 2].map(|part| part * each..(part + 1) * each);
        let ([], [mut to_q, mut to_k, mut to_v]) =
            stream.parts(&mut self.inner, [], [q.clone(), k.clone(), v.clone()])?;
        launch!(on, patches, 256, vision_attention.prepare_split_heads, split_heads(
            &*stream.read(&self.wide, ..3 * each)?,
            &*stream.read(&up.bias, ..)?,
            &*stream.read(&self.cosines, ..patches * ANGLES)?,
            &*stream.read(&self.sines, ..patches * ANGLES)?,
            &mut *to_q,
            &mut *to_k,
            &mut *to_v,
            patches as u32,
            HEADS as u32,
        ));
        let program = &on.kernels.streams.vision_attention;
        program.attend_patches(
            stream,
            &*on.kernels
                .two([patches.div_ceil(128), HEADS], [128, 1], |shape| program.prepare_attend_patches(shape))?,
            &*stream.read(&self.inner, q)?.of()?,
            &*stream.read(&self.inner, k)?.of()?,
            &*stream.read(&self.inner, v)?.of()?,
            &mut *stream.write(&mut self.wide, ..each)?.of()?,
            patches as u32,
            HEADS as u32,
            0,
            patches as u32,
        )?;
        self.library.on(stream)?.multiply(
            patches,
            &stream.read(&self.wide, ..each)?,
            &stream.read(&down.weight, ..)?,
            &mut stream.write(&mut self.normed, ..each)?,
        )?;
        self.add(on, Some(&down.bias), patches)
    }

    fn forward(&mut self, on: On<'_>, layer: &ImageLayer, patches: usize) -> Result<()> {
        let stream = on.stream;
        self.widen(on, &layer.forward_norm, &layer.up, patches)?;
        launch!(on, patches * INNER / 256, 256, vision_maps.prepare_swiglu, swiglu(
            &*stream.read(&self.wide, ..2 * INNER * patches)?,
            &mut *stream.write(&mut self.inner, ..INNER * patches)?,
            INNER as u32,
        ));
        self.library.on(stream)?.multiply(
            patches,
            &stream.read(&self.inner, ..INNER * patches)?,
            &stream.read(&layer.down, ..)?,
            &mut stream.write(&mut self.normed, ..WIDTH * patches)?,
        )?;
        self.add(on, None, patches)
    }

    /// A row from each tile, and then the picture's rows.
    fn finish(&mut self, on: On<'_>, model: &ImageModel, size: Size, to: &mut Buffer<u16>) -> Result<()> {
        let (stream, patches, [high, wide]) = (on.stream, size.patches(), size.tiles());
        let tiles = high * wide;
        check!(to.len() == size.rows() * HIDDEN, "{} numbers for {} rows", to.len(), size.rows());
        self.norm(on, &model.norm, patches)?;
        launch!(on, tiles, 256, vision_shapes.prepare_unfold, unfold(
            &*stream.read(&self.normed, ..patches * WIDTH)?,
            &mut *stream.write(&mut self.wide, ..tiles * TILED)?,
            size.high,
            size.wide,
            tiles as u32,
            wide as u32,
        ));
        let (first, second) = (..tiles * HIDDEN, tiles * HIDDEN..2 * tiles * HIDDEN);
        self.library.on(stream)?.multiply(
            tiles,
            &stream.read(&self.wide, ..tiles * TILED)?,
            &stream.read(&model.up.weight, ..)?,
            &mut stream.write(&mut self.inner, first)?,
        )?;
        launch!(on, tiles * HIDDEN / 256, 256, vision_maps.prepare_gelu, gelu(
            &mut *stream.write(&mut self.inner, first)?,
            &*stream.read(&model.up.bias, ..)?,
            HIDDEN as u32,
        ));
        let (from, mut made) = stream.read_and_write(&mut self.inner, first, second.clone())?;
        self.library.on(stream)?.multiply(tiles, &from, &stream.read(&model.down.weight, ..)?, &mut made)?;
        launch!(on, tiles * HIDDEN / 256, 256, vision_maps.prepare_add_bias, add_bias(
            &mut *made,
            &*stream.read(&model.down.bias, ..)?,
        ));
        let program = &on.kernels.streams.vision_maps;
        program.assemble(
            stream,
            &*on.kernels.two([HIDDEN / 256, size.rows()], [256, 1], |shape| program.prepare_assemble(shape))?,
            &*stream.read(&self.inner, second)?,
            &*stream.read(&model.start, ..)?,
            &*stream.read(&model.newline, ..)?,
            &*stream.read(&model.end, ..)?,
            &mut *stream.write(to, ..)?,
            size.rows() as u32,
            tiles as u32,
            wide as u32,
        )?;
        Ok(())
    }
}
