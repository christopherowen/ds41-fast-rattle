//! The model that makes the rows of a picture out of its patches: a transformer of 32 layers over the patches, and two
//! products that join 3 x 3 of them into one row of the prompt. `VisionEncoder1214` of `vision/ds41_vision_kernels.cu`
//! with the weights of `vision/ds41_vision_loader.cpp`, for one rank.
//!
//! All numbers are bf16. The matrices are multiplied by cuBLAS, and the rest are kernels of `kernels/streams`.

use super::{PATCH, Sides};
use crate::check;
use crate::cublas::{Library, Multiplier};
use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::memory::{Buffer, Fixed};
use crate::model::HIDDEN;
use crate::pack::{Kind, Pack};
use std::ops::Range;

const LAYERS: usize = 32;
/// The row of a patch.
const WIDTH: usize = 1024;
const HEADS: usize = 16;
const INNER: usize = 2816;
/// The angles of a patch: 16 for its row and 16 for its column.
const ANGLES: usize = 32;
/// The rows of 3 x 3 patches side by side.
const NINE: usize = 9 * WIDTH;
/// `rms_norm_eps` and `kRopeTheta`.
const EPSILON: f32 = 1e-6;
const BASE: f32 = 10000.0;
/// The patches of the picture that needs the most memory.
const LARGEST: Sides = Sides { high: 3, wide: 3063 };

/// A matrix, and what is added to each number that it makes.
struct Linear {
    matrix: Fixed<u16>,
    bias: Fixed<u16>,
}

struct Layer {
    attention_norm: Fixed<u16>,
    /// To the queries, the keys and the values.
    all: Linear,
    join: Linear,
    forward_norm: Fixed<u16>,
    /// To the gate, and what it is for.
    up: Fixed<u16>,
    down: Fixed<u16>,
}

struct Weights {
    patch: Linear,
    layers: Vec<Layer>,
    norm: Fixed<u16>,
    squares: Linear,
    out: Linear,
    /// The rows before and after a picture, and after each of its lines.
    start: Fixed<u16>,
    newline: Fixed<u16>,
    end: Fixed<u16>,
}

pub struct Model {
    library: Library,
    weights: Weights,
    /// The bits of f32.
    patches: Buffer<u32>,
    /// All that the model keeps while it runs, at the `Places` of a picture. `d_ws`.
    work: Buffer<u16>,
}

/// Where the parts of `Model::work` are for a picture. Some take turns at the same place.
#[derive(Clone, Copy)]
struct Places {
    /// The rows of the patches, and those that go into a part of a layer or come out of it.
    rows: usize,
    input: usize,
    /// What the large matrices make.
    wide: usize,
    /// The queries, the keys and the values, one after the other. Also what the gate leaves, and the squares.
    heads: usize,
    /// The squares once more, after the last matrix.
    out: usize,
    cosines: usize,
    sines: usize,
    end: usize,
}

impl Places {
    /// The same as in `encode_image`, where each part begins at a multiple of 256 bytes.
    fn new(sides: Sides) -> Self {
        let ([high, wide_], patches) = (sides.squares(), sides.patches());
        let squares = high * wide_;
        let mut next = 0;
        let mut take = |numbers: usize| {
            next += numbers.next_multiple_of(128);
            next - numbers.next_multiple_of(128)
        };
        let (rows, input) = (take(patches * WIDTH), take(patches * WIDTH.max(PATCH)));
        let wide = take((patches * 2 * INNER).max(squares * NINE));
        let heads = take((patches * 3 * WIDTH).max(patches * INNER).max(2 * squares * HIDDEN));
        let (cosines, sines) = (take(2 * patches * ANGLES), take(2 * patches * ANGLES));
        Self { rows, input, wide, heads, out: heads + squares * HIDDEN, cosines, sines, end: next }
    }
}

impl Weights {
    /// `bind_vision_weights_from_pack`.
    fn bind(pack: &Pack) -> Result<Self> {
        let vector = |name: &str, len| pack.tensor(name, Kind::Bf16, &[len]);
        let matrix = |name: &str, makes, reads| pack.tensor(&format!("{name}.weight"), Kind::Bf16, &[makes, reads]);
        let linear = |name: &str, makes, reads| -> Result<_> {
            Ok(Linear { matrix: matrix(name, makes, reads)?, bias: vector(&format!("{name}.bias"), makes)? })
        };
        let layer = |layer: usize| -> Result<_> {
            let at = |name: &str| format!("vision.blocks.{layer}.{name}");
            Ok(Layer {
                attention_norm: vector(&at("norm1.weight"), WIDTH)?,
                all: linear(&at("attn.wqkv"), 3 * WIDTH, WIDTH)?,
                join: linear(&at("attn.wo"), WIDTH, WIDTH)?,
                forward_norm: vector(&at("norm2.weight"), WIDTH)?,
                up: matrix(&at("mlp.w1"), 2 * INNER, WIDTH)?,
                down: matrix(&at("mlp.w2"), WIDTH, INNER)?,
            })
        };
        Ok(Self {
            patch: linear("vision.patch_embed.proj", WIDTH, PATCH)?,
            layers: (0..LAYERS).map(layer).collect::<Result<_>>()?,
            norm: vector("vision.norm.weight", WIDTH)?,
            squares: linear("aligner.w1", HIDDEN, NINE)?,
            out: linear("aligner.w2", HIDDEN, HIDDEN)?,
            start: vector("image_start", HIDDEN)?,
            newline: vector("image_newline", HIDDEN)?,
            end: vector("image_end", HIDDEN)?,
        })
    }
}

impl Model {
    pub fn new(device: &Device, pack: &Pack) -> Result<Self> {
        Ok(Self {
            library: Library::load()?,
            weights: Weights::bind(pack)?,
            patches: device.zeros("d_vision_patches", LARGEST.patches() * PATCH)?,
            work: device.zeros("d_vision_work", Places::new(LARGEST).end)?,
        })
    }

    /// Makes all rows of a picture, with those around it. `patches` are the bits of f32, one patch after the other.
    pub fn look(&mut self, on: On<'_>, sides: Sides, patches: &[u32], to: &mut Buffer<u16>) -> Result<()> {
        let Self { library, weights, patches: given, work } = self;
        let (at, count) = (Places::new(sides), sides.patches());
        check!(patches.len() == count * PATCH, "{} numbers for {count} patches", patches.len());
        check!(at.end <= work.len(), "a picture of {} x {} patches is too large", sides.high, sides.wide);
        on.stream.device().put_now(given, 0, patches)?;
        let mut run = Run { on, library: library.on(on.stream)?, work, at, count };
        run.start(given, &weights.patch, sides.wide)?;
        for layer in &weights.layers {
            run.attend(layer)?;
            run.forward(layer)?;
        }
        run.norm(&weights.norm)?;
        run.join_squares(weights, sides)?;
        run.frame(weights, sides, to)
    }
}

/// The model on its way through a picture. Each step has the lines of `encode_image` of the same name.
struct Run<'a> {
    on: On<'a>,
    library: Multiplier<'a>,
    work: &'a mut Buffer<u16>,
    at: Places,
    /// How many patches.
    count: usize,
}

/// So many numbers from a place on.
fn from(start: usize, numbers: usize) -> Range<usize> {
    start..start + numbers
}

impl Run<'_> {
    fn multiply(&mut self, by: &Fixed<u16>, rows: Range<usize>, to: Range<usize>, reads: usize) -> Result<()> {
        let stream = self.on.stream;
        let ([rows], [mut to]) = stream.parts(self.work, [rows], [to])?;
        self.library.multiply(&stream.read(by, ..)?, &rows, &mut to, reads)
    }

    /// The rows of the patches, and their angles.
    fn start(&mut self, patches: &Buffer<u32>, by: &Linear, wide: u32) -> Result<()> {
        let (On { kernels, stream, .. }, at, count) = (self.on, self.at, self.count);
        let (program, numbers, rows) = (&kernels.streams.vision_maps, count * PATCH, from(at.rows, count * WIDTH));
        program.cast(
            stream,
            &*kernels.one(numbers.div_ceil(256), 256, |shape| program.prepare_cast(shape))?,
            &*stream.read(patches, ..numbers)?.of()?,
            &mut *stream.write(self.work, from(at.input, numbers))?,
        )?;
        self.multiply(&by.matrix, from(at.input, numbers), rows.clone(), PATCH)?;
        self.add(rows, &by.bias)?;
        let angles = [from(at.cosines, 2 * count * ANGLES), from(at.sines, 2 * count * ANGLES)];
        let ([], [cosines, sines]) = stream.parts(self.work, [], angles)?;
        program.patch_angles(
            stream,
            &*kernels.one(count.div_ceil(8), 256, |shape| program.prepare_patch_angles(shape))?,
            &mut *cosines.of()?,
            &mut *sines.of()?,
            wide,
            BASE,
        )?;
        Ok(())
    }

    fn add(&mut self, to: Range<usize>, bias: &Fixed<u16>) -> Result<()> {
        let On { kernels, stream, .. } = self.on;
        let program = &kernels.streams.vision_maps;
        program.add_bias(
            stream,
            &*kernels.one(to.len().div_ceil(256), 256, |shape| program.prepare_add_bias(shape))?,
            &mut *stream.write(self.work, to)?,
            &*stream.read(bias, ..)?,
        )?;
        Ok(())
    }

    /// The norm of the rows, which goes into the next part.
    fn norm(&mut self, weights: &Fixed<u16>) -> Result<()> {
        let (On { kernels, stream, .. }, at, numbers) = (self.on, self.at, self.count * WIDTH);
        let program = &kernels.streams.vision_shapes;
        let ([rows], [mut to]) = stream.parts(self.work, [from(at.rows, numbers)], [from(at.input, numbers)])?;
        program.patch_norm(
            stream,
            &*kernels.one(self.count, 256, |shape| program.prepare_patch_norm(shape))?,
            &rows,
            &*stream.read(weights, ..)?,
            &mut to,
            EPSILON,
        )?;
        Ok(())
    }

    /// Adds what a part of a layer has made to the rows.
    fn end(&mut self, bias: Option<&Fixed<u16>>) -> Result<()> {
        let (On { kernels, stream, .. }, at, numbers) = (self.on, self.at, self.count * WIDTH);
        let program = &kernels.streams.vision_maps;
        let ([made], [mut rows]) = stream.parts(self.work, [from(at.input, numbers)], [from(at.rows, numbers)])?;
        let bias = bias.map_or_else(|| stream.nothing(), |bias| stream.read(bias, ..))?;
        program.add_branch(
            stream,
            &*kernels.one(numbers.div_ceil(256), 256, |shape| program.prepare_add_branch(shape))?,
            &mut rows,
            &made,
            &bias,
            WIDTH as u32,
        )?;
        Ok(())
    }

    fn attend(&mut self, layer: &Layer) -> Result<()> {
        let (On { kernels, stream, .. }, at, count) = (self.on, self.at, self.count);
        let numbers = count * WIDTH;
        self.norm(&layer.attention_norm)?;
        self.multiply(&layer.all.matrix, from(at.input, numbers), from(at.wide, 3 * numbers), WIDTH)?;
        let heads = [0, 1, 2].map(|which| from(at.heads + which * numbers, numbers));
        let reads = [
            from(at.wide, 3 * numbers), from(at.cosines, 2 * count * ANGLES), from(at.sines, 2 * count * ANGLES),
        ];
        let ([all, cosines, sines], [mut queries, mut keys, mut values]) =
            stream.parts(self.work, reads, heads.clone())?;
        let program = &kernels.streams.vision_attention;
        program.split_heads(
            stream,
            &*kernels.one(count, 256, |shape| program.prepare_split_heads(shape))?,
            &all,
            &*stream.read(&layer.all.bias, ..)?,
            &*cosines.of()?,
            &*sines.of()?,
            &mut queries,
            &mut keys,
            &mut values,
            count as u32,
            HEADS as u32,
        )?;
        let ([queries, keys, values], [mut to]) = stream.parts(self.work, heads, [from(at.wide, numbers)])?;
        // The C++ leaves what was there for a row whose scores aren't numbers. Zeros are at least always the same.
        program.attend_patches(
            stream,
            &*kernels.two([count.div_ceil(4), HEADS], [128, 1], |shape| program.prepare_attend_patches(shape))?,
            &queries,
            &keys,
            &values,
            &mut to,
            count as u32,
            HEADS as u32,
            1,
        )?;
        self.multiply(&layer.join.matrix, from(at.wide, numbers), from(at.input, numbers), WIDTH)?;
        self.end(Some(&layer.join.bias))
    }

    fn forward(&mut self, layer: &Layer) -> Result<()> {
        let (On { kernels, stream, .. }, at, count) = (self.on, self.at, self.count);
        let (numbers, both, gated) = (count * WIDTH, from(at.wide, 2 * count * INNER), from(at.heads, count * INNER));
        self.norm(&layer.forward_norm)?;
        self.multiply(&layer.up, from(at.input, numbers), both.clone(), WIDTH)?;
        let ([both], [mut to]) = stream.parts(self.work, [both], [gated.clone()])?;
        let program = &kernels.streams.vision_maps;
        program.swiglu(
            stream,
            &*kernels.one(gated.len().div_ceil(256), 256, |shape| program.prepare_swiglu(shape))?,
            &both,
            &mut to,
            INNER as u32,
        )?;
        self.multiply(&layer.down, gated, from(at.input, numbers), INNER)?;
        self.end(None)
    }

    /// Joins 3 x 3 patches into a row of the prompt.
    fn join_squares(&mut self, weights: &Weights, sides: Sides) -> Result<()> {
        let (On { kernels, stream, .. }, at, [high, wide]) = (self.on, self.at, sides.squares());
        let count = high * wide;
        let (nine, made) = (from(at.wide, count * NINE), from(at.heads, count * HIDDEN));
        let patches = from(at.input, self.count * WIDTH);
        let ([patches], [mut to]) = stream.parts(self.work, [patches], [nine.clone()])?;
        let program = &kernels.streams.vision_shapes;
        program.unfold(
            stream,
            &*kernels.one(count, 256, |shape| program.prepare_unfold(shape))?,
            &patches,
            &mut to,
            sides.high,
            sides.wide,
            count as u32,
            wide as u32,
        )?;
        self.multiply(&weights.squares.matrix, nine, made.clone(), NINE)?;
        let program = &kernels.streams.vision_maps;
        program.gelu(
            stream,
            &*kernels.one(made.len().div_ceil(256), 256, |shape| program.prepare_gelu(shape))?,
            &mut *stream.write(self.work, made.clone())?,
            &*stream.read(&weights.squares.bias, ..)?,
            HIDDEN as u32,
        )?;
        let out = from(at.out, count * HIDDEN);
        self.multiply(&weights.out.matrix, made, out.clone(), HIDDEN)?;
        self.add(out, &weights.out.bias)
    }

    /// Puts the rows around them. `launch_assemble_image_span`.
    fn frame(&mut self, weights: &Weights, sides: Sides, to: &mut Buffer<u16>) -> Result<()> {
        let (On { kernels, stream, .. }, [high, wide], rows) = (self.on, sides.squares(), sides.rows());
        let program = &kernels.streams.vision_maps;
        program.assemble(
            stream,
            &*kernels.two([HIDDEN / 256, rows], [256, 1], |shape| program.prepare_assemble(shape))?,
            &*stream.read(self.work, from(self.at.out, high * wide * HIDDEN))?,
            &*stream.read(&weights.start, ..)?,
            &*stream.read(&weights.newline, ..)?,
            &*stream.read(&weights.end, ..)?,
            &mut *stream.write(to, ..)?,
            rows as u32,
            (high * wide) as u32,
            wide as u32,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pictures::ROWS;

    /// `max_workspace_bytes` and `max_patch_stage_bytes` say 190.69 MiB and 20.61 MiB.
    #[test]
    fn no_picture_needs_more_than_the_largest_one() {
        let most = Places::new(LARGEST).end;
        assert_eq!((2 * most, LARGEST.rows()), (199_952_896, ROWS));
        for high in 1..=3072 {
            for wide in [1, 2, 3, 3 * ((ROWS - 2) / (high as usize).div_ceil(3)).saturating_sub(1) as u32] {
                let sides = Sides { high, wide };
                if sides.check().is_ok() {
                    assert!(Places::new(sides).end <= most && sides.patches() <= LARGEST.patches(), "{sides:?}");
                }
            }
        }
    }
}
