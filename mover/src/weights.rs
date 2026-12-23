//! The weights, by what they are for. `src/runtime/20_weights.cuh` and `Ds41ModelWeights`.
//!
//! Most are parts of the pack, as `pack` put it on the GPU. What is made here from it: the scales of dense layers whose
//! rows are coded, the tables with the experts' addresses, the product of the Engram's weights, and the packed head.
//! Every shape is checked, so nothing after this has to ask for one.

use crate::check;
use crate::device::Device;
use crate::error::{During, Result};
use crate::kernels::Kernels;
use crate::memory::{Fixed, Place, Table};
use crate::model::{
    CHOOSERS, DRAFT_EXPERTS, DRAFT_LAYERS, ENGRAM_LAYERS, EXPERTS, HEAD_ROWS, HEAD_WIDTH, HEADS, HIDDEN, INNER, LAYERS,
    RANKS, SCALED, SOURCES, VOCABULARY, halves,
};
use crate::pack::{Kind, Pack, row_starts, rows};
use cuda_core::IntoResult;
use cuda_core::sys;

/// A matrix in fp8, with a scale for each 32 x 32 of it.
pub struct Fp8 {
    pub weight: Fixed<u8>,
    pub scale: Fixed<u8>,
}

/// How the four streams are mixed for one half of a layer, and the norm that comes after it.
pub struct Mix {
    pub function: Fixed<f32>,
    pub scale: Fixed<f32>,
    pub base: Fixed<f32>,
    pub norm: Fixed<u16>,
}

pub struct Attention {
    /// `wq_a`, `q_norm` and `wq_b`: from a row to the queries, by way of 1280 numbers.
    pub down: Fp8,
    pub query_norm: Fixed<u16>,
    pub up: Fp8,
    /// `wkv` and `kv_norm`: the 512 numbers that are both key and value.
    pub keys: Fp8,
    pub key_norm: Fixed<u16>,
    pub sink: Fixed<f32>,
    /// `wo_a` and `wo_b`: from the heads back to a row, by way of 8192 numbers.
    pub join: Fp8,
    pub out: Fp8,
}

/// What a source layer makes compressed entries with.
pub struct Compressor {
    pub keys: Fixed<u16>,
    pub norm: Fixed<u16>,
    /// How two tokens are weighed that share an entry.
    pub gate: Option<Fixed<u16>>,
    pub index_keys: Fixed<u16>,
    pub index_norm: Fixed<u16>,
}

/// What a layer chooses compressed entries with.
pub struct Chooser {
    pub queries: Fp8,
    pub weights: Fixed<u16>,
}

/// The three matrices of a feed-forward layer that all rows go through.
pub struct Shared {
    pub w1: Fp8,
    pub w3: Fp8,
    pub w2: Fp8,
}

/// One of the three matrices of all experts of a layer, in fp4, as tables for the kernels.
pub struct Matrices {
    pub weights: Table<u128>,
    pub scales: Table<u8>,
    /// Where each coded row of the scales starts. If they aren't coded, there are none.
    pub rows: Table<u32>,
    /// What the GPU needs to copy tiles of the weights into shared memory.
    pub tiles: Fixed<[u64; 16]>,
}

pub struct Experts {
    pub w1: Matrices,
    pub w3: Matrices,
    pub w2: Matrices,
    /// Tiles of `w1` for all experts and then of `w3`, for the kernel that keeps several on their way.
    pub narrow_tiles: Option<Fixed<[u64; 16]>>,
}

pub struct FeedForward {
    pub gate: Fixed<u16>,
    pub bias: Fixed<f32>,
    /// The bias for tokens of images.
    pub image_bias: Option<Fixed<f32>>,
    pub shared: Shared,
    pub experts: Experts,
}

/// Four weights for each number of a row, one for each stream.
pub struct Engram {
    pub query: Fixed<u16>,
    pub key: Fixed<u16>,
    /// `query` times `key`.
    pub product: Fixed<f32>,
    pub table: Fp8,
}

pub struct Layer {
    pub attention_mix: Mix,
    pub forward_mix: Mix,
    pub attention: Attention,
    pub compressor: Option<Compressor>,
    pub chooser: Option<Chooser>,
    pub forward: FeedForward,
    pub engram: Option<Engram>,
}

pub struct DraftLayer {
    pub attention_mix: Mix,
    pub forward_mix: Mix,
    pub attention: Attention,
    pub forward: FeedForward,
}

/// The drafter, `mtp.0` to `mtp.2`.
pub struct Draft {
    /// From the states that the model leaves behind at three layers to the row that the drafter reads.
    pub states: Fp8,
    pub states_norm: Fixed<u16>,
    pub layers: Vec<DraftLayer>,
    pub norm: Fixed<u16>,
    pub markov_embed: Fixed<u16>,
    pub markov_head: Fixed<u16>,
    pub confidence: Fixed<u16>,
}

/// The rows of the head in two planes, so that most tokens are ruled out after the first. `LmHeadG16View`.
pub struct PackedHead {
    pub coarse: Fixed<u16>,
    pub rest: Fixed<u16>,
    pub bounds: Fixed<f32>,
    pub finer: Fixed<f32>,
}

pub struct Weights {
    pub rank: usize,
    pub embed: Fixed<u16>,
    pub norm: Fixed<u16>,
    pub head: Fixed<u16>,
    pub layers: Vec<Layer>,
    pub draft: Draft,
    pub packed_head: PackedHead,
}

impl Weights {
    /// `bind_from_pack` and `build_lmhead_g16_from_bf16`.
    pub fn bind(pack: &Pack, kernels: &Kernels) -> Result<Self> {
        check!(pack.ranks == RANKS, "the pack is for {} ranks, and not for {RANKS}", pack.ranks);
        let embed = pack.tensor("embed.weight", Kind::Bf16, &[VOCABULARY, HIDDEN])?;
        let norm = pack.tensor("norm.weight", Kind::Bf16, &[HIDDEN])?;
        let head = pack.tensor("head.weight", Kind::Bf16, &[HEAD_ROWS, HIDDEN])?;
        let layers = (0..LAYERS).map(|layer| bind_layer(pack, kernels, layer)).collect::<Result<_>>()?;
        let draft = bind_draft(pack)?;
        let packed_head = pack_head(pack.device(), kernels, &head)?;
        Ok(Self { rank: pack.rank, embed, norm, head, layers, draft, packed_head })
    }
}

/// `decode_or_bind_fp8`. Scales with coded rows are decoded here, once.
fn fp8(pack: &Pack, name: &str, rows_: usize, columns: usize) -> Result<Fp8> {
    let weight = pack.tensor(&format!("{name}.weight"), Kind::Fp8, &[rows_, columns])?;
    let name = format!("{name}.scale");
    let shape = [rows_ / SCALED, columns / SCALED];
    let (mut scale, coded) = pack.scales(&name, shape)?;
    if coded {
        let coded = pack.device().get_now(&scale, ..)?;
        scale = pack.device().fixed(&name, &rows(&coded, shape[0], shape[1]).during(&name)?)?;
    }
    Ok(Fp8 { weight, scale })
}

fn mix(pack: &Pack, layer: &str, part: &str) -> Result<Mix> {
    Ok(Mix {
        function: pack.tensor(&format!("{layer}hc_{part}_fn"), Kind::F32, &[24, 4 * HIDDEN])?,
        scale: pack.tensor(&format!("{layer}hc_{part}_scale"), Kind::F32, &[3])?,
        base: pack.tensor(&format!("{layer}hc_{part}_base"), Kind::F32, &[24])?,
        norm: pack.tensor(&format!("{layer}{part}_norm.weight"), Kind::Bf16, &[HIDDEN])?,
    })
}

fn attention(pack: &Pack, layer: &str) -> Result<Attention> {
    let at = |name: &str| format!("{layer}attn.{name}");
    Ok(Attention {
        down: fp8(pack, &at("wq_a"), 1280, HIDDEN)?,
        query_norm: pack.tensor(&at("q_norm.weight"), Kind::Bf16, &[1280])?,
        up: fp8(pack, &at("wq_b"), HEADS * HEAD_WIDTH, 1280)?,
        keys: fp8(pack, &at("wkv"), HEAD_WIDTH, HIDDEN)?,
        key_norm: pack.tensor(&at("kv_norm.weight"), Kind::Bf16, &[HEAD_WIDTH])?,
        sink: pack.tensor(&at("attn_sink"), Kind::F32, &[HEADS])?,
        join: fp8(pack, &at("wo_a"), 8192, 4096)?,
        out: fp8(pack, &at("wo_b"), HIDDEN, 8192)?,
    })
}

fn feed_forward(pack: &Pack, layer: &str, experts: usize) -> Result<FeedForward> {
    let at = |name: &str| format!("{layer}ffn.{name}");
    let image = at("gate.bias_vl");
    Ok(FeedForward {
        gate: pack.tensor(&at("gate.weight"), Kind::Bf16, &[experts, HIDDEN])?,
        bias: pack.tensor(&at("gate.bias"), Kind::F32, &[experts])?,
        image_bias: pack.has(&image).then(|| pack.tensor(&image, Kind::F32, &[experts])).transpose()?,
        shared: Shared {
            w1: fp8(pack, &at("shared_experts.w1"), INNER, HIDDEN)?,
            w3: fp8(pack, &at("shared_experts.w3"), INNER, HIDDEN)?,
            w2: fp8(pack, &at("shared_experts.w2"), HIDDEN, INNER)?,
        },
        experts: bind_experts(pack, &at("experts."), experts)?,
    })
}

/// One matrix of each expert, while they are collected.
#[derive(Default)]
struct Found {
    weights: Vec<Place<u128>>,
    scales: Vec<Place<u8>>,
    /// Where the rows of all experts start, one expert after the other.
    starts: Vec<u32>,
    coded: usize,
}

impl Found {
    fn add(&mut self, pack: &Pack, name: &str, rows: usize, columns: usize) -> Result<()> {
        self.weights.push(pack.tensor::<u8>(&format!("{name}.weight"), Kind::Fp4, &[rows, columns / 2])?.place()?);
        let (name, shape) = (format!("{name}.scale"), [rows, columns / SCALED]);
        let (scale, coded) = pack.scales(&name, shape)?;
        self.scales.push(scale.place()?);
        if coded {
            self.coded += 1;
            let bytes = pack.device().get_now(&scale, ..)?;
            self.starts.extend(row_starts(&bytes, shape[0], shape[1]).during(&name)?);
        }
        Ok(())
    }
}

/// `bind_experts_with_prefix`. The original can also do with experts of which only some have coded scales. No pack has
/// that, and it is an error here.
fn bind_experts(pack: &Pack, prefix: &str, count: usize) -> Result<Experts> {
    let device = pack.device();
    // The original goes through the matrices in this order: w1, w3, w2.
    let shapes = [("1", INNER, HIDDEN), ("3", INNER, HIDDEN), ("2", HIDDEN, INNER)];
    let mut found: [Found; 3] = Default::default();
    for expert in 0..count {
        for (found, (which, rows, columns)) in found.iter_mut().zip(shapes) {
            found.add(pack, &format!("{prefix}{expert}.w{which}"), rows, columns)?;
        }
    }
    let coded = found[0].coded > 0;
    check!(found.iter().all(|found| found.coded == if coded { count } else { 0 }), "only some of `{prefix}` are coded");

    let name = |what: String| format!("{prefix}{what}");
    let mut starts = Vec::new();
    if coded {
        for (found, (which, ..)) in found.iter().zip(shapes) {
            starts.push(device.fixed(&name(format!("s{which}_starts")), &found.starts)?);
        }
    }
    let mut weights = Vec::new();
    for (found, (which, ..)) in found.iter().zip(shapes) {
        weights.push(device.table(&name(format!("w{which}_at")), &found.weights)?);
    }
    let mut scales = Vec::new();
    for (found, (which, ..)) in found.iter().zip(shapes) {
        scales.push(device.table(&name(format!("s{which}_at")), &found.scales)?);
    }
    let mut rows_at = Vec::new();
    for (matrix, (which, rows, _)) in shapes.iter().enumerate() {
        let of = |expert: usize| match starts.get(matrix) {
            Some(starts) => starts.place()?.part(expert * rows..(expert + 1) * rows),
            None => Ok(Place::nowhere()),
        };
        let places = (0..count).map(of).collect::<Result<Vec<_>>>()?;
        rows_at.push(device.table(&name(format!("s{which}_rows")), &places)?);
    }

    let tiles = |found: &Found, rows: usize, columns: usize, tile: Tile| -> Result<Vec<[u64; 16]>> {
        found.weights.iter().map(|place| tile.of(place.address(), rows, columns / 2)).collect()
    };
    let up = Tile { columns: 64, rows: 96, wide: true, fetch: true };
    let (tiles_1, tiles_3) = (tiles(&found[0], INNER, HIDDEN, up)?, tiles(&found[1], INNER, HIDDEN, up)?);
    let mut tiles_1_to = device.unwritten(name("w1_tiles".into()), count)?;
    let mut tiles_3_to = device.unwritten(name("w3_tiles".into()), count)?;
    device.put_now(&mut tiles_1_to, 0, &tiles_1)?;
    device.put_now(&mut tiles_3_to, 0, &tiles_3)?;
    let down = Tile { columns: 64, rows: 256, wide: true, fetch: false };
    let tiles_2 = device.fixed(&name("w2_tiles".into()), &tiles(&found[2], HIDDEN, INNER, down)?)?;
    let narrow = Tile { columns: 32, rows: 96, wide: false, fetch: true };
    let mut narrow_tiles = None;
    if coded {
        let mut both = tiles(&found[0], INNER, HIDDEN, narrow)?;
        both.extend(tiles(&found[1], INNER, HIDDEN, narrow)?);
        narrow_tiles = Some(device.fixed(&name("w1_pipe_tiles".into()), &both)?);
    }

    let (mut weights, mut scales, mut rows_at) = (weights.into_iter(), scales.into_iter(), rows_at.into_iter());
    let mut next = |tiles| {
        let (weights, scales, rows) = (weights.next(), scales.next(), rows_at.next());
        let there = "each of the three matrices has its tables";
        Matrices { weights: weights.expect(there), scales: scales.expect(there), rows: rows.expect(there), tiles }
    };
    Ok(Experts {
        w1: next(tiles_1_to.promise_fixed()),
        w3: next(tiles_3_to.promise_fixed()),
        w2: next(tiles_2),
        narrow_tiles,
    })
}

/// What a kernel copies at once from a matrix of bytes into shared memory.
#[derive(Clone, Copy)]
struct Tile {
    columns: u32,
    rows: u32,
    /// Whether 64 bytes lie together in shared memory, or 32.
    wide: bool,
    /// Whether the L2 cache fetches 128 bytes at a time.
    fetch: bool,
}

impl Tile {
    /// The description of a matrix that the GPU's copies take. `encode_tma_2d_u8_raw`.
    fn of(self, address: u64, rows: usize, columns: usize) -> Result<[u64; 16]> {
        check!(address.is_multiple_of(16) && columns.is_multiple_of(16), "tiles need rows that start at 16 bytes");
        let (size, stride) = ([columns as u64, rows as u64], [columns as u64]);
        let (tile, step) = ([self.columns, self.rows], [1u32, 1]);
        let together = if self.wide {
            sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_64B
        } else {
            sys::CUtensorMapSwizzle_enum_CU_TENSOR_MAP_SWIZZLE_32B
        };
        let fetch = if self.fetch {
            sys::CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_L2_128B
        } else {
            sys::CUtensorMapL2promotion_enum_CU_TENSOR_MAP_L2_PROMOTION_NONE
        };
        // SAFETY: it is 128 bytes of plain numbers, for which zeros are fine.
        let mut map: sys::CUtensorMap = unsafe { std::mem::zeroed() };
        // SAFETY: the arrays have two elements each, as many as there are dimensions, or one for the only stride. The
        // address is that of a matrix of this size.
        unsafe {
            sys::cuTensorMapEncodeTiled(
                &mut map,
                sys::CUtensorMapDataType_enum_CU_TENSOR_MAP_DATA_TYPE_UINT8,
                2,
                address as *mut std::ffi::c_void,
                size.as_ptr(),
                stride.as_ptr(),
                tile.as_ptr(),
                step.as_ptr(),
                sys::CUtensorMapInterleave_enum_CU_TENSOR_MAP_INTERLEAVE_NONE,
                together,
                fetch,
                sys::CUtensorMapFloatOOBfill_enum_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            )
        }
        .result()
        .during("describe the tiles of a matrix")?;
        // SAFETY: both are 128 bytes, and any numbers are fine.
        Ok(unsafe { std::mem::transmute::<sys::CUtensorMap, [u64; 16]>(map) })
    }
}

fn bind_layer(pack: &Pack, kernels: &Kernels, number: usize) -> Result<Layer> {
    let layer = format!("layers.{number}.");
    let at = |name: &str| format!("{layer}attn.{name}");
    let (attention_mix, forward_mix) = (mix(pack, &layer, "attn")?, mix(pack, &layer, "ffn")?);
    let attention = attention(pack, &layer)?;
    let compressor = if SOURCES.contains(&number) {
        let gate = || pack.tensor(&at("compressor.wgate.weight"), Kind::Bf16, &[1, HIDDEN]);
        Some(Compressor {
            keys: pack.tensor(&at("compressor.wkv.weight"), Kind::Bf16, &[HEAD_WIDTH, HIDDEN])?,
            norm: pack.tensor(&at("compressor.norm.weight"), Kind::Bf16, &[HEAD_WIDTH])?,
            gate: halves(number).then(gate).transpose()?,
            index_keys: pack.tensor(&at("indexer.wk.weight"), Kind::Bf16, &[128, HEAD_WIDTH])?,
            index_norm: pack.tensor(&at("indexer.k_norm.weight"), Kind::Bf16, &[128])?,
        })
    } else {
        None
    };
    let chooser = if CHOOSERS.contains(&number) {
        Some(Chooser {
            queries: fp8(pack, &at("indexer.wq_b"), 4096, 1280)?,
            weights: pack.tensor(&at("indexer.weights_proj.weight"), Kind::Bf16, &[32, HIDDEN])?,
        })
    } else {
        None
    };
    let forward = feed_forward(pack, &layer, EXPERTS)?;
    let engram =
        if ENGRAM_LAYERS.contains(&number) { Some(bind_engram(pack, kernels, &layer)?) } else { None };
    Ok(Layer { attention_mix, forward_mix, attention, compressor, chooser, forward, engram })
}

/// The Engram's weights, and `build_engram_weight_product`. The product of two bf16 numbers always fits a float unless
/// it is too small, and the original goes on without the product then. These weights have none that small, so that is
/// an error here.
fn bind_engram(pack: &Pack, kernels: &Kernels, layer: &str) -> Result<Engram> {
    let (device, stream) = (pack.device(), pack.device().default_stream());
    let query = pack.tensor(&format!("{layer}engram.q_weight"), Kind::Bf16, &[4, HIDDEN])?;
    let key = pack.tensor(&format!("{layer}engram.k_weight"), Kind::Bf16, &[4, HIDDEN])?;
    let table = fp8(pack, &format!("{layer}engram.wkv"), 25600, 6144)?;
    let mut product = device.unwritten(format!("{layer}engram.product"), 4 * HIDDEN)?;
    let mut inexact = device.unwritten::<u32>("inexact", 1)?;
    device.fill_now(&mut inexact, .., 0)?;
    let program = &kernels.streams.multiply_weights;
    let launch = kernels.one(4, 256, |shape| program.prepare_multiply_weights(shape))?;
    // The weights could be f32 too.
    program.multiply_weights(
        &stream,
        &launch,
        &*stream.nothing()?,
        &*stream.read(&query, ..)?,
        &*stream.nothing()?,
        &*stream.read(&key, ..)?,
        &mut *stream.write(&mut product, ..)?,
        &*stream.write(&mut inexact, ..)?.shared()?,
    )?;
    let inexact = device.get_now(&inexact, ..)?[0];
    check!(inexact == 0, "{inexact} products of the weights of `{layer}engram` don't fit a float");
    Ok(Engram { query, key, product: product.fix()?, table })
}

/// `bind_dspark_from_pack`.
fn bind_draft(pack: &Pack) -> Result<Draft> {
    let states = fp8(pack, "mtp.0.main_proj", HIDDEN, 3 * HIDDEN)?;
    let states_norm = pack.tensor("mtp.0.main_norm.weight", Kind::Bf16, &[HIDDEN])?;
    let layers = (0..DRAFT_LAYERS).map(|number| {
        let layer = format!("mtp.{number}.");
        let (attention_mix, forward_mix) = (mix(pack, &layer, "attn")?, mix(pack, &layer, "ffn")?);
        let (attention, forward) = (attention(pack, &layer)?, feed_forward(pack, &layer, DRAFT_EXPERTS)?);
        Ok(DraftLayer { attention_mix, forward_mix, attention, forward })
    });
    Ok(Draft {
        states,
        states_norm,
        layers: layers.collect::<Result<_>>()?,
        norm: pack.tensor("mtp.2.norm.weight", Kind::Bf16, &[HIDDEN])?,
        markov_embed: pack.tensor("mtp.2.markov_head.embed.weight", Kind::Bf16, &[VOCABULARY, 256])?,
        markov_head: pack.tensor("mtp.2.markov_head.head.weight", Kind::Bf16, &[VOCABULARY, 256])?,
        confidence: pack.tensor("mtp.2.confidence_head.proj.weight", Kind::Bf16, &[1, HIDDEN + 256])?,
    })
}

/// `build_lmhead_g16_from_bf16`. It waits for all that came before, so that the weights can be read on any stream.
fn pack_head(device: &Device, kernels: &Kernels, head: &Fixed<u16>) -> Result<PackedHead> {
    let mut coarse = device.unwritten("head.coarse", HEAD_ROWS * 1440)?;
    let mut rest = device.unwritten("head.residual", HEAD_ROWS * 1440)?;
    let mut bounds = device.unwritten("head.bound1", HEAD_ROWS)?;
    let mut finer = device.unwritten("head.bound2", HEAD_ROWS)?;
    let (stream, program) = (device.default_stream(), &kernels.pending.weights);
    let launch = kernels.one(HEAD_ROWS, 160, |shape| program.prepare_pack_head(shape))?;
    program.pack_head(
        &stream,
        &launch,
        &*stream.read(head, ..)?,
        &mut *stream.write(&mut coarse, ..)?,
        &mut *stream.write(&mut rest, ..)?,
        &mut *stream.write(&mut bounds, ..)?,
        &mut *stream.write(&mut finer, ..)?,
    )?;
    device.settle()?;
    Ok(PackedHead { coarse: coarse.fix()?, rest: rest.fix()?, bounds: bounds.fix()?, finer: finer.fix()? })
}
