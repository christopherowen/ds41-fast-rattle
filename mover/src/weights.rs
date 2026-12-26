//! The weights, by what they are for. `src/runtime/20_weights.cuh` and `Ds41ModelWeights`.
//!
//! Most are parts of the pack, as `pack` put it on the GPU. What is made here from it: the scales of dense layers whose
//! rows are coded, the tables with the experts' addresses, the product of the Engram's weights, and the packed head.
//! Every shape is checked, so nothing after this has to ask for one.

use crate::check;
use crate::device::Device;
use crate::error::{During, Result};
use crate::kernels::Kernels;
use crate::long::experts::PIPED;
use crate::memory::{Fixed, Place, Table};
use crate::model::{
    CHOOSERS, DRAFT_EXPERTS, DRAFT_LAYERS, ENGRAM_LAYERS, EXPERTS, HEAD_ROWS, HEAD_WIDTH, HEADS, HIDDEN, INNER, LAYERS,
    RANKS, SCALED, SOURCES, VOCABULARY, halves,
};
use crate::pack::{ExpertFile, Kind, Pack, row_starts, rows};
use crate::pictures::encoder::{INNER as IMAGE_INNER, TILED, WIDTH};
use crate::pictures::PATCH;
use crate::tiles::Tile;
use std::path::Path;

#[path = "weights/compact.rs"]
mod compact;
pub use crate::embed::Embedding;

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
    /// One score per token or a separate score for each of the 512 key channels.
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

/// A paged layer has the same scale and row tables, but no weight pointers or tile descriptors.
/// Only the eager type can go to the existing passes and graphs.
pub struct Scales {
    pub scales: Table<u8>,
    pub rows: Table<u32>,
    /// Owns the backing GPU scale slab when decoded from an external `DS41EXPB` file (`None` for embedded `Pack` scales).
    _backing: Option<Fixed<u8>>,
    _row_backing: Option<Fixed<u32>>,
}

pub struct PagedExperts {
    pub w1: Scales,
    pub w3: Scales,
    pub w2: Scales,
}

impl PagedExperts {
    /// Only compact::Slab owns a row backing. Its encoder emits tag 2
    /// (2 + blocks/4 bytes) or tag 0 (1 + blocks bytes). No shorter
    /// representation can mask an escape in a minimum-length matrix.
    /// Embedded tables can contain legacy one-bit rows and must not opt in.
    pub(crate) fn compact_strides(&self) -> bool {
        self.w1._row_backing.is_some() && self.w3._row_backing.is_some() && self.w2._row_backing.is_some()
    }
}

pub struct FeedForward<E = Experts> {
    pub gate: Fixed<u16>,
    pub bias: Fixed<f32>,
    /// The bias for tokens of images.
    pub image_bias: Option<Fixed<f32>>,
    pub shared: Shared,
    pub experts: E,
}

/// Four weights for each number of a row, one for each stream.
pub struct Engram {
    pub query: Fixed<u16>,
    pub key: Fixed<u16>,
    /// `query` times `key`.
    pub product: Fixed<f32>,
    pub table: Fp8,
}

pub struct Layer<E = Experts> {
    pub attention_mix: Mix,
    pub forward_mix: Mix,
    pub attention: Attention,
    pub compressor: Option<Compressor>,
    pub chooser: Option<Chooser>,
    pub forward: FeedForward<E>,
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

/// Per-rank MoE inner width for `world_size in 1..=4` (`ds41_tp_layout.hpp`).
const fn inner_for_world(world_size: usize) -> Option<usize> {
    match world_size {
        1 => Some(2304),
        2 => Some(1152),
        3 => Some(768),
        4 => Some(INNER),
        _ => None,
    }
}

/// Output attention groups owned by `rank` for `world_size in 1..=4` (`8`; `4,4`; `3,3,2`; `2,2,2,2`).
const fn groups_for_world(rank: usize, world_size: usize) -> Option<usize> {
    if world_size == 0 || world_size > RANKS || rank >= world_size {
        return None;
    }
    let groups = 8;
    let base = groups / world_size;
    let spare = groups % world_size;
    Some(base + if rank < spare { 1 } else { 0 })
}

/// Attention heads owned by `rank` for `world_size in 1..=4` (`64`; `32,32`; `24,24,16`; `16,16,16,16`).
const fn heads_for_world(rank: usize, world_size: usize) -> Option<usize> {
    match groups_for_world(rank, world_size) {
        Some(groups) => Some(groups * (HEADS / 8)),
        None => None,
    }
}

/// `wo_a` output rows / `wo_b` input columns owned by `rank` for `world_size in 1..=4`
/// (`8192`; `4096,4096`; `3072,3072,2048`; `2048,2048,2048,2048`).
const fn o_mid_for_world(rank: usize, world_size: usize) -> Option<usize> {
    match groups_for_world(rank, world_size) {
        Some(groups) => Some(groups * 1024),
        None => None,
    }
}

/// Vocabulary rows owned by `rank` for `world_size in 1..=4`, aligned to `SCALED = 32` (`ds41_tp_layout.hpp`):
/// `129280`; `64640,64640`; `43104,43104,43072`; `32320,32320,32320,32320`.
const fn head_rows_for_world(rank: usize, world_size: usize) -> Option<usize> {
    if world_size == 0 || world_size > RANKS || rank >= world_size {
        return None;
    }
    if world_size == RANKS {
        return Some(HEAD_ROWS);
    }
    let blocks = VOCABULARY / SCALED;
    let base = blocks / world_size;
    let spare = blocks % world_size;
    Some((base + if rank < spare { 1 } else { 0 }) * SCALED)
}

/// The layers of the image model. `kVisionLayers`.
pub const IMAGE_LAYERS: usize = 32;

/// A matrix and a bias for each number that comes out, both in bf16.
pub struct Dense {
    pub weight: Fixed<u16>,
    pub bias: Fixed<u16>,
}

/// From a row to queries, keys and values, and from the heads back to a row. `wqkv` and `wo`.
pub struct ImageHeads {
    pub up: Dense,
    pub down: Dense,
}

pub struct ImageLayer {
    pub attention_norm: Fixed<u16>,
    pub heads: ImageHeads,
    pub forward_norm: Fixed<u16>,
    /// `mlp.w1`, which makes the gate and what goes through it, and `mlp.w2`.
    pub up: Fixed<u16>,
    pub down: Fixed<u16>,
}

/// What makes rows from a picture. `VisionWeights1214`.
pub struct ImageModel {
    pub patch: Dense,
    pub layers: Vec<ImageLayer>,
    pub norm: Fixed<u16>,
    /// `aligner.w1` and `aligner.w2`.
    pub up: Dense,
    pub down: Dense,
    /// The rows that begin a picture, end a line of it, and end it.
    pub start: Fixed<u16>,
    pub newline: Fixed<u16>,
    pub end: Fixed<u16>,
}

pub struct Weights<E = Experts> {
    pub rank: usize,
    pub ranks: usize,
    pub embed: Embedding,
    pub norm: Fixed<u16>,
    pub head: Fixed<u16>,
    pub layers: Vec<Layer<E>>,
    pub draft: Draft,
    pub packed_head: PackedHead,
    /// Only rank 0 has it, and its pack may leave it out. Then no order may bring a picture.
    pub images: Option<ImageModel>,
}

impl Weights {
    /// For passes of up to `most` rows. `bind_from_pack` and `build_lmhead_g16_from_bf16`.
    pub fn bind(pack: &Pack, kernels: &Kernels, most: usize) -> Result<Self> {
        let bound = Self::bind_with(pack, kernels, None, bind_experts)?;
        if let Some(plain) = bound.layers.iter().position(|layer| layer.forward.experts.narrow_tiles.is_none()) {
            check!(most < PIPED, "passes of {PIPED} rows need experts with coded scales, and layer {plain} has others. \
                                  Load it for fewer rows than that");
        }
        Ok(bound)
    }
}

impl Weights<PagedExperts> {
    /// Bind the model with main routed FP4 weights on disk for a 4-rank pack. Draft experts stay eager.
    /// This checks the entire expert directory before allocating the resident pack.
    pub fn load_paged(device: &Device, kernels: &Kernels, path: &Path, rank: usize) -> Result<(Self, ExpertFile)> {
        Self::load_paged_for_world(device, kernels, path, rank, RANKS)
    }

    /// Bind the model with main routed FP4 weights on disk for any TP world size `ranks in 1..=4`.
    /// Supports both embedded-expert `.ds41` packs and split `rank{r}.ds41` + `rank{r}.experts.bin` (`DS41EXPB`).
    pub fn load_paged_for_world(
        device: &Device, kernels: &Kernels, path: &Path, rank: usize, ranks: usize,
    ) -> Result<(Self, ExpertFile)> {
        check!(inner_for_world(ranks).is_some(), "unsupported world size {ranks}");
        let file = ExpertFile::open(path, rank, ranks)?;
        file.whole()?;
        let (pack, mut file, staged) = crate::embed::paged_pack(device, file, ranks)?;
        let weights = if file.has_external_experts() {
            let compact = ranks == 2 && std::env::var("DS41_TP2_COMPACT_SCALES").as_deref() == Ok("1");
            let mut storage = compact::Storage::default();
            let bound = Self::bind_with_mut(&pack, kernels, staged, |pack, layer, count, inner| {
                if compact {
                    compact::bind(pack.device(), &mut file, layer, count, inner, &mut storage)
                } else {
                    bind_external_scales(pack.device(), &mut file, layer, count)
                }
            })?;
            if compact {
                storage.report(rank);
            }
            bound
        } else {
            Self::bind_with(&pack, kernels, staged, bind_scales)?
        };
        Ok((weights, file))
    }
}

type Bind<E> = fn(&Pack, &str, usize, usize) -> Result<E>;

impl<E> Weights<E> {
    fn bind_with(pack: &Pack, kernels: &Kernels, staged: Option<Embedding>, bind: Bind<E>) -> Result<Self> {
        Self::bind_with_mut(pack, kernels, staged, |pack, layer, count, inner| {
            bind(pack, &format!("layers.{layer}.ffn.experts."), count, inner)
        })
    }

    fn bind_with_mut(
        pack: &Pack, kernels: &Kernels, staged: Option<Embedding>,
        mut bind: impl FnMut(&Pack, usize, usize, usize) -> Result<E>,
    ) -> Result<Self> {
        let inner = inner_for_world(pack.ranks)
            .ok_or_else(|| crate::error::Error(format!("the pack is for {} ranks, expected 1..={RANKS}", pack.ranks)))?;
        let head_rows = head_rows_for_world(pack.rank, pack.ranks)
            .ok_or_else(|| crate::error::Error(format!("invalid rank {} for {} ranks", pack.rank, pack.ranks)))?;
        let embed = match staged {
            None => pack.tensor::<u16>("embed.weight", Kind::Bf16, &[VOCABULARY, HIDDEN])?.into(),
            Some(staged) => staged,
        };
        let norm = pack.tensor("norm.weight", Kind::Bf16, &[HIDDEN])?;
        let head = pack.tensor("head.weight", Kind::Bf16, &[head_rows, HIDDEN])?;
        let layers = (0..LAYERS)
            .map(|layer| bind_layer(pack, kernels, layer, inner, |pack, _prefix, count, inner| bind(pack, layer, count, inner)))
            .collect::<Result<_>>()?;
        let draft = bind_draft(pack, inner)?;
        let packed_head = pack_head(pack.device(), kernels, &head, head_rows)?;
        let images = (pack.rank == 0 && pack.has("vision.norm.weight")).then(|| bind_images(pack)).transpose()?;
        Ok(Self { rank: pack.rank, ranks: pack.ranks, embed, norm, head, layers, draft, packed_head, images })
    }
}

/// `bind_vision_weights_from_pack`, for a pack that has the whole model and not a quarter of it.
fn bind_images(pack: &Pack) -> Result<ImageModel> {
    let line = |name: &str, len| pack.tensor(name, Kind::Bf16, &[len]);
    let matrix = |name: &str, makes, reads| pack.tensor(name, Kind::Bf16, &[makes, reads]);
    let dense = |name: &str, makes, reads| -> Result<Dense> {
        let (weight, bias) = (format!("{name}.weight"), format!("{name}.bias"));
        Ok(Dense { weight: matrix(&weight, makes, reads)?, bias: line(&bias, makes)? })
    };
    let layer = |layer| -> Result<ImageLayer> {
        let at = |name: &str| format!("vision.blocks.{layer}.{name}");
        Ok(ImageLayer {
            attention_norm: line(&at("norm1.weight"), WIDTH)?,
            heads: ImageHeads {
                up: dense(&at("attn.wqkv"), 3 * WIDTH, WIDTH)?,
                down: dense(&at("attn.wo"), WIDTH, WIDTH)?,
            },
            forward_norm: line(&at("norm2.weight"), WIDTH)?,
            up: matrix(&at("mlp.w1.weight"), 2 * IMAGE_INNER, WIDTH)?,
            down: matrix(&at("mlp.w2.weight"), WIDTH, IMAGE_INNER)?,
        })
    };
    Ok(ImageModel {
        patch: dense("vision.patch_embed.proj", WIDTH, PATCH)?,
        layers: (0..IMAGE_LAYERS).map(layer).collect::<Result<_>>()?,
        norm: line("vision.norm.weight", WIDTH)?,
        up: dense("aligner.w1", HIDDEN, TILED)?,
        down: dense("aligner.w2", HIDDEN, HIDDEN)?,
        start: line("image_start", HIDDEN)?,
        newline: line("image_newline", HIDDEN)?,
        end: line("image_end", HIDDEN)?,
    })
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
    let local_heads = heads_for_world(pack.rank, pack.ranks)
        .ok_or_else(|| crate::error::Error(format!("invalid rank {} for {} ranks", pack.rank, pack.ranks)))?;
    let local_o_mid = o_mid_for_world(pack.rank, pack.ranks)
        .ok_or_else(|| crate::error::Error(format!("invalid rank {} for {} ranks", pack.rank, pack.ranks)))?;
    let wq_b_shape = pack.shape(&at("wq_b.weight"))?;
    let (heads, o_mid) = if wq_b_shape == [HEADS * HEAD_WIDTH, 1280] {
        (HEADS, 8192)
    } else {
        check!(
            wq_b_shape == [local_heads * HEAD_WIDTH, 1280],
            "`{}` has shape {wq_b_shape:?}, expected [{}, 1280] or [{}, 1280]",
            at("wq_b.weight"),
            HEADS * HEAD_WIDTH,
            local_heads * HEAD_WIDTH
        );
        (local_heads, local_o_mid)
    };
    let wo_b_shape = pack.shape(&at("wo_b.weight"))?;
    let wo_b_cols = if wo_b_shape == [HIDDEN, 8192] {
        8192
    } else if wo_b_shape == [HIDDEN, local_o_mid] {
        local_o_mid
    } else {
        return Err(crate::error::Error(format!(
            "`{}` has shape {wo_b_shape:?}, expected [{HIDDEN}, 8192] or [{HIDDEN}, {local_o_mid}]",
            at("wo_b.weight")
        )));
    };
    Ok(Attention {
        down: fp8(pack, &at("wq_a"), 1280, HIDDEN)?,
        query_norm: pack.tensor(&at("q_norm.weight"), Kind::Bf16, &[1280])?,
        up: fp8(pack, &at("wq_b"), heads * HEAD_WIDTH, 1280)?,
        keys: fp8(pack, &at("wkv"), HEAD_WIDTH, HIDDEN)?,
        key_norm: pack.tensor(&at("kv_norm.weight"), Kind::Bf16, &[HEAD_WIDTH])?,
        sink: pack.tensor(&at("attn_sink"), Kind::F32, &[heads])?,
        join: fp8(pack, &at("wo_a"), o_mid, 4096)?,
        out: fp8(pack, &at("wo_b"), HIDDEN, wo_b_cols)?,
    })
}

fn feed_forward<E>(
    pack: &Pack, layer: &str, experts: usize, inner: usize, bind: impl FnOnce(&Pack, &str, usize, usize) -> Result<E>,
) -> Result<FeedForward<E>> {
    let at = |name: &str| format!("{layer}ffn.{name}");
    let image = at("gate.bias_vl");
    Ok(FeedForward {
        gate: pack.tensor(&at("gate.weight"), Kind::Bf16, &[experts, HIDDEN])?,
        bias: pack.tensor(&at("gate.bias"), Kind::F32, &[experts])?,
        image_bias: pack.has(&image).then(|| pack.tensor(&image, Kind::F32, &[experts])).transpose()?,
        shared: Shared {
            w1: fp8(pack, &at("shared_experts.w1"), inner, HIDDEN)?,
            w3: fp8(pack, &at("shared_experts.w3"), inner, HIDDEN)?,
            w2: fp8(pack, &at("shared_experts.w2"), HIDDEN, inner)?,
        },
        experts: bind(pack, &at("experts."), experts, inner)?,
    })
}

/// One matrix of each expert, while they are collected.
#[derive(Default)]
struct Found {
    weights: Vec<Place<u128>>,
    scales: Vec<Place<u8>>,
    /// Where the rows of all experts start, one expert after the other.
    starts: Vec<u32>,
}

impl Found {
    fn add_scale(&mut self, pack: &Pack, name: &str, rows: usize, columns: usize) -> Result<u32> {
        let (name, shape) = (format!("{name}.scale"), [rows, columns / SCALED]);
        let (scale, coded) = pack.scales(&name, shape)?;
        self.scales.push(scale.place()?);
        if coded {
            let bytes = pack.device().get_now(&scale, ..)?;
            self.starts.extend(row_starts(&bytes, shape[0], shape[1]).during(&name)?);
        }
        Ok(if coded { 5 } else { 3 })
    }
}

// Intermediate tables, in the order of uploads in bind_experts_with_prefix. Build weight tables
// between row starts and scales only when the caller also supplies the weights.
struct Tables {
    found: [Found; 3],
    weights: Vec<Table<u128>>,
    scales: PagedExperts,
    coded: bool,
}

/// `bind_experts_with_prefix`. The original can also do with experts of which only some have coded scales. No pack has
/// that, and it is an error here.
fn tables(pack: &Pack, prefix: &str, count: usize, inner: usize, eager: bool) -> Result<Tables> {
    let device = pack.device();
    // The original goes through the matrices in this order: w1, w3, w2.
    let shapes = [("1", inner, HIDDEN), ("3", inner, HIDDEN), ("2", HIDDEN, inner)];
    let mut kinds = Vec::new();
    let mut found: [Found; 3] = Default::default();
    for expert in 0..count {
        for (found, (which, rows, columns)) in found.iter_mut().zip(shapes) {
            let name = format!("{prefix}{expert}.w{which}");
            if eager {
                let weight = pack.tensor::<u8>(&format!("{name}.weight"), Kind::Fp4, &[rows, columns / 2])?;
                found.weights.push(weight.place()?);
            }
            kinds.push(found.add_scale(pack, &name, rows, columns)?);
        }
    }
    let coded = mover_disk::rules::expert_scales(&kinds, count as u32)
        .ok_or_else(|| crate::error::Error(format!("bad scale encodings for `{prefix}`")))?;

    let name = |what: String| format!("{prefix}{what}");
    let mut starts = Vec::new();
    if coded {
        for (found, (which, ..)) in found.iter().zip(shapes) {
            starts.push(device.fixed(&name(format!("s{which}_starts")), &found.starts)?);
        }
    }
    let mut weights = Vec::new();
    if eager {
        for (found, (which, ..)) in found.iter().zip(shapes) {
            weights.push(device.table(&name(format!("w{which}_at")), &found.weights)?);
        }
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

    let mut pairs = scales.into_iter().zip(rows_at);
    let mut next = || {
        let (scales, rows) = pairs.next().expect("each matrix has both tables");
        Scales { scales, rows, _backing: None, _row_backing: None }
    };
    let scales = PagedExperts { w1: next(), w3: next(), w2: next() };
    Ok(Tables { found, weights, scales, coded })
}

fn bind_scales(pack: &Pack, prefix: &str, count: usize, inner: usize) -> Result<PagedExperts> {
    Ok(tables(pack, prefix, count, inner, false)?.scales)
}

/// Uploads decoded raw UE8M0 scales from an external `DS41EXPB` `rank{r}.experts.bin` file
/// into three contiguous per-layer device slabs (`s1`, `s3`, `s2`), keeping `rows` empty (plain scales).
fn bind_external_scales(device: &Device, file: &mut ExpertFile, layer: usize, count: usize) -> Result<PagedExperts> {
    let mut slabs: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut strides = [0usize; 3];
    for expert in 0..count {
        let sc = file.scales_direct(layer, expert)?;
        for m in 0..3 {
            if expert == 0 {
                strides[m] = sc.bytes[m].len();
                slabs[m].reserve(strides[m] * count);
            } else {
                check!(sc.bytes[m].len() == strides[m], "inconsistent DS41EXPB scale size at L{layer} E{expert}");
            }
            slabs[m].extend_from_slice(&sc.bytes[m]);
        }
    }
    let nowhere = vec![Place::nowhere(); count];
    let build = |which: &str, data: &[u8], stride: usize| -> Result<Scales> {
        let fixed = device.fixed(&format!("layers.{layer}.ffn.experts.s{which}_ext"), data)?;
        let base = fixed.place()?;
        let places = (0..count)
            .map(|e| base.part(e * stride..(e + 1) * stride))
            .collect::<Result<Vec<_>>>()?;
        let scales = device.table(&format!("layers.{layer}.ffn.experts.s{which}_at"), &places)?;
        let rows = device.table(&format!("layers.{layer}.ffn.experts.s{which}_rows"), &nowhere)?;
        Ok(Scales { scales, rows, _backing: Some(fixed), _row_backing: None })
    };
    Ok(PagedExperts {
        w1: build("1", &slabs[0], strides[0])?,
        w3: build("3", &slabs[1], strides[1])?,
        w2: build("2", &slabs[2], strides[2])?,
    })
}

fn bind_experts(pack: &Pack, prefix: &str, count: usize, inner: usize) -> Result<Experts> {
    let Tables { found, weights, scales, coded } = tables(pack, prefix, count, inner, true)?;
    let device = pack.device();
    let name = |what: String| format!("{prefix}{what}");
    let tiles = |found: &Found, rows: usize, columns: usize, tile: Tile| -> Result<Vec<[u64; 16]>> {
        found.weights.iter().map(|place| tile.of(place.address(), rows, columns / 2)).collect()
    };
    let up = Tile { columns: 64, rows: 96, fetch: 128 };
    let (tiles_1, tiles_3) = (tiles(&found[0], inner, HIDDEN, up)?, tiles(&found[1], inner, HIDDEN, up)?);
    let mut tiles_1_to = device.unwritten(name("w1_tiles".into()), count)?;
    let mut tiles_3_to = device.unwritten(name("w3_tiles".into()), count)?;
    device.put_now(&mut tiles_1_to, 0, &tiles_1)?;
    device.put_now(&mut tiles_3_to, 0, &tiles_3)?;
    let down = Tile { columns: 64, rows: 256, fetch: 0 };
    let tiles_2 = device.fixed(&name("w2_tiles".into()), &tiles(&found[2], HIDDEN, inner, down)?)?;
    let narrow = Tile { columns: 32, rows: 96, fetch: 128 };
    let mut narrow_tiles = None;
    if coded {
        let mut both = tiles(&found[0], inner, HIDDEN, narrow)?;
        both.extend(tiles(&found[1], inner, HIDDEN, narrow)?);
        narrow_tiles = Some(device.fixed(&name("w1_pipe_tiles".into()), &both)?);
    }

    let mut weights = weights.into_iter();
    let mut next = |tiles, Scales { scales, rows, .. }| {
        let weights = weights.next().expect("each eager matrix has its weights");
        Matrices { weights, scales, rows, tiles }
    };
    Ok(Experts {
        w1: next(tiles_1_to.promise_fixed(), scales.w1),
        w3: next(tiles_3_to.promise_fixed(), scales.w3),
        w2: next(tiles_2, scales.w2),
        narrow_tiles,
    })
}

fn gate_shape(shape: &[usize]) -> bool {
    matches!(shape, [1 | HEAD_WIDTH, HIDDEN])
}

#[test]
fn gate_shapes() {
    for rows in [1, 512] {
        assert!(gate_shape(&[rows, 5120]));
        assert!(!gate_shape(&[rows, 5121]));
        assert!(!gate_shape(&[rows, 5120, 1]));
    }
    for rows in [0, 2, 511, 513, usize::MAX] {
        assert!(!gate_shape(&[rows, 5120]));
    }
    assert!(!gate_shape(&[5120]));
}

#[test]
fn tp_world_layouts() {
    assert_eq!(inner_for_world(1), Some(2304));
    assert_eq!(inner_for_world(2), Some(1152));
    assert_eq!(inner_for_world(3), Some(768));
    assert_eq!(inner_for_world(4), Some(INNER));
    assert_eq!(inner_for_world(0), None);
    assert_eq!(inner_for_world(5), None);

    assert_eq!(heads_for_world(0, 1), Some(64));
    assert_eq!((0..2).map(|r| heads_for_world(r, 2).unwrap()).collect::<Vec<_>>(), vec![32, 32]);
    assert_eq!((0..3).map(|r| heads_for_world(r, 3).unwrap()).collect::<Vec<_>>(), vec![24, 24, 16]);
    assert_eq!((0..4).map(|r| heads_for_world(r, 4).unwrap()).collect::<Vec<_>>(), vec![16, 16, 16, 16]);

    assert_eq!(o_mid_for_world(0, 1), Some(8192));
    assert_eq!((0..2).map(|r| o_mid_for_world(r, 2).unwrap()).collect::<Vec<_>>(), vec![4096, 4096]);
    assert_eq!((0..3).map(|r| o_mid_for_world(r, 3).unwrap()).collect::<Vec<_>>(), vec![3072, 3072, 2048]);
    assert_eq!((0..4).map(|r| o_mid_for_world(r, 4).unwrap()).collect::<Vec<_>>(), vec![2048, 2048, 2048, 2048]);

    for world in 1..=4 {
        let rows: Vec<usize> = (0..world).map(|r| head_rows_for_world(r, world).unwrap()).collect();
        assert_eq!(rows.iter().sum::<usize>(), VOCABULARY);
        assert!(rows.iter().all(|&n| n % SCALED == 0));
    }
    assert_eq!(head_rows_for_world(0, 1), Some(129_280));
    assert_eq!(head_rows_for_world(0, 2), Some(64_640));
    assert_eq!(head_rows_for_world(1, 2), Some(64_640));
    assert_eq!(head_rows_for_world(0, 3), Some(43_104));
    assert_eq!(head_rows_for_world(1, 3), Some(43_104));
    assert_eq!(head_rows_for_world(2, 3), Some(43_072));
    assert_eq!(head_rows_for_world(0, 4), Some(HEAD_ROWS));
    assert_eq!(head_rows_for_world(2, 2), None);
    assert_eq!(head_rows_for_world(0, 0), None);
}

fn bind_layer<E>(
    pack: &Pack, kernels: &Kernels, number: usize, inner: usize,
    bind: impl FnOnce(&Pack, &str, usize, usize) -> Result<E>,
) -> Result<Layer<E>> {
    let layer = format!("layers.{number}.");
    let at = |name: &str| format!("{layer}attn.{name}");
    let (attention_mix, forward_mix) = (mix(pack, &layer, "attn")?, mix(pack, &layer, "ffn")?);
    let attention = attention(pack, &layer)?;
    let compressor = if SOURCES.contains(&number) {
        let gate = || {
            let name = at("compressor.wgate.weight");
            let shape = pack.shape(&name)?;
            check!(gate_shape(shape), "invalid compressor gate `{name}` of {shape:?}");
            pack.tensor(&name, Kind::Bf16, shape)
        };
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
    let forward = feed_forward(pack, &layer, EXPERTS, inner, bind)?;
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
fn bind_draft(pack: &Pack, inner: usize) -> Result<Draft> {
    let states = fp8(pack, "mtp.0.main_proj", HIDDEN, 3 * HIDDEN)?;
    let states_norm = pack.tensor("mtp.0.main_norm.weight", Kind::Bf16, &[HIDDEN])?;
    let layers = (0..DRAFT_LAYERS).map(|number| {
        let layer = format!("mtp.{number}.");
        let (attention_mix, forward_mix) = (mix(pack, &layer, "attn")?, mix(pack, &layer, "ffn")?);
        let (attention, forward) =
            (attention(pack, &layer)?, feed_forward(pack, &layer, DRAFT_EXPERTS, inner, bind_experts)?);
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
fn pack_head(device: &Device, kernels: &Kernels, head: &Fixed<u16>, head_rows: usize) -> Result<PackedHead> {
    let mut coarse = device.unwritten("head.coarse", head_rows * 1440)?;
    let mut rest = device.unwritten("head.residual", head_rows * 1440)?;
    let mut bounds = device.unwritten("head.bound1", head_rows)?;
    let mut finer = device.unwritten("head.bound2", head_rows)?;
    let (stream, program) = (device.default_stream(), &kernels.head.pack_head);
    let launch = kernels.one(head_rows, 160, |shape| program.prepare_pack_head(shape))?;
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
