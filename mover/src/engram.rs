//! The rows that layers 1 and 14 look up by a token and the three before it, and how they go into the streams.
//! `run_engram_layer` of `src/runtime/24_engram_kv_write.cuh`, `run_engram_wkv_proj` of `23_cqsp_comm.cuh`, and
//! `37_early_work.cuh`. The rows come from a `Store`.
//!
//! A prompt's pass calls `begin`, for each of the two layers `run`, and `end`. A decode pass is cut into graphs, and a
//! graph can't have what the host does. So it calls `begin`, and `bring` before each graph, and `run` only does what
//! goes into the graph.

pub mod disk;
pub mod early;
pub mod fours;
pub mod store;

use crate::check;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernels::On;
use crate::layers::plan::{self, Form, Halves};
use crate::layers::{EPSILON, Rows};
use crate::memory::{Buffer, Fixed, Pinned, Plain, Read, Write};
use crate::model::{ENGRAM_LAYERS, HIDDEN, RANKS};
use crate::mover::Loaded;
use crate::orders::Answer;
use crate::products::{self, Coded, Large, Part};
use crate::weights::{self, Fp8, Weights};
use early::{EARLY, Early};
use ds41_common::Quad;
use fours::{BLOCK, Four};
use std::ops::Range;
use std::rc::Rc;
use store::Store;

/// The numbers of a row that is looked up, and of the keys and values that are made of it: a row for each stream and a
/// value for all four. `kEngramFlatDim` and `kEngramKvOutDim`.
pub const LOOKED: usize = 6144;
pub const MADE: usize = 5 * HIDDEN;
/// The most rows of a prompt whose keys and values the ranks share. `kShardEngramWkvMaxM`.
const SHARED: usize = 128;

// A TP2 gather of M rows yields [rank, row, MADE/2]. The gate consumes
// [row, rank, MADE/2]. Keep all permutations in one immutable allocation so
// capture and replay never have to upload a map or reuse a mutable scratch slot.
fn half_slots(count: usize) -> Range<usize> {
    debug_assert!((1..=EARLY).contains(&count));
    count * (count - 1)..count * (count + 1)
}

fn half_order() -> Vec<u32> {
    (1..=EARLY as u32)
        .flat_map(|m| (0..m).flat_map(move |r| [r, m + r]))
        .collect()
}

#[test]
fn tp2_engram_half_order_restores_the_gate_input() {
    let slots = half_order();
    let mut start = 0;
    for m in 1..=EARLY {
        let range = half_slots(m);
        assert_eq!(range.start, start);
        start = range.end;
        let order = &slots[range];
        assert_eq!(order.len(), m * 2);
        // Check every column, including the key that crosses the rank boundary.
        let half = MADE / 2;
        let input: Vec<_> = (0..2)
            .flat_map(|rank| (0..m).flat_map(move |row| {
                let first = row * MADE + rank * half;
                first..first + half
            }))
            .collect();
        for (out, &slot) in order.iter().enumerate() {
            let from = slot as usize * half;
            assert!(
                input[from..from + half]
                    .iter()
                    .copied()
                    .eq(out * half..(out + 1) * half)
            );
        }
    }
    assert_eq!(start, slots.len());
}

fn tp2_sparse_blocks_match(count: usize) -> bool {
    let first = mover_engram::rules::share_range(0..count as u32, 0, 2);
    first.end as usize == plan::sp_stride_for_world(2, count)
}

#[test]
fn tp2_store_covers_every_owned_token() {
    assert!(!tp2_sparse_blocks_match(8209));
    assert!(tp2_sparse_blocks_match(8211));
    for count in 2049..=16_384 {
        let sparse = tp2_sparse_blocks_match(count);
        let pass = mover_engram::rules::Pass { tokens: count as u32, first: count as u32, whole: !sparse };
        for rank in 0..2 {
            let own = plan::own_for_world(2, Form::Blocks, rank, 0, count);
            for token in [own.start, own.end - 1] {
                assert!(pass.wants_for_world(rank as u32, token as u32, 2));
                if sparse {
                    assert_eq!(pass.asker_for_world(token as u32, 2), rank as u32);
                }
            }
            // Existing Engram dedup and GEMM work on complete original blocks.
            for block in fours::blocks(count) {
                assert!(block.end <= own.start || block.start >= own.end
                    || (block.start >= own.start && block.end <= own.end));
            }
        }
    }
}

pub struct Engram {
    store: Rc<dyn Store>,
    rank: usize,
    world_size: usize,
    /// What the rows of the decode pass that runs now look up.
    few: Vec<Four>,
    /// The prompt's pass that runs now, or that has stopped between two layers.
    many: Option<Many>,
    /// The rows of a block. A decode pass has layer 14's in the other one, as they come before layer 1 has ended.
    /// `d_engram_rows` and `d_engram_rows_l14`.
    looked: Buffer<u16>,
    looked_14: Buffer<u16>,
    /// The rows of a block without those that are the same as others, and for each row which of these it is.
    /// `d_engram_dedup_src` and `d_engram_dedup_map`.
    chosen: Buffer<u32>,
    sources: Buffer<u32>,
    /// The same for all of the pass's blocks of this rank.
    chosen_here: Pinned<u32>,
    sources_here: Pinned<u32>,
    batch_order: Option<Fixed<u32>>,
    pub early: Early,
}

struct Many {
    fours: Vec<Four>,
    blocks: Vec<Block>,
    /// Whether all ranks have all rows, and can share the product of a few.
    shares: bool,
}

/// Rows that are fetched together.
struct Block {
    rows: Range<usize>,
    /// Which of them this rank adds to its streams.
    own: Range<usize>,
    /// Where `chosen_here` and `sources_here` have what they are, if some of them are the same as others.
    alike: Option<[Range<usize>; 2]>,
}

/// Launches the product of `rows` rows with some columns of a table. A block makes a tile of so many rows and columns.
macro_rules! product {
    ($on:ident, $launch:ident, $prepare:ident, $threads:literal, [$high:literal, $wide:literal],
     $table:ident, $columns:ident, $rows:ident, $codes:ident, $scales:ident, $to:ident) => {{
        let On { kernels, stream, .. } = $on;
        let program = &kernels.moe.$launch;
        // The kernels count what they look at in groups with a scale.
        let (made, looked) = ($columns.len(), (LOOKED / 32) as u32);
        let blocks = [made.div_ceil($wide), $rows.div_ceil($high)];
        program.$launch(
            stream,
            &*kernels.two(blocks, [$threads, 1], |shape| program.$prepare(shape))?,
            &*stream.read($codes, ..$rows * LOOKED)?.of()?,
            &*stream.read($scales, ..$rows * LOOKED / 32)?,
            &*stream.read(&$table.weight, ..)?.of()?,
            &*stream.read(&$table.scale, ..)?,
            &mut *$to.of()?,
            $rows as u32,
            made as u32,
            looked,
            $columns.start as u32,
            0,
            looked,
            looked,
            0,
            made as u32,
            0,
            0,
        )?;
        Ok(())
    }};
}

/// The Engram's weights of a layer.
fn engram_of<E>(weights: &Weights<E>, layer: usize) -> Result<&weights::Engram> {
    weights.layers[layer].engram.as_ref().ok_or_else(|| Error(format!("layer {layer} has no Engram")))
}

impl Engram {
    /// For passes of up to `most` rows.
    pub fn new(device: &Device, most: usize, rank: usize, store: Rc<dyn Store>) -> Result<Self> {
        Self::new_for_world(device, most, rank, RANKS, store)
    }

    /// Unified TP1–TP4 constructor sizing `Early` and rank checks for `world_size`.
    pub fn new_for_world(
        device: &Device, most: usize, rank: usize, world_size: usize, store: Rc<dyn Store>,
    ) -> Result<Self> {
        check!((1..=RANKS).contains(&world_size), "unsupported Engram world_size {world_size}");
        check!(rank < world_size, "there is no rank {rank} in TP{world_size}");
        // A rank has all rows of a pass that isn't shared (TP1/TP2 Form::Many), or its share on TP3/TP4.
        let own = if world_size <= 2 { most } else { plan::SHARED.max(most / world_size + 2) };
        let batch_order = if world_size == 2 && store.present() && std::env::var("DS41_TP2_ENGRAM_BATCH").as_deref() == Ok("1") {
            eprintln!("TP2_ENGRAM_BATCH rank={rank} rows=2..={EARLY}");
            Some(device.fixed("d_engram_tp2_half_order", &half_order())?)
        } else {
            None
        };
        Ok(Self {
            store,
            rank,
            world_size,
            few: Vec::new(),
            many: None,
            looked: device.zeros("d_engram_rows", BLOCK * LOOKED)?,
            looked_14: device.zeros("d_engram_rows_l14", plan::FEW * LOOKED)?,
            chosen: device.zeros("d_engram_dedup_src", BLOCK)?,
            sources: device.zeros("d_engram_dedup_map", BLOCK)?,
            chosen_here: device.pinned("h_engram_dedup_src", own)?,
            sources_here: device.pinned("h_engram_dedup_map", own)?,
            batch_order,
            early: Early::new_for_world(device, world_size)?,
        })
    }

    /// Whether the underlying store has live Engram tables (false under `--no-engram`).
    pub fn is_present(&self) -> bool {
        self.store.present()
    }

    pub(crate) fn batch_enabled(&self) -> bool {
        self.batch_order.is_some()
    }

    /// Prefetches upcoming Engram 4-grams without touching `Loaded`.
    pub fn ahead_fours(&self, fours: &[Four]) -> Result<()> {
        self.store.ahead(fours)
    }

    /// `Order::Warm`, which comes before the first pass.
    pub fn agree(&self) -> Result<()> {
        self.store.agree()
    }

    /// A pass begins. `fours` is what its rows look up, and `first` how many of them are in the first half of a long
    /// prompt. If the pass stops between two layers, this comes before its first piece only.
    pub fn begin(&mut self, on: On<'_>, fours: Vec<Four>, form: Form, first: Option<usize>) -> Result<()> {
        self.begin_with_store(on, fours, form, first, form != Form::Many)
    }

    /// TP2 attention rounds its stride up to even for KV pairs. The store's sparse
    /// exchange uses ceil(m/2) instead. Fetch the whole pass when those disagree,
    /// otherwise rank 0 would use an unwritten row (e.g. token 4105 of 8209).
    /// The GPU still processes only each rank's exact block, without dummy tokens.
    pub(crate) fn begin_unaligned_tp2(&mut self, on: On<'_>, fours: Vec<Four>) -> Result<()> {
        check!(self.world_size == 2, "uneven Engram blocks require TP2");
        let sparse = tp2_sparse_blocks_match(fours.len());
        self.begin_with_store(on, fours, Form::Blocks, None, sparse)
    }

    fn begin_with_store(
        &mut self, on: On<'_>, fours: Vec<Four>, form: Form, first: Option<usize>, sparse: bool,
    ) -> Result<()> {
        if form == Form::Few {
            self.store.ahead(&fours)?;
            self.few = fours;
            return Ok(());
        }
        let rows = fours.len();
        check!(self.many.is_none(), "a prompt begins, and the last one hasn't ended");
        check!(first.is_some() == (form == Form::Two), "a prompt of {rows} rows in two halves, or in one");
        self.store.begin(&fours, first, sparse)?;
        let middle = first.unwrap_or(rows);
        check!(0 < middle && middle <= rows, "{middle} of {rows} rows are in the first half");
        let (mut blocks, mut chosen, mut sources) = (Vec::new(), Vec::new(), Vec::new());
        for half in [0..middle, middle..rows].into_iter().filter(|half| !half.is_empty()) {
            let own = plan::own_for_world(self.world_size, form, self.rank, half.start, half.end);
            for block in fours::blocks(half.len()) {
                let block = half.start + block.start..half.start + block.end;
                let from = own.start.clamp(block.start, block.end);
                let own = from..own.end.clamp(from, block.end);
                // For eight rows or less the original multiplies the whole block, since the kernel for so few adds up
                // in another order. A quarter of 640 rows is never that small.
                check!(own.is_empty() || own.len() > 8 || own == block, "a block with {} own rows", own.len());
                let alike = fours::unlike(&fours[own.clone()]).map(|found| {
                    let keep = |all: &mut Vec<u32>, new| {
                        let from = all.len();
                        all.extend::<Vec<u32>>(new);
                        from..all.len()
                    };
                    [keep(&mut chosen, found.chosen), keep(&mut sources, found.sources)]
                });
                blocks.push(Block { rows: block, own, alike });
            }
        }
        for (here, list) in [(&mut self.chosen_here, chosen), (&mut self.sources_here, sources)] {
            here.rewrite(on.stream, ..list.len())?.copy_from_slice(&list);
        }
        self.many = Some(Many { fours, blocks, shares: form == Form::Many });
        Ok(())
    }

    /// The last piece of a prompt's pass has ended, and the host has waited for it.
    pub fn end(&mut self) -> Result<()> {
        check!(self.many.take().is_some(), "a prompt ends that hasn't begun");
        self.store.end()
    }

    /// What the host does before the graph of a decode pass that begins with this layer. `forward_tokens` with
    /// `use_engram_split`.
    pub fn bring<E>(&mut self, on: On<'_>, first: usize, weights: &Weights<E>) -> Result<()> {
        let (stream, rows, early) = (on.stream, self.few.len(), &mut self.early);
        if first == ENGRAM_LAYERS[0] {
            early.read_table(on, weights, self.rank)?;
            self.store.fetch(on, first, &self.few, &mut stream.write(&mut self.looked, ..rows * LOOKED)?)?;
            early.stop();
            // The store may bring the rows of both layers by way of the same memory, so layer 14's have to wait.
            return if rows <= EARLY { early.after(stream) } else { Ok(()) };
        }
        if first != ENGRAM_LAYERS[1] {
            // Layer 0 starts, and the drafter has let its weights be read.
            early.stop();
            return Ok(());
        }
        let to = if rows <= EARLY { early.stream() } else { stream };
        let looked = &mut to.write(&mut self.looked_14, ..rows * LOOKED)?;
        self.store.fetch(On { stream: to, ..on }, first, &self.few, looked)?;
        if rows <= EARLY { early.make(on, weights, &self.looked_14, rows, self.rank) } else { Ok(()) }
    }

    /// How `run` goes on in the graph that begins with this layer: nothing else but this and the number of rows decides
    /// what it launches.
    pub fn way(&self, first: usize) -> u8 {
        (first == ENGRAM_LAYERS[1] && self.few.len() <= EARLY).into()
    }

    /// Adds what a layer looks up to the streams. The marks of `images` are for the rows of the pass: those of images
    /// get nothing. `run_engram_layer`.
    pub fn run<E>(
        &mut self, on: On<'_>, half: Halves, weights: &Weights<E>, images: Option<&Buffer<u8>>, rows: &mut Rows,
    ) -> Result<()> {
        match half.form {
            Form::Few => self.add_few(on, half, weights, rows),
            Form::Two | Form::Fourths => Err(Error::new("a layer with an Engram runs for each half of a long prompt")),
            Form::Many | Form::Blocks => self.add(on, half.layer, weights, images, rows, half.from..half.end),
        }
    }

    /// The same for the rows `of` a prompt: all of them, or those of a half.
    pub fn add<E>(
        &mut self, on: On<'_>, layer: usize, weights: &Weights<E>, images: Option<&Buffer<u8>>, rows: &mut Rows,
        of: Range<usize>,
    ) -> Result<()> {
        self.add_with_stream_delta(on, layer, weights, images, rows, of, 0)
    }

    /// Like `add`, shifting the destination row range inside `rows.streams` by `stream_delta` rows
    /// (`0` for standard prefill, `(1 - rank) * sp_own_len - (rows0 + rank * sp_own_len)` for zero-VRAM
    /// TP2 2×16K Layer-Major Chunk 1 living in the idle peer half of `rows.streams`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_with_stream_delta<E>(
        &mut self, on: On<'_>, layer: usize, weights: &Weights<E>, images: Option<&Buffer<u8>>, rows: &mut Rows,
        of: Range<usize>, stream_delta: isize,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let engram = engram_of(weights, layer)?;
        let many = self.many.as_ref().ok_or_else(|| Error::new("a prompt goes on that hasn't begun"))?;
        let mut blocks = many.blocks.iter().filter(|block| of.contains(&block.rows.start)).peekable();
        let is_first = blocks.peek().is_some_and(|first| first.rows.start == of.start);
        check!(is_first, "no block begins with row {}", of.start);
        for Block { rows: block, own, alike } in blocks {
            let mut to = stream.write(&mut self.looked, ..block.len() * LOOKED)?;
            self.store.fetch(on, layer, &many.fours[block.clone()], &mut to)?;
            drop(to);
            if own.is_empty() {
                continue;
            }
            let looked = own.start - block.start..own.end - block.start;
            let looked = stream.read(&self.looked, looked.start * LOOKED..looked.end * LOOKED)?;
            let unlike = match alike {
                Some([chosen, sources]) => {
                    stream.put(&mut self.chosen, 0, &self.chosen_here, chosen.clone())?;
                    stream.put(&mut self.sources, 0, &self.sources_here, sources.clone())?;
                    let chosen = stream.read(&self.chosen, ..chosen.len())?;
                    quantize_some(on, looked, chosen, &mut rows.codes, &mut rows.scales)?
                }
                None => quantize(on, looked, &mut rows.codes, &mut rows.scales)?,
            };
            if self.world_size == RANKS && many.shares && unlike <= SHARED {
                let own = self.rank * MADE / RANKS..(self.rank + 1) * MADE / RANKS;
                let to = stream.write(&mut rows.quarter, ..unlike * MADE / RANKS)?;
                multiply(on, &mut rows.large, &engram.table, own, unlike, &rows.codes, &rows.scales, to)?;
                gather(on, unlike, rows)?;
            } else {
                let to = stream.write(&mut rows.shared, ..unlike * MADE * size_of::<u16>())?;
                multiply(on, &mut rows.large, &engram.table, 0..MADE, unlike, &rows.codes, &rows.scales, to)?;
            }
            let dst_start = own.start.checked_add_signed(stream_delta).ok_or_else(|| {
                Error::new(format!("engram stream_delta {stream_delta} underflowed own.start {}", own.start))
            })?;
            let dst_end = dst_start + own.len();
            let program = &kernels.attention.add_engram;
            program.add_engram(
                stream,
                &*kernels.two([4, own.len()], [256, 1], |shape| program.prepare_add_engram(shape))?,
                &mut *stream.write(&mut rows.streams, dst_start * 4 * HIDDEN..dst_end * 4 * HIDDEN)?.of()?,
                &*stream.read(&rows.shared, ..unlike * MADE * size_of::<u16>())?.of()?,
                &*stream.read(&engram.query, ..)?.of()?,
                &*stream.read(&engram.key, ..)?.of()?,
                own.len() as u32,
                EPSILON,
                &*if alike.is_some() { stream.read(&self.sources, ..own.len())? } else { stream.nothing()? },
                &*match images {
                    Some(images) => stream.read(images, own.clone())?,
                    None => stream.nothing()?,
                },
            )?;
        }
        Ok(())
    }

    /// The part for decode passes that goes into a graph.
    fn add_few<E>(&mut self, on: On<'_>, half: Halves, weights: &Weights<E>, rows: &mut Rows) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (layer, count) = (half.layer, half.rows());
        check!(count == self.few.len(), "{count} rows, and the Engram has those of {}", self.few.len());
        let engram = engram_of(weights, layer)?;
        let is_early = self.way(layer) != 0;
        if !is_early {
            let looked = if layer == ENGRAM_LAYERS[1] { &self.looked_14 } else { &self.looked };
            quantize(on, stream.read(looked, ..count * LOOKED)?, &mut rows.codes, &mut rows.scales)?;
            if self.world_size == RANKS {
                let to = stream.write(&mut rows.quarter, ..count * MADE / RANKS)?;
                multiply_few(on, &engram.table, self.rank, count, &rows.codes, &rows.scales, to)?;
                gather(on, count, rows)?;
            } else if self.world_size == 2 && count <= EARLY {
                // TP2 column sharding reads only this rank's half of the FP8 projection.
                let half = MADE / 2;
                let cols = self.rank * half..(self.rank + 1) * half;
                let to = stream.write(&mut rows.quarter, ..count * half)?;
                multiply_few_cols(on, &engram.table, cols, count, &rows.codes, &rows.scales, to)?;
                if count > 1
                    && let Some(order) = &self.batch_order
                {
                    gather_tp2_batch(on, count, rows, order)?;
                } else {
                    // For a single row both orders coincide. This path needs no transpose.
                    let row_bytes = MADE * size_of::<u16>();
                    for r in 0..count {
                        let own = stream.read(&rows.quarter, r * half..(r + 1) * half)?;
                        on.ring.gather_rows(
                            stream,
                            &own,
                            &mut stream
                                .write(&mut rows.shared, r * row_bytes..(r + 1) * row_bytes)?
                                .of()?,
                        )?;
                    }
                }
            } else {
                let to = stream.write(&mut rows.shared, ..count * MADE * size_of::<u16>())?;
                multiply_few_cols(on, &engram.table, 0..MADE, count, &rows.codes, &rows.scales, to)?;
            }
        }
        let made = if is_early { &self.early.made } else { &rows.shared };
        let program = &kernels.streams.add_engram_rows_by_products;
        program.add_engram_rows_by_products(
            stream,
            &*kernels.two([4, count], [256, 1], |shape| program.prepare_add_engram_rows_by_products(shape))?,
            &mut *stream.write(&mut rows.streams, ..count * 4 * HIDDEN)?,
            &*stream.read(made, ..count * MADE * size_of::<u16>())?.of()?,
            &*stream.read(&engram.product, ..)?,
            count as u32,
            EPSILON,
            &*stream.nothing()?,
            &*stream.nothing()?,
        )?;
        Ok(())
    }
}

/// Rows in fp8, with a scale for each 32 numbers. Returns how many.
fn quantize(on: On<'_>, looked: Read<'_, u16>, codes: &mut Buffer<u8>, scales: &mut Buffer<u8>) -> Result<usize> {
    let On { kernels, stream, .. } = on;
    let numbers = looked.len();
    let program = &kernels.head.taps;
    program.quantize_rows(
        stream,
        // A thread takes four numbers.
        &*kernels.one(numbers / 512, 128, |shape| program.prepare_quantize_rows(shape))?,
        &*looked.of()?,
        &mut *stream.write(codes, ..numbers)?.of()?,
        &mut *stream.write(scales, ..numbers / 32)?,
    )?;
    Ok(numbers / LOOKED)
}

/// The same for the rows that `chosen` names. `launch_engram_gather_quant_mxfp8`.
fn quantize_some(
    on: On<'_>, looked: Read<'_, u16>, chosen: Read<'_, u32>, codes: &mut Buffer<u8>, scales: &mut Buffer<u8>,
) -> Result<usize> {
    let On { kernels, stream, .. } = on;
    let (rows, numbers) = (chosen.len(), chosen.len() * LOOKED);
    let program = &kernels.streams.gather_coded;
    program.gather_coded(
        stream,
        &*kernels.one(numbers / 512, 128, |shape| program.prepare_gather_coded(shape))?,
        &*looked.of()?,
        &*chosen,
        &mut *stream.write(codes, ..numbers)?.of()?,
        &mut *stream.write(scales, ..numbers / 32)?,
        LOOKED as u32 / 32,
    )?;
    Ok(rows)
}

/// `rows` rows in fp8 times some columns of a table, for prompts. `launch_linear_fp8_prequant` with
/// `force_prefill_kernels`.
#[allow(clippy::too_many_arguments)]
fn multiply<T: Plain>(
    on: On<'_>, large: &mut Large, table: &Fp8, makes: Range<usize>, rows: usize, codes: &Buffer<u8>,
    scales: &Buffer<u8>, to: Write<'_, T>,
) -> Result<()> {
    let (codes, scales) = (on.stream.read(codes, ..rows * LOOKED)?, on.stream.read(scales, ..rows * LOOKED / 32)?);
    let table = Part { of: table, makes, reads: 0..LOOKED, columns: LOOKED };
    products::rounded(on, large, &Coded::new(codes, scales, LOOKED)?, &table, to)
}

/// The slice of columns that a rank makes for a decode pass (`launch_linear_fp8`).
fn multiply_few<T: Plain>(
    on: On<'_>, table: &Fp8, rank: usize, rows: usize, codes: &Buffer<u8>, scales: &Buffer<u8>, to: Write<'_, T>,
) -> Result<()> {
    let columns = rank * MADE / RANKS..(rank + 1) * MADE / RANKS;
    multiply_few_cols(on, table, columns, rows, codes, scales, to)
}

/// Unified TP1-TP4 variant taking an explicit 32-aligned column range (supports TP1 full, TP2 half, TP3 uneven, TP4 quarter).
pub(super) fn multiply_few_cols<T: Plain>(
    on: On<'_>, table: &Fp8, columns: Range<usize>, rows: usize, codes: &Buffer<u8>, scales: &Buffer<u8>,
    to: Write<'_, T>,
) -> Result<()> {
    match rows {
        ..=16 => product!(on, decode_16x32_bf16, prepare_decode_16x32_bf16, 128, [16, 32],
                          table, columns, rows, codes, scales, to),
        17..=32 => product!(on, decode_32x32_bf16, prepare_decode_32x32_bf16, 256, [32, 32],
                            table, columns, rows, codes, scales, to),
        65..=96 => product!(on, decode_96x32_bf16, prepare_decode_96x32_bf16, 384, [96, 32],
                            table, columns, rows, codes, scales, to),
        33..=128 => product!(on, decode_64x32_bf16, prepare_decode_64x32_bf16, 512, [64, 32],
                             table, columns, rows, codes, scales, to),
        _ => product!(on, coded_128x128_bf16, prepare_coded_128x128_bf16, 256, [128, 128],
                      table, columns, rows, codes, scales, to),
    }
}

/// One TP2 wire exchange for all projected halves. The TP4 join kernel
/// assumes four ranks. Instead, copy whole halves with the existing 16-byte
/// slot gather, preserving every BF16 bit without any floating point work.
fn gather_tp2_batch(on: On<'_>, count: usize, rows: &mut Rows, order: &Fixed<u32>) -> Result<()> {
    const WIDTH: usize = MADE / 2 * size_of::<u16>() / size_of::<u128>();
    const _: () = assert!(WIDTH * 2 * size_of::<u128>() == MADE * size_of::<u16>());
    const _: () = assert!(EARLY * (MADE / 2) <= plan::FEW * MADE / RANKS);
    const _: () = assert!(EARLY * (MADE / 2) * size_of::<u16>() <= mover_ring::rounds::AREA as usize);
    let On {
        kernels, stream, ring, ..
    } = on;
    let len = count * MADE;
    ring.gather_rows(
        stream,
        &stream.read(&rows.quarter, ..len / 2)?,
        &mut stream.write(&mut rows.quarters, ..len)?,
    )?;
    let program = &kernels.head.taps;
    program.gather_taps(
        stream,
        &*kernels.two([WIDTH.div_ceil(256), 2 * count], [256, 1], |shape| program.prepare_gather_taps(shape))?,
        &*stream.read(&rows.quarters, ..len)?.of()?,
        &*stream.read(order, half_slots(count))?,
        &mut *stream.write(&mut rows.shared, ..len * size_of::<u16>())?.of()?,
        WIDTH as u32,
    )?;
    Ok(())
}

/// All ranks' quarters of the keys and values, from `quarter` to `shared`. `run_allgather_bf16`.
fn gather(on: On<'_>, count: usize, rows: &mut Rows) -> Result<()> {
    let On { stream, ring, .. } = on;
    let own = stream.read(&rows.quarter, ..count * MADE / RANKS)?;
    let bytes = count * MADE * size_of::<u16>();
    if count == 1 {
        // The quarters of a single row are the row.
        return ring.gather_rows(stream, &own, &mut stream.write(&mut rows.shared, ..bytes)?.of()?);
    }
    ring.gather_rows(stream, &own, &mut stream.write(&mut rows.quarters, ..count * MADE)?)?;
    join(on, count, stream.read(&rows.quarters, ..count * MADE)?, stream.write(&mut rows.shared, ..bytes)?)
}

/// Rows of the quarters that each rank has made of all of them. `launch_unpack_rowshard_bf16`.
fn join<T: Plain>(on: On<'_>, count: usize, quarters: Read<'_, T>, to: Write<'_, u8>) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let program = &kernels.ring.shards;
    // No more blocks than there are processors.
    let blocks = to.num_bytes().div_ceil(4096).min(48);
    program.join_rows(
        stream,
        &*kernels.one(blocks, 256, |shape| program.prepare_join_rows(shape))?,
        &*quarters.of::<Quad>()?,
        &mut *to.of()?,
        count as u32,
        (MADE / RANKS * size_of::<u16>() / size_of::<Quad>()) as u32,
    )?;
    Ok(())
}

/// `Order::Ahead`. The slot learns from it which tokens are before those that it gets next, if it doesn't know them.
pub fn ahead(all: &mut Loaded, slot: u32, from: u32, tokens: &[u32]) -> Result<Answer> {
    let fours = all.slots.learn(slot as usize, from, tokens)?;
    if !fours.is_empty() {
        all.engram.store.ahead(&fours)?;
    }
    Ok(Answer::Done)
}
