//! Attention for a few rows of slots that write: in decode passes. Every rank has all rows, but makes only a quarter of
//! what their queries and keys come from, and the kernel that makes it puts it right into the ring's memory. The parts
//! of `run_attention_sublayer` in `src/runtime/25_attention.cuh` without `force_prefill_kernels`.
//!
//! A layer in which entries are made does that on `side.aux`, from the same rows, while the queries are on their way.
//! And up to eight rows, each rank also makes only a quarter of the mixes, which goes to the others with its part of
//! the queries.
//!
//! These launches are in graphs. What they are chosen by is in `Alike`, or the same for every pass.

use super::index::{self, Chosen};
use super::search::{Asking, Places};
use super::{Attention, Choosing, HEADS_ROW, JOINED, SCORE, Shard, Spread, To, source_for, speeds_of, whole};
use crate::check;
use crate::device::{Device, Event};
use crate::error::Result;
use crate::kernels::On;
use crate::layers::mixes::Half;
use crate::layers::plan::FEW;
use crate::layers::{
    EPSILON, Halves, Rows, SHARED_JOINED, SHARED_KEYS, SHARED_QUERIES, SHARED_SEARCH, SHARES_MIXES,
};
use crate::long::TOP;
use crate::memory::{Buffer, Open, Write};
use crate::model::{HEAD_WIDTH, HEADS, HIDDEN, LAYERS, QUERY, RANKS, SCALED, WINDOW};
use crate::packed::Packed;
use crate::pass::{Alike, Part, Pass};
use crate::ring::Sent;
use crate::slots::{Slots, TABLE};
use crate::tiles::GROUPS;
use crate::weights::{self, Mix, Weights};
use ds41_attention::flash::Entry;
use ds41_common::Quad;
use ds41_ring::state::op;

/// What a rank makes of a row: numbers for its queries, and of its key and value.
const QUERIES: usize = QUERY / RANKS;
const KEYS: usize = HEAD_WIDTH / RANKS;
/// The numbers of the mixes that it makes for a row in three groups, counted in halves of a word as the others are.
const MIXES: usize = 3 * 24 * 2;
/// The blocks that make both (TP4 sharded: 1/4 of Q + 1/4 of KV; local TP1–TP3: full Q + full KV).
const PROJECTS: usize = (QUERIES + KEYS) / 8;
const LOCAL_PROJECTS: usize = (QUERY + HEAD_WIDTH) / 8;
const SHARES: usize = 3 * 10;
/// TP2 (`W = 2`) sharded QKV + mHC geometry: exact 32-row FP8 scale boundaries (`640` Q + `256` KV per rank,
/// plus `5` whole 4-split mHC groups = `240` u16 = `480` B/row for `m <= SHARES_MIXES`).
const QUERIES_TP2: usize = QUERY / 2;
const KEYS_TP2: usize = HEAD_WIDTH / 2;
const MIXES_TP2: usize = 5 * 24 * 2;
const PROJECTS_TP2: usize = (QUERIES_TP2 + KEYS_TP2) / 8;
const SHARES_TP2: usize = 3 * 20;
const GROUPS_TP4: usize = 3 * 3;
const GROUPS_TP2: usize = 3 * 5;
/// The TP4 baseline head count per rank.
const OWN: usize = HEADS / RANKS;
/// Up to so many rows a kernel begins while the one before it still runs, and the entries of a row are read in parts.
const EARLY: usize = 64;
/// How many blocks share the entries that a head reads, and the bytes that each of them leaves for a head.
const SPLITS: usize = 3;
const SPLIT: usize = 2048;
/// Up to so many rows, the first matrix of the way back comes into the L2 cache while the heads are at work, a line
/// after so many nanoseconds. `p20b_attn_window_l2pf_kernel`.
const AHEAD: usize = 12;
const PAUSE: u32 = 128;
/// Cap on `wo_b` packed-panel L2 prefetch (`evict_normal`) during the attention window so it fits cleanly beside `wo_a`.
const WO_B_PREFETCH_BYTES: usize = 4 << 20;
/// And up to so many, the ring's kernel reads the first bytes of the matrix that makes the queries while it waits.
const WAITS: usize = 16;
const WAITS_BYTES: usize = 8 << 20;
/// Up to so many rows the window is written together with the heads' outputs.
const TOGETHER: usize = 128;
/// Room in shared memory for the extra exponents of a tile, in words, and a block that goes around in less.
/// `kRingWords`.
const ROOMS: [usize; 4] = [648, 1608, 3208, 4808];
const CIRCLE: usize = 256;

/// What these kernels need besides.
pub(super) struct Few {
    layers: Vec<Layer>,
    /// Where the chosen entries of each row are in `Slots::entries`. `d_topk_phys`.
    found: Buffer<i32>,
    /// How many blocks have done their part of the mixes. `d_mhc_shard_grp_ctr`.
    groups: Buffer<u32>,
    /// Which number the ring's send has that two kernels share. `d_mhc_shard_seq`.
    told: Open,
    /// The rows are there for `side.aux`, and this rank's mixes are made. `ev_l2pf_trigger` and `ev_mhc_shard_tx_done`.
    begins: Event,
    shared: Event,
}

/// And for each layer.
struct Layer {
    /// TP2 raw-only decode uses the original FP8 matrix at every supported height.
    out: Option<Packed>,
    /// The matrix that makes the queries for the index.
    queries: Option<Packed>,
}

impl Few {
    pub fn new<E>(device: &Device, on: On<'_>, weights: &Weights<E>) -> Result<Self> {
        let raw_only = weights.ranks == 2 && tp2_raw_wob_mode() == Tp2RawWob::All;
        let layer = |(at, layer): (usize, &weights::Layer<E>)| {
            let name = format!("layers.{at}.attn");
            let shard = Shard::of(weights.rank, weights.ranks, &layer.attention)?;
            let out = &layer.attention.out;
            let queries = layer.chooser.as_ref().map(|chooser| {
                Packed::new(device, on, &format!("{name}.indexer.wq_b"), &chooser.queries, QUERY)
            });
            let queries = queries.transpose()?;
            if let Some(queries) = &queries {
                index::fits(queries)?;
            }
            let which = shard.out_col_start..shard.out_col_start + shard.part;
            let out = if raw_only {
                check!(
                    tp2_raw_wob_shape(shard.part, shard.out_col_start, shard.out_columns)
                        && out.weight.len() == HIDDEN * shard.out_columns
                        && out.scale.len() == HIDDEN * shard.out_columns / (SCALED * SCALED),
                    "unsupported raw-only {name}.wo_b geometry"
                );
                None
            } else {
                Some(Packed::of_columns(
                    device,
                    on,
                    &format!("{name}.wo_b"),
                    out,
                    shard.out_columns,
                    which,
                )?)
            };
            Ok(Layer { out, queries })
        };
        let layers: Vec<Layer> = weights.layers.iter().enumerate().map(layer).collect::<Result<_>>()?;
        if weights.ranks == 2 {
            let packed = layers.iter().filter_map(|l| l.out.as_ref());
            let bytes: usize = packed.clone().map(Packed::storage_bytes).sum();
            eprintln!(
                "TP2_RAW_WOB rank={} raw_only={raw_only} packed_layers={} packed_bytes={bytes}",
                weights.rank,
                packed.count(),
            );
            let shard_qkv = tp2_shard_qkv_enabled();
            eprintln!(
                "TP2_SHARD_QKV rank={} enabled={shard_qkv} shard_mhc={}",
                weights.rank,
                shard_qkv && tp2_shard_mhc_enabled(),
            );
        }
        let told = device.zeros::<u64>("d_mhc_shard_seq", 1)?;
        device.settle()?;
        Ok(Self {
            layers,
            found: device.zeros("d_topk_phys", FEW * TOP)?,
            groups: device.zeros("d_mhc_shard_grp_ctr", if weights.ranks == 2 { GROUPS_TP2 } else { GROUPS_TP4 })?,
            told: told.open()?,
            begins: device.event("ev_l2pf_trigger")?,
            shared: device.event("ev_mhc_shard_tx_done")?,
        })
    }
}

/// Where the number of the send goes that two kernels share.
fn tells(told: &Open) -> Result<Write<'_, u64>> {
    // SAFETY: both kernels get this while they run at the same time, and count their blocks together. Only the last
    // block of all writes it. `balance_sent` waits for both before a kernel reads it.
    unsafe { told.plain_mut(..) }
}

impl Rows {
    /// Makes this rank's part of the mixes of up to eight rows on `side.mhc`, and puts it into the ring's memory behind
    /// its part of the queries. `rt_mhc_shard_split30_dmr_kernel`.
    fn send_mixes(&mut self, on: On<'_>, mix: &Mix, rank: usize, m: usize, few: &mut Few) -> Result<()> {
        let (On { kernels, ring, .. }, stream, memory) = (on, &on.side.mhc, on.ring.memory()?);
        on.stream.record(&self.fork)?;
        stream.wait_for(&self.fork)?;
        let Few { groups, told, shared, .. } = few;
        let program = &kernels.streams.project_share;
        program.project_share(
            stream,
            &*kernels.two([3, 10], [128, 1], |shape| program.prepare_project_share(shape))?,
            &*stream.read(&self.streams, ..m * 4 * HIDDEN)?.of()?,
            &*stream.read(&mix.function, ..)?.of()?,
            m as u32,
            &mut *stream.write(&mut self.parts, ..m * 24 * 10)?,
            &*stream.write(groups, ..GROUPS_TP4)?.shared()?,
            rank as u32,
            &*memory.control()?,
            &*memory.state()?,
            &*memory.waves()?,
            &*memory.slab()?,
            (m * (QUERIES + KEYS) / 2) as u32,
            (PROJECTS + SHARES) as u32,
            (m * (QUERIES + KEYS + MIXES)) as u64,
            ring.flags()?,
            &mut *tells(told)?,
        )?;
        stream.record(shared)
    }

    /// Balances the mixes when those of all ranks are there. If the pass or a graph `starts` here, nobody has found the
    /// size of the rows yet. `rt_mhc_shard_dmr_rx_sinkhorn_kernel`.
    fn balance_sent(&mut self, on: On<'_>, mix: &Mix, starts: bool, m: usize, few: &Few) -> Result<()> {
        let (kernels, stream, memory) = (on.kernels, &on.side.mhc, on.ring.memory()?);
        on.stream.record(&self.fork)?;
        stream.wait_for(&self.fork)?;
        if starts {
            self.measure(On { stream, ..on }, m)?;
        }
        // SAFETY: the kernels that write it have ended: `run_few` waited for one, and `fork` came after the other.
        let told = unsafe { few.told.plain::<u64>(..) }?;
        let program = &kernels.streams.project_shares;
        program.balance_shares(
            stream,
            &*kernels.one(1, 128, |shape| program.prepare_balance_shares(shape))?,
            &*memory.state()?,
            &*memory.slab()?,
            &*told,
            (m * (QUERIES + KEYS) / 2) as u32,
            m as u32,
            &*stream.read(&self.scale, ..m)?,
            &*stream.read(&mix.scale, ..)?,
            &*stream.read(&mix.base, ..)?,
            &mut *stream.write(&mut self.next_weighed, ..m * 4)?,
            &mut *stream.write(&mut self.shares, ..m * 4)?,
            &mut *stream.write(&mut self.crossed, ..m * 16)?,
        )?;
        stream.record(&self.mixed[Half::Attention as usize])
    }

    /// TP2 (`W = 2`) counterpart of `send_mixes`: computes this rank's 20 of 40 K-splits (`5` whole groups of 4)
    /// on `side.mhc` and writes `480 B/row` directly behind its `896` QKV BF16 elements in the ring TX slab.
    fn send_mixes_tp2(&mut self, on: On<'_>, mix: &Mix, rank: usize, m: usize, few: &mut Few) -> Result<()> {
        let (On { kernels, ring, .. }, stream, memory) = (on, &on.side.mhc, on.ring.memory()?);
        on.stream.record(&self.fork)?;
        stream.wait_for(&self.fork)?;
        let Few { groups, told, shared, .. } = few;
        let program = &kernels.streams.project_share_tp2;
        program.project_share_tp2(
            stream,
            &*kernels.two([3, 20], [128, 1], |shape| program.prepare_project_share_tp2(shape))?,
            &*stream.read(&self.streams, ..m * 4 * HIDDEN)?.of()?,
            &*stream.read(&mix.function, ..)?.of()?,
            m as u32,
            &mut *stream.write(&mut self.parts, ..m * 24 * 20)?,
            &*stream.write(groups, ..GROUPS_TP2)?.shared()?,
            rank as u32,
            &*memory.control()?,
            &*memory.state()?,
            &*memory.waves()?,
            &*memory.slab()?,
            tp2_mhc_begin_f32(m) as u32,
            tp2_qkv_wave_ctas(true) as u32,
            tp2_qkv_ag_elems(m, true) as u64,
            ring.flags()?,
            &mut *tells(told)?,
        )?;
        stream.record(shared)
    }

    /// TP2 (`W = 2`) counterpart of `balance_sent`: sums 5 + 5 whole groups from the Direct-MR QKV+mHC ring slot
    /// in exact ascending order (0-ULP identical to unsharded 40-split) and runs Sinkhorn on `side.mhc`.
    fn balance_sent_tp2(&mut self, on: On<'_>, mix: &Mix, starts: bool, m: usize, few: &Few) -> Result<()> {
        let (kernels, stream, memory) = (on.kernels, &on.side.mhc, on.ring.memory()?);
        on.stream.record(&self.fork)?;
        stream.wait_for(&self.fork)?;
        if starts {
            self.measure(On { stream, ..on }, m)?;
        }
        // SAFETY: both wave kernels have finished before `wait_placed` and `fork`.
        let told = unsafe { few.told.plain::<u64>(..) }?;
        let program = &kernels.streams.project_shares;
        program.balance_shares_tp2(
            stream,
            &*kernels.one(1, 128, |shape| program.prepare_balance_shares_tp2(shape))?,
            &*memory.state()?,
            &*memory.slab()?,
            &*told,
            tp2_mhc_begin_f32(m) as u32,
            m as u32,
            &*stream.read(&self.scale, ..m)?,
            &*stream.read(&mix.scale, ..)?,
            &*stream.read(&mix.base, ..)?,
            &mut *stream.write(&mut self.next_weighed, ..m * 4)?,
            &mut *stream.write(&mut self.shares, ..m * 4)?,
            &mut *stream.write(&mut self.crossed, ..m * 16)?,
        )?;
        stream.record(&self.mixed[Half::Attention as usize])
    }
}

impl Attention {
    /// Negotiate the actual loaded layout before entering a decode graph.
    pub(crate) fn raw_wob_only(&self) -> bool {
        self.few.layers.first().is_some_and(|layer| layer.out.is_none())
    }

    /// Unified TP1–TP4 fast decode attention (`Form::Few`):
    /// - TP4 (`world_size == 4`): delegates directly to `run_few` (bit-identical 4-rank QKV gather + 4-wave).
    /// - TP1–TP3 (`world_size != 4`, `m <= TIGHT`): projects Q+KV locally via fused `project_twice_narrow`
    ///   (zero extra RDMA RTT per layer!), runs sharded `queries_few` (`turned_*`) + `attend_few` (split-K
    ///   flash-decode + fused KV window commit) + `join` (`coded_*`) + packed `wo_b` (`few_8_early`/`many_*`
    ///   writing straight into the TP2 direct-MR ring TX buffer for `Sent::Placed` -> `take_sum_tp2`, or
    ///   directly to `rows.output` on TP1), overlapping `rows.share_beside` on `side.mhc`.
    pub fn run_few_for_world<E>(
        &mut self, on: On<'_>, half: Halves, weights: &Weights<E>, slots: &mut Slots, pass: &mut Pass, rows: &mut Rows,
    ) -> Result<Sent> {
        if weights.ranks == RANKS {
            return self.run_few(on, half, weights, slots, pass, rows);
        }
        let On { kernels, stream, side, ring } = on;
        let (m, number, rank, alike) = (half.rows(), half.layer, weights.rank, pass.alike()?);
        check!(half.from == 0 && half.kept() == m && m == alike.rows, "only {m} of {} rows in a graph", alike.rows);
        check!(m <= TIGHT, "non-TP4 fast decode attention requires m <= {TIGHT}, got {m}");
        let layer = &weights.layers[number];
        let (own, mix) = (&layer.attention, &layer.attention_mix);
        let shard = Shard::of(rank, weights.ranks, own)?;
        if layer.compressor.is_some() {
            stream.record(&self.few.begins)?;
            side.aux.wait_for(&self.few.begins)?;
            self.compress_whole(On { stream: &side.aux, ..on }, layer, number, 0..m, 0, slots, pass, rows)?;
            side.end_aux()?;
        }
        let most = rows.scale.len();
        check!(m <= most, "attention rows {m} exceed Rows capacity {most}");
        let keys = most * SHARED_KEYS..most * SHARED_KEYS + m * 2 * HEAD_WIDTH;
        let sharded_tp2 = weights.ranks == 2 && tp2_shard_qkv_enabled();
        let shares_mixes_tp2 = sharded_tp2 && m <= SHARES_MIXES && tp2_shard_mhc_enabled();
        if sharded_tp2 {
            // Opt-in TP2 (`DS41_TP2_SHARD_QKV=1`) 0-ULP sharded QKV (640 Q + 256 KV per rank, halving QKV
            // saves 896 * 5120 * 40 = 183.5 MB/step/rank of FP8 weights) + optional piggybacked 5+5
            // sharded mHC (`m <= 8`, ~39 MB/step/rank saved) over the TP2 Direct-MR RoCE ring, prefetching
            // `wq_b` during the wait and running fused PDL `norm_projections_tp2_early` directly from the slab.
            if shares_mixes_tp2 {
                rows.send_mixes_tp2(on, mix, rank, m, &mut self.few)?;
            }
            self.few.project_tp2(on, own, rank, m, shares_mixes_tp2, rows)?;
            let count = tp2_qkv_ag_elems(m, shares_mixes_tp2);
            if shares_mixes_tp2 {
                stream.wait_for(&self.few.shared)?;
            }
            let from = shard.up_head_start * HEAD_WIDTH * QUERY;
            let ahead_len = WAITS_BYTES.min(own.up.weight.len().saturating_sub(from));
            let ahead =
                (m <= WAITS && ahead_len > 0).then(|| stream.read(&own.up.weight, from..from + ahead_len)).transpose()?;
            ring.wait_placed(stream, count, ahead.as_ref())?;
            if shares_mixes_tp2 {
                rows.balance_sent_tp2(on, mix, half.starts, m, &self.few)?;
            }
            self.norms_few_tp2(on, own, number, m, pass, rows)?;
        } else if attn_fused_qkv_pdl_enabled() {
            // Unbroken PDL chain across all 40 attention layers (ZERO cubin rebuild!):
            // `end_*_early (L-1 MoE)` -> `project_queries_{8,16,32,48}_wide_early` (224 CTAs, local `!sending` mode,
            // writing `[queries, keys]` contiguously at `[most * SHARED_KEYS - m * 2560 .. most * SHARED_KEYS + m * 1024]`
            // so `keys` lands directly at `most * SHARED_KEYS` with zero copy) -> `norm_projections_early` (ONE fused
            // `[2, m] x 256` PDL kernel normalizing+RoPE+FP8QDQ `keys` and normalizing+FP8 `queries` in-place) ->
            // `queries_few` (`turned_*_wide_early`).
            let queries_start = most * SHARED_KEYS - m * 2 * QUERY;
            let combined = queries_start..keys.end;
            self.few.project_local(on, own, m, combined, rows)?;
            self.norms_few_local(on, own, number, m, queries_start..keys.start, keys, pass, rows)?;
        } else {
            let queries = most * SHARED_QUERIES..most * SHARED_QUERIES + m * 2 * QUERY;
            {
                let ([], [to, to_keys]) = stream.parts(&mut rows.shared, [], [queries.clone(), keys.clone()])?;
                let codes = stream.read(&rows.codes, ..m * HIDDEN)?;
                let scales = stream.read(&rows.scales, ..m * HIDDEN / SCALED)?;
                whole::down(on, own, codes, scales, to, to_keys)?;
            }
            let program = &kernels.attention.norm_window;
            program.norm_window(
                stream,
                &*kernels.one(m, 256, |shape| program.prepare_norm_window(shape))?,
                &mut *stream.write(&mut rows.shared, keys)?.of()?,
                &*stream.nothing()?,
                &*stream.read(&own.key_norm, ..)?,
                &*pass.read(stream, Part::Positions)?.of()?,
                &*self.speeds_of(stream, number)?,
                m as u32,
                EPSILON,
            )?;
            let program = &kernels.attention.norm_and_fp8;
            program.norm_and_fp8(
                stream,
                &*kernels.one(m, 256, |shape| program.prepare_norm_and_fp8(shape))?,
                &mut *stream.write(&mut rows.shared, queries)?.of()?,
                &*stream.nothing()?,
                &*stream.read(&own.query_norm, ..)?,
                &mut *stream.write(&mut rows.codes, ..m * QUERY)?.of()?,
                &mut *stream.write(&mut rows.scales, ..m * QUERY / SCALED)?,
                m as u32,
                EPSILON,
            )?;
        }
        crate::decode_timing::projection(kernels, stream, number, "attn_qkv")?;
        self.queries_few(on, own, shard, number, m, pass, rows)?;
        crate::decode_timing::projection(kernels, stream, number, "attn_wqb")?;
        if !shares_mixes_tp2 {
            rows.share_beside(on, mix, Half::Attention, half.starts, m)?;
        }
        if layer.compressor.is_some() {
            side.wait_for_aux(stream)?;
        }
        if let Some(chooser) = &layer.chooser {
            self.choose_few(on, chooser, number, alike, weights.ranks, slots, pass, rows)?;
        }
        if m <= AHEAD {
            self.launch_attn_window_l2pf(on, own, shard, number, weights.ranks)?;
        }
        self.attend_few(on, own, shard, number, alike, slots, pass, rows)?;
        crate::decode_timing::projection(kernels, stream, number, "attn_window")?;
        join(on, own, shard, m, rows)?;
        crate::decode_timing::projection(kernels, stream, number, "attn_woa")?;
        self.few.layers[number].send_for_world(on, own, shard, weights.ranks, m, rows)?;
        Sent::of(ring, m, false)
    }

    /// From `rows.codes`, and from `rows.input` in layers that make entries or choose some. It finds the mixes after
    /// this half of the layer too. The sum is still on its way: `Sent` says how, so that the kernel that waits for it
    /// can go on with the streams.
    pub fn run_few<E>(
        &mut self, on: On<'_>, half: Halves, weights: &Weights<E>, slots: &mut Slots, pass: &mut Pass, rows: &mut Rows,
    ) -> Result<Sent> {
        let On { stream, side, ring, .. } = on;
        let (m, number, rank, alike) = (half.rows(), half.layer, weights.rank, pass.alike()?);
        check!(half.from == 0 && half.kept() == m && m == alike.rows, "only {m} of {} rows in a graph", alike.rows);
        let (layer, shares_mixes) = (&weights.layers[number], m <= SHARES_MIXES);
        let (own, mix) = (&layer.attention, &layer.attention_mix);
        let shard = Shard::of(rank, weights.ranks, own)?;
        if layer.compressor.is_some() {
            stream.record(&self.few.begins)?;
            side.aux.wait_for(&self.few.begins)?;
            self.compress_whole(On { stream: &side.aux, ..on }, layer, number, 0..m, 0, slots, pass, rows)?;
            side.end_aux()?;
        }
        if shares_mixes {
            rows.send_mixes(on, mix, rank, m, &mut self.few)?;
        }
        self.few.project(on, own, rank, m, shares_mixes, rows)?;
        let count = m * if shares_mixes { QUERIES + KEYS + MIXES } else { QUERIES + KEYS };
        if shares_mixes {
            stream.wait_for(&self.few.shared)?;
        }
        let from = shard.up_head_start * HEAD_WIDTH * QUERY;
        let ahead_len = WAITS_BYTES.min(own.up.weight.len().saturating_sub(from));
        let ahead = (m <= WAITS && ahead_len > 0).then(|| stream.read(&own.up.weight, from..from + ahead_len)).transpose()?;
        ring.wait_placed(stream, count, ahead.as_ref())?;
        if shares_mixes {
            rows.balance_sent(on, mix, half.starts, m, &self.few)?;
        }
        self.norms_few(on, own, number, m, pass, rows)?;
        self.queries_few(on, own, shard, number, m, pass, rows)?;
        if !shares_mixes {
            rows.share_beside(on, mix, Half::Attention, half.starts, m)?;
        }
        if layer.compressor.is_some() {
            side.wait_for_aux(stream)?;
        }
        if let Some(chooser) = &layer.chooser {
            self.choose_few(on, chooser, number, alike, weights.ranks, slots, pass, rows)?;
        }
        if m <= AHEAD {
            self.launch_attn_window_l2pf(on, own, shard, number, weights.ranks)?;
        }
        self.attend_few(on, own, shard, number, alike, slots, pass, rows)?;
        if m > SHARES_MIXES {
            ring.begin_waves(stream, m, true, false)?;
        }
        join(on, own, shard, m, rows)?;
        self.few.layers[number].send(on, own, shard, m, rows)?;
        Sent::of(ring, m, false)
    }

    /// Launches `prefetch_two` on `side.aux` overlapped with `attend_few`.
    /// On TP2 (`world_size == 2`), uses Knapcio v0.19.0's `long_core_l2pf` budget (`12 MiB`, `4 CTAs`,
    /// `128 ns` pace -> `24.6 us`, finishing well before Shared-W2 on `side.aux`) across `wo_a` then `wo_b`.
    fn launch_attn_window_l2pf(
        &self, on: On<'_>, own: &weights::Attention, shard: Shard, number: usize, world_size: usize,
    ) -> Result<()> {
        let On { kernels, stream, side, .. } = on;
        let join_cols = HEADS_ROW / GROUPS;
        let group_bytes = (JOINED / GROUPS) * join_cols;
        let start = shard.join_group_start * group_bytes;
        let bytes = (shard.own_groups * group_bytes).min(own.join.weight.len().saturating_sub(start));
        let (ctas, woa_bytes, wob_cap) = if world_size == 2 {
            let cap = attn_l2pf_tp2_cap_bytes();
            if cap == 0 {
                return Ok(());
            }
            let woa = bytes.min(cap);
            let rem = cap.saturating_sub(woa);
            (4usize, woa, if attn_wob_l2pf_enabled() { rem } else { 0 })
        } else {
            // Four ranks bring only `wo_a`, as ds41-fast does.
            let wob = world_size != RANKS && attn_wob_l2pf_enabled();
            (1usize, bytes / RANKS, if wob { WO_B_PREFETCH_BYTES } else { 0 })
        };
        stream.record(&self.few.begins)?;
        side.aux.wait_for(&self.few.begins)?;
        let (program, beside) = (&kernels.moe.beside, &side.aux);
        // A raw-only rank has no packed panels. Keep the wo_a prefetch and
        // its original ordering, including when the optional second span is empty.
        let wob_span = if let Some(out) = &self.few.layers[number].out
            && wob_cap >= 4
        {
            beside.read(&out.panels, ..(wob_cap / 4).min(out.panels.len()))?.of()?
        } else {
            beside.nothing()?
        };
        let woa_span = if woa_bytes > 0 {
            beside.read(&own.join.weight, start..start + woa_bytes)?
        } else {
            beside.nothing()?
        };
        program.prefetch_two(
            beside,
            &*kernels.one(ctas, 128, |shape| program.prepare_prefetch_two(shape))?,
            &*woa_span,
            &*wob_span,
            PAUSE,
            false,
            false,
            true,
        )?;
        Ok(())
    }

    /// Norms what the queries and the rows' own keys come from, when it is there, and makes it ready for the next
    /// products. `rt_fused_qkv_post_norms_pdl_p15i_kernel`.
    fn norms_few(
        &self, on: On<'_>, own: &weights::Attention, number: usize, m: usize, pass: &Pass, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        let (most, memory) = (rows.scale.len(), ring.memory()?);
        let queries = most * SHARED_QUERIES..most * SHARED_QUERIES + m * 2 * QUERY;
        let keys = most * SHARED_KEYS..most * SHARED_KEYS + m * 2 * HEAD_WIDTH;
        let ([], [queries, keys]) = stream.parts(&mut rows.shared, [], [queries, keys])?;
        macro_rules! launch {
            ($name:ident, $prepare:ident) => {{
                let program = &kernels.streams.$name;
                program.$name(
                    stream,
                    &*kernels.two([2, m], [256, 1], |shape| program.$prepare(shape))?,
                    &*stream.nothing()?,
                    &*memory.state()?,
                    &*memory.slab()?,
                    &mut *queries.of()?,
                    &mut *keys.of()?,
                    &*stream.read(&own.query_norm, ..)?.of()?,
                    &*stream.nothing()?,
                    &*stream.read(&own.key_norm, ..)?,
                    &*pass.read(stream, Part::Positions)?.of()?,
                    &*self.speeds_of(stream, number)?,
                    &mut *stream.write(&mut rows.codes, ..m * QUERY)?.of()?,
                    &mut *stream.write(&mut rows.scales, ..m * QUERY / SCALED)?,
                    m as u32,
                    EPSILON,
                )?
            }};
        }
        if m <= EARLY {
            launch!(norm_projections_early, prepare_norm_projections_early)
        } else {
            launch!(norm_projections_shared, prepare_norm_projections_shared)
        }
        Ok(())
    }

    /// TP2 (`W = 2`) direct-MR counterpart of `norms_few`: unpacks rank 0 (`[0..640)` Q, `[0..256)` KV) and
    /// rank 1 (`[640..1280)` Q, `[256..512)` KV) straight from the ring TX/RX slab via `norm_projections_tp2_early`,
    /// normalizing+RoPE+FP8QDQ `keys` and normalizing+FP8 `queries` in one fused PDL-chained kernel.
    fn norms_few_tp2(
        &self, on: On<'_>, own: &weights::Attention, number: usize, m: usize, pass: &Pass, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        let (most, memory) = (rows.scale.len(), ring.memory()?);
        let queries = most * SHARED_QUERIES..most * SHARED_QUERIES + m * 2 * QUERY;
        let keys = most * SHARED_KEYS..most * SHARED_KEYS + m * 2 * HEAD_WIDTH;
        let ([], [queries, keys]) = stream.parts(&mut rows.shared, [], [queries, keys])?;
        let program = &kernels.streams.norm_projections_tp2_early;
        program.norm_projections_tp2_early(
            stream,
            &*kernels.two([2, m], [256, 1], |shape| program.prepare_norm_projections_tp2_early(shape))?,
            &*stream.nothing()?,
            &*memory.state()?,
            &*memory.slab()?,
            &mut *queries.of()?,
            &mut *keys.of()?,
            &*stream.read(&own.query_norm, ..)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&own.key_norm, ..)?,
            &*pass.read(stream, Part::Positions)?.of()?,
            &*self.speeds_of(stream, number)?,
            &mut *stream.write(&mut rows.codes, ..m * QUERY)?.of()?,
            &mut *stream.write(&mut rows.scales, ..m * QUERY / SCALED)?,
            m as u32,
            EPSILON,
        )?;
        Ok(())
    }

    /// Local in-place variant of `norms_few` for TP1–TP3 (`gathered = state = slab = nothing`):
    /// fuses `norm_window` + `norm_and_fp8` into ONE `[2, m] x 256` PDL-chained kernel directly after
    /// `Few::project_local`, triggering `queries_few` (`turned_*_wide_early`) early.
    #[allow(clippy::too_many_arguments)]
    fn norms_few_local(
        &self, on: On<'_>, own: &weights::Attention, number: usize, m: usize, queries: std::ops::Range<usize>,
        keys: std::ops::Range<usize>, pass: &Pass, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let ([], [queries, keys]) = stream.parts(&mut rows.shared, [], [queries, keys])?;
        let program = &kernels.streams.norm_projections_early;
        program.norm_projections_early(
            stream,
            &*kernels.two([2, m], [256, 1], |shape| program.prepare_norm_projections_early(shape))?,
            &*stream.nothing()?,
            &*stream.nothing()?,
            &*stream.nothing()?,
            &mut *queries.of()?,
            &mut *keys.of()?,
            &*stream.read(&own.query_norm, ..)?.of()?,
            &*stream.nothing()?,
            &*stream.read(&own.key_norm, ..)?,
            &*pass.read(stream, Part::Positions)?.of()?,
            &*self.speeds_of(stream, number)?,
            &mut *stream.write(&mut rows.codes, ..m * QUERY)?.of()?,
            &mut *stream.write(&mut rows.scales, ..m * QUERY / SCALED)?,
            m as u32,
            EPSILON,
        )?;
        Ok(())
    }

    /// The queries of this rank's heads, in the kernel that also turns their last 64 numbers.
    /// `rt_linear_mxfp8_tc_decode_p12_kernel`.
    #[allow(clippy::too_many_arguments)]
    fn queries_few(
        &self, on: On<'_>, own: &weights::Attention, shard: Shard, number: usize, m: usize, pass: &Pass,
        rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (made, k) = (shard.heads_row, (QUERY / SCALED) as u32);
        let w_row = (shard.up_head_start * HEAD_WIDTH) as u32;
        macro_rules! launch {
            ($name:ident, $prepare:ident, $threads:literal, $wide:literal, $tall:literal) => {{
                let program = &kernels.streams.$name;
                let blocks = [made / $wide, m.div_ceil($tall)];
                program.$name(
                    stream,
                    &*kernels.two(blocks, [$threads, 1], |shape| program.$prepare(shape))?,
                    &*stream.read(&rows.codes, ..m * QUERY)?.of()?,
                    &*stream.read(&rows.scales, ..m * QUERY / SCALED)?.of()?,
                    &*stream.read(&own.up.weight, ..)?.of()?,
                    &*stream.read(&own.up.scale, ..)?.of()?,
                    &mut *stream.write(&mut rows.shared, ..m * 2 * made)?.of()?,
                    &*pass.read(stream, Part::Positions)?.of()?,
                    &*self.speeds_of(stream, number)?,
                    HEAD_WIDTH as u32,
                    m as u32,
                    made as u32,
                    k,
                    w_row,
                    0,
                    k,
                    k,
                    0,
                    made as u32,
                    0,
                    0,
                    1,
                )?
            }};
        }
        match m {
            ..=8 => launch!(turned_8_wide_early, prepare_turned_8_wide_early, 128, 32, 8),
            ..=16 => launch!(turned_16_wide_early, prepare_turned_16_wide_early, 128, 32, 16),
            ..=32 => launch!(turned_32_wide_early, prepare_turned_32_wide_early, 256, 32, 32),
            ..=48 => launch!(turned_48_wide_early, prepare_turned_48_wide_early, 192, 16, 48),
            ..=EARLY => launch!(turned_64_wide_early, prepare_turned_64_wide_early, 256, 16, 64),
            _ => launch!(turned_64, prepare_turned_64, 256, 16, 64),
        }
        Ok(())
    }

    /// All rows choose their entries, and find them. Four ranks have quicker kernels for up to eight rows, which find
    /// the same: one for the queries, and two for the rest if no row is far. `DS41_KV_SEARCH_ASIDE`.
    #[allow(clippy::too_many_arguments)]
    fn choose_few(
        &mut self, on: On<'_>, chooser: &weights::Chooser, number: usize, alike: Alike, ranks: usize, slots: &Slots,
        pass: &Pass, rows: &mut Rows,
    ) -> Result<()> {
        const AT_ONCE: usize = 8;
        let On { kernels, stream, .. } = on;
        let (m, source) = (alike.rows, source_for(number).unwrap_or(0));
        let Self { chosen, tops, candidates, blocks, search, speeds, few, .. } = self;
        let mut to = Chosen { tops, counts: chosen, at: 0, blocks, block_counts: candidates, blocks_at: 0 };
        if if crate::model::halves(number) { alike.all_halved } else { alike.all_whole } {
            index::all_of(on, pass.read(stream, Part::Positions)?.of()?, number, &mut to)?;
        } else {
            let asks = Choosing {
                chooser,
                layer: number,
                spread: Spread::All,
                rows: 0..m,
                texts: Vec::new(),
                // Not known in a graph. Only kernels for prompts ask for it.
                entries: crate::work::LONGEST as usize,
                codes: 0,
                input: 0,
                together: None,
                tops: To::Pass(0),
                blocks: To::Pass(0),
            };
            let (places, speeds) = (Places::Pass(pass), speeds_of(speeds, stream, number)?);
            let at_once = ranks == RANKS && m <= AT_ONCE;
            let queries = if at_once {
                index::ask_at_once(on, chooser, m, pass, &speeds, rows)?
            } else {
                index::ask(on, &asks, few.layers[number].queries.as_ref(), places, &speeds, rows)?
            };
            let asking = Asking {
                places,
                rows: 0..m,
                texts: &[],
                queries,
                layer: number,
                source,
                entries: asks.entries,
                together: None,
            };
            if at_once && !alike.some_far {
                return search.near(on, &asking, slots, rows, &mut to, &mut few.found);
            }
            search.few(on, &asking, alike.some_far, pass, slots, rows, &mut to)?;
        }
        macro_rules! find {
            ($name:ident, $prepare:ident) => {{
                let program = &kernels.attention.$name;
                program.$name(
                    stream,
                    &*kernels.one(m, 256, |shape| program.$prepare(shape))?,
                    &*stream.read(&*to.tops, ..m * TOP)?,
                    &*stream.read(&*to.counts, ..m)?.of()?,
                    &*pass.read(stream, Part::Slots)?.of()?,
                    &*stream.read(&slots.tables, ..)?,
                    &mut *stream.write(&mut few.found, ..m * TOP)?,
                    source as u32,
                    TABLE as u32,
                )?
            }};
        }
        if m <= EARLY {
            find!(find_entries_early, prepare_find_entries_early)
        } else {
            find!(find_entries, prepare_find_entries)
        }
        Ok(())
    }

    /// The scores of a rank's heads, and what they read. It ends in `rows.codes`, in fp8, and the slots keep the keys
    /// of the rows. Three blocks share the entries that some heads of a row read, if there are any.
    #[allow(clippy::too_many_arguments)]
    fn attend_few(
        &self, on: On<'_>, own: &weights::Attention, shard: Shard, number: usize, alike: Alike, slots: &mut Slots,
        pass: &Pass, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let (m, most, source) = (alike.rows, rows.scale.len(), source_for(number));
        let own_heads = shard.own_heads;
        let heads_row = shard.heads_row;
        let queries = ..m * 2 * heads_row;
        let keys = most * SHARED_KEYS..most * SHARED_KEYS + m * 2 * HEAD_WIDTH;
        let start = most * SHARED_SEARCH;
        let splits = if source.is_some() { SPLITS } else { 1 };
        let shares = if own_heads == OWN {
            start + FEW * 2 * OWN * SPLITS * SPLIT
        } else {
            start + (m * own_heads * splits * SPLIT).next_multiple_of(256)
        };
        let parts = [start..start + m * own_heads * splits * SPLIT, shares..shares + m * own_heads * splits * 8];
        macro_rules! attend {
            ($name:ident, $prepare:ident, $heads:literal, $bytes:literal) => {{
                let program = &kernels.attention.$name;
                let blocks = [splits * own_heads / $heads, m];
                let keys = keys.start..keys.end;
                let ([queries, keys], [parts, shares]) =
                    stream.parts(&mut rows.shared, [0..queries.end, keys], parts.clone())?;
                program.$name(
                    stream,
                    &*kernels.two_sharing(blocks, [128, 1], $bytes, |shape| program.$prepare(shape))?,
                    &*queries.of::<Quad>()?,
                    &*keys.of::<Quad>()?,
                    &*stream.read(&slots.ring, ..)?.of::<Quad>()?,
                    &*pass.read(stream, Part::Window)?.of()?,
                    -1,
                    &*stream.read(&slots.entries, ..)?.of::<Entry>()?,
                    &*stream.read(&slots.tables, ..)?,
                    &*stream.read(&self.tops, ..m * TOP)?,
                    &*stream.read(&self.chosen, ..m)?.of()?,
                    &*if source.is_some() { stream.read(&self.few.found, ..m * TOP)? } else { stream.nothing()? },
                    &*pass.read(stream, Part::Slots)?.of()?,
                    &*pass.read(stream, Part::Positions)?.of()?,
                    &*stream.read(&slots.reads, ..)?,
                    &*stream.read(&own.sink, ..)?,
                    &*stream.nothing()?,
                    &*self.speeds_of(stream, number)?,
                    &mut *stream.write(&mut rows.codes, ..m * heads_row)?.of()?,
                    &mut *stream.write(&mut rows.scales, ..m * heads_row / SCALED)?.of()?,
                    &mut *parts.of()?,
                    &mut *shares.of()?,
                    SCORE,
                    own_heads as u32,
                    shard.sink_head_start as u32,
                    number as u32,
                    LAYERS as u32,
                    source.unwrap_or(super::SOURCES.len()) as u32,
                    TABLE as u32,
                    splits as u32,
                )?
            }};
        }
        // Fewer heads for a block if there are few rows, so that the GPU has as many blocks as it can run at once. Four
        // ranks run a single row as ds41-fast does, until somebody has measured the other way there.
        let four = own_heads == OWN;
        let heads = match (m, source.is_some()) {
            (13.., _) if own_heads % 16 == 0 => 16,
            (1, false) if four => 8,
            (..=4, true) | (1..=8, false) => 4,
            (5..=7, true) if !alike.some_far => 4,
            _ => 8,
        };
        // Several rows of a slot may read the same entries, and then a block looks for these first.
        let same = source.is_some() && (4..=8).contains(&m);
        match (heads, same) {
            (4, false) => attend!(attend_4_early, prepare_attend_4_early, 4, 37760),
            (4, true) => attend!(attend_4_shared_early, prepare_attend_4_shared_early, 4, 37760),
            (8, false) => attend!(attend_8_early, prepare_attend_8_early, 8, 41856),
            (8, true) => attend!(attend_8_shared_early, prepare_attend_8_shared_early, 8, 41856),
            _ if m <= EARLY => attend!(attend_16_early, prepare_attend_16_early, 16, 50176),
            _ => attend!(attend_16, prepare_attend_16, 16, 50176),
        }
        let commits = splits > 1 && m <= TOGETHER;
        if splits > 1 {
            macro_rules! join {
                ($name:ident, $prepare:ident) => {{
                    let program = &kernels.attention.$name;
                    program.$name(
                        stream,
                        &*kernels.two([own_heads, m], [128, 1], |shape| program.$prepare(shape))?,
                        &*stream.read(&rows.shared, parts[0].clone())?.of()?,
                        &*stream.read(&rows.shared, parts[1].clone())?.of()?,
                        &*pass.read(stream, Part::Positions)?.of()?,
                        &*self.speeds_of(stream, number)?,
                        &mut *stream.write(&mut rows.codes, ..m * heads_row)?.of()?,
                        &mut *stream.write(&mut rows.scales, ..m * heads_row / SCALED)?,
                        &*if commits { stream.read(&rows.shared, keys.clone())?.of()? } else { stream.nothing()? },
                        &mut *if commits {
                            stream.write(&mut slots.ring, ..)?.of()?
                        } else {
                            stream.nothing_mut()?
                        },
                        &*if commits { pass.read(stream, Part::Slots)?.of()? } else { stream.nothing()? },
                        number as u32,
                        LAYERS as u32,
                        own_heads as u32,
                        splits as u32,
                    )?
                }};
            }
            if m <= EARLY {
                join!(join_splits_early, prepare_join_splits_early)
            } else {
                join!(join_splits, prepare_join_splits)
            }
        }
        if !commits {
            whole::commit(on, number, 0..m, keys, m > 1 && m <= WINDOW, slots, pass, rows)?;
        }
        Ok(())
    }
}

impl Few {
    /// This rank's quarter of what the queries and the rows' own keys come from, right into the ring's memory.
    /// `rt_fused_qkv_shard_mxfp8_p12_kernel`.
    fn project(
        &self, on: On<'_>, own: &weights::Attention, rank: usize, m: usize, shares_mixes: bool, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        let memory = ring.memory()?;
        // With the mixes, the last block of both kernels sends both.
        let (extra, count) =
            if shares_mixes { (SHARES as u32, (m * (QUERIES + KEYS + MIXES)) as u64) } else { (0, 0) };
        macro_rules! launch {
            ($name:ident, $prepare:ident, $tall:literal) => {{
                let program = &kernels.streams.$name;
                program.$name(
                    stream,
                    &*kernels.two([PROJECTS, m.div_ceil($tall)], [128, 1], |shape| program.$prepare(shape))?,
                    &*stream.read(&rows.codes, ..m * HIDDEN)?.of()?,
                    &*stream.read(&rows.scales, ..m * HIDDEN / SCALED)?.of()?,
                    &*stream.read(&own.down.weight, ..)?.of()?,
                    &*stream.read(&own.down.scale, ..)?.of()?,
                    &*stream.read(&own.keys.weight, ..)?.of()?,
                    &*stream.read(&own.keys.scale, ..)?.of()?,
                    &mut *stream.nothing_mut()?,
                    &*memory.control()?,
                    &*memory.state()?,
                    &*memory.waves()?,
                    &*memory.slab()?,
                    ring.flags()?,
                    extra,
                    count,
                    &mut *if shares_mixes { tells(&self.told)? } else { stream.nothing_mut()? },
                    m as u32,
                    QUERIES as u32,
                    KEYS as u32,
                    (HIDDEN / SCALED) as u32,
                    (rank * QUERIES) as u32,
                    (rank * KEYS) as u32,
                )?
            }};
        }
        match m {
            ..=8 => launch!(project_queries_8_wide_early, prepare_project_queries_8_wide_early, 8),
            ..=16 => launch!(project_queries_16_wide_early, prepare_project_queries_16_wide_early, 16),
            ..=32 => launch!(project_queries_32_wide_early, prepare_project_queries_32_wide_early, 32),
            ..=48 => launch!(project_queries_48_wide_early, prepare_project_queries_48_wide_early, 48),
            ..=EARLY => launch!(project_queries_64_wide_early, prepare_project_queries_64_wide_early, 64),
            _ => launch!(project_queries_32, prepare_project_queries_32, 32),
        }
        Ok(())
    }

    /// TP2 (`W = 2`) sharded QKV projection straight into the Direct-MR ring TX slab: computes rank `rank`'s
    /// disjoint half of `W_q_a` (`640` rows) and `W_kv_a` (`256` rows) in `112` CTAs, optionally sharing the
    /// wave arrival counter with `send_mixes_tp2` (`+60` CTAs = `172` total) on `m <= SHARES_MIXES`.
    fn project_tp2(
        &self, on: On<'_>, own: &weights::Attention, rank: usize, m: usize, shares_mixes: bool, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        let memory = ring.memory()?;
        let (q_first, kv_first) = tp2_qkv_row_starts(rank);
        let (extra, count) =
            if shares_mixes { (SHARES_TP2 as u32, tp2_qkv_ag_elems(m, true) as u64) } else { (0, 0) };
        macro_rules! launch {
            ($name:ident, $prepare:ident, $tall:literal) => {{
                let program = &kernels.streams.$name;
                program.$name(
                    stream,
                    &*kernels.two([PROJECTS_TP2, m.div_ceil($tall)], [128, 1], |shape| program.$prepare(shape))?,
                    &*stream.read(&rows.codes, ..m * HIDDEN)?.of()?,
                    &*stream.read(&rows.scales, ..m * HIDDEN / SCALED)?.of()?,
                    &*stream.read(&own.down.weight, ..)?.of()?,
                    &*stream.read(&own.down.scale, ..)?.of()?,
                    &*stream.read(&own.keys.weight, ..)?.of()?,
                    &*stream.read(&own.keys.scale, ..)?.of()?,
                    &mut *stream.nothing_mut()?,
                    &*memory.control()?,
                    &*memory.state()?,
                    &*memory.waves()?,
                    &*memory.slab()?,
                    ring.flags()?,
                    extra,
                    count,
                    &mut *if shares_mixes { tells(&self.told)? } else { stream.nothing_mut()? },
                    m as u32,
                    QUERIES_TP2 as u32,
                    KEYS_TP2 as u32,
                    (HIDDEN / SCALED) as u32,
                    q_first as u32,
                    kv_first as u32,
                )?
            }};
        }
        match m {
            ..=8 => launch!(project_queries_8_wide_early, prepare_project_queries_8_wide_early, 8),
            ..=16 => launch!(project_queries_16_wide_early, prepare_project_queries_16_wide_early, 16),
            ..=32 => launch!(project_queries_32_wide_early, prepare_project_queries_32_wide_early, 32),
            ..=48 => launch!(project_queries_48_wide_early, prepare_project_queries_48_wide_early, 48),
            ..=EARLY => launch!(project_queries_64_wide_early, prepare_project_queries_64_wide_early, 64),
            _ => launch!(project_queries_32, prepare_project_queries_32, 32),
        }
        Ok(())
    }

    /// Local (`!sending`, zero RDMA) PDL-chained Q+KV down-projection for TP1–TP3 (`m <= TIGHT`):
    /// uses 224 CTAs (`(1280 + 512) / 8`, 4× `project_twice_narrow`) with Blackwell MXFP8 Tensor Core MMA,
    /// preloading weights before `wait_if_early(true)` and writing `[queries, keys]` contiguously into `out`.
    fn project_local(
        &self, on: On<'_>, own: &weights::Attention, m: usize, out: std::ops::Range<usize>, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        macro_rules! launch {
            ($name:ident, $prepare:ident, $tall:literal) => {{
                let program = &kernels.streams.$name;
                program.$name(
                    stream,
                    &*kernels.two([LOCAL_PROJECTS, m.div_ceil($tall)], [128, 1], |shape| program.$prepare(shape))?,
                    &*stream.read(&rows.codes, ..m * HIDDEN)?.of()?,
                    &*stream.read(&rows.scales, ..m * HIDDEN / SCALED)?.of()?,
                    &*stream.read(&own.down.weight, ..)?.of()?,
                    &*stream.read(&own.down.scale, ..)?.of()?,
                    &*stream.read(&own.keys.weight, ..)?.of()?,
                    &*stream.read(&own.keys.scale, ..)?.of()?,
                    &mut *stream.write(&mut rows.shared, out)?.of()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    0,
                    0,
                    0,
                    &mut *stream.nothing_mut()?,
                    m as u32,
                    QUERY as u32,
                    HEAD_WIDTH as u32,
                    (HIDDEN / SCALED) as u32,
                    0,
                    0,
                )?
            }};
        }
        match m {
            ..=8 => launch!(project_queries_8_wide_early, prepare_project_queries_8_wide_early, 8),
            ..=16 => launch!(project_queries_16_wide_early, prepare_project_queries_16_wide_early, 16),
            ..=32 => launch!(project_queries_32_wide_early, prepare_project_queries_32_wide_early, 32),
            _ => launch!(project_queries_48_wide_early, prepare_project_queries_48_wide_early, 48),
        }
        Ok(())
    }
}

/// The first product on the way back from the outputs of this rank's heads to a row, in fp8. Each eight heads have a
/// matrix of their own.
fn join(on: On<'_>, own: &weights::Attention, shard: Shard, m: usize, rows: &mut Rows) -> Result<()> {
    // What a rank has of the groups, and what each of them reads and makes.
    const READS: usize = HEADS_ROW / GROUPS;
    const MADE: usize = JOINED / GROUPS;
    let own_groups = shard.own_groups;
    let part = shard.part;
    let On { kernels, stream, .. } = on;
    let start = rows.scale.len() * SHARED_JOINED;
    let (codes, scales) = (start..start + m * part, start + m * part..start + m * (part + part / SCALED));
    let ([], [codes, scales]) = stream.parts(&mut rows.shared, [], [codes, scales])?;
    let x = stream.read(&rows.codes, ..m * own_groups * READS)?;
    let x_scales = stream.read(&rows.scales, ..m * own_groups * READS / SCALED)?;
    let (k, stride) = ((READS / SCALED) as u32, (own_groups * READS / SCALED) as u32);
    let w_row = (shard.join_group_start * MADE) as u32;
    macro_rules! launch {
        (
            $crate_:ident, $name:ident, $prepare:ident, $threads:literal, $wide:literal, $tall:literal $(, $last:expr)?
        ) => {{
            let program = &kernels.$crate_.$name;
            let blocks = [MADE / $wide, m.div_ceil($tall) * own_groups];
            program.$name(
                stream,
                &*kernels.two(blocks, [$threads, 1], |shape| program.$prepare(shape))?,
                &*x.of()?,
                &*x_scales.of()?,
                &*stream.read(&own.join.weight, ..)?.of()?,
                &*stream.read(&own.join.scale, ..)?.of()?,
                &mut *codes.of()?,
                &mut *scales.of()?,
                m as u32,
                MADE as u32,
                k,
                w_row,
                0,
                k,
                stride,
                k,
                part as u32,
                MADE as u32,
                MADE as u32,
                $($last,)?
            )?
        }};
    }
    let groups = own_groups as u32;
    match m {
        ..=8 => launch!(streams, coded_8_wide_early, prepare_coded_8_wide_early, 128, 32, 8, groups),
        ..=16 => launch!(streams, coded_16_wide_early, prepare_coded_16_wide_early, 128, 32, 16, groups),
        ..=32 => launch!(streams, coded_32_wide_early, prepare_coded_32_wide_early, 256, 32, 32, groups),
        ..=48 => launch!(streams, coded_48_wide_early, prepare_coded_48_wide_early, 384, 32, 48, groups),
        49..=64 => launch!(streams, coded_64_wide_early, prepare_coded_64_wide_early, 512, 32, 64, groups),
        65..=96 => launch!(moe, decode_96x32_codes, prepare_decode_96x32_codes, 384, 32, 96),
        ..=128 => launch!(moe, decode_64x32_codes, prepare_decode_64x32_codes, 512, 32, 64),
        _ => launch!(moe, coded_64x64_codes, prepare_coded_64x64_codes, 256, 64, 64),
    }
    Ok(())
}

/// Where a kernel that puts its sums into the ring's memory finds that, and how it sends them.
struct Way {
    layout: u32,
    op: u32,
    flags: u32,
    direct: bool,
}

impl Layer {
    /// The second product, right into the ring's memory: at once, or in waves.
    fn send(&self, on: On<'_>, own: &weights::Attention, shard: Shard, m: usize, rows: &mut Rows) -> Result<()> {
        self.send_for_world(on, own, shard, RANKS, m, rows)
    }

    /// World-size-aware `wo_b` send:
    /// - TP1 (`world_size == 1`): writes packed `wo_b` directly to `rows.output` with zero ring calls.
    /// - TP2/TP3 (`world_size in 2..=3`, `m <= TIGHT`): writes directly into ring TX slab (`direct = true`,
    ///   1-wave direct MR) matching `Sent::of(ring, m, false)` (`Sent::Placed` -> `take_sum_tp2`/`take_sum_tp3`).
    /// - TP4 (`world_size == 4`): bit-identical to original `send`.
    fn send_for_world(
        &self, on: On<'_>, own: &weights::Attention, shard: Shard, world_size: usize, m: usize, rows: &mut Rows,
    ) -> Result<()> {
        let On { kernels, stream, ring, .. } = on;
        let part = shard.part;
        let start = rows.scale.len() * SHARED_JOINED;
        let x = stream.read(&rows.shared, start..start + m * part)?;
        let x_scale = stream.read(&rows.shared, start + m * part..start + m * (part + part / SCALED))?;
        let (n, k) = (HIDDEN as u32, part as u32);
        if m > TIGHT {
            check!(world_size == RANKS, "m > {TIGHT} packed send requires TP4");
            let memory = ring.memory()?;
            let (k, columns) = ((part / SCALED) as u32, (shard.out_columns / SCALED) as u32);
            let w_col = (shard.out_col_start / SCALED) as u32;
            // The tiles of many rows go on in the direction in which the rows do.
            let (program, tiles, wide, down) = (&kernels.streams.sent_64, m.div_ceil(64), HIDDEN / 16, m > TOGETHER);
            let blocks = if down { [tiles, wide] } else { [wide, tiles] };
            program.sent_64(
                stream,
                &*kernels.two(blocks, [256, 1], |shape| program.prepare_sent_64(shape))?,
                &*x.of()?,
                &*x_scale,
                &*stream.read(&own.out.weight, ..)?.of()?,
                &*stream.read(&own.out.scale, ..)?,
                &*memory.control()?,
                &*memory.state()?,
                &*memory.waves()?,
                &*memory.slab()?,
                0,
                0,
                0,
                1,
                down as u32,
                m as u32,
                n,
                k,
                0,
                w_col,
                columns,
                k,
                0,
                n,
                0,
                0,
                1,
            )?;
            return Ok(());
        }
        // All TP2 sizes use the same one-shot ring operation as packed decode.
        // Only "all" skips the packed allocation and uses raw kernels above eight rows.
        let raw_wob = tp2_raw_wob_mode();
        if let Some(tile) = raw_wob_tile(world_size, raw_wob, m) {
            let way = ring.way_for(m * HIDDEN, true)?;
            let memory = ring.memory()?;
            let k = (part / SCALED) as u32;
            let w_col = (shard.out_col_start / SCALED) as u32;
            let w_cols = (shard.out_columns / SCALED) as u32;
            if tile == 8 && tp2_raw_wob_uses_wide(raw_wob, part, shard.out_col_start, shard.out_columns) {
                let program = &kernels.streams.sent_8_wide_early;
                let blocks = tp2_raw_wob_grid(true);
                program.sent_8_wide_early(
                    stream,
                    &*kernels.two(blocks, [128, 1], |shape| program.prepare_sent_8_wide_early(shape))?,
                    &*x.of()?,
                    &*x_scale.of()?,
                    &*stream.read(&own.out.weight, ..)?.of()?,
                    &*stream.read(&own.out.scale, ..)?.of()?,
                    &*memory.control()?,
                    &*memory.state()?,
                    &*memory.waves()?,
                    &*memory.slab()?,
                    way.op,
                    way.flags,
                    1,
                    0,
                    0,
                    m as u32,
                    n,
                    k,
                    0,
                    w_col,
                    w_cols,
                    k,
                    0,
                    n,
                    0,
                    0,
                    1,
                )?;
            } else {
                // dense::sent_* plain kernels all produce 16 columns/CTA.
                // The last warp rows are predicated, including 33..48 in sent_64.
                let blocks = tp2_raw_wob_grid(false);
                macro_rules! plain {
                    ($name:ident, $prepare:ident, $threads:literal) => {{
                        let program = &kernels.streams.$name;
                        program.$name(
                            stream,
                            &*kernels.two(blocks, [$threads, 1], |shape| program.$prepare(shape))?,
                            &*x.of()?,
                            &*x_scale,
                            &*stream.read(&own.out.weight, ..)?.of()?,
                            &*stream.read(&own.out.scale, ..)?,
                            &*memory.control()?,
                            &*memory.state()?,
                            &*memory.waves()?,
                            &*memory.slab()?,
                            way.op,
                            way.flags,
                            1, // whole, never a separate begin_waves
                            0,
                            0,
                            m as u32,
                            n,
                            k,
                            0,
                            w_col,
                            w_cols,
                            k,
                            0,
                            n,
                            0,
                            0,
                            1,
                        )?;
                    }};
                }
                match tile {
                    8 => plain!(sent_8_early, prepare_sent_8_early, 64),
                    16 => plain!(sent_16_early, prepare_sent_16_early, 64),
                    32 => plain!(sent_32, prepare_sent_32, 128),
                    64 => plain!(sent_64, prepare_sent_64, 256),
                    _ => return Err(crate::error::Error::new("invalid raw wo_b tile")),
                }
            }
            return Ok(());
        }
        let Packed {
            panels,
            extra,
            starts,
            scales,
            frequent,
            most,
        } = self
            .out
            .as_ref()
            .ok_or_else(|| crate::error::Error::new(format!("no packed wo_b for TP{world_size} with {m} rows")))?;
        let (room, turning) = match ROOMS.into_iter().find(|room| most + 8 <= *room) {
            Some(room) => (room, false),
            None => (CIRCLE, true),
        };
        let wired = world_size > 1;
        let way = if !wired {
            Way { layout: 0, op: 0, flags: 0, direct: false }
        } else {
            let ring_way = ring.way_for(m * HIDDEN, true)?;
            match m {
                ..=SHARES_MIXES => Way { layout: 0, op: ring_way.op, flags: ring_way.flags, direct: true },
                _ if world_size < RANKS => Way { layout: 0, op: ring_way.op, flags: ring_way.flags, direct: true },
                _ => Way { layout: 1 + (ring_way.op == op::SCATTER_THEN_GATHER) as u32, op: 0, flags: 0, direct: false },
            }
        };
        let memory = wired.then(|| ring.memory()).transpose()?;
        macro_rules! launch {
            ($name:ident, $shape:expr $(, $last:expr)*) => {
                kernels.moe.$name.$name(
                    stream,
                    &*$shape,
                    &*x.of()?,
                    &*x_scale,
                    &*stream.read(panels, ..)?,
                    &*stream.read(extra, ..)?,
                    &*stream.read(starts, ..)?,
                    &*stream.nothing()?,
                    &*stream.read(scales, ..)?,
                    *frequent,
                    k,
                    1,
                    true,
                    &mut *if wired { stream.nothing_mut()? } else { stream.write(&mut rows.output, ..m * HIDDEN)?.of()? },
                    false,
                    m as u32,
                    n,
                    k,
                    k,
                    n,
                    n,
                    room as u32,
                    turning,
                    &*match &memory { Some(m) => m.control()?, None => stream.nothing_mut::<u8>()?.shared()? },
                    &*match &memory { Some(m) => m.state()?, None => stream.nothing_mut::<u8>()?.shared()? },
                    &*match &memory { Some(m) => m.waves()?, None => stream.nothing_mut::<u8>()?.shared()? },
                    &*match &memory { Some(m) => m.slab()?, None => stream.nothing_mut::<u8>()?.shared()? },
                    way.layout,
                    way.op,
                    way.flags,
                    way.direct,
                    $($last),*
                )?
            };
        }
        // For the even TP2 panel count, four warps can share each staged X tile. The raw override above wins.
        static WOB_MANY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let many = world_size == 2
            && part == 4096
            && !turning
            && (1..=8).contains(&m)
            && *WOB_MANY.get_or_init(|| std::env::var("DS41_TP2_WOB_MANY").as_deref() == Ok("1"));
        if m <= SHARES_MIXES && !many {
            let (program, bytes) = (&kernels.moe.few_8_early, 4 * room as u32);
            let blocks = [HIDDEN / 8, 1];
            let shape = kernels.two_sharing(blocks, [32, 1], bytes, |shape| program.prepare_few_8_early(shape))?;
            launch!(few_8_early, shape);
            return Ok(());
        }
        macro_rules! many {
            ($name:ident, $prepare:ident) => {{
                let (program, bytes) = (&kernels.moe.$name, 16 * room as u32);
                let blocks = [HIDDEN / 32, 1];
                let shape = kernels.two_sharing(blocks, [128, 1], bytes, |shape| program.$prepare(shape))?;
                launch!(
                    $name,
                    shape,
                    &*stream.nothing()?,
                    &*stream.nothing()?,
                    0,
                    &mut *stream.nothing_mut()?,
                    &mut *stream.nothing_mut()?,
                    &*stream.nothing_mut::<u32>()?.shared()?,
                    &*stream.nothing_mut::<u32>()?.shared()?
                )
            }};
        }
        match m {
            ..=16 => many!(many_16_early, prepare_many_16_early),
            ..=32 => many!(many_32, prepare_many_32),
            _ => many!(many_48, prepare_many_48),
        }
        Ok(())
    }
}

/// Up to so many rows, the kernels have packed weights.
const TIGHT: usize = 48;

/// Mode for the resident FP8 `wo_b` override (`DS41_TP2_RAW_WOB`, default OFF).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tp2RawWob {
    Off,
    Plain,
    Wide,
    All,
}

fn parse_tp2_raw_wob(value: Option<&str>) -> Tp2RawWob {
    match value.map(str::trim) {
        Some("1" | "wide" | "WIDE") => Tp2RawWob::Wide,
        Some("plain" | "PLAIN") => Tp2RawWob::Plain,
        Some("all" | "ALL") => Tp2RawWob::All,
        _ => Tp2RawWob::Off,
    }
}

/// Supported source layouts for the optional raw-only TP2 projection.
fn tp2_raw_wob_shape(part: usize, first: usize, width: usize) -> bool {
    part == JOINED / 2 && matches!((first, width), (0, 4096) | (0 | 4096, 8192))
}

/// Return the smallest single row tile or defer to the packed path.
/// Prompt attention runs through its own products and never consumes this layout.
fn raw_wob_tile(world: usize, mode: Tp2RawWob, rows: usize) -> Option<usize> {
    if world != 2 || mode == Tp2RawWob::Off {
        return None;
    }
    match rows {
        1..=8 => Some(8),
        9..=TIGHT if mode == Tp2RawWob::All => Some(rows.next_power_of_two()),
        _ => None,
    }
}

/// Setting is shared by model load, graph capture and replay for the process lifetime.
fn tp2_raw_wob_mode() -> Tp2RawWob {
    static MODE: std::sync::OnceLock<Tp2RawWob> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_tp2_raw_wob(std::env::var("DS41_TP2_RAW_WOB").ok().as_deref()))
}

/// Whether `sent_8_wide_early` can be dispatched (requires 8-group / 256-element alignment for `u64` scale loads).
fn tp2_raw_wob_uses_wide(mode: Tp2RawWob, part: usize, out_col_start: usize, out_columns: usize) -> bool {
    const ALIGN: usize = 8 * SCALED;
    matches!(mode, Tp2RawWob::Wide | Tp2RawWob::All)
        && HIDDEN % 32 == 0
        && part > 0
        && part % ALIGN == 0
        && out_col_start % ALIGN == 0
        && out_columns % ALIGN == 0
}

/// 2D block grid for `sent_8_wide_early` (`32` cols/CTA) vs `sent_8_early` (`16` cols/CTA).
fn tp2_raw_wob_grid(wide: bool) -> [usize; 2] {
    [HIDDEN / if wide { 32 } else { 16 }, 1]
}

/// Parse an opt-in boolean env flag (default OFF unless explicitly `"1"|"true"|"yes"`).
fn parse_opt_in_bool(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "true" | "TRUE" | "yes" | "YES"))
}

/// Parse an opt-out boolean env flag (default ON unless explicitly `"0"|"false"|"no"`).
fn parse_opt_out_bool(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "false" | "FALSE" | "no" | "NO"))
}

/// Opt-in TP2 sharded QKV attention down-projection (`DS41_TP2_SHARD_QKV=1`, default OFF).
pub(crate) fn tp2_shard_qkv_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| parse_opt_in_bool(std::env::var("DS41_TP2_SHARD_QKV").ok().as_deref()))
}

/// Piggyback TP2 5+5 sharded mHC onto the QKV Direct-MR wave for `m <= 8` when `DS41_TP2_SHARD_QKV=1`
/// (default ON when QKV sharding is enabled; set `DS41_TP2_SHARD_MHC=0` to isolate QKV-only).
pub(crate) fn tp2_shard_mhc_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| parse_opt_out_bool(std::env::var("DS41_TP2_SHARD_MHC").ok().as_deref()))
}

/// Starting `(q_row, kv_row)` for `rank in 0..2` on TP2 (exact 32-row FP8 scale boundaries).
const fn tp2_qkv_row_starts(rank: usize) -> (usize, usize) {
    (rank * QUERIES_TP2, rank * KEYS_TP2)
}

/// Per-rank BF16 element count sent in the TP2 Direct-MR QKV allgather (plus optional 5-group mHC tail).
const fn tp2_qkv_ag_elems(m: usize, shares_mixes: bool) -> usize {
    m * if shares_mixes { QUERIES_TP2 + KEYS_TP2 + MIXES_TP2 } else { QUERIES_TP2 + KEYS_TP2 }
}

/// Starting f32 element offset of the 5-group mHC payload inside each rank's TP2 ring TX/RX slab.
const fn tp2_mhc_begin_f32(m: usize) -> usize {
    m * (QUERIES_TP2 + KEYS_TP2) / 2
}

/// Total CTAs participating in the TP2 Direct-MR QKV wave arrival counter (`waves.projected`).
const fn tp2_qkv_wave_ctas(shares_mixes: bool) -> usize {
    if shares_mixes { PROJECTS_TP2 + SHARES_TP2 } else { PROJECTS_TP2 }
}

/// Enable PDL-chained local `project_queries_*_wide_early` + fused `norm_projections_early` on TP1–TP3
/// decode attention (default ON; set `DS41_ATTN_FUSED_QKV_PDL=0` to fall back to `whole::down` + dual norms).
fn attn_fused_qkv_pdl_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("DS41_ATTN_FUSED_QKV_PDL").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

/// TP2 attention-window L2 prefetch cap in bytes (`DS41_ATTN_L2PF_MB`, default `12 MiB`, max `20 MiB`
/// below GB10's 24 MiB L2; `0` disables). Matches `ds41_router_l2_prefetch.hpp::kAttnL2pfLongMb`.
fn attn_l2pf_tp2_cap_bytes() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        const DEFAULT_MB: f64 = 12.0;
        const HARD_MAX_MB: f64 = 20.0;
        let mb = std::env::var("DS41_ATTN_L2PF_MB")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(DEFAULT_MB);
        if mb <= 0.0 {
            return 0;
        }
        let clamped = mb.min(HARD_MAX_MB);
        ((clamped * (1024.0 * 1024.0)) as usize) & !127usize
    })
}

/// Enable `wo_b` packed-panel L2 prefetch (`evict_normal`) as the second span of `prefetch_two`
/// during the decode attention window (default ON; set `DS41_ATTN_WOB_L2PF=0` to disable).
fn attn_wob_l2pf_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("DS41_ATTN_WOB_L2PF").ok().as_deref().map(str::trim),
            Some("0" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tp2_raw_all_covers_decode_and_preserves_existing_modes() {
        assert_eq!(parse_tp2_raw_wob(Some("all")), Tp2RawWob::All);
        assert_eq!(parse_tp2_raw_wob(Some(" ALL ")), Tp2RawWob::All);
        for world in 1..=4 {
            for m in 0usize..=192 {
                for mode in [Tp2RawWob::Off, Tp2RawWob::Plain, Tp2RawWob::Wide, Tp2RawWob::All] {
                    let expected = match (world, mode, m) {
                        (2, Tp2RawWob::Plain | Tp2RawWob::Wide | Tp2RawWob::All, 1..=8) => Some(8),
                        (2, Tp2RawWob::All, 9..=16) => Some(16),
                        (2, Tp2RawWob::All, 17..=32) => Some(32),
                        (2, Tp2RawWob::All, 33..=48) => Some(64),
                        _ => None,
                    };
                    assert_eq!(raw_wob_tile(world, mode, m), expected);
                }
            }
        }
    }

    #[test]
    fn tp2_raw_all_bounds_and_direct_stores() {
        for (start, width) in [(0, 4096), (0, 8192), (4096, 8192)] {
            assert!(tp2_raw_wob_shape(4096, start, width));
            assert!(tp2_raw_wob_uses_wide(Tp2RawWob::All, 4096, start, width));
            // Last group of the last wo_b row, in 32-element groups.
            assert!((HIDDEN - 1) * (width / 32) + start / 32 + 128 <= HIDDEN * width / 32);
            assert!((HIDDEN / 32 - 1) * (width / 32) + start / 32 + 128 <= HIDDEN * width / 1024);
        }
        for (part, start, width) in [(0, 0, 0), (4096, 4096, 4096), (4096, 128, 8192), (2048, 0, 8192)] {
            assert!(!tp2_raw_wob_shape(part, start, width));
        }
        // Mirror dense::linear and send_floats for one CTA. Every CTA
        // writes disjoint columns into the same m*HIDDEN direct-MR order.
        for m in 1..=TIGHT {
            let tile = raw_wob_tile(2, Tp2RawWob::All, m).unwrap();
            let (across, threads) = match tile {
                8 => (4, 128),
                16 => (2, 64),
                32 => (2, 128),
                64 => (2, 256),
                _ => unreachable!(),
            };
            let width = across * 8;
            assert_eq!(tp2_raw_wob_grid(tile == 8), [HIDDEN / width, 1]);
            let mut seen = vec![0; m * width];
            for thread in 0..threads {
                let lane = thread % 32;
                let warp = thread / 32;
                let col = warp % across * 8 + lane % 4 * 2;
                for row in [warp / across * 16 + lane / 4, warp / across * 16 + lane / 4 + 8] {
                    if row < m {
                        seen[row * width + col] += 1;
                        seen[row * width + col + 1] += 1;
                    }
                }
            }
            assert!(seen.iter().all(|&count| count == 1));
        }
    }

    #[test]
    fn tp2_raw_wob_env_parsing_and_grid_math() {
        assert_eq!(parse_tp2_raw_wob(None), Tp2RawWob::Off);
        assert_eq!(parse_tp2_raw_wob(Some("")), Tp2RawWob::Off);
        assert_eq!(parse_tp2_raw_wob(Some("0")), Tp2RawWob::Off);
        assert_eq!(parse_tp2_raw_wob(Some("1")), Tp2RawWob::Wide);
        assert_eq!(parse_tp2_raw_wob(Some("wide")), Tp2RawWob::Wide);
        assert_eq!(parse_tp2_raw_wob(Some(" WIDE ")), Tp2RawWob::Wide);
        assert_eq!(parse_tp2_raw_wob(Some("plain")), Tp2RawWob::Plain);
        assert_eq!(parse_tp2_raw_wob(Some("PLAIN")), Tp2RawWob::Plain);

        // TP2 wo_b geometry: part=4096, out_col_start in {0, 4096}, out_columns=8192, HIDDEN=5120.
        assert!(tp2_raw_wob_uses_wide(Tp2RawWob::Wide, 4096, 0, 8192));
        assert!(tp2_raw_wob_uses_wide(Tp2RawWob::Wide, 4096, 4096, 8192));
        assert!(!tp2_raw_wob_uses_wide(Tp2RawWob::Plain, 4096, 0, 8192));
        assert!(!tp2_raw_wob_uses_wide(Tp2RawWob::Off, 4096, 0, 8192));
        assert!(!tp2_raw_wob_uses_wide(Tp2RawWob::Wide, 128, 0, 8192));
        assert!(!tp2_raw_wob_uses_wide(Tp2RawWob::Wide, 4096, 128, 8192));

        assert_eq!(tp2_raw_wob_grid(true), [160, 1]);
        assert_eq!(tp2_raw_wob_grid(false), [320, 1]);
    }

    #[test]
    fn tp2_shard_qkv_env_flags_default_off_and_parse() {
        assert!(!parse_opt_in_bool(None));
        assert!(!parse_opt_in_bool(Some("")));
        assert!(!parse_opt_in_bool(Some("0")));
        assert!(!parse_opt_in_bool(Some("false")));
        assert!(parse_opt_in_bool(Some("1")));
        assert!(parse_opt_in_bool(Some(" true ")));
        assert!(parse_opt_in_bool(Some("YES")));

        assert!(parse_opt_out_bool(None));
        assert!(parse_opt_out_bool(Some("1")));
        assert!(!parse_opt_out_bool(Some("0")));
        assert!(!parse_opt_out_bool(Some(" false ")));
    }

    #[test]
    fn tp2_shard_qkv_geometry_offsets_and_slot_bounds() {
        // Exact 32-row FP8 scale boundaries and disjoint full coverage across ranks 0..2.
        assert_eq!(QUERIES_TP2, 640);
        assert_eq!(KEYS_TP2, 256);
        assert_eq!(QUERIES_TP2 % SCALED, 0);
        assert_eq!(KEYS_TP2 % SCALED, 0);
        assert_eq!(2 * QUERIES_TP2, QUERY);
        assert_eq!(2 * KEYS_TP2, HEAD_WIDTH);
        assert_eq!(PROJECTS_TP2, 112);
        assert_eq!(SHARES_TP2, 60);
        assert_eq!(GROUPS_TP2, 15);
        assert_eq!(tp2_qkv_row_starts(0), (0, 0));
        assert_eq!(tp2_qkv_row_starts(1), (640, 256));
        assert_eq!(tp2_qkv_wave_ctas(false), 112);
        assert_eq!(tp2_qkv_wave_ctas(true), 172);

        // Ring slot capacity (`AREA = 12 MiB`).
        const RING_SLOT_BYTES: usize = 12 << 20;
        for m in 1..=TIGHT {
            let elems_qkv = tp2_qkv_ag_elems(m, false);
            assert_eq!(elems_qkv, m * 896);
            assert_eq!(elems_qkv * 2, m * 1792);
            assert!((elems_qkv * 2).is_multiple_of(32));
            assert!(elems_qkv * 2 <= RING_SLOT_BYTES);

            if m <= SHARES_MIXES {
                let elems_mhc = tp2_qkv_ag_elems(m, true);
                let begin_f32 = tp2_mhc_begin_f32(m);
                assert_eq!(begin_f32, m * 448);
                assert_eq!(begin_f32 * 4, elems_qkv * 2);
                assert!((begin_f32 * 4).is_multiple_of(32));
                assert_eq!(elems_mhc, m * 1136);
                assert_eq!(elems_mhc * 2, m * 2272);
                assert_eq!(begin_f32 * 4 + m * 5 * 24 * 4, elems_mhc * 2);
                assert!(elems_mhc * 2 <= RING_SLOT_BYTES);
            }
        }
    }

    #[test]
    fn tp2_shard_qkv_norm_unpack_indexing_bit_exact() {
        // Mirrors `project_queries_*` writes into each rank's TX slab and `eight_of(..., ranks = 2)`
        // reads inside `norm_projections_tp2_early` for every `m in 1..=16` and `rank in 0..2`.
        for m in 1..=16usize {
            let q_quads_per_rank = QUERIES_TP2 / 8; // 80
            let kv_quads_per_rank = KEYS_TP2 / 8; // 32
            let slot_quads = m * (q_quads_per_rank + kv_quads_per_rank);

            // Populate distinct bit-tags per (matrix, row, global_quad_col) in each rank's TX slab.
            let mut slabs = [vec![0u64; slot_quads], vec![0u64; slot_quads]];
            for rank in 0..2usize {
                for row in 0..m {
                    for c in 0..q_quads_per_rank {
                        let global_col = rank * q_quads_per_rank + c;
                        let tag = (1u64 << 48) | ((row as u64) << 16) | (global_col as u64);
                        slabs[rank][row * q_quads_per_rank + c] = tag;
                    }
                    for c in 0..kv_quads_per_rank {
                        let global_col = rank * kv_quads_per_rank + c;
                        let tag = (2u64 << 48) | ((row as u64) << 16) | (global_col as u64);
                        slabs[rank][m * q_quads_per_rank + row * kv_quads_per_rank + c] = tag;
                    }
                }
            }

            // Simulate `eight_of(..., ranks = 2)` for every row and thread on BOTH ranks.
            for _self_rank in 0..2usize {
                for row in 0..m {
                    // Keys block (`second = true`, threads `0..64`).
                    for thread in 0..64usize {
                        let each = 64 / 2;
                        let src_rank = thread / each;
                        let at = m * (160 / 2) + row * each + thread % each;
                        let got = slabs[src_rank][at];
                        let want = (2u64 << 48) | ((row as u64) << 16) | (thread as u64);
                        assert_eq!(got, want, "m={m} row={row} kv thread={thread}");
                    }
                    // Queries block (`second = false`, threads `0..160`).
                    for thread in 0..160usize {
                        let each = 160 / 2;
                        let src_rank = thread / each;
                        let at = row * each + thread % each;
                        let got = slabs[src_rank][at];
                        let want = (1u64 << 48) | ((row as u64) << 16) | (thread as u64);
                        assert_eq!(got, want, "m={m} row={row} q thread={thread}");
                    }
                }
            }
        }
    }

    #[test]
    fn tp2_shard_mhc_5plus5_sum_bit_exact_with_split40() {
        // Adversarial non-associative floats across all 40 K-splits and 24 columns for m = 1..=8.
        for m in 1..=SHARES_MIXES {
            let mut splits = vec![0.0f32; m * 24 * 40];
            for (idx, v) in splits.iter_mut().enumerate() {
                let sign = if idx % 3 == 0 { -1.0f32 } else { 1.0f32 };
                let exp = ((idx * 7) % 13) as i32 - 6;
                *v = sign * (1.0f32 + ((idx * 17) % 97) as f32 / 100.0f32) * 2.0f32.powi(exp);
            }

            // Simulate `project_share_tp2`: rank 0 writes splits 0..20 (5 groups), rank 1 writes 20..40 (5 groups).
            let mut slab_f32 = [vec![0.0f32; m * 120], vec![0.0f32; m * 120]];
            for rank in 0..2usize {
                for row in 0..m {
                    for col in 0..24usize {
                        for group in 0..5usize {
                            let base = (row * 24 + col) * 40 + rank * 20 + group * 4;
                            let gsum = (splits[base] + splits[base + 1]) + (splits[base + 2] + splits[base + 3]);
                            slab_f32[rank][(row * 5 + group) * 24 + col] = gsum;
                        }
                    }
                }
            }

            // Compare `balance_shares_tp2` vs unsharded `sum_in_40!` bit-for-bit (`to_bits`).
            for row in 0..m {
                for col in 0..24usize {
                    let mut ref_sum = 0.0f32;
                    for word in 0..10usize {
                        let base = (row * 24 + col) * 40 + word * 4;
                        ref_sum += (splits[base] + splits[base + 1]) + (splits[base + 2] + splits[base + 3]);
                    }
                    let load = |rank: usize, g: usize| slab_f32[rank][row * 120 + g * 24 + col];
                    let sharded = 0.0f32
                        + load(0, 0)
                        + load(0, 1)
                        + load(0, 2)
                        + load(0, 3)
                        + load(0, 4)
                        + load(1, 0)
                        + load(1, 1)
                        + load(1, 2)
                        + load(1, 3)
                        + load(1, 4);
                    assert_eq!(sharded.to_bits(), ref_sum.to_bits(), "m={m} row={row} col={col}");
                }
            }
        }
    }
}
