//! Carries out the engine's orders. It decides nothing: which pages, slots and tokens to use is in the orders.
//!
//! An order whose phase isn't ported yet fails like anything else that goes wrong.

use crate::branches;
use crate::cards;
use crate::check;
use crate::device::{Device, Names, Side, Stream};
use crate::drafter::{self, Drafter};
use crate::engram::{self, Engram, store::Store};
use crate::error::{Error, Result};
use crate::kernels::{Kernels, On};
use crate::kinds;
use crate::layers::attention::Attention;
use crate::layers::experts::PagedResident;
use crate::layers::{Layers, Rows};
use crate::memory::Pinned;
use crate::model::{HIDDEN, LAYERS, VOCABULARY};
use crate::orders::{Answer, Asked, Order, Sampling};
use crate::pack::{ExpbFile, Pack};
use crate::pass::Pass;
use crate::passes::draft_head::DraftHead;
use crate::passes::head::{self, Head, Suspects, head_rows_for_world};
use crate::passes::paged_decode::{PagedDecode, PagedPrefill};
use crate::passes::{self, Passes, again, pause, states};
use crate::pictures::{self, Pictures};
use crate::pipe::Obey;
use crate::products::Large;
use crate::ring::Ring;
use crate::slots::Slots;
use crate::weights::Weights;
use crate::work::{SLOTS, Tables};
use ds41_core::slots::Candidate;
use std::path::Path;
use std::rc::Rc;

/// Connects the ranks. That needs the GPU, whose memory the network card reads and writes. If all experts are on the GPU
/// it comes after the weights are there: ranks that load for a while don't let each other wait in the ring. The numbers
/// are that of this rank and the most rows of a pass. The Engram's store brings its rows by way of the ring's memory.
pub struct Connect {
    /// How many ranks there will be.
    pub world: u8,
    /// How many MiB of memory stay free while the pages for the weights are sorted, which takes nearly all others for some
    /// seconds. Without a number the weights get memory as it comes. That is for tests with a small pack.
    pub keep: Option<u32>,
    #[allow(clippy::type_complexity)]
    pub now: Box<dyn FnOnce(&Device, &Rc<Kernels>, u32, usize) -> Result<(Rc<dyn Ring>, Rc<dyn Store>)>>,
}

/// Synchronous, rank-ordered TP2 exchange during Load. No callback survives boot.
pub(crate) type CapExchange<'a> = dyn FnMut(&[u32]) -> Result<Vec<Vec<u32>>> + 'a;

/// How many MiB the Engram's store leaves for slabs, if so many are still without memory: `kDefaultEngramReserveMiB`.
const FOR_SLABS: u64 = 4096;

/// It waits for the first order with what that needs, or has done it.
pub enum Mover {
    Waits(Option<(Option<Names>, Result<Connect>)>),
    Has(Box<Loaded>),
    Paged(Box<PagedLoaded>),
}

/// What all work on the GPU needs.
pub struct Gpu {
    pub device: Device,
    /// Where most work goes. `stream_`.
    pub stream: Stream,
    pub side: Side,
    pub ring: Rc<dyn Ring>,
    pub kernels: Rc<Kernels>,
}

/// All that is on the GPU. It is never taken down: when the process ends, the driver takes everything back.
pub struct Loaded {
    pub gpu: Gpu,
    pub weights: Weights,
    pub slots: Slots,
    /// The pages of each slot, as the last pass had them.
    pub tables: Tables,
    pub pass: Pass,
    pub layers: Layers,
    pub engram: Engram,
    pub passes: Passes,
    pub drafter: Drafter,
    pub pictures: Pictures,
}

/// Per-pass paging telemetry summary exposed by `Mover::last_paging_stats` for live `DYNAMIC_K`
/// and `dead_rows` telemetry feedback without coupling callers to private `layers::experts::paged` internals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoverPagingSummary {
    pub rows: u32,
    pub hit_layers: u32,
    pub promoted_layers: u32,
    pub staging_fallback_layers: u32,
    pub hot_experts: u32,
    pub cold_experts: u32,
    pub prefetch_hits: u32,
    pub resumed_bytes: u64,
    pub prefill_pruned: usize,
    pub staged_hits: u32,
    pub direct_w2_layers: u32,
    pub loan_slots: u32,
    pub doorbell_layers: u32,
    pub nvme_us: u64,
    pub gpu_put_us: u64,
}

/// CUDA graph execution counters `(cached_entries, replays, captures, eager_runs)` for decode & draft.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoverGraphStats {
    pub decode: (usize, u64, u64, u64),
    pub draft: (usize, u64, u64, u64),
}

impl Connect {
    fn all(self, device: &Device, kernels: &Rc<Kernels>, rank: u32, rows: usize) -> Result<(Rc<dyn Ring>, Rc<dyn Store>)> {
        let (ring, store) = (self.now)(device, kernels, rank, rows)?;
        check!(ring.world_size() == self.world, "{} ranks instead of {}", ring.world_size(), self.world);
        Ok((ring, store))
    }
}

impl Mover {
    /// If there is no way to connect, the answer to the first order says why, before the weights are read.
    pub fn new(names: Option<Names>, connect: Result<Connect>) -> Self {
        Self::Waits(Some((names, connect)))
    }

    /// When a control channel already exists, agree on TP2 capacities after
    /// weighing the model and before allocating the expert matrices.
    pub fn load_tp2_with_caps(
        names: Option<Names>,
        connect: Connect,
        order: Order,
        mut exchange: impl FnMut(&[u32]) -> Result<Vec<Vec<u32>>>,
    ) -> Result<Self> {
        load_mover(names, connect, order, Some(&mut exchange))
    }

    /// Small equal-length host messages in rank order, between TP2 orders.
    /// The caller uses a fixed-width frame even for variable draft counts.
    pub fn gather_tp2_control(&self, own: &[u8]) -> Result<Vec<u8>> {
        let Self::Paged(paged) = self else {
            return Err(Error::new("TP2 control needs a loaded paged mover"));
        };
        check!(paged.gpu.ring.world_size() == 2, "control gather needs a TP2 ring");
        paged.gpu.ring.gather_host(own)
    }

    /// Average and minimum base capacity after the TP2 startup exchange.
    /// Workspace loans can be empty on the next batch and cannot raise
    /// the governor's single-pass guarantee.
    pub fn tp2_governor_caps(&self) -> Result<(u32, u32)> {
        let Self::Paged(paged) = self else {
            return Err(Error::new("TP2 governor requires a paged mover"));
        };
        check!(paged.world_size() == 2 && paged.layout_agreed, "TP2 governor requires agreed base caps");
        governor_caps_from_base(&paged.resident.base_caps())
            .ok_or_else(|| Error::new("invalid TP2 base capacity after startup"))
    }

    /// Install once, before any capture. A replay probe stays alive across
    /// prompt resets so no cached graph can hold an obsolete device address.
    pub fn enable_tp2_decode_probe(&mut self) -> Result<()> {
        self.enable_tp2_decode_probe_for(false)
    }

    /// A tree can visit more physical rows than a single slot can commit.
    pub fn enable_tp2_decode_probe_for(&mut self, tree: bool) -> Result<()> {
        let Self::Paged(paged) = self else {
            return Err(Error::new("decode probe needs a loaded paged mover"));
        };
        check!(paged.gpu.ring.world_size() == 2, "decode probe requires TP2");
        check!(
            paged.decode.graph_cache_len() == 0 && paged.decode.probe.is_none(),
            "install the decode probe once before graph capture"
        );
        paged.decode.probe = Some(crate::digests::DecodeProbe::new(&paged.gpu.device, tree)?);
        Ok(())
    }

    /// Called only immediately after a scored decode pass, before branch compaction.
    pub fn tp2_decode_digests(&self, count: usize) -> Result<Vec<[u64; LAYERS + 1]>> {
        if let Self::Paged(paged) = self
            && let Some(probe) = &paged.decode.probe
        {
            return probe.read(&paged.gpu.device, count);
        }
        Ok(Vec::new())
    }

    /// Returns per-pass paging counters (`hot_experts`, `cold_experts`, `nvme_us`, `gpu_put_us`, ...)
    /// from the most recent paged pass so callers can feed real live `cold_experts` telemetry into
    /// `DynamicKGovernor` and `dead_rows` pruning.
    pub fn last_paging_stats(&self) -> Option<MoverPagingSummary> {
        match self {
            Self::Paged(paged) => {
                let s = paged.resident.last_pass_stats();
                Some(MoverPagingSummary {
                    rows: s.rows,
                    hit_layers: s.hit_layers,
                    promoted_layers: s.promoted_layers,
                    staging_fallback_layers: s.staging_fallback_layers,
                    hot_experts: s.hot_experts,
                    cold_experts: s.cold_experts,
                    prefetch_hits: s.prefetch_hits,
                    resumed_bytes: s.resumed_bytes,
                    prefill_pruned: s.prefill_pruned,
                    staged_hits: s.staged_hits,
                    direct_w2_layers: s.direct_w2_layers,
                    loan_slots: s.loan_slots,
                    doorbell_layers: s.doorbell_layers,
                    nvme_us: s.nvme_us,
                    gpu_put_us: s.gpu_put_us,
                })
            }
            _ => None,
        }
    }

    /// Returns CUDA graph `(cached, replays, captures, eager)` counters for decode & DSpark draft.
    pub fn graph_stats(&self) -> Option<MoverGraphStats> {
        match self {
            Self::Paged(paged) => Some(MoverGraphStats {
                decode: paged.decode.graph_stats(),
                draft: paged.drafter.as_ref().map_or((0, 0, 0, 0), Drafter::graph_stats),
            }),
            _ => None,
        }
    }

    /// Runs two contiguous equal-sized TP2 prefill chunks (`c0`, `c1`) in `L0..L19` lockstep
    /// layer-major order (`PagedPrefill::run_prefill_layer_major_pair`, `DS41_TP2_PREFILL_LAYER_MAJOR=1`),
    /// sharing each encoder layer's loaded cold experts once across both chunks (`0 MiB` extra `streams` VRAM).
    pub fn run_prefill_pair(
        &mut self,
        as_shown: bool,
        asked0: &[Asked],
        work0: &[u32],
        asked1: &[Asked],
        work1: &[u32],
    ) -> Result<Answer> {
        match self {
            Self::Paged(paged) => paged.run_prefill_pair(as_shown, asked0, work0, asked1, work1),
            _ => Err(Error::new("run_prefill_pair is only supported on paged TP2 runtime")),
        }
    }
}

impl Gpu {
    pub fn on(&self) -> On<'_> {
        On { kernels: &self.kernels, stream: &self.stream, side: &self.side, ring: &*self.ring }
    }
}

impl Loaded {
    /// Active tensor-parallel world size (`1..=4`) reported by the connected ring/collective backend.
    pub fn world_size(&self) -> usize {
        self.gpu.ring.world_size() as usize
    }

    /// Cross-track CUDA graph eligibility gate combining `tp-collective` capabilities with
    /// `tp-paging` eligibility (`PARITY_PLAN.md` Section 5).
    pub fn graph_gate(&self, paging: &crate::layers::experts::offload::PagingGraphEligibility) -> passes::GraphGate {
        passes::GraphGate::from_contracts(&self.gpu.ring.capabilities(), paging)
    }

    /// How many ranks there are, and whether passes may run as graphs. All experts are here.
    fn world_and_gate(&self) -> (usize, passes::GraphGate) {
        let world = self.world_size();
        let least = crate::model::min_layer_cap_for_world(world).unwrap_or(crate::model::EXPERTS as u32);
        let paging = crate::layers::experts::offload::PagingGraphEligibility::new(true, false, false, least);
        (world, self.graph_gate(&paging))
    }

    /// `Ds41Tp4Runtime::init`, and before that the weights.
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: Device, kernels: Rc<Kernels>, connect: Connect, rank: u32, rows: u32, pages: u32, slab: u32,
        checks: bool, pack: &str,
    ) -> Result<Self> {
        let room = |bytes, entries: &[_]| match connect.keep {
            Some(keep) => kinds::room(&device, &kernels, rank, keep, bytes, entries),
            None => device.unwritten("pack", bytes),
        };
        let pack = Pack::load_into(&device, Path::new(pack), checks, room)?;
        check!(pack.rank == rank as usize, "the pack is for rank {}, and not for {rank}", pack.rank);
        if connect.keep.is_some() {
            kinds::log_speed(&device, &kernels, rank, pack.whole())?;
        }
        let most = rows as usize;
        let weights = Weights::bind(&pack, &kernels, most)?;
        let (ring, store) = connect.all(&device, &kernels, rank, most)?;
        let (stream, side) = (device.stream("stream", 0, true)?, Side::new(&device)?);
        let slots = Slots::new(&device, pages as usize, slab as usize)?;
        let pass = Pass::new(&device, most)?;
        let on = On { kernels: &kernels, stream: &stream, side: &side, ring: &*ring };
        let layers = Layers::new(&device, on, &weights, most)?;
        let engram = Engram::new(&device, most, rank as usize, Rc::clone(&store))?;
        let passes = Passes::new(&device, &kernels, &weights)?;
        let drafter = Drafter::new(&device, on, &weights)?;
        let pictures = Pictures::new(&device, &weights)?;
        device.settle()?;
        store.keep(slots.pages.unmapped().div_ceil(1 << 20).min(FOR_SLABS))?;
        let tables = Tables::new(pages, most);
        let gpu = Gpu { device, stream, side, ring, kernels };
        Ok(Self { gpu, weights, slots, tables, pass, layers, engram, passes, drafter, pictures })
    }
}

/// Unified TP1/TP2 (and external `DS41EXPB`) paged runtime wired directly into `Mover`.
pub struct PagedLoaded {
    pub gpu: Gpu,
    pub resident: PagedResident,
    pub slots: Slots,
    pub tables: Tables,
    pub pass: Pass,
    pub rows: Rows,
    pub attention: Attention,
    pub engram: Engram,
    pub head: Head,
    // Pass::most() includes padding. Keep the exact chunk limit for agreement.
    prefill_limit: u32,
    layout_agreed: bool,
    decode: PagedDecode,
    draft_head: Option<DraftHead>,
    drafter: Option<Drafter>,
    first: Pinned<f32>,
}

/// Only the automatic TP2 planner includes the full cache and safety margin.
/// Explicit caps and total runtime overrides keep the late free-memory check.
fn reserve_engram_early(world: u8, cap: Option<&str>, avg: Option<&str>, runtime: Option<&str>) -> bool {
    world == 2
        && cap.is_none_or(|s| s.trim().is_empty() || s.trim().eq_ignore_ascii_case("auto"))
        && avg.is_none_or(|s| s.trim().is_empty())
        && runtime.is_none_or(|s| s.trim().parse::<u64>().is_err())
}

fn tp2_prefill_agrees(local: [u8; 8], all: &[u8]) -> bool {
    all.len() == 2 * local.len() && all.chunks_exact(local.len()).all(|rank| rank == local)
}

fn governor_caps_from_base(caps: &[u32; LAYERS]) -> Option<(u32, u32)> {
    // DS41_DEBUG_SMALL_CAP permits 1..TOP_K for staging tests. Report
    // the real minimum even when a single anchor can need a subpass.
    let range = 1..=crate::model::EXPERTS as u32;
    if !caps.iter().all(|cap| range.contains(cap)) {
        return None;
    }
    Some((caps.iter().sum::<u32>() / LAYERS as u32, *caps.iter().min()?))
}

// Each of these changes the number or size of ring operations. Compare
// effective modes in the existing layout frame before either peer launches.
fn tp2_projection_bits(qkv: bool, mhc: bool, drafter: bool, seed: u8) -> u64 {
    (u64::from(qkv) << 8) | (u64::from(qkv && mhc) << 9) | (u64::from(drafter) << 10) | (u64::from(seed) << 11)
}

impl PagedLoaded {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: Device,
        kernels: Rc<Kernels>,
        ring: Rc<dyn Ring>,
        store: Rc<dyn Store>,
        rank: u32,
        rows: u32,
        pages: u32,
        slab: u32,
        pack: &str,
        exchange: Option<&mut CapExchange<'_>>,
    ) -> Result<Self> {
        let world_size = ring.world_size();
        let most = rows as usize;
        let (stream, side) = (device.stream("stream", 0, true)?, Side::new(&device)?);
        let on = On { kernels: &kernels, stream: &stream, side: &side, ring: &*ring };
        let gpu_doorbell = std::env::var("DS41_TP2_GPU_DOORBELL").ok().as_deref() != Some("0");
        let resident = PagedResident::load_auto_with_caps(
            on,
            Path::new(pack),
            rank as usize,
            world_size,
            most,
            gpu_doorbell,
            false,
            exchange,
        )?;
        check!(
            !resident.weights().embed.offloaded() || most <= crate::embed::ROWS,
            "DS41_OFFLOAD_EMBED requires at most {} rows per pass", crate::embed::ROWS
        );
        let slots = Slots::new(&device, pages as usize, slab as usize)?;
        // Claim the cache before workspaces, cuBLAS warmup and the draft head
        // can drive MemAvailable below the Engram allocator's 512 MiB floor.
        let early_cache = reserve_engram_early(
            world_size,
            std::env::var("DS41_TP2_RESIDENT_CAP").ok().as_deref(),
            std::env::var("DS41_TP2_AVG_CAP").ok().as_deref(),
            std::env::var("DS41_TP2_RUNTIME_RESERVE_MIB").ok().as_deref(),
        );
        if early_cache {
            store.keep(slots.pages.unmapped().div_ceil(1 << 20).min(FOR_SLABS))?;
        }
        let pass = Pass::new(&device, most)?;
        let mut layer_rows = Rows::new(&device, on, resident.weights(), most)?;
        device.settle()?;
        Large::warm(on, resident.weights(), &mut layer_rows)?;
        let attention = Attention::new(&device, on, resident.weights(), most)?;
        let engram = Engram::new_for_world(&device, most, rank as usize, world_size as usize, Rc::clone(&store))?;
        let head = Head::new_for_world(&device, rank as usize, world_size as usize)?;
        let enable_drafter = std::env::var("DS41_TP2_DRAFTER").ok().as_deref() != Some("0")
            && !resident.weights().draft.layers.is_empty();
        let (draft_head, drafter) = if enable_drafter {
            let head_rows = head_rows_for_world(rank as usize, world_size as usize)
                .ok_or_else(|| Error::new(format!("invalid head_rows for rank={rank} world={world_size}")))?;
            let dh = DraftHead::for_world(&device, &kernels, &resident.weights().head, head_rows, world_size as usize)?;
            eprintln!(
                "[tp{world_size}_drafter r{rank}] DraftHead mode={} extra_mib={:.1}",
                dh.mode_name(),
                dh.memory_bytes() as f64 / (1024.0 * 1024.0)
            );
            let dr = Drafter::new(&device, on, resident.weights())?;
            (Some(dh), Some(dr))
        } else {
            (None, None)
        };
        let mut first = device.pinned("h_first_stream", 4 * SLOTS)?;
        first.values_mut(..)?.iter_mut().step_by(4).for_each(|weight| *weight = 1.0);
        device.settle()?;
        if early_cache && let Ok(available) = mover_engram::store::available_mib() {
            let low = available < mover_engram::rules::OFFLOAD_ENGRAM_CACHE_MIN_FREE_MIB;
            eprintln!("[tp2_paging r{rank}] post_runtime_mem_avail_mib={available} below_cache_floor={low}");
        }
        if !early_cache {
            store.keep(slots.pages.unmapped().div_ceil(1 << 20).min(FOR_SLABS))?;
        }
        let tables = Tables::new(pages, most);
        let gpu = Gpu { device, stream, side, ring, kernels };
        Ok(Self {
            gpu,
            resident,
            slots,
            tables,
            pass,
            rows: layer_rows,
            attention,
            engram,
            head,
            prefill_limit: rows,
            layout_agreed: false,
            decode: PagedDecode::new(),
            draft_head,
            drafter,
            first,
        })
    }

    fn world_size(&self) -> usize {
        self.gpu.ring.world_size() as usize
    }

    /// Start has completed the mesh greeting. Check once here so even
    /// --no-warm can't enter mismatched Engram exchanges or ring operations.
    fn agree_tp2_prefill(&self) -> Result<()> {
        let ring = &self.gpu.ring;
        let one_w2 = ring.capabilities().gpu_direct && self.resident.prefill_one_w2_enabled();
        let local = PagedPrefill::tp2_startup_frame(
            self.prefill_limit,
            one_w2,
            self.engram.is_present(),
            self.attention.raw_wob_only(),
            self.engram.batch_enabled(),
        );
        let all = ring.gather_host(&local)?;
        check!(
            tp2_prefill_agrees(local, &all),
            "TP2 prefill settings disagree: check max_rows, SP_PREFILL, FULL_SP_PREFILL, UNALIGNED_SP, \
             PINGPONG_PREFILL, PREFILL_LAYER_MAJOR, PREFILL_ONE_W2, PREFILL_PACKED, \
             Engram, ENGRAM_BATCH and RAW_WOB=all. \
             Rank frames: {all:?}"
        );
        Ok(())
    }

    /// Clamp once before any request can borrow slots, including --no-warm.
    /// All backing allocations used here are created by Load. Mapping KV
    /// pages does not alter the page geometry or the resident slot tables.
    fn agree_layout(&mut self) -> Result<()> {
        if self.layout_agreed {
            return Ok(());
        }
        let world_size = self.world_size();
        if world_size > 1 {
            let draft = match self.draft_head.as_ref() {
                None => 0,
                Some(DraftHead::Packed(_)) => 1,
                Some(DraftHead::SharedG16(p)) => 2 + u64::from(p.requantize_int8),
            };
            let projection = if world_size == 2 {
                use crate::layers::attention::{tp2_shard_mhc_enabled, tp2_shard_qkv_enabled};
                tp2_projection_bits(
                    tp2_shard_qkv_enabled(), tp2_shard_mhc_enabled(), drafter::tp2_shard_drafter_enabled(),
                    drafter::SeedMain::get() as u8,
                )
            } else {
                0
            };
            let own = [
                self.pass.most() as u64,
                self.slots.pages.count() as u64,
                self.slots.pages.slab() as u64,
                self.rows.large.chosen(),
                draft | projection | (u64::from(self.resident.weights().embed.offloaded()) << 63),
            ];
            let bytes: Vec<u8> = own.iter().flat_map(|number| number.to_le_bytes()).collect();
            let said = self.gpu.ring.gather_host(&bytes)?;
            check!(said.len() == world_size * bytes.len(), "{} bytes from all ranks", said.len());
            for (rank, theirs) in said.chunks_exact(bytes.len()).enumerate() {
                check!(
                    theirs == bytes,
                    "rank {rank} disagrees on rows, pages, cuBLASLt, draft head, embedding offload \
                     or SHARD_QKV/SHARD_MHC/SHARD_DRAFTER/SEED_MAIN, local={own:?}"
                );
            }
            // Exchange per-layer resident capacities across ranks and clamp to exact element-wise
            // min(rank0_caps, rank1_caps, ...) so all ranks execute with identical lockstep residency.
            let local_caps = self.resident.base_caps();
            let cap_bytes: Vec<u8> = local_caps.iter().flat_map(|c| c.to_le_bytes()).collect();
            let all_caps = self.gpu.ring.gather_host(&cap_bytes)?;
            check!(all_caps.len() == world_size * cap_bytes.len(), "{} bytes of residency caps", all_caps.len());
            let mut agreed = local_caps;
            for theirs in all_caps.chunks_exact(cap_bytes.len()) {
                for (l, chunk) in theirs.chunks_exact(4).enumerate() {
                    let c = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    agreed[l] = agreed[l].min(c);
                }
            }
            let ready = if agreed != local_caps {
                self.resident.agree_lockstep_caps(&self.gpu.device, &agreed)
            } else {
                Ok(())
            };
            // Both ranks must have a usable staging and workspace layout
            // before any boot bindings can be exchanged.
            let ready = ready.and_then(|()| self.resident.prepare_workspace(&self.rows, &self.attention));
            let all_ready = self.gpu.ring.vote(ready.is_ok())?;
            let tail_slots = ready?;
            check!(
                all_ready,
                "another rank could not prepare the agreed staging or workspace capacity"
            );
            let agreed_total: u32 = agreed.iter().sum();
            // Check actual slot owners after clamping. Equal caps alone do not imply equal
            // residency when two ranks use different pack permutations. At most 30 KiB/rank.
            let (mut bindings, reordered, policy) = self.resident.boot_bindings()?;
            check!(
                bindings.len() == agreed_total as usize * 2 && !bindings.is_empty(),
                "bad boot binding count"
            );
            let stage_slots = self.resident.staging_capacity();
            bindings.extend_from_slice(&(stage_slots as u32).to_le_bytes());
            bindings.extend_from_slice(&(tail_slots as u32).to_le_bytes());
            bindings.extend_from_slice(&policy.to_le_bytes());
            let all_bindings = self.gpu.ring.gather_host(&bindings)?;
            check!(
                all_bindings.len() == world_size * bindings.len(),
                "bad boot exchange length"
            );
            for (rank, theirs) in all_bindings.chunks_exact(bindings.len()).enumerate() {
                check!(
                    theirs == bindings,
                    "rank {rank} has a different resident order, staging capacity or paging policy after clamping \
                     (including eviction and prefill seeds, local={policy:#010x}, peer={:#010x})",
                    u32::from_le_bytes(theirs[theirs.len() - 4..].try_into().unwrap())
                );
            }
            let digest = agreed
                .iter()
                .fold(0xCBF2_9CE4_8422_2325u64, |h, &c| (h ^ u64::from(c)).wrapping_mul(0x100_0000_01B3));
            eprintln!(
                "[tp{world_size}_paging r{}] lockstep residency agreed: total_slots={agreed_total} avg={:.1} digest={digest:#018x} reordered={reordered} stage_slots={stage_slots} tail_slots={tail_slots} policy={policy:#010x}",
                self.resident.weights().rank,
                f64::from(agreed_total) / LAYERS as f64
            );
        }
        self.layout_agreed = true;
        Ok(())
    }

    fn warm(&mut self) -> Result<Answer> {
        let world_size = self.world_size();
        if world_size > 1 {
            self.agree_layout()?;
            self.engram.agree()?;
        }
        self.gpu.stream.finish()?;
        if world_size > 1 {
            self.gpu.ring.check()?;
            check!(self.gpu.ring.vote(true)?, "another rank isn't ready");
        }
        Ok(Answer::Done)
    }

    fn run_pass(&mut self, as_shown: bool, asked: &[Asked], work: &[u32], scores: bool) -> Result<Answer> {
        let work = self.tables.follow(work)?;
        check!(asked.len() == work.parts.len(), "{} parts, and {} samples", work.parts.len(), asked.len());
        let kind = work.kind()?;
        let rows_count = work.rows();
        let (from, to) = (work.from as usize, work.to as usize);
        check!((from, to) == (0, LAYERS), "paged pass requires full 0..{LAYERS} layers, got {from}..{to}");

        let Self { gpu, resident, slots, pass, rows, attention, engram, head, decode, drafter, .. } = self;
        let on = gpu.on();
        if let Some(d) = drafter.as_mut() {
            d.catch_up_for_world(on, resident.weights(), slots, rows, attention)?;
        }
        slots.save(on, &work)?;
        slots.send(on.stream, &work)?;
        pass.send(on.stream, &work, asked, slots, Vec::new(), as_shown)?;

        if PagedDecode::supports(kind, rows_count, from, to) {
            let chosen = decode.run_decode_with_drafter(
                on,
                resident,
                slots,
                pass,
                rows,
                attention,
                engram,
                head,
                drafter.as_mut(),
                Some(&gpu.device),
                &work,
            )?;
            return reply_paged(&chosen, scores);
        }

        let chosen = PagedPrefill::run_prefill(
            on,
            resident,
            slots,
            pass,
            rows,
            attention,
            engram,
            head,
            drafter.as_mut(),
            &work,
            asked,
        )?;
        reply_paged(&chosen, scores)
    }

    fn run_prefill_pair(
        &mut self,
        as_shown: bool,
        asked0: &[Asked],
        work0: &[u32],
        asked1: &[Asked],
        work1: &[u32],
    ) -> Result<Answer> {
        if let Some(d) = self.drafter.as_mut() {
            d.moves_on();
        }
        let work0 = self.tables.follow(work0)?;
        let work1 = self.tables.follow(work1)?;
        let Self { gpu, resident, slots, pass, rows, attention, engram, head, drafter, .. } = self;
        let on = gpu.on();
        let chosen = PagedPrefill::run_prefill_layer_major_pair(
            &gpu.device,
            on,
            resident,
            slots,
            pass,
            rows,
            attention,
            engram,
            head,
            drafter.as_mut(),
            &work0,
            asked0,
            &work1,
            asked1,
            as_shown,
        )?;
        reply_paged(&chosen, false)
    }

    fn sample(&mut self, asked: &[Sampling]) -> Result<Answer> {
        let world_size = self.world_size();
        let count = asked.len();
        check!(0 < count && count <= SLOTS, "a token for {count} slots");
        let Self { gpu, resident, slots, pass, rows, head, first, .. } = self;
        let (on, stream) = (gpu.on(), &gpu.stream);
        stream.fill(&mut rows.streams, ..count * 4 * HIDDEN, 0)?;
        for (row, of) in asked.iter().enumerate() {
            let slot = of.slot as usize;
            let to = stream.write(&mut rows.streams, row * 4 * HIDDEN..(row * 4 + 1) * HIDDEN)?;
            stream.copy(to, stream.read(&slots.last, slot * HIDDEN..(slot + 1) * HIDDEN)?)?;
        }
        stream.put(&mut rows.weighed, 0, first, ..count * 4)?;
        pass.choose_only(count);
        let samples: Vec<_> = asked.iter().map(|of| (of.position, of.sample)).collect();
        states::norm(on, &resident.weights().norm, rows, 0..count, 0, false)?;
        pass.send_samples(stream, &samples)?;
        head.choose_for_world(on, resident.weights(), &rows.input, pass, &slots.faults, count, false, world_size)?;
        head.pack(on, pass, &slots.faults, count, Suspects::None, false)?;
        head.send(on, count)?;
        stream.finish()?;
        let wanted: Vec<_> = asked.iter().map(|of| (of.slot as usize, of.position)).collect();
        let mut own = head.sent(count)?;
        for (candidate, &(slot, position)) in own.iter_mut().zip(&wanted) {
            if slots.faults.first(slot).is_some_and(|first| first <= position) {
                candidate.0 = f64::INFINITY.to_bits();
            }
        }
        let chosen = head::best_by_host_for_world(on.ring, resident.weights().rank, world_size, &own)?;
        reply_paged(&chosen, false)
    }

    fn obey(&mut self, order: Order) -> Result<Answer> {
        if !matches!(order, Order::Map { .. } | Order::Unmap { .. } | Order::Experts | Order::Follow { .. }) {
            if let Some(d) = self.drafter.as_mut() {
                d.moves_on();
            }
        }
        let slabs = |slabs: Vec<u32>| slabs.into_iter().map(|slab| slab as usize).collect::<Vec<_>>();
        match order {
            Order::Load { .. } => return Err(Error::new("it has loaded already")),
            Order::Map { slabs: new } => {
                let mapped = self.slots.pages.map(&slabs(new), &self.gpu.stream)?;
                return Ok(if mapped { Answer::Done } else { Answer::Full });
            }
            Order::Unmap { slabs: old } => {
                self.gpu.stream.finish()?;
                self.slots.pages.unmap(&slabs(old))?;
            }
            Order::Warm => return self.warm(),
            Order::Run { as_shown, asked, work, .. } => return self.run_pass(as_shown, &asked, &work, false),
            Order::RunScored { as_shown, asked, work, .. } => return self.run_pass(as_shown, &asked, &work, true),
            Order::Draft { count, slots: drafting } => {
                let Self { gpu, resident, slots, rows, attention, engram, draft_head, drafter, .. } = self;
                let (Some(d), Some(dh)) = (drafter.as_mut(), draft_head.as_ref()) else {
                    return Err(Error::new("neural DSpark drafter is disabled or missing draft weights"));
                };
                let on = gpu.on();
                d.catch_up_for_world(on, resident.weights(), slots, rows, attention)?;
                let drafts =
                    d.draft_for_world(on, resident.weights(), slots, rows, attention, engram, dh, count, &drafting)?;
                return Ok(Answer::Drafts(drafts));
            }
            Order::Cut { slots: cuts } => {
                let Self { gpu, slots, drafter, .. } = self;
                if let Some(d) = drafter.as_mut() {
                    cuts.iter().try_for_each(|cut| d.forget_slot(cut.slot, cut.length))?;
                }
                let on = gpu.on();
                let stay = cuts.iter().map(|cut| slots.cut(on, cut)).collect::<Result<Vec<_>>>()?;
                let stay: Vec<(u32, u32, u32, u32)> = stay.into_iter().filter(|&(.., count)| count > 0).collect();
                if !stay.is_empty() {
                    if let Some(d) = drafter.as_mut() {
                        d.take_rows_for_world(on, slots, &stay)?;
                    }
                }
            }
            Order::Branch { slot, base, branches } => {
                self.slots.split(&self.gpu.stream, slot, base, branches)?;
            }
            Order::Join { slot, winner, kept } => {
                let Self { gpu, slots, drafter, .. } = self;
                let on = gpu.on();
                if let Some(stay) = slots.join(on, slot, winner, kept)? {
                    if let Some(d) = drafter.as_mut() {
                        d.take_rows_for_world(on, slots, &stay)?;
                    }
                }
            }
            Order::Reset { slots: ids } => {
                if let Some(d) = self.drafter.as_mut() {
                    ids.iter().try_for_each(|&slot| d.forget_slot(slot, 0))?;
                }
                ids.iter().try_for_each(|&slot| self.slots.reset(&self.gpu.stream, slot as usize))?;
            }
            Order::Sample { slots } => return self.sample(&slots),
            Order::Ahead { slot, from, tokens } => {
                let fours = self.slots.learn(slot as usize, from, &tokens)?;
                if self.engram.is_present() && !fours.is_empty() {
                    self.engram.ahead_fours(&fours)?;
                }
            }
            Order::Stop => {
                self.gpu.stream.finish()?;
                let history = self.resident.finish_doorbell();
                self.gpu.ring.close()?;
                history?;
            }
            other => {
                return Err(Error::new(format!("order {} is not supported on paged TP1/TP2 runtime", other.kind())));
            }
        }
        Ok(Answer::Done)
    }
}

fn reply_paged(rows: &[Candidate], scores: bool) -> Result<Answer> {
    if !scores {
        return Ok(Answer::Tokens(rows.iter().map(head::token).collect()));
    }
    check!(rows.len() <= crate::pass::FEW, "too many winners");
    let mut words = Vec::with_capacity(3 * rows.len());
    for row in rows {
        let token = match head::token(row) {
            Some(id) if (id as usize) < VOCABULARY => id,
            Some(id) => return Err(Error::new(format!("invalid token {id}"))),
            None => u32::MAX,
        };
        words.extend([token, row.0 as u32, (row.0 >> 32) as u32]);
    }
    Ok(Answer::Scored(words))
}

fn load_mover(
    names: Option<Names>,
    connect: Connect,
    order: Order,
    exchange: Option<&mut CapExchange<'_>>,
) -> Result<Mover> {
    let Order::Load { rank, rows, pages, slab, checks, pack } = order else {
        return Err(Error::new(format!("order {} comes before the one to load", order.kind())));
    };
    let device = Device::new(names)?;
    let kernels = Rc::new(Kernels::load(&device)?);
    let world_size = connect.world;
    check!(exchange.is_none() || world_size == 2, "boot cap exchange requires TP2");
    let has_external = ExpbFile::discover(Path::new(&pack), rank as usize).is_some();
    if world_size <= 2 || has_external {
        let (ring, store) = connect.all(&device, &kernels, rank, rows as usize)?;
        let paged = PagedLoaded::new(device, kernels, ring, store, rank, rows, pages, slab, &pack, exchange)?;
        Ok(Mover::Paged(Box::new(paged)))
    } else {
        let loaded = Loaded::new(device, kernels, connect, rank, rows, pages, slab, checks, &pack)?;
        Ok(Mover::Has(Box::new(loaded)))
    }
}

impl Obey for Mover {
    fn obey(&mut self, order: Order) -> Result<Answer> {
        let all = match self {
            Self::Has(all) => all,
            Self::Paged(paged) => return paged.obey(order),
            Self::Waits(_) if order == Order::Stop => return Ok(Answer::Done),
            Self::Waits(with) => {
                let Some((names, connect)) = with.take() else {
                    return Err(Error::new("it could not load, and only once can it try"));
                };
                *self = load_mover(names, connect?, order, None)?;
                return Ok(Answer::Done);
            }
        };
        if !matches!(order, Order::Map { .. } | Order::Unmap { .. } | Order::Experts | Order::Follow { .. }) {
            all.drafter.moves_on();
        }
        if !matches!(order, Order::Map { .. }) {
            all.slots.pages.release();
        }
        let stream = &all.gpu.stream;
        let slabs = |slabs: Vec<u32>| slabs.into_iter().map(|slab| slab as usize).collect::<Vec<_>>();
        match order {
            Order::Load { .. } => return Err(Error::new("it has loaded already")),
            Order::Row { .. } => return Err(Error::new("orders in a row come one by one")),
            Order::Map { slabs: new } => {
                return Ok(if all.slots.pages.map(&slabs(new), stream)? { Answer::Done } else { Answer::Full });
            }
            Order::Unmap { slabs: old } => {
                stream.finish()?;
                all.slots.pages.unmap(&slabs(old))?;
            }
            Order::Warm => return passes::warm_for_world(all, all.world_size()),
            Order::Run { as_shown, asked, work, .. } => {
                let (world, gate) = all.world_and_gate();
                return passes::pass_for_world(all, as_shown, &asked, &work, false, world, gate);
            }
            Order::RunScored { as_shown, asked, work, .. } => {
                let (world, gate) = all.world_and_gate();
                return passes::pass_for_world(all, as_shown, &asked, &work, true, world, gate);
            }
            Order::Draft { count, slots } => {
                pause::check_whole(all, slots.iter().map(|one| one.slot))?;
                all.pictures.check_none(slots.iter().map(|one| one.slot))?;
                drafter::catch_up(all)?;
                return drafter::draft(all, count, &slots);
            }
            Order::Follow { before, token, wanted } => return drafter::follow(all, before, token, wanted),
            Order::Cut { slots } => {
                all.pictures.forget(slots.iter().map(|cut| cut.slot));
                return branches::cut(all, &slots);
            }
            Order::Branch { slot, base, branches } => {
                all.pictures.check_none(branches.iter().map(|branch| branch.slot).chain([slot]))?;
                return branches::branch(all, slot, base, branches);
            }
            Order::Join { slot, winner, kept } => return branches::join(all, slot, winner, kept),
            Order::Keep { slot, length, number } => {
                pause::check_whole(all, [slot])?;
                drafter::catch_up(all)?;
                all.slots.keep(&all.gpu.stream, slot as usize, length, number)?;
                // Rows that came over the ring just now may be in it.
                all.gpu.ring.check()?;
                drafter::keep(all, slot, number);
            }
            Order::Restore { slot, length, number } => {
                pause::check_whole(all, [slot])?;
                drafter::catch_up(all)?;
                all.slots.restore(&all.gpu.stream, slot as usize, length, number)?;
                drafter::restore(all, slot, number)?;
                all.pictures.forget([slot]);
            }
            Order::Forget { numbers } => {
                numbers.iter().for_each(|&number| drafter::forget_kept(all, number));
                numbers.into_iter().try_for_each(|number| all.slots.forget(number))?
            }
            Order::Reset { slots } => {
                all.pictures.forget(slots.iter().copied());
                return branches::reset(all, &slots);
            }
            Order::Replay { slot, from, kept } => return branches::replay(all, slot, from, kept),
            Order::Sample { slots } => return passes::sample_for_world(all, &slots, all.world_size()),
            Order::Experts => return passes::experts(all),
            Order::Ahead { slot, from, tokens } => {
                pause::check_whole(all, [slot])?;
                return engram::ahead(all, slot, from, &tokens);
            }
            Order::Look { number, size, patches } => return pictures::look(all, number, size, &patches),
            Order::Place { slot, from, number } => pictures::place(all, slot, from, number)?,
            Order::Drop { numbers } => pictures::drop(all, &numbers)?,
            Order::Redraw { rows, masks } => return again::redraw(all, &rows, &masks, all.world_size()),
            Order::Weigh { rows, masks } => return again::weigh(all, &rows, &masks, all.world_size()),
            Order::Stop => {
                stream.finish()?;
                all.gpu.ring.close()?;
            }
        }
        Ok(Answer::Done)
    }

    fn meet(&mut self, order: cards::Order) -> Result<cards::Answer> {
        match self {
            Self::Has(all) => all.gpu.ring.meet(order),
            Self::Paged(paged) => {
                let answer = paged.gpu.ring.meet(order)?;
                if answer == cards::Answer::Started && paged.world_size() == 2 {
                    paged.agree_tp2_prefill()?;
                    paged.agree_layout()?;
                }
                Ok(answer)
            }
            Self::Waits(_) => Err(Error::new(format!("order {} comes before the one to load", order.kind()))),
        }
    }

    fn ring(&self) -> Option<&dyn Ring> {
        if let Self::Has(all) = self { Some(&*all.gpu.ring) } else { None }
    }
}

#[cfg(test)]
mod cache_tests {
    use super::{LAYERS, governor_caps_from_base, reserve_engram_early, tp2_prefill_agrees, tp2_projection_bits};

    #[test]
    fn governor_uses_the_minimum_after_per_layer_clamping() {
        let mut a = [300; LAYERS];
        let mut b = [312; LAYERS];
        a[3] = 222;
        b[28] = 215;
        let agreed = std::array::from_fn(|i| a[i].min(b[i]));
        // sum=11,837, so 295.925 floors to 295. The smallest layer
        // permits at most 35 rows even when the average exceeds 48 rows.
        assert_eq!(governor_caps_from_base(&agreed), Some((295, 215)));
        assert_eq!(governor_caps_from_base(&[384; LAYERS]), Some((384, 384)));
        assert_eq!(governor_caps_from_base(&[6; LAYERS]), Some((6, 6)));
        assert_eq!(governor_caps_from_base(&[1; LAYERS]), Some((1, 1)));
        for bad in [0, 385, u32::MAX] {
            let mut caps = agreed;
            caps[LAYERS - 1] = bad;
            assert_eq!(governor_caps_from_base(&caps), None);
        }
    }

    #[test]
    fn tp2_ring_modes_have_unique_layouts_without_changing_legacy_bits() {
        let mut seen = std::collections::BTreeSet::new();
        for draft in [false, true] {
            for seed in 0..=2 {
                assert_eq!(tp2_projection_bits(false, false, draft, seed), tp2_projection_bits(false, true, draft, seed));
                for (qkv, mhc) in [(false, false), (true, false), (true, true)] {
                    let bits = tp2_projection_bits(qkv, mhc, draft, seed);
                    for embed in [0u64, 1 << 63] {
                        for head in 0..4 {
                            assert!(seen.insert(bits | head | embed));
                        }
                    }
                }
            }
        }
        assert_eq!(tp2_projection_bits(false, true, false, 0), 0);
        assert_eq!(seen.len(), 144);
    }

    #[test]
    fn tp2_startup_requires_two_matching_prefill_frames() {
        let local = [7u8; 8];
        let both = local.repeat(2);
        assert!(tp2_prefill_agrees(local, &both));
        for bytes in [&[][..], &both[..8], &both[..15], &local.repeat(3)] {
            assert!(!tp2_prefill_agrees(local, bytes));
        }
        for i in 0..both.len() {
            let mut changed = both.clone();
            changed[i] ^= 1;
            assert!(!tp2_prefill_agrees(local, &changed));
        }
    }

    #[test]
    fn only_tp2_auto_claims_the_cache_before_workspaces() {
        for world in 1..=4 {
            assert_eq!(reserve_engram_early(world, None, None, None), world == 2);
        }
        assert!(reserve_engram_early(2, Some(" AUTO "), Some(""), None));
        assert!(!reserve_engram_early(2, Some("256"), None, None));
        assert!(!reserve_engram_early(2, None, Some("267"), None));
        assert!(!reserve_engram_early(2, None, None, Some("2048")));
    }
}
