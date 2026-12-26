//! Main-stream diagnostics. Detailed samples use eager submission with ordinary
//! events. Segment samples use the production graphs and record only outside them.
//! Neither path creates CUDA event nodes inside a captured graph.
use crate::device::Stream;
use crate::error::Result;
use crate::layers::experts::PagedResident;
use cuda_core::{CudaContext, CudaEvent, IntoResult, sys};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

struct Stamp {
    layer: usize,
    phase: &'static str,
}

struct Sample {
    stream: usize,
    stamps: Vec<Stamp>,
    depth: usize,
    pool: Pool,
}

// Reserve before the start marker, outside the measured path. No event
// allocation or destruction between the GPU doorbell and its completion.
struct Pool {
    context: Arc<CudaContext>,
    events: Vec<CudaEvent>,
}

const CAPACITY: usize = 768;

thread_local! {
    static SPARE: RefCell<Option<Pool>> = const { RefCell::new(None) };
    static ACTIVE: RefCell<Option<Sample>> = const { RefCell::new(None) };
}

fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("DS41_TP2_DECODE_TIMING").as_deref() {
            Ok("1") => 1,
            Ok("layers") => 2,
            Ok("segments") => 3,
            _ => 0,
        },
    )
}

/// Never bypass graphs outside a detailed TP2 sample.
pub(crate) fn eager(stream: &Stream) -> bool {
    matches!(mode(), 1 | 2)
        && ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|s| s.stream == stream.address()))
}

pub(crate) struct Trace(bool);

impl Trace {
    pub(crate) fn begin(stream: &Stream, tp2: bool, depth: usize) -> Result<Self> {
        let trace = Self(tp2 && mode() != 0);
        if trace.0 {
            let mut pool = SPARE
                .take()
                .filter(|p| Arc::ptr_eq(&p.context, stream.context()))
                .unwrap_or_else(|| Pool {
                    context: stream.context().clone(),
                    events: Vec::new(),
                });
            let capacity = if mode() == 3 { 16 } else { CAPACITY };
            while pool.events.len() < capacity {
                pool.events.push(
                    stream
                        .context()
                        .new_event_with_flags(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?,
                );
            }
            ACTIVE.set(Some(Sample {
                depth,
                pool,
                stream: stream.address(),
                stamps: Vec::with_capacity(capacity),
            }));
            mark(stream, 0, "start")?;
        }
        Ok(trace)
    }

    /// Read only after the normal head-ready or rollout-ready synchronization.
    pub(crate) fn report(
        self,
        rank: usize,
        kind: &str,
        rows: usize,
        captures: u64,
        resident: Option<&PagedResident>,
    ) {
        if !self.0 {
            return;
        }
        let Some(sample) = ACTIVE.take() else { return };
        let mut totals = BTreeMap::new();
        let mut total = 0.0;
        for (i, pair) in sample.stamps.windows(2).enumerate() {
            let Stamp { layer, phase } = &pair[1];
            let mut ms = 0.0;
            // SAFETY: both events are live on the same stream. No extra stream
            // synchronization, in particular none after speculative draft staging.
            let elapsed = unsafe {
                sys::cu_event_elapsed_time(
                    &mut ms,
                    sample.pool.events[i].cu_event(),
                    sample.pool.events[i + 1].cu_event(),
                )
            }
            .result();
            if let Err(err) = elapsed {
                eprintln!("TP2_DECODE_TIMING failed reading {phase} {err:?}");
                return;
            }
            if mode() == 2 {
                eprintln!(
                    "TP2_DECODE_PHASE rank={rank} kind={kind} rows={rows} layer={layer} phase={phase} ms={ms:.4}"
                );
            }
            *totals.entry(*phase).or_insert(0.0f64) += f64::from(ms);
            total += f64::from(ms);
        }
        SPARE.set(Some(sample.pool));
        let fields = totals
            .iter()
            .map(|(k, v)| format!("{k}_ms={v:.3}"))
            .collect::<Vec<_>>()
            .join(" ");
        // Service can overlap hot compute. These counters are deliberately
        // outside the partition of main-stream elapsed time.
        let paging = resident.map_or_else(String::new, |resident| {
            let p = resident.last_pass_stats();
            format!(
                " hot={} cold={} pf_hits={} resumed_bytes={} proxy_us={} put_us={} early_w13={}",
                p.hot_experts,
                p.cold_experts,
                p.prefetch_hits,
                p.resumed_bytes,
                p.nvme_us,
                p.gpu_put_us,
                p.w13_early_layers
            )
        });
        let depth = sample.depth;
        let eager = u8::from(mode() != 3);
        eprintln!(
            "TP2_DECODE_TIMING rank={rank} kind={kind} rows={rows} captures={captures} total_ms={total:.3} eager={eager} depth={depth} {fields}{paging}"
        );
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        if self.0 {
            ACTIVE.set(None);
        }
    }
}

/// Separate draft computation before each reduction from the peer wait.
pub(crate) fn before_wait(stream: &Stream) -> Result<()> {
    if eager(stream) {
        let draft = ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|s| s.depth != 0));
        mark(
            stream,
            usize::MAX,
            if draft { "draft_body" } else { "mix_prep" },
        )?;
    }
    Ok(())
}

#[inline]
pub(crate) fn segment(stream: &Stream, layer: usize, phase: &'static str) -> Result<()> {
    if mode() == 3 {
        record(stream, layer, phase)?;
    }
    Ok(())
}

#[inline]
pub(crate) fn mark(stream: &Stream, layer: usize, phase: &'static str) -> Result<()> {
    if mode() == 0
        || (mode() == 3
            && !matches!(
                phase,
                "start"
                    | "draft_setup"
                    | "draft_fetch_seam"
                    | "engram_gap_l1"
                    | "engram_gap_l14"
                    | "send_seed"
            ))
    {
        return Ok(());
    }
    record(stream, layer, phase)
}

fn record(stream: &Stream, layer: usize, phase: &'static str) -> Result<()> {
    ACTIVE.with_borrow_mut(|active| {
        let Some(s) = active else { return Ok(()) };
        if s.stream != stream.address() || stream.recording().is_some() {
            return Ok(());
        }
        let layer = if layer == usize::MAX {
            s.stamps.last().map_or(0, |last| last.layer)
        } else {
            layer
        };
        let Some(event) = s.pool.events.get(s.stamps.len()) else {
            return Err(crate::error::Error::new(
                "TP2 timing event capacity exceeded",
            ));
        };
        // SAFETY: the context matches and the pool lives through completion.
        unsafe { sys::cuEventRecord(event.cu_event(), stream.raw()) }.result()?;
        s.stamps.push(Stamp { layer, phase });
        Ok(())
    })
}
