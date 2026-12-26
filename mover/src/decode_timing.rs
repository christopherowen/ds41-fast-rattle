//! Opt-in main-stream intervals. External event nodes survive CUDA graph replay.
//! Each graph owns its events through Stream::uses. Capture itself records no
//! samples. The mover runs one pass at a time on its thread and already waits
//! for these nodes before reporting. Markers can affect PDL overlap.
use crate::device::Stream;
use crate::error::Result;
use crate::layers::experts::PagedResident;
use cuda_core::{CudaEvent, IntoResult, sys};
use std::{cell::RefCell, collections::BTreeMap, rc::Rc, sync::OnceLock};

#[derive(Clone)]
struct Stamp {
    layer: usize,
    phase: &'static str,
    event: Rc<CudaEvent>,
}

struct Sample {
    stream: usize,
    stamps: Vec<Stamp>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Sample>> = const { RefCell::new(None) };
}

fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("DS41_TP2_DECODE_TIMING").as_deref() {
            Ok("1") => 1,
            Ok("layers") => 2,
            _ => 0,
        },
    )
}

pub(crate) struct Trace(bool);

impl Trace {
    pub(crate) fn begin(stream: &Stream, tp2: bool) -> Result<Self> {
        let trace = Self(tp2 && mode() != 0);
        if trace.0 {
            ACTIVE.set(Some(Sample {
                stream: stream.address(),
                stamps: Vec::with_capacity(480),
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
        for pair in sample.stamps.windows(2) {
            let Stamp {
                layer,
                phase,
                event,
            } = &pair[1];
            let mut ms = 0.0;
            // SAFETY: both events are live on the same stream. No extra stream
            // synchronization, in particular none after speculative draft staging.
            let elapsed = unsafe {
                sys::cu_event_elapsed_time(&mut ms, pair[0].event.cu_event(), event.cu_event())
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
        eprintln!(
            "TP2_DECODE_TIMING rank={rank} kind={kind} rows={rows} captures={captures} total_ms={total:.3} {fields}{paging}"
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

#[inline]
pub(crate) fn mark(stream: &Stream, layer: usize, phase: &'static str) -> Result<()> {
    if mode() == 0
        || !ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|s| s.stream == stream.address()))
    {
        return Ok(());
    }
    let event = Rc::new(
        stream
            .context()
            .new_event_with_flags(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?,
    );
    let stamp = Stamp {
        layer,
        phase,
        event,
    };
    let flags = if stream.recording().is_some() {
        sys::CUevent_record_flags_enum_CU_EVENT_RECORD_EXTERNAL
    } else {
        0
    };
    // SAFETY: the event and stream share a context. The closure below retains
    // the handle both through graph destruction and through the timing query.
    unsafe { sys::cuEventRecordWithFlags(stamp.event.cu_event(), stream.raw(), flags) }.result()?;
    stream.uses(move |s| {
        if s.recording().is_none() {
            ACTIVE.with_borrow_mut(|active| {
                if let Some(sample) = active {
                    let mut next = stamp.clone();
                    if next.layer == usize::MAX {
                        next.layer = sample.stamps.last().map_or(0, |last| last.layer);
                    }
                    sample.stamps.push(next);
                }
            });
        }
        Ok(())
    })
}
