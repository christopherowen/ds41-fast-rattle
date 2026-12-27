//! Main-stream diagnostics. Detailed samples use eager submission with ordinary
//! events. Segment samples use the production graphs and record only outside them.
//! Stamps use the same one-thread globaltimer kernel as the reference on
//! graph replay. No path creates event nodes inside a captured graph.
use crate::device::Stream;
use crate::error::Result;
use crate::kernels::Kernels;
use crate::layers::experts::PagedResident;
use cuda_core::{CudaContext, CudaEvent, IntoResult, sys};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

#[derive(Clone, Copy)]
struct Stamp {
    slot: usize,
    layer: usize,
    phase: &'static str,
}

struct Sample {
    stream: usize,
    stamps: Vec<Stamp>,
    depth: usize,
    pool: Pool,
    cursor: Cursor,
}

// Reserve before the start marker, outside the measured path. No event
// allocation or destruction between the GPU doorbell and its completion.
struct Pool {
    context: Arc<CudaContext>,
    events: Vec<CudaEvent>,
}

// Each layer has its own range, so a separately cached segment can
// follow a different preceding graph without aliasing an earlier write.
const STRIDE: usize = 32;
const WORDS: usize = (crate::model::LAYERS + 1) * STRIDE;

struct Cursor {
    previous: usize,
    next: [usize; crate::model::LAYERS + 1],
}

impl Default for Cursor {
    fn default() -> Self {
        Self {
            previous: 0,
            next: [0; crate::model::LAYERS + 1],
        }
    }
}

impl Cursor {
    fn allocate(&mut self, layer: usize, phase: &'static str) -> Result<Stamp> {
        let layer = if layer == usize::MAX {
            self.previous
        } else {
            layer
        };
        if layer >= self.next.len() || self.next[layer] >= STRIDE {
            return Err(crate::error::Error::new("TP2 timing slot overflow"));
        }
        let slot = layer * STRIDE + self.next[layer];
        self.previous = layer;
        self.next[layer] += 1;
        Ok(Stamp { slot, layer, phase })
    }

    fn replay(&mut self, stamp: Stamp) {
        self.previous = stamp.layer;
        let used = &mut self.next[stamp.layer];
        *used = (*used).max(stamp.slot % STRIDE + 1);
    }
}

const CAPACITY: usize = WORDS;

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
            Ok("stamps") => 4,
            _ => 0,
        },
    )
}

/// Never bypass graphs outside a detailed TP2 sample.
pub(crate) fn eager(stream: &Stream) -> bool {
    matches!(mode(), 1 | 2)
        && ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|s| s.stream == stream.address()))
}

pub(crate) fn detailed(stream: &Stream) -> bool {
    matches!(mode(), 1 | 2 | 4)
        && ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|s| s.stream == stream.address()))
}

pub(crate) struct Trace<'a>(Option<&'a Kernels>);

impl<'a> Trace<'a> {
    pub(crate) fn begin(
        kernels: &'a Kernels,
        stream: &Stream,
        tp2: bool,
        depth: usize,
    ) -> Result<Self> {
        let trace = Self((tp2 && mode() != 0).then_some(kernels));
        if trace.0.is_some() {
            let mut pool = SPARE
                .take()
                .filter(|p| Arc::ptr_eq(&p.context, stream.context()))
                .unwrap_or_else(|| Pool {
                    context: stream.context().clone(),
                    events: Vec::new(),
                });
            if mode() == 4 && kernels.decode_clock.get().is_none() {
                let clock = stream.device().pinned_for_kernels("decode_clock", WORDS)?;
                kernels.decode_clock.get_or_init(|| RefCell::new(clock));
            }
            let capacity = match mode() {
                3 => 16,
                4 => 0,
                _ => CAPACITY,
            };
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
                cursor: Cursor::default(),
                stamps: Vec::with_capacity(CAPACITY),
            }));
            mark(kernels, stream, 0, "start")?;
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
        let Some(kernels) = self.0 else { return };
        let Some(sample) = ACTIVE.take() else { return };
        let mut totals = BTreeMap::new();
        let mut first_wait = String::new();
        let mut total = 0.0;
        let clock = kernels.decode_clock.get().map(|c| c.borrow());
        let times = if let Some(c) = &clock {
            match c.values(..) {
                Ok(times) => Some(times),
                Err(e) => {
                    eprintln!("TP2_DECODE_TIMING failed reading clock {e:?}");
                    return;
                }
            }
        } else {
            None
        };
        for (i, pair) in sample.stamps.windows(2).enumerate() {
            let Stamp { layer, phase, .. } = &pair[1];
            let ms = if let Some(times) = &times {
                let Some(ns) = times[pair[1].slot].checked_sub(times[pair[0].slot]) else {
                    eprintln!("TP2_DECODE_TIMING failed nonmonotone clock at {phase}");
                    return;
                };
                ns as f32 / 1_000_000.0
            } else {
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
                ms
            };
            if mode() == 2 {
                eprintln!(
                    "TP2_DECODE_PHASE rank={rank} kind={kind} rows={rows} layer={layer} phase={phase} ms={ms:.4}"
                );
            }
            // Subset of roce_wait_ms, excluded from the additive _ms partition.
            if *phase == "roce_wait" && first_wait.is_empty() {
                first_wait = format!(" first_wait_layer={layer} first_wait_us={:.2}", ms * 1e3);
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
        let eager = u8::from(matches!(mode(), 1 | 2));
        let stamped = u8::from(mode() == 4);
        eprintln!(
            "TP2_DECODE_TIMING rank={rank} kind={kind} rows={rows} captures={captures} total_ms={total:.3} eager={eager} stamped={stamped} depth={depth} {fields}{paging}{first_wait}"
        );
    }
}

impl Drop for Trace<'_> {
    fn drop(&mut self) {
        if self.0.is_some() {
            ACTIVE.set(None);
        }
    }
}

/// Separate draft computation before each reduction from the peer wait.
pub(crate) fn before_wait(kernels: &Kernels, stream: &Stream) -> Result<()> {
    if detailed(stream) {
        let draft = ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|s| s.depth != 0));
        mark(
            kernels,
            stream,
            usize::MAX,
            if draft { "draft_body" } else { "mix_prep" },
        )?;
    }
    Ok(())
}

/// Extra projection boundaries in the GPU clock and per-layer traces.
#[inline]
pub(crate) fn projection(
    kernels: &Kernels,
    stream: &Stream,
    layer: usize,
    phase: &'static str,
) -> Result<()> {
    if matches!(mode(), 2 | 4) {
        mark(kernels, stream, layer, phase)?;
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
pub(crate) fn mark(
    kernels: &Kernels,
    stream: &Stream,
    layer: usize,
    phase: &'static str,
) -> Result<()> {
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
    let phase = if phase == "attn" && matches!(mode(), 2 | 4) {
        "attn_wob"
    } else {
        phase
    };
    if mode() == 4 {
        return stamp(kernels, stream, layer, phase);
    }
    record(stream, layer, phase)
}

fn stamp(kernels: &Kernels, stream: &Stream, layer: usize, phase: &'static str) -> Result<()> {
    if !detailed(stream) {
        return Ok(());
    }
    let marker = ACTIVE.with_borrow_mut(|a| a.as_mut().unwrap().cursor.allocate(layer, phase))?;
    let prog = &kernels.streams.stamp;
    let mut clock = kernels.decode_clock.get().unwrap().borrow_mut();
    prog.stamp(
        stream,
        &*kernels.one(1, 1, |s| prog.prepare_stamp(s))?,
        &mut *stream.write_here(&mut clock, marker.slot..marker.slot + 1)?,
    )?;
    // Capture retains the launch and the note. Push only when actually run.
    stream.uses(move |s| {
        if s.recording().is_none() {
            ACTIVE.with_borrow_mut(|a| {
                if let Some(sample) = a {
                    sample.cursor.replay(marker);
                    sample.stamps.push(marker);
                }
            });
        }
        Ok(())
    })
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
        s.stamps.push(Stamp {
            slot: 0,
            layer,
            phase,
        });
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_replay_preserves_layer_slots_and_the_uncaptured_tail() {
        let mut recording = Cursor::default();
        let mut replay = Cursor::default();
        let mut written = [false; WORDS];
        for layer in 0..crate::model::LAYERS {
            if matches!(layer, 0 | 1 | 14) {
                // Start and Engram gap stamps are issued before the graph.
                let before = replay.allocate(layer, "outside").unwrap();
                assert_eq!(
                    before.slot,
                    recording.allocate(layer, "outside").unwrap().slot
                );
                written[before.slot] = true;
            }
            for i in 0..22 {
                let at = if i == 7 || i == 15 { usize::MAX } else { layer };
                let stamp = recording.allocate(at, "inside").unwrap();
                assert_eq!(stamp.layer, layer);
                assert!(!written[stamp.slot]);
                written[stamp.slot] = true;
                replay.replay(stamp);
            }
        }
        let head = recording.allocate(crate::model::LAYERS, "lm_head").unwrap();
        replay.replay(head);
        let tail = replay.allocate(crate::model::LAYERS, "send_seed").unwrap();
        assert_eq!(tail.slot, head.slot + 1);
        assert!(tail.slot < WORDS);
    }

    #[test]
    fn a_full_layer_cannot_overwrite_the_next_one() {
        let mut cursor = Cursor::default();
        for slot in 0..STRIDE {
            assert_eq!(cursor.allocate(0, "body").unwrap().slot, slot);
        }
        assert!(cursor.allocate(usize::MAX, "extra").is_err());
        assert_eq!(cursor.allocate(1, "first").unwrap().slot, STRIDE);
    }
}
