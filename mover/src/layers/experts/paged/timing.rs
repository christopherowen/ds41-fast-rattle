//! Main-stream elapsed time by prefill phase. An interval includes idle time
//! (for example while the host waits for the bank) and waits on other streams.
//! Query timestamps only after the caller's existing end-of-pass synchronization.
use crate::device::Stream;
use cuda_core::{CudaEvent, sys};
use std::{cell::RefCell, collections::BTreeMap};

struct Stamp {
    layer: usize,
    phase: &'static str,
    end: CudaEvent,
}

#[derive(Default)]
pub(super) struct Timeline {
    stamps: Option<RefCell<Vec<Stamp>>>,
    by_layer: bool,
    pipe_launches: usize,
}

impl Timeline {
    pub fn begin(tp2: bool) -> Self {
        let value = tp2.then(|| std::env::var("DS41_TP2_PREFILL_TIMING").ok()).flatten();
        let by_layer = value.as_deref() == Some("layers");
        let enabled = by_layer || value.as_deref() == Some("1");
        Self {
            stamps: enabled.then(|| RefCell::new(Vec::with_capacity(800))),
            by_layer,
            pipe_launches: 0,
        }
    }

    pub fn pipelined(&mut self) {
        self.pipe_launches += 1;
    }

    pub fn mark(&self, stream: &Stream, layer: usize, phase: &'static str) {
        let Some(stamps) = &self.stamps else { return };
        match stream.record_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT)) {
            Ok(end) => stamps.borrow_mut().push(Stamp { layer, phase, end }),
            Err(err) => eprintln!("TP2_PREFILL_TIMING failed recording {phase} {err:?}"),
        }
    }

    pub fn report(&mut self, rank: usize, paired: bool, pass: u64) {
        let Some(stamps) = self.stamps.take() else { return };
        let stamps = stamps.into_inner();
        let mut totals = BTreeMap::<_, f64>::new();
        for pair in stamps.windows(2) {
            let Stamp { layer, phase, end } = &pair[1];
            let ms = match pair[0].end.elapsed_ms(end) {
                Ok(ms) => ms,
                Err(err) => {
                    eprintln!("TP2_PREFILL_TIMING failed reading {phase} {err:?}");
                    return;
                }
            };
            if self.by_layer {
                eprintln!("TP2_PREFILL_PHASE rank={rank} pass={pass} layer={layer} phase={phase} ms={ms:.3}");
            }
            *totals.entry(*phase).or_default() += f64::from(ms);
        }
        let fields = totals
            .iter()
            .map(|(k, v)| format!("{k}_ms={v:.2}"))
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!(
            "TP2_PREFILL_TIMING rank={rank} pass={pass} paired={paired} pipe_launches={} {fields}",
            self.pipe_launches
        );
    }
}
