//! Optional decode SSD advisory. One GPU producer, one CPU reader. The
//! normal miss handshake and the ordered hit ring establish record lifetimes.

use super::*;

pub(super) struct Predictor {
    pub(super) mode: router_read::Mode,
    records: Words,
}

impl Predictor {
    pub(super) fn new(device: &Device, world_size: u8, shared: &Mutex<ProxyShared>) -> Result<Option<Self>> {
        let mode = router_read::Mode::parse(std::env::var("DS41_TP2_ROUTER_LOOKAHEAD").ok().as_deref());
        if world_size != 2 || mode == router_read::Mode::Off {
            return Ok(None);
        }
        let records = device.words("h_tp2_router_reads", router_read::WORDS)?;
        let mut guard = shared.lock().map_err(|_| Error::new("router forecast lock poisoned"))?;
        guard.router_reads = Some(router_read::Observer::new(mode, records.host_words()));
        Ok(Some(Self { mode, records }))
    }

    pub(super) fn report(&self, rank: usize, shared: &Mutex<ProxyShared>) -> Result<()> {
        let guard = shared.lock().map_err(|_| Error::new("router forecast lock poisoned"))?;
        if let Some(observer) = &guard.router_reads {
            let a = observer.accuracy;
            eprintln!(
                "TP2_ROUTER_FORECAST rank={rank} mode={:?} budget={} published={} scored={} cold={} candidates={} correct={}",
                self.mode, guard.lookahead_max, a.published, a.scored, a.cold, a.candidates, a.correct,
            );
        }
        Ok(())
    }

    pub(super) fn launch(
        &self,
        on: On<'_>,
        layer: usize,
        count: usize,
        target: &FeedForward<PagedExperts>,
        rows: &Rows,
        scores: &mut Buffer<f32>,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        macro_rules! gate {
            ($name:ident, $prepare:ident) => {{
                let prog = &kernels.streams.$name;
                prog.$name(
                    stream,
                    &*kernels.two([EXPERTS / 4, 1], [32, 4], |shape| prog.$prepare(shape))?,
                    &*stream.read(&rows.input, ..count * HIDDEN)?.of()?,
                    &*stream.read(&target.gate, ..)?.of()?,
                    &mut *stream.write(scores, ..count * EXPERTS)?,
                    count as u32,
                    EXPERTS as u32,
                    HIDDEN as u32,
                    0,
                )?;
            }};
        }
        match count {
            6 => gate!(router_6, prepare_router_6),
            1..=8 => gate!(router_8, prepare_router_8),
            _ => gate!(router_16, prepare_router_16),
        }
        let submit = &kernels.moe.publish_forecast;
        let stride = router_read::STRIDE;
        submit.publish_forecast(
            stream,
            &*kernels.one(1, 256, |s| submit.prepare_publish_forecast(s))?,
            &*stream.read(scores, ..count * EXPERTS)?,
            &*stream.read(&target.bias, ..)?,
            &*self.records.read(layer * stride..(layer + 1) * stride)?,
            count as u32,
        )?;
        Ok(())
    }
}
