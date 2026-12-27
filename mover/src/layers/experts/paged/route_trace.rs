//! Optional ordered decode traces for tools/tp2_route_report.py. Only the
//! main thread writes files, after a pass has drained. No tokens, weights,
//! device addresses, CUDA graph nodes or new GPU transfers.
use super::{CHOSEN, EXPERTS, LAYERS};
use crate::check;
use crate::error::{During, Error, Result};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

const MAGIC: &[u8] = b"TP2RTE01";
const MASK_BYTES: usize = EXPERTS / 8;
const LAYER: usize = 8 + 3 * MASK_BYTES;
const HEADER: usize = 16;
const _: () = assert!(MASK_BYTES == 48 && LAYERS == 40 && CHOSEN == 6);

pub(super) struct Trace<W = BufWriter<File>> {
    writer: W,
    frame: Box<[u8; HEADER + LAYERS * LAYER]>,
    rows: usize,
    next: usize,
    frames: u32,
    bad: bool,
}

impl Trace {
    pub(super) fn open(path: &Path) -> Result<Self> {
        check!(
            path.is_absolute(),
            "DS41_TP2_ROUTE_TRACE requires a new absolute file path"
        );
        let file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(path)
            .during(path.display())?;
        let trace = Self::new(BufWriter::with_capacity(256 << 10, file))?;
        eprintln!("TP2_ROUTE_TRACE rank=0 path={}", path.display());
        Ok(trace)
    }
}

impl<W: Write> Trace<W> {
    fn new(mut writer: W) -> Result<Self> {
        writer.write_all(MAGIC).during("begin TP2 route trace")?;
        Ok(Self {
            writer,
            frame: Box::new([0; HEADER + LAYERS * LAYER]),
            rows: 0,
            next: 0,
            frames: 0,
            bad: false,
        })
    }

    /// Call after WS_LOAN changes, before the first admission of this pass.
    pub(super) fn begin(
        &mut self,
        pass: u64,
        rows: u32,
        capacity: impl Fn(usize) -> u32,
        resident: impl Fn(usize, u16) -> bool,
    ) -> Result<()> {
        check!(
            self.rows == 0 && pass != 0 && (1..=16).contains(&rows),
            "bad TP2 route frame"
        );
        self.rows = rows as usize;
        self.frame.fill(0);
        self.frame[..8].copy_from_slice(&pass.to_le_bytes());
        self.frame[8..12].copy_from_slice(&rows.to_le_bytes());
        for (layer, entry) in self.frame[HEADER..].chunks_exact_mut(LAYER).enumerate() {
            let cap = capacity(layer);
            check!((1..=EXPERTS as u32).contains(&cap), "invalid route capacity {cap}");
            entry[..2].copy_from_slice(&(cap as u16).to_le_bytes());
            for id in 0..EXPERTS {
                if resident(layer, id as u16) {
                    entry[8 + id / 8] |= 1 << (id % 8);
                }
            }
        }
        Ok(())
    }

    /// Runs under the proxy mutex. Defer validation errors until the next
    /// host fence so diagnostics never strand a GPU waiting for its reply.
    pub(super) fn visit(&mut self, layer: usize, active: &[u32], cold: &[u32], nvme_us: u64) {
        if self.rows == 0 {
            return;
        }
        if layer != self.next
            || layer >= LAYERS
            || active.is_empty()
            || active.len() > self.rows * CHOSEN
            || cold.len() > active.len()
            || nvme_us > u64::from(u32::MAX)
        {
            self.bad = true;
            return;
        }
        let entry = &mut self.frame[HEADER + layer * LAYER..][..LAYER];
        entry[4..8].copy_from_slice(&(nvme_us as u32).to_le_bytes());
        for (i, ids) in [active, cold].into_iter().enumerate() {
            for &id in ids {
                let id = id as usize;
                if id >= EXPERTS {
                    self.bad = true;
                    return;
                }
                let byte = &mut entry[8 + (i + 1) * MASK_BYTES + id / 8];
                let bit = 1 << (id % 8);
                self.bad |= *byte & bit != 0;
                *byte |= bit;
            }
        }
        for i in 8..8 + MASK_BYTES {
            self.bad |= entry[i + 2 * MASK_BYTES] != entry[i + MASK_BYTES] & !entry[i];
        }
        self.next += 1;
    }

    pub(super) fn end_pass(&mut self) -> Result<()> {
        if self.rows != 0 {
            check!(
                !self.bad && self.next == LAYERS,
                "inconsistent TP2 route frame {} after {} layers",
                self.frames,
                self.next
            );
            self.writer.write_all(&self.frame[..]).during("write TP2 route frame")?;
            self.frames = self
                .frames
                .checked_add(1)
                .ok_or_else(|| Error::new("too many TP2 route frames"))?;
            self.rows = 0;
            self.next = 0;
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<()> {
        self.end_pass()?;
        let mut end = [0; HEADER];
        end[8..12].copy_from_slice(&self.frames.to_le_bytes());
        self.writer.write_all(&end).during("close TP2 route trace")?;
        self.writer.flush().during("flush TP2 route trace")?;
        eprintln!("TP2_ROUTE_TRACE rank=0 frames={}", self.frames);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_snapshot_uses_little_endian_expert_bits_and_pass_gaps() {
        let mut out = Vec::new();
        let mut trace = Trace::new(&mut out).unwrap();
        for pass in [2, 3, 6] {
            trace.begin(pass, 1, |_| 267, |_, id| id == 0 || id == 383).unwrap();
            for layer in 0..LAYERS {
                trace.visit(layer, &[383, 128, 0, 63], &[63, 128], 1700);
            }
            trace.end_pass().unwrap();
            trace.visit(0, &[9], &[9], 1); // untraced prefill
        }
        trace.finish().unwrap();
        let size = HEADER + LAYERS * LAYER;
        assert_eq!(&out[..8], MAGIC);
        assert_eq!(out.len(), 8 + 3 * size + HEADER);
        for (i, pass) in [2, 3, 6].into_iter().enumerate() {
            let frame = &out[8 + i * size..];
            assert_eq!(frame[0], pass);
            assert_eq!(frame[8], 1);
            let first = &frame[HEADER..];
            assert_eq!(&first[..2], &267u16.to_le_bytes());
            assert_eq!(&first[4..8], &1700u32.to_le_bytes());
            assert_eq!((first[8], first[55], first[56], first[103]), (1, 128, 1, 128));
            assert_eq!((first[111], first[120], first[151]), (128, 1, 0));
        }
        assert_eq!(&out[out.len() - 8..], &3u64.to_le_bytes());
    }

    #[test]
    fn refuse_incomplete_duplicate_and_unreconciled_masks() {
        for wrong in 0..6 {
            let mut trace = Trace::new(Vec::new()).unwrap();
            trace.begin(4, 1, |_| 267, |_, id| id == 0).unwrap();
            for layer in 0..LAYERS {
                match (layer, wrong) {
                    (39, 0) => (),
                    (0, 1) => trace.visit(1, &[0], &[], 0),
                    (1, 2) => trace.visit(1, &[1, 1], &[1], 10),
                    (2, 3) => trace.visit(2, &[1], &[], 0),
                    (3, 4) => trace.visit(3, &[0], &[0], 10),
                    (4, 5) => trace.visit(4, &[384], &[384], 10),
                    _ => trace.visit(layer, &[0], &[], 0),
                }
            }
            assert!(trace.finish().is_err());
        }
    }
}
