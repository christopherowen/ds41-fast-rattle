//! Losslessly transcode TP2 external expert scales to the kernels' hybrid row format.
//! Raw and compact DS41EXPB files both yield decoded UE8M0 bytes from `scales_direct`.
//! No changes to the on-disk layout, resident weight slots or the eager draft experts.

use super::{PagedExperts, Scales};
use crate::check;
use crate::device::Device;
use crate::error::{During, Error, Result};
use crate::memory::Place;
use crate::model::{EXPERTS, HIDDEN, SCALED};
use crate::pack::ExpertFile;
use std::ops::Range;

#[derive(Default)]
struct Slab {
    bytes: Vec<u8>,
    starts: Vec<u32>,
    // Each pair describes one expert. Row starts are relative to *its* byte slice.
    experts: Vec<(Range<usize>, Range<usize>)>,
}

impl Slab {
    fn push(&mut self, raw: &[u8], rows: usize, blocks: usize) -> Result<()> {
        check!(
            matches!((rows, blocks), (1152, 160) | (5120, 36)) && raw.len() == rows * blocks,
            "bad TP2 external scale matrix {rows}x{blocks} ({} bytes)",
            raw.len()
        );
        let (start, first) = (self.bytes.len(), self.starts.len());
        for row in raw.chunks_exact(blocks) {
            let relative =
                u32::try_from(self.bytes.len() - start).map_err(|_| Error::new("scale row offset overflow"))?;
            self.starts.push(relative);
            let (lo, hi) = row.iter().fold((u8::MAX, 0), |(lo, hi), &v| (lo.min(v), hi.max(v)));
            if hi - lo > 3 {
                self.bytes.push(0);
                self.bytes.extend_from_slice(row);
            } else {
                self.bytes.extend_from_slice(&[2, lo]);
                self.bytes.extend(
                    row.chunks_exact(4).map(|v| (v[0] - lo) | (v[1] - lo) << 2 | (v[2] - lo) << 4 | (v[3] - lo) << 6),
                );
            }
        }
        self.experts.push((start..self.bytes.len(), first..self.starts.len()));
        Ok(())
    }

    // Decide per plane before allocating any GPU memory. A matrix of entirely wide
    // rows would otherwise cost five more bytes per row than the original.
    fn finish(&mut self, height: usize, blocks: usize) -> Result<usize> {
        let size = self.bytes.len() + self.starts.len() * size_of::<u32>();
        if size < self.starts.len() * blocks {
            return Ok(size);
        }
        self.bytes = crate::pack::rows(&self.bytes, self.starts.len(), blocks)?;
        self.starts.clear();
        let stride = height * blocks;
        for (i, ranges) in self.experts.iter_mut().enumerate() {
            *ranges = (i * stride..(i + 1) * stride, 0..0);
        }
        Ok(self.bytes.len())
    }

    fn upload(&self, device: &Device, layer: usize, which: usize) -> Result<Scales> {
        let name = format!("layers.{layer}.ffn.experts.s{which}");
        let bytes = device.fixed(&format!("{name}_ext"), &self.bytes)?;
        let starts =
            (!self.starts.is_empty()).then(|| device.fixed(&format!("{name}_starts"), &self.starts)).transpose()?;
        let base = bytes.place()?;
        let offsets = starts.as_ref().map(|s| s.place()).transpose()?;
        let mut scales = Vec::with_capacity(self.experts.len());
        let mut rows = Vec::with_capacity(self.experts.len());
        for (data, indices) in &self.experts {
            scales.push(base.part(data.clone())?);
            rows.push(match &offsets {
                Some(at) => at.part(indices.clone())?,
                None => Place::nowhere(),
            });
        }
        Ok(Scales {
            scales: device.table(&format!("{name}_at"), &scales)?,
            rows: device.table(&format!("{name}_rows"), &rows)?,
            _backing: Some(bytes),
            _row_backing: starts,
        })
    }
}

pub(super) fn bind(
    device: &Device,
    file: &mut ExpertFile,
    layer: usize,
    count: usize,
    inner: usize,
) -> Result<(PagedExperts, usize)> {
    check!(file.has_external_experts() && count == EXPERTS && inner == 1152, "expected TP2 external experts");
    let mut slabs: [Slab; 3] = Default::default();
    let shapes = [(inner, HIDDEN / SCALED), (inner, HIDDEN / SCALED), (HIDDEN, inner / SCALED)];
    for expert in 0..count {
        let sc = file.scales_direct(layer, expert)?;
        check!(sc.starts.is_none(), "expected decoded DS41EXPB scales");
        for ((slab, raw), (rows, blocks)) in slabs.iter_mut().zip(&sc.bytes).zip(shapes) {
            slab.push(raw, rows, blocks).during(format_args!("DS41EXPB L{layer} E{expert}"))?;
        }
    }
    let mut bytes = 0;
    for (slab, (rows, blocks)) in slabs.iter_mut().zip(shapes) {
        bytes += slab.finish(rows, blocks)?;
    }
    let experts = PagedExperts {
        w1: slabs[0].upload(device, layer, 1)?,
        w3: slabs[1].upload(device, layer, 3)?,
        w2: slabs[2].upload(device, layer, 2)?,
    };
    Ok((experts, bytes))
}

#[cfg(test)]
mod tests {
    use super::Slab;
    use crate::pack::{row_starts, rows};

    #[test]
    fn exact_expert_local_offsets_and_bytes_for_both_tp2_widths() {
        for (height, width) in [(1152, 160), (5120, 36)] {
            let mut slab = Slab::default();
            let mut raw = vec![255; height * width];
            let mut mixed = raw.clone();
            for (i, row) in mixed.chunks_exact_mut(width).enumerate() {
                let base = if i % 2 == 0 { 0 } else { 252 };
                row.fill(base);
                // Cover all four-delta bytes, including a boundary across W2's two 18-scale chunks.
                for j in 0..4 {
                    row[16 + j] += ((i >> (2 * j)) & 3) as u8;
                }
            }
            mixed[0] = 4;
            mixed[height * width - 1] = 0;
            // Identical payloads must still have valid local offsets after uneven experts.
            for matrix in [&mixed, &raw, &mixed] {
                slab.push(matrix, height, width).unwrap();
            }
            raw.fill(0);
            for row in raw.chunks_exact_mut(width) {
                row[width - 1] = 255;
            }
            slab.push(&raw, height, width).unwrap();
            let (mut end, mut next) = (0, 0);
            for (i, (data, indices)) in slab.experts.iter().enumerate() {
                assert_eq!((data.start, indices.start), (end, next));
                let bytes = &slab.bytes[data.clone()];
                let starts = &slab.starts[indices.clone()];
                assert_eq!(starts[0], 0);
                assert_eq!(starts, row_starts(bytes, height, width).unwrap());
                let decoded = rows(bytes, height, width).unwrap();
                match i {
                    1 => {
                        assert_eq!(bytes.len(), height * (2 + width / 4));
                        assert!(decoded.iter().all(|&b| b == 255));
                    }
                    3 => {
                        assert_eq!(bytes.len(), height * (1 + width));
                        assert_eq!(decoded, raw);
                    }
                    _ => assert_eq!(decoded, mixed),
                }
                (end, next) = (data.end, indices.end);
            }
            assert_eq!((end, next), (slab.bytes.len(), slab.starts.len()));
            assert_eq!(slab.finish(height, width).unwrap(), end + 4 * next);
            assert_eq!(slab.starts.len(), next);
        }
    }

    #[test]
    fn wide_planes_use_plain_bytes_and_empty_offsets() {
        for (height, width) in [(1152, 160), (5120, 36)] {
            let mut slab = Slab::default();
            let raw: Vec<_> = (0..height * width).map(|i| i as u8).collect();
            for _ in 0..2 {
                slab.push(&raw, height, width).unwrap();
            }
            assert_eq!(slab.finish(height, width).unwrap(), 2 * raw.len());
            assert!(slab.starts.is_empty());
            for (data, indices) in slab.experts {
                assert!(indices.is_empty());
                assert_eq!(slab.bytes[data], raw);
            }
        }
    }

    #[test]
    fn rejects_wrong_width_or_size_before_appending() {
        let mut slab = Slab::default();
        for (rows, blocks, size) in [(1152, 160, 184319), (5120, 36, 184321), (5120, 18, 92160), (0, 0, 0)] {
            assert!(slab.push(&vec![0; size], rows, blocks).is_err());
        }
        assert!(slab.bytes.is_empty() && slab.starts.is_empty() && slab.experts.is_empty());
    }
}
