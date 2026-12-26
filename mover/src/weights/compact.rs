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
use std::collections::HashMap;
use std::ops::Range;

/// Byte lengths requested from Device::fixed, excluding any CUDA allocator rounding.
/// Device::table adds one (address, length) pair per expert for each of the two tables.
#[derive(Default)]
pub(super) struct Storage {
    data: usize,
    offsets: usize,
    tables: usize,
    saved: usize,
}

impl Storage {
    fn record(&mut self, data: usize, words: usize, logical_words: usize, experts: usize) {
        self.data += data;
        self.offsets += words * size_of::<u32>();
        self.tables += 2 * experts * size_of::<[u64; 2]>();
        self.saved += (logical_words - words) * size_of::<u32>();
    }

    pub(super) fn report(&self, rank: usize) {
        let bytes = self.data + self.offsets;
        eprintln!(
            "[tp2_paging r{rank}] compact_scale_bytes={bytes} (including row offsets) \
             compact_scale_data_bytes={} compact_scale_offset_bytes={} compact_scale_saved_bytes={} \
             compact_scale_table_bytes={} compact_scale_total_bytes={}",
            self.data,
            self.offsets,
            self.saved,
            self.tables,
            bytes + self.tables,
        );
    }
}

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
    fn finish(&mut self, height: usize, blocks: usize) -> Result<()> {
        let size = self.bytes.len() + self.starts.len() * size_of::<u32>();
        if size < self.starts.len() * blocks {
            self.share_offsets();
            return Ok(());
        }
        self.bytes = crate::pack::rows(&self.bytes, self.starts.len(), blocks)?;
        self.starts.clear();
        let stride = height * blocks;
        for (i, ranges) in self.experts.iter_mut().enumerate() {
            *ranges = (i * stride..(i + 1) * stride, 0..0);
        }
        Ok(())
    }

    // Each table starts at row zero relative to its own expert's bytes. Intern
    // by the entire u32 slice, so even a hash collision cannot alias distinct
    // wide-row layouts. Only the index ranges change, never the data ranges.
    fn share_offsets(&mut self) {
        let mut unique = HashMap::with_capacity(self.experts.len());
        let mut shared = Vec::new();
        for (_, indices) in &mut self.experts {
            let local = &self.starts[indices.clone()];
            let canonical = unique.entry(local).or_insert_with(|| {
                let start = shared.len();
                shared.extend_from_slice(local);
                start..shared.len()
            });
            *indices = canonical.clone();
        }
        self.starts = shared;
    }

    fn upload(&self, device: &Device, layer: usize, which: usize, storage: &mut Storage) -> Result<Scales> {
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
        storage.record(
            bytes.len(),
            starts.as_ref().map_or(0, |s| s.len()),
            self.experts.iter().map(|(_, indices)| indices.len()).sum(),
            self.experts.len(),
        );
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
    storage: &mut Storage,
) -> Result<PagedExperts> {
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
    for (slab, (rows, blocks)) in slabs.iter_mut().zip(shapes) {
        slab.finish(rows, blocks)?;
    }
    Ok(PagedExperts {
        w1: slabs[0].upload(device, layer, 1, storage)?,
        w3: slabs[1].upload(device, layer, 3, storage)?,
        w2: slabs[2].upload(device, layer, 2, storage)?,
    })
}

#[cfg(test)]
mod tests {
    use super::{Slab, Storage};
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
            slab.finish(height, width).unwrap();
            assert_eq!(slab.bytes.len(), end);
            assert_eq!(slab.starts.len(), next - height);
            assert_eq!(slab.experts[0].1, slab.experts[2].1);
            for (data, indices) in slab.experts {
                assert_eq!(
                    slab.starts[indices],
                    row_starts(&slab.bytes[data], height, width).unwrap()
                );
            }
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
            slab.finish(height, width).unwrap();
            assert_eq!(slab.bytes.len(), 2 * raw.len());
            assert!(slab.starts.is_empty());
            for (data, indices) in slab.experts {
                assert!(indices.is_empty());
                assert_eq!(slab.bytes[data], raw);
            }
        }
    }

    #[test]
    fn equal_offsets_share_across_different_values_but_not_different_escape_positions() {
        for (height, width) in [(1152, 160), (5120, 36)] {
            let mut slab = Slab::default();
            let mut expected = Vec::new();
            // Same number of wide rows can give different starts. A final
            // wide row changes the data length but leaves all starts intact.
            for (i, escape) in [None, Some(1), Some(2), Some(1), Some(height - 1), None]
                .into_iter()
                .enumerate()
            {
                let mut raw = vec![i as u8; height * width];
                if let Some(row) = escape {
                    raw[row * width] = 255;
                }
                slab.push(&raw, height, width).unwrap();
                expected.push(raw);
            }
            let original = slab.bytes.clone();
            let original_experts = slab.experts.clone();
            let original_offsets = slab.starts.clone();
            slab.finish(height, width).unwrap();
            assert_eq!(slab.bytes, original);
            assert_eq!(slab.starts.len(), 3 * height);
            for (i, (data, indices)) in slab.experts.iter().enumerate() {
                assert_eq!(*data, original_experts[i].0);
                let local = &original_offsets[original_experts[i].1.clone()];
                assert_eq!(&slab.starts[indices.clone()], local);
                assert_eq!(rows(&slab.bytes[data.clone()], height, width).unwrap(), expected[i]);
                for (j, (_, other)) in slab.experts.iter().enumerate() {
                    assert_eq!(
                        indices == other,
                        local == &original_offsets[original_experts[j].1.clone()]
                    );
                }
            }
        }
    }

    #[test]
    fn full_layer_shares_one_vector_per_uniform_plane_and_counts_allocated_words() {
        let mut storage = Storage::default();
        for (height, width) in [(1152, 160), (1152, 160), (5120, 36)] {
            let mut slab = Slab::default();
            // Exercise all 384 ranges without materializing 384 weight matrices.
            let stride = 2 + width / 4;
            for i in 0..384 {
                let first = slab.starts.len();
                slab.starts.extend((0..height).map(|r| (r * stride) as u32));
                slab.experts
                    .push((i * height * stride..(i + 1) * height * stride, first..first + height));
            }
            slab.share_offsets();
            assert!(slab.experts.iter().all(|(_, indices)| *indices == (0..height)));
            storage.record(384 * height * stride, slab.starts.len(), 384 * height, 384);
        }
        assert_eq!(storage.data, 384 * (2 * 1152 * 42 + 5120 * 11));
        assert_eq!(storage.offsets, (2 * 1152 + 5120) * 4);
        assert_eq!(storage.saved, 383 * storage.offsets);
        assert_eq!(storage.tables, 3 * 384 * 2 * 16);
        // A raw fallback still has pointer tables, but owns no offset array.
        let before = (storage.saved, storage.offsets);
        storage.record(2 * 1152 * 160, 0, 0, 2);
        assert_eq!((storage.saved, storage.offsets), before);
        assert_eq!(storage.tables, 3 * 384 * 2 * 16 + 2 * 2 * 16);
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
