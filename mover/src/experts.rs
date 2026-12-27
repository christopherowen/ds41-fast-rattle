//! The packed FP4 weights of just the experts in use. Scales have a longer life and stay outside this pool.
//! A key includes the layer. A pool belongs to one open rank pack, so keys from two files cannot meet.
//!
//! Reads are synchronous. Borrowing the returned matrices keeps the pool from admitting another batch.
//! This says nothing about a copy still in flight on a device.

use crate::check;
use crate::error::{Error, Result};
use crate::model::{EXPERTS, LAYERS};
use crate::pack::ExpertFile;
use mover_disk::rules::{evictions, outside};
use std::collections::HashMap;

/// At most `capacity` resident experts, plus one in transit during a serial read.
/// Parallel reads can stage up to six more experts before admitting any of them.
pub struct ExpertPool {
    file: ExpertFile,
    cache: Cache<[Vec<u8>; 3]>,
}

impl ExpertPool {
    pub fn new(file: ExpertFile, capacity: usize) -> Result<Self> {
        Ok(Self { file, cache: Cache::new(capacity)? })
    }

    pub(crate) fn boot_experts(&self, layer: usize, cap: u32) -> Result<Vec<u32>> {
        self.file.boot_experts(layer, cap)
    }

    pub(crate) fn ranked_boot(&self) -> bool {
        self.file.ranked_boot()
    }

    #[cfg(all(test, feature = "parallel-expert-reads"))]
    pub(crate) fn file_for_test(&self) -> &ExpertFile {
        &self.file
    }

    pub fn len(&self) -> usize {
        self.cache.resident.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cache.resident.is_empty()
    }

    /// Reads one `(layer, expert)` directly from disk without inserting into the host LRU cache.
    /// Used during boot materialization of GPU-resident slabs so unified-memory GB10 does not keep
    /// a duplicate 3.2 GiB copy of already-GPU-resident experts in host RAM.
    pub fn read_uncached(&mut self, layer: usize, expert: usize) -> Result<[Vec<u8>; 3]> {
        check!(layer < LAYERS && expert < EXPERTS, "out-of-range uncached expert ({layer}, {expert})");
        self.file.read(layer, expert)
    }

    /// Reads multiple experts directly from disk in parallel (without inserting into host LRU RAM)
    /// so cold-miss NVMe `O_DIRECT` reads overlap cleanly and boot slab streaming runs at peak NVMe IOPS.
    pub fn read_uncached_many(&mut self, layer: usize, experts: &[u32]) -> Result<Vec<[Vec<u8>; 3]>> {
        check!(layer < LAYERS, "out-of-range uncached layer {layer}");
        for &eid in experts {
            check!((eid as usize) < EXPERTS, "out-of-range uncached expert ({layer}, {eid})");
        }
        self.file.read_many(layer, experts)
    }

    /// Zero-allocation parallel `O_DIRECT` read directly into 3 pre-allocated `64 KiB`-aligned
    /// plane buffers (`planes[p][idx * w_bytes..]`) using persistent per-worker `scratch` buffers.
    /// Used by boot materialization (`new_paged_resident`) to hit full ~6.4 GB/s NVMe bandwidth.
    pub fn read_uncached_many_into_planes(
        &mut self,
        layer: usize,
        experts: &[u32],
        planes: &mut [&mut [u8]; 3],
        scratch: &mut [Vec<u8>],
        direct_dst: bool,
    ) -> Result<()> {
        check!(layer < LAYERS, "out-of-range uncached layer {layer}");
        for &eid in experts {
            check!((eid as usize) < EXPERTS, "out-of-range uncached expert ({layer}, {eid})");
        }
        self.file.read_many_into_planes(layer, experts, planes, scratch, direct_dst)
    }

    /// W1, W3 and W2 for each route, in route order. Repeated routes share the same bytes.
    /// Refuse an invalid or oversized request before any read. On an I/O error, return no batch.
    /// Earlier successful fills stay cached. A failed fill leaves its own victim untouched.
    pub fn load(&mut self, layer: usize, routes: &[u32]) -> Result<Vec<&[Vec<u8>; 3]>> {
        #[cfg(feature = "parallel-expert-reads")]
        if layer < LAYERS && (1..=6).contains(&routes.len()) && routes.len() <= self.cache.capacity as usize
            && routes.is_sorted_by(|a, b| a < b) && routes.iter().all(|&id| (id as usize) < EXPERTS)
        {
            // Cache::load admits misses by ascending expert number, even on a partial failure.
            // Overlap only the reads. A hit is protected and an error stops admission at its own key.
            let base = (layer * EXPERTS) as u32;
            let ids: Vec<_> = routes.iter().copied()
                .filter(|id| !self.cache.resident.contains_key(&(base + *id)))
                .map(|id| id as usize).collect();
            if !ids.is_empty() {
                let batch = self.file.read_parallel(layer, &ids)?;
                let mut staged = ids.into_iter().zip(batch);
                return self.cache.load(layer, routes, |id| {
                    let (expected, value) = staged.next().ok_or_else(|| Error::new("missing checked expert"))?;
                    check!(id == expected, "expert read order changed");
                    value
                });
            }
        }
        self.cache.load(layer, routes, |expert| self.file.read(layer, expert))
    }
}

struct Cache<T> {
    capacity: u32,
    resident: HashMap<u32, T>,
    /// Least recently used first. A batch touches all its keys together, with ties by expert number.
    order: Vec<u32>,
}

impl<T> Cache<T> {
    fn new(capacity: usize) -> Result<Self> {
        check!((1..=LAYERS * EXPERTS).contains(&capacity), "bad expert capacity {capacity}");
        Ok(Self { capacity: capacity as u32, resident: HashMap::with_capacity(capacity), order: Vec::with_capacity(capacity) })
    }

    fn load(&mut self, layer: usize, routes: &[u32], mut read: impl FnMut(usize) -> Result<T>) -> Result<Vec<&T>> {
        check!(layer < LAYERS, "no layer {layer}");
        let base = (layer * EXPERTS) as u32;
        let mut requested = [false; EXPERTS];
        for &expert in routes {
            check!((expert as usize) < EXPERTS, "no expert {expert}");
            requested[expert as usize] = true;
        }
        let active = (0..EXPERTS).filter(|&i| requested[i]).map(|i| base + i as u32).collect::<Vec<_>>();
        let missing = outside(&active, &self.order);
        let others = outside(&self.order, &active);
        let take = evictions(self.capacity, self.order.len() as u32, missing.len() as u32, others.len() as u32)
            .ok_or_else(|| Error(format!("{} distinct experts for {} places", active.len(), self.capacity)))? as usize;
        let free = missing.len() - take;
        for (i, &key) in missing.iter().enumerate() {
            let value = match read((key - base) as usize) {
                Ok(value) => value,
                Err(error) => {
                    self.order.retain(|k| self.resident.contains_key(k));
                    self.order.extend_from_slice(&missing[..i]);
                    return Err(error);
                }
            };
            if i >= free {
                self.resident.remove(&others[i - free]);
            }
            self.resident.insert(key, value);
        }
        self.order.clear();
        self.order.extend_from_slice(&others[take..]);
        self.order.extend_from_slice(&active);
        Ok(routes.iter().map(|&expert| &self.resident[&(base + expert)]).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hit_after_a_miss_is_protected_and_repeats_share_one_read() {
        let mut cache = Cache::new(2).unwrap();
        let mut reads = Vec::new();
        let mut read = |id| {
            reads.push(id);
            Ok(id)
        };
        cache.load(7, &[24, 23], &mut read).unwrap();
        let batch = cache.load(7, &[25, 23, 25], &mut read).unwrap();
        assert_eq!(batch, [&25, &23, &25]);
        assert!(std::ptr::eq(batch[0], batch[2]));
        assert_eq!(reads, [23, 24, 25]);
        for ids in [&[23, 24, 25][..], &[384], &[u32::MAX]] {
            assert!(cache.load(7, ids, |_| panic!("invalid request reached disk")).is_err());
        }
        cache.load(7, &[23, 25], |_| panic!("lost a hit")).unwrap();
    }

    #[test]
    fn a_failed_read_keeps_its_victim_and_the_earlier_fills() {
        let mut cache = Cache::new(2).unwrap();
        cache.load(8, &[0, 1], |id| Ok(80 + id)).unwrap();
        let result = cache.load(7, &[1, 0], |id| if id == 1 { Err(Error::new("short W2")) } else { Ok(70) });
        assert!(result.is_err());
        assert_eq!(cache.load(8, &[1], |_| panic!("lost the victim")).unwrap(), [&81]);
        assert_eq!(cache.load(7, &[0], |_| panic!("lost a checked fill")).unwrap(), [&70]);
        assert_eq!(cache.load(7, &[1], |id| Ok(70 + id)).unwrap(), [&71]);
        assert_eq!(cache.resident.len(), 2);
        assert_eq!(cache.order, [7 * EXPERTS as u32, 7 * EXPERTS as u32 + 1]);
    }
}
