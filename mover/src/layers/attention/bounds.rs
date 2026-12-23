//! What is known of whole pages of keys: a center, and how far the scores of the keys can be from its score. With that
//! a search leaves out pages in which no key can be among the best. `include/ds41_csa2_prefill_prune.cuh` and
//! `include/ds41_csa2_cert_tracker.hpp`.

use super::index::Chosen;
use super::search::Asking;
use crate::device::Device;
use crate::error::Result;
use crate::kernels::On;
use crate::layers::Rows;
use crate::long::TOP;
use crate::long::mixes::of;
use crate::memory::Buffer;
use crate::model::{PAGE, SOURCES};
use crate::slots::{Slots, TABLE};
use ds41_attention::key_scores::KeyPage;
use ds41_attention::top_keys::Query;
use ds41_common::Quad;
use std::ops::Range;

/// So many pages have a page with their centers. `kSuperPagePages`.
const TOGETHER: usize = 64;

/// Room for the longest text in each source.
pub struct Bounds {
    /// `d_csa2_super_c`, `d_csa2_r_lo` and `d_csa2_r_hi`.
    centers: Buffer<u8>,
    low: Buffer<f32>,
    high: Buffer<f32>,
}

/// Of which pages the bounds hold still: for each source, those of one slot. Whoever writes entries has to say so.
/// `CertTracker`.
#[derive(Debug, Default)]
pub struct Certified {
    of: [Option<Certain>; SOURCES.len()],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Certain {
    slot: usize,
    /// How often the slot had started over.
    begun: u64,
    pages: usize,
}

impl Certified {
    /// A slot gets new tokens from this position on. `note_write`.
    pub fn write(&mut self, slot: usize, from: usize) {
        for (certain, layer) in self.of.iter_mut().zip(SOURCES) {
            let tokens = PAGE * if crate::model::halves(layer) { 2 } else { 1 };
            if let Some(certain) = certain.as_mut().filter(|certain| certain.slot == slot) {
                certain.pages = certain.pages.min(from / tokens);
            }
        }
    }

    /// The pages for which bounds have to be made now, if a slot has so many entries. From here on they hold.
    fn next(&mut self, source: usize, slot: usize, begun: u64, entries: usize) -> Range<usize> {
        let whole = entries / PAGE;
        let same = |certain: &Certain| certain.slot == slot && certain.begun == begun;
        let known = self.of[source].filter(same).map_or(0, |certain| certain.pages.min(whole));
        self.of[source] = Some(Certain { slot, begun, pages: whole });
        known..up_to(entries)
    }

    /// The bounds of all sources are gone.
    fn forget(&mut self) {
        self.of = Default::default();
    }
}

/// The pages of so many entries. The kernels want bounds for all that have a common page of centers.
fn up_to(entries: usize) -> usize {
    entries.div_ceil(PAGE).next_multiple_of(TOGETHER)
}

impl Bounds {
    pub fn new(device: &Device) -> Result<Self> {
        let pages = SOURCES.len() * TABLE;
        Ok(Self {
            centers: device.zeros("d_csa2_super_c", pages / TOGETHER * size_of::<KeyPage>())?,
            low: device.zeros("d_csa2_r_lo", pages)?,
            high: device.zeros("d_csa2_r_hi", pages)?,
        })
    }

    /// Makes the bounds that are missing, and searches with them. `eights` says that a block does eight rows. For
    /// fewer rows, ds41-fast makes all bounds anew each time, at the place of the first source.
    /// `launch_prefill_indexer_mxf4_pruned_tracked`.
    pub fn search(
        &mut self, on: On<'_>, asking: &Asking<'_>, slots: &mut Slots, eights: bool, rows: &Rows, to: &mut Chosen<'_>,
    ) -> Result<()> {
        let On { kernels, stream, .. } = on;
        let slot = asking.texts[0].0;
        let begun = slots.begun(slot);
        let (at, new) = if eights {
            (asking.source * TABLE, slots.certified.next(asking.source, slot, begun, asking.entries))
        } else {
            slots.certified.forget();
            (0, 0..up_to(asking.entries))
        };
        let (pages, centers) = (at..at + TABLE, of(&(at / TOGETHER..(at + TABLE) / TOGETHER), size_of::<KeyPage>()));
        if !new.is_empty() {
            let program = &kernels.attention.bound_pages;
            program.bound_pages(
                stream,
                &*kernels.one(new.len(), 128, |shape| program.prepare_bound_pages(shape))?,
                &*stream.read(&slots.tables, ..)?,
                &*stream.read(&slots.keys, ..)?.of::<KeyPage>()?,
                &mut *stream.write(&mut self.centers, centers.clone())?.of::<KeyPage>()?,
                &mut *stream.write(&mut self.low, pages.clone())?,
                &mut *stream.write(&mut self.high, pages.clone())?,
                slot as u32,
                asking.source as u32,
                TABLE as u32,
                asking.entries.div_ceil(PAGE) as u32,
                asking.entries as u32,
                new.start as u32,
            )?;
        }
        let (m, rows_to) = (asking.count(), to.at..to.at + asking.count());
        macro_rules! launch {
            ($name:ident, $prepare:ident, $rows:literal, $threads:literal, $bytes:literal) => {{
                let program = &kernels.attention.$name;
                program.$name(
                    stream,
                    &*kernels.one_sharing(m.div_ceil($rows), $threads, $bytes, |shape| program.$prepare(shape))?,
                    &*stream.read(&rows.shared, asking.queries.coded.clone())?.of::<Query>()?,
                    &*stream.read(&rows.shared, asking.queries.counts.clone())?.of()?,
                    &*asking.slots(stream, 0..m)?,
                    &*asking.positions(stream, 0..m)?,
                    &*stream.read(&slots.tables, ..)?,
                    &*stream.read(&slots.keys, ..)?.of::<KeyPage>()?,
                    &*stream.read(&self.centers, centers)?.of::<KeyPage>()?,
                    &*stream.read(&self.low, pages.clone())?.of::<Quad>()?,
                    &*stream.read(&self.high, pages)?.of::<Quad>()?,
                    &mut *stream.write(to.tops, of(&rows_to, TOP))?,
                    &mut *stream.write(to.counts, rows_to)?.of()?,
                    asking.source as u32,
                    asking.ratio() as u32,
                    TABLE as u32,
                )?
            }};
        }
        match eights {
            true => launch!(search_pairs_bounded, prepare_search_pairs_bounded, 8, 512, 95824),
            false => launch!(search_4_bounded, prepare_search_4_bounded, 4, 256, 45264),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_hold_until_a_page_is_written() {
        let mut known = Certified::default();
        assert_eq!(known.next(3, 5, 1, 16400), 0..320);
        // The last page wasn't full.
        assert_eq!(known.next(3, 5, 1, 20000), 256..320);
        assert_eq!(known.next(3, 5, 1, 20480), 312..320);
        // Some tokens are taken back, and others come in their place.
        known.write(4, 64);
        known.write(5, 19000);
        assert_eq!(known.next(3, 5, 1, 20000), 296..320);
        // An entry of the lower sources stands for two tokens.
        assert_eq!(known.next(0, 5, 1, 16384), 0..256);
        known.write(5, 30000);
        assert_eq!(known.next(0, 5, 1, 20000), 234..320);
        // The slot has another text, and then there is another slot.
        assert_eq!(known.next(0, 5, 2, 20000), 0..320);
        assert_eq!(known.next(0, 6, 2, 20000), 0..320);
        known.forget();
        assert_eq!(known.next(0, 6, 2, 20000), 0..320);
    }
}
