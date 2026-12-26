//! Which tokens may come next, for answers that are held to a schema: a bit for each token, in each row that has such an
//! answer. `stage_and_upload_grammar_masks` of `include/ds41_tp4_runtime.hpp`. `Head::choose_among` reads them.

use crate::check;
use crate::device::{Device, Stream};
use crate::error::Result;
use crate::memory::{Buffer, Pinned};
use crate::orders::MASK;
use crate::pass::FEW;

pub struct Masks {
    /// The masks, each at its row's place, and which rows have one. `d_grammar_masks_` and `d_grammar_row_active_`. What
    /// they have from the end on is from an earlier order.
    pub allowed: Buffer<u32>,
    pub limited: Buffer<u8>,
    allowed_here: Pinned<u32>,
    limited_here: Pinned<u8>,
    /// After the last row that has one, until the next order.
    end: Option<usize>,
}

/// The next choice has masks, and all of them are for its first so many rows.
#[derive(Clone, Copy)]
pub struct Masked {
    pub end: usize,
}

impl Masked {
    /// `count` rows get a token.
    pub fn check(self, count: usize) -> Result<()> {
        check!(self.end <= count, "a mask for row {}, and only {count} rows get a token", self.end - 1);
        Ok(())
    }
}

impl Masks {
    pub fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            allowed: device.zeros("d_grammar_masks", FEW * MASK)?,
            limited: device.zeros("d_grammar_row_active", FEW)?,
            allowed_here: device.pinned("h_grammar_masks", FEW * MASK)?,
            limited_here: device.pinned("h_grammar_row_active", FEW)?,
            end: None,
        })
    }

    /// `Order::Mask`.
    pub fn put(&mut self, stream: &Stream, rows: &[u32], words: &[u32]) -> Result<()> {
        let end = rows.last().map_or(0, |&row| row as usize + 1);
        self.end = Some(end).filter(|&end| end > 0);
        if end > FEW {
            // No choice has so many rows, so the next one is refused.
            return Ok(());
        }
        let mut allowed = self.allowed_here.rewrite(stream, ..end * MASK)?;
        let mut limited = self.limited_here.rewrite(stream, ..end)?;
        limited.fill(0);
        for (&row, mask) in rows.iter().zip(words.chunks_exact(MASK)) {
            allowed[row as usize * MASK..][..MASK].copy_from_slice(mask);
            limited[row as usize] = 1;
        }
        drop((allowed, limited));
        for together in rows.chunk_by(|row, next| row + 1 == *next) {
            let of = together[0] as usize * MASK..(together[0] as usize + together.len()) * MASK;
            stream.put(&mut self.allowed, of.start, &self.allowed_here, of)?;
        }
        stream.put(&mut self.limited, 0, &self.limited_here, ..end)
    }

    /// Those that the last order brought. They are for one choice only.
    pub fn take(&mut self) -> Option<Masked> {
        self.end.take().map(|end| Masked { end })
    }
}
