//! Reads a PNG, of every kind of color and every depth.

use crate::budget::Budget;
use crate::bytes::Bytes;
use crate::decode::{Reason, Size};
use crate::inflate::inflate;

/// What the first eight bytes are.
pub const SIGNATURE: [u8; 8] = *b"\x89PNG\r\n\x1a\n";

/// `stbi__png`, and what the header says.
#[derive(Default)]
struct Png {
    size: Size,
    depth: u32,
    color: u8,
    interlaced: bool,
    /// The samples of a pixel: an index, gray, or three colors, and maybe how opaque it is.
    samples: usize,
    /// Apple's own kind. Its data don't have a header.
    is_bare: bool,
    /// One color of the image is transparent. That changes nothing here but the memory.
    is_keyed: bool,
    palette: Vec<[u8; 3]>,
    /// How many colors the last palette had.
    colors: usize,
    data: Vec<u8>,
    /// How many bytes the original has memory for.
    room: u64,
}

/// The pixels of a PNG, if it has the expected size.
pub fn read(raw: &[u8], expected: Size, budget: &mut Budget) -> Result<Vec<u8>, Reason> {
    let mut bytes = Bytes::new(raw);
    bytes.skip(SIGNATURE.len());
    let mut png = Png { palette: vec![[0; 3]; 256], ..Png::default() };
    // What is wrong before the pixels begin is in the header. `ds41_img_info` reads only that.
    let mut is_checked = false;
    loop {
        let reason = if is_checked { Reason::Damaged } else { Reason::Header };
        let (length, kind) = (bytes.four() as usize, bytes.four().to_be_bytes());
        if &kind != b"CgBI" && (&kind == b"IHDR") != (png.samples == 0) {
            return Err(reason);
        }
        if !png.can_have(&kind, length) {
            return Err(reason);
        }
        if matches!(&kind, b"tRNS" | b"IDAT" | b"IEND") && !is_checked {
            png.size.check(expected)?;
            is_checked = true;
        }
        let reason = if is_checked { Reason::Damaged } else { Reason::Header };
        match &kind {
            b"CgBI" => {
                png.is_bare = true;
                bytes.skip(length);
            }
            b"IHDR" => png.header(&mut bytes).ok_or(reason)?,
            b"PLTE" => {
                png.colors = length / 3;
                png.palette[..length / 3].fill_with(|| [bytes.byte(), bytes.byte(), bytes.byte()]);
            }
            b"tRNS" => {
                png.transparency(length).ok_or(reason)?;
                bytes.skip(length);
            }
            b"IDAT" => png.data(&mut bytes, length, budget).ok_or(reason)?,
            b"IEND" => return png.image(budget).ok_or(reason),
            _ => bytes.skip(length),
        }
        // The checksum.
        bytes.skip(4);
    }
}

impl Png {
    fn is_indexed(&self) -> bool {
        self.color == 3
    }

    /// Whether a chunk of this kind may stand here, as far as `ds41_img_info` looks at that.
    fn can_have(&self, kind: &[u8; 4], length: usize) -> bool {
        match kind {
            b"IHDR" => length == 13,
            b"PLTE" => length <= 768 && length % 3 == 0,
            b"tRNS" => self.is_indexed() || self.samples % 2 == 1 && length == self.samples * 2,
            b"IDAT" => !self.is_indexed() || self.colors > 0,
            b"CgBI" | b"IEND" => true,
            // Others may be skipped if the first letter of their name is a small one.
            _ => kind[0] & 32 != 0,
        }
    }

    fn header(&mut self, bytes: &mut Bytes) -> Option<()> {
        let (width, height) = (bytes.four(), bytes.four());
        let [depth, color, packing, filter, interlace] = std::array::from_fn(|_| bytes.byte());
        let is_known = matches!(depth, 1 | 2 | 4 | 8 | 16) && matches!(color, 0 | 2 | 3 | 4 | 6);
        if !is_known || color == 3 && depth == 16 || packing != 0 || filter != 0 || interlace > 1 {
            return None;
        }
        if width == 0 || height == 0 || width > 1 << 24 || height > 1 << 24 {
            return None;
        }
        let colors = if color == 2 || color == 6 { 3 } else { 1 };
        let samples = colors + (color as usize >> 2);
        let taken = if color == 3 { 4 } else { samples as u32 };
        if (1 << 30) / width / taken < height {
            return None;
        }
        self.size = Size { width, height };
        (self.depth, self.color, self.interlaced, self.samples) = (depth as u32, color, interlace == 1, samples);
        Some(())
    }

    /// Says which colors are transparent. The pixels don't change by that.
    fn transparency(&mut self, length: usize) -> Option<()> {
        // `z->idata` is there once there was a byte of data.
        if self.room > 0 {
            return None;
        }
        if self.is_indexed() {
            return if self.colors == 0 || length > self.colors { None } else { Some(()) };
        }
        self.is_keyed = true;
        Some(())
    }

    fn data(&mut self, bytes: &mut Bytes, length: usize, budget: &mut Budget) -> Option<()> {
        let found = bytes.take(length)?;
        let need = (self.data.len() + length) as u64;
        if need > self.room {
            let mut room = if self.room == 0 { need.max(4096) } else { self.room };
            while need > room {
                room *= 2;
            }
            if !budget.take(room - self.room) {
                return None;
            }
            self.room = room;
        }
        self.data.extend_from_slice(found);
        Some(())
    }

    /// What `stbi__parse_png_file` does at the end of the file, and the rest of the original up to `stbi_load`.
    fn image(mut self, budget: &mut Budget) -> Option<Vec<u8>> {
        if self.room == 0 {
            return None;
        }
        let (width, height) = (self.size.width as usize, self.size.height as usize);
        let guess = (width * self.depth as usize).div_ceil(8) * height * self.samples + height;
        let raw = inflate(&std::mem::take(&mut self.data), guess, !self.is_bare, budget)?;
        let pixels = (width * height) as u64;
        let bytes = if self.depth == 16 { 2 } else { 1 };
        let stored = (self.samples + self.is_keyed as usize) as u64 * bytes;
        let mut rgb = vec![0; width * height * 3];
        let mut rest = &raw[..];
        if self.interlaced {
            if !budget.take(pixels * stored) {
                return None;
            }
            for pass in PASSES {
                rest = self.pass(rest, pass, stored, &mut rgb, budget)?;
            }
        } else {
            self.pass(rest, Pass { left: 0, top: 0, across: 1, down: 1 }, stored, &mut rgb, budget)?;
        }
        // The colors of an index, and the pixels without the opacity, each in memory of their own.
        let is_changed = !self.is_indexed() && self.samples + self.is_keyed as usize != 3;
        if (self.is_indexed() || is_changed) && !budget.take(pixels * 3 * bytes) {
            return None;
        }
        if bytes == 2 && !budget.take(pixels * 3) {
            return None;
        }
        Some(rgb)
    }

    /// `stbi__create_png_image_raw`: puts the pixels of one pass into `rgb`, and gives the data after them.
    fn pass<'a>(
        &self,
        raw: &'a [u8],
        pass: Pass,
        stored: u64,
        rgb: &mut [u8],
        budget: &mut Budget,
    ) -> Option<&'a [u8]> {
        let whole = self.size.width as usize;
        let width = (whole + pass.across - 1 - pass.left) / pass.across;
        let height = (self.size.height as usize + pass.down - 1 - pass.top) / pass.down;
        if width == 0 || height == 0 {
            return Some(raw);
        }
        if !budget.take((width * height) as u64 * stored) {
            return None;
        }
        let row_bytes = (width * self.samples * self.depth as usize).div_ceil(8);
        let (mine, after) = raw.split_at_checked((row_bytes + 1) * height)?;
        if !budget.take(row_bytes as u64 * 2) {
            return None;
        }
        let back = (self.samples * self.depth as usize).div_ceil(8);
        // Pixels of few bits have one byte before them, whatever they have of samples.
        let back = if self.depth < 8 { 1 } else { back };
        let (mut row, mut above) = (vec![0; row_bytes], vec![0; row_bytes]);
        for (y, from) in mine.chunks_exact(row_bytes + 1).enumerate() {
            std::mem::swap(&mut row, &mut above);
            unfilter(from[0], &from[1..], &mut row, &above, back)?;
            let to = &mut rgb[(y * pass.down + pass.top) * whole * 3..][..whole * 3];
            self.colors(&row, to[pass.left * 3..].chunks_mut(3 * pass.across));
        }
        Some(after)
    }

    /// The colors of a row. The first three bytes of each part of `to` are a pixel.
    fn colors<'a>(&self, row: &[u8], to: impl Iterator<Item = &'a mut [u8]>) {
        match (self.depth, self.samples) {
            (8, 1 | 2) if !self.is_indexed() => {
                to.zip(row.chunks_exact(self.samples)).for_each(|(to, from)| to[..3].fill(from[0]));
            }
            (8, 3 | 4) => {
                to.zip(row.chunks_exact(self.samples)).for_each(|(to, from)| to[..3].copy_from_slice(&from[..3]));
            }
            _ => {
                let depth = self.depth as usize;
                // Gray of few bits is spread over all of 0 to 255.
                let scale = if self.color == 0 && depth < 8 { 255 / ((1 << depth) - 1) } else { 1 };
                let sample = |at: usize| match depth {
                    // Only the high byte counts.
                    16 => row[at * 2],
                    8 => row[at],
                    _ => (row[at * depth / 8] >> (8 - depth - at * depth % 8) & ((1 << depth) - 1)) * scale,
                };
                for (x, to) in to.enumerate() {
                    let at = x * self.samples;
                    let color = if self.is_indexed() {
                        self.palette[sample(at) as usize]
                    } else if self.samples < 3 {
                        [sample(at); 3]
                    } else {
                        [sample(at), sample(at + 1), sample(at + 2)]
                    };
                    to[..3].copy_from_slice(&color);
                }
            }
        }
    }
}

/// Which pixels a pass has: the first one, and how far it is to the next.
#[derive(Clone, Copy)]
struct Pass {
    left: usize,
    top: usize,
    across: usize,
    down: usize,
}

const PASSES: [Pass; 7] = [
    Pass { left: 0, top: 0, across: 8, down: 8 },
    Pass { left: 4, top: 0, across: 8, down: 8 },
    Pass { left: 0, top: 4, across: 4, down: 8 },
    Pass { left: 2, top: 0, across: 4, down: 4 },
    Pass { left: 0, top: 2, across: 2, down: 4 },
    Pass { left: 1, top: 0, across: 2, down: 2 },
    Pass { left: 0, top: 1, across: 1, down: 2 },
];

/// Undoes the filter of a row. `back` is how far the byte before it is, and `above` is zero for the first row.
fn unfilter(filter: u8, from: &[u8], row: &mut [u8], above: &[u8], back: usize) -> Option<()> {
    let count = row.len();
    row.copy_from_slice(from);
    let first = back.min(count);
    match filter {
        0 => {}
        1 => (first..count).for_each(|at| row[at] = row[at].wrapping_add(row[at - back])),
        2 => row.iter_mut().zip(above).for_each(|(to, &above)| *to = to.wrapping_add(above)),
        3 => {
            (0..first).for_each(|at| row[at] = row[at].wrapping_add(above[at] / 2));
            for at in first..count {
                let sum = above[at] as u32 + row[at - back] as u32;
                row[at] = row[at].wrapping_add((sum / 2) as u8);
            }
        }
        4 => {
            (0..first).for_each(|at| row[at] = row[at].wrapping_add(above[at]));
            for at in first..count {
                row[at] = row[at].wrapping_add(nearest(row[at - back], above[at], above[at - back]));
            }
        }
        _ => return None,
    }
    Some(())
}

/// `stbi__paeth`
fn nearest(left: u8, above: u8, corner: u8) -> u8 {
    let (low, high) = (left.min(above), left.max(above));
    let limit = corner as i32 * 3 - (left as i32 + above as i32);
    if limit <= low as i32 {
        high
    } else if high as i32 <= limit {
        low
    } else {
        corner
    }
}
