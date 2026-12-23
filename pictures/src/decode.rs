//! From the bytes of a PNG or a JPEG to its pixels. `decode_png_or_jpeg_rgb`.

use crate::budget::Budget;
use crate::{jpeg, png};

/// `MAX_RAW_IMAGE_BYTES`
pub const MOST_BYTES: usize = 18 << 20;
/// `MAX_IMAGE_DIM`
pub const LONGEST: u32 = 16384;
/// `MAX_IMAGE_PIXELS`
pub const MOST_PIXELS: u64 = 32_000_000;
/// `DECODE_MEM_BUDGET`
pub const MOST_MEMORY: u64 = 192 << 20;

/// Why there are no pixels. The numbers go through the pipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// There are no bytes.
    Empty = 1,
    TooLong = 2,
    /// Neither a PNG nor a JPEG.
    Unknown = 3,
    /// What comes before the pixels is wrong.
    Header = 4,
    /// Too wide, too high, or too many pixels.
    TooLarge = 5,
    /// It has another size than the request says.
    OtherSize = 6,
    /// The pixels are damaged, or too much memory would be needed.
    Damaged = 7,
    /// The request doesn't fit any image.
    Request = 8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Size {
    pub width: u32,
    pub height: u32,
}

impl Size {
    pub fn pixels(self) -> u64 {
        self.width as u64 * self.height as u64
    }

    /// Whether an image may be so large, and is as large as expected.
    pub fn check(self, expected: Size) -> Result<(), Reason> {
        if self.width > LONGEST || self.height > LONGEST || self.pixels() > MOST_PIXELS {
            return Err(Reason::TooLarge);
        }
        if self == expected { Ok(()) } else { Err(Reason::OtherSize) }
    }
}

/// The pixels, from left to right and from the top down, with a byte for each of red, green and blue.
pub fn decode(raw: &[u8], expected: Size) -> Result<Vec<u8>, Reason> {
    if raw.is_empty() {
        return Err(Reason::Empty);
    }
    if raw.len() > MOST_BYTES {
        return Err(Reason::TooLong);
    }
    let mut budget = Budget::new(MOST_MEMORY);
    if raw.starts_with(&png::SIGNATURE) {
        png::read(raw, expected, &mut budget)
    } else if raw.starts_with(&[0xff, 0xd8, 0xff]) {
        jpeg::read(raw, expected, &mut budget)
    } else {
        Err(Reason::Unknown)
    }
}
