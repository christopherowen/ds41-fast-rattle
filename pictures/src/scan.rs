//! The bits of a JPEG's scan, and the blocks of coefficients in them.

use crate::bytes::Bytes;
use crate::huffman::{Code, FAST_BITS, LONGER};

/// No marker. `STBI__MARKER_none`.
pub const NONE: u8 = 0xff;

/// Where a coefficient stands in its block. The places after the 64th are for runs that go too far.
#[rustfmt::skip]
pub const PLACE: [u8; 64 + 15] = [
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
];

pub type Block = [i16; 64];

/// The file, and the bits of a scan that have been read ahead.
pub struct Bits<'a> {
    pub bytes: Bytes<'a>,
    /// The next bits, from the highest one down, and zeros after them.
    pub ahead: u32,
    pub count: u32,
    /// The last byte FF in the data was followed by exactly one 00.
    pub stuffed: bool,
    /// The marker that ended the data.
    pub marker: u8,
    pub ended: bool,
}

impl<'a> Bits<'a> {
    pub fn new(bytes: Bytes<'a>) -> Bits<'a> {
        Bits { bytes, ahead: 0, count: 0, stuffed: false, marker: NONE, ended: false }
    }

    pub fn reset(&mut self) {
        (self.ahead, self.count, self.stuffed, self.marker, self.ended) = (0, 0, false, NONE, false);
    }

    /// `stbi__grow_buffer_unsafe`: reads ahead until there are more than 24 bits, or no more. There are at most 24.
    pub fn grow(&mut self) {
        while self.count <= 24 {
            if self.ended || self.bytes.is_over() {
                return;
            }
            let byte = self.bytes.byte();
            if byte == 0xff {
                let mut next = self.bytes.byte();
                let stuffed = next == 0;
                while next == 0xff {
                    next = self.bytes.byte();
                }
                if next != 0 {
                    self.marker = next;
                    self.ended = true;
                    return;
                }
                self.stuffed = stuffed;
            }
            self.ahead |= (byte as u32) << (24 - self.count);
            self.count += 8;
        }
    }

    fn drop_bits(&mut self, count: u32) {
        self.ahead <<= count;
        self.count -= count;
    }

    /// The next nine bits.
    fn fast(&self) -> usize {
        (self.ahead >> (32 - FAST_BITS)) as usize
    }

    /// `stbi__jpeg_huff_decode`: the next symbol.
    fn symbol(&mut self, code: &Code) -> Option<u8> {
        if self.count < 16 {
            self.grow();
        }
        let at = code.fast[self.fast()];
        if at != LONGER {
            let size = code.size[at as usize] as u32;
            if size > self.count {
                return None;
            }
            self.drop_bits(size);
            return Some(code.value[at as usize]);
        }
        let next = self.ahead >> 16;
        let length = (FAST_BITS + 1..=16).find(|&length| next < code.end[length as usize])?;
        if length > self.count {
            return None;
        }
        let at = (next >> (16 - length)) as i32 + code.delta[length as usize];
        let at = usize::try_from(at).ok().filter(|&at| at < 256)?;
        // The original ends the whole server here, by an `assert`. Only a 256th code of at most nine bits gets here.
        let size = code.size[at] as u32;
        if size == 0 || self.ahead >> (32 - size) != code.code[at] as u32 {
            return None;
        }
        self.drop_bits(length);
        Some(code.value[at])
    }

    /// `stbi__jpeg_get_bits`: so many bits, 1 to 16. The original goes on without them, and refuses the image later.
    fn bits(&mut self, count: u32) -> Option<u32> {
        if self.count < count {
            self.grow();
        }
        if self.count < count {
            return None;
        }
        let found = self.ahead >> (32 - count);
        self.drop_bits(count);
        Some(found)
    }

    fn bit(&mut self) -> Option<bool> {
        Some(self.bits(1)? != 0)
    }

    /// `stbi__extend_receive`: a number that takes so many bits. If the first one is 0, it is negative.
    fn number(&mut self, count: u32) -> Option<i32> {
        if count == 0 {
            return Some(0);
        }
        let found = self.bits(count)? as i32;
        Some(if found < 1 << (count - 1) { found + 1 - (1 << count) } else { found })
    }

    /// The difference to the block before it in the lowest coefficient.
    fn difference(&mut self, code: &Code) -> Option<i32> {
        if self.count < 16 {
            self.grow();
        }
        let size = self.symbol(code)?;
        if size > 15 { None } else { self.number(size as u32) }
    }

    /// The next coefficient if its code is short: how many zeros are before it, and its value.
    fn small(&mut self, code: &Code) -> Option<Option<(usize, i32)>> {
        if self.count < 16 {
            self.grow();
        }
        let found = code.small[self.fast()] as i32;
        if found == 0 {
            return Some(None);
        }
        let size = found as u32 & 15;
        if size > self.count {
            return None;
        }
        self.drop_bits(size);
        Some(Some((found as usize >> 4 & 15, found >> 8)))
    }
}

/// `dc * by` as a coefficient, if it is one. `stbi__mul2shorts_valid`.
fn lowest(dc: i32, by: i32) -> Option<i16> {
    i16::try_from(dc as i64 * by as i64).ok()
}

/// `stbi__jpeg_decode_block`: a whole block, times the numbers of its table. The block has to be zero.
pub fn whole(
    bits: &mut Bits,
    block: &mut Block,
    low: &Code,
    high: &Code,
    before: &mut i32,
    table: &[u16; 64],
) -> Option<()> {
    *before += bits.difference(low)?;
    block[0] = lowest(*before, table[0] as i32)?;
    let mut at = 1;
    while at < 64 {
        let value = if let Some((zeros, value)) = bits.small(high)? {
            at += zeros;
            value
        } else {
            let symbol = bits.symbol(high)?;
            let (zeros, size) = (symbol as usize >> 4, symbol as u32 & 15);
            if size == 0 {
                if zeros == 0 {
                    return Some(());
                }
                if zeros != 15 || at + 16 > 64 {
                    return None;
                }
                at += 16;
                continue;
            }
            at += zeros;
            if at > 63 {
                return None;
            }
            bits.number(size)?
        };
        if at > 63 {
            return None;
        }
        let place = PLACE[at] as usize;
        block[place] = (value * table[place] as i32) as i16;
        at += 1;
    }
    Some(())
}

/// What a scan of a progressive JPEG gives of each block.
#[derive(Clone, Copy, Default)]
pub struct Part {
    /// The first and the last coefficient.
    pub start: usize,
    pub end: usize,
    /// The bit that the scan before gave, or 0 if this is the first one, and the bit that this one gives.
    pub high: u32,
    pub low: u32,
    /// How many of the next blocks have nothing in this scan. `eob_run`.
    pub empty: u32,
}

/// `stbi__jpeg_decode_block_prog_dc`: the lowest coefficient, or another bit of it.
pub fn lowest_part(bits: &mut Bits, block: &mut Block, part: &Part, code: &Code, before: &mut i32) -> Option<()> {
    if part.high == 0 {
        *before += bits.difference(code)?;
        block[0] = lowest(*before, 1 << part.low)?;
    } else if bits.bit()? {
        block[0] = block[0].wrapping_add(1 << part.low);
    }
    Some(())
}

/// `stbi__jpeg_decode_block_prog_ac`: some of the other coefficients, or another bit of them.
pub fn higher_part(bits: &mut Bits, block: &mut Block, part: &mut Part, code: &Code) -> Option<()> {
    if part.high == 0 { first_bits(bits, block, part, code) } else { another_bit(bits, block, part, code) }
}

fn first_bits(bits: &mut Bits, block: &mut Block, part: &mut Part, code: &Code) -> Option<()> {
    if part.empty != 0 {
        part.empty -= 1;
        return Some(());
    }
    let mut at = part.start;
    while at <= part.end {
        let value = if let Some((zeros, value)) = bits.small(code)? {
            at += zeros;
            value
        } else {
            let symbol = bits.symbol(code)?;
            let (zeros, size) = (symbol as usize >> 4, symbol as u32 & 15);
            if size == 0 {
                if zeros < 15 {
                    part.empty = empty_blocks(bits, zeros as u32)?;
                    return Some(());
                }
                at += 16;
                continue;
            }
            at += zeros;
            if at > part.end {
                return None;
            }
            bits.number(size)?
        };
        if at > part.end {
            return None;
        }
        block[PLACE[at] as usize] = (value * (1 << part.low)) as i16;
        at += 1;
    }
    Some(())
}

/// How many blocks after this one have nothing.
fn empty_blocks(bits: &mut Bits, size: u32) -> Option<u32> {
    let more = if size == 0 { 0 } else { bits.bits(size)? };
    Some((1 << size) + more - 1)
}

/// Another bit of a coefficient that isn't 0.
fn refine(bits: &mut Bits, value: &mut i16, bit: i16) -> Option<()> {
    if bits.bit()? && *value & bit == 0 {
        *value = if *value > 0 { value.wrapping_add(bit) } else { value.wrapping_sub(bit) };
    }
    Some(())
}

fn another_bit(bits: &mut Bits, block: &mut Block, part: &mut Part, code: &Code) -> Option<()> {
    let bit = 1i16 << part.low;
    if part.empty != 0 {
        part.empty -= 1;
        for &place in &PLACE[part.start..=part.end] {
            let value = &mut block[place as usize];
            if *value != 0 {
                refine(bits, value, bit)?;
            }
        }
        return Some(());
    }
    let mut at = part.start;
    while at <= part.end {
        let symbol = bits.symbol(code)?;
        let (mut zeros, size) = (symbol as usize >> 4, symbol & 15);
        let new = match size {
            0 if zeros < 15 => {
                part.empty = empty_blocks(bits, zeros as u32)?;
                // More than there are, so the rest of the block only gets its next bits.
                zeros = 64;
                0
            }
            // 15 zeros, and then this one is a zero too.
            0 => 0,
            1 => if bits.bit()? { bit } else { -bit },
            _ => return None,
        };
        while at <= part.end {
            let value = &mut block[PLACE[at] as usize];
            at += 1;
            if *value != 0 {
                refine(bits, value, bit)?;
            } else if zeros == 0 {
                *value = new;
                break;
            } else {
                zeros -= 1;
            }
        }
    }
    Some(())
}
