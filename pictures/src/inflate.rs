//! What a zlib stream unpacks to. A port of the decoder in `stb_image.h`, with what it lets pass: the checksum at the
//! end isn't looked at.

use crate::budget::Budget;

/// `STBI__ZFAST_BITS`
const FAST_BITS: u32 = 9;
/// `STBI__ZNSYMS`
const SYMBOLS: usize = 288;

/// `stbi__zhuffman`: a code whose bits come lowest first.
struct Code {
    /// By the next nine bits: the length of the code times 512, and its symbol. 0 if it is longer.
    fast: [u16; 1 << FAST_BITS],
    first_code: [u16; 16],
    /// By length, one more than the last code, moved up to 16 bits.
    end: [u32; 17],
    first_symbol: [u16; 16],
    length: [u8; SYMBOLS],
    symbol: [u16; SYMBOLS],
}

impl Code {
    fn empty() -> Code {
        Code {
            fast: [0; 1 << FAST_BITS],
            first_code: [0; 16],
            end: [0; 17],
            first_symbol: [0; 16],
            length: [0; SYMBOLS],
            symbol: [0; SYMBOLS],
        }
    }

    /// `stbi__zbuild_huffman`. The lengths are below 16, and there are at most 288.
    fn set(&mut self, lengths: &[u8]) -> Option<()> {
        self.fast.fill(0);
        let mut counts = [0u32; 16];
        for &length in lengths {
            counts[length as usize & 15] += 1;
        }
        counts[0] = 0;
        if (1..16).any(|length| counts[length] > 1 << length) {
            return None;
        }
        let mut next = [0u32; 16];
        let (mut code, mut before) = (0u32, 0u32);
        for length in 1..16 {
            next[length] = code;
            self.first_code[length] = code as u16;
            self.first_symbol[length] = before as u16;
            code += counts[length];
            if counts[length] != 0 && code > 1 << length {
                return None;
            }
            self.end[length] = code << (16 - length);
            code <<= 1;
            before += counts[length];
        }
        self.end[16] = 0x10000;
        for (symbol, &length) in lengths.iter().enumerate() {
            let size = length as usize & 15;
            if size == 0 {
                continue;
            }
            let place = (next[size] - self.first_code[size] as u32) as usize + self.first_symbol[size] as usize;
            *self.length.get_mut(place)? = length;
            self.symbol[place] = symbol as u16;
            if size <= FAST_BITS as usize {
                let mut at = (next[size] as u16).reverse_bits() as usize >> (16 - size);
                while at < 1 << FAST_BITS {
                    self.fast[at] = (size as u16) << 9 | symbol as u16;
                    at += 1 << size;
                }
            }
            next[size] += 1;
        }
        Some(())
    }
}

/// The packed data. Their bits come lowest first.
struct Bits<'a> {
    from: &'a [u8],
    at: usize,
    ahead: u32,
    /// How many bits are left in `ahead`.
    count: u32,
    /// 16 zeros have been added after the end, so that the last code can be looked up. They may not be used.
    past_end: bool,
}

/// `stbi__zbuf`
struct Stream<'a> {
    bits: Bits<'a>,
    out: Vec<u8>,
    /// How many bytes `out` may have before it needs more memory.
    room: usize,
    lengths: Code,
    distances: Code,
    /// These are the codes of deflate itself. The original makes them anew for each block, and a file of many empty
    /// blocks keeps it busy for long.
    is_fixed: bool,
}

/// Unpacks a stream. `guess` is how much memory it takes at first, and `header` is whether the two bytes that zlib puts
/// before the data are there. `stbi_zlib_decode_malloc_guesssize_headerflag`.
pub fn inflate(from: &[u8], guess: usize, header: bool, budget: &mut Budget) -> Option<Vec<u8>> {
    if !budget.take(guess as u64) {
        return None;
    }
    let mut out = Vec::new();
    out.reserve_exact(guess);
    let (lengths, distances) = (Code::empty(), Code::empty());
    let bits = Bits { from, at: 0, ahead: 0, count: 0, past_end: false };
    let mut stream = Stream { bits, out, room: guess, lengths, distances, is_fixed: false };
    if header {
        stream.bits.header()?;
    }
    loop {
        let last = stream.bits.take(1);
        match stream.bits.take(2) {
            0 => stream.stored(budget)?,
            1 => {
                if !stream.is_fixed {
                    stream.fixed()?;
                }
                stream.is_fixed = true;
                stream.coded(budget)?;
            }
            2 => {
                stream.is_fixed = false;
                stream.codes()?;
                stream.coded(budget)?;
            }
            _ => return None,
        }
        if last == 1 {
            return Some(stream.out);
        }
    }
}

const LENGTH_BASE: [u16; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LENGTH_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u8; 30] =
    [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

impl Bits<'_> {
    fn is_over(&self) -> bool {
        self.at >= self.from.len()
    }

    fn byte(&mut self) -> u8 {
        let byte = self.from.get(self.at).copied();
        self.at += byte.is_some() as usize;
        byte.unwrap_or(0)
    }

    /// `stbi__fill_bits`
    fn fill(&mut self) {
        while self.count <= 24 {
            if self.ahead as u64 >= 1 << self.count {
                self.at = self.from.len();
                return;
            }
            self.ahead |= (self.byte() as u32) << self.count;
            self.count += 8;
        }
    }

    /// `stbi__zreceive`: the next bits, at most 13.
    fn take(&mut self, count: u32) -> u32 {
        if self.count < count {
            self.fill();
        }
        let found = self.ahead & ((1 << count) - 1);
        self.drop_bits(count);
        found
    }

    fn drop_bits(&mut self, count: u32) {
        self.ahead >>= count;
        self.count = self.count.saturating_sub(count);
    }

    /// `stbi__zhuffman_decode`: the next symbol of a code.
    fn symbol(&mut self, code: &Code) -> Option<u32> {
        if self.count < 16 {
            if !self.is_over() {
                self.fill();
            } else if !self.past_end {
                self.past_end = true;
                self.count += 16;
            } else {
                return None;
            }
        }
        let found = code.fast[self.ahead as usize & ((1 << FAST_BITS) - 1)];
        if found != 0 {
            self.drop_bits(found as u32 >> 9);
            return Some(found as u32 & 511);
        }
        let next = (self.ahead as u16).reverse_bits() as u32;
        let length = (FAST_BITS as usize + 1..16).find(|&length| next < code.end[length])?;
        let place = (next >> (16 - length)) as i32 - code.first_code[length] as i32 + code.first_symbol[length] as i32;
        let place = usize::try_from(place).ok().filter(|&place| place < SYMBOLS)?;
        if code.length[place] as usize != length {
            return None;
        }
        let symbol = code.symbol[place] as u32;
        self.drop_bits(length as u32);
        Some(symbol)
    }

    /// `stbi__parse_zlib_header`
    fn header(&mut self) -> Option<()> {
        let (first, second) = (self.byte(), self.byte());
        let whole = u16::from_be_bytes([first, second]);
        if self.is_over() || whole % 31 != 0 || second & 32 != 0 || first & 15 != 8 { None } else { Some(()) }
    }
}

impl Stream<'_> {
    /// `stbi__zexpand`: memory for so many more bytes. It doubles until they fit.
    fn expand(&mut self, more: usize, budget: &mut Budget) -> Option<()> {
        let need = self.out.len() + more;
        if need <= self.room {
            return Some(());
        }
        let mut room = self.room;
        while need > room {
            if room > (u32::MAX / 2) as usize || room == 0 {
                return None;
            }
            room *= 2;
        }
        if !budget.take((room - self.room) as u64) {
            return None;
        }
        self.out.reserve_exact(room - self.out.len());
        self.room = room;
        Some(())
    }

    /// `stbi__parse_huffman_block`
    fn coded(&mut self, budget: &mut Budget) -> Option<()> {
        loop {
            let symbol = self.bits.symbol(&self.lengths)?;
            if symbol < 256 {
                if self.out.len() >= self.room {
                    self.expand(1, budget)?;
                }
                self.out.push(symbol as u8);
                continue;
            }
            if symbol == 256 {
                // Some of the added bits were used, so the data ended too early.
                return if self.bits.past_end && self.bits.count < 16 { None } else { Some(()) };
            }
            let which = symbol as usize - 257;
            let length = *LENGTH_BASE.get(which)? as usize + self.bits.take(LENGTH_EXTRA[which] as u32) as usize;
            let which = self.bits.symbol(&self.distances)? as usize;
            let distance = *DISTANCE_BASE.get(which)? as usize + self.bits.take(DISTANCE_EXTRA[which] as u32) as usize;
            let start = self.out.len().checked_sub(distance)?;
            self.expand(length, budget)?;
            if distance == 1 {
                let byte = self.out[start];
                self.out.resize(start + 1 + length, byte);
            } else if distance >= length {
                self.out.extend_from_within(start..start + length);
            } else {
                for at in start..start + length {
                    self.out.push(self.out[at]);
                }
            }
        }
    }

    /// `stbi__compute_huffman_codes`
    fn codes(&mut self) -> Option<()> {
        const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
        let symbols = self.bits.take(5) as usize + 257;
        let total = symbols + self.bits.take(5) as usize + 1;
        let given = self.bits.take(4) as usize + 4;
        let mut of_lengths = [0; 19];
        for &place in &ORDER[..given] {
            of_lengths[place] = self.bits.take(3) as u8;
        }
        let mut code = Code::empty();
        code.set(&of_lengths)?;
        let mut lengths = [0u8; 288 + 32];
        let mut have = 0;
        while have < total {
            let symbol = self.bits.symbol(&code)?;
            let (what, times) = match symbol {
                0..16 => (symbol as u8, 1),
                16 => {
                    let times = self.bits.take(2) as usize + 3;
                    (lengths[have.checked_sub(1)?], times)
                }
                17 => (0, self.bits.take(3) as usize + 3),
                18 => (0, self.bits.take(7) as usize + 11),
                _ => return None,
            };
            if total - have < times {
                return None;
            }
            lengths[have..have + times].fill(what);
            have += times;
        }
        self.lengths.set(&lengths[..symbols])?;
        self.distances.set(&lengths[symbols..total])
    }

    /// The code that deflate has for blocks without one of their own.
    fn fixed(&mut self) -> Option<()> {
        let mut lengths = [8; SYMBOLS];
        lengths[144..256].fill(9);
        lengths[256..280].fill(7);
        self.lengths.set(&lengths)?;
        self.distances.set(&[5; 32])
    }

    /// `stbi__parse_uncompressed_block`
    fn stored(&mut self, budget: &mut Budget) -> Option<()> {
        let bits = &mut self.bits;
        bits.drop_bits(bits.count % 8);
        let mut head = [0; 4];
        let mut have = 0;
        while bits.count > 0 {
            *head.get_mut(have)? = bits.ahead as u8;
            have += 1;
            bits.drop_bits(8);
        }
        while have < 4 {
            head[have] = bits.byte();
            have += 1;
        }
        let length = u16::from_le_bytes([head[0], head[1]]);
        if u16::from_le_bytes([head[2], head[3]]) != !length {
            return None;
        }
        let length = length as usize;
        let found = bits.from[bits.at..].get(..length)?;
        bits.at += length;
        self.expand(length, budget)?;
        self.out.extend_from_slice(found);
        Some(())
    }
}
