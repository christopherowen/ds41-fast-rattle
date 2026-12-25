//! The codes of a JPEG. Their bits come highest first.

/// `FAST_BITS`
pub const FAST_BITS: u32 = 9;
/// This place in `fast` says that the code is longer. So the 256th code can't be looked up there, and has to be longer.
pub const LONGER: u8 = 255;

/// `stbi__huffman`, with the table for small coefficients beside it.
pub struct Code {
    /// By the next nine bits: which code of the table it is, or `LONGER`.
    pub fast: [u8; 1 << FAST_BITS],
    pub code: [u16; 256],
    pub value: [u8; 256],
    /// How many bits each code has. There is a 0 after the last one.
    pub size: [u8; 257],
    /// By length, one more than the last code, moved up to 16 bits. `maxcode`.
    pub end: [u32; 18],
    /// By length, what to add to a code to get its place. `delta`.
    pub delta: [i32; 17],
    /// By the next nine bits: a whole coefficient, if its code and its bits fit into them. `fast_ac`.
    pub small: [i16; 1 << FAST_BITS],
}

impl Code {
    pub fn empty() -> Code {
        Code {
            fast: [LONGER; 1 << FAST_BITS],
            code: [0; 256],
            value: [0; 256],
            size: [0; 257],
            end: [0; 18],
            delta: [0; 17],
            small: [0; 1 << FAST_BITS],
        }
    }

    /// Whether the file has given this code yet.
    pub fn is_set(&self) -> bool {
        self.size[0] != 0
    }

    /// `stbi__build_huffman`: the code with so many symbols of each length. There are 1 to 256 of them.
    pub fn set(&mut self, counts: &[u8; 16]) -> Option<()> {
        let mut total = 0;
        for (length, &count) in counts.iter().enumerate() {
            for _ in 0..count {
                *self.size.get_mut(total).filter(|_| total < 256)? = length as u8 + 1;
                total += 1;
            }
        }
        self.size[total] = 0;
        let (mut code, mut at) = (0u32, 0);
        for length in 1..=16 {
            self.delta[length] = at as i32 - code as i32;
            if self.size[at] as usize == length {
                while self.size[at] as usize == length {
                    self.code[at] = code as u16;
                    at += 1;
                    code += 1;
                }
                if code >= 1 << length {
                    return None;
                }
            }
            self.end[length] = code << (16 - length);
            code <<= 1;
        }
        self.end[17] = u32::MAX;
        self.fast.fill(LONGER);
        for at in 0..total {
            let size = self.size[at] as u32;
            if size <= FAST_BITS {
                if at >= LONGER as usize {
                    return None;
                }
                let first = (self.code[at] as usize) << (FAST_BITS - size);
                self.fast[first..first + (1 << (FAST_BITS - size))].fill(at as u8);
            }
        }
        Some(())
    }

    /// `stbi__build_fast_ac`. The values have to be there.
    pub fn set_small(&mut self) {
        for bits in 0..1i32 << FAST_BITS {
            let at = self.fast[bits as usize];
            self.small[bits as usize] = 0;
            if at == LONGER {
                continue;
            }
            let (value, length) = (self.value[at as usize] as i32, self.size[at as usize] as i32);
            let (run, more) = (value >> 4, value & 15);
            if more == 0 || length + more > FAST_BITS as i32 {
                continue;
            }
            let mut number = ((bits << length) & ((1 << FAST_BITS) - 1)) >> (FAST_BITS as i32 - more);
            if number < 1 << (more - 1) {
                number += 1 - (1 << more);
            }
            if (-128..=127).contains(&number) {
                self.small[bits as usize] = (number * 256 + run * 16 + length + more) as i16;
            }
        }
    }
}
