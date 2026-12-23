//! The bytes of a file, one after another.

/// `stbi__context`. After the end there are only zeros.
pub struct Bytes<'a> {
    all: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    pub fn new(all: &'a [u8]) -> Bytes<'a> {
        Bytes { all, at: 0 }
    }

    pub fn is_over(&self) -> bool {
        self.at >= self.all.len()
    }

    pub fn left(&self) -> usize {
        self.all.len() - self.at
    }

    pub fn byte(&mut self) -> u8 {
        match self.all.get(self.at) {
            Some(&byte) => {
                self.at += 1;
                byte
            }
            None => 0,
        }
    }

    /// Two bytes, the high one first.
    pub fn two(&mut self) -> u16 {
        u16::from_be_bytes([self.byte(), self.byte()])
    }

    /// Four bytes, the high one first.
    pub fn four(&mut self) -> u32 {
        u32::from_be_bytes([self.byte(), self.byte(), self.byte(), self.byte()])
    }

    /// Goes on after so many bytes, or at the end if there are fewer.
    pub fn skip(&mut self, count: usize) {
        self.at += count.min(self.left());
    }

    /// The next bytes, if there are so many.
    pub fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let found = self.all[self.at..].get(..count)?;
        self.at += count;
        Some(found)
    }
}
