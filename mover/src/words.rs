//! Messages are lists of words, with the lowest byte of each first, as in `wire/src/words.rt`.
//!
//! A reader takes the words apart without looking for mistakes, and what isn't there is zero. Then the message is
//! written again, and it is accepted only if that gives the same words. So there is one list for each message, and
//! nothing in it is skipped.

/// An absent number is -1.
pub const ABSENT: u32 = u32::MAX;

pub struct Reader<'a> {
    rest: &'a [u32],
}

impl<'a> Reader<'a> {
    pub fn new(words: &'a [u32]) -> Self {
        Self { rest: words }
    }

    pub fn word(&mut self) -> u32 {
        let (&first, rest) = self.rest.split_first().unwrap_or((&0, &[]));
        self.rest = rest;
        first
    }

    pub fn words<const N: usize>(&mut self) -> [u32; N] {
        std::array::from_fn(|_| self.word())
    }

    /// The low word comes first.
    pub fn wide(&mut self) -> u64 {
        let [low, high] = self.words();
        u64::from(low) | u64::from(high) << 32
    }

    pub fn small(&mut self) -> Option<u32> {
        Some(self.word()).filter(|&word| word != ABSENT)
    }

    /// So many words, or those that are left.
    pub fn front(&mut self, count: u32) -> &'a [u32] {
        let (front, rest) = self.rest.split_at(self.rest.len().min(count as usize));
        self.rest = rest;
        front
    }

    /// A list, which starts with its length.
    pub fn list(&mut self) -> Vec<u32> {
        let count = self.word();
        self.front(count).to_vec()
    }

    /// A list of things of several words. A message that says that there are more than it has ends here soon.
    pub fn each<T>(&mut self, mut read: impl FnMut(&mut Self) -> T) -> Vec<T> {
        let (count, mut all) = (self.word(), Vec::new());
        while all.len() < count as usize && !self.rest.is_empty() {
            all.push(read(self));
        }
        all
    }
}

/// A length or a count. No message is that long, since `pipe` has a limit far below.
pub fn count(len: usize) -> u32 {
    u32::try_from(len).expect("a list in a message has less than 2^32 elements")
}

pub fn put_wide(to: &mut Vec<u32>, number: u64) {
    to.extend([number as u32, (number >> 32) as u32]);
}

pub fn put_list(to: &mut Vec<u32>, list: &[u32]) {
    to.push(count(list.len()));
    to.extend(list);
}

/// Text as a count of bytes, and then its bytes, four in a word. The last word is filled up with zeros.
pub fn put_text(to: &mut Vec<u32>, text: &str) {
    to.push(count(text.len()));
    to.extend(text.as_bytes().chunks(4).map(|four| {
        let mut word = [0; 4];
        word[..four.len()].copy_from_slice(four);
        u32::from_le_bytes(word)
    }));
}

impl Reader<'_> {
    pub fn text(&mut self) -> String {
        let bytes = self.word();
        let mut text: Vec<u8> = self.front(bytes.div_ceil(4)).iter().flat_map(|word| word.to_le_bytes()).collect();
        text.truncate(bytes as usize);
        // Text that isn't right is written again as something else, so the message is refused.
        String::from_utf8_lossy(&text).into_owned()
    }
}
