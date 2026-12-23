//! How much memory an image may take.

/// `bounded_malloc`: what is left of the bytes that an image may take. Nothing is ever given back, as in the original.
/// So the amounts here are those of the original, also where this program takes less.
pub struct Budget {
    left: u64,
}

impl Budget {
    pub fn new(bytes: u64) -> Budget {
        Budget { left: bytes }
    }

    /// Whether there was so much left. Then it is taken.
    pub fn take(&mut self, bytes: u64) -> bool {
        match self.left.checked_sub(bytes) {
            Some(left) => {
                self.left = left;
                true
            }
            None => false,
        }
    }
}
