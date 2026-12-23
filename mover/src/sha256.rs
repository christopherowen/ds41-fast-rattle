//! SHA-256, for the checksums in a pack. FIPS 180-4.

use std::sync::OnceLock;

/// The first 32 bits after the point of the square roots, or the cube roots, of the first primes.
fn roots(count: usize, power: u32) -> Vec<u32> {
    let is_prime = |n: &u128| (2..*n).take_while(|d| d * d <= *n).all(|d| n % d != 0);
    let root = |n: u128| {
        // The greatest r with r^power <= n * 2^(32 * power), found bit by bit.
        let end = n << (32 * power);
        (0..40).rev().fold(0u128, |r, bit| if (r | 1 << bit).pow(power) <= end { r | 1 << bit } else { r }) as u32
    };
    (2..).filter(is_prime).take(count).map(root).collect()
}

pub struct Sha256 {
    state: [u32; 8],
    rest: Vec<u8>,
    length: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        static START: OnceLock<Vec<u32>> = OnceLock::new();
        let start = START.get_or_init(|| roots(8, 2));
        Self { state: std::array::from_fn(|i| start[i]), rest: Vec::with_capacity(64), length: 0 }
    }
}

impl Sha256 {
    pub fn add(&mut self, mut bytes: &[u8]) {
        self.length += bytes.len() as u64;
        if !self.rest.is_empty() {
            let (first, others) = bytes.split_at(bytes.len().min(64 - self.rest.len()));
            self.rest.extend_from_slice(first);
            bytes = others;
            if self.rest.len() < 64 {
                return;
            }
            let block = std::mem::take(&mut self.rest);
            self.blocks(&block);
        }
        let whole = bytes.len() / 64 * 64;
        self.blocks(&bytes[..whole]);
        self.rest.extend_from_slice(&bytes[whole..]);
    }

    pub fn end(mut self) -> [u8; 32] {
        let bits = self.length * 8;
        let mut end = std::mem::take(&mut self.rest);
        end.push(0x80);
        end.resize((end.len() + 8).next_multiple_of(64) - 8, 0);
        end.extend_from_slice(&bits.to_be_bytes());
        self.blocks(&end);
        let mut sum = [0; 32];
        sum.chunks_exact_mut(4).zip(self.state).for_each(|(to, word)| to.copy_from_slice(&word.to_be_bytes()));
        sum
    }

    fn blocks(&mut self, bytes: &[u8]) {
        static ROUNDS: OnceLock<Vec<u32>> = OnceLock::new();
        let rounds: &[u32; 64] = ROUNDS.get_or_init(|| roots(64, 3)).as_slice().try_into().expect("there are 64");
        for block in bytes.chunks_exact(64) {
            let mut w = [0u32; 64];
            for (to, from) in w.iter_mut().zip(block.chunks_exact(4)) {
                *to = u32::from_be_bytes([from[0], from[1], from[2], from[3]]);
            }
            for i in 16..64 {
                let (a, b) = (w[i - 15], w[i - 2]);
                let a = a.rotate_right(7) ^ a.rotate_right(18) ^ (a >> 3);
                let b = b.rotate_right(17) ^ b.rotate_right(19) ^ (b >> 10);
                w[i] = w[i - 16].wrapping_add(a).wrapping_add(w[i - 7]).wrapping_add(b);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
            for i in 0..64 {
                let one = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let one = one.wrapping_add(h).wrapping_add((e & f) ^ (!e & g));
                let one = one.wrapping_add(rounds[i]).wrapping_add(w[i]);
                let two = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let two = two.wrapping_add((a & b) ^ (a & c) ^ (b & c));
                (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(one), c, b, a, one.wrapping_add(two));
            }
            for (state, new) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
                *state = state.wrapping_add(new);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    #[test]
    fn the_examples_of_the_standard() {
        let sum = |bytes: &[u8]| {
            let mut sha = Sha256::default();
            sha.add(bytes);
            hex(&sha.end())
        };
        assert_eq!(sum(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sum(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let long = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(sum(long), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        assert_eq!(sum(&vec![b'a'; 1_000_000]), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }

    #[test]
    fn pieces_of_any_length_give_the_same() {
        let bytes: Vec<u8> = (0..1000u32).map(|i| (i * 7 % 251) as u8).collect();
        let mut whole = Sha256::default();
        whole.add(&bytes);
        let whole = whole.end();
        for piece in [1, 3, 63, 64, 65, 200] {
            let mut sha = Sha256::default();
            bytes.chunks(piece).for_each(|part| sha.add(part));
            assert_eq!(sha.end(), whole, "in pieces of {piece}");
        }
    }
}
