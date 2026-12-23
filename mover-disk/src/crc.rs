//! CRC-32C of a block's four quarters: `block_crc` in `ds41_nvme_kv_store.hpp`.

/// Bytes of a block: `kBlockBytes`.
pub const BLOCK: usize = 1 << 20;
/// Bytes that have a sum of their own: `kQuarterBytes`.
pub const QUARTER: usize = BLOCK / 4;

/// What the next eight bytes make of a sum, for each byte that they may hold.
static TABLES: [[u32; 256]; 8] = tables();

const fn tables() -> [[u32; 256]; 8] {
    let mut tables = [[0; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut sum = i as u32;
        let mut bit = 0;
        while bit < 8 {
            sum = sum >> 1 ^ if sum & 1 == 1 { 0x82F6_3B78 } else { 0 };
            bit += 1;
        }
        tables[0][i] = sum;
        i += 1;
    }
    let mut byte = 1;
    while byte < 8 {
        i = 0;
        while i < 256 {
            let before = tables[byte - 1][i];
            tables[byte][i] = before >> 8 ^ tables[0][before as usize & 255];
            i += 1;
        }
        byte += 1;
    }
    tables
}

/// CRC-32C of any bytes.
pub fn crc(bytes: &[u8]) -> u32 {
    let (words, rest) = bytes.as_chunks::<8>();
    let sum = words.iter().fold(!0, |sum, word| {
        let word = u64::from_le_bytes(*word) ^ u64::from(sum);
        (0..8).fold(0, |sum, i| sum ^ TABLES[7 - i][(word >> (8 * i)) as usize & 255])
    });
    !rest.iter().fold(sum, |sum, byte| sum >> 8 ^ TABLES[0][(sum as usize ^ usize::from(*byte)) & 255])
}

/// The sums of a block's quarters.
pub fn block_crc(block: &[u8; BLOCK]) -> [u32; 4] {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("crc") {
        // SAFETY: the CPU has the instructions.
        return unsafe { with_instructions(block) };
    }
    std::array::from_fn(|i| crc(&block[i * QUARTER..(i + 1) * QUARTER]))
}

/// All four at once, because an instruction only needs the last result of its own sum.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
fn with_instructions(block: &[u8; BLOCK]) -> [u32; 4] {
    let (words, _) = block.as_chunks::<8>();
    let (first, second) = words.split_at(words.len() / 2);
    let ((a, b), (c, d)) = (first.split_at(QUARTER / 8), second.split_at(QUARTER / 8));
    let next = |sum, word: &[u8; 8]| std::arch::aarch64::__crc32cd(sum, u64::from_le_bytes(*word));
    let mut sums = [!0; 4];
    for (((a, b), c), d) in a.iter().zip(b).zip(c).zip(d) {
        sums = [next(sums[0], a), next(sums[1], b), next(sums[2], c), next(sums[3], d)];
    }
    sums.map(|sum| !sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values of RFC 3720, and the one that every description of CRC-32C has.
    #[test]
    fn known_sums() {
        assert_eq!(crc(b"123456789"), 0xE306_9283);
        assert_eq!(crc(&[0; 32]), 0x8A91_36AA);
        assert_eq!(crc(&[255; 32]), 0x62A8_AB43);
        assert_eq!(crc(&std::array::from_fn::<u8, 32, _>(|i| i as u8)), 0x46DD_794E);
    }

    #[test]
    fn quarters_are_apart() {
        let mut block = Box::new([0; BLOCK]);
        let before = block_crc(&block);
        block[2 * QUARTER] = 1;
        let after = block_crc(&block);
        assert!(before.iter().all(|sum| *sum == crc(&[0; QUARTER])));
        assert!(std::array::from_fn(|i| before[i] == after[i]) == [true, true, false, true]);
    }

    /// On ARM64 this compares the instructions with the tables.
    #[test]
    fn both_ways_agree() {
        #[cfg(target_arch = "aarch64")]
        assert!(std::arch::is_aarch64_feature_detected!("crc"));
        let mut block = Box::new([0; BLOCK]);
        let mut number = 1u64;
        for word in block.as_chunks_mut::<8>().0 {
            number = number.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            *word = (number ^ number >> 29).to_le_bytes();
        }
        assert_eq!(block_crc(&block), std::array::from_fn(|i| crc(&block[i * QUARTER..(i + 1) * QUARTER])));
    }
}
