//! From the coefficients of a block to its pixels.

use crate::scan::Block;

/// `STBI__IDCT_1D`: the sums and the differences are made by the caller. The factors are thirteenth parts of two.
#[inline(always)]
fn halves(s: [i64; 8]) -> ([i64; 4], [i64; 4]) {
    let turn = (s[2] + s[6]) * 4433;
    let (low, high) = (turn - s[6] * 15137, turn + s[2] * 6270);
    let (sum, difference) = ((s[0] + s[4]) * 8192, (s[0] - s[4]) * 8192);
    let even = [sum + high, difference + low, difference - low, sum - high];
    let (a, b) = (s[7] + s[3], s[5] + s[1]);
    let both = (a + b) * 9633;
    let (c, d) = (both - (s[7] + s[1]) * 7373, both - (s[5] + s[3]) * 20995);
    let (a, b) = (a * -16069, b * -3196);
    let odd = [s[1] * 12299 + c + b, s[3] * 25172 + d + a, s[5] * 16819 + d + b, s[7] * 2446 + c + a];
    (even, odd)
}

/// `stbi__idct_block`: the 64 pixels of a block go to the start of `to`, with `stride` bytes from row to row.
pub fn pixels(block: &Block, to: &mut [u8], stride: usize) {
    let mut middle = [0i64; 64];
    for x in 0..8 {
        if (1..8).all(|y| block[y * 8 + x] == 0) {
            for y in 0..8 {
                middle[y * 8 + x] = block[x] as i64 * 4;
            }
            continue;
        }
        let (even, odd) = halves(std::array::from_fn(|y| block[y * 8 + x] as i64));
        for y in 0..4 {
            middle[y * 8 + x] = (even[y] + 1024 + odd[y]) >> 11;
            middle[(7 - y) * 8 + x] = (even[y] + 1024 - odd[y]) >> 11;
        }
    }
    // Half of one, and 128, since the pixels are around 0 till here.
    const MORE: i64 = 131072 + (128 << 18);
    for (row, to) in middle.chunks_exact(8).zip(to.chunks_mut(stride)) {
        let (even, odd) = halves(std::array::from_fn(|x| row[x]));
        for x in 0..4 {
            to[x] = ((even[x] + MORE + odd[x]) >> 18).clamp(0, 255) as u8;
            to[7 - x] = ((even[x] + MORE - odd[x]) >> 18).clamp(0, 255) as u8;
        }
    }
}
