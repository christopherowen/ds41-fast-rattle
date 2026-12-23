//! What the vision model reads: squares of 14 by 14 pixels.

/// `VISION_PATCH_SIZE`
pub const SIDE: usize = 14;

/// `pack_patches_f32`: the numbers of the patches, row after row. Each patch has its red first, then green, then blue.
/// They go from -1 to 1. `width` is in pixels, and is a multiple of 14 like the height.
pub fn pack(pixels: &[u8], width: usize) -> Vec<f32> {
    let numbers: Vec<f32> = (0..=255).map(|value| (value as f32 / 255.0 - 0.5) / 0.5).collect();
    let mut out = Vec::with_capacity(pixels.len());
    for rows in pixels.chunks_exact(width * 3 * SIDE) {
        for left in (0..width).step_by(SIDE) {
            for color in 0..3 {
                for row in rows.chunks_exact(width * 3) {
                    let row = &row[left * 3..(left + SIDE) * 3];
                    out.extend(row.iter().skip(color).step_by(3).map(|&value| numbers[value as usize]));
                }
            }
        }
    }
    out
}
