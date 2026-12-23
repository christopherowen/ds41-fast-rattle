//! Makes an image fit into a box, as Pillow does. All of it is done in `f64`, step by step like the original, so that
//! each pixel is the same.

use crate::decode::Size;

/// `pil_bicubic_filter`
fn weight(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = if x < 0.0 { -x } else { x };
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Which pixels one new pixel is made of: the first, and how much each counts.
struct Mix {
    first: usize,
    weights: Vec<f64>,
}

/// `pil_precompute_bicubic_coeffs`
fn mixes(from: u32, to: u32) -> Vec<Mix> {
    let scale = from as f64 / to as f64;
    let wide = scale.max(1.0);
    let reach = 2.0 * wide;
    let narrow = 1.0 / wide;
    let mix = |at: u32| {
        let center = (at as f64 + 0.5) * scale;
        let first = (center - reach + 0.5).floor().max(0.0) as usize;
        let end = (center + reach + 0.5).floor().min(from as f64) as usize;
        let mut weights: Vec<f64> = (first..end).map(|x| weight((x as f64 - center + 0.5) * narrow)).collect();
        let sum = weights.iter().fold(0.0, |sum, weight| sum + weight);
        if sum != 0.0 {
            let part = 1.0 / sum;
            weights.iter_mut().for_each(|weight| *weight *= part);
        }
        Mix { first, weights }
    };
    (0..to).map(mix).collect()
}

fn color(sum: f64) -> u8 {
    sum.clamp(0.0, 255.0).round() as u8
}

/// The first half of `pil_resize_bicubic_rgb`: another width.
fn across(pixels: &[u8], from: u32, to: u32) -> Vec<u8> {
    let mixes = mixes(from, to);
    let (from, to) = (from as usize * 3, to as usize * 3);
    let mut out = vec![0; pixels.len() / from * to];
    for (row, to) in pixels.chunks_exact(from).zip(out.chunks_exact_mut(to)) {
        for (mix, to) in mixes.iter().zip(to.chunks_exact_mut(3)) {
            let mut sums = [0.0; 3];
            for (weight, pixel) in mix.weights.iter().zip(row[mix.first * 3..].chunks_exact(3)) {
                for (sum, &value) in sums.iter_mut().zip(pixel) {
                    *sum += weight * value as f64;
                }
            }
            to.copy_from_slice(&sums.map(color));
        }
    }
    out
}

/// The second half: another height. The sums of a whole row are made at once, each in the same order as before.
fn down(pixels: &[u8], width: u32, from: u32, to: u32) -> Vec<u8> {
    let row = width as usize * 3;
    let mut out = Vec::with_capacity(row * to as usize);
    let mut sums = vec![0.0; row];
    for mix in mixes(from, to) {
        sums.fill(0.0);
        for (weight, values) in mix.weights.iter().zip(pixels[mix.first * row..].chunks_exact(row)) {
            for (sum, &value) in sums.iter_mut().zip(values) {
                *sum += weight * value as f64;
            }
        }
        out.extend(sums.iter().map(|&sum| color(sum)));
    }
    out
}

/// `py_round_even_u32`, for numbers that aren't negative.
fn round_even(number: f64) -> u32 {
    number.round_ties_even() as u32
}

/// The largest size with the same shape that fits into the box. `PIL.ImageOps.contain`.
pub fn inner(image: Size, space: Size) -> Size {
    let [width, height, across, down] = [image.width, image.height, space.width, space.height].map(f64::from);
    let (shape, wanted) = (width / height, across / down);
    if shape > wanted {
        Size { width: space.width, height: round_even(height / width * across).clamp(1, space.height) }
    } else if shape < wanted {
        Size { width: round_even(width / height * down).clamp(1, space.width), height: space.height }
    } else {
        space
    }
}

/// `resize_and_pad_rgb`: the image in the middle of the box, and gray around it.
pub fn fit(pixels: Vec<u8>, image: Size, space: Size) -> Vec<u8> {
    let new = inner(image, space);
    let mut pixels = pixels;
    if new.width != image.width {
        pixels = across(&pixels, image.width, new.width);
    }
    if new.height != image.height {
        pixels = down(&pixels, new.width, image.height, new.height);
    }
    if new == space {
        return pixels;
    }
    let row = space.width as usize * 3;
    let mut out = vec![127; row * space.height as usize];
    let left = round_even((space.width - new.width) as f64 * 0.5) as usize * 3;
    let top = round_even((space.height - new.height) as f64 * 0.5) as usize;
    let inner = new.width as usize * 3;
    for (from, to) in pixels.chunks_exact(inner).zip(out[top * row..].chunks_exact_mut(row)) {
        to[left..left + inner].copy_from_slice(from);
    }
    out
}
