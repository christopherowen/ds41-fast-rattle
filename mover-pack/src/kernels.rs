//! What the kernels do that `weights` and `packed` launch, if a pack can fail there.

use crate::device::Stream;
use crate::error::Result;
use crate::memory::Seen;
use std::rc::Rc;

/// A launch of so many blocks with so many threads each. It says nothing here: every kernel does all rows.
pub struct Launch;

#[derive(Default)]
pub struct Kernels {
    pub streams: Streams,
    pub head: Head,
    pub moe: Moe,
}

#[derive(Clone, Copy)]
pub struct On<'a> {
    pub kernels: &'a Kernels,
    pub stream: &'a Stream,
}

#[derive(Default)]
pub struct Streams {
    pub multiply_weights: MultiplyWeights,
}

#[derive(Default)]
pub struct Head {
    pub pack_head: PackHead,
}

#[derive(Default)]
pub struct Moe {
    pub packed: Unpacked,
}

#[derive(Default)]
pub struct MultiplyWeights;

#[derive(Default)]
pub struct PackHead;

#[derive(Default)]
pub struct Unpacked;

impl Kernels {
    pub fn one(&self, _blocks: usize, _threads: u32, prepare: impl FnOnce(()) -> Result<Launch>) -> Result<Rc<Launch>> {
        prepare(()).map(Rc::new)
    }
}

/// A bf16 number.
fn wide(number: u16) -> f64 {
    f32::from_bits((number as u32) << 16) as f64
}

impl MultiplyWeights {
    pub fn prepare_multiply_weights(&self, (): ()) -> Result<Launch> {
        Ok(Launch)
    }

    /// Counts the products that f32 can't hold.
    #[allow(clippy::too_many_arguments)]
    pub fn multiply_weights(
        &self, _: &Stream, _: &Launch, _: &Seen<f32>, query: &Seen<u16>, _: &Seen<f32>, key: &Seen<u16>,
        products: &mut Seen<f32>, inexact: &Seen<u32>,
    ) -> Result<()> {
        let exact: Vec<f64> = query.get()?.into_iter().zip(key.get()?).map(|(q, k)| wide(q) * wide(k)).collect();
        products.put(&exact.iter().map(|&product| product as f32).collect::<Vec<_>>())?;
        inexact.put(&[exact.iter().filter(|&&product| product as f32 as f64 != product).count() as u32])
    }
}

impl PackHead {
    pub fn prepare_pack_head(&self, (): ()) -> Result<Launch> {
        Ok(Launch)
    }

    /// Any head can be packed, so there is nothing to find out.
    #[allow(clippy::too_many_arguments)]
    pub fn pack_head(
        &self, _: &Stream, _: &Launch, _: &Seen<u16>, _: &mut Seen<u16>, _: &mut Seen<u16>, _: &mut Seen<f32>,
        _: &mut Seen<f32>,
    ) -> Result<()> {
        Ok(())
    }
}

impl Unpacked {
    pub fn prepare_compare_unpacked(&self, (): ()) -> Result<Launch> {
        Ok(Launch)
    }

    /// Unpacks a matrix, and counts the numbers and the scales that aren't what they were. `packed` says how the words
    /// lie. There are always scales for 32 x 32 numbers here, and pairs of panels.
    #[allow(clippy::too_many_arguments)]
    pub fn compare_unpacked(
        &self, _: &Stream, _: &Launch, panels: &Seen<u32>, extra: &Seen<u32>, starts: &Seen<u32>, _: &Seen<u8>,
        scales: &Seen<u8>, frequent: u32, columns: u32, _: u32, _: bool, plain: &Seen<u8>, plain_scales: &Seen<u8>,
        wrong: &Seen<u32>,
    ) -> Result<()> {
        let (panels, extra, starts, plain) = (panels.get()?, extra.get()?, starts.get()?, plain.get()?);
        let columns = columns as usize;
        let across = columns / 64;
        let mut count = scales.get()?.iter().zip(plain_scales.get()?).filter(|(scale, was)| **scale != *was).count();
        for (tile, rows) in plain.chunks(8 * columns).enumerate() {
            let words = &panels[tile * across * 96..][..across * 96];
            for group in 0..4 {
                let from = across / 2 * group / 4 * 2;
                let to = if group == 3 { across } else { across / 2 * (group + 1) / 4 * 2 };
                let mut next = starts[tile * 4 + group] as usize * 8;
                for panel in from..to {
                    // Two panels have their words side by side, unless the last one is alone.
                    let wide = if panel / 2 * 2 + 1 < across { 2 } else { 1 };
                    let (first, side) = (panel / wide * wide * 96, panel % wide);
                    for at in 0..32 * 16 {
                        let (lane, place) = (at / 16, at % 16);
                        let (half, second, byte) = (place / 8, place / 4 % 2, place % 4);
                        let bits = words[first + 2 * wide * lane + 2 * side + half] >> (8 * byte + 4 * second) & 15;
                        let code = words[first + wide * (64 + lane) + side] >> (16 * second + 4 * byte + 2 * half) & 3;
                        let exponent = if code < 3 {
                            frequent >> (8 * code) & 255
                        } else {
                            next += 1;
                            extra[(next - 1) / 8] >> ((next - 1) % 8 * 4) & 15
                        };
                        let number = (bits & 8) << 4 | exponent << 3 | bits & 7;
                        let column = panel * 64 + place / 4 * 16 + lane % 4 * 4 + byte;
                        count += (rows[lane / 4 * columns + column] as u32 != number) as usize;
                    }
                }
            }
        }
        wrong.put(&[count as u32])
    }
}
