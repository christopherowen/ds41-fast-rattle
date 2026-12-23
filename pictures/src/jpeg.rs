//! Reads a JPEG: baseline, extended or progressive, with one color plane or three.

use crate::budget::Budget;
use crate::bytes::Bytes;
use crate::decode::{Reason, Size};
use crate::huffman::Code;
use crate::scan::{self, Bits, Block, NONE, PLACE, Part};
use crate::transform::pixels;
use crate::widen::{Colors, Plane, to_rgb};

/// `sizeof(stbi__jpeg)`, which the original takes twice from its budget.
pub const STATE_BYTES: u64 = 18848;
/// A progressive JPEG has at most so many scans.
const MOST_SCANS: u32 = 500;

/// One color plane while it is read. `img_comp`.
struct Component {
    id: u8,
    /// Blocks of it in a unit of a scan with several components, across and down.
    across: usize,
    down: usize,
    /// Which table its coefficients are multiplied by.
    table: usize,
    /// Which codes this scan has for it.
    low: usize,
    high: usize,
    /// The lowest coefficient of the block before. `dc_pred`.
    before: i32,
    /// The pixels that belong to the image.
    width: usize,
    height: usize,
    /// The pixels with whole units. `w2`.
    stride: usize,
    pixels: Vec<u8>,
    /// The coefficients, if the JPEG is progressive.
    blocks: Vec<Block>,
    /// How many of the low bits of each coefficient are still to come, or -1 if nothing has come. `successive_bits`.
    missing: [i8; 64],
}

/// `stbi__jpeg`
struct Jpeg<'a> {
    bits: Bits<'a>,
    low: Vec<Code>,
    high: Vec<Code>,
    tables: [Option<[u16; 64]>; 4],
    /// The file says that it is a JFIF. Then it isn't RGB.
    is_jfif: bool,
    /// What an Adobe program says about the colors.
    adobe: Option<u8>,
    components: Vec<Component>,
    size: Size,
    progressive: bool,
    /// How many units there are of a scan with several components.
    units: (usize, usize),
    part: Part,
    /// The components of this scan.
    order: Vec<usize>,
    restart: u16,
}

/// The pixels of a JPEG, if it has the expected size.
pub fn read(raw: &[u8], expected: Size, budget: &mut Budget) -> Result<Vec<u8>, Reason> {
    let mut jpeg = Jpeg {
        bits: Bits::new(Bytes::new(raw)),
        low: (0..4).map(|_| Code::empty()).collect(),
        high: (0..4).map(|_| Code::empty()).collect(),
        tables: [None; 4],
        is_jfif: false,
        adobe: None,
        components: Vec::new(),
        size: Size { width: 0, height: 0 },
        progressive: false,
        units: (0, 0),
        part: Part::default(),
        order: Vec::new(),
        restart: 0,
    };
    jpeg.header().ok_or(Reason::Header)?;
    jpeg.size.check(expected)?;
    jpeg.image(budget).ok_or(Reason::Damaged)
}

impl Jpeg<'_> {
    /// `stbi__get_marker`
    fn marker(&mut self) -> u8 {
        if self.bits.marker != NONE {
            return std::mem::replace(&mut self.bits.marker, NONE);
        }
        let mut byte = self.bits.bytes.byte();
        if byte != 0xff {
            return NONE;
        }
        while byte == 0xff {
            byte = self.bits.bytes.byte();
        }
        byte
    }

    /// `stbi__decode_jpeg_header`: everything up to the size of the image.
    fn header(&mut self) -> Option<()> {
        if self.marker() != 0xd8 {
            return None;
        }
        loop {
            let marker = self.marker();
            if (0xc0..=0xc2).contains(&marker) {
                self.progressive = marker == 0xc2;
                return self.frame();
            }
            self.segment(marker)?;
        }
    }

    /// `stbi__process_marker`: a segment that may stand before or between the scans.
    fn segment(&mut self, marker: u8) -> Option<()> {
        let bytes = &mut self.bits.bytes;
        match marker {
            0xdd => {
                if bytes.two() != 4 {
                    return None;
                }
                self.restart = bytes.two();
                Some(())
            }
            0xdb => {
                let mut left = bytes.two() as i32 - 2;
                while left > 0 {
                    let kind = bytes.byte();
                    let (wide, which) = (kind >> 4, kind as usize & 15);
                    if wide > 1 || which > 3 {
                        return None;
                    }
                    let table = self.tables[which].get_or_insert([0; 64]);
                    for &place in &PLACE[..64] {
                        let by = if wide == 1 { bytes.two() } else { bytes.byte() as u16 };
                        if by == 0 {
                            return None;
                        }
                        table[place as usize] = by;
                    }
                    left -= if wide == 1 { 129 } else { 65 };
                }
                (left == 0).then_some(())
            }
            0xc4 => {
                let mut left = bytes.two() as i32 - 2;
                while left > 0 {
                    let kind = bytes.byte();
                    let (high, which) = (kind >> 4, kind as usize & 15);
                    if high > 1 || which > 3 {
                        return None;
                    }
                    let counts: [u8; 16] = std::array::from_fn(|_| bytes.byte());
                    let count = counts.iter().map(|&count| count as usize).sum::<usize>();
                    if count == 0 || count > 256 {
                        return None;
                    }
                    let code = if high == 1 { &mut self.high[which] } else { &mut self.low[which] };
                    code.set(&counts)?;
                    code.value[..count].fill_with(|| bytes.byte());
                    code.set_small();
                    left -= 17 + count as i32;
                }
                (left == 0).then_some(())
            }
            0xe0..=0xef | 0xfe => {
                let mut left = (bytes.two() as usize).checked_sub(2)?;
                if marker == 0xe0 && left >= 5 {
                    let name: [u8; 5] = std::array::from_fn(|_| bytes.byte());
                    left -= 5;
                    self.is_jfif |= &name == b"JFIF\0";
                } else if marker == 0xee && left >= 12 {
                    let name: [u8; 6] = std::array::from_fn(|_| bytes.byte());
                    left -= 6;
                    if &name == b"Adobe\0" {
                        // A version, and two words of flags.
                        bytes.skip(5);
                        self.adobe = Some(bytes.byte());
                        left -= 6;
                    }
                }
                bytes.take(left).map(|_| ())
            }
            _ => None,
        }
    }

    /// `stbi__process_frame_header`, as far as `ds41_img_info` goes.
    fn frame(&mut self) -> Option<()> {
        let bytes = &mut self.bits.bytes;
        let length = bytes.two();
        if length < 11 || bytes.byte() != 8 {
            return None;
        }
        (self.size.height, self.size.width) = (bytes.two() as u32, bytes.two() as u32);
        let count = bytes.byte();
        if self.size.height == 0 || self.size.width == 0 || count != 1 && count != 3 || length != 8 + 3 * count as u16 {
            return None;
        }
        for _ in 0..count {
            let (id, scale, table) = (bytes.byte(), bytes.byte(), bytes.byte() as usize);
            let (across, down) = (scale as usize >> 4, scale as usize & 15);
            let is_known = self.components.iter().any(|component| component.id == id);
            if is_known || !(1..=4).contains(&across) || !(1..=4).contains(&down) || table > 3 {
                return None;
            }
            self.components.push(Component {
                id,
                across,
                down,
                table,
                low: 0,
                high: 0,
                before: 0,
                width: 0,
                height: 0,
                stride: 0,
                pixels: Vec::new(),
                blocks: Vec::new(),
                missing: [-1; 64],
            });
        }
        // The other ways to store three planes are for four.
        if self.adobe.is_some_and(|colors| colors > 1) { None } else { Some(()) }
    }

    /// How many units of the finest plane go into one of the others, across and down.
    fn most(&self) -> (usize, usize) {
        let all = self.components.iter();
        all.fold((1, 1), |(across, down), component| (across.max(component.across), down.max(component.down)))
    }

    /// The rest of `stbi__process_frame_header`: takes the memory for the planes.
    fn planes(&mut self, budget: &mut Budget) -> Option<()> {
        let (across, down) = self.most();
        let (width, height) = (self.size.width as usize, self.size.height as usize);
        if self.components.iter().any(|component| across % component.across != 0 || down % component.down != 0) {
            return None;
        }
        self.units = (width.div_ceil(across * 8), height.div_ceil(down * 8));
        for component in &mut self.components {
            component.width = (width * component.across).div_ceil(across);
            component.height = (height * component.down).div_ceil(down);
            component.stride = self.units.0 * component.across * 8;
            let bytes = component.stride * self.units.1 * component.down * 8;
            if !budget.take(bytes as u64 + 15) || self.progressive && !budget.take(bytes as u64 * 2 + 15) {
                return None;
            }
            component.pixels = vec![0; bytes];
            if self.progressive {
                component.blocks = vec![[0; 64]; bytes / 64];
            }
        }
        Some(())
    }

    /// `stbi__decode_jpeg_image` after the header, and the rest of `load_jpeg_image`.
    fn image(mut self, budget: &mut Budget) -> Option<Vec<u8>> {
        if !budget.take(STATE_BYTES) || !budget.take(STATE_BYTES) {
            return None;
        }
        self.planes(budget)?;
        let mut scans = 0;
        let mut marker = self.marker();
        while marker != 0xd9 {
            match marker {
                0xda => {
                    scans += 1;
                    if scans > MOST_SCANS {
                        return None;
                    }
                    self.scan_header()?;
                    self.scan()?;
                    if self.part.empty != 0 {
                        return None;
                    }
                    if self.bits.count < 24 {
                        self.bits.grow();
                    }
                    marker = self.marker();
                    // Some programs write one more byte FF after the only scan. That is let pass, and nothing else.
                    let is_filler = marker == 0xd9
                        && !self.progressive
                        && scans == 1
                        && self.order.len() == self.components.len()
                        && self.bits.count == 8
                        && self.bits.ahead == 0xff00_0000
                        && self.bits.stuffed;
                    if self.bits.count > 7 && !is_filler {
                        return None;
                    }
                }
                // The height once more.
                0xdc => {
                    let bytes = &mut self.bits.bytes;
                    if bytes.two() != 4 || bytes.two() as u32 != self.size.height {
                        return None;
                    }
                    marker = self.marker();
                }
                _ => {
                    self.segment(marker)?;
                    marker = self.marker();
                }
            }
        }
        if self.components.iter().any(|component| component.missing[0] < 0) {
            return None;
        }
        self.finish()?;
        let (width, height) = (self.size.width as usize, self.size.height as usize);
        for _ in &self.components {
            if !budget.take(width as u64 + 3) {
                return None;
            }
        }
        if !budget.take(3 * width as u64 * height as u64 + 1) {
            return None;
        }
        let is_rgb = self.components.iter().map(|component| component.id).eq(*b"RGB");
        let colors = if is_rgb || self.adobe == Some(0) && !self.is_jfif { Colors::Rgb } else { Colors::YCbCr };
        let (across, down) = self.most();
        let scales: Vec<_> = self.components.iter().map(|part| (across / part.across, down / part.down)).collect();
        let planes = self.components.into_iter().map(|component| {
            Plane { pixels: component.pixels, stride: component.stride, rows: component.height }
        });
        Some(to_rgb(&planes.collect::<Vec<_>>(), &scales, colors, width, height))
    }

    /// `stbi__process_scan_header`
    fn scan_header(&mut self) -> Option<()> {
        let bytes = &mut self.bits.bytes;
        let length = bytes.two();
        let count = bytes.byte() as usize;
        if count < 1 || count > self.components.len() || length as usize != 6 + 2 * count {
            return None;
        }
        self.order.clear();
        for _ in 0..count {
            let (id, codes) = (bytes.byte(), bytes.byte() as usize);
            let which = self.components.iter().position(|component| component.id == id)?;
            if codes >> 4 > 3 || codes & 15 > 3 {
                return None;
            }
            (self.components[which].low, self.components[which].high) = (codes >> 4, codes & 15);
            self.order.push(which);
        }
        let (start, end, both) = (bytes.byte() as usize, bytes.byte() as usize, bytes.byte() as u32);
        let part = Part { start, end, high: both >> 4, low: both & 15, empty: 0 };
        self.part = part;
        let is_right = if self.progressive {
            let is_in_range = start <= end && end <= 63 && part.high <= 13 && part.low <= 13;
            let is_alone = if start == 0 { end == 0 } else { count == 1 };
            is_in_range && is_alone && (part.high == 0 || part.high == part.low + 1)
        } else {
            start == 0 && end == 63 && both == 0
        };
        if !is_right {
            return None;
        }
        for &which in &self.order {
            let component = &mut self.components[which];
            self.tables[component.table].as_ref()?;
            let needs_low = start == 0 && part.high == 0;
            if needs_low && !self.low[component.low].is_set() || end != 0 && !self.high[component.high].is_set() {
                return None;
            }
            if start != 0 && component.missing[0] < 0 {
                return None;
            }
            let expected = if part.high == 0 { -1 } else { part.high as i8 };
            for missing in &mut component.missing[start..=end] {
                if std::mem::replace(missing, part.low as i8) != expected {
                    return None;
                }
            }
        }
        Some(())
    }

    /// `stbi__jpeg_reset`
    fn reset(&mut self) -> u32 {
        self.bits.reset();
        self.components.iter_mut().for_each(|component| component.before = 0);
        self.part.empty = 0;
        if self.restart == 0 { 0x7fff_ffff } else { self.restart as u32 }
    }

    /// `stbi__parse_entropy_coded_data`
    fn scan(&mut self) -> Option<()> {
        let mut left = self.reset();
        let mut expected = 0xd0;
        let is_alone = self.order.len() == 1;
        let (across, down) = if is_alone {
            let component = &self.components[self.order[0]];
            (component.width.div_ceil(8), component.height.div_ceil(8))
        } else {
            self.units
        };
        for row in 0..down {
            for column in 0..across {
                if is_alone {
                    self.block(self.order[0], column, row)?;
                } else {
                    for place in 0..self.order.len() {
                        let which = self.order[place];
                        let Component { across, down, .. } = self.components[which];
                        for at in 0..across * down {
                            self.block(which, column * across + at % across, row * down + at / across)?;
                        }
                    }
                }
                left -= 1;
                if left > 0 {
                    continue;
                }
                if self.bits.count < 24 {
                    self.bits.grow();
                }
                if !(0xd0..=0xd7).contains(&self.bits.marker) {
                    return (row + 1 == down && column + 1 == across).then_some(());
                }
                if self.bits.marker != expected || self.bits.count > 7 || self.part.empty != 0 {
                    return None;
                }
                expected = 0xd0 | (expected + 1) & 7;
                left = self.reset();
            }
        }
        Some(())
    }

    /// One block of a component.
    fn block(&mut self, which: usize, column: usize, row: usize) -> Option<()> {
        let component = &mut self.components[which];
        let (low, high) = (&self.low[component.low], &self.high[component.high]);
        if self.progressive {
            let block = &mut component.blocks[row * (component.stride / 8) + column];
            return if self.part.start == 0 {
                scan::lowest_part(&mut self.bits, block, &self.part, low, &mut component.before)
            } else {
                scan::higher_part(&mut self.bits, block, &mut self.part, high)
            };
        }
        let mut block = [0; 64];
        let table = self.tables[component.table].as_ref()?;
        scan::whole(&mut self.bits, &mut block, low, high, &mut component.before, table)?;
        pixels(&block, &mut component.pixels[(row * component.stride + column) * 8..], component.stride);
        Some(())
    }

    /// `stbi__jpeg_finish`: the pixels of a progressive JPEG.
    fn finish(&mut self) -> Option<()> {
        if !self.progressive {
            return Some(());
        }
        for component in &mut self.components {
            let table = self.tables[component.table].as_ref()?;
            let across = component.stride / 8;
            for row in 0..component.height.div_ceil(8) {
                for column in 0..component.width.div_ceil(8) {
                    let mut block = component.blocks[row * across + column];
                    for (value, &by) in block.iter_mut().zip(table) {
                        *value = (*value as i32 * by as i32) as i16;
                    }
                    pixels(&block, &mut component.pixels[(row * component.stride + column) * 8..], component.stride);
                }
            }
            component.blocks = Vec::new();
        }
        Some(())
    }
}
