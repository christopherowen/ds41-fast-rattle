// Makes images for `pictures_diff.rs`: PNGs and JPEGs with everything that the two formats have, and damaged ones.
// It makes the numbers that a reader has to find, and doesn't care what they look like.

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }
    fn within(&mut self, low: usize, high: usize) -> usize {
        low + self.below(high - low + 1)
    }
    /// Once in so many times.
    fn once(&mut self, times: usize) -> bool {
        self.below(times) == 0
    }
    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }
    /// The lengths of `count` codes that use up all there is, the shortest first.
    fn lengths(&mut self, count: usize, longest: usize) -> Vec<usize> {
        let mut all = vec![0usize];
        while all.len() < count {
            let at = if self.once(3) { all.len() - 1 } else { self.below(all.len()) };
            if all[at] < longest {
                all[at] += 1;
                all.push(all[at]);
            } else {
                // The shortest one can always be split, as long as there is room.
                all.sort();
                all[0] += 1;
                all.push(all[0]);
            }
        }
        if count == 1 {
            all[0] = 1;
        }
        all.sort();
        all
    }
}

fn side(random: &mut Random) -> usize {
    match random.below(8) {
        0 => random.within(1, 4),
        1..5 => random.within(1, 40),
        5 | 6 => random.within(1, 130),
        _ => random.within(1, 700),
    }
}

// PNG

struct Packed {
    out: Vec<u8>,
    held: u64,
    count: usize,
}

impl Packed {
    /// The lowest bit first.
    fn bits(&mut self, bits: usize, count: usize) {
        self.held |= (bits as u64) << self.count;
        self.count += count;
        while self.count >= 8 {
            self.out.push(self.held as u8);
            self.held >>= 8;
            self.count -= 8;
        }
    }
    /// The highest bit first.
    fn code(&mut self, (code, count): (usize, usize)) {
        assert!(count > 0);
        (0..count).rev().for_each(|at| self.bits(code >> at & 1, 1));
    }
    fn fill(&mut self) {
        if self.count > 0 {
            self.bits(0, 8 - self.count);
        }
    }
}

/// From the length of each symbol's code to the codes.
fn codes(lengths: &[usize]) -> Vec<(usize, usize)> {
    let (mut code, mut out) = (0, vec![(0, 0); lengths.len()]);
    for length in 1..=16 {
        for (symbol, _) in lengths.iter().enumerate().filter(|(_, one)| **one == length) {
            out[symbol] = (code, length);
            code += 1;
        }
        code <<= 1;
    }
    out
}

/// A code for the symbols that are used, and maybe for some others.
fn code_for(random: &mut Random, used: &[bool], longest: usize) -> Vec<usize> {
    let mut symbols: Vec<usize> = (0..used.len()).filter(|&symbol| used[symbol] || random.once(9)).collect();
    if symbols.is_empty() {
        symbols.push(0);
    }
    for at in (1..symbols.len()).rev() {
        symbols.swap(at, random.below(at + 1));
    }
    let mut lengths = vec![0; used.len()];
    symbols.iter().zip(random.lengths(symbols.len(), longest)).for_each(|(&symbol, length)| lengths[symbol] = length);
    lengths
}

enum Token {
    Byte(u8),
    Copy(usize, usize),
}

const LENGTHS: [usize; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const DISTANCES: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];

fn length_code(length: usize) -> (usize, usize, usize) {
    let at = LENGTHS.iter().rposition(|&base| base <= length).unwrap();
    (at + 257, length - LENGTHS[at], if at < 8 || at == 28 { 0 } else { (at - 4) / 4 })
}

fn distance_code(distance: usize) -> (usize, usize, usize) {
    let at = DISTANCES.iter().rposition(|&base| base <= distance).unwrap();
    (at, distance - DISTANCES[at], if at < 4 { 0 } else { (at - 2) / 2 })
}

fn deflate(random: &mut Random, raw: &[u8], row: usize) -> Vec<u8> {
    let mut to = Packed { out: Vec::new(), held: 0, count: 0 };
    let mut at = 0;
    loop {
        let length = match random.below(4) {
            0 => random.below(20),
            1 => random.below(3000),
            _ => raw.len(),
        };
        let end = raw.len().min(at + length.min(60000));
        let last = end == raw.len() && !random.once(4);
        to.bits(last as usize, 1);
        let kind = random.below(5);
        if kind == 0 {
            to.bits(0, 2);
            to.fill();
            let length = (end - at) as u16;
            to.out.extend(length.to_le_bytes().into_iter().chain((!length).to_le_bytes()));
            to.out.extend(&raw[at..end]);
            at = end;
            if last {
                break;
            }
            continue;
        }
        let mut tokens = Vec::new();
        while at < end {
            let back = match random.below(4) {
                0 => random.within(1, 4),
                1 => row,
                2 => random.within(1, 300),
                _ => random.within(1, 32768),
            };
            let most = 258.min(end - at);
            let same = |back: usize| (0..most).take_while(|&on| raw[at + on - back] == raw[at + on]).count();
            let length = if back <= at { same(back) } else { 0 };
            if length >= 3 {
                let length = if random.once(5) { random.within(3, length) } else { length };
                tokens.push(Token::Copy(length, back));
                at += length;
            } else {
                tokens.push(Token::Byte(raw[at]));
                at += 1;
            }
        }
        let (lengths, distances) = if kind == 1 {
            to.bits(1, 2);
            let of = |symbol| if symbol < 144 { 8 } else if symbol < 256 { 9 } else if symbol < 280 { 7 } else { 8 };
            ((0..288).map(of).collect(), vec![5; 32])
        } else {
            to.bits(2, 2);
            let (mut used, mut far) = (vec![false; 286], vec![false; 30]);
            used[256] = true;
            for token in &tokens {
                match *token {
                    Token::Byte(byte) => used[byte as usize] = true,
                    Token::Copy(length, distance) => {
                        used[length_code(length).0] = true;
                        far[distance_code(distance).0] = true;
                    }
                }
            }
            let (lengths, distances) = (code_for(random, &used, 15), code_for(random, &far, 15));
            put_codes(random, &mut to, &lengths, &distances);
            (lengths, distances)
        };
        let (lengths, distances) = (codes(&lengths), codes(&distances));
        for token in tokens {
            match token {
                Token::Byte(byte) => to.code(lengths[byte as usize]),
                Token::Copy(length, distance) => {
                    let (symbol, more, count) = length_code(length);
                    to.code(lengths[symbol]);
                    to.bits(more, count);
                    let (symbol, more, count) = distance_code(distance);
                    to.code(distances[symbol]);
                    to.bits(more, count);
                }
            }
        }
        to.code(lengths[256]);
        if last {
            break;
        }
    }
    to.fill();
    to.out
}

fn put_codes(random: &mut Random, to: &mut Packed, lengths: &[usize], distances: &[usize]) {
    let cut = |all: &[usize], least: usize| all.iter().rposition(|&one| one > 0).map_or(least, |at| least.max(at + 1));
    let (some, far) = (cut(lengths, 257), cut(distances, 1));
    let all: Vec<usize> = lengths[..some].iter().chain(&distances[..far]).copied().collect();
    let (mut at, mut parts) = (0, Vec::new());
    while at < all.len() {
        let same = all[at..].iter().take_while(|&&one| one == all[at]).count();
        if all[at] == 0 && same >= 11 && !random.once(5) {
            let times = same.min(138);
            parts.push((18, times - 11, 7));
            at += times;
        } else if all[at] == 0 && same >= 3 && !random.once(5) {
            let times = same.min(10);
            parts.push((17, times - 3, 3));
            at += times;
        } else if at > 0 && all[at - 1] == all[at] && same >= 3 {
            let times = same.min(6);
            parts.push((16, times - 3, 2));
            at += times;
        } else {
            parts.push((all[at], 0, 0));
            at += 1;
        }
    }
    let mut used = vec![false; 19];
    parts.iter().for_each(|part| used[part.0] = true);
    let of = code_for(random, &used, 7);
    to.bits(some - 257, 5);
    to.bits(far - 1, 5);
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let given = ORDER.iter().rposition(|&place| of[place] > 0).unwrap().max(3) + 1;
    to.bits(given - 4, 4);
    ORDER[..given].iter().for_each(|&place| to.bits(of[place], 3));
    let of = codes(&of);
    for (symbol, more, count) in parts {
        to.code(of[symbol]);
        to.bits(more, count);
    }
}

fn chunk(to: &mut Vec<u8>, name: &[u8; 4], data: &[u8]) {
    to.extend((data.len() as u32).to_be_bytes());
    to.extend(name);
    to.extend(data);
    // Nobody looks at the checksum.
    to.extend([1, 2, 3, 4]);
}

fn make_png(random: &mut Random) -> Vec<u8> {
    let (width, height) = (side(random), side(random));
    make_png_of(random, width, height)
}

fn make_png_of(random: &mut Random, width: usize, height: usize) -> Vec<u8> {
    let color = random.pick(&[0u8, 2, 2, 3, 3, 4, 6]);
    let usual: &[usize] = match color {
        0 => &[1, 2, 4, 8, 16],
        3 => &[1, 2, 4, 8],
        _ => &[8, 16],
    };
    // The original also reads depths that the format doesn't have.
    let depth = if color != 3 && random.once(12) { random.pick(&[1, 2, 4]) } else { random.pick(usual) };
    let samples = [1, 1, 3, 1, 2, 3, 4][color as usize];
    let interlaced = random.once(3);
    let is_bare = random.once(20);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    if is_bare {
        chunk(&mut out, b"CgBI", &[0, 0, 0, 0]);
    }
    let mut header = Vec::new();
    header.extend((width as u32).to_be_bytes());
    header.extend((height as u32).to_be_bytes());
    header.extend([depth as u8, color, 0, 0, interlaced as u8]);
    chunk(&mut out, b"IHDR", &header);
    if random.once(4) {
        let text: Vec<u8> = (0..random.below(50)).map(|_| random.next() as u8).collect();
        chunk(&mut out, b"tEXt", &text);
    }
    let colors = if random.once(6) { random.within(1, 256) } else { 1 << depth.min(8) };
    if color == 3 || random.once(20) {
        let palette: Vec<u8> = (0..colors * 3).map(|_| random.next() as u8).collect();
        chunk(&mut out, b"PLTE", &palette);
    }
    if random.once(3) {
        let length = if color == 3 { random.within(0, colors) } else { samples * 2 };
        // With opacity in each pixel, this is refused.
        if samples % 2 == 1 || random.once(10) {
            let keys: Vec<u8> = (0..length).map(|_| random.next() as u8).collect();
            chunk(&mut out, b"tRNS", &keys);
        }
    }
    let mut passes = vec![(width, height)];
    if interlaced {
        let of = |size: usize, first: usize, step: usize| (size + step - 1 - first) / step;
        let starts = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];
        passes = starts.iter().map(|&(x, y, across, down)| (of(width, x, across), of(height, y, down))).collect();
    }
    let kind = random.below(4);
    let mut raw = Vec::new();
    for (width, height) in passes {
        if width == 0 || height == 0 {
            continue;
        }
        for y in 0..height {
            raw.push(random.below(5) as u8);
            for x in 0..(width * samples * depth).div_ceil(8) {
                raw.push(match kind {
                    0 => random.next() as u8,
                    1 => (x / 5 + y / 3) as u8,
                    2 => random.pick(&[0, 0, 0, 255, 1]),
                    _ => 0,
                });
            }
        }
    }
    // Too few pixels are refused, and too many aren't.
    match random.below(30) {
        0 => raw.truncate(raw.len() - 1),
        1 => raw.extend([0; 9]),
        _ => {}
    }
    let mut data = if is_bare { Vec::new() } else { random.pick(&[[0x78, 0x9c], [0x78, 0x01], [0x08, 0x1d]]).to_vec() };
    data.extend(deflate(random, &raw, (width * samples * depth).div_ceil(8) + 1));
    data.extend([9, 9, 9, 9]);
    while !data.is_empty() {
        let part = if random.once(3) { random.within(0, data.len()) } else { data.len() };
        let rest = data.split_off(part);
        chunk(&mut out, b"IDAT", &data);
        data = rest;
        if random.once(20) {
            chunk(&mut out, b"PLTE", &[7; 30]);
        }
    }
    chunk(&mut out, b"IEND", &[]);
    out
}

// JPEG

struct Plane {
    id: u8,
    across: usize,
    down: usize,
    table: u8,
    /// Blocks in a row, with whole units.
    stride: usize,
    /// Blocks that belong to the image.
    columns: usize,
    rows: usize,
    /// In the order of the zigzag.
    blocks: Vec<[i32; 64]>,
}

/// One scan: its planes, the first and last coefficient, the bit before and the bit that it gives.
#[derive(Clone)]
struct Scan {
    planes: Vec<usize>,
    start: usize,
    end: usize,
    high: usize,
    low: usize,
}

/// What is written in a scan, before there are codes.
enum Item {
    /// Which code, the symbol, and bits after it.
    Symbol(usize, u8, usize, usize),
    Bits(usize, usize),
    Restart,
}

fn size_of(number: i32) -> usize {
    (32 - number.unsigned_abs().leading_zeros()) as usize
}

/// The bits after the symbol of a number.
fn rest_of(number: i32, size: usize) -> usize {
    (if number < 0 { number + (1 << size) - 1 } else { number }) as usize
}

struct Writer {
    items: Vec<Item>,
    empty: usize,
    /// Bits for the coefficients that weren't 0 before, in the blocks that count as empty.
    held: Vec<usize>,
}

impl Writer {
    fn flush(&mut self, code: usize) {
        if self.empty > 0 {
            let size = self.empty.ilog2() as usize;
            self.items.push(Item::Symbol(code, (size << 4) as u8, self.empty - (1 << size), size));
            self.empty = 0;
        }
        self.items.extend(self.held.drain(..).map(|bit| Item::Bits(bit, 1)));
    }
    fn low(&mut self, code: usize, difference: i32) {
        let size = size_of(difference);
        self.items.push(Item::Symbol(code, size as u8, rest_of(difference, size), size));
    }
    /// The coefficients that aren't 0, and the zeros before each.
    fn high(&mut self, code: usize, block: &[i32], is_whole: bool) {
        let mut zeros = 0;
        for &value in block {
            if value == 0 {
                zeros += 1;
                continue;
            }
            self.flush(code);
            while zeros > 15 {
                self.items.push(Item::Symbol(code, 0xf0, 0, 0));
                zeros -= 16;
            }
            let size = size_of(value);
            self.items.push(Item::Symbol(code, (zeros << 4 | size) as u8, rest_of(value, size), size));
            zeros = 0;
        }
        if zeros > 0 {
            self.empty += 1;
            if is_whole || self.empty == 0x7fff {
                self.flush(code);
            }
        }
    }
    fn refine(&mut self, code: usize, block: &[i32], low: usize) {
        let sizes: Vec<usize> = block.iter().map(|value| value.unsigned_abs() as usize >> low).collect();
        let last = sizes.iter().rposition(|&size| size == 1);
        let (mut zeros, mut held) = (0, Vec::new());
        for (at, &size) in sizes.iter().enumerate() {
            if size == 0 {
                zeros += 1;
                continue;
            }
            while zeros > 15 && last.is_some_and(|last| at <= last) {
                self.flush(code);
                self.items.push(Item::Symbol(code, 0xf0, 0, 0));
                self.items.extend(held.drain(..).map(|bit| Item::Bits(bit, 1)));
                zeros -= 16;
            }
            if size > 1 {
                held.push(size & 1);
                continue;
            }
            self.flush(code);
            self.items.push(Item::Symbol(code, (zeros << 4 | 1) as u8, (block[at] > 0) as usize, 1));
            self.items.extend(held.drain(..).map(|bit| Item::Bits(bit, 1)));
            zeros = 0;
        }
        if zeros > 0 || !held.is_empty() {
            self.empty += 1;
            self.held.extend(held);
            if self.empty == 0x7fff || self.held.len() > 900 {
                self.flush(code);
            }
        }
    }
}

struct Stuffed {
    out: Vec<u8>,
    held: u32,
    count: usize,
}

impl Stuffed {
    fn bits(&mut self, bits: usize, count: usize) {
        for at in (0..count).rev() {
            self.held = self.held << 1 | (bits >> at & 1) as u32;
            self.count += 1;
            if self.count == 8 {
                self.out.push(self.held as u8);
                if self.held as u8 == 0xff {
                    self.out.push(0);
                }
                (self.held, self.count) = (0, 0);
            }
        }
    }
    fn fill(&mut self) {
        while self.count > 0 {
            self.bits(1, 1);
        }
    }
}

fn segment(to: &mut Vec<u8>, random: &mut Random, marker: u8, data: &[u8]) {
    if random.once(30) {
        to.extend([0xff, 0xff]);
    }
    to.extend([0xff, marker]);
    to.extend((data.len() as u16 + 2).to_be_bytes());
    to.extend(data);
}

fn extras(to: &mut Vec<u8>, random: &mut Random) {
    if random.once(3) {
        segment(to, random, 0xe0, b"JFIF\0\x01\x02\0\0\x01\0\x01\0\0");
    }
    if random.once(4) {
        let colors = random.pick(&[0, 0, 1]);
        segment(to, random, 0xee, &[b'A', b'd', b'o', b'b', b'e', 0, 100, 0, 0, 0, 0, colors]);
    }
    if random.once(6) {
        let text: Vec<u8> = (0..random.below(40)).map(|_| random.next() as u8).collect();
        let marker = random.pick(&[0xfe, 0xe1, 0xe2, 0xed]);
        segment(to, random, marker, &text);
    }
}

fn tables(to: &mut Vec<u8>, random: &mut Random, which: &[u8]) {
    for &table in which {
        let wide = random.once(8);
        let most = match random.below(4) {
            0 => 1,
            1 | 2 => 40,
            _ => 255,
        };
        let mut data = vec![(wide as u8) << 4 | table];
        for _ in 0..64 {
            if wide {
                let by = if random.once(9) { random.within(1, 65535) } else { random.within(1, 400) };
                data.extend((by as u16).to_be_bytes());
            } else {
                data.push(random.within(1, most) as u8);
            }
        }
        segment(to, random, 0xdb, &data);
    }
}

fn make_jpeg(random: &mut Random) -> Vec<u8> {
    let (width, height) = (side(random), side(random));
    make_jpeg_of(random, width, height)
}

fn make_jpeg_of(random: &mut Random, width: usize, height: usize) -> Vec<u8> {
    let count = random.pick(&[1, 3, 3, 3]);
    let progressive = random.once(2);
    let ids = match random.below(8) {
        0 => [b'R', b'G', b'B'],
        1 => [0, 1, 2],
        2 => [7, 200, 3],
        _ => [1, 2, 3],
    };
    let scale = |random: &mut Random| match random.below(12) {
        0 => (random.within(1, 4), random.within(1, 4)),
        1 => (4, random.pick(&[1, 2, 4])),
        2 | 3 => (1, 2),
        4 | 5 => (2, 1),
        6..9 => (2, 2),
        _ => (1, 1),
    };
    let mut scales: Vec<(usize, usize)> = (0..count).map(|_| (1, 1)).collect();
    scales[0] = scale(random);
    if random.once(5) {
        scales = (0..count).map(|_| scale(random)).collect();
    }
    let most = scales.iter().fold((1, 1), |most, one| (most.0.max(one.0), most.1.max(one.1)));
    let units = (width.div_ceil(most.0 * 8), height.div_ceil(most.1 * 8));
    let fullness = random.pick(&[0, 1, 3, 12, 63]);
    let largest = random.pick(&[1, 3, 30, 300, 1023]);
    let mut planes = Vec::new();
    for (&(across, down), id) in scales.iter().zip(ids) {
        let mut level = 0i32;
        let mut block = || {
            let mut block = [0i32; 64];
            level = (level + random.below(41) as i32 - 20).clamp(-1000, 1000);
            if random.once(20) {
                level = random.below(2000) as i32 - 1000;
            }
            block[0] = level;
            for _ in 0..random.below(fullness + 1) {
                let at = if random.once(4) { random.within(1, 63) } else { random.within(1, 12) };
                block[at] = random.below(2 * largest + 1) as i32 - largest as i32;
            }
            block
        };
        planes.push(Plane {
            id,
            across,
            down,
            table: 0,
            stride: units.0 * across,
            columns: (width * across).div_ceil(most.0).div_ceil(8),
            rows: (height * down).div_ceil(most.1).div_ceil(8),
            blocks: (0..units.0 * across * units.1 * down).map(|_| block()).collect(),
        });
        planes.last_mut().unwrap().table = random.below(4) as u8;
    }
    let scans = if progressive { parts(random, count) } else { wholes(random, count) };
    let is_single = !progressive && scans.len() == 1;

    let mut out = vec![0xff, 0xd8];
    extras(&mut out, random);
    let mut used: Vec<u8> = planes.iter().map(|plane| plane.table).collect();
    used.sort();
    used.dedup();
    tables(&mut out, random, &used);
    let mut frame = vec![8];
    frame.extend((height as u16).to_be_bytes().into_iter().chain((width as u16).to_be_bytes()));
    frame.push(count as u8);
    for plane in &planes {
        frame.extend([plane.id, (plane.across << 4 | plane.down) as u8, plane.table]);
    }
    let marker = if progressive { 0xc2 } else { random.pick(&[0xc0, 0xc0, 0xc1]) };
    segment(&mut out, random, marker, &frame);
    extras(&mut out, random);
    let mut restart = 0;
    for scan in scans {
        if random.once(4) {
            restart = match random.below(4) {
                0 => 0,
                1 => 1,
                2 => random.within(1, 12),
                _ => random.within(1, 65535),
            };
            segment(&mut out, random, 0xdd, &(restart as u16).to_be_bytes());
        }
        if random.once(12) {
            tables(&mut out, random, &used[..1]);
        }
        // Which codes each plane has: the low ones first, then the high ones.
        let choice: Vec<(usize, usize)> = (0..count).map(|_| (random.below(4), 4 + random.below(4))).collect();
        let items = items(&planes, &scan, &choice, progressive, restart);
        let mut symbols = vec![vec![false; 256]; 8];
        for item in &items {
            if let Item::Symbol(code, symbol, ..) = item {
                symbols[*code][*symbol as usize] = true;
            }
        }
        // Every code that a scan names has to be there.
        for &plane in &scan.planes {
            let (low, high) = choice[plane];
            if scan.start == 0 && scan.high == 0 && !symbols[low].contains(&true) {
                symbols[low][0] = true;
            }
            if scan.end > 0 && !symbols[high].contains(&true) {
                symbols[high][0] = true;
            }
        }
        let mut found = vec![Vec::new(); 8];
        for (which, symbols) in symbols.iter().enumerate().filter(|(_, symbols)| symbols.contains(&true)) {
            let (values, lengths) = jpeg_code(random, symbols);
            let mut data = vec![((which / 4) << 4 | which % 4) as u8];
            data.extend((1..=16).map(|length| lengths.iter().filter(|&&one| one == length).count() as u8));
            data.extend(&values);
            segment(&mut out, random, 0xc4, &data);
            let of = codes(&lengths);
            found[which] = vec![(0, 0); 256];
            values.iter().zip(of).for_each(|(&value, code)| found[which][value as usize] = code);
        }
        let mut header = vec![scan.planes.len() as u8];
        for &plane in &scan.planes {
            header.extend([planes[plane].id, (choice[plane].0 << 4 | (choice[plane].1 - 4)) as u8]);
        }
        header.extend([scan.start as u8, scan.end as u8, (scan.high << 4 | scan.low) as u8]);
        segment(&mut out, random, 0xda, &header);
        let mut to = Stuffed { out: Vec::new(), held: 0, count: 0 };
        let mut restarts = 0;
        for item in &items {
            match *item {
                Item::Symbol(which, symbol, more, size) => {
                    let (code, length) = found[which][symbol as usize];
                    to.bits(code, length);
                    to.bits(more, size);
                }
                Item::Bits(bits, count) => to.bits(bits, count),
                Item::Restart => {
                    to.fill();
                    to.out.extend([0xff, 0xd0 | restarts]);
                    restarts = (restarts + 1) & 7;
                }
            }
        }
        to.fill();
        if is_single && random.once(8) {
            to.out.extend([0xff, 0]);
        }
        out.extend(to.out);
        if random.once(20) {
            segment(&mut out, random, 0xdc, &(height as u16).to_be_bytes());
        }
        if random.once(20) {
            extras(&mut out, random);
        }
    }
    out.extend([0xff, 0xd9]);
    if random.once(10) {
        out.extend([1, 2, 0xff, 0xda, 3]);
    }
    out
}

/// The symbols in the order of their codes, and the lengths of these. The code that has only ones stays free.
fn jpeg_code(random: &mut Random, used: &[bool]) -> (Vec<u8>, Vec<usize>) {
    let all = random.once(40);
    let mut symbols: Vec<u8> = (0..=255u8).filter(|&symbol| used[symbol as usize] || all || random.once(20)).collect();
    for at in (1..symbols.len()).rev() {
        symbols.swap(at, random.below(at + 1));
    }
    let mut lengths = if symbols.len() == 256 && random.once(2) {
        // The 256th code has nine bits. The original has no place for it in its table.
        [vec![8], vec![9; 256]].concat()
    } else {
        random.lengths(symbols.len() + 1, 16)
    };
    lengths.pop();
    (symbols, lengths)
}

/// The scans of a sequential JPEG: all planes at once, or some of them alone.
fn wholes(random: &mut Random, count: usize) -> Vec<Scan> {
    let whole = |planes| Scan { planes, start: 0, end: 63, high: 0, low: 0 };
    match random.below(6) {
        0 => (0..count).rev().map(|plane| whole(vec![plane])).collect(),
        1 if count == 3 => vec![whole(vec![0]), whole(vec![2, 1])],
        _ => vec![whole((0..count).collect())],
    }
}

/// The scans of a progressive JPEG.
fn parts(random: &mut Random, count: usize) -> Vec<Scan> {
    let mut waiting: Vec<Vec<Scan>> = Vec::new();
    let mut steps = |random: &mut Random, planes: Vec<usize>, start, end| {
        let first = if random.once(8) { random.below(12) } else { random.below(3) };
        let mut all = vec![Scan { planes: planes.clone(), start, end, high: 0, low: first }];
        all.extend((0..first).rev().map(|low| Scan { planes: planes.clone(), start, end, high: low + 1, low }));
        // The last bits may be missing.
        if random.once(10) {
            all.truncate(random.within(1, all.len()));
        }
        all
    };
    let mut out = Vec::new();
    let mut low = Vec::new();
    if random.once(4) {
        (0..count).for_each(|plane| low.push(steps(random, vec![plane], 0, 0)));
    } else {
        low.push(steps(random, (0..count).collect(), 0, 0));
    }
    for mut all in low {
        out.push(all.remove(0));
        waiting.push(all);
    }
    for plane in 0..count {
        let mut start = 1;
        while start < 64 {
            let end = if random.once(2) { 63 } else { random.within(start, 63) };
            if !random.once(10) {
                waiting.push(steps(random, vec![plane], start, end));
            }
            start = end + 1;
        }
    }
    waiting.retain(|all| !all.is_empty());
    while !waiting.is_empty() {
        let which = random.below(waiting.len());
        out.push(waiting[which].remove(0));
        if waiting[which].is_empty() {
            waiting.remove(which);
        }
    }
    out
}

fn items(planes: &[Plane], scan: &Scan, choice: &[(usize, usize)], progressive: bool, restart: usize) -> Vec<Item> {
    // Each unit is a list of blocks.
    let mut units: Vec<Vec<(usize, usize)>> = Vec::new();
    if let [plane] = scan.planes[..] {
        let one = &planes[plane];
        units.extend((0..one.rows * one.columns).map(|at| {
            vec![(plane, at / one.columns * one.stride + at % one.columns)]
        }));
    } else {
        let first = &planes[0];
        let (across, all) = (first.stride / first.across, first.blocks.len() / (first.across * first.down));
        for unit in 0..all {
            let (column, row) = (unit % across, unit / across);
            let of = |&plane: &usize| {
                let one = &planes[plane];
                let (across, down) = (one.across, one.down);
                (0..across * down).map(move |at| {
                    (plane, (row * down + at / across) * one.stride + column * across + at % across)
                })
            };
            units.push(scan.planes.iter().flat_map(of).collect());
        }
    }
    let mut writer = Writer { items: Vec::new(), empty: 0, held: Vec::new() };
    let mut before = [0; 3];
    let last_code = choice[scan.planes[0]].1;
    for (number, unit) in units.iter().enumerate() {
        if restart > 0 && number > 0 && number % restart == 0 {
            writer.flush(last_code);
            writer.items.push(Item::Restart);
            before = [0; 3];
        }
        for &(plane, at) in unit {
            let (block, (low, high)) = (&planes[plane].blocks[at], choice[plane]);
            if scan.start == 0 && scan.high == 0 {
                let value = block[0] >> scan.low;
                writer.low(low, value - before[plane]);
                before[plane] = value;
            } else if scan.start == 0 {
                writer.items.push(Item::Bits((block[0] >> scan.low & 1) as usize, 1));
            }
            if scan.end > 0 && scan.high == 0 {
                let cut = |value: &i32| value.signum() * (value.abs() >> scan.low);
                let values: Vec<i32> = block[scan.start.max(1)..=scan.end].iter().map(cut).collect();
                writer.high(high, &values, !progressive);
            } else if scan.end > 0 {
                writer.refine(high, &block[scan.start..=scan.end], scan.low);
            }
        }
    }
    writer.flush(last_code);
    writer.items
}

/// Changes a file in a few places, or cuts it.
fn damage(random: &mut Random, file: &mut Vec<u8>) {
    for _ in 0..random.within(1, 3) {
        if file.is_empty() {
            return;
        }
        // Near the start are the headers.
        let near = if random.once(2) { file.len() } else { file.len().min(700) };
        let at = random.below(near);
        match random.below(8) {
            0 => file.truncate(at),
            1 => {
                file.remove(at);
            }
            2 => file.insert(at, random.next() as u8),
            3 => file[at] = random.pick(&[0, 1, 0xff, 0x7f, 0x80]),
            4 => file[at] ^= 1 << random.below(8),
            5 => {
                let kind = random.pick(&[0, 0xc0, 0xc2, 0xc4, 0xd0, 0xd1, 0xd7, 0xd9, 0xda, 0xdb, 0xdc, 0xdd]);
                file.splice(at..at, [0xff, kind]);
            }
            6 => {
                // The same part twice, or another one in its place.
                let end = file.len().min(at + random.within(1, 60));
                let part = file[at..end].to_vec();
                let to = random.below(file.len());
                file.splice(to..to, part);
            }
            _ => file[at] = random.next() as u8,
        }
    }
}
