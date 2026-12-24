//! Tries on one GPU whether the kernels for packed weights give the same bytes as those for plain ones, with the real
//! matrices of a pack:
//!
//! `both_ways PACK [--rounds N]`
//!
//! These are the matrices that ds41-fast doesn't multiply packed if eight rows of them have too many extra exponents,
//! for up to 16 rows: the index's `wq_b`, the shared experts' `w2`, and the drafter's `wq_b`, of which it takes the
//! part of the pack's rank. It takes those that it finds, so a pack may have only some of them, and needs nothing else.
//!
//! It loads the pack as the mover does, packs each matrix with the mover's code, and launches both kernels with rows
//! that look like chance. All blocks of a launch run as they do in the mover. A line names each matrix, its words of
//! extra exponents, and where the results differ, if they do.
//!
//! Then it takes the time, `N` rounds (40) for each kind and number of rows. A round goes through all matrices of the
//! kind, so that a matrix is hardly in the cache any more when its turn comes again, as between two passes.
//!
//! The last line is `PASS` or `FAIL`, and it ends with 0 or 1.

use cuda_core::{IntoResult, sys};
use mover::check;
use mover::device::{Device, Side, Stream};
use mover::error::{During, Error, Result};
use mover::kernels::{Kernels, On};
use mover::memory::{Buffer, Fixed, Plain};
use mover::model::{CHOOSERS, DRAFT_LAYERS, HEAD_WIDTH, HIDDEN, INNER, LAYERS, QUERY, RANKS, SCALED};
use mover::pack::{self, Kind, Pack};
use mover::packed::Packed;
use mover::ring::Ring;
use mover::weights::Fp8;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "both_ways PACK [--rounds N]";
/// The heads' numbers in a row of the index, of a rank's part of the drafter, and what is there of all ranks.
const INDEX: usize = 4096;
const INDEX_HEAD: usize = 128;
const OWN: usize = 8192;
/// The fewest and the most rows for each kernel.
const ROWS: [usize; 4] = [1, 8, 9, 16];
const MOST: usize = 16;
/// Rooms for extra exponents, as the mover has them.
const ROOMS: [usize; 4] = [264, 456, 648, 1288];
const SHARED_ROOMS: [usize; 3] = [232, 328, 584];

/// No kernel here sends anything.
struct Nobody;
impl Ring for Nobody {}

#[derive(Clone, Copy, PartialEq)]
enum What {
    Index,
    Shared,
    Draft,
}

impl What {
    const ALL: [Self; 3] = [Self::Index, Self::Shared, Self::Draft];

    fn name(self) -> &'static str {
        match self {
            Self::Index => "indexer.wq_b",
            Self::Shared => "shared_experts.w2",
            Self::Draft => "the drafter's wq_b",
        }
    }

    fn places(self) -> Vec<String> {
        match self {
            Self::Index => CHOOSERS.iter().map(|layer| format!("layers.{layer}.attn.indexer.wq_b")).collect(),
            Self::Shared => (0..LAYERS).map(|layer| format!("layers.{layer}.ffn.shared_experts.w2")).collect(),
            Self::Draft => (0..DRAFT_LAYERS).map(|layer| format!("mtp.{layer}.attn.wq_b")).collect(),
        }
    }

    /// The rows and columns that are multiplied.
    fn sizes(self) -> (usize, usize) {
        match self {
            Self::Index => (INDEX, QUERY),
            Self::Shared => (HIDDEN, INNER),
            Self::Draft => (OWN, QUERY),
        }
    }

    /// The bytes of a result.
    fn wide(self) -> usize {
        if self == Self::Shared { 4 } else { 2 }
    }
}

struct Matrix {
    name: String,
    plain: Fp8,
    packed: Packed,
}

/// Rows that are multiplied, and where the results go.
struct Rows {
    codes: Fixed<u8>,
    scales: Fixed<u8>,
    positions: Fixed<i32>,
    speeds: Fixed<f32>,
    made: [Buffer<u8>; 2],
}

/// The kernels for a number of rows, and how many of their blocks the driver lets run at once on a processor.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    Plain,
    Packed,
}

struct Tries<'a> {
    on: On<'a>,
    device: &'a Device,
    rows: Rows,
}

/// Numbers on the GPU that never change again.
fn fixed<T: Plain>(device: &Device, name: &str, values: &[T]) -> Result<Fixed<T>> {
    let mut buffer = device.zeros(name, values.len())?;
    device.put_now(&mut buffer, 0, values)?;
    device.settle()?;
    buffer.fix()
}

/// Numbers that look like chance.
struct Chance(u64);

impl Chance {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32
    }
}

impl Rows {
    fn new(device: &Device) -> Result<Self> {
        let mut chance = Chance(0x9e37_79b9_7f4a_7c15);
        // No number is a NaN. The scales are between 2^-9 and 2^6.
        let code = |chance: &mut Chance| match chance.next() as u8 {
            code if code & 0x7f == 0x7f => code & 0xfe,
            code => code,
        };
        let codes: Vec<u8> = (0..MOST * QUERY).map(|_| code(&mut chance)).collect();
        let scales: Vec<u8> = (0..MOST * QUERY / SCALED).map(|_| 118 + (chance.next() % 16) as u8).collect();
        let positions: Vec<i32> = (0..MOST).map(|_| (chance.next() % 300_000) as i32).collect();
        let speeds: Vec<f32> = (0..32).map(|at| 10000f32.powf(-(at as f32) / 32.0)).collect();
        let most = MOST * (OWN * 2).max(HIDDEN * 4);
        let rows = Self {
            codes: fixed(device, "codes", &codes)?,
            scales: fixed(device, "scales", &scales)?,
            positions: fixed(device, "positions", &positions)?,
            speeds: fixed(device, "speeds", &speeds)?,
            made: [device.zeros("made from plain", most)?, device.zeros("made from packed", most)?],
        };
        device.settle()?;
        Ok(rows)
    }
}

impl Tries<'_> {
    /// Launches one of the kernels, as the mover or ds41-fast does. The result is how many of its blocks run at once on
    /// a processor, if somebody asks.
    fn launch(&mut self, what: What, matrix: &Matrix, m: usize, way: Way, asks: bool) -> Result<u32> {
        let On { kernels, stream, .. } = self.on;
        let (n, k) = what.sizes();
        let Rows { codes, scales, positions, speeds, made } = &mut self.rows;
        let to = &mut made[usize::from(way == Way::Packed)];
        let (x, x_scale) = (stream.read(codes, ..m * k)?, stream.read(scales, ..m * k / SCALED)?);
        let to = stream.write(to, ..m * n * what.wide())?;
        let turns = (stream.read(positions, ..m)?, stream.read(speeds, ..)?);
        let (packed, plain) = (&matrix.packed, &matrix.plain);
        let mut at_once = 0;
        macro_rules! ask {
            ($shape:expr, $threads:expr, $bytes:expr) => {
                if asks {
                    at_once = $shape.function().max_active_blocks_per_multiprocessor($threads, $bytes)?;
                }
            };
        }
        macro_rules! plain {
            ($name:ident, $prepare:ident, [$wide:literal], $threads:literal $(, $more:expr)*) => {{
                let program = &kernels.streams.$name;
                let shape = kernels.two([n / $wide, 1], [$threads, 1], |shape| program.$prepare(shape))?;
                ask!(shape, $threads, 0);
                let columns = (k / SCALED) as u32;
                program.$name(
                    stream,
                    &*shape,
                    &*x.of()?,
                    &*x_scale.of()?,
                    &*stream.read(&plain.weight, ..)?.of()?,
                    &*stream.read(&plain.scale, ..)?.of()?,
                    &mut *to.of()?,
                    $($more,)*
                    m as u32,
                    n as u32,
                    columns,
                    0,
                    0,
                    columns,
                    columns,
                    0,
                    n as u32,
                    0,
                    0,
                    1,
                )?
            }};
        }
        macro_rules! packed {
            ($name:ident, $prepare:ident, $rooms:expr, $bf16:literal, $head:expr) => {{
                let room = $rooms.into_iter().find(|room| packed.most + 8 <= *room);
                let room = room.ok_or_else(|| Error::new("no room for the extra exponents"))? as u32;
                let program = &kernels.moe.$name;
                let shape =
                    kernels.two_sharing([n / 32, 1], [128, 1], 16 * room, |shape| program.$prepare(shape))?;
                ask!(shape, 128, 16 * room);
                let heads: usize = $head;
                let turns = |all: usize| if heads > 0 { ..all } else { ..0 };
                program.$name(
                    stream,
                    &*shape,
                    &*x.of()?,
                    &*x_scale,
                    &*stream.read(&packed.panels, ..)?,
                    &*stream.read(&packed.extra, ..)?,
                    &*stream.read(&packed.starts, ..)?,
                    &*stream.nothing()?,
                    &*stream.read(&packed.scales, ..)?,
                    packed.frequent,
                    k as u32,
                    1,
                    true,
                    &mut *to.of()?,
                    $bf16,
                    m as u32,
                    n as u32,
                    k as u32,
                    k as u32,
                    n as u32,
                    n as u32,
                    room,
                    false,
                    &*stream.nothing_mut::<u8>()?.shared()?,
                    &*stream.nothing_mut::<u8>()?.shared()?,
                    &*stream.nothing_mut::<u8>()?.shared()?,
                    &*stream.nothing_mut::<u8>()?.shared()?,
                    0,
                    0,
                    0,
                    false,
                    &*stream.read(positions, turns(m))?,
                    &*stream.read(speeds, turns(32))?,
                    heads as u32,
                    &mut *stream.nothing_mut()?,
                    &mut *stream.nothing_mut()?,
                    &*stream.nothing_mut::<u32>()?.shared()?,
                    &*stream.nothing_mut::<u32>()?.shared()?,
                )?
            }};
        }
        let dense = packed.most + 8 <= ROOMS[0];
        match (what, way) {
            (What::Index, Way::Plain) => {
                plain!(turned_16, prepare_turned_16, [32], 128, &*turns.0, &*turns.1, INDEX_HEAD as u32)
            }
            (What::Draft, Way::Plain) if m <= 8 => plain!(
                turned_8_wide_early, prepare_turned_8_wide_early, [32], 128, &*turns.0, &*turns.1, HEAD_WIDTH as u32
            ),
            (What::Draft, Way::Plain) => plain!(
                turned_16_wide_early, prepare_turned_16_wide_early, [32], 128, &*turns.0, &*turns.1, HEAD_WIDTH as u32
            ),
            (What::Shared, Way::Plain) if m <= 8 => {
                plain!(floats_8_by_6_early, prepare_floats_8_by_6_early, [16], 64)
            }
            (What::Shared, Way::Plain) => plain!(floats_16_by_6_early, prepare_floats_16_by_6_early, [16], 64),
            // This one has room for any matrix, in ds41-fast too.
            (What::Shared, Way::Packed) if m <= 8 => {
                let (program, room) = (&kernels.moe.apart_576, ((packed.most + 9) / 4 * 4) as u32);
                let shape = kernels.one_sharing(320, 64, 8 * room, |shape| program.prepare_apart_576(shape))?;
                ask!(shape, 64, 8 * room);
                program.apart_576(
                    stream,
                    &*shape,
                    &*x.of()?,
                    &*x_scale,
                    &*stream.read(&packed.panels, ..)?,
                    &*stream.read(&packed.extra, ..)?,
                    &*stream.read(&packed.starts, ..)?,
                    &*stream.read(&packed.scales, ..)?,
                    packed.frequent,
                    n as u32,
                    &mut *to.of()?,
                    m as u32,
                    room,
                    1,
                )?;
            }
            (What::Shared, Way::Packed) => {
                packed!(tide_16_odd_early, prepare_tide_16_odd_early, SHARED_ROOMS, false, 0)
            }
            (_, Way::Packed) => {
                let head = if what == What::Index { INDEX_HEAD } else { HEAD_WIDTH };
                match m {
                    ..=8 if dense => packed!(tide_8_dense_early, prepare_tide_8_dense_early, ROOMS, true, head),
                    ..=8 => packed!(tide_8_early, prepare_tide_8_early, ROOMS, true, head),
                    _ => packed!(tide_16_early, prepare_tide_16_early, ROOMS, true, head),
                }
            }
        }
        Ok(at_once)
    }

    /// Multiplies a matrix both ways. The result says where the bytes differ first, if they do.
    fn compare(&mut self, what: What, matrix: &Matrix, m: usize) -> Result<Option<String>> {
        // What a kernel leaves out would differ too.
        for (made, byte) in self.rows.made.iter_mut().zip([0x55, 0xaa]) {
            self.device.fill_now(made, .., byte)?;
        }
        self.device.settle()?;
        self.launch(what, matrix, m, Way::Plain, false)?;
        self.launch(what, matrix, m, Way::Packed, false)?;
        self.on.stream.finish()?;
        let bytes = m * what.sizes().0 * what.wide();
        let [plain, packed] = &self.rows.made;
        let (plain, packed) = (self.device.get_now(plain, ..)?, self.device.get_now(packed, ..)?);
        check!(plain[bytes..].iter().all(|&byte| byte == 0x55), "the kernel for plain weights writes too far");
        check!(packed[bytes..].iter().all(|&byte| byte == 0xaa), "the kernel for packed weights writes too far");
        let pairs = plain[..bytes].chunks(what.wide()).zip(packed[..bytes].chunks(what.wide()));
        let wrong: Vec<usize> = pairs.enumerate().filter(|(_, (a, b))| a != b).map(|(at, _)| at).collect();
        Ok(wrong.first().map(|&at| {
            let (row, column) = (at / what.sizes().0, at % what.sizes().0);
            format!("{} of {} differ, the first in row {row}, column {column}", wrong.len(), bytes / what.wide())
        }))
    }

    /// Microseconds of a launch, the middle one of some rounds.
    fn time(&mut self, what: What, matrices: &[Matrix], m: usize, rounds: usize) -> Result<[f64; 2]> {
        let mut times = [Vec::new(), Vec::new()];
        // The first round is thrown away.
        for round in 0..=rounds {
            for (way, times) in [Way::Plain, Way::Packed].into_iter().zip(&mut times) {
                let began = Instant::now();
                matrices.iter().try_for_each(|matrix| self.launch(what, matrix, m, way, false).map(drop))?;
                self.on.stream.finish()?;
                if round > 0 {
                    times.push(began.elapsed().as_secs_f64() * 1e6 / matrices.len() as f64);
                }
            }
        }
        Ok(times.map(|mut times| {
            times.sort_by(f64::total_cmp);
            times[times.len() / 2]
        }))
    }
}

/// A matrix of the pack, as `weights::fp8` and `drafter::products::Packs` take it.
fn find(pack: &Pack, on: On<'_>, what: What, name: &str) -> Result<Option<Matrix>> {
    if !pack.has(&format!("{name}.weight")) {
        return Ok(None);
    }
    let (n, k) = what.sizes();
    let (all, first) = if what == What::Draft { (n * RANKS, n * pack.rank) } else { (n, 0) };
    let mut weight: Fixed<u8> = pack.tensor(&format!("{name}.weight"), Kind::Fp8, &[all, k])?;
    let (mut scale, coded) = pack.scales(&format!("{name}.scale"), [all / SCALED, k / SCALED])?;
    let device = pack.device();
    if coded {
        let coded = device.get_now(&scale, ..)?;
        scale = fixed(device, name, &pack::rows(&coded, all / SCALED, k / SCALED)?)?;
    }
    if what == What::Draft {
        weight = weight.part(name, first * k..(first + n) * k)?;
        scale = scale.part(name, first / SCALED * k / SCALED..(first + n) / SCALED * k / SCALED)?;
    }
    let plain = Fp8 { weight, scale };
    let packed = Packed::new(device, on, name, &plain, k)?;
    Ok(Some(Matrix { name: name.into(), plain, packed }))
}

/// What the driver says of the GPU: the most shared memory of a block without asking for more, the most with that, all
/// of a processor, the processors, and the bytes of the cache.
fn numbers(device: &Device) -> Result<[i32; 5]> {
    device.context().bind_to_thread()?;
    let mut gpu = 0;
    // SAFETY: the context is current, and `gpu` is there to be written.
    unsafe { sys::cuCtxGetDevice(&mut gpu) }.result().during("ask for the GPU")?;
    let mut all = [0; 5];
    for (value, attribute) in all.iter_mut().zip([
        sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
        sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
        sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
    ]) {
        // SAFETY: `value` is there to be written.
        unsafe { sys::cuDeviceGetAttribute(value, attribute, gpu) }.result().during("ask for a number of the GPU")?;
    }
    Ok(all)
}

fn run(path: &str, rounds: usize) -> Result<bool> {
    let device = Device::new(None)?;
    let [block, asked, processor, processors, cache] = numbers(&device)?;
    println!("shared memory: {block} bytes for a block, {asked} if it asks for more, {processor} for a processor");
    println!("{processors} processors, and {cache} bytes of cache");
    let kernels = Kernels::load(&device)?;
    let side = Side::new(&device)?;
    let stream: Stream = device.stream("main", 0, false)?;
    let on = On { kernels: &kernels, stream: &stream, side: &side, ring: &Nobody };
    let began = Instant::now();
    let pack = Pack::load(&device, Path::new(path), false)?;
    println!("rank {} of {}, loaded in {:.1} s", pack.rank, pack.ranks, began.elapsed().as_secs_f64());
    check!(pack.ranks == RANKS, "the pack is for {} ranks", pack.ranks);
    let mut tries = Tries { on, device: &device, rows: Rows::new(&device)? };
    let (mut tried, mut bad) = (0, 0);
    for what in What::ALL {
        let found = what.places().iter().map(|name| find(&pack, on, what, name)).collect::<Result<Vec<_>>>()?;
        let matrices: Vec<Matrix> = found.into_iter().flatten().collect();
        println!("\n{}: {} matrices", what.name(), matrices.len());
        for matrix in &matrices {
            let mut said = String::new();
            for m in ROWS {
                tried += 1;
                if let Some(wrong) = tries.compare(what, matrix, m)? {
                    bad += 1;
                    said += &format!("; {m} rows: WRONG, {wrong}");
                }
            }
            let said = if said.is_empty() { ", the same bytes both ways" } else { &said };
            println!("{} {} words of extra exponents{said}", matrix.name, matrix.packed.most);
        }
        let Some(most) = matrices.iter().max_by_key(|matrix| matrix.packed.most) else { continue };
        for m in ROWS {
            let [plain, packed] = [Way::Plain, Way::Packed].map(|way| tries.launch(what, most, m, way, true));
            stream.finish()?;
            print!("{m} rows: {} blocks at once on a processor plain, {} packed", plain?, packed?);
            if rounds > 0 {
                let [plain, packed] = tries.time(what, &matrices, m, rounds)?;
                print!("; {plain:.1} us plain, {packed:.1} us packed");
            }
            println!();
        }
    }
    println!("\n{tried} products both ways, {bad} differ");
    Ok(tried > 0 && bad == 0)
}

fn main() -> ExitCode {
    let given: Vec<String> = std::env::args().skip(1).collect();
    let (path, rounds) = match given.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [path] => (path, Some(40)),
        [path, "--rounds", rounds] => (path, rounds.parse().ok()),
        _ => ("", None),
    };
    let done = rounds.ok_or_else(|| Error::new(USAGE)).and_then(|rounds| run(path, rounds));
    if let Err(error) = &done {
        println!("both_ways: {error}");
    }
    let good = matches!(done, Ok(true));
    println!("{}", if good { "PASS" } else { "FAIL" });
    if good { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
