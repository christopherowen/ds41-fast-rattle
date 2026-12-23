//! Compares `pictures` with the original on made-up images: PROGRAM SEED COUNT.
//!
//! original vision.rs: const VISION_PATCH_SIZE, const VISION_PATCH_DIM, const VISION_DOWNSAMPLE_RATIO
//! original vision.rs: const VISION_MAX_IMAGE_TOKENS, const VISION_MIN_PIXELS, const VISION_MAX_VIT_DIM
//! original vision.rs: const VISION_MAX_PATCHES, const MAX_RAW_IMAGE_BYTES, const MAX_IMAGE_DIM
//! original vision.rs: const MAX_IMAGE_PIXELS, const DECODE_MEM_BUDGET, struct ImageGridPlan
//! original vision.rs: const fn num_image_tokens, const fn ceil_div_u32, fn plan_image_grid_1214
//! original vision.rs: fn has_valid_png_or_jpeg_magic, fn decode_png_or_jpeg_rgb, fn py_round_even_u32
//! original vision.rs: fn pil_bicubic_filter, struct ResampleCoeffs1D, fn pil_precompute_bicubic_coeffs
//! original vision.rs: fn pil_resize_bicubic_rgb, fn resize_and_pad_rgb, fn pack_patches_f32
use pictures::decode::{Reason, Size, decode};
use pictures::prepare::{Wanted, prepare};
use std::collections::BTreeMap;
use std::ffi::c_int;
include!(env!("ORIGINAL"));
include!("pictures_make.rs");

unsafe extern "C" {
    static mut original_failed: c_int;
    fn original_state_bytes() -> c_int;
    fn ds41_img_info(data: *const u8, len: c_int, w: *mut c_int, h: *mut c_int, budget: usize) -> c_int;
    fn ds41_img_decode_rgb(data: *const u8, len: c_int, to: *mut u8, w: c_int, h: c_int, budget: usize) -> c_int;
}

/// What the original says. It has the size too if it could read the header.
fn original(raw: &[u8]) -> (Option<Size>, Result<Vec<u8>, Reason>) {
    let (mut width, mut height) = (0, 0);
    let known = unsafe { ds41_img_info(raw.as_ptr(), raw.len() as c_int, &mut width, &mut height, 2 << 20) };
    let size = (known != 0).then_some(Size { width: width as u32, height: height as u32 });
    unsafe { original_failed = 0 };
    let found = decode_png_or_jpeg_rgb(raw).map(|(.., pixels)| pixels).map_err(|text| match &text[..] {
        "empty image data" => Reason::Empty,
        "image payload too large" => Reason::TooLong,
        "image bytes are neither valid PNG nor valid JPEG" => Reason::Unknown,
        "failed to parse PNG/JPEG header" => Reason::Header,
        text if text.starts_with("failed to decode") => Reason::Damaged,
        text if text.starts_with("image dimension") || text.starts_with("image pixel count") => Reason::TooLarge,
        _ => panic!("{text}"),
    });
    (size, found)
}

/// The patches by the original's way, for any grid.
fn patches(pixels: &[u8], size: Size, rows: u32, columns: u32) -> Vec<f32> {
    let made = resize_and_pad_rgb(pixels, size.width, size.height, columns * 14, rows * 14);
    pack_patches_f32(&made, columns * 14, rows * 14, rows, columns)
}

fn ask(program: &str, requests: &[(Vec<u8>, Wanted)]) -> Vec<Vec<u8>> {
    use std::io::{Read, Write};
    let mut child = std::process::Command::new(program)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut to = child.stdin.take().unwrap();
    let mut from = child.stdout.take().unwrap();
    let mut answers = Vec::new();
    for (raw, wanted) in requests {
        let words = raw.len().div_ceil(4);
        let Wanted { image, rows, columns } = *wanted;
        for word in [1, 5 + words as u32, image.width, image.height, rows, columns, raw.len() as u32] {
            to.write_all(&word.to_le_bytes()).unwrap();
        }
        to.write_all(raw).unwrap();
        to.write_all(&[0; 3][..words * 4 - raw.len()]).unwrap();
        to.flush().unwrap();
        let mut head = [0; 8];
        from.read_exact(&mut head).unwrap();
        let count = u32::from_le_bytes(head[4..].try_into().unwrap());
        let mut answer = head[..4].to_vec();
        answer.resize(4 + count as usize * 4, 0);
        from.read_exact(&mut answer[4..]).unwrap();
        answers.push(answer);
    }
    drop(to);
    assert!(child.wait().unwrap().success());
    answers
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mut random, count) = (Random(args[2].parse().unwrap()), args[3].parse::<usize>().unwrap());
    assert_eq!(unsafe { original_state_bytes() } as u64, pictures::jpeg::STATE_BYTES, "the size of stbi__jpeg");
    let mut tally = BTreeMap::<String, usize>::new();
    let mut requests: Vec<(Vec<u8>, Wanted)> = Vec::new();
    let mut expected = Vec::new();
    for number in 0..count {
        let start = random.0;
        let is_png = random.once(2);
        let mut raw = if is_png { make_png(&mut random) } else { make_jpeg(&mut random) };
        let is_damaged = random.once(2);
        if is_damaged {
            damage(&mut random, &mut raw);
        }
        let (size, found) = original(&raw);
        let failed = unsafe { original_failed != 0 };
        let mine = decode(&raw, size.unwrap_or(Size { width: 1, height: 1 }));
        let name = match () {
            _ if is_png => "png",
            _ if raw.windows(2).any(|two| two == [0xff, 0xc2]) => "progressive jpeg",
            _ => "sequential jpeg",
        };
        let kind = format!("{name} {}", if is_damaged { "damaged" } else { "whole" });
        let what = match &found {
            _ if failed => "the original ends the process".to_string(),
            Ok(_) => "read".to_string(),
            Err(reason) => format!("{reason:?}"),
        };
        *tally.entry(format!("{kind}: {what}")).or_default() += 1;
        let is_same = if failed { mine == Err(Reason::Damaged) } else { mine == found };
        if !is_same {
            std::fs::write("different.bin", &raw).unwrap();
            let say = |found: &Result<Vec<u8>, Reason>| match found {
                Ok(pixels) => format!("{} bytes", pixels.len()),
                Err(reason) => format!("{reason:?}"),
            };
            let first = match (&mine, &found) {
                (Ok(mine), Ok(found)) => mine.iter().zip(found).position(|(one, other)| one != other),
                _ => None,
            };
            let (found, mine) = (say(&found), say(&mine));
            println!("{kind} {number}, random {start}: {size:?} original {found} mine {mine} first {first:?}");
            std::process::exit(1);
        }
        if !is_damaged && raw.len() < 3000 && random.once(20) {
            for end in 0..raw.len() {
                let (size, found) = original(&raw[..end]);
                let found = if unsafe { original_failed != 0 } { Err(Reason::Damaged) } else { found };
                let mine = decode(&raw[..end], size.unwrap_or(Size { width: 1, height: 1 }));
                assert!(mine == found, "{number}, random {start}, cut at {end}");
                let what = if found.is_ok() { "read" } else { "refused" };
                *tally.entry(format!("beginnings of whole files: {what}")).or_default() += 1;
            }
        }
        let Some(size) = size else { continue };
        // Any size but the right one is refused.
        if found.is_ok() && random.once(20) {
            let other = Size { width: size.width + 1, height: size.height };
            assert_eq!(decode(&raw, other), Err(Reason::OtherSize));
        }
        if size.width > 16384 || size.height > 16384 || !(found.is_err() || random.once(3)) {
            continue;
        }
        let (rows, columns) = if random.once(2) {
            let plan = plan_image_grid_1214(size.width, size.height).unwrap();
            (plan.n_vit_h, plan.n_vit_w)
        } else {
            (random.within(1, 60) as u32, random.within(1, 60) as u32)
        };
        let wanted = Wanted { image: size, rows, columns };
        let want = found.map(|pixels| patches(&pixels, size, rows, columns));
        let want = if failed { Err(Reason::Damaged) } else { want };
        if !matches!(&want, Err(reason) if *reason != Reason::Damaged) {
            let mine = prepare(&raw, wanted);
            if wanted.space().is_none() {
                assert_eq!(mine, Err(Reason::Request));
                continue;
            }
            let bits = |found: &[f32]| found.iter().map(|number| number.to_bits()).collect::<Vec<_>>();
            assert_eq!(mine.as_deref().map(bits), want.as_deref().map(bits), "{number}, {start}");
            if want.is_ok() {
                *tally.entry("patches compared".into()).or_default() += 1;
            }
            if requests.len() < 300 {
                let mut bytes = (want.is_err() as u32).to_le_bytes().to_vec();
                match &want {
                    Ok(patches) => bytes.extend(patches.iter().flat_map(|number| number.to_le_bytes())),
                    Err(reason) => bytes.extend((*reason as u32).to_le_bytes()),
                }
                expected.push(bytes);
                requests.push((raw, wanted));
            }
        }
    }
    let answers = ask(&args[1], &requests);
    assert!(answers == expected, "the program answers something else");
    tally.insert("answered through the pipes".into(), answers.len());
    for (what, count) in tally {
        println!("{count:8} {what}");
    }
}
