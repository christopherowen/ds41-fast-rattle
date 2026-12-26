//! Compares the numbers of `decimal` with Rust's `str::parse`, which the original uses: PROGRAM SEED COUNT.
//!
//! It makes texts of floats, of the middle of two floats, a little beside it, very long ones and broken ones. Then it
//! compares quotients and `{:.6}`, for as many fractions and for as many floats of any size. It compares the fewest
//! digits with `{:e}`, for the same texts, for as many with few digits, and for floats in the middle of two digits.
include!("rust_diff_common.rs");

/// The exact text of `mantissa * 2 ^ exponent`, in whole numbers.
fn exact(mantissa: u64, exponent: i32) -> String {
    let mut digits: Vec<u8> = mantissa.to_string().bytes().rev().map(|c| c - 48).collect();
    let by = if exponent < 0 { 5 } else { 2 };
    for _ in 0..exponent.unsigned_abs() {
        let mut carry = 0;
        for digit in &mut digits {
            let sum = *digit as u32 * by + carry;
            *digit = (sum % 10) as u8;
            carry = sum / 10;
        }
        while carry > 0 {
            digits.push((carry % 10) as u8);
            carry /= 10;
        }
    }
    let text: String = digits.iter().rev().map(|&d| (d + 48) as char).collect();
    if exponent < 0 { format!("{text}e{exponent}") } else { text }
}

fn middle(r: &mut Random) -> String {
    let (hidden, low) = if r.below(2) == 0 { (52, 1074) } else { (23, 149) };
    let mantissa = match r.below(4) {
        0 => r.below(4) as u64,
        1 => (2u64 << hidden) - 1 - r.below(3) as u64,
        2 => (1u64 << hidden) + r.below(3) as u64,
        _ => r.next() % (2 << hidden),
    };
    let top = if hidden == 52 { 971 } else { 104 };
    let exponent = [-low, -low + 1, top, top - 1, 0, -(r.below(low as usize) as i32), r.below(top as usize) as i32][r.below(7)];
    // Between this one and the next, or a little beside.
    let mut text = exact(2 * mantissa + 1, exponent - 1);
    let end = text.find('e').unwrap_or(text.len());
    match r.below(4) {
        0 => text.insert_str(end, ".00000000000000000000000000001"),
        1 => {
            let digits = text[..end].trim_end_matches('0').to_string();
            let zeros = end - digits.len();
            let last = digits.as_bytes()[digits.len() - 1] - 49;
            text = format!("{}{}{}.9999999999999999999{}", &digits[..digits.len() - 1], last, "9".repeat(zeros), &text[end..]);
        }
        _ => {}
    }
    text
}

fn text(r: &mut Random) -> String {
    let mut out = match r.below(9) {
        0 => middle(r),
        // Its shortest digits often come in two that are as near.
        8 => {
            let (most, by) = (1 << r.below(16), r.below(60) as i32);
            format!("{:.50e}", (2 * r.below(most) + 1) as f64 * 2f64.powi(-20 - by))
        }
        1 => format!("{:e}", f64::from_bits(r.next())),
        2 => format!("{:e}", f32::from_bits(r.next() as u32)),
        3 => format!("{}", f64::from_bits(r.next())),
        4 => format!("{}", (r.next() as i64) >> r.below(64)),
        5 => format!("{}", r.next() >> r.below(64)),
        6 => {
            let (a, b, c) = (r.next() >> r.below(64), r.next() >> r.below(64), r.below(700) as i32 - 350);
            format!("{a}.{b}e{c}")
        }
        _ => {
            let (whole, fraction) = (r.below(560), r.below(500));
            let digits = |r: &mut Random, count: usize| (0..count).map(|_| (48 + r.below(10) as u8) as char).collect::<String>();
            format!("{}.{}1E{}", digits(r, whole) + "0", digits(r, fraction), r.below(2000) as i32 - 1000)
        }
    };
    if r.below(6) == 0 && !out.starts_with('-') {
        out.insert(0, '-');
    }
    if r.below(20) == 0 {
        out.insert_str(0, r.pick(&["0", "000000000000", "+", " ", "-"]));
    }
    if r.below(20) == 0 {
        out.push_str(r.pick(&["0", "e", ".", "é", "e+", "00000000000000000000000000000000"]));
    }
    if r.below(40) == 0 {
        out = r.pick(&["9223372036854775807", "9223372036854775808", "-9223372036854775808", "-9223372036854775809", "18446744073709551615",
            "18446744073709551616", "-0", "-0.0", "0e999999999999999999999999", "1e999999999999999999999999", "1e-99999999999999999999999", "", "-", ".5",
            "5.", "1e", "1e+", "e5", "inf", "nan", "+1", "+-1", "0x10", "1_0", "00"]).to_string();
    }
    out
}

/// Two whole numbers: any, or with a quotient that is in the middle of two numbers with six digits.
fn fraction(r: &mut Random) -> (u64, u64) {
    let whole = |r: &mut Random| match r.below(6) {
        0 => u64::MAX - r.below(3) as u64,
        1 => (1u64 << (53 + r.below(11))) + r.below(5) as u64,
        _ => r.next() >> r.below(64),
    };
    match r.below(4) {
        0 => (2 * (r.next() >> (8 + r.below(50))) + 1, 1 << (7 + r.below(8))),
        1 => (whole(r), 1_000_000),
        _ => (whole(r), whole(r).max(1)),
    }
}

/// The bits of a float from 0 on: any, one with few digits, or one near the middle of two numbers with six digits.
fn float(r: &mut Random) -> u64 {
    match r.below(5) {
        0 => r.next() >> 1,
        1 => (r.next() >> r.below(64)) & (u64::MAX >> 1),
        2 => ((r.next() >> r.below(64)) as f64 / 128.0).to_bits(),
        _ => {
            let middle = ((r.next() >> (10 + r.below(53))) as f64 + 0.5) / 1e6;
            (middle.to_bits() + r.below(5) as u64).saturating_sub(2)
        }
    }
    .min(f64::INFINITY.to_bits() - 1)
}

fn six_digits(program: &str, r: &mut Random, count: usize) {
    let fractions: Vec<(u64, u64)> = (0..count).map(|_| fraction(r)).collect();
    let floats: Vec<u64> = (0..count).map(|_| float(r)).collect();
    let frame = |kind: u8, one: u64, two: u64| [&[kind][..], &one.to_le_bytes(), &two.to_le_bytes()].concat();
    let frames: Vec<Vec<u8>> = fractions.iter().map(|it| frame(0, it.0, it.1)).chain(floats.iter().map(|&it| frame(1, it, 0))).collect();
    let mut answers = Answers::of(program, frames.iter().map(|it| &it[..]));
    let quotients = fractions.iter().map(|it| it.0 as f64 / it.1 as f64);
    for (value, frame) in quotients.chain(floats.iter().map(|&it| f64::from_bits(it))).zip(&frames) {
        answers.want_long(value.to_bits(), frame);
        answers.want(format!("{value:.6}").as_bytes(), frame);
    }
    answers.end();
    println!("{count} quotients and {count} floats with six digits: all the same");
}

/// A text with up to 17 digits, zeros at both ends, and a point and an exponent anywhere.
fn few_digits(r: &mut Random) -> String {
    let count = 1 + r.below(17);
    let digits: String = (0..count).map(|_| (b'0' + r.below(10) as u8) as char).collect();
    let all = format!("{}{digits}{}", "0".repeat(r.below(4) * r.below(9)), "0".repeat(r.below(4) * r.below(9)));
    let at = 1 + r.below(all.len());
    let sign = if r.below(3) == 0 { "-" } else { "" };
    let point = if at < all.len() { "." } else { "" };
    // Near the ends of what a float can be, too.
    let power = match r.below(4) {
        0 => String::new(),
        1 => format!("e{}", r.below(40) as i32 - 20),
        2 => format!("E{}", r.below(700) as i32 - 350),
        _ => format!("e{}", [-330, 290][r.below(2)] + r.below(30) as i32),
    };
    format!("{sign}{}{point}{}{power}", &all[..at], &all[at..])
}

/// The fewest digits, by way of `{:e}`. Of two that are as near, Rust takes the upper one, and we the even one, as Python
/// does. So does Rust itself if it rounds to that many digits.
fn fewest(program: &str, texts: &[String]) {
    let frames: Vec<Vec<u8>> = texts.iter().map(|text| [b"\x02", text.as_bytes()].concat()).collect();
    let mut answers = Answers::of(program, frames.iter().map(|it| it.as_slice()));
    let (mut kinds, mut even) = ([0; 3], 0);
    for text in texts {
        let Some(float) = double(text) else {
            answers.want_number(0, text);
            continue;
        };
        answers.want_number(1, text);
        answers.want_number(float.is_sign_negative() as usize, text);
        let kind = if float == 0.0 { 0 } else if float.is_infinite() { 1 } else { 2 };
        kinds[kind] += 1;
        answers.want_number(kind, text);
        if kind == 2 {
            let mut short = format!("{:e}", float.abs());
            let decimals = short.split_once('e').unwrap().0.split_once('.').map_or(0, |it| it.1.len());
            let rounded = format!("{:.decimals$e}", float.abs());
            if rounded != short && rounded.parse() == Ok(float.abs()) {
                even += 1;
                short = rounded;
            }
            let (digits, power) = short.split_once('e').unwrap();
            let digits = digits.replace('.', "");
            answers.want_long(digits.parse().unwrap(), text);
            let place = 400 + power.parse::<i32>().unwrap() - (digits.len() as i32 - 1);
            answers.want_number(place as usize, text);
        }
    }
    answers.end();
    println!(
        "{} texts: {} zeros, {} too large, and {} with the same digits, {even} of them not those of Rust",
        texts.len(), kinds[0], kinds[1], kinds[2]
    );
}

/// The float of a text by the stricter rules: a point has digits on both sides, no `+` stands in front, and there is no
/// `inf`.
fn double(text: &str) -> Option<f64> {
    let digits = |part: &str| !part.is_empty() && part.bytes().all(|c| c.is_ascii_digit());
    let (size, power) = text.split_once(['e', 'E']).map_or((text, None), |it| (it.0, Some(it.1)));
    let size = size.strip_prefix('-').unwrap_or(size);
    let strict = size.split_once('.').map_or(digits(size), |it| digits(it.0) && digits(it.1))
        && power.is_none_or(|it| digits(it.strip_prefix(['+', '-']).unwrap_or(it)));
    text.parse().ok().filter(|_| strict)
}

fn main() {
    let (program, mut r, count) = arguments();
    let texts: Vec<String> = (0..count).map(|_| text(&mut r)).collect();
    let mut answers = Answers::of(&program, texts.iter().map(|it| it.as_bytes()));
    let (mut floats, mut wholes) = (0, 0);
    for text in &texts {
        let double = double(text).map(f64::to_bits);
        let single = text.parse::<f32>().ok().filter(|_| double.is_some()).map(|it| it.to_bits() as u64);
        floats += double.is_some() as usize;
        wholes += text.parse::<i64>().is_ok() as usize;
        for wanted in [double, single, text.parse::<u64>().ok(), text.parse::<i64>().ok().map(|it| it as u64)] {
            answers.want_number(wanted.is_some() as usize, text);
            if let Some(wanted) = wanted {
                answers.want_long(wanted, text);
            }
        }
    }
    answers.end();
    println!("{count} texts, {floats} floats and {wholes} whole numbers: all the same");
    six_digits(&program, &mut r, count);
    fewest(&program, &texts);
    fewest(&program, &(0..count).map(|_| few_digits(&mut r)).collect::<Vec<_>>());
}
