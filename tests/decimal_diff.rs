//! Compares the numbers of `decimal` with Rust's `str::parse`, which the original uses: PROGRAM SEED COUNT.
//!
//! It makes texts of floats, of the middle of two floats, a little beside it, very long ones and broken ones.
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
    let mut out = match r.below(8) {
        0 => middle(r),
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

fn main() {
    let (program, mut r, count) = arguments();
    let texts: Vec<String> = (0..count).map(|_| text(&mut r)).collect();
    let mut answers = Answers::of(&program, texts.iter().map(|it| it.as_bytes()));
    let (mut floats, mut wholes) = (0, 0);
    for text in &texts {
        // This one is stricter than Rust: a point has digits on both sides, no `+` stands in front, and there is no `inf`.
        let digits = |part: &str| !part.is_empty() && part.bytes().all(|c| c.is_ascii_digit());
        let (size, power) = text.split_once(['e', 'E']).map_or((text.as_str(), None), |it| (it.0, Some(it.1)));
        let size = size.strip_prefix('-').unwrap_or(size);
        let strict = size.split_once('.').map_or(digits(size), |it| digits(it.0) && digits(it.1))
            && power.is_none_or(|it| digits(it.strip_prefix(['+', '-']).unwrap_or(it)));
        let double = text.parse::<f64>().ok().filter(|_| strict).map(f64::to_bits);
        let single = text.parse::<f32>().ok().filter(|_| strict).map(|it| it.to_bits() as u64);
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
}
