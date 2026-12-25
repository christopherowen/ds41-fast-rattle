//! Compares numbers as Python writes them with the original's, and measures how long they take: PROGRAM SEED COUNT.
//! PROGRAM is that of tests/talk_run.
//!
//! The first table has 1 MB of one number for each kind, one after the other by `number_text`. The second one has lists
//! in JSON, which come 16 times with 64 KB, 4 times with 256 KB and once with 1 MB. Then there are 100 times COUNT
//! numbers in the middle of two shortest texts, and COUNT lists with up to 2,000 numbers of all kinds. It fails if a
//! number differs, and at the end if the time grows faster than the bytes, or if a kind takes more than a second for
//! 1 MB and more than ten times as long as the original.
//!
//! original main.rs: enum JsonVal, enum NumText, impl NumText, impl std::ops::Deref for NumText, impl std::fmt::Display for NumText, impl std::fmt::Debug for NumText, impl JsonVal, struct JsonParser, impl<'a> JsonParser<'a>, fn parse_json, fn last_values, fn python_number, fn json_escape, fn push_json_escaped
use std::collections::HashMap;
use std::fmt::Write as _;
include!(env!("ORIGINAL"));
include!("rust_diff_common.rs");

extern "C" {
    fn getrusage(who: i32, used: *mut [i64; 18]) -> i32;
}

/// The processor time of the programs that have ended, or of this one, in seconds.
fn used(of_programs: bool) -> f64 {
    let mut used = [0; 18];
    assert_eq!(unsafe { getrusage(if of_programs { -1 } else { 0 }, &mut used) }, 0);
    (used[0] + used[2]) as f64 + (used[1] + used[3]) as f64 / 1e6
}

fn put(input: &mut Vec<u8>, order: u32, text: &str) {
    input.extend_from_slice(&order.to_le_bytes());
    input.extend_from_slice(&(text.len() as u32).to_le_bytes());
    input.extend_from_slice(text.as_bytes());
}

const KINDS: [(&str, &str); 24] = [
    ("a whole number", "5"),
    ("0.5", "0.5"),
    ("0.1", "0.1"),
    ("a price", "1234.99"),
    ("1e5", "1e5"),
    ("15 digits", "0.123456789012345"),
    ("16 digits", "0.1234567890123456"),
    ("17 digits", "0.12345678901234567"),
    ("17 digits that need 17", "0.30000000000000004"),
    ("20 digits", "3.1415926535897932385"),
    ("a third", "0.3333333333333333"),
    ("1e-300", "1e-300"),
    ("1e300", "1e300"),
    ("the largest float", "1.7976931348623157e308"),
    ("the least float", "5e-324"),
    ("the least usual float", "2.2250738585072014e-308"),
    ("a small one with 17 digits", "1.2345678901234567e-300"),
    ("just too large", "2e308"),
    ("a middle of two floats", "9007199254740993.0"),
    ("too large", "1e400"),
    ("too small", "1e-400"),
    ("0 with an exponent", "0e5"),
    ("1,000 digits", "0.D"),
    ("1,000 zeros and a digit", "0.Z1"),
];

fn number(text: &str) -> String {
    text.replace('D', &"1234567890".repeat(100)).replace('Z', &"0".repeat(1000))
}

/// `times` texts, and how long both need for them.
fn both(program: &str, order: u32, texts: &[&str], times: usize) -> (f64, f64) {
    let mut input = Vec::new();
    (0..times).for_each(|_| texts.iter().for_each(|text| put(&mut input, order, text)));
    let start = used(true);
    let mut answers = Answers::to(program, input);
    let ours = used(true) - start;
    let mut theirs = 0.0;
    for _ in 0..times {
        for text in texts {
            let start = used(false);
            let wanted = if order == 1 { python_number(text) } else { parse_json(text).unwrap().to_python_json() };
            theirs += used(false) - start;
            if order == 2 {
                answers.want_number(1, &text.len());
            }
            let found = answers.frame();
            let differs = found.iter().zip(wanted.as_bytes()).position(|it| it.0 != it.1);
            assert!(found == wanted.as_bytes(), "{} bytes and not {}, first at {differs:?}", found.len(), wanted.len());
        }
    }
    answers.end();
    (ours, theirs)
}

/// A list of so many bytes.
fn list(one: &str, size: usize) -> String {
    format!("[{}]", vec![one; (size / (one.len() + 1)).max(1)].join(","))
}

/// More than this for 64 KB is 8 seconds for 1 MB. The larger ones are left out then.
const PATIENCE: f64 = 0.5;

/// A number in the middle of the two shortest texts that mean its float: its own text, and those two. The last digit
/// of the lower one is even or odd.
fn between(r: &mut Random) -> (String, String, String) {
    let sign = if r.below(2) == 0 { "-" } else { "" };
    // The floats here are 1/64 or 1/32 apart, and there 1/8 or 1/4.
    let (whole, (end, low, high)) = if r.below(2) == 0 {
        let ends = [("125", "12", "13"), ("375", "37", "38"), ("625", "62", "63"), ("875", "87", "88")];
        ((1 << 46) + r.next() % (3 << 46), ends[r.below(4)])
    } else {
        ((1 << 49) + r.next() % (3 << 49), [("25", "2", "3"), ("75", "7", "8")][r.below(2)])
    };
    let with = |part: &str| format!("{sign}{whole}.{part}");
    (with(end), with(low), with(high))
}

fn any(r: &mut Random) -> String {
    let sign = if r.below(4) == 0 { "-" } else { "" };
    let mut digits = |count: usize| -> String { (0..count).map(|_| (b'0' + r.below(10) as u8) as char).collect() };
    let long = digits(1).parse::<usize>().unwrap() == 0;
    let count = 1 + digits(3).parse::<usize>().unwrap() % if long { 1000 } else { 20 };
    let (first, rest, power) = (digits(1), digits(count), digits(4).parse::<i32>().unwrap() % 700 - 350);
    match r.below(12) {
        0..=2 => format!("{sign}{first}.{rest}"),
        3 | 4 => format!("{sign}{first}.{rest}e{power}"),
        5 => format!("{sign}{first}E+{}", power.abs()),
        // The text of any float, and a text that is longer than it has to be.
        6 | 7 => match f64::from_bits(r.next()) {
            float if float.is_finite() => format!("{float:e}"),
            _ => "0.0".into(),
        },
        8 => match f64::from_bits(r.next()) {
            float if float.is_finite() => format!("{float:.20e}"),
            _ => "-0.0".into(),
        },
        // Zeros at both ends.
        9 => format!("{sign}0.{}{}{}", "0".repeat(r.below(30)), r.below(100_000), "0".repeat(r.below(30))),
        10 => format!("{sign}{}{}.0", 1 + r.below(100_000), "0".repeat(r.below(30))),
        _ => number(KINDS[r.below(KINDS.len())].1),
    }
}

fn main() {
    let (program, mut r, count) = arguments();
    let mut slow = Vec::new();
    println!("Seconds for 1 MB of a number and a comma, by `number_text`: ours, and the original's");
    for (name, one) in KINDS {
        let one = number(one);
        let texts = vec![one.as_str(); (1 << 16) / (one.len() + 1)];
        let (few, _) = both(&program, 1, &texts, 1);
        if few > PATIENCE {
            println!("  {few:.2} for 64 KB | {name}, {} numbers", texts.len());
            slow.push(name);
            continue;
        }
        let (ours, theirs) = both(&program, 1, &texts, 16);
        let each = ours * 1e6 / (texts.len() * 16) as f64;
        println!("  {ours:.3} | {theirs:.3} | {name}, {each:.2} microseconds for each");
    }
    println!("Seconds for lists in JSON, 16 of 64 KB, 4 of 256 KB, and one of 1 MB: ours, and the original's");
    for (name, one) in KINDS {
        let one = number(one);
        let mut all = Vec::new();
        for (size, times) in [(1 << 16, 16), (1 << 18, 4), (1 << 20, 1)] {
            let text = list(&one, size);
            if all.is_empty() && both(&program, 2, &[&text], 1).0 > PATIENCE {
                break;
            }
            all.push(both(&program, 2, &[&text], times));
        }
        let [(few, _), (some, _), (mut ours, theirs)] = all[..] else {
            println!("  more than {PATIENCE} for 64 KB | {name}");
            slow.push(name);
            continue;
        };
        // One measurement on a loaded computer says little, so a slow one counts only if two more are slow too.
        let slow_with = |ours: f64| (ours > 1.0 && ours > 10.0 * theirs) || ours > 2.5 * few + 0.02;
        for _ in 0..2 {
            if slow_with(ours) {
                ours = ours.min(both(&program, 2, &[&list(&one, 1 << 20)], 1).0);
            }
        }
        let is = slow_with(ours);
        println!("  {few:.3} {some:.3} {ours:.3} | {theirs:.3} | {name}{}", if is { ", TOO SLOW" } else { "" });
        if is {
            slow.push(name);
        }
    }
    let middles: Vec<_> = (0..100 * count).map(|_| between(&mut r)).collect();
    let all = format!("[{}]", middles.iter().map(|it| it.0.as_str()).collect::<Vec<_>>().join(","));
    both(&program, 2, &[&all], 1);
    let (mut even, mut lower) = (0, 0);
    for (text, low, high) in &middles {
        let found = python_number(text);
        assert!(found == *low || found == *high, "{text} is {found}");
        even += (low.as_bytes()[low.len() - 1] % 2 == 0) as usize;
        lower += (found == *low) as usize;
    }
    println!(
        "{} numbers in the middle of two shortest texts, all the same: {lower} have the lower one, which ends with an \
         even digit {even} times",
        middles.len()
    );
    let mut numbers = 0;
    let lists: Vec<String> = (0..count)
        .map(|_| {
            let len = 1 + r.below(2000);
            numbers += len;
            format!("[{}]", (0..len).map(|_| any(&mut r)).collect::<Vec<_>>().join(","))
        })
        .collect();
    let texts: Vec<&str> = lists.iter().map(|it| it.as_str()).collect();
    let (ours, theirs) = both(&program, 2, &texts, 1);
    println!("{count} lists with {numbers} numbers, all the same, in {ours:.2} and {theirs:.2} seconds");
    assert!(slow.is_empty(), "too slow: {slow:?}");
}
