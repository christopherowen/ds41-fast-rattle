//! Compares the JSON of `json` with the original's: PROGRAM SEED COUNT.
//!
//! original main.rs: enum JsonVal, enum NumText, impl NumText, impl std::ops::Deref for NumText, impl std::fmt::Display for NumText, impl std::fmt::Debug for NumText, impl JsonVal, fn last_values, fn python_number, struct JsonParser, impl<'a> JsonParser<'a>, fn parse_json
//! original main.rs: fn push_json_escaped, fn json_escape
//!
//! It makes texts of values with random layout, escapes and repeated names, breaks most of them a little, and wants the same
//! value or the same error from both.
use std::collections::HashMap;
use std::fmt::Write as _;
include!(env!("ORIGINAL"));
include!("rust_diff_common.rs");

const BYTES: &[&str] = &[
    "\"", "\\", "{", "}", "[", "]", ",", ":", " ", "\n", "\t", "\r", "\u{b}", "0", "1", "-", "+", ".", "e", "E", "t", "true", "null", "n", "false",
    "\\u", "\\ud83d", "\\ude00", "\\u0041", "\\ud83d\\ude00", "\\x", "\\é", "é", "😀", "\u{0}", "\u{1f}", "\u{7f}", "\\\"", "/", "\\/", "\u{feff}", "a",
];

fn blanks(r: &mut Random, out: &mut String) {
    while r.below(5) == 0 {
        out.push_str(r.pick(&[" ", "\n", "\t", "\r", "  "]));
    }
}

fn string(r: &mut Random, out: &mut String) {
    out.push('"');
    for _ in 0..r.below(6) {
        match r.below(8) {
            0 => out.push_str(r.pick(&["\\\"", "\\\\", "\\/", "\\b", "\\f", "\\n", "\\r", "\\t"])),
            1 => write!(out, "\\u{:04x}", r.below(0xd800)).unwrap(),
            2 => write!(out, "\\u{:04X}\\u{:04x}", 0xd800 + r.below(1024), 0xdc00 + r.below(1024)).unwrap(),
            3 => write!(out, "\\u00{:02x}", r.below(256)).unwrap(),
            4 => out.push(char::from_u32(r.below(0x11_0000) as u32).filter(|c| *c >= ' ' && *c != '"' && *c != '\\').unwrap_or('x')),
            _ => out.push_str(r.pick(&["a", "b", "key", "é", "😀", "\u{7f}", "<|", "z"])),
        }
    }
    out.push('"');
}

fn number(r: &mut Random, out: &mut String) {
    if r.below(3) == 0 {
        out.push('-');
    }
    match r.below(3) {
        0 => out.push('0'),
        _ => write!(out, "{}", 1 + r.next() % [9, 1000, u64::MAX - 1][r.below(3)]).unwrap(),
    }
    if r.below(3) == 0 {
        write!(out, ".{:03}", r.below(2000)).unwrap();
    }
    if r.below(3) == 0 {
        write!(out, "{}{}{}", r.pick(&["e", "E"]), r.pick(&["", "+", "-"]), r.below(400)).unwrap();
    }
}

fn value(r: &mut Random, out: &mut String, depth: usize) {
    blanks(r, out);
    match r.below(if depth == 0 { 6 } else { 10 }) {
        0 => out.push_str("null"),
        1 => out.push_str("true"),
        2 => out.push_str("false"),
        3 => number(r, out),
        4 | 5 => string(r, out),
        6 | 7 => {
            out.push('[');
            for at in 0..r.below(5) {
                if at > 0 {
                    out.push(',');
                }
                value(r, out, depth - 1);
            }
            blanks(r, out);
            out.push(']');
        }
        _ => {
            out.push('{');
            for at in 0..r.below(6) {
                if at > 0 {
                    out.push(',');
                }
                blanks(r, out);
                if r.below(2) == 0 { out.push_str(r.pick(&["\"a\"", "\"b\"", "\"\\u0061\"", "\"\""])) } else { string(r, out) }
                blanks(r, out);
                out.push(':');
                value(r, out, depth - 1);
            }
            blanks(r, out);
            out.push('}');
        }
    }
    blanks(r, out);
}

fn text(r: &mut Random) -> String {
    let mut out = String::new();
    match r.below(12) {
        0 => {
            // About as deep as it may be.
            let (deep, inside) = (60 + r.below(9), r.pick(&["", "1", "[]", "{", "\"a\""]));
            let open: Vec<bool> = (0..deep).map(|_| r.below(2) == 0).collect();
            open.iter().for_each(|&array| out.push_str(if array { "[" } else { "{\"k\":" }));
            out.push_str(inside);
            open.iter().rev().for_each(|&array| out.push(if array { ']' } else { '}' }));
        }
        1 => (0..r.below(12)).for_each(|_| out.push_str(r.pick(BYTES))),
        _ => value(r, &mut out, 4),
    }
    for _ in 0..[0, 0, 1, 1, 2, 5][r.below(6)] {
        let places: Vec<usize> = out.char_indices().map(|it| it.0).chain([out.len()]).collect();
        let (a, b) = (places[r.below(places.len())], places[r.below(places.len())]);
        match r.below(4) {
            0 => out.truncate(a),
            1 => out.insert_str(a, r.pick(BYTES)),
            2 if a < out.len() => drop(out.remove(a)),
            _ => {
                let part: String = out[a.min(b)..].chars().take(r.below(8)).collect();
                out.insert_str(a, &part);
            }
        }
    }
    out
}

fn main() {
    let (program, mut r, count) = arguments();
    let texts: Vec<String> = (0..count).map(|_| text(&mut r)).collect();
    let mut answers = Answers::of(&program, texts.iter().map(|it| it.as_bytes()));
    let mut good = 0;
    for text in &texts {
        match parse_json(text) {
            Ok(value) => {
                good += 1;
                answers.want_number(0, text);
                answers.want(value.to_json_string().as_bytes(), text);
                answers.want(value.write_json(" ", &|n| n.to_string()).as_bytes(), text);
            }
            Err(error) => {
                answers.want_number(1, text);
                answers.want(error.as_bytes(), text);
            }
        }
    }
    answers.end();
    println!("{count} texts, {good} of them JSON: all the same");
}
