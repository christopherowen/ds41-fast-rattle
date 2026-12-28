//! Compares what requests ask for with the original's reading: PROGRAM SEED COUNT.
//!
//! original main.rs: enum JsonVal, enum NumText, impl NumText, impl std::ops::Deref for NumText, impl std::fmt::Display for NumText, impl std::fmt::Debug for NumText, impl JsonVal, struct JsonParser, impl<'a> JsonParser<'a>, fn parse_json, fn last_values, fn python_number, fn json_escape, fn push_json_escaped, fn json_bool_or, fn thinking_allowed, fn thinking_disabled, fn parse_seed, fn http_json_error, fn sampling_error, fn anthropic_invalid_error, fn parse_chat_req_params, fn parse_submit_opts, fn parse_anthropic_submit_opts, fn parse_min_p, fn parse_temperature, fn top_p_f32, fn unserved_token_filter, const TOKEN_FILTER_TEXT, const VOCAB_SIZE, fn parse_completion_req_params, fn parse_openai_stop_sequences, fn parse_anthropic_stop_sequences, fn parse_anthropic_req_params, fn anthropic_thinking_config, const DEFAULT_MAX_TOKENS, const MAX_TOKENS_CAP, const MAX_CACHE_SALT_BYTES, fn parse_image_block_to_prepared, fn strip_claude_billing_header
//! original vision.rs: const MAX_BASE64_BYTES, const MAX_RAW_IMAGE_BYTES, fn decode_base64, fn is_supported_media_type, fn data_url_payload
use std::collections::HashMap;
use std::fmt::Write as _;
include!(env!("ORIGINAL"));
include!("rust_diff_common.rs");

mod ffi {
    pub struct Ds41ReqParams {
        pub request_id: u64,
        pub seed: u64,
        pub temperature: f32,
        pub top_p: f32,
        pub top_k: i32,
        pub max_tokens: i32,
        pub reasoning_effort: i32,
        pub thinking_mode: u8,
    }
    #[derive(Default)]
    pub struct Ds41SubmitOpts {
        pub cache_salt_hash: u64,
        pub ignore_eos: u8,
        pub flags: u8,
        pub reserved: [u8; 2],
        pub min_p: f32,
    }
}

// The original makes the pixels here. What it makes them from is compared.
mod vision {
    pub use super::{data_url_payload, is_supported_media_type};
    pub struct PreparedImage(pub Vec<u8>);
    pub struct Preparing;
    pub fn resolve_image_until(base64: &str, _: (), _: &Preparing) -> Result<PreparedImage, String> {
        Ok(PreparedImage(super::decode_base64(base64)?))
    }
}

mod vision_cache {
    pub fn global() {}
}

// The original draws a seed here. It is no seed that this comparison writes.
const DRAWN: u64 = 0x1234_5678_9abc_def1;

fn next_random_seed() -> u64 {
    DRAWN
}

// The original gives a salt a number here.
thread_local!(static SALT: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) });

fn cache_salt_id(salt: &str) -> Option<u64> {
    SALT.with(|it| *it.borrow_mut() = salt.to_string());
    Some(1)
}

const NUMBERS: [&str; 70] = [
    "0", "1", "2", "-1", "-0", "-2", "1.0", "0.0", "-0.0", "0.5", "0.7", "0.95", "1e0", "1E-3", "1e400", "-1e400", "1e-400", "-1e-400", "1e-50", "-1e-50", "3.5e38",
    "3.4028235e38", "3.4028236e38", "1.0000000000000000000001", "1.0000000001", "0.99999999999999999999", "0.9999999999", "16", "50", "99", "100", "101", "8192", "131071", "131072", "131073",
    "2147483647", "2147483648", "-2147483648", "-2147483649", "4294967296", "9223372036854775807", "9223372036854775808", "-9223372036854775808",
    "-9223372036854775809", "18446744073709551615", "18446744073709551616", "18446744073709551626", "99999999999999999999999999", "2048", "2048.9", "2049", "8192.5", "8193", "24576", "24576.99", "24577", "0.9", "-5.5", "7e-46",
    "129279", "129280", "129281", "7.1e-46", "1.4e-45", "-7e-46", "0.99999997", "0.99999999", "0.9999999999999999", "1.00000001",
];
const WORDS: [&str; 14] = ["none", "minimal", "low", "medium", "high", "xhigh", "max", "", "Low", "enabled", "adaptive", "disabled", "é\u{1F600}", "a\\n\\\"b"];
const NAMES: [&str; 18] = [
    "temperature", "top_p", "top_k", "min_p", "seed", "max_tokens", "max_completion_tokens", "reasoning_effort", "enable_thinking", "thinking", "chat_template_kwargs",
    "output_config", "ignore_eos", "cache_salt", "stop", "stop_sequences", "stream", "effort",
];

fn text(r: &mut Random) -> String {
    match r.below(12) {
        0 => format!("\"{}\"", "s".repeat(4090 + r.below(12))),
        1 => format!("\"{}\"", "é".repeat(2044 + r.below(8))),
        _ => format!("\"{}\"", r.pick(&WORDS)),
    }
}

fn anything(r: &mut Random, depth: usize) -> String {
    match r.below(if depth > 2 { 8 } else { 11 }) {
        0 => "null".into(),
        1 | 2 => r.pick(&["true", "false"]).to_string(),
        3 | 4 => r.pick(&NUMBERS).to_string(),
        5 => format!("{}{}.{}", ["", "-"][r.below(2)], r.below(3), r.below(100_000)),
        6 | 7 => text(r),
        8 | 9 => {
            let kinds = if r.below(3) == 0 { 9 } else { 3 };
            let count = [0, 1, 2, 15, 16, 17, 63, 64, 65][r.below(kinds)];
            let strange = r.below(4) == 0;
            format!("[{}]", (0..count).map(|_| if strange && r.below(8) == 0 { anything(r, depth + 1) } else { format!("\"{}\"", r.pick(&WORDS)) }).collect::<Vec<_>>().join(", "))
        }
        _ => object(r, depth + 1),
    }
}

fn object(r: &mut Random, depth: usize) -> String {
    let count = r.below(4);
    let names = ["enable_thinking", "thinking", "thinking_mode", "type", "effort", "budget_tokens", "x"];
    format!("{{{}}}", (0..count).map(|_| format!("\"{}\": {}", r.pick(&names), anything(r, depth))).collect::<Vec<_>>().join(","))
}

// What a parameter may be, and now and then anything else.
fn value(r: &mut Random, name: &str) -> String {
    match name {
        "temperature" => return r.pick(&["1", "1.0", "0", "0.0", "0.7", "null", "2"]).to_string(),
        "top_p" => return r.pick(&["1", "1.0", "null"]).to_string(),
        "top_k" => return r.pick(&["0", "-1", "null"]).to_string(),
        _ if r.below(9) == 0 => return anything(r, 0),
        _ => {}
    }
    match name {
        "temperature" | "top_p" | "min_p" => {
            r.pick(&["1", "1.0", "1", "0", "0.0", "0", "0.7", "null", "0.95", "1e-50", "2", "0.05", "0.99999999", "-0.0"]).to_string()
        }
        "top_k" => r.pick(&["0", "-1", "0", "1", "50", "null", "2147483647", "2147483648", "129279", "129280"]).to_string(),
        "seed" | "max_tokens" | "max_completion_tokens" => match r.below(4) {
            0 => r.pick(&NUMBERS).to_string(),
            1 => r.next().to_string(),
            _ => r.below(200_000).to_string(),
        },
        "reasoning_effort" | "effort" => match r.below(3) {
            0 => r.below(103).to_string(),
            _ => format!("\"{}\"", r.pick(&WORDS)),
        },
        "enable_thinking" | "ignore_eos" | "stream" => r.pick(&["true", "false", "true", "null"]).to_string(),
        "thinking" => match r.below(5) {
            0 => "true".into(),
            1 => "false".into(),
            2 => r.pick(&["{\"type\": \"disabled\"}", "{\"type\": \"disabled\", \"type\": \"enabled\"}", "{\"type\": null}"]).to_string(),
            _ => format!("{{\"type\": \"{}\", \"budget_tokens\": {}}}", r.pick(&["enabled", "enabled", "adaptive", "disabled"]), r.pick(&NUMBERS)),
        },
        "output_config" => format!("{{\"effort\": {}}}", value(r, "effort")),
        "cache_salt" => text(r),
        "chat_template_kwargs" => match r.below(4) {
            0 => object(r, 0),
            1 => format!("{{\"thinking\": {}}}", value(r, "thinking")),
            2 => format!("{{\"enable_thinking\": {}}}", value(r, "enable_thinking")),
            _ => format!("{{\"thinking_mode\": \"{}\"}}", r.pick(&["chat", "chat", "thinking", "Chat", ""])),
        },
        _ => anything(r, 2),
    }
}

fn body(r: &mut Random) -> String {
    if r.below(200) == 0 {
        return anything(r, 0);
    }
    let count = 1 + r.below(9);
    let mut parts = Vec::new();
    for _ in 0..count {
        let name = r.pick(&NAMES);
        parts.push(format!("\"{name}\": {}", value(r, name)));
    }
    format!("{{{}}}", parts.join(", "))
}

struct Counts {
    fine: usize,
    refused: HashMap<String, usize>,
    rounded: usize,
}

fn refusal(answers: &mut Answers, counts: &mut Counts, wanted: &str, of: &str) {
    answers.want_number(1, &of);
    answers.want(wanted.as_bytes(), &of);
    let said = wanted.rsplit("message\":\"").next().unwrap().split('"').next().unwrap();
    *counts.refused.entry(said.to_string()).or_insert(0) += 1;
}

fn params(answers: &mut Answers, counts: &mut Counts, wanted: Result<ffi::Ds41ReqParams, String>, of: &str) {
    let it = match wanted {
        Ok(it) => it,
        Err(said) => return refusal(answers, counts, &said, of),
    };
    counts.fine += 1;
    answers.want_number(0, &of);
    answers.want_number(usize::from(it.seed != DRAWN), &of);
    answers.want_long(if it.seed == DRAWN { 0 } else { it.seed }, &of);
    for float in [it.temperature, it.top_p] {
        // The original rounds twice, first to an `f64`.
        let found = answers.number();
        let wanted = float.to_bits() as usize;
        assert!(found.abs_diff(wanted) <= 1, "{found:x} and not {wanted:x} for {of}");
        counts.rounded += usize::from(found != wanted);
    }
    answers.want_number(it.top_k as usize, &of);
    answers.want_number(it.max_tokens as usize, &of);
    answers.want_number(it.reasoning_effort as usize, &of);
    assert_eq!(it.thinking_mode, u8::from(it.reasoning_effort > 0), "{of}");
}

// The original rounds twice here too.
fn min_p(answers: &mut Answers, counts: &mut Counts, wanted: f32, of: &str) {
    let (found, wanted) = (answers.number(), wanted.to_bits() as usize);
    assert!(found.abs_diff(wanted) <= 1, "{found:x} and not {wanted:x} for {of}");
    counts.rounded += usize::from(found != wanted);
}

fn stops(answers: &mut Answers, counts: &mut Counts, wanted: Result<Vec<String>, String>, of: &str) {
    match wanted {
        Ok(stops) => {
            answers.want_number(0, &of);
            answers.want_number(stops.len(), &of);
            for stop in &stops {
                answers.want(stop.as_bytes(), &of);
            }
        }
        Err(said) => refusal(answers, counts, &said, of),
    }
}

const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const BLANKS: [&str; 12] = ["", "", "", " ", "\t", "\n", "\u{b}", "\u{85}", "\u{a0}", "\u{2003}", "\u{3000}", "\u{200b}"];

// Base64, and now and then something wrong in it.
fn base64(r: &mut Random) -> String {
    let len = [0, 1, 2, 3, 4, 5, 30, 300][r.below(8)];
    let mut out: Vec<u8> = (0..len * 4 / 3 + usize::from(len % 3 > 0)).map(|_| LETTERS[r.below(64)]).collect();
    while out.len() % 4 != 0 {
        out.push(b'=');
    }
    for _ in 0..[0, 0, 0, 1, 2][r.below(5)] {
        let at = r.below(out.len() + 1);
        match r.below(3) {
            0 if at < out.len() => drop(out.remove(at)),
            1 if at < out.len() => out[at] = b"=-_ \n\t\x0b\x0cA%"[r.below(10)],
            _ => out.insert(at, b"=\r\n A,;"[r.below(7)]),
        }
    }
    String::from_utf8(out).unwrap()
}

fn quoted(text: &str) -> String {
    format!("\"{}\"", json_escape(text))
}

fn picture_kind(r: &mut Random) -> String {
    let kind = r.pick(&["image/png", "image/png", "image/jpeg", "image/jpg", "IMAGE/PNG", "image/gif", "", "image/png "]);
    format!("{}{kind}{}", r.pick(&BLANKS), r.pick(&BLANKS))
}

fn url(r: &mut Random) -> String {
    let start = r.pick(&["data:", "data:", "data:", "data:", "data:", "data", "http://x/", "DATA:"]);
    let mut out = format!("{}{start}{}", r.pick(&BLANKS), picture_kind(r));
    for _ in 0..[1, 1, 1, 0, 2, 3][r.below(6)] {
        out += &format!(";{}{}{}", r.pick(&BLANKS), r.pick(&["base64", "base64", "BASE64", "charset=x", ""]), r.pick(&BLANKS));
    }
    out + r.pick(&[",", ",", ",", ",", "", ";", ",,"]) + &base64(r) + r.pick(&BLANKS)
}

fn picture(r: &mut Random, is_url: bool) -> String {
    let field = |r: &mut Random, name: &str, value: String| if r.below(12) == 0 { format!("\"{name}\": {}", anything(r, 0)) } else { format!("\"{name}\": {value}") };
    let mut parts = vec![format!("\"type\": \"{}\"", if is_url { "image_url" } else { "image" })];
    if is_url {
        let mut value = quoted(&url(r));
        if r.below(2) == 0 {
            value = format!("{{{}}}", field(r, "url", value));
        }
        parts.push(field(r, "image_url", value));
    } else if r.below(5) == 0 {
        let value = quoted(&url(r));
        parts.push(field(r, "url", value));
    } else {
        let mut inner = Vec::new();
        if r.below(4) > 0 {
            let kind = r.pick(&["\"base64\"", "\"base64\"", "\"url\"", "\"file\""]).to_string();
            inner.push(field(r, "type", kind));
        }
        let (kind, data, address) = (quoted(&picture_kind(r)), quoted(&base64(r)), quoted(&url(r)));
        for (name, value) in [("media_type", kind), ("data", data), ("url", address)] {
            if r.below(10) > 0 {
                inner.push(field(r, name, value));
            }
        }
        let value = format!("{{{}}}", inner.join(", "));
        parts.push(field(r, "source", value));
    }
    format!("{{{}}}", parts.join(", "))
}

fn billed(r: &mut Random) -> String {
    let mut out = String::new();
    for _ in 0..r.below(7) {
        out += r.pick(&BLANKS);
        out += r.pick(&BLANKS);
        out += r.pick(&["x-anthropic-billing-header: cc=1", "x-anthropic-billing-heade", "text", "é", "", "X-Anthropic-Billing-Header", " x-anthropic-billing-header"]);
        out += r.pick(&["\n", "\n", "\r\n", "", "\n\n"]);
    }
    out
}

fn frame(input: &mut Vec<u8>, numbers: &[usize], bytes: &[u8]) {
    for n in numbers.iter().chain([&bytes.len()]) {
        input.extend_from_slice(&(*n as u32).to_le_bytes());
    }
    input.extend_from_slice(bytes);
}

fn main() {
    let (program, mut random, count) = arguments();
    let r = &mut random;
    let mut input = Vec::new();
    let bodies: Vec<String> = (0..count).map(|_| body(r)).collect();
    let pictures: Vec<(bool, String)> = (0..count).map(|_| r.below(2) == 0).collect::<Vec<_>>().into_iter().map(|is_url| (is_url, picture(r, is_url))).collect();
    let bills: Vec<String> = (0..count).map(|_| billed(r)).collect();
    bodies.iter().for_each(|it| frame(&mut input, &[0], it.as_bytes()));
    pictures.iter().for_each(|it| frame(&mut input, &[1, usize::from(it.0)], it.1.as_bytes()));
    bills.iter().for_each(|it| frame(&mut input, &[2], it.as_bytes()));
    let mut answers = Answers::to(&program, input);
    let mut counts = Counts { fine: 0, refused: HashMap::new(), rounded: 0 };
    for of in &bodies {
        let Ok(root) = parse_json(of) else {
            answers.want_number(0, of);
            continue;
        };
        answers.want_number(1, of);
        params(&mut answers, &mut counts, parse_chat_req_params(&root, 7), of);
        params(&mut answers, &mut counts, parse_completion_req_params(&root, 7), of);
        params(&mut answers, &mut counts, parse_anthropic_req_params(&root, 7, true, &mut ffi::Ds41SubmitOpts::default()), of);
        SALT.with(|it| it.borrow_mut().clear());
        match parse_submit_opts(&root) {
            Ok(it) => {
                answers.want_number(0, of);
                answers.want_number(usize::from(it.ignore_eos), of);
                let salt = SALT.with(|it| it.borrow().clone());
                assert_eq!(it.cache_salt_hash, u64::from(!salt.is_empty()));
                answers.want(salt.as_bytes(), of);
                min_p(&mut answers, &mut counts, it.min_p, of);
            }
            Err(said) => refusal(&mut answers, &mut counts, &said, of),
        }
        match parse_anthropic_submit_opts(&root) {
            Ok(it) => {
                answers.want_number(0, of);
                min_p(&mut answers, &mut counts, it.min_p, of);
            }
            Err(said) => refusal(&mut answers, &mut counts, &said, of),
        }
        stops(&mut answers, &mut counts, parse_openai_stop_sequences(&root), of);
        stops(&mut answers, &mut counts, parse_anthropic_stop_sequences(&root), of);
    }
    let mut read = 0;
    for (is_url, of) in &pictures {
        let item = parse_json(of).unwrap();
        // The type may have come out as something else. The caller has looked at it before.
        match parse_image_block_to_prepared(&item, &vision::Preparing) {
            Ok(it) => {
                answers.want_number(0, of);
                answers.want(&it.0, of);
                read += 1;
            }
            Err(said) => {
                answers.want_number(1, &(is_url, of));
                answers.want(said.as_bytes(), of);
                let said = said.split('\'').next().unwrap().to_string();
                *counts.refused.entry(said).or_insert(0) += 1;
            }
        }
    }
    let mut shorter = 0;
    for of in &bills {
        let wanted = strip_claude_billing_header(of);
        shorter += usize::from(wanted.len() < of.len());
        answers.want(wanted.as_bytes(), of);
    }
    answers.end();
    let mut refused: Vec<_> = counts.refused.into_iter().collect();
    refused.sort();
    println!("{count} bodies the same: {} parameter sets read, {} floats rounded once and not twice. {read} pictures of {count}, and {shorter} bills of {count} texts, the same", counts.fine, counts.rounded);
    for (said, times) in refused {
        println!("{times:7} {said}");
    }
}
