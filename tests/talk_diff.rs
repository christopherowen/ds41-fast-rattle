//! Compares the messages and tools of requests, numbers and values as Python writes them, and the numbers of salts, with the original's:
//! PROGRAM SEED COUNT.
//!
//! original main.rs: enum JsonVal, enum NumText, impl NumText, impl std::ops::Deref for NumText, impl std::fmt::Display for NumText, impl std::fmt::Debug for NumText, impl JsonVal, struct JsonParser, impl<'a> JsonParser<'a>, fn parse_json, fn last_values, fn python_number, fn json_escape, fn push_json_escaped, fn json_bool_or, fn parse_image_block_to_prepared, fn add_image, fn parse_content_blocks_with_images, fn parse_assistant_thinking_blocks, fn request_has_tools_enabled, fn qualified_tool_name, fn tool_arguments_to_params, fn parse_assistant_tool_calls, fn tool_schema, fn tool_choice, fn is_mandatory_tool_choice, struct ToolRules, impl ToolRules, fn parse_tools, fn parse_chat_messages_until, fn parse_chat_messages_with_images, fn strip_claude_billing_header, const SALT_REGISTRY_MAX_ENTRIES, struct SaltRegistryState, fn cache_salt_id
//! original encoding1214.rs: enum ContentBlock, impl ContentBlock, struct ChatMessage, impl ChatMessage, fn normalize_messages, fn image_order
//! original dsml_parser.rs: struct ToolParam, struct ToolCall, impl ToolCall
//! original vision.rs: const MAX_IMAGES_PER_REQUEST, const MAX_VISION_TOKENS_PER_REQUEST, const MAX_BASE64_BYTES, const MAX_RAW_IMAGE_BYTES, fn decode_base64, fn is_supported_media_type, fn data_url_payload
use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};
include!(env!("ORIGINAL"));
include!("rust_diff_common.rs");

mod encoding1214 {
    pub use super::{image_order, normalize_messages, ChatMessage, ContentBlock};
}
mod dsml_parser {
    pub use super::{ToolCall, ToolParam};
}

// The original makes the pixels here. What it makes them from is compared.
mod vision {
    pub use super::{data_url_payload, MAX_IMAGES_PER_REQUEST, MAX_VISION_TOKENS_PER_REQUEST};
    #[derive(Debug)]
    pub struct PreparedImage {
        pub bytes: Vec<u8>,
        pub span_tokens: u32,
    }
    pub fn resolve_image_until(base64: &str, _: (), _: &Preparing) -> Result<PreparedImage, String> {
        Ok(PreparedImage { bytes: super::decode_base64(base64)?, span_tokens: 1 })
    }
    // What a request holds only counts while its pictures wait.
    pub struct Preparing;
    impl Preparing {
        pub fn new(_: &dyn Fn() -> bool, _: usize) -> Self {
            Preparing
        }
        pub fn holds(&self, _: usize) {}
        pub fn check(&self) -> Result<(), String> {
            Ok(())
        }
    }
}
mod vision_cache {
    pub fn global() {}
}
mod response_store {
    pub fn heap_bytes(_: &super::JsonVal) -> usize {
        0
    }
}

// ---- What the original makes, in the form in which the program writes it

fn number(out: &mut Vec<u8>, n: usize) {
    out.extend_from_slice(&(n as u32).to_le_bytes());
}

fn frame(out: &mut Vec<u8>, bytes: &[u8]) {
    number(out, bytes.len());
    out.extend_from_slice(bytes);
}

fn optional(out: &mut Vec<u8>, text: &Option<String>) {
    number(out, usize::from(text.is_some()));
    if let Some(text) = text {
        frame(out, text.as_bytes());
    }
}

fn blocks(out: &mut Vec<u8>, from: &[ContentBlock], places: &HashMap<usize, usize>) {
    number(out, from.len());
    for block in from {
        match block {
            ContentBlock::Text(text) => {
                number(out, 0);
                frame(out, text.as_bytes());
            }
            ContentBlock::Tools { schemas, instruction } => {
                number(out, 1);
                frame(out, schemas.as_bytes());
                frame(out, instruction.as_bytes());
            }
            ContentBlock::ResponseFormat(text) => {
                number(out, 2);
                frame(out, text.as_bytes());
            }
            ContentBlock::Image(at) => {
                number(out, 3);
                number(out, places.get(at).copied().unwrap_or(*at));
            }
            ContentBlock::ToolResult { id, blocks: inner } => {
                number(out, 4);
                frame(out, id.as_bytes());
                blocks(out, inner, places);
            }
            ContentBlock::Unsupported(kind) => {
                number(out, 5);
                frame(out, kind.as_bytes());
            }
        }
    }
}

fn message(out: &mut Vec<u8>, it: &ChatMessage) {
    frame(out, it.role.as_bytes());
    blocks(out, &it.blocks, &HashMap::new());
    optional(out, &it.reasoning);
    number(out, it.tool_calls.len());
    for call in &it.tool_calls {
        frame(out, call.name.as_bytes());
        number(out, call.params.len());
        for param in &call.params {
            frame(out, param.name.as_bytes());
            number(out, usize::from(param.is_string));
            frame(out, param.value.as_bytes());
        }
    }
    number(out, it.tool_call_ids.len());
    for id in &it.tool_call_ids {
        frame(out, id.as_bytes());
    }
    frame(out, it.tool_call_id.as_bytes());
    number(out, usize::from(it.has_tools));
    optional(out, &it.task);
    number(out, usize::from(it.wo_eos));
}

// ---- Requests

const WORDS: [&str; 16] = [
    "", "a", "get_weather", "é\u{1F600}", "a\\n\\\"b", "x-anthropic-billing-header: 1", "x-anthropic-billing-header: 1\\nrest", " \\n x-anthropic-billing-header\\n \\u2003", "ns::name", "::", "a::b::c", ":::",
    "text", "tool_use", "ns", "other",
];
const NUMBERS: [&str; 22] = [
    "0", "1", "-0", "1.0", "1.50", "-0.0", "1e5", "1E+16", "1e15", "123456789012345678", "9007199254740993.0", "0.1", "1e-5", "0.0001", "1e400", "-1e400", "1e-400", "5e-324", "1.7976931348623157e308", "2.5e-7",
    "123456789.123456789", "4.35",
];
const IDS: [&str; 6] = ["", "call_1", "call_2", "call_3", "call_4", "call_1"];

fn quoted(text: &str) -> String {
    format!("\"{text}\"")
}

fn word(r: &mut Random) -> String {
    quoted(r.pick(&WORDS))
}

fn anything(r: &mut Random, depth: usize) -> String {
    match r.below(if depth > 3 { 7 } else { 10 }) {
        0 => "null".into(),
        1 => "true".into(),
        2 | 3 => r.pick(&NUMBERS).to_string(),
        4..=6 => word(r),
        7 => format!("[{}]", (0..r.below(4)).map(|_| anything(r, depth + 1)).collect::<Vec<_>>().join(", ")),
        _ => {
            let names = ["type", "name", "a", "b", "é", "a", "description", "namespace"];
            format!("{{{}}}", (0..r.below(5)).map(|_| format!("\"{}\": {}", r.pick(&names), anything(r, depth + 1))).collect::<Vec<_>>().join(", "))
        }
    }
}

// The fields of an object. Now and then one is missing, twice there, or something else.
fn object(fields: Vec<(&str, String)>, strange: usize, r: &mut Random) -> String {
    let mut out = Vec::new();
    for (name, value) in fields {
        match r.below(strange) {
            0 => {}
            1 => out.push(format!("\"{name}\": {}", anything(r, 1))),
            2 => {
                out.push(format!("\"{name}\": {}", anything(r, 1)));
                out.push(format!("\"{name}\": {value}"));
            }
            _ => out.push(format!("\"{name}\": {value}")),
        }
    }
    format!("{{{}}}", out.join(", "))
}

fn list(items: Vec<String>) -> String {
    format!("[{}]", items.join(", "))
}

fn picture(r: &mut Random) -> String {
    let most = if r.below(6) == 0 { 6 } else { 4 };
    let data = ["QUJD", "QQ==", "/+8=", "iVBORw0KGgo=", "QUJ", ""][r.below(most)];
    if r.below(2) == 0 {
        let url = quoted(&format!("data:image/png;base64,{data}"));
        object(vec![("type", quoted("image_url")), ("image_url", format!("{{\"url\": {url}}}"))], 40, r)
    } else {
        let source = object(vec![("type", quoted("base64")), ("media_type", quoted("image/jpeg")), ("data", quoted(data))], 40, r);
        object(vec![("type", quoted("image")), ("source", source)], 40, r)
    }
}

fn content(r: &mut Random, depth: usize, pictures: bool) -> String {
    match r.below(10) {
        0 => anything(r, 0),
        1 => "null".into(),
        2..=4 => word(r),
        _ => {
            let count = if r.below(60) == 0 { 18 } else { r.below(5) };
            let items = (0..count).map(|_| match r.below(12) {
                0 => anything(r, 1),
                1 => {
                    let text = word(r);
                    object(vec![("type", quoted("thinking")), ("thinking", text)], 15, r)
                }
                2 => {
                    let kind = r.pick(&["document", "redacted_thinking", "tool_reference", "server_tool_use"]);
                    if r.below(2) == 0 { format!("{{\"type\": \"{kind}\"}}") } else { format!("{{\"type\": \"{kind}\", \"text\": {}}}", word(r)) }
                }
                3 | 4 if pictures => picture(r),
                5 | 6 if depth < 3 => {
                    let (id, inner) = (quoted(r.pick(&IDS)), content(r, depth + 1, pictures));
                    object(vec![("type", quoted("tool_result")), ("tool_use_id", id), ("content", inner)], 15, r)
                }
                7 => call(r, true),
                _ => {
                    let text = word(r);
                    object(vec![("type", quoted("text")), ("text", text)], 15, r)
                }
            });
            list(items.collect())
        }
    }
}

fn space(r: &mut Random) -> String {
    match r.below(4) {
        0 => "null".into(),
        1 => format!("{{\"name\": {}, \"description\": {}}}", if r.below(8) == 0 { word(r) } else { quoted("ns") }, word(r)),
        _ if r.below(12) == 0 => quoted(r.pick(&["a::b", ""])),
        _ => quoted(r.pick(&["ns", "ns", "ns", "other"])),
    }
}

fn tool_name(r: &mut Random) -> String {
    if r.below(25) == 0 {
        return quoted(r.pick(&["a::b::c", "", "::", ":::"]));
    }
    quoted(r.pick(&["get_weather", "get_weather", "get_weather", "search", "search", "ns::get", "ns::search", "say \\\"hi\\\"", "é", ":"]))
}

fn arguments_of(r: &mut Random) -> String {
    let value = object(vec![("city", quoted("Paris")), ("days", r.pick(&NUMBERS).to_string()), ("deep", anything(r, 1))], 8, r);
    let once = json_escape(&value);
    match r.below(6) {
        0 | 1 => value,
        2 | 3 => quoted(&once),
        4 => quoted(&json_escape(&quoted(&once))),
        _ => anything(r, 0),
    }
}

fn call(r: &mut Random, other: bool) -> String {
    let (id, name, given) = (quoted(r.pick(&IDS)), tool_name(r), arguments_of(r));
    if other {
        return object(vec![("type", quoted("tool_use")), ("id", id), ("name", name), ("input", given)], 25, r);
    }
    let mut func = vec![("name", name), ("arguments", given)];
    if r.below(6) == 0 {
        func.push(("namespace", space(r)));
    }
    if r.below(9) == 0 {
        func.push(("id", quoted("call_4")));
    }
    let func = object(func, 25, r);
    let mut fields = vec![("id", id), ("type", quoted("function")), ("function", func)];
    if r.below(6) == 0 {
        fields.push(("namespace", space(r)));
    }
    object(fields, 25, r)
}

fn tool(r: &mut Random) -> String {
    let schema = object(vec![("type", quoted("object")), ("properties", anything(r, 1))], 20, r);
    let mut inner = vec![("name", tool_name(r)), ("description", word(r))];
    if r.below(5) == 0 {
        inner.push(("namespace", space(r)));
    }
    if r.below(3) == 0 {
        inner.push(("strict", "true".into()));
    }
    let mut fields;
    if r.below(2) == 0 {
        inner.push(("parameters", schema));
        fields = vec![("type", quoted("function")), ("function", object(inner, 40, r))];
    } else {
        fields = inner;
        fields.push(("input_schema", schema));
    }
    if r.below(6) == 0 {
        fields.push(("namespace", space(r)));
    }
    object(fields, 60, r)
}

fn tools(r: &mut Random) -> String {
    list((0..r.below(4)).map(|_| tool(r)).collect())
}

fn one_message(r: &mut Random) -> String {
    let role = r.pick(&["user", "user", "user", "assistant", "assistant", "tool", "tool", "system", "developer", "latest_reminder", "Zebra"]);
    let pictures = matches!(role, "user" | "tool") || r.below(30) == 0;
    let mut fields = vec![("role", quoted(role)), ("content", content(r, 0, pictures))];
    if role == "tool" || r.below(20) == 0 {
        fields.push(("tool_call_id", quoted(r.pick(&IDS))));
    }
    if role == "assistant" {
        if r.below(2) == 0 {
            fields.push(("tool_calls", list((0..r.below(5)).map(|_| call(r, false)).collect())));
        }
        if r.below(4) == 0 {
            fields.push((["reasoning_content", "reasoning"][r.below(2)], word(r)));
        }
        if r.below(5) == 0 {
            fields.push(("wo_eos", r.pick(&["true", "false", "1"]).to_string()));
        }
    }
    let instructs = matches!(role, "system" | "developer");
    if r.below(if instructs { 3 } else { 30 }) == 0 {
        fields.push(("tools", tools(r)));
    }
    if r.below(if instructs { 3 } else { 30 }) == 0 {
        fields.push(("response_format", anything(r, 0)));
    }
    if r.below(9) == 0 {
        fields.push(("task", quoted(r.pick(&["action", "query", ""]))));
    }
    object(fields, 70, r)
}

// The name of a call or of the one that an answer belongs to: now and then none, another call's, or one that no call has.
fn name_of(at: usize, count: usize, r: &mut Random) -> String {
    match r.below(12) {
        0 => String::new(),
        1 => format!("c{}", r.below(count)),
        2 => "nothing".into(),
        _ => format!("c{at}"),
    }
}

// Many calls, and their answers in many messages with others in between. The answers have numbers in the order in which
// they come.
fn busy(r: &mut Random) -> String {
    let mut messages = vec!["{\"role\": \"user\", \"content\": \"go\"}".to_string()];
    let mut number = 0;
    for _ in 0..1 + r.below(3) {
        let count = [1, 2, 3, 5, 7, 12, 33, 64, 100, 257][r.below(10)];
        let calls = (0..count).map(|at| {
            format!("{{\"id\": \"{}\", \"function\": {{\"name\": \"go\", \"arguments\": {{}}}}}}", name_of(at, count, r))
        });
        let calls = list(calls.collect());
        messages.push(format!("{{\"role\": \"assistant\", \"content\": null, \"tool_calls\": {calls}}}"));
        let mut order: Vec<usize> = (0..count).collect();
        match r.below(3) {
            0 => {}
            1 => order.reverse(),
            _ => (1..count).for_each(|at| order.swap(at, r.below(at + 1))),
        }
        let apart = [0, 2, 10, 40][r.below(4)];
        for at in order {
            let id = name_of(at, count, r);
            number += 1;
            messages.push(if r.below(4) > 0 {
                format!("{{\"role\": \"tool\", \"tool_call_id\": \"{id}\", \"content\": \"{number}\"}}")
            } else {
                let answer = format!("{{\"type\": \"tool_result\", \"tool_use_id\": \"{id}\", \"content\": \"{number}\"}}");
                format!("{{\"role\": \"user\", \"content\": [{{\"type\": \"text\", \"text\": \"and\"}}, {answer}]}}")
            });
            if apart > 0 && r.below(apart) == 0 {
                let role = r.pick(&["assistant", "system", "user"]);
                messages.push(format!("{{\"role\": \"{role}\", \"content\": \"so\"}}"));
            }
        }
    }
    format!("{{\"messages\": {}}}", list(messages))
}

// Whether the numbers of the answers in a message don't rise any more.
fn is_moved(it: &ChatMessage) -> bool {
    let mut last = 0;
    it.blocks.iter().any(|block| {
        let ContentBlock::ToolResult { blocks, .. } = block else { return false };
        let [ContentBlock::Text(text)] = &blocks[..] else { return false };
        let Ok(number) = text.parse::<usize>() else { return false };
        std::mem::replace(&mut last, number) > number
    })
}

fn body(r: &mut Random) -> String {
    if r.below(20) == 0 {
        return busy(r);
    }
    let mut fields = Vec::new();
    if r.below(4) == 0 {
        let pictures = r.below(20) == 0;
        fields.push(("system", content(r, 0, pictures)));
    }
    let count = r.below(9);
    if count > 0 || r.below(4) == 0 {
        fields.push(("messages", list((0..count).map(|_| one_message(r)).collect())));
    }
    if r.below(2) == 0 {
        fields.push(("tools", tools(r)));
    }
    if r.below(3) == 0 {
        let choice = match r.below(10) {
            0 | 1 => quoted(r.pick(&["none", "auto", "required", "any", "function", "some"])),
            2..=4 => format!("{{\"type\": \"function\", \"function\": {{\"name\": {}}}}}", tool_name(r)),
            5 => format!("{{\"type\": \"tool\", \"name\": {}}}", tool_name(r)),
            6 => format!("{{\"type\": \"{}\"}}", r.pick(&["none", "auto", "any", "tool", "required"])),
            7 => format!("{{\"function\": {{\"name\": {}}}}}", tool_name(r)),
            8 => format!("{{\"name\": {}}}", tool_name(r)),
            _ => anything(r, 0),
        };
        fields.push(("tool_choice", choice));
    }
    object(fields, 70, r)
}

// Texts of floats: their own shortest ones, those in the middle of two, and any digits.
fn float(r: &mut Random) -> String {
    let bits = match r.below(6) {
        0 => r.next() % (1 << 62),
        1 => r.below(1 << 20) as u64,
        2 => (r.below(2046) as u64 + 1) << 52,
        3 => ((r.below(2046) as u64 + 1) << 52) - 1 - r.below(3) as u64,
        4 => (r.below(1 << 30) as f64 / [1.0, 2.0, 10.0, 100.0, 1000.0, 1024.0][r.below(6)]).to_bits(),
        _ => (r.below(100_000) as f64 * 10f64.powi(r.below(60) as i32 - 30)).to_bits(),
    };
    let value = f64::from_bits(bits % (2047 << 52));
    let mut out = match r.below(5) {
        0 => format!("{value:e}"),
        1 => format!("{value:?}"),
        2 => format!("{value:.*e}", r.below(25)),
        3 => format!("{:.60e}", value),
        _ => format!("{}.{}e{}", r.below(1000), r.next(), r.below(700) as i32 - 350),
    };
    if !out.contains(['.', 'e']) {
        out += ".0";
    }
    if r.below(3) == 0 { format!("-{out}") } else { out }
}

fn main() {
    let (program, mut random, count) = arguments();
    let r = &mut random;
    let mut input = Vec::new();
    let bodies: Vec<(bool, String)> = (0..count).map(|_| (r.below(9) > 0, body(r))).collect();
    let floats: Vec<String> = (0..count).map(|_| if r.below(20) == 0 { r.pick(&NUMBERS).to_string() } else { float(r) }).collect();
    let values: Vec<String> = (0..count).map(|_| anything(r, 0)).collect();
    for (sees, text) in &bodies {
        number(&mut input, 0);
        number(&mut input, usize::from(*sees));
        frame(&mut input, text.as_bytes());
    }
    for text in &floats {
        number(&mut input, 1);
        frame(&mut input, text.as_bytes());
    }
    for text in &values {
        number(&mut input, 2);
        frame(&mut input, text.as_bytes());
    }
    // More salts than have room, so that old ones go. Some come again soon, and some late.
    let salts: Vec<String> = (0..count).map(|at| format!("salt {}", if r.below(3) == 0 { r.below(count) } else { at - r.below(at.min(20_000) + 1) })).collect();
    for salt in &salts {
        number(&mut input, 3);
        frame(&mut input, salt.as_bytes());
    }
    let mut answers = Answers::to(&program, input);
    let (mut fine, mut messages, mut calls, mut pictures, mut moved) = (0, 0, 0, 0, 0);
    let mut refused: HashMap<String, usize> = HashMap::new();
    for (sees, text) in &bodies {
        let Ok(root) = parse_json(text) else {
            answers.want_number(0, text);
            continue;
        };
        answers.want_number(1, text);
        answers.want_number(usize::from(request_has_tools_enabled(&root)), text);
        answers.want_number(usize::from(is_mandatory_tool_choice(&root)), text);
        match parse_chat_messages_with_images(&root, *sees) {
            Ok((found, images)) => {
                answers.want_number(0, text);
                let mut wanted = Vec::new();
                number(&mut wanted, found.len());
                found.iter().for_each(|it| message(&mut wanted, it));
                number(&mut wanted, images.len());
                images.iter().for_each(|it| frame(&mut wanted, &it.bytes));
                let said = &answers.bytes[answers.at..answers.bytes.len().min(answers.at + wanted.len())];
                assert!(said == wanted, "for {text}\n  {:?}\nand not\n  {:?}\n  {found:?}", String::from_utf8_lossy(said), String::from_utf8_lossy(&wanted));
                answers.at += wanted.len();
                fine += 1;
                messages += found.len();
                calls += found.iter().map(|it| it.tool_calls.len()).sum::<usize>();
                pictures += images.len();
                moved += usize::from(found.iter().any(is_moved));
            }
            Err(said) => {
                answers.want_number(1, text);
                answers.want(said.as_bytes(), text);
                *refused.entry(said.split('\'').next().unwrap().to_string()).or_insert(0) += 1;
            }
        }
    }
    for text in &floats {
        answers.want(python_number(text).as_bytes(), text);
    }
    for text in &values {
        answers.want_number(1, text);
        answers.want(parse_json(text).unwrap().to_python_json().as_bytes(), text);
    }
    let mut most = 0;
    for salt in &salts {
        let id = cache_salt_id(salt).unwrap() as usize;
        answers.want_number(id, salt);
        most = most.max(id);
    }
    answers.end();
    println!("{count} bodies the same: {fine} read, with {messages} messages, {calls} calls and {pictures} pictures, {moved} with answers in another order. {count} numbers and {count} values the same. {count} salts have the same numbers, up to {most}");
    let mut refused: Vec<_> = refused.into_iter().collect();
    refused.sort();
    refused.iter().for_each(|(said, count)| println!("{count:7} {said}"));
}
