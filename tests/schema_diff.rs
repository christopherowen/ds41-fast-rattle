// Compares `schema`, `grammar` and `masks` with the original that they replace, by way of the program `schema_run`. DS41 is a
// checkout of ds41-fast at the commit in upstreams.json.
//   cp $DS41/front/src/json_schema.rs tests/schema_diff.rs made/ && cd made && rustc -O schema_diff.rs
//   ./schema_diff COUNT SEED ./schema_run [TOKENS]
//
// Each case is a schema, or a format with a schema, and an answer. The original says whether it takes the schema. Then it
// leads the way through an answer, mostly by tokens that may come, and says for each step which tokens may come after a few
// drafts and what the token that was taken leads to. The program has to say the same. A schema is left out if the original refuses it because
// its names and words are too many for one of its tables, which is a limit that the port doesn't have.
// The vocabulary is small. TOKENS adds made-up words until it has so many, to see how long the rows take.
#![allow(dead_code)]

mod json_schema;

use json_schema::{AdvanceStatus, CompiledSchema, SchemaMask, SchemaSession, VocabTrie};
use std::io::{Read, Write};
use std::sync::Arc;

// What the original needs of its other files.
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        if let JsonVal::Obj(entries) = self { entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v) } else { None }
    }
    fn as_str(&self) -> Option<&str> {
        if let JsonVal::Str(s) = self { Some(s) } else { None }
    }
    fn as_bool(&self) -> Option<bool> {
        if let JsonVal::Bool(b) = self { Some(*b) } else { None }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        if let JsonVal::Arr(a) = self { Some(a) } else { None }
    }
    fn to_json_string(&self) -> String {
        match self {
            JsonVal::Null => "null".into(),
            JsonVal::Bool(b) => b.to_string(),
            JsonVal::Num(n) => n.clone(),
            JsonVal::Str(s) => format!("{s:?}"),
            JsonVal::Arr(items) => format!("[{}]", items.iter().map(|v| v.to_json_string()).collect::<Vec<_>>().join(",")),
            JsonVal::Obj(entries) => {
                format!("{{{}}}", entries.iter().map(|(k, v)| format!("{k:?}:{}", v.to_json_string())).collect::<Vec<_>>().join(","))
            }
        }
    }
}

mod ffi {
    use std::ffi::c_void;
    pub struct Ds41GrammarHooks {
        pub user_ctx: *mut c_void,
        pub build_verify_masks: Option<unsafe extern "C" fn(*mut c_void, *const i32, usize, u32, *mut u32, *mut u8) -> i32>,
        pub advance_committed: Option<unsafe extern "C" fn(*mut c_void, *const i32, usize) -> i32>,
        pub destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    }
    pub struct OwnedGrammarHooks(pub Ds41GrammarHooks);
    impl OwnedGrammarHooks {
        pub unsafe fn from_raw(hooks: Ds41GrammarHooks) -> Self {
            Self(hooks)
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
    fn of<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
    fn mix<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

const NAMES: &[&str] = &[
    "a", "ab", "abc", "b", "name", "na", "nam", "id", "", " ", "é", "éa", "日本", "日", "😀", "x\"y", "\\", "\\n", "\n", "\t\u{1}", "\u{7f}", "type", "null",
    "0", "a/b", "\u{1f}", "\u{8}\u{c}\r",
];
const COUNTS: &[&str] = &[
    "0", "1", "2", "3", "4", "0", "1", "2", "3", "5", "-0", "1.0", "2e0", "0.2e1", "20e-1", "1e1", "0.0", "-0.0e5", "3.000", "300e-2", "1E+0",
];
const ODD_NUMBERS: &[&str] = &[
    "-1", "1.5", "0.1", "1e-1", "18446744073709551615", "18446744073709551616", "1844674407370955161.5e1", "1e19", "1e20", "1e1000000", "1e1000001",
    "0e1000001", "0e99999999999999999999", "1e99999999999999999999", "1e-1000001", "01", "1.", ".5", "+1", "-", "", "1e", "1e+", "--1", "0x1", "1 ",
    "10000000000000000000000000000e-28", "0.00000000000000000000001e23",
];
const NUMBERS: &[&str] = &[
    "0", "-0", "1", "2", "12", "123", "-1", "-12", "1.5", "0.5", "1.0", "100", "1e2", "1E2", "1e+2", "10e-1", "1.50", "15e-1", "-1.5e3", "1e100", "0.0", "0e5",
];
const TYPES: &[&str] = &["object", "array", "string", "integer", "number", "boolean", "null"];

fn text(s: &str) -> JsonVal {
    JsonVal::Str(s.to_string())
}
fn number(s: &str) -> JsonVal {
    JsonVal::Num(s.to_string())
}

fn some_value(rng: &mut Rng, deep: usize) -> JsonVal {
    match rng.below(if deep == 0 { 5 } else { 7 }) {
        0 => JsonVal::Null,
        1 => JsonVal::Bool(rng.one_in(2)),
        2 => number(rng.of(NUMBERS)),
        3 => number(rng.of(ODD_NUMBERS)),
        4 => text(rng.of(NAMES)),
        5 => JsonVal::Arr((0..rng.below(3)).map(|_| some_value(rng, deep - 1)).collect()),
        _ => JsonVal::Obj((0..rng.below(3)).map(|_| (rng.of(NAMES).to_string(), some_value(rng, deep - 1))).collect()),
    }
}

fn word(rng: &mut Rng) -> JsonVal {
    match rng.below(12) {
        0 => JsonVal::Null,
        1 | 2 => JsonVal::Bool(rng.one_in(2)),
        3..=6 => number(rng.of(NUMBERS)),
        _ => text(rng.of(NAMES)),
    }
}

const FAR_LIMITS: &[&str] = &[
    "1e46", "1e47", "1e48", "1e49", "-1e46", "-1e47", "-1e48", "999999999999999999999999999999999999999999999999", "9999999999999999999999999999999999999999999999991e-1",
    "100000000000000000000000000000000000000000000000", "1000000000000000000000000000000000000000000000000", "-99999999999999999999999999999999999999999999999",
    "-999999999999999999999999999999999999999999999999", "1e-45", "1e-46", "1e-47", "9e-47", "-1e-45", "-1e-46", "-1e-47", "1e-400", "-1e-400", "1e400", "-1e400", "1e1000000",
    "1e-1000000", "0.9999999999999999999999999999999999999999999999", "0.99999999999999999999999999999999999999999999991", "0.00000000000000000000000000000000000000000000001",
    "12345678901234567890123456789012345678901234567.8", "1.0000000000000000000000000000000000000000000001", "0", "-0", "0.0", "-0e7", "0e-9",
];

fn limit(rng: &mut Rng) -> String {
    match rng.below(8) {
        0 => rng.of(NUMBERS).to_string(),
        1 => rng.of(FAR_LIMITS).to_string(),
        2 => (rng.below(41) as i64 - 20).to_string(),
        _ => {
            // Mostly a few digits, and sometimes more than fit.
            let digits = |rng: &mut Rng, few: usize| {
                let most = if rng.one_in(6) { 50 } else { few };
                (0..1 + rng.below(most)).map(|_| char::from(b'0' + *rng.of(&[0, 0, 1, 2, 5, 9, 9, 8]))).collect::<String>()
            };
            let mut text = String::from(if rng.one_in(3) { "-" } else { "" });
            let front = digits(rng, 4);
            let front = front.trim_start_matches('0');
            text.push_str(if front.is_empty() { "0" } else { front });
            if rng.one_in(2) {
                text.push('.');
                text.push_str(&digits(rng, 3));
            }
            if rng.one_in(5) {
                let most = if rng.one_in(4) { 60 } else { 4 };
                text.push_str(&format!("{}{}{}", rng.of(&["e", "E"]), rng.of(&["", "+", "-"]), rng.below(most)));
            }
            text
        }
    }
}

// A number close to this one: another last digit, or a few digits more or fewer.
fn close_to(rng: &mut Rng, limit: &str) -> String {
    let mut bytes = limit.as_bytes().to_vec();
    let last = bytes.iter().position(|&c| c == b'e' || c == b'E').unwrap_or(bytes.len());
    match rng.below(5) {
        0 => {}
        1 if bytes[last - 1] != b'0' || last > 2 => bytes[last - 1] = b'0' + rng.below(10) as u8,
        2 if bytes[..last].contains(&b'.') => bytes.insert(last, b'0' + rng.below(10) as u8),
        3 if !bytes[..last].contains(&b'.') => {
            bytes.insert(last, b'0' + rng.below(10) as u8);
            bytes.insert(last, b'.');
        }
        _ => {
            if bytes[0] == b'-' {
                bytes.remove(0);
            } else {
                bytes.insert(0, b'-');
            }
        }
    }
    String::from_utf8(bytes).unwrap()
}

fn some_names(rng: &mut Rng, most: usize) -> Vec<String> {
    let mut names: Vec<String> = NAMES.iter().map(|s| s.to_string()).collect();
    rng.mix(&mut names);
    names.truncate(rng.below(most + 1));
    names
}

fn node(rng: &mut Rng, depth: usize, nest: usize) -> JsonVal {
    let mut entries: Vec<(String, JsonVal)> = Vec::new();
    let mut types: Vec<&str> = TYPES.to_vec();
    rng.mix(&mut types);
    types.truncate(if rng.below(10) < 6 { 1 } else { 1 + rng.below(4) });
    if depth < nest && !types.contains(&"object") && !types.contains(&"array") {
        types[0] = if rng.one_in(2) { "object" } else { "array" };
    }
    let is_free = rng.one_in(12);
    if !is_free {
        if types.len() == 1 && !rng.one_in(6) {
            entries.push(("type".into(), text(types[0])));
        } else {
            entries.push(("type".into(), JsonVal::Arr(types.iter().map(|t| text(t)).collect())));
        }
        if types.contains(&"object") {
            let mut names = Vec::new();
            if !rng.one_in(8) {
                names = some_names(rng, if depth < 3 { 5 } else { 2 });
                if depth < nest && names.is_empty() {
                    names.push("a".into());
                }
                let values = names.iter().map(|n| (n.clone(), node(rng, depth + 1, nest))).collect();
                entries.push(("properties".into(), JsonVal::Obj(values)));
            }
            if rng.below(3) > 0 {
                let mut needed: Vec<String> = names.iter().filter(|_| rng.one_in(2)).cloned().collect();
                if rng.one_in(6) {
                    for name in some_names(rng, 2) {
                        if !needed.contains(&name) {
                            needed.push(name);
                        }
                    }
                }
                rng.mix(&mut needed);
                entries.push(("required".into(), JsonVal::Arr(needed.iter().map(|n| text(n)).collect())));
            }
            if rng.below(5) < 4 {
                entries.push(("additionalProperties".into(), JsonVal::Bool(rng.one_in(4))));
            }
        }
        if types.contains(&"array") {
            if depth < nest || !rng.one_in(5) {
                entries.push(("items".into(), node(rng, depth + 1, nest)));
            }
            if rng.one_in(3) {
                entries.push(("minItems".into(), number(rng.of(COUNTS))));
            }
            if rng.one_in(2) {
                entries.push(("maxItems".into(), number(rng.of(COUNTS))));
            }
        }
        if types.contains(&"string") {
            if rng.one_in(3) {
                entries.push(("minLength".into(), number(rng.of(COUNTS))));
            }
            if rng.one_in(2) {
                entries.push(("maxLength".into(), number(rng.of(COUNTS))));
            }
        }
    }
    let mut limits: Vec<String> = Vec::new();
    if !is_free && (types.contains(&"integer") || types.contains(&"number")) && rng.below(3) > 0 {
        for key in ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"] {
            if rng.below(5) < 2 {
                let one = if limits.is_empty() || rng.one_in(3) { limit(rng) } else { close_to(rng, &limits[0].clone()) };
                entries.push((key.into(), number(&one)));
                limits.push(one);
            }
        }
    }
    if rng.one_in(6) {
        let count = if rng.one_in(60) { rng.below(5000) } else { 1 + rng.below(8) };
        let near = |rng: &mut Rng| {
            if limits.is_empty() || rng.one_in(3) {
                word(rng)
            } else {
                let one = rng.of(&limits).clone();
                number(&close_to(rng, &one))
            }
        };
        entries.push(("enum".into(), JsonVal::Arr((0..count).map(|_| near(rng)).collect())));
    }
    if rng.one_in(10) {
        let key = *rng.of(&["title", "description", "$schema", "default"]);
        entries.push((key.into(), if key == "default" { some_value(rng, 2) } else { text("some words") }));
    }
    rng.mix(&mut entries);
    JsonVal::Obj(entries)
}

const KEYS: &[&str] = &[
    "type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems", "minLength", "maxLength", "enum", "title", "description",
    "$schema", "default", "pattern", "oneOf", "Type", "", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
];

// Changes something somewhere, so that the schema is mostly wrong.
fn spoil(rng: &mut Rng, schema: &mut JsonVal) {
    let JsonVal::Obj(entries) = schema else {
        *schema = some_value(rng, 1);
        return;
    };
    if rng.one_in(2) {
        for (key, value) in entries.iter_mut() {
            if key == "items" && rng.one_in(2) {
                return spoil(rng, value);
            }
            if let (true, JsonVal::Obj(inside)) = (key == "properties", value) {
                if !inside.is_empty() && rng.below(3) > 0 {
                    let i = rng.below(inside.len());
                    if rng.one_in(6) {
                        inside[i].0 = "long".repeat(127 + rng.below(3));
                        return;
                    }
                    return spoil(rng, &mut inside[i].1);
                }
            }
        }
    }
    let i = rng.below(entries.len() + 1);
    match rng.below(6) {
        0 if i < entries.len() => entries[i].1 = some_value(rng, 2),
        1 if i < entries.len() => entries[i].0 = rng.of(KEYS).to_string(),
        2 if i < entries.len() => {
            if let JsonVal::Arr(items) = &mut entries[i].1 {
                items.push(some_value(rng, 1));
            }
        }
        3 if i < entries.len() => {
            entries.remove(i);
        }
        4 => {
            let key = *rng.of(&[
                "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
            ]);
            entries.retain(|(k, _)| k != key);
            entries.push((key.into(), number(rng.of(ODD_NUMBERS))));
        }
        _ => entries.push((rng.of(KEYS).to_string(), some_value(rng, 2))),
    }
}

// Schemas at the limits: many names, long names, and many schemas.
fn large(rng: &mut Rng) -> JsonVal {
    let object = |entries: Vec<(&str, JsonVal)>| JsonVal::Obj(entries.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
    match rng.below(4) {
        0 => {
            let count = 126 + rng.below(4);
            let names: Vec<String> = (0..count).map(|i| format!("{i:x}")).collect();
            let needed = 124 + rng.below(6);
            let from = rng.below(8);
            object(vec![
                ("type", text("object")),
                ("properties", JsonVal::Obj(names.iter().map(|n| (n.clone(), object(vec![("type", text("integer"))]))).collect())),
                ("required", JsonVal::Arr((from..from + needed).map(|i| text(&format!("{i:x}"))).collect())),
                ("additionalProperties", JsonVal::Bool(rng.one_in(2))),
            ])
        }
        1 => {
            let long = "n".repeat(510 + rng.below(4));
            object(vec![
                ("type", text("object")),
                ("properties", JsonVal::Obj(vec![(long.clone(), object(vec![]))])),
                ("required", JsonVal::Arr(vec![text(if rng.one_in(2) { &long } else { "é" })])),
            ])
        }
        2 => {
            // 1 + 8 * (1 + 127) - 5 + 0..8 schemas, where 1023 are the most.
            let total = 1020 + rng.below(6);
            let mut left = total - 9;
            let mut parts = Vec::new();
            for i in 0..8 {
                let here = left.min(127);
                left -= here;
                parts.push((
                    format!("p{i}"),
                    object(vec![
                        ("type", text("object")),
                        ("properties", JsonVal::Obj((0..here).map(|j| (format!("{j:x}"), object(vec![("type", text("null"))]))).collect())),
                    ]),
                ));
            }
            let mut schema = object(vec![("type", text("object")), ("properties", JsonVal::Obj(parts))]);
            for _ in 0..left {
                schema = object(vec![("type", text("array")), ("items", schema)]);
            }
            schema
        }
        _ => {
            let count = 4094 + rng.below(4);
            object(vec![("enum", JsonVal::Arr((0..count).map(|i| number(&(i % 700).to_string())).collect()))])
        }
    }
}

const FIELDS: &[&str] = &["type", "json_schema", "name", "schema", "strict", "description", "Name", "schemas"];

fn some_field(rng: &mut Rng) -> (String, JsonVal) {
    let value = if rng.one_in(2) { JsonVal::Null } else { some_value(rng, 1) };
    (rng.of(FIELDS).to_string(), value)
}

// What a request says of the form of its answer. It is mostly right.
fn format(rng: &mut Rng, schema: JsonVal, inline: bool) -> JsonVal {
    let kind = *rng.of(&["json_schema", "json_schema", "json_schema", "json_schema", "json_object", "text", "json", "Text"]);
    let mut entries: Vec<(String, JsonVal)> = Vec::new();
    if kind == "json_schema" {
        entries.push(("schema".into(), schema));
        if !rng.one_in(20) {
            entries.push(("name".into(), text(if rng.one_in(20) { "" } else { "it" })));
        }
        if rng.one_in(3) {
            entries.push(("strict".into(), if rng.one_in(10) { some_value(rng, 1) } else { JsonVal::Bool(true) }));
        }
        if rng.one_in(3) {
            entries.push(("description".into(), if rng.one_in(10) { some_value(rng, 1) } else { text("words") }));
        }
        if !inline {
            if rng.one_in(6) {
                entries.push(some_field(rng));
            }
            rng.mix(&mut entries);
            let inside = if rng.one_in(30) { some_value(rng, 1) } else { JsonVal::Obj(entries) };
            entries = vec![("json_schema".into(), inside)];
        }
    }
    if !rng.one_in(30) {
        entries.push(("type".into(), if rng.one_in(30) { some_value(rng, 1) } else { text(kind) }));
    }
    if rng.one_in(5) {
        entries.push(some_field(rng));
    }
    rng.mix(&mut entries);
    if rng.one_in(60) { some_value(rng, 2) } else { JsonVal::Obj(entries) }
}

fn put(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}
fn put_text(out: &mut Vec<u8>, bytes: &[u8]) {
    put(out, bytes.len() as u32);
    out.extend_from_slice(bytes);
}
fn put_json(out: &mut Vec<u8>, value: &JsonVal) {
    match value {
        JsonVal::Null => put(out, 0),
        JsonVal::Bool(b) => {
            put(out, 1);
            put(out, *b as u32);
        }
        JsonVal::Num(n) => {
            put(out, 2);
            put_text(out, n.as_bytes());
        }
        JsonVal::Str(s) => {
            put(out, 3);
            put_text(out, s.as_bytes());
        }
        JsonVal::Arr(items) => {
            put(out, 4);
            put(out, items.len() as u32);
            items.iter().for_each(|v| put_json(out, v));
        }
        JsonVal::Obj(entries) => {
            put(out, 5);
            put(out, entries.len() as u32);
            entries.iter().for_each(|(k, v)| {
                put_text(out, k.as_bytes());
                put_json(out, v);
            });
        }
    }
}

fn vocabulary(rng: &mut Rng, most: usize) -> (Vec<Vec<u8>>, u32) {
    let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let more: &[&str] = &[
        "{\"", "\"}", "\":", "\": ", "\",\"", "\", \"", "{}", "[]", "[[", "]]", "}]", "],", "},", "true", "false", "null", "tr", "ue", "rue", "fal", "se", "nul", "ull,",
        "  ", "    ", "\n", "\n  ", "         ", " \t", "12", "00", "-1", "1.5", ".5", ".", "1e", "e+", "e5", "0.", "0}", "1]", "1,", "\\u", "\\u00", "00e9", "\\ud83d",
        "\\ude00", "\\n", "\\\"", "\\\\", "é", "日", "日本", "😀", "a\"", "name", "na", "ame\"", "ab", "\"a\"", "\"a\":", "\"name\":", "\"ab", "abc\":1", "type", "\\u001f", "\\u0001",
        "aaaa", "aaaaaaaa", "\"\"", "\"\":", "\":{\"", "\":[", "1,2", ",1", "\"b\":true", "\u{80}", "\"},", "null}", "true]", "0 ", " 0", "123", "-0", "-", "7", "e", "E-1",
    ];
    words.extend(more.iter().map(|s| s.as_bytes().to_vec()));
    words.extend([vec![0xe6, 0x97], vec![0xa5], vec![0xf0, 0x9f], vec![0x98, 0x80], vec![0xa5, b'"'], vec![0xc3], vec![0xa9, b'"']]);
    for _ in 0..40 {
        let mut one = rng.of(&words).clone();
        one.extend(rng.of(&words).clone());
        words.push(one);
    }
    // Some numbers are of no token, and some tokens have the same bytes.
    words.extend(vec![Vec::new(); 9]);
    words.push(b"true".to_vec());
    while words.len() < most {
        let mut one = if rng.one_in(2) { vec![b' '] } else { Vec::new() };
        for _ in 0..1 + rng.below(9) {
            one.push(*rng.of(b"eeettaaoinnshrdlucmfwypvbgkjqxz"));
        }
        words.push(one);
    }
    rng.mix(&mut words);
    let end = match rng.below(3) {
        0 => words.len() as u32 + rng.below(70) as u32,
        1 => words.iter().position(|w| w.is_empty()).unwrap() as u32,
        _ => words.len() as u32,
    };
    (words, end)
}

fn bits(row: &[u32]) -> Vec<u32> {
    (0..row.len() as u32 * 32).filter(|t| row[*t as usize / 32] >> (t % 32) & 1 == 1).collect()
}

struct Way<'a> {
    mask: &'a SchemaMask,
    words: &'a [Vec<u8>],
    end: u32,
    // How long the original took for the rows.
    spent: std::cell::Cell<std::time::Duration>,
}

impl Way<'_> {
    // A token that mostly may come, and rather one that leads to an end.
    fn token(&self, rng: &mut Rng, state: u32) -> u32 {
        if rng.one_in(40) {
            return rng.below(self.words.len() + 2) as u32;
        }
        let begun = std::time::Instant::now();
        let row = self.mask.allowed(state);
        self.spent.set(self.spent.get() + begun.elapsed());
        let may = bits(&row);
        if may.is_empty() {
            return rng.below(self.words.len()) as u32;
        }
        if may.contains(&self.end) && rng.one_in(3) {
            return self.end;
        }
        if rng.below(3) > 0 {
            let ends: Vec<u32> =
                may.iter().copied().filter(|t| self.words.get(*t as usize).is_some_and(|w| w.iter().any(|b| b"\"}],:".contains(b)))).collect();
            if !ends.is_empty() {
                return *rng.of(&ends);
            }
        }
        *rng.of(&may)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (count, seed): (usize, u64) = (args[1].parse().unwrap(), args[2].parse().unwrap());
    let mut rng = Rng(seed);
    let (words, end) = vocabulary(&mut rng, args.get(4).map_or(0, |most| most.parse().unwrap()));
    let pairs = words.iter().enumerate().map(|(i, w)| (i as u32, w.clone())).filter(|(_, w)| !w.is_empty()).collect();
    let vocab = Arc::new(VocabTrie::from_tokens(pairs, words.len(), Some(end)));
    let mut input = Vec::new();
    put(&mut input, words.len() as u32);
    words.iter().for_each(|w| put_text(&mut input, w));
    put(&mut input, end);

    let (mut taken, mut any, mut refused, mut left_out, mut steps_seen, mut rows_seen, mut done, mut dead, mut bits_seen) = (0, 0, 0, 0, 0, 0, 0, 0, 0usize);
    let mut reasons = std::collections::BTreeMap::new();
    let mut original = std::time::Duration::ZERO;
    let mut limited = 0;
    let mut expected: Vec<(String, Vec<u32>)> = Vec::new();
    while expected.len() < count {
        let nest = if rng.one_in(12) { 9 + rng.below(6) } else { rng.below(4) };
        let mut schema = if rng.one_in(150) { large(&mut rng) } else { node(&mut rng, 0, nest) };
        if rng.one_in(4) {
            spoil(&mut rng, &mut schema);
        }
        let kind = rng.below(12).saturating_sub(9) as u32;
        if kind > 0 {
            schema = format(&mut rng, schema, kind == 2);
        }
        let compiled = match kind {
            0 => CompiledSchema::compile_value(&schema).map(Some),
            1 => json_schema::compile_chat_response_format(&schema),
            _ => json_schema::compile_responses_text_format(&schema),
        };
        if let Err(why) = &compiled {
            if why.contains("trie nodes exceed") {
                left_out += 1;
                continue;
            }
            *reasons.entry(why.split('\'').next().unwrap().chars().filter(|c| !c.is_ascii_digit()).collect::<String>()).or_insert(0) += 1;
        }
        let until = if rng.one_in(5) { Some(rng.below(words.len()) as u32).filter(|t| *t != end) } else { None };
        let width = match rng.below(12) {
            0 => 1 + rng.below(vocab.words()),
            1 => vocab.words() + rng.below(3),
            _ => vocab.words(),
        };
        put(&mut input, kind);
        put_json(&mut input, &schema);
        put(&mut input, until.unwrap_or(u32::MAX));
        put(&mut input, width as u32);
        let mut want = Vec::new();
        let mut steps = Vec::new();
        let mut step_count = 0;
        match compiled {
            Err(_) => {
                refused += 1;
                want.push(0);
            }
            Ok(None) => {
                any += 1;
                want.push(2);
            }
            Ok(Some(compiled)) => {
                taken += 1;
                limited += schema.to_json_string().to_lowercase().contains("imum\":") as usize;
                want.push(1);
                let mask = Arc::new(compiled.into_mask(Arc::clone(&vocab), until));
                let mut session = SchemaSession::new(Arc::clone(&mask));
                let way = Way { mask: &mask, words: &words, end, spent: Default::default() };
                // Where the answer is, and nothing before it has begun.
                let mut place = if until.is_none() { Some(mask.start_state()) } else { None };
                let most = 1 + rng.below(40);
                while step_count < most {
                    step_count += 1;
                    let mut drafts: Vec<u32> = Vec::new();
                    let mut there = place;
                    for _ in 0..rng.below(6) {
                        let token = match there {
                            None if rng.one_in(2) => until.unwrap(),
                            None => rng.below(words.len()) as u32,
                            Some(state) => way.token(&mut rng, state),
                        };
                        drafts.push(token);
                        there = match there {
                            None if Some(token) == until => Some(mask.start_state()),
                            None => None,
                            Some(state) => Some(mask.step(state, token).unwrap_or(state)),
                        };
                    }
                    if rng.one_in(60) {
                        drafts.push(1 << 31 | 5);
                    }
                    put(&mut steps, drafts.len() as u32);
                    drafts.iter().for_each(|t| put(&mut steps, *t));
                    let signed: Vec<i32> = drafts.iter().map(|t| *t as i32).collect();
                    let mut rows = vec![0u32; width * (drafts.len() + 1)];
                    let mut known = vec![0u8; drafts.len() + 1];
                    let begun = std::time::Instant::now();
                    let made = session.build_verify_masks_into(&signed, width, &mut rows, &mut known);
                    way.spent.set(way.spent.get() + begun.elapsed());
                    match made {
                        Err(()) => want.push(0),
                        Ok(()) => {
                            want.push(1);
                            for (i, known) in known.iter().enumerate() {
                                want.push(*known as u32);
                                if *known == 1 {
                                    rows_seen += 1;
                                    let row = &rows[i * width..(i + 1) * width];
                                    bits_seen += row.iter().map(|w| w.count_ones() as usize).sum::<usize>();
                                    want.extend_from_slice(row);
                                }
                            }
                        }
                    }
                    let token = match place {
                        None if rng.one_in(3) => until.unwrap(),
                        None => rng.below(words.len()) as u32,
                        Some(state) => way.token(&mut rng, state),
                    };
                    let token = if rng.one_in(400) { 1 << 31 | 7 } else { token };
                    put(&mut steps, token);
                    steps_seen += 1;
                    let status = session.advance_committed(&[token as i32]);
                    want.push(match status {
                        AdvanceStatus::Continue => 0,
                        AdvanceStatus::Complete => 1,
                        AdvanceStatus::DeadEnd => 2,
                    });
                    match status {
                        AdvanceStatus::Continue => {
                            place = match place {
                                None if Some(token) == until => Some(mask.start_state()),
                                None => None,
                                Some(state) => mask.step(state, token),
                            };
                        }
                        AdvanceStatus::Complete => {
                            done += 1;
                            break;
                        }
                        AdvanceStatus::DeadEnd => {
                            dead += 1;
                            break;
                        }
                    }
                }
                original += way.spent.get();
            }
        }
        put(&mut input, step_count as u32);
        input.extend_from_slice(&steps);
        expected.push((schema.to_json_string(), want));
    }

    let mut child = std::process::Command::new(&args[3])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let begun = std::time::Instant::now();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&input);
    });
    let mut output = Vec::new();
    child.stdout.take().unwrap().read_to_end(&mut output).unwrap();
    writer.join().unwrap();
    let ended = child.wait().unwrap();
    let got: Vec<u32> = output.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut at = 0;
    for (i, (schema, want)) in expected.iter().enumerate() {
        let end = (at + want.len()).min(got.len());
        if got[at..end] != want[..] {
            let first = want.iter().zip(&got[at..end]).position(|(a, b)| a != b).unwrap_or(end - at);
            let shown: String = schema.chars().take(1500).collect();
            println!("case {i} differs at word {first} of {}: {:?} instead of {:?}", want.len(), got.get(at + first), want.get(first));
            println!("{shown}");
            std::process::exit(1);
        }
        at = end;
    }
    if at != got.len() || !ended.success() {
        println!("the program said too much, or stopped with {ended}");
        std::process::exit(1);
    }
    println!(
        "{} schemas are the same: {taken} taken, {limited} of these with limits for numbers, {any} for any text and {refused} refused. {steps_seen} tokens, {rows_seen} rows with {bits_seen} bits, {done} complete answers, \
         {dead} dead ends. {left_out} schemas left out. The program took {:.1} s, and the original {:.1} s for the rows.",
        expected.len(),
        begun.elapsed().as_secs_f64(),
        original.as_secs_f64()
    );
    for (why, count) in reasons {
        println!("  {count} {why}");
    }
}
