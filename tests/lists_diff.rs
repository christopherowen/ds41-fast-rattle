//! Compares `lists` with the original's `from_hf_json`: PROGRAM SEED COUNT.
//!
//! original tokenizer1214.rs: BpeTokenizer1214::from_hf_json, fn skip_ws, fn read_hex_quad, fn read_quoted_str
//! original tokenizer1214.rs: fn read_int, fn parse_json_i32, fn parse_json_str
//!
//! It makes files of tokens and merges with random layout, escapes and order, and knows which lists they have. Some
//! have names of parts where they don't count, brackets in texts, or large numbers, and some lack a part or have one
//! of another kind. `lists` has to give the lists, or to say which part is wrong. The original must give the same lists
//! for the files without such traps. For the others it is only counted.
//!
//! With `large FILE` for COUNT it writes a file with 128,000 tokens and about as many merges, for a look at the time.
//! With `file FILE` it compares the lists of that file, such as DeepSeek's own, and says how long `lists` takes.
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
include!(env!("ORIGINAL"));
include!("rust_diff_common.rs");

// Keeps the lists, which the original makes its tables of.
struct BpeTokenizer1214 {
    vocab: HashMap<String, i32>,
    special: HashMap<String, i32>,
    merges: Vec<(String, String)>,
}

impl BpeTokenizer1214 {
    fn from_parts(vocab: HashMap<String, i32>, special: HashMap<String, i32>, merges: Vec<(String, String)>) -> Self {
        BpeTokenizer1214 { vocab, special, merges }
    }
}

#[derive(Default, Debug)]
struct Lists {
    texts: Vec<(String, u32)>,
    specials: Vec<(String, u32)>,
    merges: Vec<(String, String)>,
}

// What the file has where a value could stand.
#[derive(Clone)]
enum Value {
    // As it is written.
    Raw(String),
    Text(String),
    List(Vec<Value>),
    Object(Vec<(String, Value)>),
}

use Value::{List, Object, Raw, Text};

fn blanks(r: &mut Random, out: &mut String) {
    while r.below(6) == 0 {
        out.push_str(r.pick(&[" ", "\n", "\t", "\r", "  "]));
    }
}

fn write_text(r: &mut Random, text: &str, escapes: bool, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if c < ' ' || escapes && r.below(4) == 0 => {
                c.encode_utf16(&mut [0; 2]).iter().for_each(|unit| write!(out, "\\u{unit:04x}").unwrap())
            }
            '/' if escapes => out.push_str("\\/"),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_value(r: &mut Random, value: &Value, layout: bool, out: &mut String) {
    let mut gap = |r: &mut Random, out: &mut String| if layout { blanks(r, out) };
    gap(r, out);
    match value {
        Raw(text) => out.push_str(text),
        Text(text) => write_text(r, text, layout, out),
        List(items) => {
            out.push('[');
            for (at, item) in items.iter().enumerate() {
                out.push_str(if at > 0 { "," } else { "" });
                write_value(r, item, layout, out);
            }
            gap(r, out);
            out.push(']');
        }
        Object(entries) => {
            out.push('{');
            for (at, (name, value)) in entries.iter().enumerate() {
                out.push_str(if at > 0 { "," } else { "" });
                gap(r, out);
                write_text(r, name, false, out);
                gap(r, out);
                out.push(':');
                write_value(r, value, layout, out);
            }
            gap(r, out);
            out.push('}');
        }
    }
    gap(r, out);
}

const PIECES: &[&str] =
    &["a", "b", "Ġ", "Ċ", "é", "ł", "漢", "😀", "\"", "\\", "/", "<", "｜", ">", ":", ",", "0", "th", "ing"];
const TRAPS: &[&str] = &[
    "}", "]", "{", "[", "\"merges\"", "\"vocab\"", "\"added_tokens\"", "\"id\"", "\"content\": \"x\"", "\n", "\u{0}",
];

fn piece(r: &mut Random, traps: bool) -> String {
    (0..1 + r.below(4)).map(|_| if traps && r.below(4) == 0 { r.pick(TRAPS) } else { r.pick(PIECES) }).collect()
}

fn name(name: &str) -> String {
    name.to_string()
}

fn plain(entries: &[(&str, &str)]) -> Value {
    Object(entries.iter().map(|(key, value)| (name(key), Raw(name(value)))).collect())
}

// A file, its lists, and if it has something at which the original may stumble.
struct Made {
    file: Value,
    lists: Lists,
    trapped: bool,
}

fn number(id: u32) -> Value {
    Raw(id.to_string())
}

// The model has so many tokens. The original refuses a file with others here, and ours in `Vocabulary::load`, which
// tokens_diff.rs compares.
const MODEL: usize = 129_280;
const VOCAB_SIZE: i32 = MODEL as i32;

fn made(r: &mut Random) -> Made {
    let trapped = r.below(3) == 0;
    let mut lists = Lists::default();
    // The original has IDs in an `i32`.
    let most = match r.below(8) {
        0 if trapped => 0x1_0000_0000,
        1 => 0x8000_0000,
        2 => MODEL + 5,
        _ => MODEL,
    };
    let mut names = std::collections::HashSet::new();
    for _ in 0..1 + r.below(12) {
        let text = piece(r, trapped);
        if names.insert(text.clone()) {
            lists.texts.push((text, r.below(most) as u32));
        }
    }
    for _ in 0..r.below(6) {
        lists.specials.push((format!("<｜{}｜>", piece(r, trapped)), r.below(most) as u32));
    }
    let pairs = r.below(3) > 0;
    for _ in 0..r.below(12) {
        lists.merges.push((piece(r, trapped), piece(r, trapped)));
    }
    let added = lists.specials.iter().map(|(text, id)| {
        let mut fields = vec![(name("id"), number(*id)), (name("content"), Text(text.clone()))];
        for other in ["single_word", "lstrip", "rstrip", "normalized", "special"] {
            fields.push((name(other), Raw(name(r.pick(&["true", "false"])))));
        }
        if r.below(3) == 0 {
            let at = r.below(fields.len());
            fields.swap(0, at);
        }
        if trapped && r.below(4) == 0 {
            fields.insert(0, (name("more"), plain(&[("id", "7"), ("content", "\"no\"")])));
        }
        Object(fields)
    });
    let added = List(added.collect());
    let mut vocab: Vec<_> = lists.texts.iter().map(|(text, id)| (text.clone(), number(*id))).collect();
    if trapped && r.below(4) == 0 {
        // A name that comes twice has its last value.
        let again = lists.texts[r.below(lists.texts.len())].0.clone();
        vocab.insert(0, (again.clone(), number(5)));
        let place = lists.texts.iter().position(|text| text.0 == again).unwrap();
        let moved = lists.texts.remove(place);
        lists.texts.insert(0, moved);
    }
    let merges = lists.merges.iter().map(|(left, right)| {
        // A space in the first part would end it there.
        let joined = Text(format!("{left} {right}"));
        if pairs && !left.contains(' ') { joined } else { List(vec![Text(left.clone()), Text(right.clone())]) }
    });
    let merges = List(merges.collect());
    let mut model = vec![
        (name("type"), Text(name("BPE"))),
        (name("dropout"), Raw(name("null"))),
        (name("unk_token"), Raw(name("null"))),
        (name("fuse_unk"), Raw(name("false"))),
        (name("vocab"), Object(vocab)),
        (name("merges"), merges),
    ];
    let mut file = vec![(name("version"), Text(name("1.0"))), (name("truncation"), Raw(name("null")))];
    let mut after = vec![(name("decoder"), plain(&[("type", "\"ByteLevel\""), ("trim_offsets", "true")]))];
    if trapped && r.below(2) == 0 {
        let trap = match r.below(4) {
            0 => (name("pre_tokenizer"), Object(vec![(name("vocab"), plain(&[("no", "1")]))])),
            1 => (name("normalizer"), Text(name("merges"))),
            2 => {
                let other = List(vec![plain(&[("id", "3"), ("content", "\"no\"")])]);
                (name("post_processor"), Object(vec![(name("added_tokens"), other)]))
            }
            _ => (name("normalizer"), Object(vec![(name("merges"), List(vec![Text(name("no no"))]))])),
        };
        if r.below(2) == 0 { file.push(trap) } else { after.push(trap) }
    }
    if r.below(4) == 0 {
        let (at, other) = (r.below(model.len()), r.below(model.len()));
        model.swap(at, other);
    }
    let mut parts = vec![(name("added_tokens"), added), (name("model"), Object(model))];
    if r.below(4) == 0 {
        parts.swap(0, 1);
    }
    file.extend(parts);
    file.extend(after);
    Made { file: Object(file), lists, trapped }
}

fn entry<'a>(value: &'a mut Value, key: &str) -> &'a mut Value {
    let Object(entries) = value else { panic!() };
    &mut entries.iter_mut().find(|entry| entry.0 == key).unwrap().1
}

fn without(value: &mut Value, key: &str) {
    let Object(entries) = value else { panic!() };
    entries.retain(|entry| entry.0 != key);
}

// Makes one thing wrong, and says what `lists` is to say of it.
fn spoiled(r: &mut Random, made: &mut Made) -> Option<String> {
    let other = |r: &mut Random, kinds: &[&str]| Raw(name(r.pick(kinds)));
    let no_id = ["1.0", "1e2", "-5", "-0", "4294967296", "99999999999999999999", "null", "\"7\"", "[7]", "true"];
    let no_list = ["null", "{}", "1", "\"[]\"", "{\"a\": []}"];
    let no_object = ["null", "[]", "1", "\"{}\"", "[{}]"];
    Some(match r.below(13) {
        0 => {
            without(&mut made.file, "added_tokens");
            name("it has no added_tokens")
        }
        1 => {
            *entry(&mut made.file, "added_tokens") = other(r, &no_list);
            name("added_tokens should be a list")
        }
        2 => {
            without(&mut made.file, "model");
            name("it has no model")
        }
        3 => {
            *entry(&mut made.file, "model") = other(r, &no_object);
            name("model should be an object")
        }
        4 | 5 => {
            let part = r.pick(&["vocab", "merges"]);
            without(entry(&mut made.file, "model"), part);
            format!("it has no model.{part}")
        }
        6 => {
            *entry(entry(&mut made.file, "model"), "vocab") = other(r, &no_object);
            name("model.vocab should be an object")
        }
        7 => {
            *entry(entry(&mut made.file, "model"), "merges") = other(r, &no_list);
            name("model.merges should be a list")
        }
        8 | 9 => {
            let List(items) = entry(&mut made.file, "added_tokens") else { panic!() };
            if items.is_empty() {
                return None;
            }
            let at = r.below(items.len());
            match r.below(5) {
                0 => without(&mut items[at], "id"),
                1 => without(&mut items[at], "content"),
                2 => *entry(&mut items[at], "id") = other(r, &no_id),
                3 => *entry(&mut items[at], "content") = other(r, &["null", "1", "[\"a\"]", "{}"]),
                _ => items[at] = other(r, &["null", "\"a\"", "[]", "{}"]),
            }
            format!("added_tokens[{at}] needs a whole number `id` below 2^32 and a text `content`")
        }
        10 => {
            let Object(entries) = entry(entry(&mut made.file, "model"), "vocab") else { panic!() };
            let mut names = std::collections::HashSet::new();
            if entries.iter().any(|entry| !names.insert(entry.0.clone())) {
                return None;
            }
            let at = r.below(entries.len());
            entries[at].1 = other(r, &no_id);
            format!("entry {at} of model.vocab needs a whole number below 2^32")
        }
        11 => {
            let List(items) = entry(entry(&mut made.file, "model"), "merges") else { panic!() };
            if items.is_empty() {
                return None;
            }
            let at = r.below(items.len());
            let no_pair = ["null", "\"ab\"", "\"\"", "[]", "[\"a\"]", "[\"a\", 1]", "[\"a\", \"b\", \"c\"]", "{}", "1"];
            items[at] = other(r, &no_pair);
            format!("model.merges[{at}] should be \"a b\" or [\"a\", \"b\"]")
        }
        _ => {
            made.file = other(r, &["null", "[]", "1", "\"model\"", "[{\"model\": {}}]"]);
            name("the file should be an object")
        }
    })
}

fn texts(answers: &mut Answers) -> String {
    (0..answers.number()).map(|_| char::from_u32(answers.number() as u32).unwrap()).collect()
}

fn listed(answers: &mut Answers) -> Vec<(String, u32)> {
    (0..answers.number()).map(|_| (texts(answers), answers.number() as u32)).collect()
}

// If the original has these lists. It keeps the last of two with the same text.
fn has(original: &BpeTokenizer1214, lists: &Lists) -> bool {
    let map = |list: &[(String, u32)]| list.iter().map(|(text, id)| (text.clone(), *id as i32)).collect();
    let (vocab, special): (HashMap<_, _>, HashMap<_, _>) = (map(&lists.texts), map(&lists.specials));
    original.vocab == vocab && original.special == special && original.merges == lists.merges
}

// GPT-2's letter for each byte.
fn letters() -> Vec<char> {
    let mut next = 255;
    let mut letter = |byte: u32| match byte {
        33..=126 | 161..=172 | 174..=255 => char::from_u32(byte).unwrap(),
        _ => {
            next += 1;
            char::from_u32(next).unwrap()
        }
    };
    (0..256).map(&mut letter).collect()
}

// As large as DeepSeek's file: a token for each byte, and one for each merge. Each merge adds a letter to a token.
fn large(path: &str) {
    let mut texts: Vec<String> = letters().iter().map(|letter| letter.to_string()).collect();
    let (mut merges, mut before) = (Vec::new(), (b'a'..=b'z').map(|c| char::from(c).to_string()).collect::<Vec<_>>());
    while texts.len() < 128_000 {
        let mut made = Vec::new();
        for (left, right) in before.iter().flat_map(|left| ('a'..='z').map(move |right| (left, right))) {
            if texts.len() < 128_000 {
                merges.push(Text(format!("{left} {right}")));
                made.push(format!("{left}{right}"));
                texts.push(format!("{left}{right}"));
            }
        }
        before = made;
    }
    let vocab = texts.into_iter().enumerate().map(|(id, text)| (text, number(id as u32))).collect();
    let added =
        (0..800).map(|n| Object(vec![(name("id"), number(128_000 + n)), (name("content"), Text(format!("<｜{n}｜>")))]));
    let model = Object(vec![(name("vocab"), Object(vocab)), (name("merges"), List(merges))]);
    let file = Object(vec![(name("added_tokens"), List(added.collect())), (name("model"), model)]);
    let mut out = String::new();
    write_value(&mut Random(1), &file, false, &mut out);
    fs::write(path, out).unwrap();
}

extern "C" {
    fn getrusage(who: i32, used: *mut [i64; 18]) -> i32;
}

// The processor time in seconds of all programs that have ended, and the most memory that one of them had, in MB.
fn used() -> (f64, i64) {
    let mut used = [0; 18];
    assert_eq!(unsafe { getrusage(-1, &mut used) }, 0);
    ((used[0] + used[2]) as f64 + (used[1] + used[3]) as f64 / 1e6, used[4] >> 10)
}

fn one_file(program: &str, path: &str) {
    let raw = fs::read(path).unwrap();
    let start = std::time::Instant::now();
    let original = BpeTokenizer1214::from_hf_json(Path::new(path)).unwrap();
    println!("the original reads {} bytes in {:.3} s, without its tables", raw.len(), start.elapsed().as_secs_f64());
    let nothing = br#"{"added_tokens": [], "model": {"vocab": {"a": 1}, "merges": []}}"#;
    for (what, file) in [("count", &nothing[..]), ("count", &raw), ("load", &raw), ("lists", &raw)] {
        let before = used().0;
        let mut answers = Answers::of(program, [what.as_bytes(), file].into_iter());
        let (after, most) = used();
        println!("`{what}` of {} bytes: {:.3} s, and {most} MB at most until now", file.len(), after - before);
        answers.want_number(0, &what);
        if what != "lists" {
            let counts: Vec<usize> = (0..3).map(|_| answers.number()).collect();
            println!("  {counts:?}{}", if what == "load" && answers.number() == 1 { ", and they fit together" } else { "" });
            answers.end();
            continue;
        }
        let (texts, specials) = (listed(&mut answers), listed(&mut answers));
        let merges: Vec<_> = (0..answers.number()).map(|_| (self::texts(&mut answers), self::texts(&mut answers))).collect();
        answers.end();
        // The original has maps, so a text that is there twice would show in the counts.
        assert_eq!((texts.len(), specials.len()), (original.vocab.len(), original.special.len()));
        let lists = Lists { texts, specials, merges };
        assert!(has(&original, &lists), "the original has other lists");
        let (texts, specials) = (lists.texts.len(), lists.specials.len());
        println!("{texts} tokens, {specials} added ones and {} merges, all the same", lists.merges.len());
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args[3] == "large" {
        return large(&args[4]);
    }
    if args[3] == "file" {
        return one_file(&args[1], &args[4]);
    }
    let (program, mut r, count) = arguments();
    let (mut files, mut wanted) = (Vec::new(), Vec::new());
    for _ in 0..count {
        let mut made = made(&mut r);
        let mut wrong = if r.below(3) == 0 { spoiled(&mut r, &mut made) } else { None };
        let mut text = String::new();
        write_value(&mut r, &made.file, true, &mut text);
        if wrong.is_none() && r.below(20) == 0 {
            // A file that ends too soon. Its last byte is a bracket or a blank after it.
            text.truncate(text.trim_end().len() - 1);
            wrong = Some(name("it isn't JSON: "));
        }
        files.push(text);
        wanted.push((made, wrong));
    }
    let mut answers = Answers::of(&program, files.iter().flat_map(|file| [&b"lists"[..], file.as_bytes()]));
    let path = std::env::temp_dir().join(format!("tokenizer-{}.json", std::process::id()));
    let (mut good, mut same, mut trapped, mut stumbled, mut refused, mut taken, mut large) = (0, 0, 0, 0, 0, 0, 0);
    for (file, (made, wrong)) in files.iter().zip(&wanted) {
        fs::write(&path, file).unwrap();
        let original = BpeTokenizer1214::from_hf_json(&path);
        let Some(wrong) = wrong else {
            good += 1;
            answers.want_number(0, file);
            assert_eq!(listed(&mut answers), made.lists.texts, "{file}");
            assert_eq!(listed(&mut answers), made.lists.specials, "{file}");
            let merges: Vec<_> = (0..answers.number()).map(|_| (texts(&mut answers), texts(&mut answers))).collect();
            assert_eq!(merges, made.lists.merges, "{file}");
            if made.lists.texts.iter().chain(&made.lists.specials).any(|text| text.1 as usize >= MODEL) {
                // A trap can hide such a token from the original.
                let is_right = match &original {
                    Ok(original) => made.trapped && !has(original, &made.lists),
                    Err(error) => made.trapped || error.starts_with("tokenizer.json has token ID "),
                };
                assert!(is_right, "{:?}\n{file}", original.err());
                large += 1;
                continue;
            }
            let is_same = original.as_ref().is_ok_and(|original| has(original, &made.lists));
            assert!(is_same || made.trapped, "the original has other lists: {:?}\n{file}", original.err());
            same += is_same as usize;
            trapped += made.trapped as usize;
            stumbled += !is_same as usize;
            continue;
        };
        answers.want_number(1, file);
        let found = String::from_utf8(answers.frame()).unwrap();
        let is_right = if wrong.ends_with(": ") { found.starts_with(wrong.as_str()) } else { found == *wrong };
        assert!(is_right, "{found}, and not {wrong}\n{file}");
        refused += 1;
        taken += original.is_ok() as usize;
    }
    answers.end();
    fs::remove_file(&path).unwrap();
    println!("{count} files. {good} have their lists: {same} the same in the original, {large} with tokens that the model hasn't,");
    println!("and {stumbled} of the {trapped} with traps not.");
    println!("{refused} are refused, each for its reason. The original takes {taken} of them.");
}
