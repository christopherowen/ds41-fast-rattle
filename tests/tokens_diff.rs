// Compares `tokens` with the code that it replaces, by way of the program `tokens_run`. WORK is a folder with
// tests/original1214.rs and the files that it names.
//   rustc -O --crate-type lib --crate-name original WORK/original1214.rs
//   rustc -O --extern original=liboriginal.rlib tests/tokens_diff.rs && ./tokens_diff COUNT SEED ./tokens_run
//
// Each case has a made-up vocabulary, or the built-in one, prompts, and tokens to read. `COUNT` says how many. With 0,
// every character stands beside others of each kind instead, so that the pieces show its own.
use original::dsml_parser::MarkedText;
use original::encoding1214::EncodedPrompt;
use original::tokenizer1214::BpeTokenizer1214;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::process::{Command, Stdio};

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn of<'a, T>(&mut self, list: &'a [T]) -> &'a T {
        &list[self.below(list.len())]
    }
}

// GPT-2's letter for each byte.
fn letters() -> Vec<char> {
    let mut next = 256;
    (0..256)
        .map(|byte| {
            if (33..=126).contains(&byte) || (161..=172).contains(&byte) || (174..=255).contains(&byte) {
                char::from_u32(byte).unwrap()
            } else {
                next += 1;
                char::from_u32(next - 1).unwrap()
            }
        })
        .collect()
}

const SPECIALS: [&str; 20] = [
    "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<think>", "</think>",
    "<｜deepseek_image｜>", "｜DSML｜", "<｜point｜>", "<｜/point｜>", "<｜ref｜>", "<｜/ref｜>", "<｜latest_reminder｜>", "a", "<",
    "é", "\u{0}", "ab", "漢字",
];

const CHARACTERS: [&str; 60] = [
    "a", "b", "e", "t", "h", "T", "Z", "n", " ", " ", " ", "  ", "\n", "\r", "\r\n", "\t", "\u{b}", "\u{c}", "\u{85}",
    "\u{a0}", "\u{2028}", "\u{3000}", "0", "1", "9", "٣", "Ⅷ", "½", ".", ",", "!", "'", "\"", "{", "}", "<", ">", "｜",
    "|", "/", "_", "$", "+",
    "€", "漢", "字", "語", "ひ", "カ", "ー", "한", "é", "e\u{301}", "\u{301}", "ß", "ж", "ا", "\u{200b}", "\u{200d}", "👩‍🚀",
];

fn text(random: &mut Random) -> String {
    let kind = random.below(12);
    let count = match kind {
        0 => 0,
        1 => 200 + random.below(3000),
        _ => 1 + random.below(40),
    };
    let few: Vec<&str> = (0..1 + random.below(5)).map(|_| *random.of(&CHARACTERS)).collect();
    (0..count)
        .map(|_| match (kind, random.below(30)) {
            (1..=4, _) => random.of(&few).to_string(),
            (5, _) => random.of(&["a", "b"]).to_string(),
            (_, 0) => random.of(&SPECIALS).to_string(),
            (_, 1) => char::from_u32(random.below(0x11_0000) as u32).unwrap_or('\u{fffd}').to_string(),
            _ => random.of(&CHARACTERS).to_string(),
        })
        .collect()
}

#[derive(Default)]
struct Made {
    texts: Vec<(String, u32)>,
    specials: Vec<(String, u32)>,
    pairs: Vec<(String, String)>,
}

fn spelled(letters: &[char], bytes: &[u8]) -> String {
    bytes.iter().map(|&byte| letters[byte as usize]).collect()
}

// A vocabulary whose merges overlap a lot, with some texts that no merge makes.
fn vocabulary(random: &mut Random, letters: &[char]) -> Made {
    let mut made = Made::default();
    let mut used = HashSet::new();
    let most = *random.of(&[1200, 5000, 200_000, 1 << 20]);
    let mut id = |random: &mut Random| loop {
        let id = random.below(most) as u32;
        if used.insert(id) {
            return id;
        }
    };
    let end = id(random);
    let mut there = HashSet::new();
    for byte in 0..256 {
        there.insert(vec![byte as u8]);
        let id = id(random);
        made.texts.push((spelled(letters, &[byte as u8]), id));
    }
    let common: Vec<Vec<u8>> = CHARACTERS.iter().flat_map(|text| text.bytes().map(|byte| vec![byte])).collect();
    let mut parts = if random.below(3) == 0 { vec![vec![b'a'], vec![b'b'], vec![b' ']] } else { common };
    let longest = *random.of(&[3, 8, 40]);
    for _ in 0..*random.of(&[0, 5, 60, 500]) {
        let (left, right) = (random.of(&parts).clone(), random.of(&parts).clone());
        let both = [left.clone(), right.clone()].concat();
        if both.len() > longest {
            continue;
        }
        made.pairs.push((spelled(letters, &left), spelled(letters, &right)));
        if there.insert(both.clone()) {
            made.texts.push((spelled(letters, &both), id(random)));
            // What was just made is used soon.
            (0..1 + parts.len() / 8).for_each(|_| parts.push(both.clone()));
        }
    }
    for other in ["漢", "x漢y", "｜DSML｜", "</think", "é漢", "", "ĠzzzĠ", "日本"] {
        if random.below(3) == 0 {
            made.texts.push((other.to_string(), id(random)));
        }
    }
    let mut texts = HashSet::new();
    for _ in 0..random.below(24) {
        let special = *random.of(&SPECIALS);
        if !texts.insert(special) {
            continue;
        }
        let same = made.texts.iter().find(|text| text.0 == special).map(|text| text.1);
        let id = match same {
            // The same token may stand in both lists, if it isn't one that the texts need.
            Some(same) if special.chars().count() > 1 && special != "ab" && random.below(2) == 0 => same,
            _ if special == "<｜end▁of▁sentence｜>" && random.below(3) > 0 => end,
            _ => id(random),
        };
        made.specials.push((special.to_string(), id));
    }
    made
}

#[derive(Default)]
struct Expected {
    bytes: Vec<u8>,
    cases: Vec<(usize, String)>,
}

impl Expected {
    fn put(&mut self, number: u32) {
        self.bytes.extend(number.to_le_bytes());
    }
    fn put_all(&mut self, numbers: &[i32]) {
        self.put(numbers.len() as u32);
        numbers.iter().for_each(|&number| self.put(number as u32));
    }
    fn put_marked(&mut self, text: &mut MarkedText) {
        let (text, marks) = text.parts_mut();
        let control = |at: usize| {
            marks.iter().any(|&mark| {
                let len = ["｜DSML｜", "</think>"].iter().find(|token| text[mark..].starts_with(**token)).unwrap().len();
                (mark..mark + len).contains(&at)
            })
        };
        let list: Vec<i32> =
            text.char_indices().map(|(at, c)| (c as u32 | if control(at) { 1 << 31 } else { 0 }) as i32).collect();
        self.put_all(&list);
    }
    fn case(&mut self, name: String) {
        self.cases.push((self.bytes.len(), name));
    }
}

fn number(input: &mut Vec<u8>, number: usize) {
    input.extend((number as u32).to_le_bytes());
}

fn bytes(input: &mut Vec<u8>, bytes: &[u8]) {
    number(input, bytes.len());
    input.extend(bytes);
}

fn put_vocabulary(input: &mut Vec<u8>, made: &Made) {
    for list in [&made.texts, &made.specials] {
        number(input, list.len());
        for (text, id) in list {
            number(input, *id as usize);
            bytes(input, text.as_bytes());
        }
    }
    number(input, made.pairs.len());
    for (left, right) in &made.pairs {
        bytes(input, left.as_bytes());
        bytes(input, right.as_bytes());
    }
}

fn original(made: &Made) -> BpeTokenizer1214 {
    let map = |list: &[(String, u32)]| -> HashMap<String, i32> {
        list.iter().map(|(text, id)| (text.clone(), *id as i32)).collect()
    };
    BpeTokenizer1214::from_parts(map(&made.texts), map(&made.specials), made.pairs.clone())
}

fn run(program: &str, input: Vec<u8>) -> Vec<u8> {
    let mut child = Command::new(program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(&input).unwrap());
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(output.status.success(), "the program ended with {}", output.status);
    output.stdout
}

fn check(expected: &Expected, output: &[u8]) {
    let same = expected.bytes.iter().zip(output).take_while(|(one, other)| one == other).count();
    if same < expected.bytes.len().max(output.len()) {
        let name = expected.cases.iter().rev().find(|case| case.0 <= same).map_or("the start", |case| &case.1);
        println!("DIFFERENT at byte {same} of {} and {}, in {name}", expected.bytes.len(), output.len());
        std::process::exit(1);
    }
}

fn put_head(expected: &mut Expected, original: &BpeTokenizer1214) {
    expected.case("the vocabulary".into());
    expected.put(0);
    expected.put(original.has_control_tokens() as u32);
    expected.put(original.bos_token_id() as u32);
    expected.put(original.eos_matches_engine() as u32);
}

// One prompt, given to both. The original wants text, so it gets U+FFFD for what isn't UTF-8.
fn put_prompt(
    input: &mut Vec<u8>,
    expected: &mut Expected,
    original: &BpeTokenizer1214,
    parts: &[(bool, Vec<u8>)],
    sizes: &[u32],
) {
    let mut prompt = EncodedPrompt::new();
    number(input, parts.len());
    for (special, text) in parts {
        number(input, *special as usize);
        bytes(input, text);
        let start = prompt.text.len();
        prompt.text.push_str(&String::from_utf8_lossy(text));
        if *special {
            prompt.special_spans.push((start, prompt.text.len()));
        }
    }
    number(input, sizes.len());
    sizes.iter().for_each(|&size| number(input, size as usize));
    let tokens = original.encode_prompt_serial(&prompt);
    expected.put_all(&tokens);
    match original.encode_prompt_vl(&prompt, sizes) {
        Ok((tokens, starts)) => {
            expected.put(0);
            expected.put_all(&tokens);
            expected.put_all(&starts.iter().map(|&start| start as i32).collect::<Vec<_>>());
        }
        Err(message) if message.starts_with("more") => expected.put(1),
        Err(message) => {
            expected.put(2);
            expected.put(message.split(['(', ')']).nth(1).unwrap().parse().unwrap());
        }
    }
    expected.put_marked(&mut original.decode_marked(&tokens));
}

// What `builtin_fallback` has, to know which IDs to ask for.
fn built_in(letters: &[char]) -> Made {
    let ids = [0, 1, 128803, 128804, 128798, 128799, 128815, 128816, 129269, 129270, 129271, 129272];
    Made {
        texts: (0..256usize).map(|byte| (spelled(letters, &[byte as u8]), byte as u32 + 10)).collect(),
        specials: ids.map(|id| (String::new(), id)).to_vec(),
        ..Made::default()
    }
}

fn cases(count: usize, random: &mut Random, program: &str) {
    let letters = letters();
    let (mut prompts, mut merged, mut refused) = (0, 0, 0);
    for case in 0..count {
        let made = if case == 0 { built_in(&letters) } else { vocabulary(random, &letters) };
        let original = if case == 0 { BpeTokenizer1214::builtin_fallback() } else { original(&made) };
        let (mut input, mut expected) = (Vec::new(), Expected::default());
        if case == 0 {
            number(&mut input, u32::MAX as usize);
        } else {
            put_vocabulary(&mut input, &made);
        }
        put_head(&mut expected, &original);
        let mut asked = 60;
        number(&mut input, asked);
        for at in 0..asked {
            let mut parts: Vec<(bool, Vec<u8>)> = Vec::new();
            for _ in 0..random.below(7) {
                let special = random.below(3) == 0;
                // Two texts side by side are one text for the original.
                if !special && parts.last().is_some_and(|part| !part.0) {
                    continue;
                }
                let text = if special { random.of(&SPECIALS).to_string() } else { text(random) };
                let mut text = text.into_bytes();
                if !special && random.below(6) == 0 {
                    for _ in 0..1 + random.below(4) {
                        let place = random.below(text.len() + 1);
                        let bytes = [0x80, 0xbf, 0xc0, 0xc3, 0xe0, 0xe6, 0xed, 0xf0, 0xf4, 0xff, 0xa0];
                        text.insert(place, *random.of(&bytes));
                    }
                }
                if !text.is_empty() {
                    parts.push((special, text));
                }
            }
            let images = parts.iter().filter(|part| part.0 && part.1 == "<｜deepseek_image｜>".as_bytes()).count();
            let sizes: Vec<u32> = match random.below(5) {
                0 => vec![],
                1 => (0..random.below(4)).map(|_| random.below(9) as u32).collect(),
                _ => (0..images).map(|_| random.below(1200) as u32).collect(),
            };
            merged += (sizes.len() == images && images > 0) as usize;
            refused += (sizes.len() != images && !sizes.is_empty()) as usize;
            expected.case(format!("case {case}, prompt {at}: {parts:?} with {sizes:?}"));
            put_prompt(&mut input, &mut expected, &original, &parts, &sizes);
            prompts += 1;
        }
        let ids: Vec<u32> = made.texts.iter().chain(&made.specials).map(|text| text.1).collect();
        asked = 60;
        number(&mut input, asked);
        for at in 0..asked {
            let steps: Vec<Vec<u32>> = (0..random.below(9))
                .map(|_| {
                    (0..random.below(6))
                        .map(|_| match random.below(8) {
                            0 => random.below(1 << 21) as u32,
                            1 if !made.specials.is_empty() => random.of(&made.specials).1,
                            2..=5 => made.texts[128 + random.below(128)].1,
                            _ => *random.of(&ids),
                        })
                        .collect()
                })
                .collect();
            expected.case(format!("case {case}, tokens {at}: {steps:?}"));
            number(&mut input, steps.len());
            let mut pending = Vec::new();
            for step in &steps {
                number(&mut input, step.len());
                step.iter().for_each(|&id| number(&mut input, id as usize));
                let mut out = MarkedText::default();
                let step: Vec<i32> = step.iter().map(|&id| id as i32).collect();
                original.decode_marked_step(&step, &mut pending, false, &mut out);
                expected.put_marked(&mut out);
            }
            let mut out = MarkedText::default();
            original.decode_marked_step(&[], &mut pending, true, &mut out);
            expected.put_marked(&mut out);
        }
        let given = original.grammar_vocab();
        let given: HashMap<u32, &Vec<u8>> = given.0.iter().map(|(id, bytes)| (*id, bytes)).collect();
        let others = (0..40).map(|_| random.below(1 << 21) as u32);
        let asked: Vec<u32> = ids.iter().copied().chain(0..40).chain(others).collect();
        number(&mut input, asked.len());
        for id in asked {
            number(&mut input, id as usize);
            expected.case(format!("case {case}, the token {id}"));
            expected.put(original.contains_token_id(id as i32) as u32);
            let bytes = given.get(&id).map_or(&[][..], |bytes| bytes);
            expected.put(bytes.len() as u32);
            expected.bytes.extend(bytes);
        }
        check(&expected, &run(program, input));
    }
    println!(
        "{count} vocabularies, {prompts} prompts, all the same; {merged} with images, {refused} with a wrong count of \
         them"
    );
}

// Each character before and after one of each kind. The merges join the bytes on both sides of a place, so the tokens
// show whether there is a cut.
fn characters(program: &str) {
    let letters = letters();
    let beside = ["a", " ", "!", "1", "\n", "漢", "ひ", "\u{301}", "\u{1}"];
    let mut made = Made::default();
    for byte in 0..256usize {
        made.texts.push((spelled(&letters, &[byte as u8]), byte as u32));
    }
    let mut there = HashSet::new();
    for other in beside {
        for byte in 0..=255u8 {
            for pair in [[*other.as_bytes().last().unwrap(), byte], [byte, other.as_bytes()[0]]] {
                if there.insert(pair) {
                    made.pairs.push((spelled(&letters, &pair[..1]), spelled(&letters, &pair[1..])));
                    made.texts.push((spelled(&letters, &pair), made.texts.len() as u32));
                }
            }
        }
    }
    let original = original(&made);
    let mut all = 0;
    for start in (0..0x11_0000u32).step_by(0x4000) {
        let list: Vec<char> = (start..start + 0x4000).filter_map(char::from_u32).collect();
        all += list.len();
        let (mut input, mut expected) = (Vec::new(), Expected::default());
        put_vocabulary(&mut input, &made);
        put_head(&mut expected, &original);
        number(&mut input, list.len() * (2 * beside.len() + 1));
        for c in list {
            expected.case(format!("the character {c:?}"));
            let both = beside.iter().flat_map(|other| [format!("{other}{c}"), format!("{c}{other}")]);
            let texts = both.chain([format!("a{c}{c} {c}a")]);
            for text in texts {
                put_prompt(&mut input, &mut expected, &original, &[(false, text.into_bytes())], &[]);
            }
        }
        number(&mut input, 0);
        number(&mut input, 0);
        check(&expected, &run(program, input));
    }
    println!("{all} characters, all the same");
}

// What only the port refuses.
fn refused(program: &str) {
    let letters = letters();
    let whole = || Made {
        texts: (0..256usize).map(|byte| (spelled(&letters, &[byte as u8]), byte as u32)).collect(),
        ..Made::default()
    };
    let with = |change: &dyn Fn(&mut Made)| {
        let mut made = whole();
        change(&mut made);
        let mut input = Vec::new();
        put_vocabulary(&mut input, &made);
        let output = run(program, input);
        (output[0], output.get(4).copied().unwrap_or(0))
    };
    let pair = |left: &str, right: &str| (left.to_string(), right.to_string());
    assert_eq!(with(&|_| ()).0, 0);
    assert_eq!(with(&|made| made.texts.push(("aa".into(), 1 << 20))).0, 1);
    assert_eq!(with(&|made| made.texts.push(("aa".into(), 7))), (2, 7));
    assert_eq!(with(&|made| drop(made.texts.remove(200))), (3, 200));
    assert_eq!(with(&|made| made.pairs.push(pair("a", "b"))), (5, 0));
    println!("the wrong vocabularies are refused");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (count, mut random) = (args[1].parse().unwrap(), Random(args[2].parse().unwrap()));
    if count == 0 {
        characters(&args[3]);
    } else {
        refused(&args[3]);
        cases(count, &mut random, &args[3]);
    }
}
