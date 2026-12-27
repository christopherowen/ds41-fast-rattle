// Compares `tokens` with the code that it replaces, by way of the program `tokens_run`. WORK is a folder with
// tests/original1214.rs and the files that it names.
//   rustc -O --crate-type lib --crate-name original WORK/original1214.rs
//   rustc -O --extern original=liboriginal.rlib tests/tokens_diff.rs && ./tokens_diff COUNT SEED ./tokens_run [FILE FOLDER]
//
// Each case has a made-up vocabulary, or the built-in one, prompts, and tokens to read. `COUNT` says how many. With 0,
// every character stands beside others of each kind instead, so that the pieces show its own.
//
// FILE is a `tokenizer.json`, such as DeepSeek's own. With it, there are COUNT texts of many kinds for that vocabulary,
// some also from the files in FOLDER, and answers with any tokens. With 0, there are a prompt with 100,000 tokens and
// texts of 1 MB instead, with the time that both need. Ours may take at most ten times as long as the original, and one
// text of 1 MB at most two and a half times as long as 16 of 64 KB. A client could stall the engine otherwise.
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
    let most = *random.of(&[1200, 5000, 129_280]);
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

// Where the vocabulary comes from, as in `tokens_run`.
const LISTS: usize = 0;
const BUILT_IN: usize = 1;
const FILE: usize = 2;
const ONLY_ENCODED: usize = 3;

fn put_vocabulary(input: &mut Vec<u8>, made: &Made) {
    number(input, LISTS);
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

// The text of tokens that come in steps, given to both.
fn put_steps(input: &mut Vec<u8>, expected: &mut Expected, original: &BpeTokenizer1214, steps: &[Vec<u32>]) {
    number(input, steps.len());
    let mut pending = Vec::new();
    for step in steps {
        number(input, step.len());
        step.iter().for_each(|&id| number(input, id as usize));
        let mut out = MarkedText::default();
        let step: Vec<i32> = step.iter().map(|&id| id as i32).collect();
        original.decode_marked_step(&step, &mut pending, false, &mut out);
        expected.put_marked(&mut out);
    }
    let mut out = MarkedText::default();
    original.decode_marked_step(&[], &mut pending, true, &mut out);
    expected.put_marked(&mut out);
}

// Whether there are such tokens, and their bytes for a grammar.
fn put_known(input: &mut Vec<u8>, expected: &mut Expected, original: &BpeTokenizer1214, asked: &[u32]) {
    let given = original.grammar_vocab();
    let given: HashMap<u32, &Vec<u8>> = given.0.iter().map(|(id, bytes)| (*id, bytes)).collect();
    number(input, asked.len());
    for &id in asked {
        number(input, id as usize);
        expected.case(format!("the token {id}"));
        expected.put(original.contains_token_id(id as i32) as u32);
        let bytes = given.get(&id).map_or(&[][..], |bytes| bytes);
        expected.put(bytes.len() as u32);
        expected.bytes.extend(bytes);
    }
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
            number(&mut input, BUILT_IN);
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
            put_steps(&mut input, &mut expected, &original, &steps);
        }
        let others = (0..40).map(|_| random.below(1 << 21) as u32);
        let asked: Vec<u32> = ids.iter().copied().chain(0..40).chain(others).collect();
        put_known(&mut input, &mut expected, &original, &asked);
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
        let number = |at: usize| output.get(at..at + 4).map_or(0, |four| u32::from_le_bytes(four.try_into().unwrap()));
        (number(0), number(4))
    };
    let pair = |left: &str, right: &str| (left.to_string(), right.to_string());
    assert_eq!(with(&|_| ()).0, 0);
    assert_eq!(with(&|made| made.texts.push(("aa".into(), 129_280))), (1, 129_280));
    assert_eq!(with(&|made| made.texts.push(("aa".into(), 129_279))).0, 0);
    assert_eq!(with(&|made| made.texts.push(("aa".into(), 7))), (2, 7));
    assert_eq!(with(&|made| drop(made.texts.remove(200))), (3, 200));
    assert_eq!(with(&|made| made.pairs.push(pair("a", "b"))), (5, 0));
    println!("the wrong vocabularies are refused");
}

// ---- The vocabulary of a file

extern "C" {
    fn getrusage(who: i32, used: *mut [i64; 18]) -> i32;
}
const THREAD: i32 = 1;
const ENDED_PROGRAMS: i32 = -1;

// The processor time in seconds.
fn used(who: i32) -> f64 {
    let mut used = [0; 18];
    assert_eq!(unsafe { getrusage(who, &mut used) }, 0);
    (used[0] + used[2]) as f64 + (used[1] + used[3]) as f64 / 1e6
}

const KINDS: [&str; 12] = [
    "words of all languages", "words of one script", "files", "emoji", "numbers", "long runs", "pieces of special tokens",
    "any characters", "bytes that aren't UTF-8", "blanks", "sentences", "a mix",
];

const SENTENCES: [&str; 30] = [
    "The quick brown fox jumps over the lazy dog, doesn't it? I'll say we've seen that they're FINE.",
    "Schöne Grüße aus Köln! Wie heißt du, und wieviel kosten 3,50 € für zwei Äpfel?",
    "Où est passé l'été ? « Ça alors », s'écria-t-elle, « il n'y a plus d'œufs. »",
    "¿Dónde está la niña? ¡Mañana comeremos piñas y cigüeñas no!", "Não há ação sem reação, disse o avô à avó.",
    "Perché no? È così che andò: più tardi, forse mai.", "Zażółć gęślą jaźń, a potem idź spać.",
    "Příliš žluťoučký kůň úpěl ďábelské ódy.", "Árvíztűrő tükörfúrógép és egy pohár víz.",
    "Съешь ещё этих мягких французских булок, да выпей же чаю.", "Чому б не поїхати до Києва їжаком?",
    "Ξεσκεπάζω την ψυχοφθόρα βδελυγμία, είπε ο γείτονας.", "Pijamalı hasta yağız şoföre çabucak güvendi, İstanbul'da ılık.",
    "Tôi muốn ăn phở ở Hà Nội vào buổi sáng, được không?", "Saya sudah makan nasi goreng, terima kasih banyak.",
    "نص حكيم له سر قاطع وذو شأن عظيم، أليس كذلك؟", "דג סקרן שט בים מאוכזב ולפתע מצא חברה.", "بیا برویم به بازار، هوا خیلی خوب است.",
    "ऋषियों को सताने वाले दुष्ट राक्षसों के राजा का नाश हुआ।", "আমার সোনার বাংলা, আমি তোমায় চিনি।", "யாமறிந்த மொழிகளிலே இனிதான மொழி எது?",
    "เป็นมนุษย์สุดประเสริฐเลิศคุณค่า กว่าบรรดาฝูงสัตว์", "ქართული ენა ძალიან ლამაზია.", "Հայերենը շատ հին լեզու է։",
    "天地玄黄，宇宙洪荒。今天的天气真不错，我们去公园散步吧！", "繁體字與簡體字有甚麼分別？請說明一下。",
    "いろはにほへと、カタカナも漢字も混ぜて書きます。東京都に住んでいます。", "다람쥐 헌 쳇바퀴에 타고파. 오늘은 날씨가 좋네요!",
    "ሰላም ለዓለም፣ እንዴት ነህ?", "x = (a + b) * c / 2.0; if x != 0 { return Some(x); } // done",
];

const EMOJI: [&str; 24] = [
    "😀", "😂", "🤷🏽‍♀️", "👩‍🚀", "👨‍👩‍👧‍👦", "❤️", "❤", "🇩🇪", "🇫🇷", "🇺", "1️⃣", "#️⃣", "✅", "☎", "🏴‍☠️", "🫠", "👍", "🏿", "\u{200d}", "\u{fe0f}",
    "🧑‍💻", "⌚", "©", "™",
];

// What texts are made of.
struct Source {
    // The bytes of each token, and which of them have characters of the same block of 256.
    words: Vec<Vec<u8>>,
    scripts: Vec<Vec<usize>>,
    specials: Vec<String>,
    files: Vec<String>,
}

fn files(folder: &std::path::Path, all: &mut Vec<String>) {
    let mut entries: Vec<_> = std::fs::read_dir(folder).unwrap().map(|entry| entry.unwrap().path()).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            files(&path, all);
        } else if let Ok(text) = std::fs::read_to_string(&path) {
            all.push(text);
        }
    }
}

impl Source {
    fn of(original: &BpeTokenizer1214, folder: &str) -> Source {
        let vocabulary = original.grammar_vocab();
        let words: Vec<Vec<u8>> = vocabulary.0.iter().map(|(_, bytes)| bytes.clone()).collect();
        let mut scripts: HashMap<u32, Vec<usize>> = HashMap::new();
        for (at, word) in words.iter().enumerate() {
            if let Some(other) = std::str::from_utf8(word).ok().and_then(|text| text.chars().find(|c| !c.is_ascii())) {
                scripts.entry(other as u32 >> 8).or_default().push(at);
            }
        }
        let mut scripts: Vec<_> = scripts.into_iter().collect();
        scripts.sort();
        let normal: HashSet<u32> = vocabulary.0.iter().map(|(id, _)| *id).collect();
        let others = (0..200_000).filter(|id| !normal.contains(id) && original.contains_token_id(*id as i32));
        let mut all = Vec::new();
        files(std::path::Path::new(folder), &mut all);
        Source {
            words,
            scripts: scripts.into_iter().map(|(_, list)| list).collect(),
            specials: others.map(|id| original.decode(&[id as i32])).collect(),
            files: all,
        }
    }

    fn text(&self, r: &mut Random, kind: usize) -> Vec<u8> {
        let count = *r.of(&[1, 2, 5, 12, 40]);
        let count = 1 + r.below(count);
        let mut out = Vec::new();
        match kind {
            0 => (0..count).for_each(|_| out.extend(r.of(&self.words))),
            1 => {
                let script = r.of(&self.scripts);
                for _ in 0..count {
                    out.extend(&self.words[*r.of(script)]);
                    if r.below(5) == 0 {
                        out.push(b' ');
                    }
                }
            }
            2 => {
                let file = r.of(&self.files);
                let len = count * 50;
                out.extend(file.chars().skip(r.below(file.len() + 1)).take(len).collect::<String>().into_bytes());
            }
            3 => {
                for _ in 0..count {
                    out.extend(r.of(&EMOJI).bytes());
                    if r.below(4) == 0 {
                        out.extend(r.of(&["\u{200d}", " ", "a", "\u{fe0f}", "🏽"]).bytes());
                    }
                }
            }
            4 => {
                let zero = *r.of(&['0', '0', '0', '0', '٠', '०', '０', '𝟎']) as u32;
                for _ in 0..count {
                    let digits = 1 + r.below(12);
                    (0..digits).for_each(|_| push(&mut out, char::from_u32(zero + r.below(10) as u32).unwrap()));
                    out.extend(r.of(&["", ".", ",", " ", "e+", "-", "/", ":", "%", "\n", "0x", "½", "Ⅷ", "²", "_"]).bytes());
                }
            }
            5 => {
                for _ in 0..1 + r.below(3) {
                    let one = match r.below(4) {
                        0 => r.of(&CHARACTERS).to_string(),
                        1 => r.of(&[" ", "\n", "\t", "-", "=", "a", "0", "A", "漢", "\r\n", "."]).to_string(),
                        2 => String::from_utf8_lossy(r.of(&self.words)).into_owned(),
                        _ => any(r).to_string(),
                    };
                    let most = *r.of(&[4, 20, 300, 1200]);
                    out.extend(one.repeat(1 + r.below(most)).bytes());
                }
            }
            6 => {
                for _ in 0..1 + count / 4 {
                    let mut name: Vec<char> = r.of(&self.specials).chars().collect();
                    for _ in 0..r.below(3) {
                        if name.is_empty() {
                            break;
                        }
                        let at = r.below(name.len());
                        match r.below(5) {
                            0 => name.truncate(at),
                            1 => drop(name.drain(..at)),
                            2 => drop(name.remove(at)),
                            3 => name.insert(at, *r.of(&['<', '>', '｜', '|', '▁', '_', ' ', '/', 'a'])),
                            _ => name[at] = *r.of(&['<', '>', '｜', '|', '▁', '_', ' ', '/', 'A']),
                        }
                    }
                    out.extend(name.into_iter().collect::<String>().bytes());
                    if r.below(3) == 0 {
                        out.extend(r.of(&self.words));
                    }
                }
            }
            7 => (0..count).for_each(|_| push(&mut out, any(r))),
            8 => {
                let other = r.below(8);
                out = self.text(r, other);
                for _ in 0..1 + r.below(4) {
                    let at = r.below(out.len() + 1);
                    match r.below(3) {
                        0 => out.truncate(at),
                        1 => out.insert(at, r.below(256) as u8),
                        _ => out.insert(at, *r.of(&[0x80, 0xbf, 0xc0, 0xc3, 0xe0, 0xed, 0xf0, 0xf4, 0xff])),
                    }
                }
            }
            9 => {
                for _ in 0..count {
                    let blank = *r.of(&[" ", " ", "\n", "\t", "\r\n", "\r", "\u{a0}", "\u{3000}", "\u{2028}", "\u{b}", "\u{85}"]);
                    out.extend(blank.repeat(1 + r.below(5)).bytes());
                    if r.below(3) == 0 {
                        out.extend(r.of(&self.words));
                    }
                }
            }
            10 => {
                for _ in 0..1 + count / 8 {
                    let sentence: Vec<char> = r.of(&SENTENCES).chars().collect();
                    let from = if r.below(2) == 0 { 0 } else { r.below(sentence.len()) };
                    out.extend(sentence[from..].iter().collect::<String>().bytes());
                    out.extend(r.of(&[" ", "\n", "\n\n", "", "  "]).bytes());
                }
            }
            _ => {
                for _ in 0..1 + r.below(4) {
                    let other = r.below(KINDS.len() - 1);
                    out.extend(self.text(r, other));
                }
            }
        }
        out
    }
}

fn push(out: &mut Vec<u8>, c: char) {
    out.extend(c.encode_utf8(&mut [0; 4]).bytes());
}

fn any(r: &mut Random) -> char {
    let most = *r.of(&[0x80, 0x800, 0x3400, 0x1_0000, 0x2_0000, 0x11_0000]);
    char::from_u32(r.below(most) as u32).unwrap_or('\u{fffd}')
}

fn put_file(input: &mut Vec<u8>, from: usize, file: &[u8]) {
    number(input, from);
    bytes(input, file);
}

fn put_parts(input: &mut Vec<u8>, parts: &[(bool, Vec<u8>)]) {
    number(input, parts.len());
    for (special, text) in parts {
        number(input, *special as usize);
        bytes(input, text);
    }
    number(input, 0);
}

fn prompt_of(parts: &[(bool, Vec<u8>)]) -> EncodedPrompt {
    let mut prompt = EncodedPrompt::new();
    for (special, text) in parts {
        let start = prompt.text.len();
        prompt.text.push_str(&String::from_utf8_lossy(text));
        if *special {
            prompt.special_spans.push((start, prompt.text.len()));
        }
    }
    prompt
}

// Texts of each kind, some of them between special tokens and images. Each prompt's tokens are also read one at a time.
fn many(count: usize, r: &mut Random, program: &str, file: &[u8], original: &BpeTokenizer1214, source: &Source) {
    let (mut texts, mut size, mut tokens, mut images, mut kinds) = (0, 0, 0, 0, [0; KINDS.len()]);
    while texts < count {
        let (mut input, mut expected) = (Vec::new(), Expected::default());
        put_file(&mut input, FILE, file);
        put_head(&mut expected, original);
        let (prompts, mut all) = (4000, Vec::new());
        number(&mut input, prompts);
        for _ in 0..prompts {
            let mut parts: Vec<(bool, Vec<u8>)> = Vec::new();
            for _ in 0..if r.below(4) == 0 { 1 + r.below(6) } else { 1 } {
                if parts.last().is_some_and(|part| !part.0) {
                    let special = if r.below(3) == 0 { "<｜deepseek_image｜>" } else { r.of(&source.specials) };
                    parts.push((true, special.into()));
                }
                let kind = texts % KINDS.len();
                let text = source.text(r, kind);
                if text.is_empty() {
                    continue;
                }
                texts += 1;
                size += text.len();
                kinds[kind] += 1;
                parts.push((false, text));
            }
            let count = parts.iter().filter(|part| part.0 && part.1 == "<｜deepseek_image｜>".as_bytes()).count();
            let sizes: Vec<u32> = (0..count).map(|_| r.below(1025) as u32).collect();
            images += count;
            let shown: Vec<_> = parts.iter().map(|part| String::from_utf8_lossy(&part.1).into_owned()).collect();
            expected.case(format!("the prompt {:?}", shown).chars().take(2000).collect());
            put_prompt(&mut input, &mut expected, original, &parts, &sizes);
            all.push(original.encode_prompt_serial(&prompt_of(&parts)));
        }
        number(&mut input, all.len());
        for list in all {
            tokens += list.len();
            expected.case(format!("the tokens {list:?}").chars().take(2000).collect());
            let steps: Vec<Vec<u32>> = list.iter().map(|&token| vec![token as u32]).collect();
            put_steps(&mut input, &mut expected, original, &steps);
        }
        number(&mut input, 0);
        check(&expected, &run(program, input));
    }
    println!("{texts} texts with {size} bytes, {tokens} tokens and {images} images, all the same, also read one by one");
    KINDS.iter().zip(kinds).for_each(|(name, count)| println!("  {count} {name}"));
}

// Any tokens, as a model could give them, in steps of any size, and what each token is.
fn answers(count: usize, r: &mut Random, program: &str, file: &[u8], original: &BpeTokenizer1214) {
    let (mut input, mut expected) = (Vec::new(), Expected::default());
    put_file(&mut input, FILE, file);
    put_head(&mut expected, original);
    number(&mut input, 0);
    number(&mut input, count);
    for _ in 0..count {
        let len = r.below(60);
        let mut left: Vec<u32> = (0..len)
            .map(|_| match r.below(20) {
                0 => r.below(1 << 18) as u32,
                1..=3 => 128_000 + r.below(1300) as u32,
                4..=8 => r.below(300) as u32,
                _ => r.below(128_000) as u32,
            })
            .collect();
        expected.case(format!("the tokens {left:?}"));
        let mut steps = Vec::new();
        while !left.is_empty() {
            let len = r.below(7).min(left.len());
            steps.push(left.drain(..len).collect());
        }
        put_steps(&mut input, &mut expected, original, &steps);
    }
    let asked: Vec<u32> = (0..140_000).collect();
    put_known(&mut input, &mut expected, original, &asked);
    check(&expected, &run(program, input));
    println!("{count} answers of any tokens, and all {} tokens, the same", asked.len());
}

// The least time of some runs, since other programs disturb them.
fn least(runs: usize, mut run: impl FnMut() -> f64) -> f64 {
    (0..runs).map(|_| run()).fold(f64::MAX, f64::min)
}

struct Times<'a> {
    program: &'a str,
    file: &'a [u8],
    original: &'a BpeTokenizer1214,
    // The seconds that the program needs to load the file.
    load: f64,
    // How many kinds of text took too long.
    slow: std::cell::Cell<usize>,
}

impl Times<'_> {
    fn of<'a>(program: &'a str, file: &'a [u8], original: &'a BpeTokenizer1214) -> Times<'a> {
        let mut times = Times { program, file, original, load: 0.0, slow: Default::default() };
        times.load = least(5, || times.ours(&[], 0, &mut Vec::new()));
        times
    }

    // The seconds for so many copies of a prompt, with the time to load, and all tokens.
    fn ours(&self, parts: &[(bool, Vec<u8>)], copies: usize, output: &mut Vec<u8>) -> f64 {
        let mut input = Vec::new();
        put_file(&mut input, ONLY_ENCODED, self.file);
        number(&mut input, copies);
        (0..copies).for_each(|_| put_parts(&mut input, parts));
        number(&mut input, 0);
        number(&mut input, 0);
        let before = used(ENDED_PROGRAMS);
        *output = run(self.program, input);
        used(ENDED_PROGRAMS) - before
    }

    // How the time grows with the length of a text, if there are as many bytes in all. It is measured again if it is over
    // a limit, since other programs disturb it.
    fn grow(&self, name: &str, text: &dyn Fn(usize) -> Vec<u8>) {
        let mut best = [[f64::MAX; 3]; 2];
        for _ in 0..4 {
            for (at, copies) in [16, 4, 1].into_iter().enumerate() {
                let parts = [(false, text((1 << 20) / copies))];
                let prompt = prompt_of(&parts);
                let mut output = Vec::new();
                let ours = self.ours(&parts, copies, &mut output) - self.load;
                let before = used(THREAD);
                let tokens = (0..copies).map(|_| self.original.encode_prompt_serial(&prompt)).last().unwrap();
                let theirs = used(THREAD) - before;
                let mut wanted = Expected::default();
                put_head(&mut wanted, self.original);
                for _ in 0..copies {
                    wanted.put(0);
                    wanted.put_all(&tokens);
                    wanted.put(0);
                }
                wanted.case(name.into());
                check(&wanted, &output);
                best[0][at] = best[0][at].min(ours);
                best[1][at] = best[1][at].min(theirs);
            }
            if best[0][2] <= 2.5 * best[0][0] + 0.1 && best[0][2] <= 10.0 * best[1][2] + 0.1 {
                break;
            }
        }
        let shown = |times: [f64; 3]| times.map(|time| format!("{time:.2}")).join(" ");
        let slow = best[0][2] > 2.5 * best[0][0] + 0.1 || best[0][2] > 10.0 * best[1][2] + 0.1;
        self.slow.set(self.slow.get() + slow as usize);
        let odd = best[1][2] > 2.5 * best[1][0] + 0.1;
        let note = if slow { "  TOO SLOW" } else if odd { "  the original grows too fast" } else { "" };
        println!("  {} | {} | {name}{note}", shown(best[0]), shown(best[1]));
    }

    // The time that both need for a prompt, and whether they have the same tokens.
    fn compare(&self, parts: &[(bool, Vec<u8>)], (copies, runs): (usize, usize), name: &str) {
        let (prompt, mut output) = (prompt_of(parts), Vec::new());
        let ours = (least(runs, || self.ours(parts, copies, &mut output)) - self.load) / copies as f64;
        let mut tokens = Vec::new();
        let theirs = least(3 * runs, || {
            let before = used(THREAD);
            tokens = self.original.encode_prompt_serial(&prompt);
            used(THREAD) - before
        });
        let threads = least(3 * runs, || {
            let start = std::time::Instant::now();
            let found = self.original.encode_prompt_with_threads(&prompt, 6);
            let time = start.elapsed().as_secs_f64();
            assert_eq!(found, tokens, "the original's own threads");
            time
        });
        let mut wanted = Expected::default();
        put_head(&mut wanted, self.original);
        for _ in 0..copies {
            wanted.put(0);
            wanted.put_all(&tokens);
            wanted.put(0);
        }
        wanted.case(name.into());
        check(&wanted, &output);
        println!(
            "{name}: {} bytes, {} tokens, all the same. Ours takes {:.0} ms, the original {:.0} ms, and by the clock \
             {:.0} ms with six threads",
            prompt.text.len(), tokens.len(), ours * 1e3, theirs * 1e3, threads * 1e3
        );
    }
}

fn model(count: usize, r: &mut Random, program: &str, path: &str, folder: &str) {
    let file = std::fs::read(path).unwrap();
    let before = used(THREAD);
    let original = BpeTokenizer1214::from_hf_json(std::path::Path::new(path)).unwrap();
    println!("the original reads the file and makes its tables in {:.2} s", used(THREAD) - before);
    let source = Source::of(&original, folder);
    println!(
        "{} tokens in {} scripts, {} special ones, {} files", source.words.len(), source.scripts.len(),
        source.specials.len(), source.files.len()
    );
    // Each token that the prompts for conversations need is one of the file.
    for name in [
        "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>",
        "<｜latest_reminder｜>", "<think>", "</think>", "｜DSML｜", "<｜deepseek_image｜>", "<｜action｜>", "<｜query｜>",
        "<｜authority｜>", "<｜domain｜>", "<｜title｜>", "<｜read_url｜>",
    ] {
        println!("  {name} {:?}", original.special_token_id(name));
    }
    if count > 0 {
        answers(20_000, r, program, &file, &original);
        return many(count, r, program, &file, &original, &source);
    }
    let mut long = vec![(true, "<｜begin▁of▁sentence｜>".into()), (true, "<｜User｜>".into())];
    let mut text = Vec::new();
    while original.encode_literal_bpe_serial(&String::from_utf8_lossy(&text)).len() < 100_000 {
        for _ in 0..200 {
            let kind = *r.of(&[2, 2, 10]);
            text.extend(source.text(r, kind));
        }
    }
    long.extend([(false, text), (true, "<｜Assistant｜>".into()), (true, "<think>".into())]);
    let times = Times::of(program, &file, &original);
    println!("ours reads the file and makes its tables in {:.2} s", times.load);
    times.compare(&long, (40, 5), "a prompt with 100,000 tokens");
    println!("Seconds for 16 texts of 64 KB, 4 of 256 KB, and one of 1 MB: ours, and the original's");
    for (name, one) in WAYS {
        times.grow(name, &|len| one.repeat(len / one.len()));
    }
    for (name, first, count) in LETTERS {
        let all: Vec<u8> = (0..1 << 18).flat_map(|_| {
            let mut one = Vec::new();
            push(&mut one, char::from_u32(first + r.below(count) as u32).unwrap());
            one
        }).collect();
        times.grow(name, &|len| String::from_utf8_lossy(&all.repeat(4)[..len]).into_owned().into_bytes());
    }
    for (kind, name) in KINDS.iter().enumerate() {
        let mut all = Vec::new();
        while all.len() < 1 << 20 {
            all.extend(source.text(r, kind));
        }
        times.grow(name, &|len| all[..len].to_vec());
    }
    let any: Vec<u8> = (0..1 << 20).map(|_| r.below(256) as u8).collect();
    times.grow("any bytes", &|len| any[..len].to_vec());
    times.grow("spaces before a word", &|len| [&b" ".repeat(len - 1)[..], b"a"].concat());
    times.grow("spaces before a number", &|len| [&b" ".repeat(len - 1)[..], b"1"].concat());
    times.grow("an end of a line, spaces and a word", &|len| [&b"\n"[..], &b" ".repeat(len - 2), b"a"].concat());
    times.grow("spaces before an end of a line", &|len| [&b" ".repeat(len - 1)[..], b"\n"].concat());
    times.grow("signs before a word", &|len| [&b"!".repeat(len - 1)[..], b"a"].concat());
    times.grow("a space and signs", &|len| [&b" "[..], &b"!".repeat(len - 1)].concat());
    assert_eq!(times.slow.get(), 0, "some kinds of text take too long");
}

// Each has its own way through the code, and goes on for as long as wanted.
const WAYS: [(&str, &[u8]); 34] = [
    ("the digit 9", b"9"), ("an Arabic digit", "٣".as_bytes()), ("the letter a", b"a"), ("the letter é", "é".as_bytes()),
    ("a Thai letter", "ก".as_bytes()), ("a Han character", "漢".as_bytes()), ("kana", "ひカ".as_bytes()),
    ("a mark on the letter before", "\u{301}".as_bytes()), ("a character of nobody", "\u{e000}".as_bytes()),
    ("a control character", b"\x01"), ("spaces", b" "), ("wide spaces", "\u{3000}".as_bytes()), ("tabs", b"\t"),
    ("ends of lines", b"\n"), ("ends of lines of two", b"\r\n"), ("spaces and an end of a line", b"   \n"),
    ("a sign", b"="), ("another sign", "€".as_bytes()), ("a sign and a letter", b"!a"), ("a space and a sign", b" !"),
    ("a sign and an end of a line", b"!\n"), ("a digit and a letter", b"1a"), ("a digit and a space", b"1 "),
    ("a word", b" the"), ("emoji", "👩‍🚀".as_bytes()), ("a special token", "<｜User｜>".as_bytes()),
    ("the end of a thought", b"</think>"), ("a mark of calls", "｜DSML｜".as_bytes()),
    ("the start of a special token", "<｜".as_bytes()), ("a byte that is nowhere in UTF-8", b"\xff"),
    ("a byte that goes on", b"\x80"), ("two bytes of three", b"\xe6\xbc"), ("a surrogate", b"\xed\xa0\x80"),
    ("three bytes of four", b"\xf0\x9f\x91"),
];

// Any of so many characters from one on, in a piece without an end.
const LETTERS: [(&str, u32, usize); 9] = [
    ("any small letters", 0x61, 26), ("any digits", 0x30, 10), ("any signs", 0x21, 15), ("any Cyrillic letters", 0x430, 32),
    ("any Arabic letters", 0x628, 18), ("any Devanagari letters", 0x905, 53), ("any Han characters", 0x4e00, 20_000),
    ("any Hangul", 0xac00, 11_000), ("any letters of Linear B", 0x10000, 11),
];

// Files with which the original's server doesn't start, though it can read them: one has no token for the mark of calls,
// one none for the end of a thought, and in two the end of a text isn't token 1.
fn unfit(program: &str) {
    let vocab: Vec<String> = (0..256)
        .zip(letters())
        .map(|(byte, letter)| match letter {
            '"' | '\\' => format!("\"\\{letter}\": {}", byte + 10),
            _ => format!("\"{letter}\": {}", byte + 10),
        })
        .collect();
    let path = std::env::temp_dir().join(format!("tokenizer-{}.json", std::process::id()));
    for (name, end, without, controls, ends) in [
        ("a file with all of them", 1, "", 1, 1),
        ("without the mark of calls", 1, "｜DSML｜", 0, 1),
        ("without the end of a thought", 1, "</think>", 0, 1),
        ("with another number for the end", 2, "", 1, 0),
        ("without an end", 1, "<｜end▁of▁sentence｜>", 1, 0),
    ] {
        let added: Vec<String> =
            [("<｜begin▁of▁sentence｜>", 0), ("<｜end▁of▁sentence｜>", end), ("</think>", 300), ("｜DSML｜", 301)]
                .iter()
                .filter(|(text, _)| *text != without)
                .map(|(text, id)| format!("{{\"id\": {id}, \"content\": \"{text}\"}}"))
                .collect();
        let (added, vocab) = (added.join(", "), vocab.join(", "));
        let file = format!("{{\"added_tokens\": [{added}], \"model\": {{\"vocab\": {{{vocab}}}, \"merges\": []}}}}");
        std::fs::write(&path, &file).unwrap();
        let original = BpeTokenizer1214::from_hf_json(&path).unwrap();
        assert_eq!((original.has_control_tokens() as u32, original.eos_matches_engine() as u32), (controls, ends), "{name}");
        let (mut input, mut expected) = (Vec::new(), Expected::default());
        put_file(&mut input, FILE, file.as_bytes());
        (0..3).for_each(|_| number(&mut input, 0));
        put_head(&mut expected, &original);
        expected.case(name.into());
        check(&expected, &run(program, input));
    }
    std::fs::remove_file(&path).unwrap();
    println!("of files that lack a mark or have another end, both say so");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (count, mut random) = (args[1].parse().unwrap(), Random(args[2].parse().unwrap()));
    if let Some(file) = args.get(4) {
        model(count, &mut random, &args[3], file, &args[5]);
    } else if count == 0 {
        characters(&args[3]);
    } else {
        refused(&args[3]);
        unfit(&args[3]);
        cases(count, &mut random, &args[3]);
    }
}
