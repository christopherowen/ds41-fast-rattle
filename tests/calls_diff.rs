// Compares `calls` with the code that it replaces, by way of the program `calls_run`. DS41 is a checkout of ds41-fast
// at the commit in upstreams.json. In an empty folder:
//   ln -s $DS41/front/src original && cp $RATTLE/tests/calls_diff.rs .
//   rustc --edition 2021 -O calls_diff.rs && ./calls_diff COUNT SEED ./calls_run
//
// Both read the same answers in the same pieces. After each piece the original has sent the same, except that it tells
// that a broken call is over only at the marker after it. In the end both have sent the same, and the whole answers
// have the same in them.
use std::io::Write;
use std::process::{Command, Stdio};

#[allow(dead_code)]
#[path = "original/dsml_parser.rs"]
mod dsml_parser;
mod encoding1214 {
    pub const DSML_TOKEN: &str = "｜DSML｜";
    pub const THINK_END: &str = "</think>";
}
use dsml_parser::{ContentSegment, MarkedText, StreamEvent, StreamingDsmlSseState};

// Like the original's in main.rs, for the characters that the answers here have.
fn push_json_escaped(out: &mut String, text: &str) {
    for code in text.chars() {
        match code {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            code => out.push(code),
        }
    }
}

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn pick<'a>(&mut self, all: &[&'a str]) -> &'a str {
        all[self.below(all.len() as u64) as usize]
    }
}

type Token = (String, bool);

const MARKERS: [&str; 9] = [
    "</think>", "<｜DSML｜ calls>", "</｜DSML｜ calls>", "<｜DSML｜ invoke name=\"", "</｜DSML｜ invoke>",
    "<｜DSML｜ parameter name=\"", "</｜DSML｜ parameter>", "\" string=\"", "\">",
];
const SCRAPS: [&str; 34] = [
    "<", "</", "｜DSML｜", " ", "\n", "\n\n", " calls>", " calls", " invoke", " invoke>", " invoke name=\"", " parameter",
    " parameter name=\"", " parameter>", "\"", ">", "\">", "true", "false", "true\">", "false\">", " string=\"", "\" string=\"",
    "a", "b", "q", "é", "｜", "\u{3000}", "\u{85}\t", "\\", "12", "{\"a\": [1, 2]}", "</think>",
];

// Adds a text. The markers in it are control tokens, or, if `fake` is set, ordinary text that is spelled the same.
fn add(tokens: &mut Vec<Token>, text: &str, fake: bool) {
    let mut rest = text;
    while !rest.is_empty() {
        let next = ["｜DSML｜", "</think>"].iter().filter_map(|t| rest.find(t).map(|at| (at, *t))).min();
        let Some((at, token)) = next else {
            tokens.push((rest.to_string(), false));
            return;
        };
        if at > 0 {
            tokens.push((rest[..at].to_string(), false));
        }
        tokens.push((token.to_string(), !fake));
        rest = &rest[at + token.len()..];
    }
}

fn words(random: &mut Random, most: u64) -> String {
    let all = (0..random.below(most)).map(|_| random.pick(&SCRAPS[..]));
    all.filter(|t| !t.contains("DSML") && !t.contains("think")).collect()
}

// An answer as the model should write it.
fn good(random: &mut Random, thinks: bool) -> Vec<Token> {
    let mut tokens = Vec::new();
    if thinks {
        add(&mut tokens, &words(random, 6), false);
        add(&mut tokens, "</think>", false);
    }
    for _ in 0..random.below(3) {
        add(&mut tokens, &words(random, 6), false);
        add(&mut tokens, "\n\n<｜DSML｜ calls>\n", false);
        for _ in 0..random.below(4) {
            let tool = random.pick(&["go", "read_file", "é", ""]);
            add(&mut tokens, &format!("<｜DSML｜ invoke name=\"{tool}\">\n"), false);
            for at in 0..random.below(4) {
                let is_text = random.below(2) == 0;
                let json = ["12", "{\"a\": [1, 2]}", "null", "x"];
                let value = if is_text { words(random, 6) } else { random.pick(&json).to_string() };
                let name = if random.below(20) == 0 { "same".to_string() } else { format!("p{at}") };
                let start = format!("<｜DSML｜ parameter name=\"{name}\" string=\"{is_text}\">");
                add(&mut tokens, &format!("{start}{value}</｜DSML｜ parameter>\n"), false);
            }
            add(&mut tokens, "</｜DSML｜ invoke>\n", false);
        }
        add(&mut tokens, "</｜DSML｜ calls>", false);
    }
    add(&mut tokens, &words(random, 6), false);
    tokens
}

fn case(random: &mut Random, thinks: bool) -> Vec<Token> {
    let mut tokens = good(random, thinks);
    match random.below(4) {
        0 => {}
        // The answer with a few tokens lost, doubled, moved, or made ordinary.
        1 | 2 => {
            for _ in 0..1 + random.below(4) {
                if tokens.is_empty() {
                    break;
                }
                let at = random.below(tokens.len() as u64) as usize;
                match random.below(6) {
                    0 => drop(tokens.remove(at)),
                    1 => tokens.insert(at, tokens[at].clone()),
                    2 => tokens.truncate(at),
                    3 => tokens[at].1 = false,
                    4 => {
                        let mut more = Vec::new();
                        add(&mut more, random.pick(&MARKERS), random.below(8) == 0);
                        tokens.splice(at..at, more);
                    }
                    _ => {
                        let mut codes: Vec<char> = tokens[at].0.chars().collect();
                        if !tokens[at].1 && !codes.is_empty() {
                            codes.remove(random.below(codes.len() as u64) as usize);
                            tokens[at].0 = codes.into_iter().collect();
                        }
                    }
                }
            }
        }
        _ => {
            if random.below(3) > 0 {
                tokens.clear();
            }
            for _ in 0..random.below(40) {
                let text = if random.below(2) == 0 { random.pick(&MARKERS) } else { random.pick(&SCRAPS) };
                add(&mut tokens, text, random.below(12) == 0);
            }
        }
    }
    tokens.retain(|token| !token.0.is_empty());
    tokens
}

// Cuts tokens into pieces. Ordinary text may be cut anywhere, and a control token stays whole.
fn cut(random: &mut Random, tokens: &[Token]) -> Vec<Vec<Token>> {
    let often = 1 + random.below(12);
    let mut pieces = vec![Vec::new()];
    for (text, control) in tokens {
        if *control {
            pieces.last_mut().unwrap().push((text.clone(), true));
        } else {
            for code in text.chars() {
                pieces.last_mut().unwrap().push((code.to_string(), false));
                if random.below(often) == 0 {
                    pieces.push(Vec::new());
                }
            }
        }
        if random.below(often) == 0 {
            pieces.push(Vec::new());
        }
    }
    pieces
}

fn marked(tokens: &[Token]) -> MarkedText {
    let mut whole = MarkedText::default();
    let (text, marks) = whole.parts_mut();
    for (token, control) in tokens {
        if *control {
            marks.push(text.len());
        }
        text.push_str(token);
    }
    whole
}

// What is sent, a character at a time, so that it doesn't matter how it is grouped.
#[derive(Clone, Debug, PartialEq)]
enum Sent {
    Thought(char),
    Said(char),
    Start(usize, String),
    Args(usize, char),
    End(usize),
}

fn sent(events: &[StreamEvent], out: &mut Vec<Sent>) {
    for event in events {
        match event {
            StreamEvent::ReasoningDelta(text) => out.extend(text.chars().map(Sent::Thought)),
            StreamEvent::TextDelta(text) => out.extend(text.chars().map(Sent::Said)),
            StreamEvent::ToolStart { index, name } => out.push(Sent::Start(*index, name.clone())),
            StreamEvent::ToolArgsDelta { index, json_delta } => {
                out.extend(json_delta.chars().map(|code| Sent::Args(*index, code)))
            }
            StreamEvent::ToolEnd { index } => out.push(Sent::End(*index)),
        }
    }
}

// A value that is JSON stands in the arguments in this form, so that it can be told from the others.
fn json(value: &str) -> String {
    let mut out = String::from("[[");
    push_json_escaped(&mut out, value);
    out + "]]"
}

struct Reply<'a>(&'a [u8]);
impl Reply<'_> {
    fn word(&mut self) -> u32 {
        let (word, rest) = self.0.split_at(4);
        self.0 = rest;
        u32::from_le_bytes(word.try_into().unwrap())
    }
    fn text(&mut self) -> String {
        (0..self.word()).map(|_| char::from_u32(self.word()).unwrap()).collect()
    }
}

// Writes the events of `calls` as what the original sends.
#[derive(Default)]
struct Writer {
    sent: Vec<Sent>,
    calls: usize,
    params: usize,
    json: Option<String>,
    whole: usize,
    broken: bool,
}
impl Writer {
    fn args(&mut self, text: &str) {
        let index = self.calls - 1;
        self.sent.extend(text.chars().map(|code| Sent::Args(index, code)));
    }
    fn hear(&mut self, reply: &mut Reply) {
        for _ in 0..reply.word() {
            match reply.word() {
                0 => self.sent.push(Sent::Thought(char::from_u32(reply.word()).unwrap())),
                1 => self.sent.push(Sent::Said(char::from_u32(reply.word()).unwrap())),
                2 => self.broken = true,
                3 => {
                    self.sent.push(Sent::Start(self.calls, reply.text()));
                    (self.calls, self.params) = (self.calls + 1, 0);
                    self.args("{");
                }
                4 => {
                    let is_text = reply.word() == 1;
                    let mut key = String::from(if self.params > 0 { ",\"" } else { "\"" });
                    push_json_escaped(&mut key, &reply.text());
                    key.push_str("\":");
                    self.params += 1;
                    self.json = if is_text { None } else { Some(key.clone()) };
                    if is_text {
                        self.args(&(key + "\""));
                    } else {
                        self.json = Some(key + "\0");
                    }
                }
                5 => {
                    let code = char::from_u32(reply.word()).unwrap();
                    if let Some(json) = &mut self.json {
                        json.push(code);
                    } else {
                        let mut text = String::new();
                        push_json_escaped(&mut text, &code.to_string());
                        self.args(&text);
                    }
                }
                6 => match self.json.take() {
                    Some(text) => {
                        let (key, value) = text.split_once('\0').unwrap();
                        self.args(&(key.to_string() + &json(value)));
                    }
                    None => self.args("\""),
                },
                _ => {
                    if reply.word() == 1 {
                        self.args("}");
                        self.whole += 1;
                    } else {
                        self.broken = true;
                    }
                    self.sent.push(Sent::End(self.calls - 1));
                    self.json = None;
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (count, mut random) = (args[1].parse::<u64>().unwrap(), Random(args[2].parse().unwrap()));
    let mut cases = Vec::new();
    let mut input = Vec::new();
    for _ in 0..count {
        let (thinks, tools) = (random.below(2) == 0, random.below(5) > 0);
        let tokens = case(&mut random, thinks);
        let pieces = cut(&mut random, &tokens);
        let mut put = |word: u32| input.extend(word.to_le_bytes());
        put(thinks as u32);
        put(tools as u32);
        put(pieces.len() as u32);
        for piece in &pieces {
            put(piece.iter().map(|token| token.0.chars().count() as u32).sum());
            piece.iter().for_each(|token| token.0.chars().for_each(|code| put(code as u32 + ((token.1 as u32) << 31))));
        }
        cases.push((thinks, tools, tokens, pieces));
    }
    let mut child = Command::new(&args[3]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(&input).unwrap());
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(output.status.success());

    let mut reply = Reply(&output.stdout);
    let (mut bad, mut sooner, mut pushes, mut calls, mut broken, mut events) = (0, 0, 0u64, 0, 0, 0);
    for (at, (thinks, tools, tokens, pieces)) in cases.iter().enumerate() {
        let mut faults = Vec::new();
        let mut state = StreamingDsmlSseState::new(*thinks, *tools);
        let (mut theirs, mut ours) = (Vec::new(), Writer::default());
        for turn in 0..=pieces.len() {
            let piece = if turn < pieces.len() { marked(&pieces[turn]) } else { MarkedText::default() };
            let mut out = Vec::new();
            state.push(&piece, turn == pieces.len(), &json, &mut out);
            sent(&out, &mut theirs);
            ours.hear(&mut reply);
            pushes += 1;
            let ahead = ours.sent.len().saturating_sub(theirs.len());
            let has_end = matches!(ours.sent.last(), Some(Sent::End(_)));
            let same = ours.sent.starts_with(&theirs) && (ahead == 0 || ahead == 1 && has_end);
            sooner += ahead as u64;
            if !same || (turn == pieces.len() && ahead > 0) {
                faults.push(format!("after piece {turn}: {:?} for {theirs:?}", ours.sent));
            }
        }
        let counts = (state.completed_tool_calls(), state.had_truncated_tool_call());
        if counts != (ours.whole, ours.broken) {
            faults.push(format!("{} calls and {} for {counts:?}", ours.whole, ours.broken));
        }
        let whole = dsml_parser::parse_completion(&marked(tokens), *thinks, *tools);
        let (thought, said) = (reply.text(), reply.text());
        let found: Vec<_> = (0..reply.word())
            .map(|_| {
                let name = reply.text();
                let params = (0..reply.word()).map(|_| (reply.text(), reply.word() == 1, reply.text()));
                (name, params.collect::<Vec<_>>())
            })
            .collect();
        let segments: Vec<_> = (0..reply.word())
            .map(|_| match reply.word() {
                0 => ContentSegment::Text(reply.text()),
                _ => ContentSegment::ToolUse(reply.word() as usize),
            })
            .collect();
        let is_broken = reply.word() == 1;
        let expected: Vec<_> = whole
            .tool_calls
            .iter()
            .map(|call| {
                let params = call.params.iter().map(|p| (p.name.clone(), p.is_string, p.value.clone()));
                (call.name.clone(), params.collect::<Vec<_>>())
            })
            .collect();
        if (&thought, &said, &found, &segments, is_broken)
            != (&whole.reasoning, &whole.content, &expected, &whole.segments, whole.truncated_tool_call)
        {
            faults.push(format!("whole: {:?} for {whole:?}", (thought, said, &found, segments, is_broken)));
        }
        (calls, broken, events) = (calls + found.len(), broken + is_broken as u64, events + ours.sent.len());
        if !faults.is_empty() {
            bad += 1;
            if bad <= 5 {
                println!("case {at}, thinks {thinks}, tools {tools}: {tokens:?}\n  {}", faults[0]);
            }
        }
    }
    assert!(reply.0.is_empty());
    println!(
        "{count} answers in {pushes} pieces: {bad} differ. {events} characters and marks sent, {calls} whole calls, {broken} \
         answers with a broken one, {sooner} pieces after which a broken call was over sooner"
    );
    std::process::exit((bad > 0) as i32);
}
