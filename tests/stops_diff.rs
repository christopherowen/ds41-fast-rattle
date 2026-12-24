// Compares `stops` with the code that it replaces, by way of the program `stops_run`. DS41 is a checkout of ds41-fast
// at the commit in upstreams.json. In an empty folder:
//   ln -s $DS41/front/src original && cp $RATTLE/tests/stops_diff.rs .
//   for part in 'struct GenerationResult' 'fn accumulate_step_tokens' 'struct ReasoningTokens' 'impl ReasoningTokens' \
//     'fn decode_step_with_stop_filter' 'fn run_stream_to_completion_with_stops_and_pending'; do
//     sed -n "/^$part/,/^}/p" original/main.rs; done > parts.rs
//   rustc --edition 2021 -O stops_diff.rs && ./stops_diff COUNT SEED ./stops_run
//
// The functions of main.rs run as they are, with a tokenizer and an engine that play a list of tokens. Both get the
// same steps. After each step both have sent the same text, and in the end they have the same counts and the same
// reason. If two stop sequences begin at the same place, the original names one that depends on how the text was cut,
// and `stops` always the shorter one. That is counted apart.
#![allow(dead_code, unused_variables, clippy::all)]
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Duration;

#[path = "original/dsml_parser.rs"]
mod dsml_parser;
mod encoding1214 {
    pub const DSML_TOKEN: &str = "｜DSML｜";
    pub const THINK_END: &str = "</think>";
}
fn push_json_escaped(out: &mut String, text: &str) {
    out.push_str(text);
}

const EOS_TOKEN_ID: i32 = 1;
const THINK_END_ID: i32 = 2;

mod ffi {
    #[derive(Clone, Copy, Debug)]
    pub struct Ds41StepToken {
        pub token_id: i32,
        pub is_finished: u8,
        pub finish_reason: u8,
    }
    pub struct Ds41PrefixInfo;
}

mod tokenizer1214 {
    // The bytes of each token. A character that isn't whole waits for the next token, as in the original.
    pub struct BpeTokenizer1214(pub Vec<(Vec<u8>, bool)>);
    impl BpeTokenizer1214 {
        pub fn special_token_id(&self, token: &str) -> Option<i32> {
            (token == super::encoding1214::THINK_END).then_some(super::THINK_END_ID)
        }
        pub fn decode_marked_step(
            &self,
            ids: &[i32],
            pending: &mut Vec<u8>,
            done: bool,
            out: &mut super::dsml_parser::MarkedText,
        ) {
            let (text, marks) = out.parts_mut();
            for &id in ids {
                let (bytes, control) = &self.0[id as usize];
                if *control {
                    text.push_str(&String::from_utf8_lossy(pending));
                    pending.clear();
                    marks.push(text.len());
                }
                pending.extend(bytes);
                loop {
                    match std::str::from_utf8(pending) {
                        Ok(whole) => {
                            text.push_str(whole);
                            pending.clear();
                            break;
                        }
                        Err(error) => {
                            let good = error.valid_up_to();
                            text.push_str(std::str::from_utf8(&pending[..good]).unwrap());
                            let Some(bad) = error.error_len() else {
                                pending.drain(..good);
                                break;
                            };
                            text.push('\u{fffd}');
                            pending.drain(..good + bad);
                        }
                    }
                }
            }
            if done {
                text.push_str(&String::from_utf8_lossy(pending));
                pending.clear();
            }
        }
    }
}

#[derive(Debug)]
enum GenerationError {
    TimedOut,
}
struct GenerationWait;
impl GenerationWait {
    fn new(_: Duration, _: &dyn Fn() -> bool) -> Self {
        GenerationWait
    }
}
// The engine: it gives the steps, and notes if it is told to stop.
struct StepRecv<'a> {
    steps: std::slice::Iter<'a, Vec<ffi::Ds41StepToken>>,
    stopped: &'a std::cell::Cell<bool>,
}
impl StepRecv<'_> {
    fn prefix(&self) -> Option<ffi::Ds41PrefixInfo> {
        None
    }
    fn cancel_for_timeout(&mut self) {}
    fn cancel_for_stop(&mut self) {
        self.stopped.set(true);
    }
    fn recv_next(&mut self, _: &mut GenerationWait) -> Result<Vec<ffi::Ds41StepToken>, GenerationError> {
        self.steps.next().cloned().ok_or(GenerationError::TimedOut)
    }
}

include!("parts.rs");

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

struct Case {
    thinks: bool,
    stops: Vec<String>,
    tokenizer: tokenizer1214::BpeTokenizer1214,
    steps: Vec<Vec<ffi::Ds41StepToken>>,
}

// Few letters, so that stop sequences begin often, overlap, and come in pieces.
const BITS: [&str; 12] = ["a", "b", "ab", "aab", "ba", "é", "\n", "<", "/", "</think>", "｜DSML｜", "aé"];

fn bits(random: &mut Random, narrow: bool, most: u64) -> String {
    (0..random.below(most + 1)).map(|_| if narrow { random.pick(&BITS[..5]) } else { random.pick(&BITS) }).collect()
}

fn case(random: &mut Random) -> Case {
    let narrow = random.below(2) == 0;
    let thinks = random.below(3) == 0;
    let mut stops: Vec<String> = (0..random.below(5)).map(|_| bits(random, narrow, 4)).collect();
    if !stops.is_empty() && random.below(3) == 0 {
        // One that begins like another one.
        let one = stops[0].clone();
        stops.push(one + "ab");
    }
    let mut tokens: Vec<(Vec<u8>, bool)> =
        vec![(Vec::new(), false), (b"EOS".to_vec(), false), ("</think>".into(), true)];
    let mut ids = Vec::new();
    for _ in 0..random.below(40) {
        let id = match random.below(24) {
            0 => EOS_TOKEN_ID,
            1 => THINK_END_ID,
            kind => {
                let (bytes, control) = match kind {
                    2 => ("｜DSML｜".into(), true),
                    3 => (vec![[0xc3u8, 0xa9, 0xff, 0xef][random.below(4) as usize]], false),
                    4 => (stops.first().cloned().unwrap_or_default().into_bytes(), false),
                    _ => (bits(random, narrow, 3).into_bytes(), false),
                };
                tokens.push((bytes, control));
                tokens.len() as i32 - 1
            }
        };
        ids.push(id);
    }
    // The request may end before the last token, and what comes after that isn't looked at.
    let last = if random.below(4) == 0 { random.below(ids.len() as u64 + 1) } else { ids.len() as u64 };
    let reason = [1, 1, 2, 3][random.below(4) as usize];
    let token = |&token_id: &i32| ffi::Ds41StepToken { token_id, is_finished: 0, finish_reason: 0 };
    let mut all: Vec<_> = ids.iter().map(token).collect();
    all.insert(last as usize, ffi::Ds41StepToken { token_id: 1, is_finished: 1, finish_reason: reason });
    if last > 0 && random.below(3) == 0 {
        all[last as usize].token_id = ids[last as usize - 1];
    }
    let most = 1 + random.below(6);
    let mut steps = Vec::new();
    while !all.is_empty() {
        let count = random.below(most + 1).min(all.len() as u64);
        steps.push(all.drain(..count as usize).collect());
    }
    Case { thinks, stops, tokenizer: tokenizer1214::BpeTokenizer1214(tokens), steps }
}

fn marked(text: &dsml_parser::MarkedText) -> Vec<u32> {
    let mut copy = text.clone();
    let (text, marks) = copy.parts_mut();
    let control = |at: usize| {
        marks.iter().any(|&from| {
            let len = if text[from..].starts_with("</think>") { "</think>".len() } else { "｜DSML｜".len() };
            from <= at && at < from + len
        })
    };
    text.char_indices().map(|(at, code)| code as u32 + ((control(at) as u32) << 31)).collect()
}

struct Reply<'a>(&'a [u8]);
impl Reply<'_> {
    fn word(&mut self) -> u32 {
        let (word, rest) = self.0.split_at(4);
        self.0 = rest;
        u32::from_le_bytes(word.try_into().unwrap())
    }
    fn letters(&mut self) -> Vec<u32> {
        (0..self.word()).map(|_| self.word()).collect()
    }
    fn text(&mut self) -> String {
        self.letters().into_iter().map(|code| char::from_u32(code).unwrap()).collect()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (count, mut random) = (args[1].parse::<u64>().unwrap(), Random(args[2].parse().unwrap()));
    let (mut cases, mut input) = (Vec::new(), Vec::new());
    for _ in 0..count {
        let case = case(&mut random);
        let mut put = |word: u32| input.extend(word.to_le_bytes());
        put(case.thinks as u32);
        put(case.stops.len() as u32);
        for stop in &case.stops {
            put(stop.chars().count() as u32);
            stop.chars().for_each(|code| put(code as u32));
        }
        put(case.steps.len() as u32);
        let mut pending = Vec::new();
        for step in &case.steps {
            put(step.len() as u32);
            for token in step {
                let hidden = token.token_id == EOS_TOKEN_ID || (token.is_finished != 0 && token.finish_reason == 3);
                let ids = [token.token_id];
                let mut text = dsml_parser::MarkedText::default();
                let shown: &[i32] = if hidden { &[] } else { &ids };
                case.tokenizer.decode_marked_step(shown, &mut pending, token.is_finished != 0, &mut text);
                put(if token.is_finished != 0 { token.finish_reason as u32 + 1 } else { 0 });
                let letters = marked(&text);
                put(letters.len() as u32);
                letters.into_iter().for_each(&mut put);
            }
        }
        cases.push(case);
    }
    let mut child = Command::new(&args[3]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(&input).unwrap());
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(output.status.success());

    let mut reply = Reply(&output.stdout);
    let (mut bad, mut stopped, mut asked, mut other_name, mut steps) = (0, 0, 0, 0, 0u64);
    for (at, case) in cases.iter().enumerate() {
        let mut faults = Vec::new();
        // A stop sequence in the original's answer is the same, or one that begins with ours.
        let mut same_stop = |ours: &Option<String>, theirs: &Option<String>| match (ours, theirs) {
            (Some(ours), Some(theirs)) if ours != theirs && theirs.starts_with(ours.as_str()) => {
                other_name += 1;
                true
            }
            _ => ours == theirs,
        };
        // As in a stream: the loop of serve_parsed_openai_chat_live.
        let mut filter = dsml_parser::PostThinkStopFilter::new(case.thinks, case.stops.clone());
        let (mut pending, mut raw) = (Vec::new(), dsml_parser::MarkedText::default());
        let (mut ids, mut used, mut reason, mut over) = (Vec::new(), 0, None, false);
        for (turn, step) in case.steps.iter().enumerate() {
            let mut sent = dsml_parser::MarkedText::default();
            if !over && !step.is_empty() {
                let (done, hit) = decode_step_with_stop_filter(
                    step, &case.tokenizer, &mut pending, &mut filter, None, &mut ids, &mut used, &mut raw, &mut sent,
                );
                over = hit || done.is_some();
                reason = if hit { Some(1) } else { done };
            }
            let (ours, is_over) = (reply.letters(), reply.word() == 1);
            steps += 1;
            if ours != marked(&sent) || is_over != over {
                faults.push(format!("step {turn}: {ours:?} {is_over} for {sent:?} {over}"));
            }
        }
        let (our_used, our_thought) = (reply.word() as usize, reply.word() as usize);
        let (our_stop, our_reason) = match reply.word() {
            0 => (None, None),
            1 => (Some(reply.text()), Some(1)),
            _ => (None, Some(reply.word() as u8)),
        };
        let runs = reply.word() == 1;
        if our_used != used || our_reason != reason || !same_stop(&our_stop, &filter.matched().map(str::to_string)) {
            let theirs = filter.matched();
            faults.push(format!("stream: {our_used} {our_reason:?} {our_stop:?} for {used} {reason:?} {theirs:?}"));
        }
        // At once: the loop runs to the end, and then the text is cut.
        let stop_asked = std::cell::Cell::new(false);
        let stream = StepRecv { steps: case.steps.iter(), stopped: &stop_asked };
        let (all, early) = run_stream_to_completion_with_stops_and_pending(
            stream, 10000, Duration::from_secs(1), &|| false, Some(&case.tokenizer), case.thinks, &case.stops, &[],
        )
        .unwrap();
        let mut text = dsml_parser::MarkedText::default();
        case.tokenizer.decode_marked_step(&all.tokens, &mut Vec::new(), true, &mut text);
        let stop = dsml_parser::truncate_at_stop_sequence(&mut text, case.thinks, &case.stops).or(early);
        let (our_text, has_stop) = (reply.letters(), reply.word() == 1);
        let whole_stop = has_stop.then(|| reply.text());
        if our_text != marked(&text) || !same_stop(&whole_stop, &stop) {
            faults.push(format!("whole: {our_text:?} {whole_stop:?} for {text:?} {stop:?}"));
        }
        let counts = (all.completion_tokens, all.reasoning_tokens, Some(all.finish_reason_code), stop_asked.get());
        if (our_used, our_thought, our_reason, runs) != counts {
            faults.push(format!("counts: {our_used} {our_thought} {our_reason:?} {runs} for {counts:?}"));
        }
        stopped += has_stop as u64;
        asked += runs as u64;
        if !faults.is_empty() {
            bad += 1;
            if bad <= 5 {
                let bytes = |t: &ffi::Ds41StepToken| &case.tokenizer.0[t.token_id as usize].0;
                let show = |t| (String::from_utf8_lossy(bytes(t)), t.is_finished, t.finish_reason);
                let texts: Vec<Vec<_>> = case.steps.iter().map(|step| step.iter().map(show).collect()).collect();
                println!("case {at}, thinks {}, stops {:?}: {texts:?}", case.thinks, case.stops);
                println!("  {}", faults.join("\n  "));
            }
        }
    }
    assert!(reply.0.is_empty());
    println!(
        "{count} answers in {steps} steps: {bad} differ. {stopped} ended at a stop sequence, {asked} of them before the engine \
         was done, and the original named a longer one that begins at the same place {other_name} times"
    );
    std::process::exit((bad > 0) as i32);
}
