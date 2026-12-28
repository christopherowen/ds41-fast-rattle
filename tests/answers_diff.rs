// Compares `answers` with the code that it replaces, by way of the program `answers_run`. DS41 is a checkout of
// ds41-fast at the commit in upstreams.json. In an empty folder:
//   ln -s $DS41/front/src original
//   python3 $RATTLE/tests/put_original.py $RATTLE/tests/answers_diff.rs original > diff.rs
//   rustc --edition 2021 -O diff.rs && ./diff COUNT SEED ./answers_run
//
// Both read the same answers in the same pieces, and have to write the same bytes: the whole answers and the streams of
// all interfaces, and the errors. The code of the original stands in this file where a line begins with `//@`. What is
// told in one step is joined first on both sides, because `calls` may cut it otherwise.
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[allow(dead_code)]
#[path = "original/dsml_parser.rs"]
mod dsml_parser;
mod encoding1214 {
    pub const DSML_TOKEN: &str = "｜DSML｜";
    pub const THINK_END: &str = "</think>";
}
use dsml_parser::{MarkedText, StreamEvent, StreamingDsmlSseState};

#[derive(Debug, Clone)]
//@ main.rs | enum JsonVal
#[derive(Clone)]
//@ main.rs | enum NumText
//@ main.rs | impl NumText
//@ main.rs | impl std::ops::Deref for NumText
//@ main.rs | impl std::fmt::Display for NumText
//@ main.rs | impl std::fmt::Debug for NumText
//@ main.rs | impl JsonVal
//@ main.rs | fn last_values
//@ main.rs | pub const DEFAULT_MODEL_ID
//@ main.rs | const DEFAULT_ANTHROPIC_MODEL_ID
//@ main.rs | fn python_number
//@ main.rs | struct JsonParser
//@ main.rs | impl<'a> JsonParser
//@ main.rs | fn parse_json
//@ main.rs | fn push_json_escaped
//@ main.rs | fn json_escape
//@ main.rs | fn format_non_string_param_json
//@ main.rs | fn tool_call_args_json
//@ main.rs | fn format_openai_tool_calls_json
//@ main.rs | fn openai_usage_json
//@ main.rs | fn anthropic_input_usage_fields
//@ main.rs | fn chat_stream_end
//@ main.rs | fn format_openai_chat_response_with_stop
//@ main.rs | fn format_anthropic_message_response_with_stop
//@ main.rs | fn http_json_error
//@ main.rs | const OPENAI_SSE_KEEPALIVE
//@ main.rs | const ANTHROPIC_SSE_PING
//@ main.rs | fn write_sse_error
//@ main.rs | fn write_anthropic_sse_error
#[derive(Clone, Copy, PartialEq, Eq)]
//@ main.rs | enum AnthropicOpenBlock
//@ main.rs | fn close_anthropic_block

fn write_sse_frame(tcp: &mut impl Write, frame: &str) -> std::io::Result<()> {
    tcp.write_all(frame.as_bytes())
}

enum GenerationError {
    Disconnected,
    Other(&'static str, String),
}
impl GenerationError {
    fn code(&self) -> &str {
        if let GenerationError::Other(code, _) = self { code } else { "disconnected" }
    }
    fn message(&self) -> String {
        if let GenerationError::Other(_, message) = self { message.clone() } else { String::new() }
    }
}

// What the live functions have around the code that writes.
struct Stream;
impl Stream {
    fn cancel(&self) {}
}
struct Filter(Option<String>);
impl Filter {
    fn matched(&self) -> Option<&str> {
        self.0.as_deref()
    }
}
struct Reasoning {
    count: usize,
}

struct Case {
    req_id: u64,
    created: u64,
    thinks: bool,
    tools: bool,
    single: bool,
    include_usage: bool,
    prompt_len: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    reasoning: usize,
    code: u8,
    stop: Option<String>,
    echo: String,
    id: String,
    store: bool,
    instructions: Option<String>,
    max_tokens: i32,
    metadata: String,
    previous: Option<String>,
    effort: Option<String>,
    temperature: f32,
    text_format: String,
    tool_choice: String,
    tool_list: String,
    top_p: f32,
    reasoning_effort: i32,
    ignored: Vec<String>,
    advisory: Vec<String>,
    seed: String,
    custom: Vec<&'static str>,
    kind: &'static str,
    message: String,
    param: Option<String>,
    name: Option<String>,
    pieces: Vec<Vec<Token>>,
}

fn chat_stream(case: &Case, steps: &[Vec<StreamEvent>], sse_state: &StreamingDsmlSseState) -> Vec<u8> {
    let (mut wire, stream) = (Vec::new(), Stream);
    let tcp = &mut wire;
    let Case { req_id, created, prompt_len, cached_tokens, completion_tokens, include_usage, .. } = *case;
    let (stop_filter, reasoning) = (Filter(case.stop.clone()), Reasoning { count: case.reasoning });
    let (mut sent_role, mut sse_buf, finish_reason_code) = (false, String::new(), case.code);
    let (cid, model_esc) = (format!("chatcmpl-ds41-{req_id}"), DEFAULT_MODEL_ID);
    (|| {
        //@ main.rs | fn serve_parsed_openai_chat_live | let hdr = | let created
        for events in steps.iter().cloned() {
            //@ main.rs | fn serve_parsed_openai_chat_live | let mut emitted_frame | if emitted_frame {
            let _ = emitted_frame;
        }
        if !sent_role {
            //@ main.rs | fn serve_parsed_openai_chat_live | let role_chunk = | let finish_reason = if stop_filter
        //@ main.rs | fn serve_parsed_openai_chat_live | let finish_reason = if stop_filter
    })();
    wire
}

fn message_stream(case: &Case, steps: &[Vec<StreamEvent>], sse_state: &StreamingDsmlSseState) -> Vec<u8> {
    let (mut wire, stream) = (Vec::new(), Stream);
    let tcp = &mut wire;
    let Case { req_id, prompt_len, cached_tokens, completion_tokens, .. } = *case;
    let (stop_filter, finish_reason_code) = (Filter(case.stop.clone()), case.code);
    let mut sse_buf = String::new();
    let (msg_id, model_esc) = (format!("msg_ds41_{req_id}"), DEFAULT_ANTHROPIC_MODEL_ID);
    let input_usage = anthropic_input_usage_fields(prompt_len, cached_tokens);
    //@ main.rs | fn serve_parsed_anthropic_messages_live | let mut open_block | let mut sse_buf
    (|| {
        //@ main.rs | fn serve_parsed_anthropic_messages_live | let hdr = | let max_steps
        for events in steps.iter().cloned() {
            //@ main.rs | fn serve_parsed_anthropic_messages_live | let mut emitted_frame | if emitted_frame {
            let _ = emitted_frame;
        }
        close_anthropic_block(&mut open_block, &mut sse_buf, tcp).unwrap();
        //@ main.rs | fn serve_parsed_anthropic_messages_live | if !emitted_any_block
    })();
    wire
}

fn text_stream(case: &Case) -> Vec<u8> {
    let (mut wire, stream) = (Vec::new(), Stream);
    let tcp = &mut wire;
    let Case { req_id, created, prompt_len, cached_tokens, completion_tokens, include_usage, .. } = *case;
    let (stop_filter, finish_reason_code) = (Filter(case.stop.clone()), case.code);
    let (cid, model_esc) = (format!("cmpl-ds41-{req_id}"), DEFAULT_MODEL_ID);
    let echo_prefix = Some(case.echo.clone());
    // When the next sign of life would come. `seat` has that.
    let (mut next_keepalive, keepalive) = (None, None::<Duration>);
    (|| {
        //@ main.rs | fn serve_parsed_openai_completions_live | let hdr = | let mut wait
        for piece in &case.pieces {
            let filtered_delta = marked(piece);
            //@ main.rs | fn serve_parsed_openai_completions_live | if !filtered_delta | if stop_hit {
        }
        //@ main.rs | fn serve_parsed_openai_completions_live | let finish_reason = if stop_filter
    })();
    wire
}

fn text_body(case: &Case, text: &str) -> String {
    let Case { req_id, created, prompt_len, cached_tokens, .. } = *case;
    struct Gen {
        finish_reason_code: u8,
        completion_tokens: usize,
    }
    let gen = Gen { finish_reason_code: case.code, completion_tokens: case.completion_tokens };
    let (matched_stop, echo_prefix, raw_text) = (case.stop.clone(), Some(case.echo.clone()), text.to_string());
    let (cid, model_esc) = (format!("cmpl-ds41-{req_id}"), DEFAULT_MODEL_ID);
    //@ main.rs | fn serve_parsed_openai_completions_live | let finish_reason = if matched_stop | let _ = tcp.write_all
    resp
}

mod responses {
    use super::{
        http_json_error, json_escape, parse_json, HashSet, JsonVal, MarkedText, StreamEvent, StreamingDsmlSseState,
    };
    use std::cell::RefCell;
    use std::fmt::Write as _;

    thread_local! {
        static HEX: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        static NOW: RefCell<u64> = const { RefCell::new(0) };
    }
    fn random_hex() -> Result<String, String> {
        HEX.with_borrow_mut(|all| Ok(all.pop().unwrap()))
    }
    fn unix_now() -> u64 {
        NOW.with_borrow(|now| *now)
    }
    mod ffi {
        pub struct Ds41ReqParams {
            pub max_tokens: i32,
            pub temperature: f32,
            pub top_p: f32,
            pub reasoning_effort: i32,
        }
    }
    struct Request {
        stream: bool,
        store: bool,
        instructions: Option<String>,
        metadata: JsonVal,
        parallel_tool_calls: bool,
        previous: Option<String>,
        effort: Option<String>,
        text_format: JsonVal,
        tool_choice: JsonVal,
        tools: JsonVal,
        custom_tools: HashSet<String>,
        ignored: Vec<String>,
        advisory: Vec<String>,
        resolved_model: String,
    }

    //@ responses.rs | const MODEL
    //@ responses.rs | const SSE_HEADER
    //@ responses.rs | fn error
    //@ responses.rs | fn js(
    //@ responses.rs | fn s(
    //@ responses.rs | fn obj
    //@ responses.rs | fn str_field
    //@ responses.rs | struct Envelope
    //@ responses.rs | impl Envelope
    #[derive(Clone, Debug, PartialEq, Eq)]
    //@ responses.rs | enum Status
    //@ responses.rs | impl Status
    #[derive(Default)]
    //@ responses.rs | struct Usage
    //@ responses.rs | impl Usage
    //@ responses.rs | enum Open
    //@ responses.rs | struct OpenCall
    //@ responses.rs | impl OpenCall
    //@ responses.rs | struct Output
    //@ responses.rs | impl Output

    pub fn failure(case: &super::Case) -> String {
        error("200 OK", case.kind, case.param.as_deref(), case.name.as_deref(), &case.message)
    }

    // The stream, or else the whole answer. `broken`: whether the parser had a broken call after that step.
    pub fn respond(case: &super::Case, steps: &[Vec<StreamEvent>], broken: &[bool], stream: bool) -> Vec<u8> {
        HEX.with_borrow_mut(|all| *all = vec![case.seed.clone(), case.id.clone()]);
        NOW.with_borrow_mut(|now| *now = case.created);
        let request = Request {
            stream,
            store: case.store,
            instructions: case.instructions.clone(),
            metadata: parse_json(&case.metadata).unwrap(),
            parallel_tool_calls: !case.single,
            previous: case.previous.clone(),
            effort: case.effort.clone(),
            text_format: parse_json(&case.text_format).unwrap(),
            tool_choice: parse_json(&case.tool_choice).unwrap(),
            tools: parse_json(&case.tool_list).unwrap(),
            custom_tools: case.custom.iter().map(|name| name.to_string()).collect(),
            ignored: case.ignored.clone(),
            advisory: case.advisory.clone(),
            resolved_model: MODEL.to_string(),
        };
        let params = ffi::Ds41ReqParams {
            max_tokens: case.max_tokens,
            temperature: case.temperature,
            top_p: case.top_p,
            reasoning_effort: case.reasoning_effort,
        };
        let (envelope, mut out) = (Envelope::new(&request, &params).unwrap(), Output::new(&request).unwrap());
        let usage = Usage {
            input: case.prompt_len,
            cached: case.cached_tokens,
            output: case.completion_tokens,
            reasoning: case.reasoning,
        };
        if stream {
            out.frames.push_str(SSE_HEADER);
            for name in ["response.created", "response.in_progress"] {
                //@ responses.rs | fn create | out.event(name | // Counted
            }
        }
        // What the original's parser says. The last step has what only the end shows.
        struct Parser {
            broken: bool,
            end: (Vec<StreamEvent>, bool),
        }
        impl Parser {
            fn had_truncated_tool_call(&self) -> bool {
                self.broken
            }
            fn push(&mut self, _: &MarkedText, _: bool, _: &dyn Fn(&str) -> String, events: &mut Vec<StreamEvent>) {
                events.append(&mut self.end.0);
                self.broken = self.end.1;
            }
        }
        let (mut ended, last) = (None, steps.len() - 1);
        for (at, step) in steps[..last].iter().enumerate() {
            let (mut events, mut finish, mut status) = (step.clone(), None, None);
            let done = (at + 1 == last).then_some(case.code);
            let mut parser = Parser { broken: broken[at], end: (steps[last].clone(), broken[last]) };
            for _ in 0..1 {
                //@ responses.rs | fn generate | for event in events.drain(..) { | if let Some(status) = status {
            if let Some(status) = status {
                //@ responses.rs | fn generate | out.close_text( | return Ok(status)
                ended = Some(status);
                break;
            }
        }
        let status = ended.unwrap();
        let body = envelope.render(status.clone(), &out.items, Some(&usage));
        if stream {
            //@ responses.rs | fn create | out.event(&format!( | out.frames
            return out.frames.into_bytes();
        }
        http_json_error("200 OK", &body).into_bytes()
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
    fn is(&mut self) -> bool {
        self.below(2) == 0
    }
    fn pick<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len() as u64) as usize]
    }
    // A number of up to 48 bits, often a small one.
    fn number(&mut self) -> u64 {
        let bits = self.below(48);
        self.next() >> (63 - bits)
    }
}

type Token = (String, bool);

const MARKERS: [&str; 9] = [
    "</think>", "<｜DSML｜ calls>", "</｜DSML｜ calls>", "<｜DSML｜ invoke name=\"", "</｜DSML｜ invoke>",
    "<｜DSML｜ parameter name=\"", "</｜DSML｜ parameter>", "\" string=\"", "\">",
];
const SCRAPS: [&str; 30] = [
    "<", "</", " ", "\n", "\n\n", "\r\n", "\r", "\t", "\"", "\\", "/", "\u{0}", "\u{1}", "\u{8}", "\u{b}", "\u{c}",
    "\u{1f}", "\u{7f}", "\u{85}", "\u{2028}", "é", "語", "🦀", "\u{10ffff}", "\u{e000}", "data: ", "{\"a\": [1, 2]}",
    "null", "word", "event: x",
];

fn words(random: &mut Random, most: u64) -> String {
    (0..random.below(most)).map(|_| random.pick(&SCRAPS)).collect()
}

// JSON as a model writes it: with layout, sometimes with an error, and with any blanks around it.
fn json(random: &mut Random, depth: u64) -> String {
    let blank = |random: &mut Random| random.pick(&["", "", "", " ", "\n", "\t ", "  "]);
    match random.below(if depth == 0 { 6 } else { 9 }) {
        0 => random.pick(&["true", "false", "null", "True", "nul", ""]).to_string(),
        1 => {
            let numbers = ["0", "-0", "12", "-7", "1.5", "1e3", "1E-2", "0.10", "01", "1.", "+1", "-", "1e999"];
            random.pick(&numbers).to_string()
        }
        2 => format!("{}{}", random.number(), random.pick(&["", ".25", "e2", "000000000000000000"])),
        3 | 4 => {
            let parts = ["a", "\\n", "\\u00e9", "\\ud83d\\ude00", "\\ud800", "é", "\\\"", "\\/", "\n", "\\x"];
            let inside: String = (0..random.below(4)).map(|_| random.pick(&parts)).collect();
            format!("\"{inside}\"")
        }
        5 => words(random, 3),
        6 | 7 => {
            let items: Vec<String> = (0..random.below(4))
                .map(|_| format!("{}{}{}", blank(random), json(random, depth - 1), blank(random)))
                .collect();
            format!("[{}]", items.join(","))
        }
        _ => {
            let items: Vec<String> = (0..random.below(4))
                .map(|_| {
                    let name = random.pick(&["\"a\"", "\"b\"", "\"\"", "\"é\\n\"", "a"]);
                    format!("{}{name}{}:{}", blank(random), blank(random), json(random, depth - 1))
                })
                .collect();
            format!("{{{}}}", items.join(","))
        }
    }
}

fn value(random: &mut Random, is_text: bool) -> String {
    if is_text || random.below(5) == 0 {
        return words(random, 6);
    }
    let around = ["", "", " ", "\n", "\u{85}", "\u{a0}", "\u{2028}", "\u{3000} ", "\u{200b}", "\u{1f}", "\r\n"];
    let (before, after) = (random.pick(&around), random.pick(&around));
    format!("{before}{}{after}", json(random, 3))
}

fn add(tokens: &mut Vec<Token>, text: &str) {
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
        tokens.push((token.to_string(), true));
        rest = &rest[at + token.len()..];
    }
}

const TOOLS: [&str; 6] = ["go", "read_file", "é", "", "a\\b\n", "\u{1}"];

// An answer, as the model should write it or with a few tokens lost, doubled or put in.
fn tokens(random: &mut Random, thinks: bool) -> Vec<Token> {
    let mut tokens = Vec::new();
    if thinks {
        add(&mut tokens, &words(random, 6));
        add(&mut tokens, "</think>");
    }
    for _ in 0..random.below(3) {
        add(&mut tokens, &words(random, 6));
        add(&mut tokens, "\n\n<｜DSML｜ calls>\n");
        for _ in 0..random.below(4) {
            let name = random.pick(&TOOLS);
            add(&mut tokens, &format!("<｜DSML｜ invoke name=\"{name}\">\n"));
            // A custom tool has one parameter, if the model does what it is told.
            let is_custom = random.is();
            for at in 0..random.below(4) {
                let is_text = random.below(3) > 0;
                let value = value(random, is_text);
                let mut name = format!("{}{at}", random.pick(&["same", "p", "p\\", "é\t", "input"]));
                if at == is_custom as u64 {
                    name = "input".into();
                }
                let start = format!("<｜DSML｜ parameter name=\"{name}\" string=\"{is_text}\">");
                add(&mut tokens, &format!("{start}{value}</｜DSML｜ parameter>\n"));
            }
            add(&mut tokens, "</｜DSML｜ invoke>\n");
        }
        add(&mut tokens, "</｜DSML｜ calls>");
    }
    add(&mut tokens, &words(random, 6));
    if random.below(3) == 0 {
        for _ in 0..1 + random.below(3) {
            let at = random.below(tokens.len() as u64 + 1) as usize;
            match random.below(4) {
                0 if at < tokens.len() => drop(tokens.remove(at)),
                1 if at < tokens.len() => tokens.insert(at, tokens[at].clone()),
                2 => tokens.truncate(at),
                _ => {
                    let mut more = Vec::new();
                    add(&mut more, random.pick(&MARKERS));
                    tokens.splice(at..at, more);
                }
            }
        }
    }
    tokens
}

// Cuts tokens into pieces, one at the least. Ordinary text may be cut anywhere, and a control token stays whole.
fn cut(random: &mut Random, tokens: &[Token]) -> Vec<Vec<Token>> {
    let often = 1 + random.below(40);
    let mut pieces = vec![Vec::new()];
    for (text, control) in tokens {
        let codes: Vec<String> = if *control { vec![text.clone()] } else { text.chars().map(String::from).collect() };
        for code in codes {
            pieces.last_mut().unwrap().push((code, *control));
            if random.below(often) == 0 {
                pieces.push(Vec::new());
            }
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

// The events of a step, with those joined that say more of the same.
fn joined(events: Vec<StreamEvent>) -> Vec<StreamEvent> {
    let mut out: Vec<StreamEvent> = Vec::new();
    for event in events {
        use StreamEvent::*;
        match (out.last_mut(), &event) {
            (Some(ReasoningDelta(before)), ReasoningDelta(more)) | (Some(TextDelta(before)), TextDelta(more)) => {
                before.push_str(more)
            }
            (Some(ToolArgsDelta { index: a, json_delta: before }), ToolArgsDelta { index: b, json_delta: more })
                if a == b =>
            {
                before.push_str(more)
            }
            _ => out.push(event),
        }
    }
    out
}

fn case(random: &mut Random) -> Case {
    const JSON: [&str; 6] = [
        "{}", "[]", "null", "{\"type\":\"text\"}",
        "[{\"name\":\"a\\nb\",\"n\":[1.50,-2e3,true]}]",
        "{\"é\":\"\\u0007\\\"\",\"é\":\"\\ud83e\\udd80\"}",
    ];
    let (thinks, prompt_len) = (random.is(), random.number() as usize);
    let tokens = tokens(random, thinks);
    let maybe = |random: &mut Random| if random.is() { Some(words(random, 5)) } else { None };
    let stop = if random.below(4) == 0 { maybe(random) } else { None };
    Case {
        req_id: random.number(),
        created: random.number(),
        thinks,
        tools: random.below(5) > 0,
        single: random.below(3) == 0,
        include_usage: random.is(),
        prompt_len,
        cached_tokens: (if random.is() { random.below(prompt_len as u64 + 1) } else { random.number() }) as usize,
        completion_tokens: random.number() as usize,
        reasoning: random.number() as usize,
        code: if stop.is_some() || random.is() { 1 } else { random.below(6) as u8 },
        stop,
        echo: words(random, 4),
        id: format!("{:016x}", random.next()),
        store: random.is(),
        instructions: maybe(random),
        max_tokens: random.below(1 << 31) as i32,
        metadata: random.pick(&JSON).into(),
        previous: maybe(random),
        effort: maybe(random),
        temperature: random.below(2001) as f32 / 1000.0,
        text_format: random.pick(&JSON).into(),
        tool_choice: random.pick(&JSON).into(),
        tool_list: random.pick(&JSON).into(),
        top_p: random.below(1001) as f32 / 1000.0,
        reasoning_effort: random.below(101) as i32,
        ignored: (0..random.below(3)).map(|_| words(random, 4)).collect(),
        advisory: (0..random.below(3)).map(|_| words(random, 4)).collect(),
        seed: format!("{:016x}", random.next()),
        custom: TOOLS.into_iter().filter(|_| random.is()).collect(),
        kind: random.pick(&["invalid_request_error", "server_error"]),
        message: words(random, 9),
        param: maybe(random),
        name: maybe(random),
        pieces: cut(random, &tokens),
    }
}

// The case in the words that `answers_run` reads.
#[derive(Default)]
struct Words(Vec<u8>);
impl Words {
    fn word(&mut self, word: u32) {
        self.0.extend(word.to_le_bytes());
    }
    fn long(&mut self, n: u64) {
        assert!(n < 1 << 48);
        self.word(n as u32);
        self.word((n >> 32) as u32);
    }
    fn bytes(&mut self, text: &str) {
        self.word(text.len() as u32);
        text.bytes().for_each(|byte| self.word(byte as u32));
    }
    fn chars(&mut self, text: &str) {
        self.word(text.chars().count() as u32);
        text.chars().for_each(|code| self.word(code as u32));
    }
    fn maybe(&mut self, text: &Option<String>) {
        self.word(text.is_some() as u32);
        text.iter().for_each(|text| self.bytes(text));
    }
    fn case(&mut self, case: &Case) {
        // JSON as the original's request has it.
        let quoted = |text: &Option<String>| match text {
            Some(text) => format!("\"{}\"", json_escape(text)),
            None => "null".to_string(),
        };
        let json = |text: &str| parse_json(text).unwrap().to_json_string();
        self.long(case.req_id);
        self.long(case.created);
        [case.thinks, case.tools, case.single, case.include_usage].iter().for_each(|is| self.word(*is as u32));
        for n in [case.prompt_len, case.cached_tokens, case.completion_tokens, case.reasoning] {
            self.long(n as u64);
        }
        self.word(case.code as u32);
        self.word(case.stop.is_some() as u32);
        case.stop.iter().for_each(|stop| self.chars(stop));
        self.chars(&case.echo);
        self.bytes(&case.id);
        self.word(case.store as u32);
        self.bytes(&quoted(&case.instructions));
        self.long(case.max_tokens as u64);
        self.bytes(&json(&case.metadata));
        self.bytes(&quoted(&case.previous));
        self.bytes(&quoted(&case.effort));
        self.bytes(&case.temperature.to_string());
        self.bytes(&json(&case.text_format));
        self.bytes(&json(&case.tool_choice));
        self.bytes(&json(&case.tool_list));
        self.bytes(&case.top_p.to_string());
        self.long(case.reasoning_effort as u64);
        for names in [&case.ignored, &case.advisory] {
            self.word(names.len() as u32);
            names.iter().for_each(|name| self.bytes(name));
        }
        self.bytes(&case.seed);
        self.word(case.custom.len() as u32);
        case.custom.iter().for_each(|name| self.chars(name));
        self.bytes(case.kind);
        self.bytes(&case.message);
        self.maybe(&case.param);
        self.maybe(&case.name);
        self.word(case.pieces.len() as u32);
        for piece in &case.pieces {
            self.word(piece.iter().map(|token| token.0.chars().count() as u32).sum());
            for (text, control) in piece {
                text.chars().for_each(|code| self.word(code as u32 + ((*control as u32) << 31)));
            }
        }
    }
}

const NAMES: [&str; 10] = [
    "chat", "message", "completion", "chat stream", "message stream", "completion stream", "response stream",
    "response", "stream errors", "error",
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (count, mut random) = (args[1].parse::<u64>().unwrap(), Random(args[2].parse().unwrap()));
    let (mut cases, mut input) = (Vec::new(), Words::default());
    for _ in 0..count {
        let case = case(&mut random);
        input.case(&case);
        cases.push(case);
    }
    let mut child = Command::new(&args[3]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(&input.0).unwrap());
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(output.status.success());

    let mut rest = &output.stdout[..];
    let mut next = || {
        let (size, after) = rest.split_at(4);
        let (text, after) = after.split_at(u32::from_le_bytes(size.try_into().unwrap()) as usize);
        rest = after;
        text
    };
    let (mut bad, mut by_name, mut bytes, mut calls, mut broken, mut sooner) = (0, [0; 10], 0u64, 0, 0, 0);
    let (mut custom, mut twice) = (0, 0);
    for (at, case) in cases.iter().enumerate() {
        let mut state = StreamingDsmlSseState::new(case.thinks, case.tools);
        let mut steps = Vec::new();
        for (turn, piece) in case.pieces.iter().enumerate() {
            let mut events = Vec::new();
            state.push(&marked(piece), turn + 1 == case.pieces.len(), &format_non_string_param_json, &mut events);
            steps.push(joined(events));
        }
        // `generate` lets the parser know apart that the text is over.
        let mut apart = StreamingDsmlSseState::new(case.thinks, case.tools);
        let (mut apart_steps, mut is_broken) = (Vec::new(), Vec::new());
        for turn in 0..case.pieces.len() + 1 {
            let (mut events, ends) = (Vec::new(), turn == case.pieces.len());
            let piece = if ends { MarkedText::default() } else { marked(&case.pieces[turn]) };
            apart.push(&piece, ends, &format_non_string_param_json, &mut events);
            apart_steps.push(joined(events));
            is_broken.push(apart.had_truncated_tool_call());
        }
        let all: Vec<Token> = case.pieces.iter().flatten().cloned().collect();
        let whole = dsml_parser::parse_completion(&marked(&all), case.thinks, case.tools);
        // `calls` tells sooner that a call is broken. What `generate` makes of that is compared with the same
        // knowledge.
        let sound = u32::from_le_bytes(next().try_into().unwrap()) as usize;
        assert!(!is_broken[..sound].contains(&true) && (sound < is_broken.len()) == whole.truncated_tool_call);
        sooner += is_broken[sound..].contains(&false) as u64;
        is_broken[sound..].fill(true);
        let stop = case.stop.as_deref();
        let text: String = all.iter().map(|token| token.0.as_str()).collect();
        let mut errors = Vec::new();
        write_sse_error(&mut errors, GenerationError::Other(case.kind, case.message.clone()));
        write_anthropic_sse_error(&mut errors, GenerationError::Other(case.kind, case.message.clone()));
        errors.extend(OPENAI_SSE_KEEPALIVE.bytes().chain(ANTHROPIC_SSE_PING.bytes()));
        let theirs: [Vec<u8>; 10] = [
            format_openai_chat_response_with_stop(
                case.req_id, case.created, DEFAULT_MODEL_ID, false, case.include_usage, case.prompt_len, case.cached_tokens,
                case.completion_tokens, case.reasoning, case.code, &whole, stop,
            ).into(),
            format_anthropic_message_response_with_stop(
                case.req_id, DEFAULT_ANTHROPIC_MODEL_ID, false, case.prompt_len, case.cached_tokens,
                case.completion_tokens, case.code, &whole, stop,
            ).into(),
            text_body(case, &text).into(),
            chat_stream(case, &steps, &state),
            message_stream(case, &steps, &state),
            text_stream(case),
            responses::respond(case, &apart_steps, &is_broken, true),
            responses::respond(case, &apart_steps, &is_broken, false),
            errors,
            responses::failure(case).into(),
        ];
        custom += whole.tool_calls.iter().filter(|call| case.custom.contains(&call.name.as_str())).count();
        (calls, broken) = (calls + whole.tool_calls.len(), broken + whole.truncated_tool_call as u64);
        // The original tells a client the first input of a custom tool, and says in the end that it was the last one.
        // Ours goes on with the first one.
        let has_two = whole.tool_calls.iter().any(|call| {
            let names = call.params.iter().filter(|given| given.name == "input");
            case.custom.contains(&call.name.as_str()) && names.count() > 1
        });
        twice += has_two as u64;
        let mut fault = false;
        for (part, theirs) in theirs.iter().enumerate() {
            let ours = next();
            bytes += ours.len() as u64;
            if ours != &theirs[..] && !(has_two && (part == 6 || part == 7)) {
                by_name[part] += 1;
                fault = true;
                if by_name[part] <= 2 {
                    let same = ours.iter().zip(theirs).take_while(|(a, b)| a == b).count();
                    let start = same.saturating_sub(200);
                    let show = |text: &[u8]| {
                        String::from_utf8_lossy(&text[start..text.len().min(same + 250)]).into_owned()
                    };
                    println!("case {at}, {}, after {same} bytes, of {text:?}, {}:", NAMES[part], case.code);
                    println!("  ours   {:?}\n  theirs {:?}", show(ours), show(theirs));
                }
            }
        }
        bad += fault as u64;
    }
    assert!(rest.is_empty());
    println!(
        "{count} answers, each in 10 forms, {bytes} bytes: {bad} differ {by_name:?}. {calls} whole calls, {broken} \
         answers with a broken one, {sooner} of them known sooner. {custom} calls of custom tools, and {twice} answers \
         with two inputs for one"
    );
    std::process::exit((bad > 0) as i32);
}
