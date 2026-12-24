// Compares `chat` with the code that it replaces, by way of the program `chat_run`. WORK is a folder with
// tests/original1214.rs and the files that it names.
//   rustc -O --crate-type lib --crate-name original WORK/original1214.rs
//   rustc -O --extern original=liboriginal.rlib tests/chat_diff.rs && ./chat_diff COUNT SEED ./chat_run [FILE]
//
// Each of the COUNT cases is a made-up conversation: its prompt as it is, and the one with its messages in the order in
// which the original puts them before. Images that the original's prompt leaves out are refused here. That is the one
// difference. FILE is a `tokenizer.json`. With it, the tokens of both prompts are compared too, with sizes for the
// images.
use original::dsml_parser::{ToolCall, ToolParam};
use original::encoding1214::{
    ChatMessage, ContentBlock, EncodedPrompt, encode_normalized, image_order, normalize_messages,
};
use original::tokenizer1214::BpeTokenizer1214;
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

const TEXTS: [&str; 44] = [
    "", "", " ", "\n", "\u{3000}\u{a0}", "a", "Hi", "what is 2+2?", "\n\nline\n", "é漢字👩‍🚀", "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<think>", "</think>", "<｜deepseek_image｜>",
    "<｜latest_reminder｜>", "｜DSML｜", "<｜action｜>", "<｜point｜>", "<｜/point｜>", "<｜ref｜>", "<｜/ref｜>", "<｜box｜>",
    "<｜/box｜>", "<｜polygon｜>", "<｜/polygon｜>", "<｜/poly", "<｜", "｜>", "<", "<tool_result>", "</tool_result>",
    "<system-reminder>", "</system-reminder>", "<system-reminder>x</system-reminder>",
    " <system-reminder></system-reminder>\n", "<system-reminder>a<system-reminder>b</system-reminder>", "\"",
    "&amp;<b>", "</｜DSML｜ parameter>", "{\"a\": 1}",
];

fn text(random: &mut Random) -> String {
    if random.below(4) == 0 {
        return ["<system-reminder>x</system-reminder>", "", " \n"][random.below(3)].into();
    }
    (0..random.below(5)).map(|_| *random.of(&TEXTS)).collect()
}

fn block(random: &mut Random, depth: usize) -> ContentBlock {
    match random.below(if depth > 2 { 12 } else { 16 }) {
        0..=7 => ContentBlock::Text(text(random)),
        8..=9 => ContentBlock::Image(random.below(9)),
        10 => match random.below(3) {
            0 => ContentBlock::Tools { schemas: text(random), instruction: text(random) },
            1 => ContentBlock::ResponseFormat(text(random)),
            _ => ContentBlock::Text(text(random)),
        },
        11 => ContentBlock::Unsupported(text(random)),
        _ => ContentBlock::ToolResult { id: id(random), blocks: blocks(random, depth + 1) },
    }
}

fn blocks(random: &mut Random, depth: usize) -> Vec<ContentBlock> {
    (0..random.below(5)).map(|_| block(random, depth)).collect()
}

fn id(random: &mut Random) -> String {
    random.of(&["", "a", "b", "c", "call_1", "call_12"]).to_string()
}

fn message(random: &mut Random) -> ChatMessage {
    let role = match random.below(40) {
        0 => ["", "System", "users", "latest"][random.below(4)],
        1..=3 => "system",
        4 => "developer",
        5..=6 => "latest_reminder",
        7..=17 => "assistant",
        18..=26 => "tool",
        _ => "user",
    };
    let calls = if role == "assistant" || random.below(20) == 0 { random.below(5) } else { 0 };
    let mut tool_call_ids: Vec<String> = (0..calls).map(|_| id(random)).collect();
    if random.below(10) == 0 {
        tool_call_ids.pop();
    }
    let mut blocks = if role == "system" { system_blocks(random) } else { blocks(random, 0) };
    if random.below(20) > 0 && matches!(role, "system" | "developer" | "latest_reminder" | "assistant") {
        blocks.retain(|block| !has_image(std::slice::from_ref(block)));
    }
    ChatMessage {
        role: role.into(),
        blocks,
        reasoning: (random.below(2) == 0).then(|| text(random)),
        tool_calls: (0..calls).map(|_| call(random)).collect(),
        tool_call_ids,
        tool_call_id: id(random),
        has_tools: random.below(12) == 0,
        task: (random.below(12) == 0).then(|| {
            let tasks = ["action", "query", "authority", "domain", "title", "read_url", "action", "Action", ""];
            random.of(&tasks).to_string()
        }),
        wo_eos: random.below(8) == 0,
    }
}

fn has_image(blocks: &[ContentBlock]) -> bool {
    !image_order(&[ChatMessage { blocks: blocks.to_vec(), ..ChatMessage::default() }]).is_empty()
}

fn system_blocks(random: &mut Random) -> Vec<ContentBlock> {
    let mut list = blocks(random, 0);
    if random.below(2) == 0 {
        list.push(ContentBlock::Tools { schemas: text(random), instruction: text(random) });
    }
    if random.below(3) == 0 {
        list.insert(0, ContentBlock::ResponseFormat(text(random)));
    }
    list
}

fn call(random: &mut Random) -> ToolCall {
    let params = (0..random.below(4))
        .map(|_| ToolParam { name: text(random), is_string: random.below(2) == 0, value: text(random) })
        .collect();
    ToolCall { name: text(random), params }
}

fn number(input: &mut Vec<u8>, number: usize) {
    input.extend((number as u32).to_le_bytes());
}

fn bytes(input: &mut Vec<u8>, bytes: &[u8]) {
    number(input, bytes.len());
    input.extend(bytes);
}

fn put_text(out: &mut Vec<u8>, kind: usize, text: &str) {
    number(out, kind);
    bytes(out, text.as_bytes());
}

fn put_block(out: &mut Vec<u8>, block: &ContentBlock) {
    match block {
        ContentBlock::Text(text) => put_text(out, 0, text),
        ContentBlock::Tools { schemas, instruction } => {
            put_text(out, 1, schemas);
            bytes(out, instruction.as_bytes());
        }
        ContentBlock::ResponseFormat(schema) => put_text(out, 2, schema),
        ContentBlock::Image(image) => {
            number(out, 3);
            number(out, *image);
        }
        ContentBlock::ToolResult { id, blocks } => {
            put_text(out, 4, id);
            let mut pieces = Vec::new();
            let mut count = 0;
            put_pieces(&mut pieces, &mut count, blocks);
            number(out, count);
            out.extend(pieces);
        }
        ContentBlock::Unsupported(name) => put_text(out, 5, name),
    }
}

// The port has blocks in blocks as a flat list.
fn put_pieces(out: &mut Vec<u8>, count: &mut usize, blocks: &[ContentBlock]) {
    for block in blocks {
        *count += 1;
        match block {
            ContentBlock::ToolResult { blocks, .. } => {
                number(out, 6);
                put_pieces(out, count, blocks);
                number(out, 7);
                *count += 1;
            }
            ContentBlock::Tools { .. } | ContentBlock::ResponseFormat(_) => number(out, 8),
            _ => put_block(out, block),
        }
    }
}

fn put_message(out: &mut Vec<u8>, message: &ChatMessage) {
    bytes(out, message.role.as_bytes());
    number(out, message.blocks.len());
    message.blocks.iter().for_each(|block| put_block(out, block));
    bytes(out, message.reasoning.as_deref().unwrap_or("").as_bytes());
    number(out, message.tool_calls.len());
    for call in &message.tool_calls {
        bytes(out, call.name.as_bytes());
        number(out, call.params.len());
        for param in &call.params {
            bytes(out, param.name.as_bytes());
            number(out, param.is_string as usize);
            bytes(out, param.value.as_bytes());
        }
    }
    number(out, message.tool_call_ids.len());
    message.tool_call_ids.iter().for_each(|id| bytes(out, id.as_bytes()));
    bytes(out, message.tool_call_id.as_bytes());
    number(out, message.has_tools as usize);
    match &message.task {
        Some(task) => put_text(out, 1, task),
        None => number(out, 0),
    }
    number(out, message.wo_eos as usize);
}

// The port says which message is wrong, and how. The original has a text for it, so the place is looked up here.
fn put_wrong(out: &mut Vec<u8>, messages: &[ChatMessage], thinking: bool, effort: u32, error: &str) {
    let role = error.starts_with("Unsupported role: ");
    let task = error.starts_with("Unknown task: ");
    number(out, if role { 1 } else if task { 3 } else { 2 });
    number(out, wrong_place(messages, thinking, effort));
}

fn wrong_place(messages: &[ChatMessage], thinking: bool, effort: u32) -> usize {
    (0..messages.len()).find(|&at| fails(messages, at, thinking, effort)).unwrap()
}

// The first message with an image that the original's prompt leaves out.
fn left_out(messages: &[ChatMessage]) -> Option<usize> {
    messages.iter().position(|message| {
        matches!(&*message.role, "system" | "latest_reminder" | "assistant") && has_image(&message.blocks)
    })
}

// Whether the messages up to `at` don't fit. A task counts only if the message after it isn't of some roles.
fn fails(messages: &[ChatMessage], at: usize, thinking: bool, effort: u32) -> bool {
    let mut some = messages[..=at].to_vec();
    if let Some(next) = messages.get(at + 1) {
        let role = if matches!(&*next.role, "assistant" | "latest_reminder") { &next.role } else { "system" };
        some.push(ChatMessage { role: role.into(), ..ChatMessage::default() });
    }
    encode_normalized(&some, thinking, effort).is_err()
}

// The tokens of a prompt, or that it has another count of images.
fn put_tokens(
    out: &mut Vec<u8>,
    tokenizer: &BpeTokenizer1214,
    prompt: &EncodedPrompt,
    sizes: &[u32],
    counts: &mut Counts,
) {
    match tokenizer.encode_prompt_vl(prompt, sizes) {
        Ok((tokens, starts)) => {
            number(out, 0);
            number(out, tokens.len());
            tokens.iter().for_each(|&token| number(out, token as usize));
            number(out, starts.len());
            starts.iter().for_each(|&start| number(out, start as usize));
            counts.tokens += tokens.len();
            counts.images += starts.len();
        }
        Err(message) => {
            counts.misfits += 1;
            if message.starts_with("more") {
                return number(out, 1);
            }
            number(out, 2);
            number(out, message.split(['(', ')']).nth(1).unwrap().parse().unwrap());
        }
    }
}

fn put_prompt(
    out: &mut Vec<u8>,
    messages: &[ChatMessage],
    (thinking, effort): (bool, u32),
    tokenizer: Option<(&BpeTokenizer1214, &[u32])>,
    counts: &mut Counts,
) {
    let found = encode_normalized(messages, thinking, effort);
    if let Some(at) = left_out(messages) {
        if found.is_ok() || at <= wrong_place(messages, thinking, effort) {
            number(out, 4);
            number(out, at);
            counts.left_out += 1;
            return;
        }
    }
    match found {
        Ok(prompt) => {
            number(out, 0);
            let parts = prompt.segments();
            number(out, parts.len());
            for (special, text) in parts {
                put_text(out, special as usize, text);
            }
            number(out, prompt.opens_thinking() as usize);
            if let Some((tokenizer, sizes)) = tokenizer {
                put_tokens(out, tokenizer, &prompt, sizes, counts);
            }
            counts.right += 1;
        }
        Err(error) => {
            put_wrong(out, messages, thinking, effort, &error);
            counts.wrong += 1;
        }
    }
}

// Without the IDs of calls, the answers stay in the order in which they came.
fn answers_moved(messages: &[ChatMessage], ordered: &[ChatMessage]) -> bool {
    let mut without = messages.to_vec();
    without.iter_mut().for_each(|message| message.tool_call_ids.clear());
    let without = normalize_messages(without);
    without.iter().zip(ordered).any(|(one, other)| format!("{:?}", one.blocks) != format!("{:?}", other.blocks))
}

#[derive(Default)]
struct Counts {
    right: usize,
    wrong: usize,
    left_out: usize,
    tokens: usize,
    images: usize,
    misfits: usize,
}

struct Expected {
    bytes: Vec<u8>,
    cases: Vec<(usize, String)>,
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (count, mut random) = (args[1].parse().unwrap(), Random(args[2].parse().unwrap()));
    let (mut raw, mut normal, mut joined, mut sorted) = (Counts::default(), Counts::default(), 0, 0);
    let file = args.get(4).map(|path| std::fs::read(path).unwrap());
    let tokenizer = args.get(4).map(|path| BpeTokenizer1214::from_hf_json(std::path::Path::new(path)).unwrap());
    let mut done = 0;
    while done < count {
        let (mut input, mut expected) = (Vec::new(), Expected { bytes: Vec::new(), cases: Vec::new() });
        number(&mut input, file.is_some() as usize);
        file.iter().for_each(|file| bytes(&mut input, file));
        for _ in 0..1000.min(count - done) {
            let len = [1, 2, 3, 5, 9][random.below(5)];
            let messages: Vec<_> = (0..random.below(len + 1)).map(|_| message(&mut random)).collect();
            let thinking = random.below(2) == 0;
            let effort = [0, 1, 7, 9, 10, 55, 99, 100, 101, u32::MAX][random.below(10)];
            expected.cases.push((expected.bytes.len(), format!("{thinking} {effort} {messages:?}")));
            let ordered = normalize_messages(messages.clone());
            joined += (ordered.len() != messages.len()) as usize;
            sorted += answers_moved(&messages, &ordered) as usize;
            let mut sizes = Vec::new();
            if file.is_some() {
                let images = image_order(&ordered).len() + (random.below(10) == 0) as usize * random.below(3);
                sizes.extend((0..images).map(|_| random.below(1025) as u32));
            }
            let tokenizer = tokenizer.as_ref().map(|tokenizer| (tokenizer, &sizes[..]));
            for (messages, counts) in [(&messages, &mut raw), (&ordered, &mut normal)] {
                number(&mut input, messages.len());
                messages.iter().for_each(|message| put_message(&mut input, message));
                number(&mut input, thinking as usize);
                number(&mut input, effort as usize);
                if file.is_some() {
                    number(&mut input, sizes.len());
                    sizes.iter().for_each(|&size| number(&mut input, size as usize));
                }
                put_prompt(&mut expected.bytes, messages, (thinking, effort), tokenizer, counts);
            }
            done += 1;
        }
        check(&expected, &run(&args[3], input));
    }
    println!(
        "{done} conversations, all the same: {} prompts and {} wrong ones as they are, {} and {} in order; {joined} \
         with messages that belong together, {sorted} with answers in another order than their calls. Not the same are \
         {} and {} with an image where the prompt has no place for one",
        raw.right, raw.wrong, normal.right, normal.wrong, raw.left_out, normal.left_out
    );
    if file.is_some() {
        println!(
            "The prompts have {} tokens and {} images, all the same, and {} have a wrong count of images for both",
            raw.tokens + normal.tokens,
            raw.images + normal.images,
            raw.misfits + normal.misfits
        );
    }
}
