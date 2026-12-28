
// Compares `job` with the server that it replaces, by way of the program `job_run`. This file goes to the end of the
// original's main.rs, after requests.rs. DS41 is a checkout of ds41-fast at the
// commit in upstreams.json. In an empty folder:
//   cp $DS41/front/src/* .
//   cat main.rs $RATTLE/tests/requests.rs $RATTLE/tests/job_diff.rs > diff.rs
//   rustc --edition 2021 --test -O diff.rs
//   COUNT=20000 SEED=1 PROGRAM=./job_run ./diff compares --nocapture
//
// Both answer the same requests with the same tokens in the same steps, by all interfaces, whole and as streams, and
// have to write the same bytes. The time when an answer was made is the only difference, and it is taken out.
#[cfg(test)]
mod compares {
    use super::*;
    use requests::Random;
    use scripts::{add, answer, end_of, timeless, words, Script};
    use std::process::{Command, Stdio};

    fn put(input: &mut Vec<u8>, number: u32) {
        input.extend(number.to_le_bytes());
    }
    fn put_text(input: &mut Vec<u8>, text: &str) {
        put(input, text.chars().count() as u32);
        text.chars().for_each(|c| put(input, c as u32));
    }
    fn put_tokens(input: &mut Vec<u8>, tokens: &[i32]) {
        put(input, tokens.len() as u32);
        tokens.iter().for_each(|token| put(input, *token as u32));
    }

    // The header says how long the body is, and the time counts there.
    fn is_same(ours: &[u8], theirs: &[u8]) -> bool {
        timeless(ours) == timeless(theirs)
    }

    struct Case {
        said: String,
        expected: Vec<u8>,
    }

    fn case(random: &mut Random, tokenizer: &tokenizer1214::BpeTokenizer1214, input: &mut Vec<u8>) -> Case {
        let kind = random.below(3) as u32;
        let (streams, usage) = (random.is(), random.is());
        let (thinks, tools) = (kind != 2 && random.is(), kind != 2 && random.is());
        let stops: Vec<String> = (0..random.below(3))
            .map(|_| random.pick(&["stop", "END", "ab", "é", "\n\n", "🦀1", "word", "<"]).to_string())
            .collect();
        let tokens = answer(random, thinks);
        // 5 is for a schema that can't go on, and 6 stands for an engine that is gone after the last step.
        let last = random.pick(&[1u8, 1, 1, 2, 2, 3, 4, 5, 6]);
        // The steps, and after which one it is too late.
        let mut steps: Vec<Vec<i32>> = Vec::new();
        let mut rest = &tokens[..];
        let most = random.pick(&[1, 3, 8, 40]);
        while !rest.is_empty() {
            let size = (1 + random.below(most) as usize).min(rest.len());
            steps.push(rest[..size].to_vec());
            rest = &rest[size..];
        }
        if last == 1 && random.below(8) != 0 {
            match steps.last_mut() {
                Some(step) if random.is() => step.push(1),
                _ => steps.push(vec![1]),
            }
        }
        if steps.is_empty() {
            steps.push(vec![1]);
        }
        let mut late = (random.below(10) == 0).then(|| 1 + random.below(steps.len() as u64) as usize);
        let count = steps.len();
        let results = steps.iter().enumerate().map(|(at, step)| {
            let records = step.iter().enumerate().map(|(place, token)| {
                let ends = at + 1 == count && place + 1 == step.len() && last != 6;
                ffi::Ds41StepToken {
                    request_id: 1,
                    token_id: *token,
                    is_finished: ends as u8,
                    finish_reason: if ends { end_of(last).0 } else { 0 },
                    from_sam: 0,
                    reserved: if ends { end_of(last).1 } else { 0 },
                }
            });
            Ok(StepBatch::from_slice(&records.collect::<Vec<_>>()))
        });
        let mut results: Vec<StepResult> = results.collect();
        if last == 6 {
            results.push(Err(ffi::DS41_ERR_INTERNAL));
        }
        let mut engine = Script::new(results, random.below(9) as u32);
        // The engine takes the request and has no memory for it later. A stream of ours has begun then.
        let refused = !streams && random.below(12) == 0;
        if refused {
            engine.refuses = Some(ffi::DS41_ERR_OOM_FLOOR);
            (steps, late) = (vec![vec![]], None);
        }
        let count = steps.len();

        // The request.
        let listed: Vec<String> = stops.iter().map(|stop| format!("\"{}\"", json_escape(stop))).collect();
        let listed = listed.join(",");
        let mut echo_text = String::new();
        let mut echo_tokens = Vec::new();
        let tool = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"go\",\"parameters\":{}}}],";
        let other_tool = "\"tools\":[{\"name\":\"go\",\"input_schema\":{}}],";
        let body = match kind {
            0 => format!(
                "{{{}\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"stream\":{streams},\
                 \"thinking\":{thinks},\"stop\":[{listed}],\"stream_options\":{{\"include_usage\":{usage}}}}}",
                if tools { tool } else { "" }
            ),
            1 => format!(
                "{{{}\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"stream\":{streams},\
                 \"thinking\":{{\"type\":\"{}\"}},\"stop_sequences\":[{listed}]}}",
                if tools { other_tool } else { "" },
                if thinks { "enabled" } else { "disabled" }
            ),
            _ => {
                let prompt = words(random, 5) + "x";
                let echo = random.is();
                let written = if random.is() {
                    if echo {
                        echo_text = prompt.clone();
                    }
                    format!("\"{}\"", json_escape(&prompt))
                } else {
                    let mut ids = Vec::new();
                    add(&mut ids, &prompt);
                    ids.truncate(ids.len() - random.below(2) as usize * (random.below(ids.len() as u64) as usize));
                    let ids = if ids.is_empty() { vec![50] } else { ids };
                    if echo {
                        echo_tokens = ids.clone();
                    }
                    format!("[{}]", ids.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(","))
                };
                format!(
                    "{{\"prompt\":{written},\"echo\":{echo},\"stream\":{streams},\"stop\":[{listed}],\
                     \"stream_options\":{{\"include_usage\":{usage}}}}}"
                )
            }
        };
        let root = parse_json(&body).unwrap();
        TEST_MAX_STEPS_OVERRIDE.with(|cell| cell.set(late));
        let mut expected = Vec::new();
        match kind {
            0 => serve_parsed_openai_chat_live(&engine, tokenizer, root, None, &mut expected, &|| false),
            1 => serve_parsed_anthropic_messages_live(&engine, tokenizer, root, None, &mut expected, &|| false),
            _ => serve_parsed_openai_completions_live(&engine, tokenizer, root, &mut expected, &|| false),
        }
        TEST_MAX_STEPS_OVERRIDE.with(|cell| cell.set(None));
        let (params, prompt, _) = engine.asked.lock().unwrap().take().expect(&body);
        let (id, prompt) = (params.request_id, prompt.len());

        // The same for ours.
        put(input, kind);
        put(input, streams as u32 + 2 * thinks as u32 + 4 * tools as u32 + 8 * usage as u32);
        put(input, id as u32);
        put(input, (id >> 32) as u32);
        // A time with as many digits as the present one.
        put(input, 1_800_000_000);
        put(input, 0);
        put(input, prompt as u32);
        put(input, engine.cached);
        put(input, stops.len() as u32);
        stops.iter().for_each(|stop| put_text(input, stop));
        put_text(input, &echo_text);
        put_tokens(input, &echo_tokens);
        let is_gone = last == 6 && !refused;
        put(input, count as u32 + is_gone as u32);
        for (at, step) in steps.iter().enumerate() {
            put_tokens(input, step);
            put(input, match (late.is_some_and(|late| late <= at), at + 1 == count, last) {
                _ if refused => 261,
                (true, _, _) => 256,
                (_, true, 3) => 258,
                (_, true, 4) => 257,
                (_, true, 5) => 260,
                (_, true, 6) => 0,
                (_, true, code) => code as u32,
                _ => 0,
            });
        }
        if is_gone {
            put_tokens(input, &[]);
            put(input, if late.is_some() { 256 } else { 259 });
        }
        Case { said: format!("{body}\nsteps {steps:?}, end {last}, late {late:?}, refused {refused}"), expected }
    }

    // `calls` tells the end of a broken call sooner. If an error comes before the original tells it, our stream has one
    // event more, right before the error.
    fn ends_sooner(ours: &[u8], theirs: &[u8]) -> bool {
        let ours = String::from_utf8_lossy(ours);
        let Some((before, error)) = ours.rsplit_once("event: error\n") else { return false };
        let Some((before, stop)) = before.rsplit_once("event: content_block_stop\n") else { return false };
        !stop.contains("event: ") && is_same(format!("{before}event: error\n{error}").as_bytes(), theirs)
    }

    #[test]
    fn compares() {
        let number = |name: &str| std::env::var(name).unwrap().parse::<u64>().unwrap();
        let (count, mut random) = (number("COUNT"), Random(number("SEED")));
        let program = std::env::var("PROGRAM").unwrap();
        let tokenizer = tokenizer1214::BpeTokenizer1214::builtin_fallback();
        let (mut done, mut bytes, mut differ) = (0, 0, 0);
        let (mut streams, mut errors, mut sooner) = (0, 0, 0);
        while done < count {
            let mut input = Vec::new();
            let now = 500.min(count - done);
            let cases: Vec<Case> = (0..now).map(|_| case(&mut random, &tokenizer, &mut input)).collect();
            let mut child = Command::new(&program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
            let mut stdin = child.stdin.take().unwrap();
            let writer = std::thread::spawn(move || stdin.write_all(&input).unwrap());
            let output = child.wait_with_output().unwrap();
            writer.join().unwrap();
            assert!(output.status.success(), "the program ended with {}", output.status);
            let mut rest = &output.stdout[..];
            for case in &cases {
                let size = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
                let ours = &rest[4..4 + size];
                rest = &rest[8 + size..];
                done += 1;
                bytes += case.expected.len();
                let text = String::from_utf8_lossy(&case.expected);
                streams += text.contains("text/event-stream") as u64;
                errors += (text.contains("event: error") || text.starts_with("HTTP/1.1 5")) as u64;
                if ends_sooner(ours, &case.expected) {
                    sooner += 1;
                } else if !is_same(ours, &case.expected) {
                    differ += 1;
                    if differ <= 3 {
                        println!("{}\nours:\n{}\ntheirs:\n{}", case.said, String::from_utf8_lossy(ours), text);
                    }
                }
            }
            assert!(rest.is_empty());
        }
        println!(
            "{done} answers, {streams} of them streams, {errors} with an error, {bytes} bytes: {differ} differ, and \
             {sooner} tell the end of a broken call sooner"
        );
        assert_eq!(differ, 0);
    }
}
