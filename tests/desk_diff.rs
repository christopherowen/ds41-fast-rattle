
// Compares `desk` with the server that it replaces, by way of the program `desk_run`. This file goes to the end of the
// original's main.rs, after requests.rs. DS41 is a checkout of ds41-fast at the commit in upstreams.json. In an empty
// folder:
//   cp $DS41/front/src/* .
//   cat main.rs $RATTLE/tests/requests.rs $RATTLE/tests/desk_diff.rs > diff.rs
//   rustc --edition 2021 --test -O diff.rs
//   COUNT=20000 SEED=1 PROGRAM=./desk_run ./diff compares --nocapture
//
// A few clients come at once. Their requests arrive in pieces, the engine makes their tokens in steps, and their
// sockets take some bytes at a time, all of it in any order. Each has to get the bytes that the original gives it when
// it is alone. The time when an answer was made is the only difference, and it is taken out. Some clients leave early:
// they have the start of that, and their request is cancelled. In some games the engine is gone before all answers are
// whole.
#[cfg(test)]
mod compares {
    use super::*;
    use requests::{is_wrong_form, request, Random};
    use scripts::{answer, end_of, timeless, Script};
    use std::process::{Command, Stdio};

    type Asked = (ffi::Ds41ReqParams, Vec<i32>, ffi::Ds41SubmitOpts);

    // A client, and what still happens to it, the next one last.
    struct Client {
        request: String,
        expected: Vec<u8>,
        asked: Option<Asked>,
        held: [u32; 2],
        has_seed: bool,
        later: Vec<Vec<u32>>,
        leaves: bool,
        said: String,
        // The engine is gone before the answer is whole.
        breaks: bool,
        // It is whole before the engine ends it.
        is_early: bool,
    }

    fn put(out: &mut Vec<u8>, number: u32) {
        out.extend(number.to_le_bytes());
    }

    // As `serve_owned_http_request` does it, with another engine.
    fn serve(engine: &Script, tokenizer: &tokenizer1214::BpeTokenizer1214, req: &str) -> Vec<u8> {
        let mut out = Vec::new();
        let gone = || false;
        let target = request_target(req, false);
        let body = req.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
        match (target, parse_json(body)) {
            (Ok(("POST", "/v1/chat/completions")), Ok(root)) => {
                serve_parsed_openai_chat_live(engine, tokenizer, root, None, &mut out, &gone)
            }
            (Ok(("POST", "/v1/messages")), Ok(root)) => {
                serve_parsed_anthropic_messages_live(engine, tokenizer, root, None, &mut out, &gone)
            }
            (Ok(("POST", "/v1/completions")), Ok(root)) => {
                serve_parsed_openai_completions_live(engine, tokenizer, root, &mut out, &gone)
            }
            _ => out = handle_http_with_backend(engine, tokenizer, false, req, &gone).into_bytes(),
        }
        out
    }

    // The steps in which the engine makes an answer, each with the code of its end or 0. A fault comes without tokens:
    // the original drops those that come with it.
    fn steps_of(random: &mut Random) -> Vec<(Vec<i32>, u8)> {
        let thinks = random.is();
        let tokens = answer(random, thinks);
        let last = random.pick(&[1u8, 1, 1, 2, 2, 3, 4, 5]);
        let mut steps: Vec<(Vec<i32>, u8)> = Vec::new();
        let mut rest = &tokens[..];
        let most = random.pick(&[1, 3, 8, 40]);
        while !rest.is_empty() {
            let size = (1 + random.below(most) as usize).min(rest.len());
            steps.push((rest[..size].to_vec(), 0));
            rest = &rest[size..];
        }
        match steps.last_mut() {
            Some(_) if last > 2 => steps.push((Vec::new(), last)),
            Some((step, code)) => {
                if last == 1 {
                    step.push(1);
                }
                *code = last;
            }
            None => steps.push((if last > 2 { Vec::new() } else { vec![1] }, last)),
        }
        steps
    }

    fn results(steps: &[(Vec<i32>, u8)]) -> Vec<StepResult> {
        let batch = |(step, code): &(Vec<i32>, u8)| {
            let step = if step.is_empty() { &vec![0] } else { step };
            let records = step.iter().enumerate().map(|(place, token)| {
                let ends = *code != 0 && place + 1 == step.len();
                ffi::Ds41StepToken {
                    request_id: 1,
                    token_id: *token,
                    is_finished: ends as u8,
                    finish_reason: if ends { end_of(*code).0 } else { 0 },
                    from_sam: 0,
                    reserved: if ends { end_of(*code).1 } else { 0 },
                }
            });
            Ok(StepBatch::from_slice(&records.collect::<Vec<_>>()))
        };
        steps.iter().map(batch).collect()
    }

    // The same request, for a stream.
    fn as_stream(req: String) -> String {
        let Some((head, body)) = req.split_once("\r\n\r\n{") else { return req };
        let (length, rest) = (format!("Content-Length: {}", body.len() + 1), body.trim_start());
        if !head.contains(&length) || rest.starts_with('}') {
            return req;
        }
        let body = format!("{{\"stream\":true,{body}");
        format!("{}\r\n\r\n{body}", head.replace(&length, &format!("Content-Length: {}", body.len())))
    }

    fn client(
        random: &mut Random,
        tokenizer: &tokenizer1214::BpeTokenizer1214,
        key: u32,
        room: usize,
        breaks: bool,
    ) -> Client {
        let mut req = request(random);
        while req.starts_with("GET /metrics ") {
            req = request(random);
        }
        if random.is() {
            req = as_stream(req);
        }
        let mut steps = steps_of(random);
        if breaks {
            steps.truncate(random.below(steps.len() as u64) as usize);
        }
        // The engine makes one token for `/health_generate`, and ends with it.
        let is_probe = req.starts_with("GET /health_generate");
        let first = if is_probe { steps.first().and_then(|(step, _)| step.first().copied()) } else { None };
        if let Some(token) = first {
            steps = vec![(vec![token], 2)];
        }
        let breaks = breaks && first.is_none();
        // The engine tells this number with its first news. If it is gone before, nobody knows it.
        let cached = if steps.is_empty() { 0 } else { random.below(9) as u32 };
        let refused = random.rarely(9);
        // What the original gives, or what it would if something else came last.
        let given = |other: bool| {
            let mut made = results(&steps);
            if breaks {
                made.push(Err(ffi::DS41_ERR_INTERNAL));
            }
            if other {
                made.pop();
                made.push(Err(ffi::DS41_ERR_ADMISSION));
            }
            let mut engine = Script::new(made, cached);
            engine.most = room;
            if refused {
                engine.refuses = Some(ffi::DS41_ERR_ADMISSION);
            }
            NEXT_REQ_ID.store(key as u64, Ordering::Relaxed);
            // The original counts steps, and not the time alone.
            TEST_MAX_STEPS_OVERRIDE.with(|cell| cell.set(Some(1 << 20)));
            let expected = serve(&engine, tokenizer, &req);
            let asked = engine.asked.lock().unwrap().take();
            (expected, asked, engine.holds())
        };
        let (expected, asked, held) = given(false);
        // The answer is over before the last step, and the engine has to be told.
        let has_more = first.is_none() && steps.len() + breaks as usize > 1;
        let is_early = asked.is_some() && !refused && has_more && timeless(&given(true).0) == timeless(&expected);

        // What happens, the last thing first.
        let mut later = Vec::new();
        if asked.is_some() && !refused {
            for (at, (step, code)) in steps.iter().enumerate().rev() {
                let end = match code {
                    4 | 5 => *code as u32 + 1,
                    code => *code as u32,
                };
                // The number counts in the first news only.
                let cached = if at == 0 { cached } else { random.below(9) as u32 };
                let mut news = vec![5, 0, 1, key, end, cached, step.len() as u32];
                news.extend(step.iter().map(|token| *token as u32));
                later.push(news);
            }
        }
        let bytes = req.as_bytes();
        let mut end = bytes.len();
        while end > 0 {
            let most = random.pick(&[3, 90, 5000]);
            let start = end - (1 + random.below(most) as usize).min(end);
            let mut came = vec![1, 0, key, (end - start) as u32];
            came.extend(bytes[start..end].iter().map(|byte| *byte as u32));
            later.push(came);
            end = start;
        }
        if refused {
            later.push(vec![7, 0, key]);
        }
        let has_seed = parse_json(req.split_once("\r\n\r\n").unwrap().1)
            .is_ok_and(|root| root.get("seed").is_some_and(|value| !matches!(value, JsonVal::Null)));
        let said = format!("steps {steps:?}\nrefused {refused}, breaks {breaks}, cached {cached}");
        Client { request: req, expected, asked, held, has_seed, later, leaves: random.rarely(12), said, breaks, is_early }
    }

    fn play(step: &[u32], input: &mut Vec<u8>) {
        if step[0] == 1 {
            step[..4].iter().for_each(|number| put(input, *number));
            input.extend(step[4..].iter().map(|byte| *byte as u8));
        } else {
            step.iter().for_each(|number| put(input, *number));
        }
    }

    // Several clients at once.
    fn game(random: &mut Random, tokenizer: &tokenizer1214::BpeTokenizer1214, input: &mut Vec<u8>) -> Vec<Client> {
        let room = random.pick(&[20usize, 300, 9000, 1 << 20]);
        let count = 1 + random.below(6) as u32;
        let gone = random.rarely(4);
        let mut clients: Vec<Client> = Vec::new();
        for key in 1..=count {
            let breaks = gone && random.is();
            clients.push(client(random, tokenizer, key, room, breaks));
        }
        let mut steps: Vec<Vec<u32>> = Vec::new();
        let mut open = 0;
        // Each one has its own order. A request has to be whole and read before its first news.
        loop {
            let there: Vec<usize> = (0..open).filter(|at| !clients[*at].later.is_empty()).collect();
            if there.is_empty() && open == clients.len() {
                break;
            }
            if open < clients.len() && (there.is_empty() || random.rarely(4)) {
                steps.push(vec![0, random.below(300) as u32]);
                open += 1;
                continue;
            }
            let later = &mut clients[random.pick(&there)].later;
            let step = later.pop().unwrap();
            let is_whole = step[0] == 1 && later.last().map_or(true, |next| next[0] == 5);
            steps.push(step);
            if is_whole {
                // Another request can be read first, and anything can happen before it is read.
                if random.is() {
                    steps.push(vec![13, 0]);
                    if random.is() {
                        steps.push(vec![3, random.below(2000) as u32]);
                    }
                    (0..random.below(count as u64 + 2)).for_each(|_| steps.push(vec![14, 0, random.below(8) as u32]));
                }
                (0..count).for_each(|_| steps.push(vec![4, 0]));
            }
            match random.below(6) {
                0 => steps.push(vec![3, random.below(2000) as u32]),
                1 | 2 => {
                    let size = random.pick(&[1, 40, 100_000]);
                    steps.push(vec![2, 0, 1 + random.below(count as u64) as u32, size]);
                }
                _ => {}
            }
        }
        if gone {
            steps.push(vec![9, 0]);
        }
        // Those that leave do so somewhere after they came.
        for key in 1..=count {
            if clients[key as usize - 1].leaves {
                let mut comes = (0..steps.len()).filter(|at| steps[*at][0] == 0);
                let came = comes.nth(key as usize - 1).unwrap();
                let at = came + 1 + random.below((steps.len() - came) as u64) as usize;
                steps.insert(at, vec![6, 0, key]);
            }
        }
        for key in 1..=count {
            (0..2).for_each(|_| steps.push(vec![2, 0, key, 1 << 30]));
        }
        put(input, room as u32);
        put(input, 256);
        put(input, 0);
        put(input, 512);
        put(input, 256);
        put(input, steps.len() as u32);
        steps.iter().for_each(|step| play(step, input));
        clients
    }

    fn next(rest: &mut &[u8]) -> u32 {
        let (word, more) = rest.split_at(4);
        *rest = more;
        u32::from_le_bytes(word.try_into().unwrap())
    }

    // Whether that is all right, though the original gives something else. `job_diff.rs` and `intake_diff.rs` say why:
    // an error after a broken call, and a request for the probabilities of the prompt's tokens.
    fn is_known(client: &Client, got: &[u8]) -> bool {
        let (ours, theirs) = (String::from_utf8_lossy(got), String::from_utf8_lossy(&client.expected));
        if is_wrong_form(&ours, &theirs) {
            return true;
        }
        // One that leaves may only have the start of ours, which says nothing about the form yet.
        let head = "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: ";
        if client.leaves && theirs.contains("\"param\":\"response_format\"") && theirs.starts_with(head) && ours.starts_with(head) {
            return true;
        }
        if theirs.starts_with("HTTP/1.1 400") {
            let body = r#"{"error":{"type":"not_implemented","message":"loaded engine does not support prompt logprobs"}}"#;
            let unscored = http_json_error("501 Not Implemented", body);
            return unscored == ours || client.leaves && unscored.starts_with(&*ours);
        }
        let Some((before, error)) = ours.rsplit_once("event: error\n") else { return false };
        let Some((before, stop)) = before.rsplit_once("event: content_block_stop\n") else { return false };
        let same = format!("{before}event: error\n{error}");
        !stop.contains("event: ") && timeless(same.as_bytes()) == timeless(&client.expected)
    }

    // What is wrong with what a client got, or nothing.
    fn wrong(client: &Client, rest: &mut &[u8]) -> Option<String> {
        let (closed, cancelled) = (next(rest), next(rest));
        let size = next(rest) as usize;
        let (got, more) = rest.split_at(size);
        *rest = more;
        let mut asked = None;
        if next(rest) == 1 {
            let count = next(rest);
            let prompt: Vec<i32> = (0..count).map(|_| next(rest) as i32).collect();
            asked = Some((prompt, [(); 9].map(|_| next(rest))));
        }
        if closed != 1 {
            return Some(format!("closed {closed} times, got {}", String::from_utf8_lossy(got)));
        }
        if client.leaves {
            let (ours, theirs) = (timeless(got), timeless(&client.expected));
            // A time may be cut in the middle.
            let ours = &ours[..ours.len() - ours.iter().rev().take_while(|byte| byte.is_ascii_digit()).count()];
            return (!theirs.starts_with(ours) && !is_known(client, got) || cancelled > 1)
                .then(|| format!("left, cancelled {cancelled}, got {}", String::from_utf8_lossy(got)));
        }
        let is_same = timeless(got) == timeless(&client.expected) || is_known(client, got);
        if !is_same || cancelled != client.is_early as u32 {
            return Some(format!("cancelled {cancelled}, got {}", String::from_utf8_lossy(got)));
        }
        let Some((params, prompt, opts)) = &client.asked else {
            return asked.map(|asked| format!("asked for {asked:?}"));
        };
        let is_probe = client.request.starts_with("GET /health_generate");
        let [temperature, top_p, top_k, min_p] = crate::requests::taken(params, opts);
        let expected = [
            params.max_tokens as u32,
            (opts.ignore_eos == 0) as u32,
            if client.has_seed || is_probe { params.seed as u32 } else { 5 },
            temperature,
            top_p,
            top_k,
            min_p,
            client.held[0],
            client.held[1],
        ];
        (asked != Some((prompt.clone(), expected))).then(|| format!("{asked:?} is not {prompt:?}, {expected:?}"))
    }

    #[test]
    fn compares() {
        let _on = json_schema::TestJsonSchemaGuard::set(true);
        let number = |name: &str| std::env::var(name).unwrap().parse::<u64>().unwrap();
        let (count, mut random) = (number("COUNT"), Random(number("SEED")));
        let program = std::env::var("PROGRAM").unwrap();
        let tokenizer = tokenizer1214::BpeTokenizer1214::builtin_fallback();
        let (mut done, mut bytes, mut differ, mut streams, mut engine, mut left) = (0, 0, 0, 0, 0, 0);
        let mut broken = 0;
        while done < count {
            let mut input = Vec::new();
            let games: Vec<Vec<Client>> = (0..100).map(|_| game(&mut random, &tokenizer, &mut input)).collect();
            let mut child = Command::new(&program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
            let mut stdin = child.stdin.take().unwrap();
            let writer = std::thread::spawn(move || stdin.write_all(&input).unwrap());
            let output = child.wait_with_output().unwrap();
            writer.join().unwrap();
            assert!(output.status.success(), "the program ended with {}", output.status);
            let mut rest = &output.stdout[..];
            for clients in &games {
                assert_eq!(next(&mut rest) as usize, clients.len());
                for client in clients {
                    done += 1;
                    bytes += client.expected.len();
                    let text = String::from_utf8_lossy(&client.expected);
                    streams += text.contains("text/event-stream") as u64;
                    engine += client.asked.is_some() as u64;
                    left += client.leaves as u64;
                    broken += (client.breaks && client.asked.is_some()) as u64;
                    if let Some(why) = wrong(client, &mut rest) {
                        differ += 1;
                        if differ <= 8 {
                            println!("{}\n{}\nours: {why}\ntheirs:\n{text}\n", client.request, client.said);
                        }
                    }
                }
            }
            assert!(rest.is_empty());
        }
        println!("{done} clients, {engine} with a request for the engine, {streams} streams, {left} left early");
        println!("{broken} were waiting when the engine was gone");
        println!("{bytes} bytes: {differ} differ");
        assert_eq!(differ, 0);
    }
}
