
// Compares `desk` and `talks` with the server that they replace, by way of the program `desk_run`: whole conversations
// over `/v1/responses`. This file goes to the end of the original's responses.rs, and requests.rs to that of its
// main.rs. DS41 is a checkout of ds41-fast at the commit in upstreams.json. In an empty folder:
//   cp $DS41/front/src/* .
//   cat $RATTLE/tests/requests.rs >> main.rs
//   cat $RATTLE/tests/talks_diff.rs >> responses.rs
//   rustc --edition 2021 --test -O main.rs -o diff
//   COUNT=20000 SEED=1 PROGRAM=./desk_run ./diff compares --nocapture
//
// In a game some clients want responses, go on from earlier ones, and fetch, delete or cancel them. Their requests come
// in pieces, and all at once. Each has to get the bytes that the original gives if it hears the same requests one after
// the other, and the engine has to be asked for the same tokens. Only the names and the times differ: each new name
// gets a number. In some games only a few responses are kept, and then one request comes after the other.
#[cfg(test)]
mod compares {
    use super::*;
    use crate::requests::{is_wrong_form, Random};
    use crate::response_store::StoreLimits;
    use crate::scripts::{answer, end_of, Script};
    use crate::talks::body;
    use crate::{StepBatch, StepResult};
    use std::collections::{BTreeMap, HashMap};
    use std::process::{Command, Stdio};

    fn put(out: &mut Vec<u8>, number: u32) {
        out.extend(number.to_le_bytes());
    }

    // The different texts after a marker, up to the next quote.
    fn names(text: &str, marker: &str, start: &str) -> Vec<String> {
        let mut all: Vec<String> = Vec::new();
        for (at, _) in text.match_indices(marker) {
            let name = format!("{start}{}", text[at + marker.len()..].split('"').next().unwrap());
            if all.last() != Some(&name) {
                all.push(name);
            }
        }
        all
    }
    fn response_of(text: &str) -> Option<String> {
        names(text, "\"id\":\"resp_", "resp_").into_iter().next()
    }

    // Stands for a name, and is as long. The program puts in the name that ours has given.
    fn stand_in(kind: u32, key: usize, nth: usize, name: &str) -> String {
        let start = format!("@@@@{kind}{key:04}{nth:03}");
        assert!(start.len() <= name.len());
        format!("{start}{}", "@".repeat(name.len() - start.len()))
    }

    // Each name with 32 digits gets a number: the first one 0. Times go.
    #[derive(Default)]
    struct Names(HashMap<String, usize>);
    impl Names {
        fn plain(&mut self, text: &[u8]) -> String {
            let text = String::from_utf8_lossy(text);
            let is_hex = |c: u8| c.is_ascii_digit() || (b'a'..=b'f').contains(&c);
            let (bytes, mut out, mut at) = (text.as_bytes(), Vec::new(), 0);
            while at < bytes.len() {
                let run = bytes[at..].iter().take(32).take_while(|c| is_hex(**c)).count();
                if run == 32 {
                    let next = self.0.len();
                    let number = *self.0.entry(text[at..at + 32].to_string()).or_insert(next);
                    out.extend(format!("<{number}>").bytes());
                    at += 32;
                    continue;
                }
                let times = ["\"created_at\":", "\"completed_at\":"];
                if let Some(word) = times.iter().find(|word| bytes[at..].starts_with(word.as_bytes())) {
                    out.extend(word.bytes());
                    at += word.len();
                    while bytes.get(at).is_some_and(|c| c.is_ascii_digit()) {
                        at += 1;
                    }
                    continue;
                }
                out.push(bytes[at]);
                at += 1;
            }
            String::from_utf8_lossy(&out).to_string()
        }
    }

    // A client, and what still happens to it, the next one last.
    struct Client {
        said: String,
        expected: Vec<u8>,
        asked: Option<(ffi::Ds41ReqParams, Vec<i32>, ffi::Ds41SubmitOpts)>,
        held: [u32; 2],
        has_seed: bool,
        // The clients whose names it has.
        earlier: Vec<usize>,
        later: Vec<Vec<u32>>,
        // How many of these steps are the engine's.
        news: usize,
        leaves: bool,
        // The client takes all that is there before it leaves.
        takes_all: bool,
        // The model has written a call that can't be right, whatever comes after it.
        broken: bool,
        // How much the original had sent before the engine's last step.
        before: usize,
    }

    // Notes where the last thing that was written begins.
    #[derive(Default)]
    struct Noting {
        out: Vec<u8>,
        last: usize,
    }
    impl Write for Noting {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.last = self.out.len();
            self.out.extend(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    // Whether the original finds a broken call, even if the model goes on and closes all that is open.
    fn is_broken(body: &str, tokenizer: &BpeTokenizer1214, store: &ResponseStore, room: usize, steps: &Steps) -> bool {
        const CLOSINGS: [&str; 4] = [
            "",
            "</｜DSML｜ calls>",
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        ];
        CLOSINGS.iter().all(|closing| {
            let root = parse_json(body).ok();
            root.and_then(|root| prepare(root, store, tokenizer, false, false, room, &|| false).ok()).is_some_and(|prepared| {
                let mut tokens: Vec<i32> = steps.iter().flat_map(|(step, _)| step.clone()).collect();
                tokens.retain(|token| *token != 1);
                crate::scripts::add(&mut tokens, closing);
                tokens.push(1);
                fails(prepared, tokenizer, tokens)
            })
        })
    }

    fn fails(prepared: Prepared, tokenizer: &BpeTokenizer1214, tokens: Vec<i32>) -> bool {
        let Prepared { request, params, prompt, .. } = prepared;
        let engine = Script::new(results(&vec![(tokens, 1)]), 0);
        let mut stream = engine.submit_request_ex(&params, prompt, ffi::Ds41SubmitOpts::default()).ok().unwrap();
        let has_tools = crate::request_has_tools_enabled(&request.chat);
        let (mut out, mut usage) = (Output::new(&request).unwrap(), Usage::default());
        let mut send = |_: Option<&str>| Ok(());
        let end = generate(&mut stream, tokenizer, &params, has_tools, &mut out, &mut usage, &|| false, &mut send);
        matches!(end, Ok(Status::Failed(_, _)))
    }

    // The steps in which the engine makes an answer, each with the code of its end or 0.
    type Steps = Vec<(Vec<i32>, u8)>;
    fn steps_of(random: &mut Random) -> Steps {
        let thinks = !random.rarely(4);
        let tokens = answer(random, thinks);
        let last = random.pick(&[1u8, 1, 1, 1, 1, 1, 2, 3, 4, 5]);
        let mut steps: Steps = Vec::new();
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

    // The original says these numbers as the nearest `f32`, and ours as the client has written them.
    fn with_short_numbers(mut body: String) -> String {
        for name in ["\"temperature\":", "\"top_p\":"] {
            let mut from = 0;
            while let Some(at) = body[from..].find(name) {
                from += at + name.len();
                let size = body[from..].find([',', '}']).unwrap_or(0);
                let number = body[from..from + size].parse::<f32>().ok();
                if let Some(number) = number.filter(|number| number.is_finite()) {
                    // This makes 0 of -0.
                    body.replace_range(from..from + size, &(number + 0.0).to_string());
                }
            }
        }
        body
    }

    // A request, and the clients whose names it has.
    fn request(r: &mut Random, clients: &[Client]) -> (String, Vec<usize>) {
        const HOST: &str = "HTTP/1.1\r\nHost: localhost\r\n";
        let stay = clients.iter().enumerate().filter(|(_, client)| !client.leaves);
        let texts: Vec<(usize, String)> =
            stay.map(|(at, client)| (at + 1, String::from_utf8_lossy(&client.expected).to_string())).collect();
        let named: Vec<&(usize, String)> = texts.iter().filter(|(_, text)| response_of(text).is_some()).collect();
        // Mostly the last one.
        let one = match named.last() {
            Some(last) if !r.rarely(3) => Some(*last),
            Some(_) => Some(r.pick(&named)),
            None => None,
        };
        let one = one.filter(|_| !r.rarely(20));
        let name = one.map(|(key, text)| stand_in(0, *key, 0, &response_of(text).unwrap()));
        let earlier: Vec<usize> = one.iter().map(|(key, _)| *key).collect();
        if !clients.is_empty() && r.rarely(3) {
            let name = name.unwrap_or(r.pick(&["resp_0", "x", "%20", "", "resp_\u{e9}"]).into());
            let (method, more) = r.pick(&[
                ("GET", ""), ("GET", ""), ("GET", ""), ("DELETE", ""), ("DELETE", ""), ("POST", "/cancel"), ("HEAD", ""),
                ("GET", "?stream=true"), ("POST", ""), ("GET", "/input_items"), ("PUT", ""), ("DELETE", "?x"),
                ("POST", "/cancel?a=b"), ("GET", "/"),
            ]);
            return (format!("{method} /v1/responses/{name}{more} {HOST}\r\n"), earlier);
        }
        let mut calls: Vec<String> = Vec::new();
        for (key, text) in one.iter() {
            let all = names(text, "\"call_id\":\"", "");
            calls.extend(all.iter().enumerate().map(|(nth, name)| stand_in(1, *key, nth, name)));
        }
        let known: Vec<String> = name.iter().chain(&calls).cloned().collect();
        let mut body = body(r, &mut calls, name.as_deref());
        for _ in 0..r.pick(&[0, 8]) {
            // Half of them are mostly right.
            if parse_json(&body).is_ok_and(|root| parse_request(root, true).is_ok()) {
                break;
            }
            body = crate::talks::body(r, &mut calls, name.as_deref());
        }
        if known.iter().fold(body.clone(), |rest, name| rest.replace(name, "")).contains('@') {
            // The body is broken in the middle of a name.
            body = body.replace('@', "x");
        }
        body = with_short_numbers(body);
        if let Some(rest) = body.strip_prefix("{\"") {
            if r.is() {
                body = format!("{{\"stream\":true,\"{rest}");
            }
        }
        (format!("POST /v1/responses {HOST}Content-Length: {}\r\n\r\n{body}", body.len()), earlier)
    }

    // Ours has each name once in an object, with its last value. The original looks at all.
    fn once(value: JsonVal) -> JsonVal {
        match value {
            JsonVal::Arr(items) => JsonVal::Arr(items.into_iter().map(once).collect()),
            JsonVal::Obj(entries) => {
                let mut out: Vec<(String, JsonVal)> = Vec::new();
                for (name, value) in entries {
                    match out.iter_mut().find(|(other, _)| *other == name) {
                        Some((_, old)) => *old = once(value),
                        None => out.push((name, once(value))),
                    }
                }
                JsonVal::Obj(out)
            }
            other => other,
        }
    }
    fn repeats(value: &JsonVal) -> bool {
        match value {
            JsonVal::Arr(items) => items.iter().any(repeats),
            JsonVal::Obj(entries) => entries.iter().enumerate().any(|(at, (name, value))| {
                entries[..at].iter().any(|(other, _)| other == name) || repeats(value)
            }),
            _ => false,
        }
    }
    fn named_once(req: String) -> String {
        let (head, body) = req.split_once("\r\n\r\n").unwrap();
        let Ok(root) = parse_json(body) else {
            return req;
        };
        if !repeats(&root) {
            return req;
        }
        let body = once(root).to_json_string();
        let first = head.split("Content-Length").next().unwrap();
        format!("{first}Content-Length: {}\r\n\r\n{body}", body.len())
    }

    // The request with the names that the original has given.
    fn with_names(req: &str, clients: &[Client]) -> String {
        let mut out = String::new();
        let mut rest = req;
        while let Some(at) = rest.find("@@@@") {
            out.push_str(&rest[..at]);
            let number = |from: usize, to: usize| rest[at + from..at + to].parse::<usize>().unwrap();
            let (kind, key, nth) = (number(4, 5), number(5, 9), number(9, 12));
            let text = String::from_utf8_lossy(&clients[key - 1].expected).to_string();
            let name = if kind == 0 {
                response_of(&text).unwrap()
            } else {
                names(&text, "\"call_id\":\"", "")[nth].clone()
            };
            out.push_str(&name);
            rest = &rest[at + name.len()..];
        }
        out.push_str(rest);
        out
    }

    fn client(
        r: &mut Random,
        tokenizer: &BpeTokenizer1214,
        store: &ResponseStore,
        clients: &[Client],
        room: usize,
        many: bool,
    ) -> Client {
        let key = clients.len() as u32 + 1;
        let (req, earlier) = request(r, clients);
        let steps = steps_of(r);
        let cached = r.below(9) as u32;
        let refused = r.rarely(15);
        let mut engine = Script::new(results(&steps), cached);
        engine.most = room;
        if refused {
            engine.refuses = Some(ffi::DS41_ERR_ADMISSION);
        }
        // The original counts steps, and not the time alone.
        crate::TEST_MAX_STEPS_OVERRIDE.with(|cell| cell.set(Some(1 << 20)));
        let mut expected = Noting::default();
        let theirs = named_once(with_names(&req, clients));
        // Another answer may take the place of the one that it goes on from.
        let broken = is_broken(theirs.split_once("\r\n\r\n").unwrap().1, tokenizer, store, room, &steps);
        let other = serve(&engine, tokenizer, store, false, theirs.clone(), &mut expected, &|| false);
        assert!(other.is_none());
        let Noting { out: expected, last: before } = expected;
        let (asked, held) = (engine.asked.lock().unwrap().take(), engine.holds());
        let leaves = asked.is_some() && !refused && many && r.rarely(12);
        let takes_all = leaves && r.is();
        if leaves {
            // Nothing is stored for one that leaves before the end. So nothing else may go for it either.
            response_of(&String::from_utf8_lossy(&expected)).map(|id| store.delete(&id));
        }

        // What happens, the last thing first.
        let mut later = Vec::new();
        if asked.is_some() && !refused {
            for (at, (step, code)) in steps.iter().enumerate().rev() {
                let end = if *code > 3 { *code as u32 + 1 } else { *code as u32 };
                let cached = if at == 0 { cached } else { r.below(9) as u32 };
                let mut news = vec![5, 0, 1, key, end, cached, step.len() as u32];
                news.extend(step.iter().map(|token| *token as u32));
                later.push(news);
                if leaves && at + 1 == steps.len() {
                    later.push(vec![6, 0, key]);
                    if takes_all {
                        later.push(vec![2, 0, key, 1 << 30]);
                    }
                }
            }
        }
        let news = later.len();
        let mut left = req.len();
        let mut pieces = Vec::new();
        while left > 0 {
            let most = r.pick(&[3, 90, 5000]);
            let size = (1 + r.below(most) as usize).min(left);
            pieces.push(vec![11, 0, key, size as u32]);
            left -= size;
        }
        later.extend(pieces);
        let mut whole = vec![12, 0, key, req.len() as u32];
        whole.extend(req.bytes().map(u32::from));
        later.push(whole);
        if refused {
            later.push(vec![7, 0, key]);
        }
        let has_seed = parse_json(theirs.split_once("\r\n\r\n").unwrap().1)
            .is_ok_and(|root| root.get("seed").is_some_and(|value| !matches!(value, JsonVal::Null)));
        let said = format!("{req}\nas {theirs}\nsteps {steps:?}\nrefused {refused}, cached {cached}, leaves {leaves}");
        Client { said, expected, asked, held, has_seed, earlier, later, news, leaves, takes_all, broken, before }
    }

    fn play(step: &[u32], input: &mut Vec<u8>) {
        if step[0] == 12 {
            step[..4].iter().for_each(|number| put(input, *number));
            input.extend(step[4..].iter().map(|byte| *byte as u8));
        } else {
            step.iter().for_each(|number| put(input, *number));
        }
    }

    fn game(r: &mut Random, tokenizer: &BpeTokenizer1214, input: &mut Vec<u8>) -> (usize, Vec<Client>) {
        let room = r.pick(&[300usize, 9000, 1 << 20, 1 << 20]);
        let (kept, alone) = if r.is() { (512, r.rarely(3)) } else { (r.pick(&[0, 1, 2, 3, 5]), true) };
        let store = ResponseStore::new(StoreLimits { max_responses: kept, max_bytes: 1 << 30, ttl: None });
        let mut clients: Vec<Client> = Vec::new();
        for _ in 0..1 + r.below(14) {
            let client = client(r, tokenizer, &store, &clients, room, kept == 512);
            clients.push(client);
        }
        let mut steps: Vec<Vec<u32>> = Vec::new();
        // `read` requests are read, in their order. The others wait with their last piece.
        let (mut open, mut read) = (0, 0);
        loop {
            let is_over = |at: usize| at < open && clients[at].later.is_empty();
            let may = |at: usize| {
                let client = &clients[at];
                let is_last = client.later.len() == client.news + 1;
                let ready = client.earlier.iter().all(|key| is_over(key - 1)) && (!alone || (0..at).all(is_over));
                !client.later.is_empty() && (at < read || ready) && (!is_last || at == read)
            };
            let there: Vec<usize> = (0..open).filter(|at| may(*at)).collect();
            if open < clients.len() && (there.is_empty() || r.rarely(4)) {
                steps.push(vec![0, r.below(300) as u32]);
                open += 1;
                continue;
            }
            if there.is_empty() {
                assert!(clients.iter().all(|client| client.later.is_empty()));
                break;
            }
            let at = r.pick(&there);
            let step = clients[at].later.pop().unwrap();
            if step[0] == 12 {
                // It needs the names that the others have got.
                clients[at].earlier.iter().for_each(|key| steps.push(vec![2, 0, *key as u32, 1 << 30]));
            }
            steps.push(step);
            if at == read && clients[at].later.len() == clients[at].news {
                steps.push(vec![4, 0]);
                steps.push(vec![4, 0]);
                read += 1;
            }
            match r.below(6) {
                0 => steps.push(vec![3, r.below(2000) as u32]),
                1 | 2 => {
                    let size = r.pick(&[1, 40, 100_000]);
                    steps.push(vec![2, 0, 1 + r.below(clients.len() as u64) as u32, size]);
                }
                _ => {}
            }
        }
        for key in 1..=clients.len() as u32 {
            (0..2).for_each(|_| steps.push(vec![2, 0, key, 1 << 30]));
        }
        put(input, room as u32);
        put(input, 256);
        put(input, 0);
        put(input, kept as u32);
        put(input, 1024);
        put(input, steps.len() as u32);
        steps.iter().for_each(|step| play(step, input));
        (kept, clients)
    }

    fn next(rest: &mut &[u8]) -> u32 {
        let (word, more) = rest.split_at(4);
        *rest = more;
        u32::from_le_bytes(word.try_into().unwrap())
    }

    const FAILED: &str = concat!(
        "\"status\":\"failed\",\"error\":{\"code\":\"server_error\",",
        "\"message\":\"The model produced a malformed tool call\"}",
    );

    // `calls` knows sooner that a call is broken, as `respond_diff.rs` says. Then ours has failed where the original
    // goes on. That is only right if the call is broken for the original too, once it has seen the marker after it. All
    // events before are the same. After them ours only closes what is open, and says that it has failed. Of a client
    // that leaves only the start is there.
    fn fails_sooner(client: &Client, ours: &str, theirs: &str) -> bool {
        if !client.broken || ours == theirs {
            return false;
        }
        if !ours.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream") {
            let said = ours.find("\"status\":").map_or("", |at| &ours[at..]);
            let is_start = client.leaves && FAILED.starts_with(said);
            return ours.starts_with("HTTP/1.1 200 OK") && (said.starts_with(FAILED) || is_start);
        }
        let mut events: Vec<&str> = ours.split("\n\n").collect();
        // What comes after the last whole event.
        let part = events.pop().unwrap();
        let same = events.iter().zip(theirs.split("\n\n")).take_while(|(one, other)| **one == *other).count();
        let mut more = &events[same..];
        let fails = |last: &&str| last.starts_with("event: response.failed\n") && last.contains(FAILED);
        let is_over = more.last().is_some_and(fails);
        if is_over {
            more = &more[..more.len() - 1];
        }
        let is_start = part.starts_with("event: response.") || "event: response.".starts_with(part);
        let closes = |event: &&str| event.split('\n').next().unwrap().ends_with(".done");
        more.iter().all(closes) && if is_over { part.is_empty() } else { client.leaves && is_start }
    }

    struct Got {
        closed: u32,
        cancelled: u32,
        text: Vec<u8>,
        asked: Option<(Vec<i32>, [u32; 9])>,
    }

    fn got(rest: &mut &[u8]) -> Got {
        let (closed, cancelled) = (next(rest), next(rest));
        let size = next(rest) as usize;
        let (text, more) = rest.split_at(size);
        *rest = more;
        let asked = (next(rest) == 1).then(|| {
            let count = next(rest);
            let prompt: Vec<i32> = (0..count).map(|_| next(rest) as i32).collect();
            (prompt, [(); 9].map(|_| next(rest)))
        });
        Got { closed, cancelled, text: text.to_vec(), asked }
    }

    // Both from a little before the first difference.
    fn from_there(ours: &str, theirs: &str) -> (String, String) {
        let same = ours.chars().zip(theirs.chars()).take_while(|(one, other)| one == other).count();
        let part = |text: &str| text.chars().skip(same.saturating_sub(200)).take(600).collect();
        (part(ours), part(theirs))
    }

    // What is wrong with what a client got, or nothing.
    fn wrong(client: &Client, got: &Got, ours: &str, theirs: &str) -> Option<String> {
        if got.closed != 1 {
            return Some(format!("closed {} times", got.closed));
        }
        if client.leaves {
            // A time or a name may be cut in the middle.
            let cut = ours.len() - ours.bytes().rev().take_while(|c| c.is_ascii_hexdigit()).count();
            let same = if client.takes_all {
                // It has all that there was. An answer may also be whole before the last step.
                ours == theirs || ours == Names::default().plain(&client.expected[..client.before])
            } else {
                theirs.starts_with(&ours[..cut])
            };
            if !same && !fails_sooner(client, ours, theirs) {
                return Some("left".into());
            }
            if got.cancelled != 1 {
                return Some(format!("left, and cancelled {} times", got.cancelled));
            }
        } else if ours != theirs && !fails_sooner(client, ours, theirs) && !is_wrong_form(ours, theirs) {
            return Some("other bytes".into());
        } else if got.cancelled > 1 {
            return Some(format!("cancelled {} times", got.cancelled));
        }
        let Some((params, prompt, opts)) = &client.asked else {
            return got.asked.as_ref().map(|asked| format!("asked for {asked:?}"));
        };
        let [temperature, top_p, top_k, min_p] = crate::requests::taken(params, opts);
        let expected = [
            params.max_tokens as u32,
            (opts.ignore_eos == 0) as u32,
            if client.has_seed { params.seed as u32 } else { 5 },
            temperature,
            top_p,
            top_k,
            min_p,
            client.held[0],
            client.held[1],
        ];
        let is_same = got.asked == Some((prompt.clone(), expected));
        (!is_same).then(|| format!("{:?} is not {prompt:?}, {expected:?}", got.asked))
    }

    #[test]
    fn compares() {
        let _on = json_schema::TestJsonSchemaGuard::set(true);
        let number = |name: &str| std::env::var(name).unwrap().parse::<u64>().unwrap();
        let (count, mut random) = (number("COUNT"), Random(number("SEED")));
        let program = std::env::var("PROGRAM").unwrap();
        let tokenizer = BpeTokenizer1214::builtin_fallback();
        let (mut done, mut bytes, mut differ, mut kinds) = (0, 0, 0, BTreeMap::new());
        let mut shown: Vec<String> = Vec::new();
        while done < count {
            let mut input = Vec::new();
            let games: Vec<_> = (0..100).map(|_| game(&mut random, &tokenizer, &mut input)).collect();
            let mut child = Command::new(&program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
            let mut stdin = child.stdin.take().unwrap();
            let writer = std::thread::spawn(move || stdin.write_all(&input).unwrap());
            let output = child.wait_with_output().unwrap();
            writer.join().unwrap();
            assert!(output.status.success(), "the program ended with {}", output.status);
            let mut rest = &output.stdout[..];
            for (kept, clients) in &games {
                assert_eq!(next(&mut rest) as usize, clients.len());
                let (mut our_names, mut their_names) = (Names::default(), Names::default());
                // Ours has failed where the original has stored something. What goes on from there differs too.
                let mut apart = false;
                for (key, client) in clients.iter().enumerate() {
                    let got = got(&mut rest);
                    let (ours, theirs) = if client.leaves {
                        // Nobody else has its names, and ours may not have come to all of them.
                        (Names::default().plain(&got.text), Names::default().plain(&client.expected))
                    } else {
                        (our_names.plain(&got.text), their_names.plain(&client.expected))
                    };
                    done += 1;
                    bytes += client.expected.len();
                    let mut count = |name: &'static str, is: bool| *kinds.entry(name).or_insert(0) += u64::from(is);
                    count("streams", theirs.contains("text/event-stream"));
                    count("for the engine", client.asked.is_some());
                    count("goes on", client.said.contains("previous_response_id\":\"@") && client.asked.is_some());
                    count("without its parent", theirs.contains("Previous response with id"));
                    count("fetched", client.said.starts_with("GET") && theirs.starts_with("HTTP/1.1 200"));
                    count("deleted", theirs.contains("\"deleted\":true"));
                    count("not cancelled", theirs.contains("Only background responses"));
                    count("not found", theirs.contains("HTTP/1.1 404"));
                    count("left early", client.leaves);
                    count("took all and left", client.takes_all);
                    count("broken calls", client.broken);
                    count("skipped", apart);
                    if apart {
                        continue;
                    }
                    let sooner = fails_sooner(client, &ours, &theirs);
                    count("ours fails sooner", sooner && !client.leaves);
                    count("failed sooner and left", sooner && client.leaves && !theirs.starts_with(&ours));
                    apart |= sooner && !client.leaves;
                    if let Some(why) = wrong(client, &got, &ours, &theirs) {
                        differ += 1;
                        let (ours, theirs) = from_there(&ours, &theirs);
                        let mut said = format!("{kept} are kept\n");
                        for one in &clients[..key] {
                            let text = one.said.split("\nas ").nth(1).unwrap().replace("\r\n", " ");
                            let short: String = text.chars().take(400).collect();
                            let end = one.said.rsplit("\nrefused").next().unwrap();
                            let got: String = String::from_utf8_lossy(&one.expected).chars().take(300).collect();
                            said.push_str(&format!("{short}\n  refused{end}\n  {}\n", got.replace("\r\n", " ")));
                        }
                        shown.push(format!("{said}{}\n{why}\nours:\n{ours}\ntheirs:\n{theirs}\n", client.said));
                        // The three shortest ones are shown.
                        shown.sort_by_key(|said| said.len());
                        shown.truncate(3);
                        // What comes after it may only follow from it.
                        apart = true;
                    }
                }
            }
            assert!(rest.is_empty());
        }
        shown.iter().for_each(|said| println!("{said}"));
        println!("{done} clients with {bytes} bytes: {differ} differ. {kinds:?}");
        assert_eq!(differ, 0);
    }
}
