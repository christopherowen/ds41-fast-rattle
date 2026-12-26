
// Compares `respond` with the server that it replaces, by way of the program `respond_run`. This file goes to the end
// of the original's responses.rs, and requests.rs to that of its main.rs. DS41 is a checkout of ds41-fast at the commit
// in upstreams.json. In an empty folder:
//   cp $DS41/front/src/* .
//   cat $RATTLE/tests/requests.rs >> main.rs
//   cat $RATTLE/tests/respond_diff.rs >> responses.rs
//   rustc --edition 2021 --test -O main.rs -o diff
//   COUNT=20000 SEED=1 PROGRAM=./respond_run ./diff compares --nocapture
//
// Both answer the same requests with the same tokens in the same steps, whole and as streams. They have to write the
// same bytes, and to store the same. The names and times of the original go into the program. The time when an answer
// was finished is another one, and it is taken out.
#[cfg(test)]
mod compares {
    use super::*;
    use crate::requests::Random;
    use crate::response_store::StoreLimits;
    use crate::scripts::{add, answer, end_of, words, Script};
    use crate::{StepBatch, StepResult};
    use std::collections::BTreeMap;
    use std::process::{Command, Stdio};

    fn put(input: &mut Vec<u8>, number: usize) {
        input.extend((number as u32).to_le_bytes());
    }
    fn put_text(input: &mut Vec<u8>, text: &str) {
        put(input, text.len());
        input.extend(text.as_bytes());
    }

    // The answer of a model that also calls custom tools.
    fn reply(r: &mut Random, thinks: bool) -> Vec<i32> {
        if r.rarely(3) {
            return answer(r, thinks);
        }
        let mut tokens = Vec::new();
        if thinks {
            add(&mut tokens, &words(r, 6));
            add(&mut tokens, "</think>");
        }
        add(&mut tokens, &words(r, 5));
        for _ in 0..r.below(3) {
            add(&mut tokens, "\n\n<｜DSML｜ calls>\n");
            for _ in 0..1 + r.below(3) {
                let name = r.pick(&["go", "patch", "patch", "é", "read_file"]);
                add(&mut tokens, &format!("<｜DSML｜ invoke name=\"{name}\">\n"));
                let (param, is_text) = if r.rarely(8) { ("other", r.is()) } else { ("input", !r.rarely(8)) };
                if !r.rarely(9) {
                    let start = format!("<｜DSML｜ parameter name=\"{param}\" string=\"{is_text}\">");
                    add(&mut tokens, &format!("{start}{}</｜DSML｜ parameter>\n", words(r, 9)));
                }
                add(&mut tokens, "</｜DSML｜ invoke>\n");
            }
            add(&mut tokens, "</｜DSML｜ calls>");
            add(&mut tokens, &words(r, 4));
        }
        tokens
    }

    fn body(r: &mut Random, streams: bool, stores: bool) -> String {
        const ALL: [(&str, &[&str]); 9] = [
            ("instructions", &["\"Be kind.\"", "\"\"", "null", "\"a\\n\\r\\\"b\""]),
            ("max_output_tokens", &["1", "50", "9223372036854775807", "3000"]),
            ("temperature", &["0", "1", "0.7", "0.25", "null"]),
            ("top_p", &["1", "0.9", "0.5", "null"]),
            ("metadata", &["{}", "{\"a\":\"b\"}", "{\"é\":\"\\u0000\\n語\",\"x\":\"\"}"]),
            ("include", &["[\"reasoning.encrypted_content\"]"]),
            ("user", &["\"u\"", "7"]),
            ("text", &["{\"format\":{\"type\":\"text\"}}"]),
            ("tool_choice", &["\"none\"", "\"required\"", "\"auto\""]),
        ];
        let mut fields = BTreeMap::new();
        let input = r.pick(&[
            "\"hi\"",
            "[]",
            "[{\"role\":\"user\",\"content\":\"hi\"}]",
            "[{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"é \\n\"}]},\
              {\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"go\",\"arguments\":\"{\\\"a\\\":1.50}\"},\
              {\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":\"done\"}]",
        ]);
        fields.insert("input", input.to_string());
        for _ in 0..r.below(5) {
            let (name, values) = r.pick(&ALL);
            fields.insert(name, r.pick(values).to_string());
        }
        // Without thinking, or with it.
        if r.is() {
            let efforts = ["{\"effort\":\"none\"}", "{\"effort\":40}", "{\"effort\":\"high\"}"];
            fields.insert("reasoning", r.pick(&efforts).into());
        }
        if streams || r.is() {
            fields.insert("stream", streams.to_string());
        }
        if !stores || r.is() {
            fields.insert("store", stores.to_string());
        }
        if r.rarely(3) {
            fields.insert("parallel_tool_calls", r.is().to_string());
        }
        if !r.rarely(4) {
            let mut tools = Vec::new();
            for name in ["go", "patch", "é"] {
                let custom = (name == "patch") != r.rarely(9);
                tools.push(match (custom, r.is()) {
                    (true, true) => format!("{{\"type\":\"custom\",\"name\":\"{name}\"}}"),
                    (true, false) => {
                        format!("{{\"name\":\"{name}\",\"type\":\"custom\",\"format\":{{\"type\":\"text\"}}}}")
                    }
                    (false, strict) => format!("{{\"type\":\"function\",\"name\":\"{name}\",\"strict\":{strict}}}"),
                });
            }
            fields.insert("tools", format!("[{}]", tools.join(",")));
        } else if fields.get("tool_choice").is_some_and(|choice| choice == "\"required\"") {
            fields.remove("tool_choice");
        }
        let fields: Vec<String> = fields.iter().map(|(name, value)| format!("\"{name}\":{value}")).collect();
        format!("{{{}}}", fields.join(","))
    }

    // Takes the time out when an answer was finished.
    fn timeless(answer: &[u8]) -> Vec<u8> {
        let name = b"\"completed_at\":";
        let (mut out, mut at) = (Vec::new(), 0);
        while at < answer.len() {
            if answer[at..].starts_with(name) {
                out.extend(name);
                at += name.len();
                while at < answer.len() && answer[at].is_ascii_digit() {
                    at += 1;
                }
            } else {
                out.push(answer[at]);
                at += 1;
            }
        }
        out
    }

    // What stands after the first of some words, for as long as its bytes are of this kind.
    fn after(answer: &str, words: &[&str], is: fn(char) -> bool) -> Option<String> {
        words.iter().find_map(|word| {
            let at = answer.find(word)? + word.len();
            Some(answer[at..].chars().take_while(|c| is(*c)).collect())
        })
    }

    struct Case {
        said: String,
        expected: Vec<u8>,
        // The name, the body and all items.
        stored: Option<(String, String, Vec<String>)>,
    }

    // None for a request that the original refuses before it asks the engine. `responses_diff.rs` has those.
    fn case(r: &mut Random, tokenizer: &BpeTokenizer1214, input: &mut Vec<u8>) -> Option<Case> {
        let (streams, stores, has_room) = (r.is(), !r.rarely(4), !r.rarely(8));
        let body = body(r, streams, stores);
        let thinks = !body.contains("\"none\"}") && !r.rarely(9);
        let tokens = reply(r, thinks);
        // 5 stands for an engine that is gone after the last step, 6 for one that takes no request, and 7 for a schema that
        // can't go on.
        let last = r.pick(&[1u8, 1, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7]);
        let (code, reserved) = end_of(if last == 7 { 5 } else { last });
        let mut steps: Vec<Vec<i32>> = Vec::new();
        let mut rest = &tokens[..];
        let most = r.pick(&[1, 3, 8, 40]);
        while !rest.is_empty() {
            let size = (1 + r.below(most) as usize).min(rest.len());
            steps.push(rest[..size].to_vec());
            rest = &rest[size..];
        }
        if last == 1 && !r.rarely(8) {
            match steps.last_mut() {
                Some(step) if r.is() => step.push(1),
                _ => steps.push(vec![1]),
            }
        }
        if steps.is_empty() {
            steps.push(vec![1]);
        }
        let late = r.rarely(10).then(|| 1 + r.below(steps.len() as u64) as usize);
        let count = steps.len();
        let results = steps.iter().enumerate().map(|(at, step)| {
            let records = step.iter().enumerate().map(|(place, token)| {
                let ends = at + 1 == count && place + 1 == step.len() && last != 5 && last != 6;
                ffi::Ds41StepToken {
                    request_id: 1,
                    token_id: *token,
                    is_finished: ends as u8,
                    finish_reason: if ends { code } else { 0 },
                    from_sam: 0,
                    reserved: if ends { reserved } else { 0 },
                }
            });
            Ok(StepBatch::from_slice(&records.collect::<Vec<_>>()))
        });
        let mut results: Vec<StepResult> = results.collect();
        if last == 5 {
            results.push(Err(ffi::DS41_ERR_INTERNAL));
        }
        let mut engine = Script::new(results, r.below(9) as u32);
        if last == 6 {
            engine.refuses = Some(if count % 2 == 0 { ffi::DS41_ERR_ADMISSION } else { ffi::DS41_ERR_OOM_FLOOR });
        }
        let store = ResponseStore::new(StoreLimits {
            max_responses: 10,
            max_bytes: if has_room { 1 << 30 } else { 1 },
            ttl: None,
        });
        // An engine never makes more tokens than it may, but this script does.
        crate::TEST_MAX_STEPS_OVERRIDE.with(|cell| cell.set(late.or(Some(1 << 20))));
        let mut expected = Vec::new();
        let root = parse_json(&body).unwrap();
        if let Err(said) = create(&engine, tokenizer, &store, root, &mut expected, &|| false) {
            expected.extend(said.as_bytes());
        }
        crate::TEST_MAX_STEPS_OVERRIDE.with(|cell| cell.set(None));
        let (params, prompt, _) = engine.asked.lock().unwrap().take()?;

        // The same for ours.
        let text = String::from_utf8_lossy(&expected);
        let is_hex: fn(char) -> bool = |c| c.is_ascii_hexdigit();
        let id = after(&text, &["\"id\":\"resp_"], is_hex).unwrap_or("0".repeat(32));
        let seed = after(&text, &["\"id\":\"rs_", "\"id\":\"msg_", "\"id\":\"fc_", "\"id\":\"ctc_"], is_hex)
            .unwrap_or("1".repeat(36));
        let created = after(&text, &["\"created_at\":"], |c| c.is_ascii_digit()).unwrap_or("7".into());
        put_text(input, &id);
        put_text(input, &seed[..32]);
        put(input, created.parse::<usize>().unwrap());
        put(input, has_room as usize);
        put(input, params.max_tokens as usize);
        put(input, usize::from(params.thinking_mode != 0));
        put(input, prompt.len());
        put_text(input, &body);
        put(input, engine.cached as usize);
        put(input, if last == 6 { 1 } else { count + (last == 5) as usize });
        for (at, step) in steps.iter().enumerate().take(if last == 6 { 0 } else { count }) {
            put(input, step.len());
            step.iter().for_each(|token| put(input, *token as usize));
            put(input, match (late.is_some_and(|late| late <= at), at + 1 == count, last) {
                (true, _, _) => 256,
                (_, true, 3) => 258,
                (_, true, 4) => 257,
                (_, true, 5) => 0,
                (_, true, 7) => 261,
                (_, true, code) => code as usize,
                _ => 0,
            });
        }
        if last == 5 || last == 6 {
            put(input, 0);
            put(input, if last == 6 { 260 + 2 * (count % 2) } else if late.is_some() { 256 } else { 259 });
        }
        let id = format!("resp_{id}");
        let stored = store.get(&id).map(|body| {
            let history = store.history(&id).unwrap();
            let items = history.items().iter().map(|item| item.to_json_string()).collect();
            (id, body.to_string(), items)
        });
        let said = format!("end {last}, late {late:?}, {count} steps, thinks {thinks}\n{body}\n{steps:?}");
        Some(Case { said, expected, stored })
    }

    const BROKEN: &str = "The model produced a malformed tool call";

    // `calls` knows sooner that a call is broken. Then ours has failed where the original goes on. All that ours has
    // told before is the same.
    fn fails_sooner(ours: &[u8], theirs: &[u8]) -> bool {
        let (ours, theirs) = (String::from_utf8_lossy(ours), String::from_utf8_lossy(theirs));
        if !ours.contains(BROKEN) {
            return false;
        }
        match ours.rsplit_once("event: response.failed\n") {
            Some((before, _)) => theirs.starts_with(before),
            None => ours.contains("\"status\":\"failed\""),
        }
    }

    // What the program writes.
    struct Reader<'a>(&'a [u8]);

    impl<'a> Reader<'a> {
        fn number(&mut self) -> usize {
            let (now, rest) = self.0.split_at(4);
            self.0 = rest;
            u32::from_le_bytes(now.try_into().unwrap()) as usize
        }
        fn frame(&mut self) -> &'a [u8] {
            let len = self.number();
            let (now, rest) = self.0.split_at(len);
            self.0 = rest;
            now
        }
        fn text(&mut self) -> String {
            String::from_utf8_lossy(self.frame()).to_string()
        }
        fn stored(&mut self) -> Option<(String, String, Vec<String>)> {
            if self.number() == 0 {
                return None;
            }
            let (id, body) = (self.text(), self.text());
            Some((id, body, (0..self.number()).map(|_| self.text()).collect()))
        }
    }

    #[test]
    fn compares() {
        let number = |name: &str| std::env::var(name).unwrap().parse::<u64>().unwrap();
        let (count, mut random) = (number("COUNT"), Random(number("SEED")));
        let program = std::env::var("PROGRAM").unwrap();
        let tokenizer = BpeTokenizer1214::builtin_fallback();
        let (mut done, mut bytes, mut differ, mut kinds) = (0, 0, 0, BTreeMap::new());
        let mut shown: Vec<String> = Vec::new();
        while done < count {
            let mut input = Vec::new();
            let now = 500.min(count - done);
            let mut cases = Vec::new();
            while cases.len() < now as usize {
                cases.extend(case(&mut random, &tokenizer, &mut input));
            }
            let mut child = Command::new(&program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
            let mut stdin = child.stdin.take().unwrap();
            let writer = std::thread::spawn(move || stdin.write_all(&input).unwrap());
            let output = child.wait_with_output().unwrap();
            writer.join().unwrap();
            assert!(output.status.success(), "the program ended with {}", output.status);
            let mut reader = Reader(&output.stdout[..]);
            for case in &cases {
                let (ours, _ended, stored) = (reader.frame(), reader.number(), reader.stored());
                done += 1;
                bytes += case.expected.len();
                let text = String::from_utf8_lossy(&case.expected);
                let mut count = |name: &'static str, is: bool| *kinds.entry(name).or_insert(0) += u64::from(is);
                count("streams", text.contains("text/event-stream"));
                for status in ["completed", "incomplete", "failed"] {
                    let is = text.rsplit_once("\"status\":\"").is_some();
                    let word = format!("\"completed_at\":null,\"status\":\"{status}\"");
                    let other = format!(",\"status\":\"{status}\",\"error\"");
                    count(status, is && (text.contains(&word) || text.contains(&other)));
                }
                count("HTTP errors", !text.starts_with("HTTP/1.1 200"));
                count("broken calls", text.contains(BROKEN));
                count("stored", case.stored.is_some());
                count("without room", text.contains("\"store\"]"));
                let is_same = |one: &str, other: &str| timeless(one.as_bytes()) == timeless(other.as_bytes());
                let same_stored = match (&stored, &case.stored) {
                    (None, None) => true,
                    (Some(one), Some(other)) => one.0 == other.0 && is_same(&one.1, &other.1) && one.2 == other.2,
                    _ => false,
                };
                if timeless(ours) == timeless(&case.expected) && same_stored {
                    continue;
                }
                if fails_sooner(ours, &case.expected) && stored.is_none() {
                    count("ours fails sooner", true);
                    continue;
                }
                differ += 1;
                let ours = String::from_utf8_lossy(ours);
                let said = format!("{}\nours:\n{ours}\n{stored:?}\ntheirs:\n{text}\n{:?}", case.said, case.stored);
                // The three shortest ones are shown.
                shown.push(said);
                shown.sort_by_key(|said| said.len());
                shown.truncate(3);
            }
            assert!(reader.0.is_empty());
        }
        shown.iter().for_each(|said| println!("{said}"));
        println!("{done} answers with {bytes} bytes: {differ} differ. {kinds:?}");
        assert_eq!(differ, 0);
    }
}
