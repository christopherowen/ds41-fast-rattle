
// Measures how long a request keeps the server's only thread before the engine gets it, by way of the program
// `stall_run`, and what the server that it replaces needs for the same. This file goes to the end of the original's
// main.rs. In an empty folder with $DS41/front/src/*:
//   cat main.rs $RATTLE/tests/stall_diff.rs > diff.rs && rustc --edition 2021 --test -O diff.rs
//   FILE=tokenizer.json PROGRAM=./stall_run ./diff compares --nocapture
//
// Each kind of request comes 16 times with 64 KB, 4 times with 256 KB and once with 1 MB, and both have the same tokens
// or the same answer for it, but for pictures: nobody reads them here. It fails if the time of ours grows faster than
// the bytes, or is more than ten times that of the original.
//
// With LARGE=1 it measures requests of 400 KB, of 100,000 tokens and of 32 MB. ONLY=one_word+digits takes the kinds
// with one of these texts in their names. DESK=./desk_run also gives each request of 1 MB to a whole desk, which has a
// small vocabulary of its own. Each request comes once more as if there was room for 1,048,576 tokens. MB are the most
// memory that each side had meanwhile, without what it had before, and then what ours has kept.
//
// With WRITE=FOLDER and SIZES=256+1024 it only writes these requests into files there, for tests/costs.py.
//
// With LONG=TEXT it stores conversations of about 1,000, 30,000, 128,000 and 950,000 tokens and measures a small request
// that goes on from them, and reading the tokens of its prompt from bytes. TEXT is a file from which their messages, calls and answers of tools are cut.
#[cfg(test)]
mod compares {
    use super::*;
    use std::io::{Read, Write};
    use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

    // An engine that notes a prompt and says no.
    struct Notes(Mutex<Option<Vec<i32>>>);

    impl EngineBackend for Notes {
        fn max_model_len(&self) -> usize {
            ROOM.load(Ordering::Relaxed)
        }
        fn submit_request<'a>(&'a self, params: &ffi::Ds41ReqParams, prompt: Vec<i32>) -> Result<StepRecv<'a>, i32> {
            self.submit_request_ex(params, prompt, ffi::Ds41SubmitOpts::default())
        }
        fn submit_request_ex<'a>(
            &'a self,
            _: &ffi::Ds41ReqParams,
            prompt: Vec<i32>,
            _: ffi::Ds41SubmitOpts,
        ) -> Result<StepRecv<'a>, i32> {
            *self.0.lock().unwrap() = Some(prompt);
            Err(-77)
        }
        fn metrics_snapshot(&self) -> ffi::Ds41Metrics {
            ffi::Ds41Metrics::default()
        }
    }

    // For so many tokens there is room.
    static ROOM: AtomicUsize = AtomicUsize::new(1 << 28);
    // How far the program goes with a request.
    const WAYS: [(u32, &str); 4] = [(1, "HTTP"), (2, "JSON"), (3, "messages"), (4, "tokens")];
    const PIECE: u32 = 65536;
    // If 64 KB take longer, the larger requests are left out. The steps are those of 16 KB then.
    const PATIENCE: f64 = 1.0;

    extern "C" {
        fn clock_gettime(clock: i32, time: *mut [i64; 2]) -> i32;
    }

    // The processor time of a process in seconds. 0 is this one.
    fn used(process: u32) -> f64 {
        let (clock, mut time) = (if process == 0 { 2 } else { (!(process as i32) << 3) | 2 }, [0; 2]);
        assert_eq!(unsafe { clock_gettime(clock, &mut time) }, 0);
        time[0] as f64 + time[1] as f64 / 1e9
    }

    extern "C" {
        fn getrusage(who: i32, used: *mut [i64; 18]) -> i32;
    }

    // The memory of a process in MB, as Linux tells it: what it has now (`VmRSS`), or the most that it had since
    // `forget` (`VmHWM`). 0 is this one.
    fn memory(process: u32, name: &str) -> f64 {
        let process = if process == 0 { "self".to_string() } else { process.to_string() };
        let status = std::fs::read_to_string(format!("/proc/{process}/status")).unwrap();
        let line = status.lines().find(|line| line.starts_with(name)).unwrap();
        line.split_whitespace().nth(1).unwrap().parse::<f64>().unwrap() / 1024.0
    }

    extern "C" {
        fn malloc_trim(left: usize) -> i32;
    }

    // Gives the memory back that isn't used here, and begins to look for the most again. What there is now.
    fn forget(process: u32) -> f64 {
        unsafe { malloc_trim(0) };
        let name = if process == 0 { "self".to_string() } else { process.to_string() };
        std::fs::write(format!("/proc/{name}/clear_refs"), "5").unwrap();
        memory(process, "VmRSS")
    }

    // The processor time of the programs that have ended, without what the system did for them.
    fn used_by_ended() -> f64 {
        let mut used = [0; 18];
        assert_eq!(unsafe { getrusage(-1, &mut used) }, 0);
        used[0] as f64 + used[1] as f64 / 1e6
    }

    // How long a desk needs for a game with these requests, in seconds. The game has room for any answer. Each request
    // comes in pieces of 64 KB, the engine is asked, and the client takes its answer.
    fn desk(program: &str, request: Option<&str>) -> f64 {
        let words = |of: &[u32]| of.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<u8>>();
        let mut steps = vec![words(&[0, 0])];
        if let Some(request) = request {
            for piece in request.as_bytes().chunks(PIECE as usize) {
                steps.push([words(&[1, 0, 1, piece.len() as u32]), piece.to_vec()].concat());
            }
            steps.extend([words(&[4, 0]), words(&[2, 0, 1, 1 << 30])]);
        }
        let game = [words(&[1 << 30, 256, 0, 512, 256, steps.len() as u32]), steps.concat()].concat();
        let before = used_by_ended();
        let mut child = Command::new(program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let writer = std::thread::spawn(move || stdin.write_all(&game));
        let done = child.wait_with_output().unwrap();
        writer.join().unwrap().unwrap();
        assert!(done.status.success(), "the desk failed: {}", done.status);
        used_by_ended() - before
    }

    type Answer = (u32, Vec<u8>);

    struct Program {
        child: Child,
        stdin: ChildStdin,
        stdout: ChildStdout,
    }

    impl Program {
        fn start(file: &[u8]) -> Program {
            let program = std::env::var("PROGRAM").unwrap();
            let mut child = Command::new(program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
            let (stdin, stdout) = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
            let mut program = Program { child, stdin, stdout };
            program.put(&[file.len() as u32]);
            program.stdin.write_all(file).unwrap();
            assert_eq!(program.number(), 0);
            program
        }
        fn put(&mut self, numbers: &[u32]) {
            numbers.iter().for_each(|number| self.stdin.write_all(&number.to_le_bytes()).unwrap());
        }
        fn number(&mut self) -> u32 {
            let mut bytes = [0; 4];
            self.stdout.read_exact(&mut bytes).expect("the program ended");
            u32::from_le_bytes(bytes)
        }
        // The answer to a request, and the seconds that it took.
        fn ask(&mut self, way: u32, piece: u32, request: &str) -> (Answer, f64) {
            self.ask_bytes(way, piece, request.as_bytes())
        }
        fn ask_bytes(&mut self, way: u32, piece: u32, request: &[u8]) -> (Answer, f64) {
            let before = used(self.child.id());
            self.put(&[way, piece, ROOM.load(Ordering::Relaxed) as u32, request.len() as u32]);
            self.stdin.write_all(request).unwrap();
            let code = self.number();
            let mut bytes = vec![0; self.number() as usize];
            self.stdout.read_exact(&mut bytes).unwrap();
            ((code, bytes), used(self.child.id()) - before)
        }
    }

    // As `serve_owned_http_request` does it, with another engine.
    fn original(tokenizer: &tokenizer1214::BpeTokenizer1214, request: &str) -> (Answer, f64) {
        let (engine, mut out, gone) = (Notes(Mutex::new(None)), Vec::new(), || false);
        let before = used(0);
        let body = request.split_once("\r\n\r\n").unwrap().1;
        match (request_target(request, false), parse_json(body)) {
            (Ok(("POST", "/v1/chat/completions")), Ok(root)) => {
                serve_parsed_openai_chat_live(&engine, tokenizer, root, None, &mut out, &gone)
            }
            (Ok(("POST", "/v1/messages")), Ok(root)) => {
                serve_parsed_anthropic_messages_live(&engine, tokenizer, root, None, &mut out, &gone)
            }
            (Ok(("POST", "/v1/responses")), _) => {
                let limits = response_store::StoreLimits { max_responses: 512, max_bytes: 1 << 30, ttl: None };
                let store = response_store::ResponseStore::new(limits);
                let before = used(0);
                responses::serve(&engine, tokenizer, &store, false, request.to_string(), &mut out, &gone);
                // It has read the JSON itself.
                return answer_of(engine, out, used(0) - before);
            }
            _ => out = handle_http_with_backend(&engine, tokenizer, false, request, &gone).into_bytes(),
        }
        answer_of(engine, out, used(0) - before)
    }

    fn answer_of(engine: Notes, out: Vec<u8>, time: f64) -> (Answer, f64) {
        let answer = match engine.0.lock().unwrap().take() {
            Some(prompt) => (1, prompt.iter().flat_map(|token| token.to_le_bytes()).collect()),
            None => (0, out),
        };
        (answer, time)
    }

    fn post(path: &str, body: &str) -> String {
        format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len())
    }

    // As many as fit into so many bytes, with commas between them.
    fn many(size: usize, one: impl Fn(usize) -> String) -> String {
        let mut out = one(0);
        for at in 1.. {
            if out.len() >= size {
                break;
            }
            out.push(',');
            out.push_str(&one(at));
        }
        out
    }

    fn count(size: usize, each: usize) -> usize {
        (size / each).max(1)
    }

    fn talk(messages: &str) -> String {
        post("/v1/chat/completions", &format!("{{\"messages\":[{messages}]}}"))
    }

    fn other_talk(messages: &str) -> String {
        post("/v1/messages", &format!("{{\"max_tokens\":9,\"messages\":[{messages}]}}"))
    }

    fn call(id: usize) -> String {
        format!("{{\"id\":\"call_{id:06}\",\"function\":{{\"name\":\"f\",\"arguments\":\"{{}}\"}}}}")
    }

    fn answer(id: usize) -> String {
        format!("{{\"role\":\"tool\",\"tool_call_id\":\"call_{id:06}\",\"content\":\"ok\"}}")
    }

    // Calls in one message, and then something else for each of them.
    fn calls(size: usize, id: impl Fn(usize) -> usize, after: impl Fn(usize, usize) -> String) -> String {
        let n = count(size, call(0).len() + after(0, 1).len() + 2);
        let calls: Vec<_> = (0..n).map(|at| call(id(at))).collect();
        let after: Vec<_> = (0..n).map(|at| after(at, n)).collect();
        talk(&format!("{{\"role\":\"assistant\",\"tool_calls\":[{}]}},{}", calls.join(","), after.join(",")))
    }

    // A call whose arguments are this JSON.
    fn arguments(json: &str) -> String {
        let text = json.replace('\\', "\\\\").replace('"', "\\\"");
        let call = format!("{{\"id\":\"a\",\"function\":{{\"name\":\"f\",\"arguments\":\"{text}\"}}}}");
        talk(&format!("{{\"role\":\"user\",\"content\":\"Hi\"}},{{\"role\":\"assistant\",\"tool_calls\":[{call}]}}"))
    }

    fn tool(name: &str, parameters: &str) -> String {
        format!("{{\"type\":\"function\",\"function\":{{\"name\":\"{name}\",\"parameters\":{parameters}}}}}")
    }

    fn with_tools(tools: &str, more: &str) -> String {
        let hi = "{\"role\":\"user\",\"content\":\"Hi\"}";
        post("/v1/chat/completions", &format!("{{\"messages\":[{hi}],\"tools\":[{tools}]{more}}}"))
    }

    fn with_field(field: &str) -> String {
        post("/v1/chat/completions", &format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"Hi\"}}],{field}}}"))
    }

    fn response(input: &str, more: &str) -> String {
        post("/v1/responses", &format!("{{\"input\":[{input}]{more}}}"))
    }

    fn call_item(id: usize) -> String {
        format!("{{\"type\":\"function_call\",\"call_id\":\"call_{id:06}\",\"name\":\"f\",\"arguments\":\"{{}}\"}}")
    }

    fn output_item(id: usize) -> String {
        format!("{{\"type\":\"function_call_output\",\"call_id\":\"call_{id:06}\",\"output\":\"ok\"}}")
    }

    // Calls of a response's input, and then something else for each of them.
    fn call_items(size: usize, id: impl Fn(usize) -> usize, after: impl Fn(usize, usize) -> String) -> String {
        let n = count(size, call_item(0).len() + after(0, 1).len() + 2);
        let calls = (0..n).map(|at| call_item(id(at)));
        let all: Vec<_> = calls.chain((0..n).map(|at| after(at, n))).collect();
        response(&format!("{},{USER}", all.join(",")), "")
    }

    const USER: &str = "{\"role\":\"user\",\"content\":\"Hi\"}";
    const MODEL: &str = "{\"role\":\"assistant\",\"content\":\"a\"}";

    // Texts that are repeated, as they stand in JSON.
    const TEXTS: [(&str, &str); 27] = [
        ("words", "The quick brown fox jumps over the lazy dog, and then it sleeps. "),
        ("one word", "a"),
        ("one word of many letters", "abcdefghijklmnopqrstuvwxyz"),
        ("digits", "7"),
        ("blanks", " "),
        ("line ends", "\\n"),
        ("blanks before line ends", "   \\n"),
        ("points", "."),
        ("points of many kinds", "!?;:-_=+*&%$"),
        ("Greek letters", "αβγδ"),
        ("Chinese letters", "漢字仮名"),
        ("Hangul", "한국어"),
        ("combining marks", "e\\u0301"),
        ("emoji", "😀👩‍🚀"),
        ("escapes of four digits", "\\u00e9"),
        ("escapes of two halves", "\\ud83d\\ude00"),
        ("escaped quotes", "\\\""),
        ("escaped backslashes", "\\\\"),
        ("zeros as escapes", "\\u0000"),
        ("a mark of a role", "<｜User｜>"),
        ("a mark of calls", "｜DSML｜"),
        ("a mark for pictures", "<｜deepseek_image｜>"),
        ("a begun mark", "<｜"),
        ("a reminder", "<system-reminder>x</system-reminder>"),
        ("a begun reminder", "<system-reminder>"),
        ("a bill", "x-anthropic-billing-header: 1\\n"),
        ("a box", "<｜box｜><｜/box｜>"),
    ];

    type Kind = (String, Box<dyn Fn(usize) -> String>);

    fn kinds() -> Vec<Kind> {
        let mut all: Vec<Kind> = Vec::new();
        for (name, unit) in TEXTS {
            all.push((
                format!("{name}, in a text of the user"),
                Box::new(move |size| {
                    talk(&format!("{{\"role\":\"user\",\"content\":\"{}\"}}", unit.repeat(size / unit.len())))
                }),
            ));
        }
        for (name, unit) in TEXTS {
            all.push((
                format!("{name}, in a text and the thoughts of the model"),
                Box::new(move |size| {
                    let text = unit.repeat(size / 2 / unit.len());
                    let said = format!("\"content\":\"{text}\",\"reasoning_content\":\"{text}\"");
                    talk(&format!("{USER},{{\"role\":\"assistant\",{said}}},{USER}"))
                }),
            ));
        }
        for (name, unit) in TEXTS {
            all.push((
                format!("{name}, in the prompt of a completion"),
                Box::new(move |size| {
                    let text = unit.repeat(size / unit.len());
                    post("/v1/completions", &format!("{{\"echo\":true,\"prompt\":\"{text}\"}}"))
                }),
            ));
        }
        let mut add = |name: &str, make: Box<dyn Fn(usize) -> String>| all.push((name.into(), make));

        // Messages.
        add("messages of the user", Box::new(|size| talk(&many(size, |_| USER.into()))));
        add("messages of the model", Box::new(|size| talk(&many(size, |_| MODEL.into()))));
        add("messages of the user and the model", Box::new(|size| talk(&many(size, |_| format!("{USER},{MODEL}")))));
        for role in ["system", "developer", "latest_reminder", "tool"] {
            add(
                &format!("messages of {role}"),
                Box::new(move |size| talk(&many(size, |_| format!("{{\"role\":\"{role}\",\"content\":\"a\"}}")))),
            );
        }
        add("empty messages", Box::new(|size| {
            talk(&many(size, |_| "{\"role\":\"user\"},{\"role\":\"assistant\"}".into()))
        }));
        add("reminders and the model in turn", Box::new(|size| {
            let one = "{\"role\":\"user\",\"content\":\"<system-reminder>a</system-reminder>\"}";
            talk(&many(size, |_| format!("{one},{MODEL}")))
        }));
        add("texts in one message", Box::new(|size| {
            let texts = many(size, |_| "{\"type\":\"text\",\"text\":\"a\"}".into());
            talk(&format!("{{\"role\":\"user\",\"content\":[{texts}]}}"))
        }));
        add("unknown parts in one message", Box::new(|size| {
            let parts = many(size, |_| "{\"type\":\"document\"}".into());
            talk(&format!("{{\"role\":\"user\",\"content\":[{parts}]}}"))
        }));
        add("thoughts in one message", Box::new(|size| {
            let parts = many(size, |_| "{\"type\":\"thinking\",\"thinking\":\"a\"}".into());
            other_talk(&format!("{USER},{{\"role\":\"assistant\",\"content\":[{parts}]}},{USER}"))
        }));

        // Calls and their answers.
        add("calls, and their answers", Box::new(|size| calls(size, |at| at, |at, _| answer(at))));
        add("calls, and their answers from the last", Box::new(|size| {
            calls(size, |at| at, |at, n| answer(n - 1 - at))
        }));
        add("calls, and their answers in some order", Box::new(|size| {
            calls(size, |at| at, |at, n| answer(at.wrapping_mul(7919) % n))
        }));
        add("calls with one ID, and answers to it", Box::new(|size| calls(size, |_| 7, |_, _| answer(7))));
        add("calls with one ID, and answers to others", Box::new(|size| calls(size, |_| 7, |at, _| answer(at))));
        add("calls, and answers without an ID", Box::new(|size| {
            calls(size, |at| at, |_, _| "{\"role\":\"tool\",\"content\":\"ok\"}".into())
        }));
        add("calls without an ID, then the user and the model", Box::new(|size| {
            let n = count(size, 100);
            let calls = vec!["{\"id\":\"\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}"; n].join(",");
            let after = vec![format!("{USER},{MODEL}"); n].join(",");
            talk(&format!("{{\"role\":\"assistant\",\"tool_calls\":[{calls}]}},{after}"))
        }));
        add("calls, then the user and the model", Box::new(|size| {
            calls(size, |at| at, |_, _| format!("{USER},{MODEL}"))
        }));
        add("calls, then each answer and the model", Box::new(|size| {
            calls(size, |at| at, |at, _| format!("{},{MODEL}", answer(at)))
        }));
        add("three calls, then the user and the model", Box::new(|size| {
            let calls = format!("{{\"role\":\"assistant\",\"tool_calls\":[{},{},{}]}}", call(0), call(1), call(2));
            talk(&format!("{calls},{}", many(size, |_| format!("{USER},{MODEL}"))))
        }));
        add("messages with a call, and its answer", Box::new(|size| {
            talk(&many(size, |at| format!("{{\"role\":\"assistant\",\"tool_calls\":[{}]}},{}", call(at), answer(at))))
        }));
        add("calls and answers in the other format", Box::new(|size| {
            let n = count(size, 130);
            let one = |at| format!("{{\"type\":\"tool_use\",\"id\":\"c_{at:06}\",\"name\":\"f\",\"input\":{{}}}}");
            let other = |at| format!("{{\"type\":\"tool_result\",\"tool_use_id\":\"c_{at:06}\",\"content\":\"ok\"}}");
            let calls: Vec<_> = (0..n).map(one).collect();
            let answers: Vec<_> = (0..n).rev().map(other).collect();
            other_talk(&format!(
                "{{\"role\":\"assistant\",\"content\":[{}]}},{{\"role\":\"user\",\"content\":[{}]}}",
                calls.join(","),
                answers.join(",")
            ))
        }));
        add("answers in answers", Box::new(|size| {
            let mut one = "\"a\"".to_string();
            for _ in 0..10 {
                one = format!("[{{\"type\":\"tool_result\",\"tool_use_id\":\"a\",\"content\":{one}}}]");
            }
            let all = many(size, |_| one[1..one.len() - 1].into());
            other_talk(&format!("{{\"role\":\"user\",\"content\":[{all}]}}"))
        }));

        // Arguments and tools.
        for (name, unit) in TEXTS {
            add(
                &format!("{name}, in an argument"),
                Box::new(move |size| arguments(&format!("{{\"a\":\"{}\"}}", unit.repeat(size / unit.len())))),
            );
        }
        let values = [
            ("small numbers", "1".to_string()),
            ("numbers with a point", "0.5".into()),
            ("1e5", "1e5".into()),
            ("1e-300", "1e-300".into()),
            ("1e300", "1e300".into()),
            ("the smallest float", "5e-324".into()),
            ("numbers with 17 digits", "1.2345678901234567e-250".into()),
            ("numbers with 1,000 digits", format!("0.{}", "7".repeat(1000))),
            ("whole numbers with 1,000 digits", "7".repeat(1000)),
            ("empty lists", "[]".into()),
            ("empty objects", "{}".into()),
            ("empty texts", "\"\"".into()),
            ("lists in lists", format!("{}{}", "[".repeat(20), "]".repeat(20))),
            ("objects in objects", format!("{}1{}", "{\"a\":".repeat(20), "}".repeat(20))),
        ];
        for (name, unit) in values {
            let one = unit.clone();
            add(&format!("{name}, in an argument"), Box::new(move |size| {
                arguments(&format!("{{\"a\":[{}]}}", many(size, |_| one.clone())))
            }));
            let one = unit.clone();
            add(&format!("{name}, in a tool"), Box::new(move |size| {
                with_tools(&tool("f", &format!("{{\"a\":[{}]}}", many(size, |_| one.clone()))), "")
            }));
            add(&format!("{name}, in a field that nobody reads"), Box::new(move |size| {
                with_field(&format!("\"a\":[{}]", many(size, |_| unit.clone())))
            }));
        }
        add("arguments", Box::new(|size| arguments(&format!("{{{}}}", many(size, |at| format!("\"a{at:07}\":1"))))));
        add("arguments with one name", Box::new(|size| {
            arguments(&format!("{{{}}}", many(size, |_| "\"a\":1".into())))
        }));
        add("tools", Box::new(|size| with_tools(&many(size, |at| tool(&format!("f{at}"), "{}")), "")));
        add("tools, of which one is chosen", Box::new(|size| {
            let choice = ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"f0\"}}";
            with_tools(&many(size, |at| tool(&format!("f{at}"), "{}")), choice)
        }));
        add("fields of a tool", Box::new(|size| {
            with_tools(&tool("f", &format!("{{{}}}", many(size, |at| format!("\"a{at:07}\":{{}}")))), "")
        }));
        add("tools in messages of the system", Box::new(|size| {
            talk(&many(size, |_| format!("{{\"role\":\"system\",\"content\":\"a\",\"tools\":[{}]}}", tool("f", "{}"))))
        }));
        add("points of a long name of a tool", Box::new(|size| with_tools(&tool(&":".repeat(size), "{}"), "")));

        // JSON.
        add("names in an object", Box::new(|size| with_field(&many(size, |at| format!("\"a{at:07}\":1")))));
        add("names from the last to the first", Box::new(|size| {
            with_field(&many(size, |at| format!("\"a{:07}\":1", 9_999_999 - at)))
        }));
        add("one name many times", Box::new(|size| with_field(&many(size, |_| "\"a\":1".into()))));
        add("long names that begin alike", Box::new(|size| {
            with_field(&many(size, |at| format!("\"{}{at:07}\":1", "a".repeat(1000))))
        }));
        add("one long name", Box::new(|size| with_field(&format!("\"{}\":1", "a".repeat(size)))));
        add("one long number", Box::new(|size| with_field(&format!("\"a\":{}", "7".repeat(size)))));
        add("gaps between values", Box::new(|size| with_field(&format!("{}\"a\":1", " \t\r\n".repeat(size / 4)))));
        add("open brackets", Box::new(|size| with_field(&format!("\"a\":{}", "[".repeat(size)))));
        add("brackets up to the limit", Box::new(|size| {
            let one = "[".repeat(60) + &"]".repeat(60);
            with_field(&format!("\"a\":[{}]", many(size, |_| one.clone())))
        }));
        add("a text without an end", Box::new(|size| with_field(&format!("\"a\":\"{}", "a".repeat(size)))));
        add("a mistake at the end", Box::new(|size| {
            with_field(&format!("\"a\":[{}]x", many(size, |_| "\"é\"".into())))
        }));

        // Parameters.
        for name in ["temperature", "top_p", "max_tokens", "seed", "top_k"] {
            add(&format!("digits of {name}"), Box::new(move |size| {
                with_field(&format!("\"{name}\":0.{}", "1".repeat(size)))
            }));
        }
        add("digits of an exponent", Box::new(|size| with_field(&format!("\"temperature\":1e-{}", "1".repeat(size)))));
        add("zeros of a number", Box::new(|size| with_field(&format!("\"temperature\":0.{}1", "0".repeat(size)))));
        for name in ["stop", "cache_salt", "model", "reasoning_effort", "tool_choice", "user"] {
            add(&format!("a long text for {name}"), Box::new(move |size| {
                with_field(&format!("\"{name}\":\"{}\"", "a".repeat(size)))
            }));
        }
        add("sixteen long texts for stop", Box::new(|size| {
            with_field(&format!("\"stop\":[{}]", vec![format!("\"{}\"", "a".repeat(size / 16)); 16].join(",")))
        }));
        add("texts for stop", Box::new(|size| with_field(&format!("\"stop\":[{}]", many(size, |_| "\"a\"".into())))));

        // Pictures. The media's blanks and parts are read before the picture.
        for (name, before, unit) in [
            ("the letters of a picture", "data:image/png;base64,", "QUJD"),
            ("the parts of a picture's address", "data:image/png", ";a"),
            ("the blanks in a picture's address", "data:image/png;", " "),
            ("the address of a picture elsewhere", "https://", "a"),
        ] {
            add(name, Box::new(move |size| {
                let url = format!("{before}{}", unit.repeat(size / unit.len()));
                let part = format!("{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{url}\"}}}}");
                talk(&format!("{{\"role\":\"user\",\"content\":[{part}]}}"))
            }));
        }

        // The other addresses.
        add("tokens as a prompt", Box::new(|size| {
            let tokens = many(size, |at| (at % 128000).to_string());
            post("/v1/completions", &format!("{{\"echo\":true,\"prompt\":[{tokens}]}}"))
        }));
        add("words to divide", Box::new(|size| {
            post("/tokenize", &format!("{{\"prompt\":\"{}\"}}", "word ".repeat(size / 5)))
        }));
        add("tokens to join", Box::new(|size| {
            post("/detokenize", &format!("{{\"tokens\":[{}]}}", many(size, |at| (at % 128000).to_string())))
        }));
        add("one token to join many times", Box::new(|size| {
            post("/detokenize", &format!("{{\"tokens\":[{}]}}", many(size, |_| "128821".into())))
        }));
        add("lines of the system", Box::new(|size| {
            let lines = "a\\n".repeat(size / 3);
            let body = format!("{{\"max_tokens\":9,\"system\":\"{lines}\",\"messages\":[{USER}]}}");
            post("/v1/messages/count_tokens", &body)
        }));

        // Responses.
        add("a response to a long text", Box::new(|size| {
            post("/v1/responses", &format!("{{\"input\":\"{}\"}}", "The quick brown fox. ".repeat(size / 21)))
        }));
        add("long instructions of a response", Box::new(|size| {
            response(USER, &format!(",\"instructions\":\"{}\"", "The quick brown fox. ".repeat(size / 21)))
        }));
        add("messages of a response", Box::new(|size| response(&many(size, |_| USER.into()), "")));
        add("messages of a response by turns", Box::new(|size| {
            let said = "{\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"}]}";
            response(&many(size, |at| if at % 2 == 0 { USER.into() } else { said.into() }), "")
        }));
        add("parts of a message of a response", Box::new(|size| {
            let parts = many(size, |_| "{\"type\":\"input_text\",\"text\":\"a\"}".into());
            response(&format!("{{\"role\":\"user\",\"content\":[{parts}]}}"), "")
        }));
        add("thoughts of a response", Box::new(|size| {
            let text = "{\"type\":\"reasoning_text\",\"text\":\"a\"}";
            let one = format!("{{\"type\":\"reasoning\",\"summary\":[],\"content\":[{text}]}}");
            response(&format!("{},{USER}", many(size, |_| one.clone())), "")
        }));
        add("calls of a response with their answers", Box::new(|size| {
            call_items(size, |at| at, |at, _| output_item(at))
        }));
        add("calls of a response, answered the other way round", Box::new(|size| {
            call_items(size, |at| at, |at, n| output_item(n - 1 - at))
        }));
        add("calls of a response with one name", Box::new(|size| call_items(size, |_| 0, |_, _| output_item(0))));
        add("calls of a response, one of them never made", Box::new(|size| {
            call_items(size, |at| at, |at, n| output_item(if at + 1 == n { 999_999 } else { at }))
        }));
        add("calls of a response, each answered at once", Box::new(|size| {
            let both = |at: usize| format!("{},{}", call_item(at), output_item(at));
            response(&format!("{},{USER}", many(size, both)), "")
        }));
        add("tools of a response", Box::new(|size| {
            let one = |at| format!("{{\"type\":\"function\",\"name\":\"f{at}\",\"parameters\":{{\"a\":1}}}}");
            response(USER, &format!(",\"tools\":[{}]", many(size, one)))
        }));
        add("tools of a response, the last one twice", Box::new(|size| {
            let n = count(size, 60);
            let one = |at| format!("{{\"type\":\"function\",\"name\":\"f{at:07}\",\"parameters\":null}}");
            let tools: Vec<_> = (0..n).map(|at| one(at.min(n - 2))).collect();
            response(USER, &format!(",\"tools\":[{}]", tools.join(",")))
        }));
        add("custom tools of a response", Box::new(|size| {
            let one = |at| format!("{{\"type\":\"custom\",\"name\":\"f{at}\",\"description\":\"a\"}}");
            response(USER, &format!(",\"tools\":[{}]", many(size, one)))
        }));
        add("things that a response includes", Box::new(|size| {
            let names = many(size, |_| "\"reasoning.encrypted_content\"".into());
            response(USER, &format!(",\"include\":[{names}]"))
        }));
        add("fields that a response doesn't know", Box::new(|size| {
            response(USER, &format!(",{}", many(size, |at| format!("\"x{at}\":1"))))
        }));
        add("fields of the reasoning of a response", Box::new(|size| {
            let fields = many(size, |at| format!("\"x{at}\":1"));
            response(USER, &format!(",\"reasoning\":{{{fields}}}"))
        }));
        add("metadata of a response", Box::new(|size| {
            let pairs = many(size, |at| format!("\"x{at}\":\"a\""));
            response(USER, &format!(",\"metadata\":{{{pairs}}}"))
        }));
        add("one large value in the metadata of a response", Box::new(|size| {
            response(USER, &format!(",\"metadata\":{{\"a\":\"{}\"}}", "a".repeat(size)))
        }));
        add("a schema for a response", Box::new(|size| {
            let fields = many(size, |at| format!("\"x{at}\":{{\"type\":\"string\"}}"));
            let schema = format!("{{\"type\":\"object\",\"properties\":{{{fields}}}}}");
            let format = format!("{{\"type\":\"json_schema\",\"name\":\"a\",\"schema\":{schema}}}");
            response(USER, &format!(",\"text\":{{\"format\":{format}}}"))
        }));
        add("a long name of an earlier response", Box::new(|size| {
            response(USER, &format!(",\"previous_response_id\":\"resp_{}\"", "a".repeat(size)))
        }));
        all
    }

    // Numbers of more than 1100 digits aren't finite numbers for the port, as docs/port.md says. The original rounds
    // them.
    fn no_number(name: &str, (_, ours): &Answer) -> bool {
        let ours = String::from_utf8_lossy(ours);
        ["temperature", "top_p"].iter().any(|parameter| {
            name == format!("digits of {parameter}")
                && ours.starts_with("HTTP/1.1 400 ")
                && ours.contains(&format!("\"param\":\"{parameter}\""))
                && ours.contains("Expected a finite number")
        })
    }

    // The least times of ours and the original for so many requests of a size.
    fn both(
        program: &mut Program,
        tokenizer: &tokenizer1214::BpeTokenizer1214,
        (name, request): (&str, &str),
        times: usize,
    ) -> [f64; 2] {
        let mut all = [0.0; 2];
        for _ in 0..times {
            let (ours, time) = program.ask(4, PIECE, request);
            let (wanted, their_time) = original(tokenizer, request);
            let same = ours == wanted
                || name.contains("of a picture")
                || name.contains("in a picture")
                || no_number(name, &ours);
            assert!(same, "{name}: {} and not {}", shown(&ours), shown(&wanted));
            all[0] += time;
            all[1] += their_time;
        }
        all
    }

    fn shown((code, bytes): &Answer) -> String {
        format!("{code} {} {:?}", bytes.len(), String::from_utf8_lossy(&bytes[..bytes.len().min(300)]))
    }

    // How long ours takes for each step, in milliseconds.
    fn steps(program: &mut Program, request: &str) -> String {
        let mut before = 0.0;
        WAYS.map(|(way, name)| {
            let time = (0..3).map(|_| program.ask(way, PIECE, request).1).fold(f64::MAX, f64::min);
            let step = (time - before).max(0.0) * 1e3;
            before = time;
            format!("{name} {step:.1}")
        })
        .join(", ")
    }

    #[test]
    fn compares() {
        let path = std::env::var("FILE").unwrap();
        let mut program = Program::start(&std::fs::read(&path).unwrap());
        let tokenizer = tokenizer1214::BpeTokenizer1214::from_hf_json(std::path::Path::new(&path)).unwrap();
        let only = std::env::var("ONLY").unwrap_or_default();
        let wanted = |kind: &Kind| only.split('+').any(|name| kind.0.contains(&name.replace('_', " ")));
        let kinds: Vec<Kind> = kinds().into_iter().filter(wanted).collect();
        let desk_run = std::env::var("DESK").ok();
        let desk_starts = desk_run.as_ref().map_or(0.0, |it| (0..3).map(|_| desk(it, None)).fold(f64::MAX, f64::min));
        if let Ok(text) = std::env::var("LONG") {
            return long(&mut program, &tokenizer, &std::fs::read_to_string(text).unwrap());
        }
        if let Ok(folder) = std::env::var("WRITE") {
            return write(&folder, &kinds);
        }
        if std::env::var("LARGE").is_ok() {
            return large(&mut program, &tokenizer, &kinds);
        }
        println!("Seconds for 16 times 64 KB, 4 times 256 KB and once 1 MB: ours | the original's | what: ours in ms");
        let mut slow = 0;
        for (name, make) in &kinds {
            let [first, theirs] = both(&mut program, &tokenizer, (name, &make(1 << 16)), 1);
            if first > PATIENCE {
                let steps = steps(&mut program, &make(1 << 14));
                println!("{first:.3} for 64 KB | {theirs:.3} | {name}: {steps}  TOO SLOW");
                slow += 1;
                continue;
            }
            let mut best = [[f64::MAX; 2]; 3];
            let over = |best: &[[f64; 2]; 3]| {
                best[2][0] > 2.5 * best[0][0] + 0.02 || best[2][0] > 10.0 * best[2][1] + 0.02
            };
            for _ in 0..4 {
                for (at, times) in [16, 4, 1].into_iter().enumerate() {
                    let found = both(&mut program, &tokenizer, (name, &make((1 << 20) / times)), times);
                    (0..2).for_each(|who| best[at][who] = best[at][who].min(found[who]));
                }
                if !over(&best) {
                    break;
                }
            }
            let row = |who: usize| best.map(|times| format!("{:.3}", times[who])).join(" ");
            let odd = best[2][1] > 2.5 * best[0][1] + 0.02;
            let note = if over(&best) { "  TOO SLOW" } else { "" };
            let odd = if odd { "  the original grows too fast" } else { "" };
            slow += over(&best) as usize;
            let large = make(1 << 20);
            let by_desk = desk_run.as_ref().map_or(String::new(), |it| {
                let time = (0..3).map(|_| desk(it, Some(&large))).fold(f64::MAX, f64::min) - desk_starts;
                format!(", by the desk {:.0}", time * 1e3)
            });
            println!("{} | {} | {name}: {}{by_desk}{note}{odd}", row(0), row(1), steps(&mut program, &large));
        }
        println!("{} kinds with the same answers, {slow} of them too slow", kinds.len());
        assert_eq!(slow, 0);
    }

    // The items of a conversation with this many tokens, as one with a coding agent has them: a question, then five
    // times a call with its answer, and a message of the model.
    fn items(tokenizer: &tokenizer1214::BpeTokenizer1214, text: &str, tokens: usize) -> Vec<JsonVal> {
        let chars: Vec<char> = text.chars().collect();
        let (mut out, mut at, mut made) = (Vec::new(), 0, 0);
        let field = |name: &str, value: &str| (name.to_string(), JsonVal::Str(value.to_string()));
        while made < tokens {
            let mut cut = |most: usize| {
                let part: String = chars.iter().cycle().skip(at % chars.len()).take(most).collect();
                at += most;
                made += tokenizer.encode_literal_bpe_serial(&part).len();
                part
            };
            let turn = out.len();
            out.push(JsonVal::Obj(vec![field("role", "user"), field("content", &cut(400))]));
            for nth in 0..5 {
                let id = format!("call_{turn}_{nth}");
                let arguments = JsonVal::Obj(vec![field("path", &cut(60))]).to_json_string();
                let call = [("type", "function_call"), ("call_id", &id), ("name", "read"), ("arguments", &arguments)];
                out.push(JsonVal::Obj(call.map(|(name, value)| field(name, value)).to_vec()));
                let answer = [("type", "function_call_output"), ("call_id", &id), ("output", &cut(2500))];
                out.push(JsonVal::Obj(answer.map(|(name, value)| field(name, value)).to_vec()));
                if tokens < 5000 {
                    break;
                }
            }
            out.push(JsonVal::Obj(vec![field("role", "assistant"), field("content", &cut(900))]));
        }
        out
    }

    // The middle one and the largest of some times, in milliseconds.
    fn usual(mut times: Vec<f64>) -> (f64, f64) {
        times.sort_by(f64::total_cmp);
        (times[times.len() / 2] * 1e3, times[times.len() - 1] * 1e3)
    }

    fn long(program: &mut Program, tokenizer: &tokenizer1214::BpeTokenizer1214, text: &str) {
        const TIMES: usize = 30;
        const NEW: &str = "Please go on with that, and tell me when you are done.";
        println!("Milliseconds of {TIMES} times: the middle one (the largest)");
        for tokens in [1_000, 30_000, 128_000, 950_000] {
            let items = items(tokenizer, text, tokens);
            let all = JsonVal::Arr(items.clone()).to_json_string();
            let stored = post("/v1/responses", &format!("{{\"input\":{all}}}"));
            assert_eq!(program.ask(5, PIECE, &stored).0 .0, 16);
            let limits = response_store::StoreLimits { max_responses: 512, max_bytes: 1 << 30, ttl: None };
            let store = response_store::ResponseStore::new(limits);
            store.insert("resp_long", "".into(), response_store::History::default().append(items));
            let next = format!("{{\"previous_response_id\":\"resp_long\",\"input\":\"{NEW}\"}}");
            let next = post("/v1/responses", &next);
            let last = format!("{},{{\"role\":\"user\",\"content\":\"{NEW}\"}}]", &all[..all.len() - 1]);
            let whole = post("/v1/responses", &format!("{{\"input\":{last}}}"));

            let theirs = |request: &str| {
                let (engine, mut out) = (Notes(Mutex::new(None)), Vec::new());
                let before = used(0);
                responses::serve(&engine, tokenizer, &store, false, request.to_string(), &mut out, &|| false);
                answer_of(engine, out, used(0) - before)
            };
            let prompt = program.ask(4, PIECE, &next).0;
            assert!(prompt.0 == 1 && prompt == theirs(&next).0 && prompt == theirs(&whole).0);
            assert!(prompt == program.ask(4, PIECE, &whole).0);

            let back = usual((0..TIMES).map(|_| program.ask_bytes(7, PIECE, &prompt.1).1).collect());
            let mut ours = |way: u32, request: &str| {
                usual((0..TIMES).map(|_| program.ask(way, PIECE, request).1).collect())
            };
            let (request, read, drafted, done) = (ours(2, &next), ours(6, &next), ours(3, &next), ours(4, &next));
            let (sent_draft, sent) = (ours(3, &whole), ours(4, &whole));
            let original = [&next, &whole].map(|request| usual((0..TIMES).map(|_| theirs(request).1).collect()));
            println!(
                "{} tokens, {} bytes of stored items: {:.1} ({:.1}). Of these the request {:.1}, reading the items \
                 {:.1}, the text {:.1} and the tokens {:.1}. The original {:.1} ({:.1})",
                prompt.1.len() / 4, all.len(), done.0, done.1, request.0, read.0, drafted.0 - read.0 - request.0,
                done.0 - drafted.0, original[0].0, original[0].1,
            );
            println!(
                "  sent whole instead: {:.1} ({:.1}), of these the tokens {:.1}. The original {:.1} ({:.1}). The tokens \
                 read from bytes {:.2} ({:.2})",
                sent.0, sent.1, sent.0 - sent_draft.0, original[1].0, original[1].1, back.0, back.1,
            );
        }
    }

    // SIZES are in KB, with a + between.
    fn write(folder: &str, kinds: &[Kind]) {
        for (name, make) in kinds {
            for size in std::env::var("SIZES").unwrap().split('+') {
                let name = name.replace(' ', "_").replace(',', "");
                std::fs::write(format!("{folder}/{name}-{size}"), make(size.parse::<usize>().unwrap() << 10)).unwrap();
            }
        }
    }

    fn large(program: &mut Program, tokenizer: &tokenizer1214::BpeTokenizer1214, kinds: &[Kind]) {
        for (name, make) in kinds {
            let first = program.ask(4, PIECE, &make(1 << 16)).1;
            if first > PATIENCE {
                println!("{name}: 64 KB take {first:.3} s already");
                continue;
            }
            // The size that gives about 100,000 tokens, by those of one with 1 MB.
            let tokens = program.ask(4, PIECE, &make(1 << 20)).0 .1.len() / 4;
            for size in [100_000 * (1 << 20) / tokens.max(1), 400 << 10, (32 << 20) - 4096] {
                if size > 32 << 20 {
                    continue;
                }
                let request = make(size);
                if request.len() > 32 << 20 {
                    // Both servers refuse it by its length alone, which `original` doesn't look at.
                    continue;
                }
                let id = program.child.id();
                let before = forget(id);
                let (answer, time) = program.ask(4, PIECE, &request);
                let (most, kept) = (memory(id, "VmHWM") - before, memory(id, "VmRSS") - before);
                let before = forget(0);
                let theirs = original(tokenizer, &request);
                let their_most = memory(0, "VmHWM") - before;
                assert!(answer == theirs.0, "{name}");
                let room = ROOM.swap(1 << 20, Ordering::Relaxed);
                let (short, short_time) = program.ask(4, PIECE, &request);
                assert!(short == original(tokenizer, &request).0, "{name}, with less room");
                ROOM.store(room, Ordering::Relaxed);
                println!(
                    "{name}: {} bytes, {} tokens, {:.3} s, the original {:.3} s of all its threads; with room for \
                     1,048,576 tokens {short_time:.3} s; {most:.0} MB, the original {their_most:.0} MB, and {kept:.0} \
                     MB are kept; in ms: {}",
                    request.len(),
                    if answer.0 == 1 { answer.1.len() / 4 } else { 0 },
                    time,
                    theirs.1,
                    steps(program, &request)
                );
            }
        }
    }
}
