
// Compares `intake` with the server that it replaces, by way of the program `intake_run`. This file goes to the end of
// the original's main.rs, after requests.rs. DS41 is a checkout of ds41-fast at the commit in upstreams.json. In an
// empty folder:
//   cp $DS41/front/src/* .
//   cat main.rs $RATTLE/tests/requests.rs $RATTLE/tests/intake_diff.rs > diff.rs
//   rustc --edition 2021 --test -O diff.rs
//   COUNT=100000 SEED=1 PROGRAM=./intake_run ./diff compares --nocapture
//
// Both read the same requests. Either both have the same answer at once, or both ask the engine for the same.
#[cfg(test)]
mod compares {
    use super::*;
    use requests::{is_wrong_form, request, Random};
    use std::process::{Command, Stdio};

    // An engine that notes what it is asked and says no.
    struct Notes {
        most: usize,
        asked: Mutex<Option<(ffi::Ds41ReqParams, Vec<i32>, ffi::Ds41SubmitOpts)>>,
        held: Mutex<Option<Option<u32>>>,
    }

    const NO: i32 = -77;

    impl EngineBackend for Notes {
        // As with an engine of v0.20.2 (`DS41_CAP_TOKEN_FILTER`).
        fn token_filters(&self) -> bool {
            true
        }
        fn max_model_len(&self) -> usize {
            self.most
        }
        fn grammar_enabled(&self) -> bool {
            true
        }
        fn submit_request_full_cancellable<'a>(
            &'a self,
            params: &ffi::Ds41ReqParams,
            prompt: Vec<i32>,
            _: Vec<vision::PreparedImage>,
            opts: ffi::Ds41SubmitOpts,
            grammar: Option<Arc<json_schema::SchemaMask>>,
            _: Duration,
            _: &dyn Fn() -> bool,
        ) -> Result<StepRecv<'a>, GenerationError> {
            *self.held.lock().unwrap() = grammar.map(|mask| mask.defer_until());
            self.submit_request_ex(params, prompt, opts).map_err(GenerationError::EngineError)
        }
        fn submit_request<'a>(&'a self, params: &ffi::Ds41ReqParams, prompt: Vec<i32>) -> Result<StepRecv<'a>, i32> {
            self.submit_request_ex(params, prompt, ffi::Ds41SubmitOpts::default())
        }
        fn submit_request_ex<'a>(
            &'a self,
            params: &ffi::Ds41ReqParams,
            prompt: Vec<i32>,
            opts: ffi::Ds41SubmitOpts,
        ) -> Result<StepRecv<'a>, i32> {
            // The original has no copy for them.
            let params = ffi::Ds41ReqParams { ..unsafe { std::ptr::read(params) } };
            *self.asked.lock().unwrap() = Some((params, prompt, opts));
            Err(NO)
        }
        fn metrics_snapshot(&self) -> ffi::Ds41Metrics {
            ffi::Ds41Metrics::default()
        }
    }

    fn put(out: &mut Vec<u8>, number: u32) {
        out.extend(number.to_le_bytes());
    }
    fn put_text(out: &mut Vec<u8>, text: &[u8]) {
        put(out, text.len() as u32);
        out.extend(text);
    }

    // As `serve_owned_http_request` does it, with another engine.
    fn serve(engine: &Notes, tokenizer: &tokenizer1214::BpeTokenizer1214, remote: bool, req: &str) -> Vec<u8> {
        let mut out = Vec::new();
        let gone = || false;
        let target = request_target(req, remote);
        let body = req.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
        match (target, parse_json(body)) {
            (Ok(("POST", "/v1/chat/completions")), Ok(root)) => {
                serve_parsed_openai_chat_live(engine, tokenizer, root, None, &mut out, &gone)
            }
            (Ok(("POST", "/v1/messages")), Ok(root)) => {
                serve_parsed_anthropic_messages_live(engine, tokenizer, root, None, &mut out, &gone)
            }
            _ => out = handle_http_with_backend(engine, tokenizer, remote, req, &gone).into_bytes(),
        }
        out
    }

    // What the program has to write, but for a seed that the original drew.
    fn expected(
        tokenizer: &tokenizer1214::BpeTokenizer1214,
        most: usize,
        remote: bool,
        req: &str,
    ) -> (Vec<u8>, &'static str) {
        let engine = Notes { most, asked: Mutex::new(None), held: Mutex::new(None) };
        let said = serve(&engine, tokenizer, remote, req);
        let mut out = Vec::new();
        for (path, code) in [("/health", 2), ("/health_generate", 3), ("/metrics", 4)] {
            if request_target(req, remote) == Ok(("GET", path)) {
                put(&mut out, code);
                return (out, "others");
            }
        }
        let Some((params, prompt, opts)) = engine.asked.lock().unwrap().take() else {
            put(&mut out, 0);
            put_text(&mut out, &said);
            return (out, if said.starts_with(b"HTTP/1.1 200") { "answers" } else { "refusals" });
        };
        let root = parse_json(req.split_once("\r\n\r\n").unwrap().1).unwrap();
        let given = |name: &str| root.get(name).filter(|value| !matches!(value, JsonVal::Null));
        put(&mut out, 1);
        put(&mut out, prompt.len() as u32);
        prompt.iter().for_each(|token| put(&mut out, *token as u32));
        put(&mut out, 0);
        put(&mut out, params.max_tokens as u32);
        let seed = if given("seed").is_some() { params.seed } else { 0 };
        put(&mut out, given("seed").is_some() as u32);
        put(&mut out, seed as u32);
        put(&mut out, (seed >> 32) as u32);
        put(&mut out, params.temperature.to_bits());
        put(&mut out, params.top_p.to_bits());
        put(&mut out, params.top_k as u32);
        put(&mut out, opts.min_p.to_bits());
        put(&mut out, params.reasoning_effort as u32);
        put(&mut out, opts.ignore_eos as u32);
        // Both have the same number for a salt: this one's.
        let salt = given("cache_salt").and_then(JsonVal::as_str).unwrap_or("");
        assert_eq!(opts.cache_salt_hash, if salt.is_empty() { 0 } else { cache_salt_id(salt).unwrap() });
        put_text(&mut out, salt.as_bytes());
        let kind = if req.starts_with("POST /v1/chat") { 0 } else if req.starts_with("POST /v1/m") { 1 } else { 2 };
        put(&mut out, kind);
        put(&mut out, json_bool_or(&root, "stream", false) as u32);
        put(&mut out, (kind != 1 && parse_stream_include_usage(&root) == Ok(true)) as u32);
        put(&mut out, (kind < 2 && request_has_tools_enabled(&root)) as u32);
        let stops = if kind == 1 { parse_anthropic_stop_sequences(&root) } else { parse_openai_stop_sequences(&root) };
        let stops = stops.unwrap();
        put(&mut out, stops.len() as u32);
        for stop in &stops {
            put(&mut out, stop.chars().count() as u32);
            stop.chars().for_each(|c| put(&mut out, c as u32));
        }
        let held = *engine.held.lock().unwrap();
        put(&mut out, match held { None => 0, Some(None) => 1, Some(Some(_)) => 2 });
        put(&mut out, held.flatten().unwrap_or(0));
        (out, if held.is_some() { "requests with a schema" } else { "requests" })
    }

    // `intake` never gives the probabilities of a prompt's tokens, and says so before it looks at what else is wrong in
    // such a request. How much of `rest` that is, if this is one and the original refuses it too.
    fn unscored(req: &str, said: &[u8], rest: &[u8]) -> Option<usize> {
        let root = parse_json(req.split_once("\r\n\r\n")?.1).ok()?;
        let isnt = |value: &JsonVal| matches!(value, JsonVal::Null | JsonVal::Bool(false));
        let has = |name: &str| root.get(name).is_some_and(|value| !isnt(value));
        let asks = has("prompt_logprobs") || has("echo") && has("logprobs");
        let refused = said.get(8..).is_some_and(|said| said.starts_with(b"HTTP/1.1 400"));
        let body = r#"{"error":{"type":"not_implemented","message":"loaded engine does not support prompt logprobs"}}"#;
        let mut ours = Vec::new();
        put(&mut ours, 0);
        put_text(&mut ours, http_json_error("501 Not Implemented", body).as_bytes());
        (asks && refused && rest.starts_with(&ours)).then_some(ours.len())
    }

    // How much of `rest` says that the form isn't right, if both say so.
    fn misformed(said: &[u8], rest: &[u8]) -> Option<usize> {
        let size = 8 + u32::from_le_bytes(rest.get(4..8)?.try_into().unwrap()) as usize;
        let (ours, theirs) = (std::str::from_utf8(rest.get(8..size)?).ok()?, std::str::from_utf8(said.get(8..)?).ok()?);
        (rest[..4] == [0; 4] && is_wrong_form(ours, theirs)).then_some(size)
    }

    #[test]
    fn compares() {
        let _on = json_schema::TestJsonSchemaGuard::set(true);
        let number = |name: &str| std::env::var(name).unwrap().parse::<u64>().unwrap();
        let (count, mut random) = (number("COUNT"), Random(number("SEED")));
        let program = std::env::var("PROGRAM").unwrap();
        let tokenizer = tokenizer1214::BpeTokenizer1214::builtin_fallback();
        let mut seen: HashMap<&str, u64> = HashMap::new();
        let (mut done, mut differ) = (0, 0);
        while done < count {
            let (mut input, mut cases) = (Vec::new(), Vec::new());
            for _ in 0..500.min(count - done) {
                let req = request(&mut random);
                let most = random.pick(&[1usize, 20, 300, 9000, 1 << 20]);
                let remote = random.rarely(9);
                put(&mut input, most as u32);
                put(&mut input, remote as u32);
                put_text(&mut input, req.as_bytes());
                let (said, kind) = expected(&tokenizer, most, remote, &req);
                *seen.entry(kind).or_default() += 1;
                cases.push((req, most, said));
            }
            let mut child = Command::new(&program).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
            let mut stdin = child.stdin.take().unwrap();
            let writer = std::thread::spawn(move || stdin.write_all(&input).unwrap());
            let output = child.wait_with_output().unwrap();
            writer.join().unwrap();
            assert!(output.status.success(), "the program ended with {}", output.status);
            let mut rest = &output.stdout[..];
            for (req, most, said) in &cases {
                done += 1;
                if rest.starts_with(said) {
                    rest = &rest[said.len()..];
                    continue;
                }
                if let Some(size) = unscored(req, said, rest) {
                    *seen.entry("without probabilities").or_default() += 1;
                    rest = &rest[size..];
                    continue;
                }
                if let Some(size) = misformed(said, rest) {
                    *seen.entry("wrong forms").or_default() += 1;
                    rest = &rest[size..];
                    continue;
                }
                differ += 1;
                let shown = &rest[..rest.len().min(said.len() + 60)];
                let at = said.iter().zip(shown).take_while(|(a, b)| a == b).count() / 4 * 4;
                let near = |all: &[u8]| -> Vec<u32> {
                    let near = &all[at.saturating_sub(80).min(all.len())..(at + 60).min(all.len())];
                    near.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect()
                };
                println!("{req}\nmost {most}\nours:\n{}", String::from_utf8_lossy(shown));
                println!("theirs:\n{}", String::from_utf8_lossy(said));
                println!("from byte {}, ours: {:?}, theirs: {:?}", at.saturating_sub(80), near(shown), near(said));
                break;
            }
            if differ > 0 {
                break;
            }
            assert!(rest.is_empty());
        }
        println!("{done} requests: {seen:?}, {differ} differ");
        assert_eq!(differ, 0);
    }
}
