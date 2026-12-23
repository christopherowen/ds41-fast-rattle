
// Random HTTP requests and answers for the comparisons of `intake`, `job` and `desk`. It goes to the end of the
// original's main.rs, before one of them.
#[cfg(test)]
mod requests {
    pub struct Random(pub u64);
    impl Random {
        pub fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = self.0;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        }
        pub fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        pub fn is(&mut self) -> bool {
            self.below(2) == 0
        }
        pub fn rarely(&mut self, n: u64) -> bool {
            self.below(n) == 0
        }
        pub fn pick<T: Copy>(&mut self, all: &[T]) -> T {
            all[self.below(all.len() as u64) as usize]
        }
    }

    const NUMBERS: [&str; 27] = [
        "0", "1", "2", "-1", "-0", "1.0", "0.0", "0.5", "1e400", "1e-50", "16", "100", "101", "8192", "131072",
        "131073", "2147483647", "2147483648", "-2147483649", "4294967297", "9223372036854775807",
        "9223372036854775808", "-9223372036854775809", "18446744073709551615", "18446744073709551616", "129279",
        "129280",
    ];
    const WORDS: [&str; 16] = [
        "", "a", "stop", "é\u{1F600}", "a\\n\\\"b", "hello world", "<think>", "</think>", "\\u0000", "medium", "none",
        "max", "enabled", "<｜User｜>", " x", "Zebra",
    ];

    fn quoted(text: &str) -> String {
        format!("\"{text}\"")
    }
    fn word(r: &mut Random) -> String {
        quoted(r.pick(&WORDS))
    }
    fn list(items: Vec<String>) -> String {
        format!("[{}]", items.join(","))
    }

    // Any value.
    pub fn anything(r: &mut Random, depth: u64) -> String {
        match r.below(if depth > 2 { 7 } else { 9 }) {
            0 => "null".into(),
            1 | 2 => r.pick(&["true", "false"]).into(),
            3 | 4 => r.pick(&NUMBERS).into(),
            5 | 6 => word(r),
            7 => list((0..r.below(3)).map(|_| anything(r, depth + 1)).collect()),
            _ => {
                let names = ["type", "name", "include_usage", "effort", "thinking", "budget_tokens"];
                let fields = (0..r.below(3)).map(|_| format!("\"{}\":{}", r.pick(&names), anything(r, depth + 1)));
                format!("{{{}}}", fields.collect::<Vec<_>>().join(","))
            }
        }
    }

    fn content(r: &mut Random) -> String {
        if r.rarely(30) {
            return anything(r, 0);
        }
        if r.is() {
            return word(r);
        }
        let blocks = (0..r.below(4)).map(|_| match r.below(12) {
            0 => anything(r, 1),
            1 => format!("{{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":{}}}", word(r)),
            2 => {
                let input = format!("{{\"a\":{}}}", anything(r, 1));
                format!("{{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"go\",\"input\":{input}}}")
            }
            3 if r.rarely(3) => {
                let url = "data:image/png;base64,QUJD";
                format!("{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{url}\"}}}}")
            }
            4 => format!("{{\"type\":\"thinking\",\"thinking\":{}}}", word(r)),
            5 => "{\"type\":\"document\"}".into(),
            6 => {
                let inner = format!("[{{\"type\":\"text\",\"text\":{}}},{{\"type\":\"other\"}}]", word(r));
                format!("{{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":{inner}}}")
            }
            _ => format!("{{\"type\":\"text\",\"text\":{}}}", word(r)),
        });
        list(blocks.collect())
    }

    fn message(r: &mut Random) -> String {
        if r.rarely(150) {
            return anything(r, 0);
        }
        let role = r.pick(&["user", "user", "user", "assistant", "assistant", "tool", "system", "developer"]);
        let role = if r.rarely(60) { r.pick(&["Zebra", "", "latest_reminder"]) } else { role };
        let mut fields = vec![format!("\"role\":\"{role}\""), format!("\"content\":{}", content(r))];
        if role == "assistant" && r.rarely(3) {
            fields.push(format!("\"reasoning_content\":{}", word(r)));
        }
        if role == "assistant" && r.rarely(3) {
            let called = "{\"name\":\"go\",\"arguments\":\"{\\\"a\\\":1}\"}";
            fields.push(format!("\"tool_calls\":[{{\"id\":\"c1\",\"type\":\"function\",\"function\":{called}}}]"));
        }
        if role == "assistant" && r.rarely(8) {
            fields.push("\"wo_eos\":true".into());
        }
        if role == "tool" {
            fields.push("\"tool_call_id\":\"c1\"".into());
        }
        if r.rarely(30) {
            fields.push(format!("\"task\":\"{}\"", r.pick(&["action", "query", "title", "nothing"])));
        }
        if r.rarely(60) {
            fields.push("\"tools\":[{\"name\":\"go\",\"input_schema\":{}}]".into());
        }
        format!("{{{}}}", fields.join(","))
    }

    fn ids(r: &mut Random) -> String {
        let id = |r: &mut Random| match r.below(60) {
            0 => r.pick(&["-1", "129280", "1.0", "true", "\"a\"", "null", "300", "-0", "129279"]).to_string(),
            1 => anything(r, 1),
            2 => r.pick(&[0, 1, 128798, 128799, 128816]).to_string(),
            _ => (10 + r.below(256)).to_string(),
        };
        list((0..1 + r.below(8)).map(|_| id(r)).collect())
    }

    fn prompt(r: &mut Random) -> String {
        match r.below(12) {
            0 => anything(r, 0),
            1 => list((0..r.below(3)).map(|_| word(r)).collect()),
            2 => format!("[{}]", ids(r)),
            3..=6 => ids(r),
            7 => quoted("") ,
            _ => quoted(&format!("{}{}", r.pick(&WORDS), r.pick(&WORDS))),
        }
    }

    // A field with a value that it often has, or any other.
    fn add(r: &mut Random, fields: &mut Vec<String>, name: &str, often: &[&str]) {
        let value = if r.rarely(12) { anything(r, 1) } else { r.pick(often).to_string() };
        fields.push(format!("\"{name}\":{value}"));
    }

    // The fields that say how the answer is made.
    fn choices(r: &mut Random, fields: &mut Vec<String>) {
        let flags = ["true", "false", "null"];
        let all: [(&str, &[&str]); 23] = [
            ("stream", &["true", "true", "false", "null"]),
            ("temperature", &["0", "1", "0.7", "null", "0.0"]),
            ("top_p", &["1", "1.0", "0.9", "null"]),
            ("top_k", &["0", "-1", "5", "null"]),
            ("seed", &["7", "-7", "18446744073709551615", "null"]),
            ("max_tokens", &["1", "50", "3000", "200000", "null"]),
            ("max_completion_tokens", &["1", "50", "3000", "null"]),
            ("reasoning_effort", &["\"none\"", "\"low\"", "\"high\"", "\"max\"", "40", "0"]),
            ("enable_thinking", &flags),
            ("thinking", &["true", "false", "{\"type\":\"enabled\"}", "{\"type\":\"adaptive\"}"]),
            ("thinking", &["{\"type\":\"enabled\",\"budget_tokens\":9000}", "{\"type\":\"disabled\"}"]),
            ("chat_template_kwargs", &["{\"thinking\":false}", "{\"enable_thinking\":true}"]),
            ("output_config", &["{\"effort\":\"low\"}", "{\"effort\":\"none\"}", "{\"effort\":33}"]),
            ("ignore_eos", &flags),
            ("cache_salt", &["\"s1\"", "\"s2\"", "\"\"", "null"]),
            ("stop", &["\"END\"", "[\"a\",\"é\"]", "[]", "\"\"", "null"]),
            ("stop_sequences", &["[\"END\"]", "[\"a\",\"é\",\"\"]", "[]", "null"]),
            ("tools", &["[{\"type\":\"function\",\"function\":{\"name\":\"go\",\"parameters\":{}}}]", "[]", "null"]),
            ("tool_choice", &["\"auto\"", "\"none\"", "\"required\"", "{\"type\":\"any\"}"]),
            ("system", &["\"Be kind.\"", "[{\"type\":\"text\",\"text\":\"Hm\"}]"]),
            ("response_format", &["{\"type\":\"json_object\"}", "null"]),
            ("n", &["1", "1", "null", "2"]),
            ("best_of", &["1", "1", "null", "2"]),
        ];
        for _ in 0..r.below(6) {
            let (name, often) = all[r.below(all.len() as u64) as usize];
            add(r, fields, name, often);
        }
    }

    // The body for a path. Now and then it isn't JSON.
    pub fn body(r: &mut Random, path: &str) -> String {
        let mut fields = Vec::new();
        match path {
            "/v1/completions" => {
                fields.push(format!("\"prompt\":{}", prompt(r)));
                for _ in 0..r.below(4) {
                    let all: [(&str, &[&str]); 5] = [
                        ("echo", &["true", "true", "false", "null"]),
                        ("logprobs", &["0", "1", "false", "null", "5"]),
                        ("prompt_logprobs", &["0", "false", "null", "2"]),
                        ("stream_options", &["{\"include_usage\":true}", "{\"include_usage\":false}", "{}", "null"]),
                        ("add_special_tokens", &["true", "false", "null"]),
                    ];
                    let (name, often) = all[r.below(5) as usize];
                    add(r, &mut fields, name, often);
                }
                choices(r, &mut fields);
            }
            "/tokenize" => {
                fields.push(format!("\"prompt\":{}", if r.rarely(9) { anything(r, 0) } else { word(r) }));
                if r.is() {
                    add(r, &mut fields, "add_special_tokens", &["true", "false", "null"]);
                }
            }
            "/detokenize" => fields.push(format!("\"tokens\":{}", if r.rarely(9) { anything(r, 0) } else { ids(r) })),
            _ => {
                if !r.rarely(60) {
                    let count = if r.rarely(30) { 0 } else { 1 + r.below(4) };
                    fields.push(format!("\"messages\":{}", list((0..count).map(|_| message(r)).collect())));
                }
                choices(r, &mut fields);
            }
        }
        let mut text = format!("{{{}}}", fields.join(","));
        if r.rarely(40) {
            let mut at = r.below(text.len() as u64) as usize;
            while !text.is_char_boundary(at) {
                at -= 1;
            }
            text = if r.is() { text[..at].to_string() } else { format!("{}{}", &text[..at], r.pick(&["}", ",", "x"])) };
        }
        text
    }

    // A whole request. `most` of the time it is one that the server knows.
    pub fn request(r: &mut Random) -> String {
        const POSTS: [&str; 6] = [
            "/v1/chat/completions", "/v1/messages", "/v1/completions", "/v1/messages/count_tokens", "/tokenize",
            "/detokenize",
        ];
        const GETS: [&str; 6] = ["/health", "/health_generate", "/v1/models", "/metrics", "/", "/v1/model"];
        if r.rarely(25) {
            let path = if r.rarely(3) { r.pick(&POSTS) } else { r.pick(&GETS) };
            let method = r.pick(&["GET", "GET", "GET", "HEAD", "DELETE", "get"]);
            return format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        }
        let path = POSTS[r.below(12).min(r.below(6)) as usize];
        let body = body(r, path);
        let query = if r.rarely(20) { "?beta=true" } else { "" };
        let host = match r.below(40) {
            0 => "",
            1 => "Host: example.com\r\n",
            2 => "Host: 127.0.0.1:8000\r\n",
            3 => "Host:\r\n",
            _ => "Host: localhost\r\n",
        };
        format!("POST {path}{query} HTTP/1.1\r\n{host}Content-Length: {}\r\n\r\n{body}", body.len())
    }
}

// Answers, and an engine that makes them.
#[cfg(test)]
mod scripts {
    use super::*;
    use requests::Random;

    // An engine that makes the given steps for each request, and notes what it is asked.
    pub struct Script {
        pub steps: Mutex<Vec<StepResult>>,
        pub cached: u32,
        pub asked: Mutex<Option<(ffi::Ds41ReqParams, Vec<i32>, ffi::Ds41SubmitOpts)>>,
        // What it says instead of taking a request.
        pub refuses: Option<i32>,
        pub healthy: bool,
        pub most: usize,
    }

    impl EngineBackend for Script {
        fn max_model_len(&self) -> usize {
            self.most
        }
        fn is_healthy(&self) -> bool {
            self.healthy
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
            let prefix = ffi::Ds41PrefixInfo {
                kind: 1,
                reused_tokens: self.cached,
                prompt_tokens: prompt.len() as u32,
                reserved: 0,
            };
            // The original has no copy for them.
            let params = ffi::Ds41ReqParams { ..unsafe { std::ptr::read(params) } };
            *self.asked.lock().unwrap() = Some((params, prompt, opts));
            if let Some(code) = self.refuses {
                return Err(code);
            }
            let steps = std::mem::take(&mut *self.steps.lock().unwrap());
            let (sender, rx) = mpsc::sync_channel(steps.len() + 1);
            for step in steps {
                sender.send(step).unwrap();
            }
            Ok(StepRecv::Scripted { rx, finished: false, prefix: Some(prefix) })
        }
        fn metrics_snapshot(&self) -> ffi::Ds41Metrics {
            ffi::Ds41Metrics::default()
        }
    }

    impl Script {
        pub fn new(steps: Vec<StepResult>, cached: u32) -> Script {
            Script {
                steps: Mutex::new(steps), cached, asked: Mutex::new(None), refuses: None, healthy: true, most: 1 << 20,
            }
        }
    }

    const SCRAPS: [&str; 26] = [
        "<", "</", " ", "\n", "\n\n", "\r\n", "\t", "\"", "\\", "\u{0}", "\u{1f}", "\u{7f}", "é", "語", "🦀",
        "\u{10ffff}", "data: ", "{\"a\": [1, 2]}", "null", "word", "stop", "STOP", "END", "ab", "aab", "1",
    ];
    const CONTROLS: [(&str, i32); 3] = [("</think>", 128799), ("｜DSML｜", 128816), ("<think>", 128798)];

    pub fn words(random: &mut Random, most: u64) -> String {
        (0..random.below(most)).map(|_| random.pick(&SCRAPS)).collect()
    }

    // The tokens of a text: one for each byte, and those that stand for control words.
    pub fn add(tokens: &mut Vec<i32>, text: &str) {
        let mut rest = text;
        while !rest.is_empty() {
            if let Some((word, id)) = CONTROLS.iter().find(|(word, _)| rest.starts_with(word)) {
                tokens.push(*id);
                rest = &rest[word.len()..];
            } else {
                let size = rest.chars().next().unwrap().len_utf8();
                tokens.extend(rest[..size].bytes().map(|byte| byte as i32 + 10));
                rest = &rest[size..];
            }
        }
    }

    // An answer, as the model should write it or with a few tokens lost, doubled or put in.
    pub fn answer(random: &mut Random, thinks: bool) -> Vec<i32> {
        let mut tokens = Vec::new();
        if thinks {
            let text = words(random, 6);
            add(&mut tokens, &text);
            add(&mut tokens, "</think>");
        }
        for _ in 0..random.below(3) {
            let text = words(random, 5);
            add(&mut tokens, &text);
            add(&mut tokens, "\n\n<｜DSML｜ calls>\n");
            for _ in 0..random.below(3) {
                let name = random.pick(&["go", "read_file", "é", ""]);
                add(&mut tokens, &format!("<｜DSML｜ invoke name=\"{name}\">\n"));
                for at in 0..random.below(3) {
                    let is_text = random.is();
                    let value = match random.below(4) {
                        0 => random.pick(&["true", " 12 ", "[1, 2.50]", "{\"b\": null}", "\"x\"", "nul"]).to_string(),
                        _ => words(random, 5),
                    };
                    let start = format!("<｜DSML｜ parameter name=\"p{at}\" string=\"{is_text}\">");
                    add(&mut tokens, &format!("{start}{value}</｜DSML｜ parameter>\n"));
                }
                add(&mut tokens, "</｜DSML｜ invoke>\n");
            }
            add(&mut tokens, "</｜DSML｜ calls>");
        }
        let text = words(random, 6);
        add(&mut tokens, &text);
        if random.below(3) == 0 {
            for _ in 0..1 + random.below(3) {
                let at = random.below(tokens.len() as u64 + 1) as usize;
                match random.below(4) {
                    0 if at < tokens.len() => drop(tokens.remove(at)),
                    1 if at < tokens.len() => tokens.insert(at, tokens[at]),
                    2 => tokens.truncate(at),
                    _ => {
                        let token = random.pick(&[1, 5, 0, 300, 128799, 128816, 129269, 129279, 0x80 + 10, 0xf0 + 10]);
                        tokens.insert(at, token);
                    }
                }
            }
        }
        tokens
    }

    // The time that stands in the answers of both.
    pub fn timeless(answer: &[u8]) -> Vec<u8> {
        let name = b"\"created\":";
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
}
