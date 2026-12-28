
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

    /// The bits of what the engine draws with: the temperature, `top_p`, `top_k` and `min_p`. `take_filter` of
    /// `include/ds41_sampler.hpp`.
    pub fn taken(params: &crate::ffi::Ds41ReqParams, opts: &crate::ffi::Ds41SubmitOpts) -> [u32; 4] {
        let top_k = if params.top_k < 129280 { params.top_k.max(0) } else { 0 };
        if params.temperature <= 0.0 || top_k == 1 {
            return [0, 1.0_f32.to_bits(), 0, 0];
        }
        let temperature = params.temperature.max(2.0_f32.powi(-20));
        [temperature.to_bits(), params.top_p.to_bits(), top_k as u32, (opts.min_p + 0.0).to_bits()]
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
                let names = ["type", "name", "include_usage", "effort", "thinking", "budget_tokens", "thinking_mode"];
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
        let all: [(&str, &[&str]); 26] = [
            ("stream", &["true", "true", "false", "null"]),
            ("temperature", &["0", "1", "0.7", "null", "0.0", "1e-9"]),
            ("top_p", &["1", "1.0", "0.9", "null", "0.25", "1e-50"]),
            ("top_k", &["0", "-1", "5", "null", "1", "129280"]),
            ("min_p", &["0", "0.05", "1", "null", "-0.0", "1.5"]),
            ("seed", &["7", "-7", "18446744073709551615", "null"]),
            ("max_tokens", &["1", "50", "3000", "200000", "null"]),
            ("max_completion_tokens", &["1", "50", "3000", "null"]),
            ("reasoning_effort", &["\"none\"", "\"low\"", "\"high\"", "\"max\"", "40", "0"]),
            ("enable_thinking", &flags),
            ("thinking", &["true", "false", "{\"type\":\"enabled\"}", "{\"type\":\"adaptive\"}"]),
            ("thinking", &["{\"type\":\"enabled\",\"budget_tokens\":9000}", "{\"type\":\"disabled\"}"]),
            ("chat_template_kwargs", &["{\"thinking\":false}", "{\"enable_thinking\":true}"]),
            ("chat_template_kwargs", &["{\"thinking_mode\":\"chat\"}", "{\"thinking_mode\":\"thinking\"}", "{\"thinking\":{\"type\":\"disabled\"}}"]),
            ("thinking_mode", &["\"chat\"", "\"thinking\"", "null"]),
            ("stream_options", &["{\"include_usage\":true}", "{\"include_usage\":false}", "{}", "null", "{\"include_usage\":null}"]),
            ("output_config", &["{\"effort\":\"low\"}", "{\"effort\":\"none\"}", "{\"effort\":33}"]),
            ("ignore_eos", &flags),
            ("cache_salt", &["\"s1\"", "\"s2\"", "\"\"", "null"]),
            ("stop", &["\"END\"", "[\"a\",\"é\"]", "[]", "\"\"", "null"]),
            ("stop_sequences", &["[\"END\"]", "[\"a\",\"é\",\"\"]", "[]", "null"]),
            ("tools", &["[{\"type\":\"function\",\"function\":{\"name\":\"go\",\"parameters\":{}}}]", "[]", "null"]),
            ("tool_choice", &["\"auto\"", "\"none\"", "\"required\"", "{\"type\":\"any\"}"]),
            ("system", &["\"Be kind.\"", "[{\"type\":\"text\",\"text\":\"Hm\"}]"]),
            ("n", &["1", "1", "null", "2"]),
            ("best_of", &["1", "1", "null", "2"]),
        ];
        for _ in 0..r.below(6) {
            let (name, often) = all[r.below(all.len() as u64) as usize];
            add(r, fields, name, often);
        }
        if r.rarely(4) {
            let value = if r.rarely(12) { anything(r, 1) } else { chat_format(r) };
            fields.push(format!("\"response_format\":{value}"));
        }
    }

    // A schema that both can read, but for a few. `schema_diff.rs` has all kinds, and compares what they allow.
    fn schema(r: &mut Random, depth: u64) -> String {
        if r.rarely(60) {
            return r.pick(&["7", "[]", "{\"type\":\"text\"}", "{\"pattern\":\"a\"}", "{\"type\":\"string\",\"x\":1}", "true"]).into();
        }
        match r.below(if depth > 2 { 5 } else { 9 }) {
            0 => "{}".into(),
            1 => "{\"type\":\"string\",\"maxLength\":9}".into(),
            2 => "{\"type\":[\"integer\",\"null\"],\"description\":\"é \\\"n\\\" \\n<think>\"}".into(),
            3 => "{\"enum\":[\"a\",\"b\\u00e9\",1,null]}".into(),
            4 => "{\"type\":\"boolean\",\"title\":\"<｜User｜>\"}".into(),
            5 | 6 => format!("{{\"type\":\"array\",\"items\":{},\"minItems\":{}}}", schema(r, depth + 1), r.below(3)),
            _ => {
                let names = ["a", "né", "type", "x y"];
                let count = r.below(4) as usize;
                let parts: Vec<String> =
                    names[..count].iter().map(|name| format!("\"{name}\":{}", schema(r, depth + 1))).collect();
                let wanted: Vec<String> = names[..count].iter().filter(|_| r.is()).map(|name| quoted(name)).collect();
                let more = r.pick(&["", ",\"additionalProperties\":false", ",\"additionalProperties\":true"]);
                let parts = parts.join(",");
                format!("{{\"type\":\"object\",\"properties\":{{{parts}}},\"required\":[{}]{more}}}", wanted.join(","))
            }
        }
    }

    // What says so in `/v1/chat/completions`, and in `text.format` of `/v1/responses`.
    pub fn chat_format(r: &mut Random) -> String {
        match r.below(12) {
            0 => "null".into(),
            1 | 2 => "{\"type\":\"text\"}".into(),
            3 | 4 => "{\"type\":\"json_object\"}".into(),
            5 if r.is() => format!("{{\"type\":\"json_schema\",{}}}", inside(r)),
            _ => format!("{{\"type\":\"json_schema\",\"json_schema\":{{{}}}}}", inside(r)),
        }
    }
    pub fn talk_format(r: &mut Random) -> String {
        match r.below(12) {
            0 => "null".into(),
            1 | 2 => "{\"type\":\"text\"}".into(),
            3 | 4 => "{\"type\":\"json_object\"}".into(),
            5 if r.is() => format!("{{\"type\":\"json_schema\",\"json_schema\":{{{}}}}}", inside(r)),
            _ => format!("{{\"type\":\"json_schema\",{}}}", inside(r)),
        }
    }
    fn inside(r: &mut Random) -> String {
        let mut fields = vec![format!("\"schema\":{}", schema(r, 0))];
        if !r.rarely(25) {
            fields.insert(0, format!("\"name\":{}", r.pick(&["\"it\"", "\"it\"", "\"a-b_9\"", "\"it\"", "\"\"", "7"])));
        }
        for (name, values) in [("strict", ["true", "false", "null", "1"]), ("description", ["\"d\"", "\"\"", "null", "2"])] {
            if r.rarely(4) {
                let most = if r.rarely(9) { 4 } else { 3 };
                fields.push(format!("\"{name}\":{}", values[r.below(most) as usize]));
            }
        }
        if r.rarely(60) {
            fields.push("\"more\":1".into());
        }
        fields.join(",")
    }

    // Whether the original says what is wrong with a schema or a format, and ours that it is wrong. The original has some
    // sixty reasons for that.
    pub fn is_wrong_form(ours: &str, theirs: &str) -> bool {
        const OURS: &str = "Expected 'text', 'json_object', or 'json_schema' with a name and a schema that this server can hold an answer to";
        ["\"param\":\"response_format\"", "\"param\":\"text.format\""].iter().any(|param| {
            [ours, theirs].iter().all(|said| said.starts_with("HTTP/1.1 400 ") && said.contains(param)) && ours.contains(OURS)
        })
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
        const GETS: [&str; 16] = [
            "/health", "/health_generate", "/v1/models", "/metrics", "/", "/v1/model", "/v1", "/v1/", "/v1?a=/v1/models", "/v10",
            "/v1/models/a", "/v1/models?a", "/v1/messages/", "/v1/messages/batches", "/v1/messages2", "/v1/chat/completions/a",
        ];
        if r.rarely(12) {
            let path = if r.rarely(3) { r.pick(&POSTS) } else { r.pick(&GETS) };
            let method = r.pick(&["GET", "GET", "GET", "HEAD", "HEAD", "POST", "OPTIONS", "DELETE", "get", "head", "HEADS"]);
            let host = r.pick(&["Host: localhost\r\n", "Host: localhost\r\n", "Host: example.com\r\n", ""]);
            return format!("{method} {path} HTTP/1.1\r\n{host}\r\n");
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

// Random requests for `/v1/responses`.
#[cfg(test)]
mod talks {
    use super::requests::{anything, talk_format, Random};

    const TEXTS: [&str; 14] = [
        "", "a", "Hello.", "é\u{1F600}", "a\\n\\\"b", "</think>", "<｜User｜>", " x ", "\\u0000", "{}", "<｜DSML｜ calls>",
        "\\ud83e\\udd80", "語", "word",
    ];

    fn quoted(text: &str) -> String {
        format!("\"{text}\"")
    }
    fn text(r: &mut Random) -> String {
        quoted(r.pick(&TEXTS))
    }
    fn list(items: Vec<String>) -> String {
        format!("[{}]", items.join(","))
    }
    fn object(fields: Vec<(&str, String)>, r: &mut Random) -> String {
        let mut out = Vec::new();
        for (name, value) in fields {
            match r.below(400) {
                0 => {}
                1 => out.push(format!("\"{name}\":{}", anything(r, 1))),
                2 => out.push(format!("\"{name}\":null")),
                3 => out.push(format!("\"{name}\":{value},\"{name}\":{}", anything(r, 1))),
                4 => out.push(format!("\"{name}\":{value},\"more\":{}", anything(r, 1))),
                _ => out.push(format!("\"{name}\":{value}")),
            }
        }
        format!("{{{}}}", out.join(","))
    }

    // Pictures of a few bytes that begin like a JPEG. One that goes on with `bad` can't be read.
    fn picture(r: &mut Random) -> String {
        const LETTERS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut code = if r.rarely(30) { "" } else if r.rarely(12) { "/9j/YmFk" } else { "/9j/" }.to_string();
        (0..4 * (1 + r.below(3))).for_each(|_| code.push(LETTERS[r.below(64) as usize] as char));
        match r.below(40) {
            0 => code.pop().map(|_| ()).unwrap(),
            1 => code.push_str("===="),
            2 => code.clear(),
            3 => code.insert(1, '!'),
            _ => {}
        }
        match r.below(50) {
            0 => "https://example.com/a.png".into(),
            1 => format!("data:image/gif;base64,{code}"),
            2 => format!("data:image/png,{code}"),
            3 => String::new(),
            n if n < 20 => format!("data:image/jpeg;base64,{code}"),
            _ => format!("data:image/png;base64,{code}"),
        }
    }

    fn part(r: &mut Random, shows: bool) -> String {
        if r.rarely(150) {
            return anything(r, 1);
        }
        let kind = match r.below(if shows { 12 } else { 8 }) {
            0 => "refusal",
            1 => "text",
            2 | 3 => "output_text",
            4 if r.rarely(9) => r.pick(&["input_image", "input_file", "summary_text", ""]),
            4..=7 => "input_text",
            _ => "input_image",
        };
        let mut fields = vec![("type", quoted(kind))];
        match kind {
            "input_image" => {
                fields.push(if r.rarely(40) { ("file_id", quoted("f1")) } else { ("image_url", quoted(&picture(r))) });
                if r.rarely(4) {
                    fields.push(("detail", r.pick(&["\"auto\"", "\"high\"", "null", "7"]).into()));
                }
            }
            "refusal" => fields.push(("refusal", text(r))),
            _ => fields.push(("text", text(r))),
        }
        object(fields, r)
    }

    fn content(r: &mut Random, shows: bool) -> String {
        match r.below(100) {
            0 => anything(r, 0),
            n if n < 50 => text(r),
            _ => list((0..r.below(4)).map(|_| part(r, shows)).collect()),
        }
    }

    fn thoughts(r: &mut Random) -> String {
        if r.rarely(60) {
            return anything(r, 0);
        }
        let one = |r: &mut Random| {
            let name = if r.rarely(12) { "words" } else { "text" };
            object(vec![("type", quoted("summary_text")), (name, text(r))], r)
        };
        list((0..r.below(3)).map(|_| one(r)).collect())
    }

    const ARGUMENTS: [&str; 12] = [
        "{}", "", " \\n", "{\\\"a\\\":1}", "{\\\"a\\\":\\\"b\\\",\\\"c\\\":[1,2.50,null]}",
        "{\\\"a\\\":{\\\"b\\\":\\\"é\\\"}}",
        "{\\\"a\\\":1,\\\"a\\\":2}", "{\\\"a\\\":true}", "{\\\"e\\\":1e5,\\\"f\\\":\\\"\\\"}", "[1]", "{", "7",
    ];

    // `calls` are the names of the calls so far. An answer mostly has one of them.
    pub fn item(r: &mut Random, calls: &mut Vec<String>) -> String {
        if r.rarely(300) {
            return anything(r, 0);
        }
        let mut fields = Vec::new();
        match r.below(20) {
            0..=8 => {
                let role = r.pick(&["user", "user", "user", "assistant", "assistant", "system", "developer"]);
                let role = if r.rarely(150) { r.pick(&["tool", "", "User"]) } else { role };
                if r.is() {
                    fields.push(("type", quoted("message")));
                }
                fields.push(("role", quoted(role)));
                fields.push(("content", content(r, role == "user")));
                if r.rarely(6) {
                    fields.push(("status", quoted("completed")));
                }
            }
            9..=11 => {
                fields.push(("type", quoted("reasoning")));
                if r.is() {
                    fields.push(("content", thoughts(r)));
                }
                fields.push(("summary", thoughts(r)));
                if r.rarely(20) {
                    fields.push(("encrypted_content", r.pick(&["\"abc\"", "null"]).into()));
                }
            }
            12..=15 => {
                let custom = r.rarely(3);
                let id = format!("call_{}", r.below(1 << 20));
                let again = r.rarely(12) && !calls.is_empty();
                let id = if again { calls[r.below(calls.len() as u64) as usize].clone() } else { id };
                let id = if r.rarely(200) { String::new() } else { id };
                calls.push(id.clone());
                fields.push(("type", quoted(if custom { "custom_tool_call" } else { "function_call" })));
                fields.push(("call_id", quoted(&id)));
                fields.push(("name", quoted(if r.rarely(200) { "" } else { r.pick(&["go", "look", "é b"]) })));
                if custom {
                    fields.push(("input", text(r)));
                } else {
                    let few = if r.rarely(60) { 12 } else { 9 };
                    fields.push(("arguments", quoted(ARGUMENTS[r.below(few) as usize])));
                }
                if r.rarely(100) {
                    fields.push(("namespace", text(r)));
                }
            }
            _ if calls.is_empty() => {
                fields.push(("type", quoted("message")));
                fields.push(("role", quoted("user")));
                fields.push(("content", text(r)));
            }
            _ => {
                let kind = if r.rarely(3) { "custom_tool_call_output" } else { "function_call_output" };
                let kind = if r.rarely(200) { r.pick(&["web_search_call", "item_reference", ""]) } else { kind };
                let id = calls[r.below(calls.len() as u64) as usize].clone();
                let id = if r.rarely(200) { "call_none".into() } else { id };
                fields.push(("type", quoted(kind)));
                fields.push(("call_id", quoted(&id)));
                fields.push(("output", content(r, true)));
            }
        }
        // The names of the fields may come in any order.
        if r.rarely(3) {
            fields.reverse();
        }
        object(fields, r)
    }

    fn tool(r: &mut Random, name: &str) -> String {
        if r.rarely(300) {
            return anything(r, 0);
        }
        let custom = r.rarely(3);
        let kind = if custom { "custom" } else { "function" };
        let kind = if r.rarely(100) { r.pick(&["web_search", "", "mcp"]) } else { kind };
        let mut fields = vec![("type", quoted(kind)), ("name", quoted(name))];
        if r.is() {
            fields.push(("description", if r.rarely(9) { "\"\"".into() } else { text(r) }));
        }
        if custom {
            let format = match r.below(12) {
                0..=3 => None,
                4..=6 => Some("{\"type\":\"text\"}".to_string()),
                7 => Some("null".to_string()),
                8 if r.rarely(4) => Some("{\"type\":\"grammar\",\"syntax\":\"lark\"}".to_string()),
                _ => {
                    let syntax = r.pick(&["lark", "regex"]);
                    Some(format!("{{\"type\":\"grammar\",\"syntax\":\"{syntax}\",\"definition\":{}}}", text(r)))
                }
            };
            fields.extend(format.map(|it| ("format", it)));
        } else {
            let schemas = [
                "{}", "null", "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}}}", "{\"b\":1.50}",
            ];
            if !r.rarely(5) {
                fields.push(("parameters", r.pick(&schemas).into()));
            }
            if r.is() {
                fields.push(("strict", r.pick(&["true", "false", "null", "7"]).into()));
            }
        }
        if r.rarely(60) {
            fields.push(("defer_loading", r.pick(&["true", "false", "null"]).into()));
        }
        object(fields, r)
    }

    // The body of a request. `calls` are the names of the calls in the earlier responses.
    pub fn body(r: &mut Random, calls: &mut Vec<String>, previous: Option<&str>) -> String {
        const EFFORTS: [&str; 8] = [
            "{\"effort\":\"low\"}", "{\"effort\":\"none\",\"summary\":\"auto\"}", "{\"effort\":40}",
            "{\"summary\":\"auto\"}", "{}",
            "{\"generate_summary\":null,\"effort\":\"max\"}", "{\"effort\":\"minimal\",\"other\":false}",
            "{\"effort\":101}",
        ];
        const ALL: [(&str, &[&str]); 31] = [
            ("model", &["\"deepseek\"", "\"\"", "null"]),
            ("instructions", &["\"Be kind.\"", "\"\"", "null", "\"a\\nb\""]),
            ("stream", &["true", "false", "null"]),
            ("store", &["false", "false", "true", "null"]),
            ("parallel_tool_calls", &["true", "false", "null"]),
            ("background", &["false", "null", "false", "false", "true"]),
            ("max_output_tokens", &["1", "50", "9223372036854775807", "null", "007", "3000", "16"]),
            ("max_output_tokens", &["0", "1.0", "9223372036854775808", "-1", "1e3"]),
            ("temperature", &["0", "1", "0.7", "null", "1.0", "0.123456789", "2"]),
            ("temperature", &["-1", "3", "1e999", "\"1\"", "0.0001"]),
            ("top_p", &["1", "0.9", "null", "0.25", "5e-1"]),
            ("top_k", &["1", "5", "0", "null"]),
            ("seed", &["7", "18446744073709551615", "null", "-1", "1.5"]),
            ("metadata", &["{}", "{\"a\":\"b\"}", "null", "{\"é\":\"語\",\"x\":\"\"}"]),
            ("metadata", &["{\"a\":1}", "[]", "{\"a\":null}"]),
            ("reasoning", &EFFORTS),
            ("reasoning", &EFFORTS),
            ("text", &["{\"format\":{\"type\":\"text\"}}", "{\"verbosity\":\"medium\"}", "{}", "{\"format\":null}"]),
            ("text", &["{\"format\":{\"type\":\"json_object\"}}", "{\"verbosity\":\"low\"}", "{\"x\":1}"]),
            ("truncation", &["\"disabled\"", "null", "\"disabled\"", "\"auto\""]),
            ("include", &["[]", "[\"reasoning.encrypted_content\"]", "null"]),
            ("include", &["[\"reasoning.encrypted_content\",\"reasoning.encrypted_content\"]", "[\"x\"]", "[7]", "{}"]),
            ("service_tier", &["\"auto\"", "\"default\"", "null", "\"auto\"", "\"flex\""]),
            ("stream_options", &["{}", "null", "{\"include_obfuscation\":false}", "{\"include_obfuscation\":true}"]),
            ("top_logprobs", &["0", "0.0", "-0", "null", "0e5", "1", "1e-400"]),
            ("user", &["\"u\"", "7", "null"]),
            ("safety_identifier", &["\"s\""]),
            ("prompt_cache_key", &["\"k\"", "{}"]),
            ("client_metadata", &["{\"a\":[1]}"]),
            ("conversation", &["null", "null", "\"c\""]),
            ("max_tool_calls", &["null", "null", "3"]),
        ];
        let mut fields = Vec::new();
        let count = r.below(8);
        let input = match r.below(30) {
            0 => anything(r, 0),
            1 => "[]".into(),
            n if n < 7 => text(r),
            _ => list((0..count).map(|_| item(r, calls)).collect()),
        };
        fields.push(("input", input));
        if let Some(id) = previous {
            fields.push(("previous_response_id", quoted(id)));
        }
        for _ in 0..r.below(6) {
            let (name, values) = r.pick(&ALL);
            fields.push((name, r.pick(values).into()));
        }
        if r.rarely(4) {
            let format = if r.rarely(12) { anything(r, 1) } else { talk_format(r) };
            fields.push(("text", format!("{{\"format\":{format}}}")));
        }
        let names = ["go", "look", "é b", "patch", "go"];
        let most = if r.rarely(15) { 6 } else { 5 };
        let many = r.below(most);
        if r.is() {
            fields.push(("tools", list((0..many).map(|at| tool(r, names[at as usize])).collect())));
        }
        if r.rarely(3) {
            let choice = match r.below(12) {
                0 => anything(r, 0),
                1..=5 => r.pick(&["\"auto\"", "\"none\"", "\"required\"", "\"any\"", "null"]).into(),
                _ => {
                    let kind = r.pick(&["function", "function", "function", "custom", "custom", "mcp"]);
                    format!("{{\"type\":\"{kind}\",\"name\":\"{}\"}}", r.pick(&names))
                }
            };
            fields.push(("tool_choice", choice));
        }
        if r.rarely(30) {
            // At the limits of `metadata`.
            let (pairs, key, value) = (r.pick(&[1, 16, 17]), r.pick(&[60, 61, 62]), r.pick(&[511, 512, 513]));
            let (key, value) = ("é".repeat(key), "語".repeat(value));
            let pairs = (0..pairs).map(|at| format!("\"{key}{at:3}\":\"{value}\"")).collect::<Vec<_>>();
            fields.push(("metadata", format!("{{{}}}", pairs.join(","))));
        }
        if r.is() {
            fields.reverse();
        }
        if r.rarely(80) {
            fields.push((r.pick(&["prompt", "context_management", "n", "é'", "Input"]), "\"x\"".into()));
        }
        let mut out = object(fields, r);
        if r.rarely(60) {
            let mut at = r.below(out.len() as u64) as usize;
            while !out.is_char_boundary(at) {
                at -= 1;
            }
            out = if r.is() { out[..at].to_string() } else { format!("{}{}", &out[..at], r.pick(&["}", ",", "x"])) };
        }
        out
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
        // If the answer has to follow a schema: after which token, or at once.
        pub held: Mutex<Option<Option<u32>>>,
        // What it says instead of taking a request.
        pub refuses: Option<i32>,
        pub healthy: bool,
        pub most: usize,
    }

    impl EngineBackend for Script {
        // As with an engine of v0.20.2 (`DS41_CAP_TOKEN_FILTER`).
        fn token_filters(&self) -> bool {
            true
        }
        fn max_model_len(&self) -> usize {
            self.most
        }
        fn is_healthy(&self) -> bool {
            self.healthy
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
                steps: Mutex::new(steps), cached, asked: Mutex::new(None), held: Mutex::new(None), refuses: None, healthy: true,
                most: 1 << 20,
            }
        }
        // As two numbers: 0, 1 if the answer follows a schema from the start, or 2 and the token before it.
        pub fn holds(&self) -> [u32; 2] {
            match *self.held.lock().unwrap() {
                None => [0, 0],
                Some(None) => [1, 0],
                Some(Some(token)) => [2, token],
            }
        }
    }

    // The end of an answer in the original's records, and what is reserved there: 5 is for a schema that can't go on.
    pub fn end_of(code: u8) -> (u8, u8) {
        if code == 5 { (4, FAULT_CAUSE_GRAMMAR) } else { (code, 0) }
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
