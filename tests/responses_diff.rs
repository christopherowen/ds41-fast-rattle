
// Compares `responses` with the server that it replaces, by way of the program `responses_run`. This file goes to the
// end of the original's responses.rs, and requests.rs to that of its main.rs. DS41 is a checkout of ds41-fast at the
// commit in upstreams.json. In an empty folder:
//   cp $DS41/front/src/* .
//   cat $RATTLE/tests/requests.rs >> main.rs
//   cat $RATTLE/tests/responses_diff.rs >> responses.rs
//   rustc --edition 2021 --test -O main.rs -o diff
//   COUNT=100000 SEED=1 PROGRAM=./responses_run ./diff compares --nocapture
//
// Both read the same requests, with the same earlier responses. Either both say the same about what is wrong, or both
// have read the same.
#[cfg(test)]
mod compares {
    use super::*;
    use crate::requests::{is_wrong_form, Random};
    use crate::talks::{body, item};
    use std::collections::HashMap;
    use std::ffi::{c_int, c_uchar};
    use std::process::{Command, Stdio};

    // Pictures that need no decoder: their pixels come from the bytes of the file. After the first three, `bad` says
    // that it is broken.
    #[no_mangle]
    extern "C" fn ds41_img_info(raw: *const c_uchar, len: c_int, w: *mut c_int, h: *mut c_int, _: usize) -> c_int {
        let raw = unsafe { std::slice::from_raw_parts(raw, len as usize) };
        unsafe { (*w, *h) = (56, 56) };
        c_int::from(!raw[3..].starts_with(b"bad"))
    }

    #[no_mangle]
    extern "C" fn ds41_img_decode_rgb(
        raw: *const c_uchar,
        len: c_int,
        to: *mut c_uchar,
        w: c_int,
        h: c_int,
        _: usize,
    ) -> c_int {
        let raw = unsafe { std::slice::from_raw_parts(raw, len as usize) };
        let to = unsafe { std::slice::from_raw_parts_mut(to, (w * h * 3) as usize) };
        for (at, to) in to.iter_mut().enumerate() {
            *to = raw[at % raw.len()] ^ raw.len() as u8;
        }
        1
    }

    // What the original says of a picture, if it is broken.
    fn wrong_with(raw: &[u8]) -> Option<&'static str> {
        match raw {
            [] => Some("empty image data"),
            [0xff, 0xd8, 0xff, b'b', b'a', b'd', ..] => Some("failed to parse PNG/JPEG header"),
            [0xff, 0xd8, 0xff, ..] => None,
            _ => Some("image bytes are neither valid PNG nor valid JPEG"),
        }
    }

    fn is_broken(said: &str) -> bool {
        [&b""[..], b"\xff\xd8\xffbad", b"none"].iter().any(|raw| said.contains(wrong_with(raw).unwrap()))
    }

    fn put(out: &mut Vec<u8>, number: usize) {
        out.extend_from_slice(&(number as u32).to_le_bytes());
    }

    fn put_text(out: &mut Vec<u8>, text: &str) {
        put(out, text.len());
        out.extend_from_slice(text.as_bytes());
    }

    fn put_texts<'a>(out: &mut Vec<u8>, texts: impl ExactSizeIterator<Item = &'a String>) {
        put(out, texts.len());
        texts.for_each(|text| put_text(out, text));
    }

    fn put_optional(out: &mut Vec<u8>, text: &Option<String>) {
        put(out, usize::from(text.is_some()));
        text.iter().for_each(|text| put_text(out, text));
    }

    fn put_blocks(out: &mut Vec<u8>, blocks: &[ContentBlock]) {
        put(out, blocks.len());
        for block in blocks {
            match block {
                ContentBlock::Text(text) => {
                    put(out, 0);
                    put_text(out, text);
                }
                ContentBlock::Tools { schemas, instruction } => {
                    put(out, 1);
                    put_text(out, schemas);
                    put_text(out, instruction);
                }
                ContentBlock::ResponseFormat(text) => {
                    put(out, 2);
                    put_text(out, text);
                }
                ContentBlock::Image(at) => {
                    put(out, 3);
                    put(out, *at);
                }
                ContentBlock::ToolResult { id, blocks } => {
                    put(out, 4);
                    put_text(out, id);
                    put_blocks(out, blocks);
                }
                ContentBlock::Unsupported(kind) => {
                    put(out, 5);
                    put_text(out, kind);
                }
            }
        }
    }

    fn put_message(out: &mut Vec<u8>, message: &ChatMessage) {
        put_text(out, &message.role);
        put_blocks(out, &message.blocks);
        put_optional(out, &message.reasoning);
        put(out, message.tool_calls.len());
        for call in &message.tool_calls {
            put_text(out, &call.name);
            put(out, call.params.len());
            for param in &call.params {
                put_text(out, &param.name);
                put(out, usize::from(param.is_string));
                put_text(out, &param.value);
            }
        }
        put_texts(out, message.tool_call_ids.iter());
        put_text(out, &message.tool_call_id);
        put(out, usize::from(message.has_tools));
        put_optional(out, &message.task);
        put(out, usize::from(message.wo_eos));
    }

    struct Case {
        body: String,
        earlier: Vec<String>,
        sees: bool,
        keeps: bool,
    }

    enum Theirs {
        // What the client is told.
        Says(String),
        // The numbers for the drawing of tokens are wrong. `intake` is compared for what is told then.
        Numbers,
        Reads(Request, ffi::Ds41ReqParams, Talk),
    }

    // Of a `Conversation`, what is compared.
    struct Talk {
        messages: Vec<ChatMessage>,
        images: Vec<vision::PreparedImage>,
        ignored_detail: bool,
    }

    // `prepare`, up to the prompt.
    fn theirs(case: &Case, earlier: &[JsonVal]) -> Theirs {
        let root = match parse_json(&case.body) {
            Ok(root) => root,
            Err(e) => {
                let message = format!("Invalid JSON: {e}");
                let said = error("400 Bad Request", "invalid_request_error", None, Some("invalid_json"), &message);
                return Theirs::Says(said);
            }
        };
        let request = match parse_request(once(root), case.keeps) {
            Ok(request) => request,
            Err(said) => return Theirs::Says(said),
        };
        let Ok(params) = crate::parse_chat_req_params(&request.chat, 1) else { return Theirs::Numbers };
        let mut items: Vec<&JsonVal> = earlier.iter().collect();
        items.extend(request.input.iter());
        let preparing = vision::Preparing::new(&|| false, 0);
        let talk = match build_conversation(items, earlier.len(), &request, case.sees, &preparing) {
            Ok(Conversation { messages, images, ignored_detail, .. }) => Talk { messages, images, ignored_detail },
            Err(said) => return Theirs::Says(said),
        };
        Theirs::Reads(request, params, talk)
    }

    // Ours has each name once in an object, with its last value. The original keeps all.
    fn once(value: JsonVal) -> JsonVal {
        match value {
            JsonVal::Arr(items) => JsonVal::Arr(items.into_iter().map(once).collect()),
            JsonVal::Obj(entries) => {
                let mut out: Vec<(String, JsonVal)> = Vec::new();
                for (name, value) in entries {
                    match out.iter_mut().find(|(known, _)| *known == name) {
                        Some((_, old)) => *old = once(value),
                        None => out.push((name, once(value))),
                    }
                }
                JsonVal::Obj(out)
            }
            value => value,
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
        fn frames(&mut self) -> Vec<&'a [u8]> {
            (0..self.number()).map(|_| self.frame()).collect()
        }
    }

    fn source_of(raw: &[u8]) -> [u8; 32] {
        const LETTERS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut url = "data:image/png;base64,".to_string();
        for three in raw.chunks(3) {
            let all = three.iter().chain([0, 0].iter()).take(3).fold(0, |all, c| all << 8 | *c as usize);
            for at in 0..4 {
                let letter = LETTERS[all >> (18 - 6 * at) & 63] as char;
                url.push(if at > three.len() { '=' } else { letter });
            }
        }
        let item = obj([("type", s("image_url")), ("image_url", s(url))]);
        crate::parse_image_block_to_prepared(&item, &vision::Preparing::new(&|| false, 0)).unwrap_or_else(|e| panic!("{e}")).source_id
    }

    // Whether the answer is the same, and which kind it is.
    fn check(case: &Case, earlier: &[JsonVal], ours: &[u8]) -> Result<&'static str, String> {
        let mut reader = Reader(ours);
        let code = reader.number();
        let (request, params, talk) = match theirs(case, earlier) {
            Theirs::Numbers => return if code == 2 { Ok("wrong numbers") } else { Err("wrong numbers".into()) },
            Theirs::Says(said) if is_broken(&said) => {
                // Ours reads the pictures later. It then says the same about this one, unless something else is wrong.
                if code != 1 {
                    return Ok("broken pictures and more");
                }
                let (pictures, places) = (reader.frames(), reader.frames());
                let at = pictures.iter().position(|raw| wrong_with(raw).is_some()).ok_or("no broken picture")?;
                let wanted = invalid(std::str::from_utf8(places[at]).unwrap(), wrong_with(pictures[at]).unwrap());
                return if wanted == said { Ok("broken pictures") } else { Err(format!("{wanted}\n{said}")) };
            }
            Theirs::Says(said) => {
                let ours = if code == 0 { reader.frame() } else { b"" };
                if is_wrong_form(&String::from_utf8_lossy(ours), &said) {
                    return Ok("wrong forms");
                }
                let same = ours == said.as_bytes();
                let kind = if said.contains("previous_response_id") { "refused for earlier items" } else { "refused" };
                return if same { Ok(kind) } else { Err(said) };
            }
            Theirs::Reads(request, params, talk) => (request, params, talk),
        };
        if code != 1 {
            return Err(format!("read: {:?}", talk.messages));
        }
        let (pictures, places) = (reader.frames(), reader.frames());
        let shown: Vec<usize> = (0..reader.number()).map(|_| reader.number()).collect();
        if places.len() != pictures.len() || shown.len() != talk.images.len() {
            return Err(format!("{} pictures", talk.images.len()));
        }
        for (at, image) in shown.iter().zip(&talk.images) {
            if source_of(pictures[*at]) != image.source_id {
                return Err("another picture".into());
            }
        }
        // The original writes the numbers as `f32`s, and ours as they came.
        let mut out = Vec::new();
        put(&mut out, usize::from(talk.ignored_detail));
        put(&mut out, talk.messages.len());
        talk.messages.iter().for_each(|message| put_message(&mut out, message));
        let same = reader.0.starts_with(&out);
        if !same {
            return Err(format!("messages: {:?}", talk.messages));
        }
        reader.0 = &reader.0[out.len()..];
        for number in [params.temperature, params.top_p] {
            let text = std::str::from_utf8(reader.frame()).unwrap();
            if text.parse::<f64>().unwrap() as f32 != number {
                return Err(format!("{number} and not {text}"));
            }
        }
        let mut out = Vec::new();
        put(&mut out, usize::from(request.stream));
        put(&mut out, usize::from(request.store));
        put(&mut out, usize::from(request.parallel_tool_calls));
        put_optional(&mut out, &request.instructions);
        put_optional(&mut out, &request.previous);
        // The original has a set. The order is that of the tools.
        let JsonVal::Arr(tools) = &request.tools else { unreachable!() };
        let names: Vec<String> = tools.iter().filter_map(|tool| str_field(tool, "name")).map(String::from).collect();
        let custom: Vec<&String> = names.iter().filter(|name| request.custom_tools.contains(*name)).collect();
        put_texts(&mut out, custom.into_iter());
        put_text(&mut out, &request.metadata.to_json_string());
        put_text(&mut out, &request.effort.as_deref().map_or("null".into(), js));
        put_text(&mut out, &request.tool_choice.to_json_string());
        put_text(&mut out, &request.tools.to_json_string());
        put_texts(&mut out, request.ignored.iter());
        put_texts(&mut out, request.advisory.iter());
        put_text(&mut out, &request.text_format.to_json_string());
        // What the model is told of the schema. `schema_diff.rs` compares what it allows.
        put_optional(&mut out, &request.compiled_schema.as_ref().map(|schema| schema.prompt_repr().to_string()));
        let read = reader.0;
        if !read.starts_with(&out) {
            return Err(format!("request: {}", String::from_utf8_lossy(&out)));
        }
        reader.0 = &read[out.len()..];
        // The fields for `/v1/chat/completions` have another order.
        let chat = parse_json(std::str::from_utf8(reader.frame()).unwrap()).unwrap();
        let (JsonVal::Obj(ours), JsonVal::Obj(theirs)) = (chat, request.chat) else { unreachable!() };
        let written = |it: &(String, JsonVal)| (it.0.clone(), it.1.to_json_string());
        let mut theirs: Vec<_> = theirs.iter().map(written).collect();
        let mut ours: Vec<_> = ours.iter().map(written).collect();
        (ours.sort(), theirs.sort());
        if ours != theirs {
            return Err(format!("fields: {theirs:?}\n  and not {ours:?}"));
        }
        Ok(match (talk.images.len(), earlier.len()) {
            _ if request.compiled_schema.is_some() => "read with a schema",
            (0, 0) => "read",
            (0, _) => "read with earlier items",
            _ => "read with pictures",
        })
    }

    // The answers that need no engine: the program's orders, and what the original says.
    fn answers(r: &mut Random, store: &ResponseStore, input: &mut Vec<u8>) -> Vec<u8> {
        let tokenizer = BpeTokenizer1214::builtin_fallback();
        let engine = crate::scripts::Script::new(Vec::new(), 0);
        let mut wanted = Vec::new();
        for at in 0..200 {
            let id = match r.below(4) {
                0 => format!("{}{at}", r.pick(&["é", "\"", "a\\b", "%20", "resp_", "<b>", "'", "\u{1}"])),
                _ => format!("resp_{:032x}", (r.next() as u128) << 64 | r.next() as u128),
            };
            let body = format!("{{\"id\":{},\"at\":{at}}}", js(&id));
            let is_there = r.is();
            if is_there {
                store.insert(&id, Arc::from(body.as_str()), History::default().append(vec![JsonVal::Null]));
            }
            let nowhere = r.pick(&["PUT", "GET", "PATCH", "get", "POST"]);
            let (order, method, path) = match r.below(5) {
                0 => (if is_there { 6 } else { 1 }, "GET", format!("/{id}")),
                1 => (if is_there { 2 } else { 1 }, "DELETE", format!("/{id}")),
                2 => (if is_there { 3 } else { 1 }, "POST", format!("/{id}/cancel")),
                3 => (4, "GET", format!("/{id}?stream=true")),
                _ => (5, nowhere, format!("/{id}/input_items")),
            };
            put(input, order);
            put_text(input, match order {
                6 => &body,
                5 => method,
                _ => &id,
            });
            put_text(input, &format!("{ROUTE}{path}"));
            let mut out: Vec<u8> = Vec::new();
            let req = format!("{method} {ROUTE}{path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
            assert!(serve(&engine, &tokenizer, store, false, req, &mut out, &|| false).is_none());
            put(&mut wanted, out.len());
            wanted.extend_from_slice(&out);
        }
        wanted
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

    #[test]
    fn compares() {
        let _on = json_schema::TestJsonSchemaGuard::set(true);
        let number = |name: &str| std::env::var(name).unwrap().parse::<u64>().unwrap();
        let (count, mut random) = (number("COUNT"), Random(number("SEED")));
        let (r, program) = (&mut random, std::env::var("PROGRAM").unwrap());
        let mut seen: HashMap<&str, u64> = HashMap::new();
        let (mut done, mut differ) = (0, 0);
        while done < count {
            let (mut input, mut cases) = (Vec::new(), Vec::new());
            for _ in 0..500.min(count - done) {
                let mut calls = Vec::new();
                let earlier = if r.rarely(3) { r.below(6) } else { 0 };
                let earlier: Vec<String> = (0..earlier).map(|_| item(r, &mut calls)).collect();
                // The store has them as our server writes them, so each name is there once.
                let earlier: Vec<String> =
                    earlier.iter().filter_map(|text| Some(once(parse_json(text).ok()?).to_json_string())).collect();
                let previous = (!earlier.is_empty()).then_some("resp_1");
                let body = body(r, &mut calls, previous);
                let case = Case { body, earlier, sees: !r.rarely(30), keeps: !r.rarely(9) };
                put(&mut input, 0);
                put(&mut input, usize::from(case.sees));
                put(&mut input, usize::from(case.keeps));
                put_texts(&mut input, case.earlier.iter());
                put_text(&mut input, &case.body);
                cases.push(case);
            }
            let output = run(&program, input);
            let mut reader = Reader(&output);
            for case in &cases {
                done += 1;
                let ours = reader.frame();
                let earlier: Vec<JsonVal> = case.earlier.iter().map(|text| parse_json(text).unwrap()).collect();
                match check(case, &earlier, ours) {
                    Ok(kind) => *seen.entry(kind).or_default() += 1,
                    Err(said) => {
                        differ += 1;
                        if differ < 4 {
                            println!("{}\nafter {:?}", case.body, case.earlier);
                            println!("ours:\n{}", String::from_utf8_lossy(ours));
                            println!("theirs:\n{said}\n");
                        }
                    }
                }
            }
            assert!(reader.0.is_empty());
        }
        let store = ResponseStore::new(StoreLimits::from_env());
        let mut input = Vec::new();
        let wanted = answers(r, &store, &mut input);
        let ours = run(&program, input);
        let at = ours.iter().zip(&wanted).take_while(|(a, b)| a == b).count();
        let near = |all: &[u8]| all[at.saturating_sub(300)..all.len().min(at + 300)].to_vec();
        let shown = |all: &[u8]| String::from_utf8_lossy(&near(all)).to_string();
        assert!(ours == wanted, "ours:\n{}\ntheirs:\n{}", shown(&ours), shown(&wanted));
        println!("{done} requests: {seen:?}, {differ} differ. 200 answers without an engine are the same");
        assert_eq!(differ, 0);
    }
}
