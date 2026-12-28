//! Compares hosts, responses and events with the original's: PROGRAM SEED COUNT.
//!
//! original main.rs: fn json_escape, fn push_json_escaped, fn http_json_error, fn sampling_error, fn anthropic_invalid_error, fn loopback_host, fn omit_body_for_head, fn request_target, fn write_sse_frame, fn write_sse_error, fn write_anthropic_sse_error, const OPENAI_SSE_KEEPALIVE, const ANTHROPIC_SSE_PING, const WRITE_TIMEOUT
use std::fmt::Write as _;
use std::io::Write;
use std::time::{Duration, Instant};
include!(env!("ORIGINAL"));
include!("rust_diff_common.rs");

// Of the original's `GenerationError`, only what the frames need.
enum GenerationError {
    Disconnected,
    Failed(&'static str, String),
}

impl GenerationError {
    fn code(&self) -> &'static str {
        match self {
            GenerationError::Disconnected => "",
            GenerationError::Failed(code, _) => code,
        }
    }
    fn message(&self) -> String {
        match self {
            GenerationError::Disconnected => String::new(),
            GenerationError::Failed(_, message) => message.clone(),
        }
    }
}

const STATUSES: [&str; 11] = [
    "200 OK", "400 Bad Request", "403 Forbidden", "404 Not Found", "408 Request Timeout", "413 Payload Too Large",
    "500 Internal Server Error", "501 Not Implemented", "503 Service Unavailable", "504 Gateway Timeout", "529 Overloaded",
];

// Takes a few bytes at a time.
struct Slow(Vec<u8>, usize);

impl Write for Slow {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let n = bytes.len().min(self.1);
        self.0.extend_from_slice(&bytes[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn text(r: &mut Random) -> String {
    let mut out = String::new();
    for _ in 0..r.below(12) {
        match r.below(9) {
            0 => out.push('"'),
            1 => out.push('\\'),
            2 => out.push(char::from(r.below(32) as u8)),
            3 => out.push_str("é😀\u{2028}\u{7f}"),
            4 => out.push_str("\r\n"),
            5 => out.push_str("data: x"),
            _ => out.push(char::from(32 + r.below(95) as u8)),
        }
    }
    out
}

fn host(r: &mut Random) -> String {
    let name = match r.below(12) {
        0 | 1 => "localhost".to_string(),
        2 => "LocalHost".to_string(),
        3 => "[::1]".to_string(),
        4 | 5 => {
            let octet = |r: &mut Random| {
                let most = if r.below(3) == 0 { 12 } else { 4 };
                ["0", "1", "255", "256", "01", "00", "", "9", "77", "1000", "+1", "a"][r.below(most)].to_string()
            };
            let mut parts = vec![["127", "127", "127", "128", "0127", "12"][r.below(6)].to_string(), octet(r), octet(r), octet(r)];
            match r.below(8) {
                0 => drop(parts.pop()),
                1 => parts.push(octet(r)),
                _ => {}
            }
            parts.join(".")
        }
        6 => "127.0.0.1".to_string(),
        7 => r.pick(&["::1", "[::1", "::1]", "[::]", "[0:0:0:0:0:0:0:1]", "[::1]]", "[[::1]"]).to_string(),
        8 => r.pick(&["", "example.com", "localhost.", "localhost.evil.com", "localhos", "0.0.0.0", "127.1", "2130706433", "127.0.0.1.nip.io"]).to_string(),
        _ => "127.0.0.1".to_string(),
    };
    let port = match r.below(8) {
        0 | 1 => String::new(),
        2 | 3 => ":8000".to_string(),
        4 => format!(":{}", 65530 + r.below(12)),
        5 => format!(":{}", r.pick(&["", "0", "00080", "+80", "-1", "8o", " 80", "99999999999999999999999", "1:2", "80]", ":"])),
        _ => format!(":{}", r.below(70000)),
    };
    name + &port
}

fn request(r: &mut Random) -> String {
    let method = r.pick(&["POST", "POST", "POST", "GET", "DELETE", "post", "POSTS", "PUT", "HEAD"]);
    let target = r.pick(&["/v1/messages", "/v1/chat/completions?x=1", "/v1/responses", "/v1/responses/abc?y", "/v1/response", "/?/v1/responses", "/health", "?", "/a?b?c"]);
    let mut out = format!("{method} {target} HTTP/1.1\r\n");
    if r.below(3) == 0 {
        out.push_str("X-Host: evil.com\r\n");
    }
    for _ in 0..[1, 1, 1, 1, 0, 2][r.below(6)] {
        let name = r.pick(&["Host", "host", "HOST", "Hosts"]);
        let blank = r.pick(&["", " ", " \t"]);
        out.push_str(&format!("{name}:{blank}{}{blank}\r\n", host(r)));
    }
    out + "\r\n"
}

fn number(input: &mut Vec<u8>, n: usize) {
    input.extend_from_slice(&(n as u32).to_le_bytes());
}

fn frame(input: &mut Vec<u8>, bytes: &[u8]) {
    number(input, bytes.len());
    input.extend_from_slice(bytes);
}

enum Wanted {
    Entry(Result<Vec<u8>, usize>),
    Number(usize),
    Bytes(Vec<u8>),
    Sent(usize, Vec<u8>),
}

fn main() {
    let (program, mut random, count) = arguments();
    let r = &mut random;
    let mut input = Vec::new();
    let mut wanted: Vec<(String, Wanted)> = Vec::new();
    let mut open = [0; 3];
    let mut local = [0; 2];
    for _ in 0..count {
        let order = r.below(13);
        number(&mut input, order);
        let (of, want) = match order {
            0 => {
                let (request, remote) = (request(r), r.below(4) == 0);
                number(&mut input, usize::from(remote));
                frame(&mut input, request.as_bytes());
                let want = match request_target(&request, remote) {
                    Ok((_, path)) => Ok(path.as_bytes().to_vec()),
                    Err(said) if said.starts_with("HTTP/1.1 400") => Err(1),
                    Err(_) => Err(2),
                };
                open[*want.as_ref().err().unwrap_or(&0)] += 1;
                (format!("{request:?} remote {remote}"), Wanted::Entry(want))
            }
            1 => {
                let host = host(r);
                frame(&mut input, host.as_bytes());
                let is = loopback_host(&host);
                local[usize::from(is)] += 1;
                (format!("{host:?}"), Wanted::Number(usize::from(is)))
            }
            2 => {
                let (status, kind, body) = (r.below(11), r.below(4), text(r).repeat([1, 1, 40, 2000][r.below(4)]));
                number(&mut input, status);
                number(&mut input, kind);
                frame(&mut input, body.as_bytes());
                let head = r.below(3) == 0;
                number(&mut input, usize::from(head));
                let wanted = omit_body_for_head(head, http_json_error(STATUSES[status], &body));
                // The original writes the other kinds with the same words around another type.
                let wanted = wanted.replacen("Content-Type: application/json\r\n", ["Content-Type: application/json\r\n", "Content-Type: text/plain\r\n", "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\n", ""][kind], 1);
                (format!("{status} {kind} {head} {body:?}"), Wanted::Bytes(wanted.into_bytes()))
            }
            3 => {
                let (kind, said) = (r.pick(&["", "message_start", "error", "a: b"]), json_escape(&text(r)));
                frame(&mut input, kind.as_bytes());
                frame(&mut input, said.as_bytes());
                let wanted = if kind.is_empty() { format!("data: {said}\n\n") } else { format!("event: {kind}\ndata: {said}\n\n") };
                (format!("{kind:?} {said:?}"), Wanted::Bytes(wanted.into_bytes()))
            }
            4 => ("keepalive".into(), Wanted::Bytes(OPENAI_SSE_KEEPALIVE.into())),
            5 => ("ping".into(), Wanted::Bytes(ANTHROPIC_SSE_PING.into())),
            6 => (
                "stream".into(),
                Wanted::Bytes(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n".to_vec()),
            ),
            7 | 8 => {
                let (code, message) = (["engine_fault", "timeout"][r.below(2)], text(r));
                if order == 7 {
                    frame(&mut input, code.as_bytes());
                }
                frame(&mut input, message.as_bytes());
                let mut out = Slow(Vec::new(), 1 + r.below(20));
                let error = GenerationError::Failed(code, message.clone());
                if order == 7 { write_sse_error(&mut out, error) } else { write_anthropic_sse_error(&mut out, error) }
                (format!("{code} {message:?}"), Wanted::Bytes(out.0))
            }
            9 => {
                let (param, code, message) = (text(r), text(r), text(r));
                for it in [&param, &code, &message] {
                    frame(&mut input, it.as_bytes());
                }
                (format!("{param:?} {code:?} {message:?}"), Wanted::Bytes(sampling_error(&param, &message, &code).into_bytes()))
            }
            10 => {
                let message = text(r);
                frame(&mut input, message.as_bytes());
                (format!("{message:?}"), Wanted::Bytes(anthropic_invalid_error(&message).into_bytes()))
            }
            11 => {
                let (head, reply) = (r.below(4) > 0, text(r) + r.pick(&["", "\r\n\r\n", "\r\n\r"]) + &text(r));
                number(&mut input, usize::from(head));
                frame(&mut input, reply.as_bytes());
                (format!("{head} {reply:?}"), Wanted::Bytes(omit_body_for_head(head, reply.clone()).into_bytes()))
            }
            _ => {
                let (takes, until, bytes) = (1 + r.below(9), 1 + r.below(12), text(r));
                number(&mut input, takes);
                number(&mut input, until);
                frame(&mut input, bytes.as_bytes());
                // One piece goes out in each unit of time.
                let sent = bytes.len().min(takes * until);
                (format!("{takes} until {until} of {bytes:?}"), Wanted::Sent(usize::from(sent < bytes.len()), bytes.as_bytes()[..sent].to_vec()))
            }
        };
        wanted.push((format!("{order}: {of}"), want));
    }
    let mut answers = Answers::to(&program, input);
    for (of, want) in &wanted {
        match want {
            Wanted::Entry(Ok(path)) => {
                answers.want_number(0, of);
                answers.want(path, of);
            }
            Wanted::Entry(Err(n)) => {
                answers.want_number(*n, of);
                answers.frame();
            }
            Wanted::Number(n) => answers.want_number(*n, of),
            Wanted::Bytes(bytes) => answers.want(bytes, of),
            Wanted::Sent(end, bytes) => {
                answers.want_number(*end, of);
                answers.want(bytes, of);
            }
        }
    }
    answers.end();
    println!("{count} orders the same. Requests: {} open, {} without a host, {} elsewhere. Hosts: {} local, {} not", open[0], open[1], open[2], local[1], local[0]);
}
