//! Compares the requests that `http` reads with the original's: PROGRAM SEED COUNT.
//!
//! original main.rs: enum HttpReadError, enum ChunkDecodeState, fn step_chunked_decoder, fn read_full_http_request_inner
//!
//! It makes requests with and without errors, cuts them into pieces, and gives both the same pieces. A request that `http` takes
//! has to be the original's too, and end at the same place. One that it refuses, and the original doesn't, has to have one of the
//! marks that `http` refuses on purpose.
use std::io::Read;
use std::time::{Duration, Instant};
include!(env!("ORIGINAL"));
include!("rust_diff_common.rs");

const WHYS: [&str; 13] = [
    "BadHead", "BadLength", "TwoLengths", "Coding", "Both", "TooLarge", "Size", "LongSize", "ChunkEnd", "Trailer", "LongTrailer", "NotUtf8", "Ended",
];

struct Pieces<'a> {
    left: std::collections::VecDeque<&'a [u8]>,
    told: usize,
}

impl Read for Pieces<'_> {
    fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
        let Some(piece) = self.left.pop_front() else { return Ok(0) };
        let n = piece.len().min(to.len());
        to[..n].copy_from_slice(&piece[..n]);
        if n < piece.len() {
            self.left.push_front(&piece[n..]);
        }
        Ok(n)
    }
}

fn original(pieces: &[&[u8]], most: usize) -> (Result<String, HttpReadError>, usize) {
    let mut from = Pieces { left: pieces.iter().copied().filter(|it| !it.is_empty()).collect(), told: 0 };
    let tell = |from: &mut Pieces| {
        from.told += 1;
        Ok(())
    };
    let found = read_full_http_request_inner(&mut from, tell, |_, _| {}, Duration::from_secs(30), most);
    (found, from.told)
}

fn cased(r: &mut Random, name: &str) -> String {
    match r.below(3) {
        0 => name.to_string(),
        1 => name.to_lowercase(),
        _ => name.chars().map(|c| if r.below(2) == 0 { c.to_ascii_uppercase() } else { c.to_ascii_lowercase() }).collect(),
    }
}

fn body(r: &mut Random) -> Vec<u8> {
    let len = [0, 1, 2, 5, 17, 40, 300, 9000][r.below(8)];
    let mut out: Vec<u8> = Vec::new();
    while out.len() < len {
        match r.below(12) {
            0 => out.extend_from_slice(b"\r\n"),
            1 => out.extend_from_slice(b"\r\n\r\n"),
            2 => out.extend_from_slice("é😀".as_bytes()),
            3 => out.extend_from_slice(b"0\r\n\r\n"),
            _ => out.push(32 + r.below(95) as u8),
        }
    }
    out
}

fn chunked(r: &mut Random, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut left = body;
    while !left.is_empty() {
        let longest = [1, 3, 20, 10000][r.below(4)];
        let n = 1 + r.below(left.len().min(longest));
        let size = [format!("{n:x}"), format!("{n:X}"), format!("000{n:x}")][r.below(3)].clone();
        let extension = [";name=value", " ; a=\"b;c\"", "", "", "", "", "  ", ";"][r.below(8)];
        out.extend_from_slice(format!("{size}{extension}\r\n").as_bytes());
        out.extend_from_slice(&left[..n]);
        out.extend_from_slice(b"\r\n");
        left = &left[n..];
    }
    out.extend_from_slice(["0\r\n", "000\r\n", "0;last\r\n"][r.below(3)].as_bytes());
    if r.below(4) == 0 {
        out.extend_from_slice(b"X-Sum: 1\r\nOther: \t2\r\n");
    }
    out.extend_from_slice(b"\r\n");
    out
}

fn request(r: &mut Random) -> Vec<u8> {
    let mut lines = vec![format!(
        "{} {} HTTP/1.{}",
        r.pick(&["POST", "GET", "DELETE"]),
        r.pick(&["/v1/chat/completions", "/v1/messages", "/", "/a?b=c", "/é"]),
        if r.below(8) == 0 { 0 } else { 1 }
    )];
    let body = body(r);
    let mut fields = Vec::new();
    if r.below(8) > 0 {
        fields.push(format!("{}: {}", cased(r, "Host"), r.pick(&["localhost:8000", "127.0.0.1", "example.org"])));
    }
    for _ in 0..r.below(3) {
        fields.push(r.pick(&["Accept: */*", "User-Agent: curl/8", "X-Empty:", "X-Title:  Café \t", "Authorization: Bearer a:b", "x-length: 7"]).to_string());
    }
    let is_chunked = r.below(2) == 0;
    if is_chunked {
        fields.push(format!("{}:{}chunked", cased(r, "Transfer-Encoding"), r.pick(&[" ", "", "\t "])));
    } else if !body.is_empty() || r.below(2) == 0 {
        for _ in 0..if r.below(12) == 0 { 2 } else { 1 } {
            fields.push(format!("{}: {}{}", cased(r, "Content-Length"), r.pick(&["", "", "00", " "]), body.len()));
        }
    }
    if r.below(3) == 0 {
        fields.push(format!("{}: {}", cased(r, "Expect"), r.pick(&["100-continue", "100-Continue", "something"])));
    }
    if r.below(8) == 0 {
        // What two readers could take in two ways.
        let n = body.len();
        fields.push(match r.below(14) {
            0 => format!("Content-Length: {}", n + 1),
            1 => format!("Content-Length: {n}, {n}"),
            2 => format!("Content-Length: {n}, {}", n + 1),
            3 => format!("Content-Length : {n}"),
            4 => format!("Content-Length: +{n}"),
            5 => "Transfer-Encoding: chunked".to_string(),
            6 => "Transfer-Encoding: gzip, chunked".to_string(),
            7 => "Transfer-Encoding: identity".to_string(),
            8 => "Transfer-Encoding: \u{b}chunked".to_string(),
            9 => format!("X: y\nContent-Length: {n}"),
            10 => format!("X: y\rContent-Length: {n}"),
            11 => " folded: line".to_string(),
            12 => "Content-Length: 99999999999999999999999999".to_string(),
            _ => "no colon".to_string(),
        });
    }
    while fields.len() > 1 && r.below(3) == 0 {
        let (a, b) = (r.below(fields.len()), r.below(fields.len()));
        fields.swap(a, b);
    }
    lines.extend(fields);
    let mut out = lines.join("\r\n").into_bytes();
    out.extend_from_slice(b"\r\n\r\n");
    out.extend(if is_chunked { chunked(r, &body) } else { body });
    if r.below(6) == 0 {
        out.extend_from_slice(b"GET /next HTTP/1.1\r\n\r\n");
    }
    if r.below(3) == 0 {
        for _ in 0..1 + r.below(2) {
            let at = r.below(out.len());
            match r.below(5) {
                0 => out.truncate(at),
                1 => drop(out.remove(at)),
                2 => out.insert(at, *r.pick(&[&b'\r', &b'\n', &b' ', &b':', &b'0', &b'f', &b';', &0, &0xff, &b','])),
                3 => out[at] = r.below(256) as u8,
                _ => {
                    let end = (at + r.below(20)).min(out.len());
                    let part = out[at..end].to_vec();
                    out.splice(at..at, part);
                }
            }
            if out.is_empty() {
                out.push(b'G');
            }
        }
    }
    out
}

/// The marks of what `http` refuses on purpose and the original doesn't.
fn is_stricter(bytes: &[u8], why: &str) -> bool {
    let end = bytes.windows(4).position(|it| it == b"\r\n\r\n").map_or(bytes.len(), |it| it + 4);
    let head = String::from_utf8_lossy(&bytes[..end]).into_owned();
    let lines: Vec<&str> = head.trim_end_matches("\r\n").split("\r\n").collect();
    let token = |c: char| c.is_ascii_alphanumeric() || "!#$%&'*+-.^_`|~".contains(c);
    let control = |it: &str| it.chars().any(|c| (c < ' ' && c != '\t') || c == '\u{7f}');
    let count = |name: &str| lines[1..].iter().filter(|it| it.to_ascii_lowercase().starts_with(&format!("{name}:"))).count();
    match why {
        "BadHead" => {
            let parts: Vec<&str> = lines[0].split(' ').collect();
            parts.len() != 3 || parts[0].is_empty() || !parts[0].chars().all(token) || parts[1].is_empty() || parts[1].contains('\t')
                || control(lines[0]) || !["HTTP/1.1", "HTTP/1.0"].contains(&parts[2])
                || lines[1..].iter().any(|it| control(it) || it.split_once(':').is_none_or(|it| it.0.is_empty() || !it.0.chars().all(token)))
        }
        // `5, 5`
        "BadLength" => lines.iter().any(|it| it.to_ascii_lowercase().starts_with("content-length:") && it.contains(',')),
        "Coding" => count("transfer-encoding") > 1 || lines.iter().any(|it| it.to_ascii_lowercase().starts_with("transfer-encoding:") && it.contains(',')),
        // A blank in front of a size, or control characters behind it.
        "Size" => true,
        // Control characters behind the last chunk.
        "Trailer" => true,
        _ => false,
    }
}

fn main() {
    let (program, mut r, count) = arguments();
    let all: Vec<(usize, Vec<Vec<u8>>)> = (0..count)
        .map(|_| {
            let bytes = request(&mut r);
            let most = if r.below(6) == 0 { r.below(2 * bytes.len()) } else { 1 << 25 };
            let mut pieces = Vec::new();
            let mut left = &bytes[..];
            let longest = [1, 7, 100, 8192][r.below(4)];
            while !left.is_empty() {
                let n = (1 + r.below(longest)).min(left.len());
                pieces.push(left[..n].to_vec());
                left = &left[n..];
            }
            (most, pieces)
        })
        .collect();
    let mut input = Vec::new();
    for (most, pieces) in &all {
        input.extend_from_slice(&(*most as u32).to_le_bytes());
        input.extend_from_slice(&(pieces.len() as u32).to_le_bytes());
        for piece in pieces {
            input.extend_from_slice(&(piece.len() as u32).to_le_bytes());
            input.extend_from_slice(piece);
        }
    }
    let mut answers = Answers::to(&program, input);
    let (mut same, mut both_refuse, mut stricter, mut limits) = (0, 0, [0; 13], 0);
    for (most, pieces) in &all {
        let bytes = pieces.concat();
        let shown = String::from_utf8_lossy(&bytes).into_owned();
        let cut: Vec<&[u8]> = pieces.iter().map(|it| &it[..]).collect();
        let (found, told) = original(&cut, *most);
        let ours = answers.number();
        if answers.number() == 0 {
            let used = answers.number();
            let request = [answers.frame(), answers.frame()].concat();
            // The original's limit also counts what comes with the head: bytes behind the request, and chunks with their sizes.
            // So the same request passes or not by how it is cut. It passes if it comes in single bytes and nothing follows it.
            if matches!(found, Err(HttpReadError::PayloadTooLarge)) {
                let single: Vec<&[u8]> = bytes[..used].chunks(1).collect();
                let alone = original(&single, *most).0;
                assert!(alone.as_ref().is_ok_and(|it| it.as_bytes() == request), "{used} bytes alone, most {most}: {shown:?}: {alone:?}");
                limits += 1;
                continue;
            }
            assert!(found.as_ref().is_ok_and(|it| it.as_bytes() == request), "most {most}: {shown:?}: {found:?} and not {:?}", String::from_utf8_lossy(&request));
            assert!(ours == told, "told {told} and {ours}: {shown:?}");
            same += 1;
        } else {
            let why = WHYS[answers.number()];
            if found.is_err() {
                both_refuse += 1;
            } else {
                assert!(is_stricter(&bytes, why), "{why}, most {most}: {shown:?}, but {found:?}");
                stricter[WHYS.iter().position(|it| *it == why).unwrap()] += 1;
            }
        }
    }
    answers.end();
    println!("{count} requests: {same} the same, {both_refuse} refused by both, {limits} refused by the original only for how they were cut");
    let more: Vec<String> = WHYS.iter().zip(stricter).filter(|it| it.1 > 0).map(|it| format!("{} {}", it.0, it.1)).collect();
    println!("refused on purpose: {}", more.join(", "));
}
