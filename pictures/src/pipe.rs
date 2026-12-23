//! How requests and answers go through the two pipes to the engine. `README.md` has the table.

use crate::decode::{MOST_BYTES, Reason, Size};
use crate::prepare::{Wanted, prepare};
use std::io::{Error, ErrorKind, Read, Result, Write};

/// The kind of a request.
pub const PREPARE: u32 = 1;
/// The kinds of the answers.
pub const DONE: u32 = 0;
pub const REFUSED: u32 = 1;

/// The words of a request before the bytes of its image.
const FIXED: usize = 5;

/// The next word, or nothing if the pipe ends before it.
fn word(from: &mut impl Read) -> Result<Option<u32>> {
    let mut bytes = [0; 4];
    let mut have = 0;
    while have < bytes.len() {
        match from.read(&mut bytes[have..]) {
            Ok(0) if have == 0 => return Ok(None),
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(more) => have += more,
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(Some(u32::from_le_bytes(bytes)))
}

fn answer(to: &mut impl Write, kind: u32, words: impl ExactSizeIterator<Item = u32>) -> Result<()> {
    let head = [kind, words.len() as u32];
    let bytes: Vec<u8> = head.into_iter().chain(words).flat_map(u32::to_le_bytes).collect();
    to.write_all(&bytes)?;
    to.flush()
}

fn wrong(what: String) -> Error {
    Error::new(ErrorKind::InvalidData, what)
}

/// Reads one request and answers it, or says that there are no more. An error means that the pipes can't be used any
/// more, since nobody knows where the next request would begin.
fn next(from: &mut impl Read, to: &mut impl Write) -> Result<bool> {
    let Some(kind) = word(from)? else {
        return Ok(false);
    };
    let mut must = || word(from)?.ok_or_else(|| Error::from(ErrorKind::UnexpectedEof));
    let count = must()? as usize;
    if kind != PREPARE || count < FIXED || count > FIXED + MOST_BYTES.div_ceil(4) + 1 {
        return Err(wrong(format!("a request of the kind {kind} with {count} words")));
    }
    let [width, height, rows, columns, length] = [must()?, must()?, must()?, must()?, must()?];
    let length = length as usize;
    if length.div_ceil(4) != count - FIXED {
        return Err(wrong(format!("{length} bytes in {} words", count - FIXED)));
    }
    let mut raw = vec![0; (count - FIXED) * 4];
    from.read_exact(&mut raw)?;
    let wanted = Wanted { image: Size { width, height }, rows, columns };
    let found = if raw[length..].iter().all(|&byte| byte == 0) {
        prepare(&raw[..length], wanted)
    } else {
        Err(Reason::Request)
    };
    match found {
        Ok(patches) => answer(to, DONE, patches.iter().map(|number| number.to_bits()))?,
        Err(reason) => answer(to, REFUSED, [reason as u32].into_iter())?,
    }
    Ok(true)
}

/// Answers requests until there are no more.
pub fn serve(from: &mut impl Read, to: &mut impl Write) -> Result<()> {
    while next(from, to)? {}
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A gray PNG of two pixels, 0 and 255. Its data are packed in one stored block.
    fn png() -> Vec<u8> {
        let chunk = |name: &[u8], data: &[u8]| [&(data.len() as u32).to_be_bytes()[..], name, data, &[0; 4]].concat();
        let header = chunk(b"IHDR", &[0, 0, 0, 2, 0, 0, 0, 1, 8, 0, 0, 0, 0]);
        let data = chunk(b"IDAT", &[0x78, 1, 1, 3, 0, 0xfc, 0xff, 0, 0, 255, 0, 0, 0, 0]);
        [&b"\x89PNG\r\n\x1a\n"[..], &header, &data, &chunk(b"IEND", &[])].concat()
    }

    fn request(numbers: [u32; 4], file: &[u8]) -> Vec<u8> {
        let words = file.len().div_ceil(4);
        let head = [PREPARE, (FIXED + words) as u32].into_iter().chain(numbers).chain([file.len() as u32]);
        let mut out: Vec<u8> = head.flat_map(u32::to_le_bytes).chain(file.iter().copied()).collect();
        out.resize(8 + (FIXED + words) * 4, 0);
        out
    }

    fn answers(mut said: &[u8]) -> Vec<(u32, Vec<u32>)> {
        let mut out = Vec::new();
        while let Some(kind) = word(&mut said).unwrap() {
            let count = word(&mut said).unwrap().unwrap();
            out.push((kind, (0..count).map(|_| word(&mut said).unwrap().unwrap()).collect()));
        }
        out
    }

    #[test]
    fn each_request_gets_its_answer() {
        let asked = [
            request([2, 1, 1, 2], &png()),
            request([3, 1, 1, 2], &png()),
            request([2, 1, 0, 2], &png()),
            request([2, 1, 1, 2], b""),
            request([2, 1, 1, 2], b"GIF89a"),
            request([2, 1, 1, 2], &png()[..60]),
        ];
        let mut said = Vec::new();
        serve(&mut &asked.concat()[..], &mut said).unwrap();
        let answers = answers(&said);
        assert_eq!((answers[0].0, answers[0].1.len()), (DONE, 2 * 588));
        assert_eq!((f32::from_bits(answers[0].1[0]), f32::from_bits(answers[0].1[1175])), (-1.0, 1.0));
        let reasons = [Reason::OtherSize, Reason::Request, Reason::Empty, Reason::Unknown, Reason::Damaged];
        let refused: Vec<_> = reasons.iter().map(|&reason| (REFUSED, vec![reason as u32])).collect();
        assert_eq!(answers[1..], refused);
    }

    #[test]
    fn what_cannot_be_a_request_ends_it() {
        let whole = request([2, 1, 1, 2], &png());
        assert!(serve(&mut &b""[..], &mut Vec::new()).is_ok());
        for end in [1, 4, 8, 27, whole.len() - 1] {
            assert!(serve(&mut &whole[..end], &mut Vec::new()).is_err());
        }
        for (at, with) in [(0, 2), (4, 4), (7, 255), (24, 200)] {
            let mut wrong = whole.clone();
            wrong[at] = with;
            assert!(serve(&mut &wrong[..], &mut Vec::new()).is_err());
        }
        // The bytes after the file have to be 0.
        let mut wrong = request([2, 1, 1, 2], b"GIF89a");
        *wrong.last_mut().unwrap() = 1;
        let mut said = Vec::new();
        serve(&mut &wrong[..], &mut said).unwrap();
        assert_eq!(answers(&said), [(REFUSED, vec![Reason::Request as u32])]);
    }
}
