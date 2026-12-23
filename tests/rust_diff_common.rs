// What the comparisons with the original's server share. `include!` puts it into each.

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }
    fn pick<'a, T: ?Sized>(&mut self, from: &[&'a T]) -> &'a T {
        from[self.below(from.len())]
    }
}

fn arguments() -> (String, Random, usize) {
    let args: Vec<String> = std::env::args().collect();
    (args[1].clone(), Random(args[2].parse().unwrap()), args[3].parse().unwrap())
}

// What the program says to these frames.
struct Answers {
    bytes: Vec<u8>,
    at: usize,
}

impl Answers {
    fn of<'a>(program: &str, frames: impl Iterator<Item = &'a [u8]>) -> Answers {
        let mut input = Vec::new();
        for frame in frames {
            input.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            input.extend_from_slice(frame);
        }
        Answers::to(program, input)
    }
    fn to(program: &str, input: Vec<u8>) -> Answers {
        use std::io::Write as _;
        let mut child = std::process::Command::new(program)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut to = child.stdin.take().unwrap();
        let writer = std::thread::spawn(move || to.write_all(&input));
        let done = child.wait_with_output().unwrap();
        writer.join().unwrap().unwrap();
        assert!(done.status.success(), "the program failed: {}", done.status);
        Answers { bytes: done.stdout, at: 0 }
    }
    fn number(&mut self) -> usize {
        let found = u32::from_le_bytes(self.bytes[self.at..self.at + 4].try_into().unwrap());
        self.at += 4;
        found as usize
    }
    fn frame(&mut self) -> Vec<u8> {
        let len = self.number();
        self.at += len;
        self.bytes[self.at - len..self.at].to_vec()
    }
    fn want_number(&mut self, wanted: usize, of: &dyn std::fmt::Debug) {
        let found = self.number();
        if found != wanted {
            let more = String::from_utf8_lossy(&self.bytes[self.at..self.bytes.len().min(self.at + 100)]).into_owned();
            panic!("{found} and not {wanted} for {of:?}: {more}");
        }
    }
    fn want_long(&mut self, wanted: u64, of: &dyn std::fmt::Debug) {
        let found = u64::from_le_bytes(self.bytes[self.at..self.at + 8].try_into().unwrap());
        self.at += 8;
        assert!(found == wanted, "{found:x} and not {wanted:x} for {of:?}");
    }
    fn want(&mut self, wanted: &[u8], of: &dyn std::fmt::Debug) {
        let found = self.frame();
        assert!(found == wanted, "for {of:?}\n  {:?}\nand not\n  {:?}", String::from_utf8_lossy(&found), String::from_utf8_lossy(wanted));
    }
    fn end(&self) {
        assert_eq!(self.at, self.bytes.len(), "the program said more");
    }
}
