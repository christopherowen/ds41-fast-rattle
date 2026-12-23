// Compares `digest` with the code that it replaces, by way of the program `digest_run`. DS41 is a checkout of ds41-fast
// at the commit in upstreams.json.
//   rustc -O --crate-type lib --crate-name original $DS41/front/src/sha256.rs
//   rustc -O --extern original=liboriginal.rlib tests/digest_diff.rs && ./digest_diff COUNT SEED ./digest_run
//
// `original::digest` hashes the same parts, and the whole at once.
use std::io::Write;
use std::process::{Command, Stdio};

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (count, mut random) = (args[1].parse::<u64>().unwrap(), Random(args[2].parse().unwrap()));
    let (mut input, mut expected, mut cases) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..count {
        let parts: Vec<Vec<u8>> = (0..random.below(6))
            .map(|_| {
                // Lengths near a block's are the ones where the padding and the held bytes matter.
                let len = match random.below(5) {
                    0 => random.below(4),
                    1 => 64 * random.below(5) + random.below(3),
                    2 => 50 + random.below(20),
                    3 => random.below(300),
                    _ => random.below(3000) * (random.below(40) / 39 * 9 + 1),
                };
                let same = random.below(4) == 0;
                (0..len).map(|_| if same { 255 } else { random.next() as u8 }).collect()
            })
            .collect();
        input.extend((parts.len() as u32).to_le_bytes());
        parts.iter().for_each(|part| input.extend((part.len() as u32).to_le_bytes()));
        parts.iter().for_each(|part| input.extend(part));
        let slices: Vec<&[u8]> = parts.iter().map(|part| part.as_slice()).collect();
        expected.push(original::digest(&slices));
        expected.push(original::digest(&[&parts.concat()]));
        cases.push(parts.iter().map(|part| part.len()).collect::<Vec<_>>());
    }
    let mut child = Command::new(&args[3]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(&input).unwrap());
    let output = child.wait_with_output().unwrap().stdout;
    writer.join().unwrap();
    let wrong = expected.iter().zip(output.chunks(32)).position(|(one, other)| one[..] != *other);
    if let Some(at) = wrong {
        println!("DIFFERENT at case {}, parts of {:?} bytes", at / 2, cases[at / 2]);
        std::process::exit(1);
    }
    assert_eq!(output.len(), 32 * expected.len());
    println!("{count} questions, all the same");
}
