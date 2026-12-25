// Compares `together` with the code that it replaces, by way of the program `together_run`. DS41 is a checkout of
// ds41-fast v0.18.0. In an empty folder:
//   python3 $RATTLE/tests/put_original.py $RATTLE/tests/together_diff.rs $DS41/front/src > together_diff.rs
//   rustc --edition 2021 -O together_diff.rs && ./together_diff COUNT SEED ./together_run
//
// The original has two ways to wait for more. For its own times the wider one always decides, and `together` has no other.
// So the plays have the times for which that is so: up to 1 ms for the first request, and up to 8 ms in all.
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

//@ main.rs | struct BurstWindow
//@ main.rs | impl BurstWindow

/// splitmix64
struct Random(u64);
impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        (z ^ (z >> 31)) % n
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (count, mut random) = (args[1].parse::<u64>().unwrap(), Random(args[2].parse().unwrap()));
    let base = Instant::now();
    let at = |us: u64| base + Duration::from_micros(us);
    let (mut input, mut theirs) = (Vec::<u32>::new(), Vec::new());
    let (mut longer, mut late, mut full) = (0u64, 0u64, 0u64);
    for play in 0..count {
        let first = if random.below(2) == 0 { 1_000 } else { 300 + random.below(701) };
        let most = if random.below(2) == 0 { 5_000 } else { first + random.below(8_001 - first) };
        let (looks, step) = (1 + random.below(40), 1 + random.below(3_500));
        let (mut now, mut there) = (random.below(1_000_000), 1 + if random.below(3) == 0 { random.below(8) } else { 0 });
        let mut window = BurstWindow::open(at(now), first, most, there as usize);
        let began = now;
        input.extend([first as u32, 3 * first as u32, most as u32, looks as u32]);
        for look in 0..looks {
            if look > 0 {
                now += random.below(step);
                there += [0, 0, 1, 1, 2, 5][random.below(6) as usize];
                // One may have been cancelled.
                there -= (there > 1 && random.below(9) == 0) as u64;
                let before = window.deadline;
                window.observe(at(now), there as usize);
                longer += (window.deadline > before) as u64;
                late += (before <= at(now)) as u64;
                full += (window.deadline > before && window.deadline == at(began + most)) as u64;
            }
            input.extend([now as u32, there as u32]);
            theirs.push((play, look, window.deadline.saturating_duration_since(at(now)).as_micros() as u32));
        }
    }
    let mut child = Command::new(&args[3]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let bytes: Vec<u8> = input.iter().flat_map(|word| word.to_le_bytes()).collect();
    let writer = std::thread::spawn(move || stdin.write_all(&bytes).unwrap());
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(output.status.success());
    let ours: Vec<u32> = output.stdout.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
    assert_eq!(ours.len(), theirs.len());
    let bad: Vec<_> = ours.iter().zip(&theirs).filter(|(ours, theirs)| **ours != theirs.2).collect();
    for (ours, (play, look, theirs)) in bad.iter().take(4) {
        println!("play {play}, look {look}: {ours} us for {theirs}");
    }
    println!(
        "{count} plays, {} looks: {} differ. {longer} made the wait longer, {full} of them to its end, and {late} came too late",
        theirs.len(), bad.len()
    );
    std::process::exit(!bad.is_empty() as i32);
}
