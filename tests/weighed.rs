//! What the mover says of rows, for `sieve_diff.cpp`: the file `mover/src/passes/weigh.rs` itself.
//!
//! The input and the output are words of four bytes, the lowest first. A row is how many tokens it has, `top_p`, `top_k`,
//! `min_p`, the seed in two words, the position, the temperature, whether there is a mask, whether the token without a filter
//! may come and which one that is, then the logits, and the mask if there is one. The answer is what `sieve_run` reads of
//! it.

#[path = "../mover/src/passes/weigh.rs"]
mod weigh;

/// As in `mover/src/orders.rs`.
mod orders {
    pub struct Sample {
        pub seed: u64,
        pub temperature: u32,
    }
    pub struct Again {
        pub position: u32,
        pub sample: Sample,
    }
    pub struct Weighing {
        pub again: Again,
        pub own: Option<u32>,
        pub top_p: u32,
        pub top_k: u32,
        pub min_p: u32,
    }
    #[derive(Default)]
    pub struct Weighed {
        pub faulty: bool,
        pub total: u64,
        pub own: Option<u64>,
        pub best: Option<Best>,
    }
    pub struct Best {
        pub token: u32,
        pub ahead: u64,
        pub next: u64,
    }
}

use std::io::{Read, Write};

fn main() {
    let mut bytes = Vec::new();
    std::io::stdin().read_to_end(&mut bytes).unwrap();
    let words: Vec<u32> = bytes.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
    let (mut rest, mut said, mut room) = (&words[..], Vec::new(), Vec::new());
    while let [count, top_p, top_k, min_p, low, high, position, temperature, masked, may, own, more @ ..] = rest {
        let sample = orders::Sample { seed: u64::from(*low) | u64::from(*high) << 32, temperature: *temperature };
        let of = orders::Weighing {
            again: orders::Again { position: *position, sample },
            own: (*may == 1).then_some(*own),
            top_p: *top_p,
            top_k: *top_k,
            min_p: *min_p,
        };
        let (logits, more) = more.split_at(*count as usize);
        let logits: Vec<f32> = logits.iter().map(|&bits| f32::from_bits(bits)).collect();
        let (mask, more) = more.split_at(if *masked == 1 { count.div_ceil(32) as usize } else { 0 });
        rest = more;
        let it = weigh::weigh(&logits, (*masked == 1).then_some(mask), &of, &mut room);
        let wide = |it: u64| [it as u32, (it >> 32) as u32];
        said.push(u32::from(it.faulty));
        said.extend(wide(it.total));
        said.push(u32::from(it.own.is_some()));
        said.extend(it.own.into_iter().flat_map(wide));
        said.push(u32::from(it.best.is_some()));
        if let Some(best) = it.best {
            said.push(best.token);
            said.extend(wide(best.ahead));
            said.extend(wide(best.next));
        }
    }
    let bytes: Vec<u8> = said.iter().flat_map(|word| word.to_le_bytes()).collect();
    std::io::stdout().write_all(&bytes).unwrap();
}
