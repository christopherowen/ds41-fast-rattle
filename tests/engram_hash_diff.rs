//! Compare with ds41-fast at the revision in upstreams.json. No GPU or weights needed.
//!   d=$(mktemp -d)
//!   PYTHONPATH="$DS41/pack" python3 -Bc \
//!     'import export_engram_hash_1214 as e, sys; sys.stdout.buffer.write(e.frozen_fixture())' > "$d/meta"
//!   c++ -O2 -std=c++20 -I"$DS41/include" tests/engram_hash_diff.cpp -o "$d/original"
//!   rustc -O --edition 2024 tests/engram_hash_diff.rs -o "$d/port"
//!   "$d/original" "$d/meta" | "$d/port" "$d/meta"

#[path = "../mover/src/engram/fours.rs"]
pub mod fours;
#[path = "../mover/src/engram/hash.rs"]
pub mod hash;
#[path = "../mover/src/model.rs"]
pub mod model;
#[path = "../mover/src/sha256.rs"]
pub mod sha256;

use hash::ExactHash;
use model::VOCABULARY;
use std::io;

fn main() -> io::Result<()> {
    let bytes = std::fs::read(std::env::args_os().nth(1).unwrap())?;
    let hash = ExactHash::read(&bytes[..])?;
    let mut lines = io::stdin().lines();
    assert_eq!(lines.next().unwrap()?, hash.digest().to_string());
    for token in 0..VOCABULARY {
        let line = lines.next().unwrap()?;
        let mut words = line.split_whitespace();
        let four: fours::Four = std::array::from_fn(|_| words.next().unwrap().parse().unwrap());
        assert_eq!(four[0] as usize, token);
        for layer in [1, 14] {
            let expected = std::array::from_fn(|_| words.next().unwrap().parse().unwrap());
            assert_eq!(hash.row_ids(layer, four), Some(expected), "{four:?}, layer {layer}");
        }
        assert!(words.next().is_none());
    }
    assert!(lines.next().is_none());
    assert_eq!(hash.row_ids(0, [0; 4]), None);
    for i in 0..4 {
        let mut four = [2; 4];
        four[i] = VOCABULARY as u32;
        assert_eq!(hash.row_ids(14, four), None);
    }

    // A good footer must not hide a changed header, table, pad, gap or missing last compressed ID.
    let refused = |data: &[u8]| assert!(ExactHash::read(data).is_err());
    refused(&bytes[..bytes.len() - 1]);
    refused(&[&bytes[..], &[0]].concat());
    let end = bytes.len() - 32;
    for at in [0, 8, 12, 16, 20, 24, 28, 32, 96, 288, 480, 480 + 99092 * 4, end] {
        let mut bad = bytes.clone();
        bad[at] ^= 1;
        if at != end {
            let mut sha = sha256::Sha256::default();
            sha.add(&bad[..end]);
            bad[end..].copy_from_slice(&sha.end());
        }
        refused(&bad);
    }
    println!("{VOCABULARY} fours, 48 rows each, all matched");
    Ok(())
}
