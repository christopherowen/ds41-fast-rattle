//! Answers the questions of `tests/trace/verbs/maps.py` with `mover_ring::map`, as `maps.cpp` does with ds41-fast's
//! parser.

#![forbid(unsafe_code)]

use mover_ring::map::{DEVICES, Map, Speed, describe, warnings};
use std::io::{Read, Write};

fn word(input: &mut &[u8]) -> Option<u32> {
    let (word, rest) = input.split_first_chunk()?;
    *input = rest;
    Some(u32::from_le_bytes(*word))
}

fn main() -> std::io::Result<()> {
    let (mut input, mut out) = (Vec::new(), String::new());
    std::io::stdin().read_to_end(&mut input)?;
    let mut input = input.as_slice();
    while let (Some(rank), Some(len)) = (word(&mut input), word(&mut input)) {
        let mut speeds = [Speed::default(); DEVICES];
        for speed in &mut speeds {
            (speed.gigabits, speed.mtu) = (word(&mut input).unwrap_or(0), word(&mut input).unwrap_or(0));
        }
        let (text, rest) = input.split_at(len as usize);
        input = rest;
        match Map::parse(text, rank) {
            Err(error) => out += &format!("no {error}\n"),
            Ok(map) => {
                out += &format!("yes {} {:?}\n", map.lanes, map.routes);
                for device in &map.devices {
                    out += &format!("{} {:x}/{}\n", device.name(), device.network, device.prefix);
                }
                let (lines, slow) = describe(&map, &speeds);
                out.extend(lines.iter().chain(&slow).map(|line| format!("{line}\n")));
            }
        }
        out.extend(warnings(text).iter().map(|line| format!("{line}\n")));
        out += "\u{1}";
    }
    std::io::stdout().write_all(out.as_bytes())
}
