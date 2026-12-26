//! How four ranks are cabled, if no switch joins them: `ds41_sparknet_config.hpp`.
//!
//! The map is a file in SparkNet's format, with one entry for each rank. Each rank reads its own: the devices of its
//! two cables, and their networks. The parser takes what the one of ds41-fast takes, refuses what it refuses, and says
//! why in the same words. `tests/trace/verbs/maps.py` compares them.

#![forbid(unsafe_code)]

use crate::check;
use crate::error::{During, Error, Result};
use crate::layout::RANKS;
use std::ffi::{CStr, CString};
use std::net::Ipv4Addr;
use std::path::Path;

/// The most devices of a rank: `kSparknetMaxLocalHcas`.
pub const DEVICES: usize = 4;
/// The most devices of a cable. A port is two devices, as it sits on two PCIe links: `kSparknetPortFunctions`.
pub const LANES: usize = 2;

/// A network card's device, and the network that it is in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub name: CString,
    /// An address of the network, and how many bits of it all addresses there share.
    pub network: u32,
    pub prefix: u32,
}

impl Device {
    pub fn name(&self) -> String {
        self.name.to_string_lossy().into_owned()
    }
}

/// What the map says of one rank: `SparknetRankConfig`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Map {
    pub rank: u32,
    pub devices: Vec<Device>,
    /// How many devices each cable has.
    pub lanes: usize,
    /// The device for a rank and a lane, at `rank * lanes + lane`. -1 if no cable leads there.
    pub routes: [i32; RANKS * DEVICES],
}

/// Text that is read from the front.
struct Reader<'a> {
    text: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(text: &'a [u8]) -> Self {
        Self { text, at: 0 }
    }

    /// The next byte that is no space.
    fn next(&mut self) -> Option<u8> {
        while self.text.get(self.at).is_some_and(|byte| b" \n\r\t".contains(byte)) {
            self.at += 1;
        }
        self.text.get(self.at).copied()
    }

    /// Whether `wanted` comes next. If so, this goes on after it.
    fn takes(&mut self, wanted: u8) -> bool {
        let found = self.next() == Some(wanted);
        self.at += usize::from(found);
        found
    }

    /// A text as it is: `parse_json_string`.
    fn string(&mut self) -> Option<Vec<u8>> {
        self.quoted(false)
    }

    /// A name or an address: `parse_json_string` with `plain`. The library takes these up to a zero byte, so a control
    /// character is refused, and so is any escape but `\"`, `\\` and `\/`.
    fn name(&mut self) -> Option<Vec<u8>> {
        self.quoted(true)
    }

    fn quoted(&mut self, plain: bool) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        if self.text.get(self.at) != Some(&b'"') {
            return None;
        }
        self.at += 1;
        loop {
            let byte = self.byte()?;
            out.push(match byte {
                b'"' => return Some(out),
                b'\\' => match self.byte()? {
                    other if plain && !b"\"\\/".contains(&other) => return None,
                    b'b' => 8,
                    b'f' => 12,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    other => other,
                },
                byte if plain && byte < 0x20 => return None,
                byte => byte,
            });
        }
    }

    fn byte(&mut self) -> Option<u8> {
        let byte = *self.text.get(self.at)?;
        self.at += 1;
        Some(byte)
    }

    /// Everything from an opening brace or bracket to the one that closes it: `skip_balanced_block`.
    fn block(&mut self, open: u8, close: u8) -> Option<&'a [u8]> {
        let start = self.at;
        if self.text.get(start) != Some(&open) {
            return None;
        }
        let mut depth = 0u32;
        loop {
            match self.text.get(self.at)? {
                b'"' => {
                    self.string()?;
                    continue;
                }
                byte if *byte == open => depth += 1,
                byte if *byte == close => depth -= 1,
                _ => {}
            }
            self.at += 1;
            if depth == 0 {
                return Some(&self.text[start..self.at]);
            }
        }
    }

    /// A number or a word, up to the next space, comma or closing bracket.
    fn word(&mut self, ends: &[u8]) -> &'a [u8] {
        let start = self.at;
        while self.text.get(self.at).is_some_and(|byte| !ends.contains(byte)) {
            self.at += 1;
        }
        &self.text[start..self.at]
    }

    /// `skip_json_value`
    fn skip(&mut self) -> Option<()> {
        match self.next()? {
            b'"' => self.string().map(|_| ()),
            b'{' => self.block(b'{', b'}').map(|_| ()),
            b'[' => self.block(b'[', b']').map(|_| ()),
            _ => (!self.word(b",}] \n\r\t").is_empty()).then_some(()),
        }
    }
}

/// The text of an object from the value of `key` on: `find_object_field`. If the key is there twice, the first one
/// counts.
fn field<'a>(object: &'a [u8], key: &[u8]) -> Option<Reader<'a>> {
    let mut reader = Reader::new(object);
    if !reader.takes(b'{') {
        return None;
    }
    loop {
        reader.next()?;
        let found = reader.string()?;
        if !reader.takes(b':') {
            return None;
        }
        reader.next()?;
        if found == key {
            return Some(reader);
        }
        reader.skip()?;
        if !reader.takes(b',') {
            return None;
        }
    }
}

/// `parse_strict_nonneg_int`, for numbers below `end`.
fn number(digits: &[u8], end: u32) -> Option<u32> {
    let plain = !digits.is_empty() && digits.iter().all(u8::is_ascii_digit);
    let value = digits.iter().fold(0u32, |sum, digit| sum.saturating_mul(10).saturating_add(u32::from(digit & 15)));
    (plain && value < end).then_some(value)
}

/// An address and the length of its network's part: `parse_cidr_v4`.
fn network(text: &[u8]) -> Option<(u32, u32)> {
    let slash = text.iter().position(|byte| *byte == b'/')?;
    let address: Ipv4Addr = std::str::from_utf8(&text[..slash]).ok()?.parse().ok()?;
    Some((address.into(), number(&text[slash + 1..], 33)?))
}

fn plain(text: &[u8]) -> std::borrow::Cow<'_, str> {
    String::from_utf8_lossy(text)
}

/// The entry for a rank in the list `nodes`.
fn node(text: &[u8], rank: u32) -> Result<&[u8]> {
    let mut nodes = field(text, b"nodes").ok_or_else(|| Error("the map missing \"nodes\" array".into()))?;
    check!(nodes.takes(b'['), "the map malformed \"nodes\" array");
    let (mut found, mut comma) = (None, false);
    loop {
        let Some(next) = nodes.next() else { break };
        if next == b']' {
            check!(!comma, "the map trailing comma in \"nodes\" array");
            return found.ok_or_else(|| Error(format!("the map has no node entry for rank {rank}")));
        }
        check!(next == b'{', "the map unexpected token in nodes array");
        let object = nodes.block(b'{', b'}').ok_or_else(|| Error("the map unterminated node object".into()))?;
        if let Some(mut value) = field(object, b"rank") {
            let its = number(value.word(b",} \n\r\t"), RANKS as u32);
            let its = its.ok_or_else(|| Error("the map invalid node rank value".into()))?;
            if its == rank {
                check!(found.is_none(), "the map duplicate node entry for rank {rank}");
                found = Some(object);
            }
        }
        comma = nodes.takes(b',');
        if !comma && let Some(next) = nodes.next() {
            check!(next == b']', "the map expected ',' or ']' in nodes array");
        }
    }
    Err(Error("the map unterminated \"nodes\" array".into()))
}

/// The devices and their networks: `roce_subnets`.
fn devices(block: &[u8]) -> Result<Vec<Device>> {
    let mut found: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let (mut reader, mut comma) = (Reader { text: block, at: 1 }, false);
    loop {
        let Some(next) = reader.next() else {
            return Err(Error("the map unterminated roce_subnets object".into()));
        };
        if next == b'}' {
            check!(!comma, "the map trailing comma in roce_subnets");
            break;
        }
        let name = reader.name().filter(|name| !name.is_empty());
        let name = name.ok_or_else(|| Error("the map malformed HCA key in roce_subnets".into()))?;
        check!(reader.takes(b':'), "the map expected ':' in roce_subnets");
        reader.next();
        let net = reader.name().ok_or_else(|| Error("the map malformed CIDR string in roce_subnets".into()))?;
        check!(
            found.iter().all(|(other, _)| *other != name),
            "the map duplicate HCA '{}' in roce_subnets",
            plain(&name)
        );
        found.push((name, net));
        comma = reader.takes(b',');
        if !comma && let Some(next) = reader.next() {
            check!(next == b'}', "the map unexpected token in roce_subnets");
        }
    }
    check!((1..=DEVICES).contains(&found.len()), "invalid HCA count in roce_subnets: {}", found.len());
    let device = |(name, net): (Vec<u8>, Vec<u8>)| {
        let (network, prefix) =
            network(&net).ok_or_else(|| Error(format!("invalid CIDR in roce_subnets: {}", plain(&net))))?;
        // `Reader::name` takes no zero byte.
        let name = CString::new(name).map_err(|_| Error("the map malformed HCA key in roce_subnets".into()))?;
        Ok(Device { name, network, prefix })
    };
    found.into_iter().map(device).collect()
}

/// The devices of the cables to each rank: `roce_peer_hcas`. Returns how many each cable has too.
fn cables(block: &[u8], rank: u32, devices: &[Device]) -> Result<([Vec<usize>; RANKS], usize)> {
    let (mut cables, mut lanes): ([Vec<usize>; RANKS], usize) = Default::default();
    let (mut reader, mut comma) = (Reader { text: block, at: 1 }, false);
    loop {
        let Some(next) = reader.next() else {
            return Err(Error("the map unterminated roce_peer_hcas object".into()));
        };
        if next == b'}' {
            check!(!comma, "the map trailing comma in roce_peer_hcas");
            break;
        }
        let key = reader.string().ok_or_else(|| Error("the map malformed peer key in roce_peer_hcas".into()))?;
        let peer = number(&key, RANKS as u32).filter(|peer| *peer != rank);
        let key = plain(&key);
        let peer = peer.ok_or_else(|| Error(format!("the map invalid peer rank key '{key}' in roce_peer_hcas")))?;
        let cable = &mut cables[peer as usize];
        check!(cable.is_empty(), "the map duplicate peer rank key '{key}' in roce_peer_hcas");
        check!(reader.takes(b':'), "the map expected ':' in roce_peer_hcas");
        check!(reader.takes(b'['), "the map expected '[' for peer HCA list");
        let mut more = false;
        loop {
            let Some(next) = reader.next() else { return Err(Error("the map unterminated peer HCA list".into())) };
            if next == b']' {
                check!(!more, "the map trailing comma in peer HCA list");
                break;
            }
            let name = reader.string().ok_or_else(|| Error("the map malformed HCA name in roce_peer_hcas".into()))?;
            let index = devices.iter().position(|device| device.name.as_bytes() == name);
            let name = plain(&name);
            let index =
                index.ok_or_else(|| Error(format!("HCA '{name}' in roce_peer_hcas missing from roce_subnets")))?;
            check!(!cable.contains(&index), "HCA '{name}' is listed twice for peer {key} in roce_peer_hcas");
            cable.push(index);
            more = reader.takes(b',');
            if !more && let Some(next) = reader.next() {
                check!(next == b']', "the map unexpected token in peer HCA list");
            }
        }
        reader.takes(b']');
        check!(
            (1..=LANES).contains(&cable.len()),
            "roce_peer_hcas lists {} HCAs for peer {key}; a cable has one or two (the two PCIe functions of its port)",
            cable.len()
        );
        check!(lanes == 0 || lanes == cable.len(), "mismatched stripe count in roce_peer_hcas for peer {key}");
        lanes = cable.len();
        comma = reader.takes(b',');
        if !comma && let Some(next) = reader.next() {
            check!(next == b'}', "the map unexpected token in roce_peer_hcas");
        }
    }
    check!(lanes != 0, "invalid stripe count in roce_peer_hcas");
    Ok((cables, lanes))
}

impl Map {
    /// The entry of `rank`, which must have a cable to the rank before it and to the one after it, and no others:
    /// `load_rank_config_from_json_text` for `ring4`.
    pub fn parse(text: &[u8], rank: u32) -> Result<Self> {
        check!((rank as usize) < RANKS, "rank out of range for TP4 sparknet map: {rank}");
        let node = node(text, rank)?;
        let object = |key| field(node, key).and_then(|mut value| value.block(b'{', b'}'));
        let (Some(peers), Some(networks)) = (object(b"roce_peer_hcas"), object(b"roce_subnets")) else {
            return Err(Error(format!("rank {rank} missing roce_peer_hcas or roce_subnets in the map")));
        };
        let devices = devices(networks)?;
        let (cables, lanes) = cables(peers, rank, &devices)?;
        let (after, before) = ((rank + 1) % 4, (rank + 3) % 4);
        let has = |rank: u32| !cables[rank as usize].is_empty();
        check!(
            has(after) && has(before) && !has(rank ^ 2),
            "ring4 topology requires routes strictly to physical neighbors ({before}, {after})"
        );
        let mut routes = [-1; RANKS * DEVICES];
        for (to, cable) in cables.iter().enumerate() {
            for (lane, device) in cable.iter().enumerate() {
                routes[to * lanes + lane] = *device as i32;
            }
        }
        Ok(Self { rank, devices, lanes, routes })
    }

    /// The same from a file, whose text it returns too.
    pub fn load(path: &Path, rank: u32) -> Result<(Self, Vec<u8>)> {
        let read = std::fs::read(path).map_err(|error| Error(error.to_string()));
        let parsed = read.and_then(|text| Ok((Self::parse(&text, rank)?, text)));
        parsed.during(format!("rank {rank} can't use the map {}", path.display()))
    }

    pub fn names(&self) -> impl Iterator<Item = &CStr> {
        self.devices.iter().map(|device| device.name.as_c_str())
    }

    /// The devices of the cable to a neighbour, or none.
    pub fn cable(&self, to: u32) -> impl Iterator<Item = usize> {
        let start = to as usize * self.lanes;
        self.routes[start..start + self.lanes].iter().filter_map(|device| usize::try_from(*device).ok())
    }

    /// The ranks that this one has cables to.
    pub fn neighbours(&self) -> [u32; 2] {
        [(self.rank + 1) % 4, (self.rank + 3) % 4]
    }

    /// A device with its cable, for a message.
    fn at_cable(&self, device: usize) -> String {
        let to = self.neighbours().into_iter().find(|to| self.cable(*to).any(|one| one == device));
        let name = self.devices[device].name();
        to.map_or_else(|| name.clone(), |to| format!("{name}, at the cable to rank {to}"))
    }

    /// The cable to a neighbour with its devices, for a message.
    pub fn cable_to(&self, to: u32) -> String {
        let names: Vec<_> = self.cable(to).map(|device| self.devices[device].name()).collect();
        format!("the cable to rank {to} ({})", names.join(", "))
    }

    /// Says what a device in `error` is for. `cards` has the names of the devices that this node has.
    pub fn explain(&self, error: &str, cards: &[String]) -> String {
        let mut said = format!("rank {}: {error}", self.rank);
        let word = |byte: char| !(byte.is_alphanumeric() || b"_-.".contains(&(byte as u8)));
        for (i, device) in self.devices.iter().enumerate() {
            let name = device.name();
            if !error.split(word).any(|word| word == name) {
                continue;
            }
            said += &format!(". The map has {}", self.at_cable(i));
            if !cards.is_empty() && !cards.contains(&name) {
                said += &format!(". This node has {}", cards.join(", "));
            } else if error.contains("not active") {
                said += ". Is that cable plugged in at both ends?";
            } else if error.contains("GID") {
                said += ". Has the interface its address, or are two cables swapped in the map?";
            }
        }
        said
    }

    /// Which way a write to `to` leaves this rank, for a message. The opposite rank is reached both ways.
    pub fn way_to(&self, to: u32, rail: usize) -> String {
        let far = to == self.rank ^ 2;
        let next = if far { self.neighbours()[rail % 2] } else { to };
        let device = self.cable(next).nth(if far { 0 } else { rail % self.lanes });
        device.map_or_else(String::new, |device| format!(" through {}", self.at_cable(device)))
    }

    /// The ports without a cable, in the system's folder for such devices, as the end of a message.
    pub fn dark_ports(&self, root: &Path) -> String {
        let is_dark = |name: &str| {
            // "1: DOWN" or "4: ACTIVE"
            let state = std::fs::read_to_string(root.join(name).join("ports/1/state")).unwrap_or_default();
            !state.is_empty() && !state.trim().ends_with("ACTIVE")
        };
        let dark = (0..self.devices.len()).filter(|i| is_dark(&self.devices[*i].name()));
        dark.map(|i| format!(". The port of {}, is down", self.at_cable(i))).collect()
    }
}

/// Where Linux tells about such devices.
pub const SYSTEM: &str = "/sys/class/infiniband";

/// The bits that all addresses of a network share.
fn shared(network: u32, prefix: u32) -> u32 {
    network & u32::MAX.checked_shl(32 - prefix).unwrap_or(0)
}

/// Compares both ends of every cable, and returns what looks wrong: `ring_map_warnings`.
pub fn warnings(text: &[u8]) -> Vec<String> {
    let (mut out, mut maps) = (Vec::new(), Vec::new());
    for rank in 0..RANKS as u32 {
        match Map::parse(text, rank) {
            Ok(map) => maps.push(map),
            Err(error) => out.push(format!("map entry of rank {rank}: {error}")),
        }
    }
    if !out.is_empty() {
        return out;
    }
    for map in &maps {
        let rank = map.rank;
        if let Some(both) = map.cable((rank + 1) % 4).find(|device| map.cable((rank + 3) % 4).any(|it| it == *device)) {
            let name = map.devices[both].name();
            out.push(format!("rank {rank} lists {name} for both neighbors; each cable has its own port"));
        }
    }
    let mut seen: Vec<(u32, u32)> = Vec::new();
    for one in &maps {
        let two = &maps[(one.rank as usize + 1) % RANKS];
        let cable = format!("cable between rank {} and rank {}", one.rank, two.rank);
        if one.lanes != two.lanes {
            out.push(format!("{cable}: {} HCAs at one end, {} at the other", one.lanes, two.lanes));
            continue;
        }
        for (lane, (here, there)) in one.cable(two.rank).zip(two.cable(one.rank)).enumerate() {
            let (here, there) = (&one.devices[here], &two.devices[there]);
            let network = shared(here.network, here.prefix);
            if (network, here.prefix) != (shared(there.network, there.prefix), there.prefix) {
                out.push(format!(
                    "{cable}: position {lane} of roce_peer_hcas has different subnets ({}, {}); list the devices in \
                     the same order",
                    here.name(),
                    there.name()
                ));
                continue;
            }
            let meets = |(other, prefix): &(u32, u32)| {
                let prefix = here.prefix.min(*prefix);
                shared(*other, prefix) == shared(network, prefix)
            };
            if seen.iter().any(meets) {
                out.push(format!(
                    "{cable}: the subnet of {} is also used elsewhere on the ring; a ring needs eight separate subnets",
                    here.name()
                ));
            }
            seen.push((network, here.prefix));
        }
    }
    out
}

/// How fast a device's port is, and the longest packet that its network takes. 0 is unknown: `HcaLinkInfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Speed {
    pub gigabits: u32,
    pub mtu: u32,
}

impl Speed {
    /// Asks the system, in its folder for such devices: `read_hca_link_info`.
    pub fn of(root: &Path, device: &str) -> Self {
        let folder = root.join(device);
        let number = |path: &Path| {
            let text = std::fs::read_to_string(path).unwrap_or_default();
            let digits = text.trim_start().split(|c: char| !c.is_ascii_digit()).next().and_then(|it| it.parse().ok());
            digits.unwrap_or(0)
        };
        // "200 Gb/sec (4X HDR)"
        let gigabits = Some(number(&folder.join("ports/1/rate"))).filter(|rate| *rate < 100_000).unwrap_or(0);
        let nets = std::fs::read_dir(folder.join("device/net")).into_iter().flatten().flatten();
        let mtu = nets.map(|net| number(&net.path().join("mtu"))).find(|mtu| *mtu > 0).unwrap_or(0);
        Self { gigabits, mtu }
    }
}

/// A line for each cable, and what costs speed: `describe_links`.
pub fn describe(map: &Map, speeds: &[Speed]) -> (Vec<String>, Vec<String>) {
    let (mut lines, mut slow) = (Vec::new(), Vec::new());
    for to in (0..RANKS as u32).filter(|to| map.cable(*to).next().is_some()) {
        let link = format!("link to rank {to}");
        let names = map.cable(to).map(|device| map.devices[device].name()).collect::<Vec<_>>().join(" + ");
        let least = |of: fn(&Speed) -> u32| {
            let known = map.cable(to).filter_map(|device| speeds.get(device)).map(of).filter(|value| *value > 0);
            known.min().unwrap_or(0)
        };
        let (gigabits, mtu) = (least(|speed| speed.gigabits), least(|speed| speed.mtu));
        let or = |value: u32, unit: &str, unknown: &str| {
            if value > 0 { format!("{value}{unit}") } else { unknown.to_string() }
        };
        lines.push(format!(
            "{link}: {names} ({} of {LANES} PCIe functions, port {}, MTU {})",
            map.lanes,
            or(gigabits, " Gb/s", "rate unknown"),
            or(mtu, "", "unknown")
        ));
        if map.lanes < LANES {
            slow.push(format!(
                "{link} uses only one PCIe function ({names}), about half of a 200G cable. Give both functions of the \
                 port an address in their own subnet and list both in roce_peer_hcas (docs/switchless-ring.md)"
            ));
        }
        if (1..200).contains(&gigabits) {
            slow.push(format!("{link} runs at {gigabits} Gb/s, not 200; check the cable"));
        }
        // Below this RoCE can't use its packets of 4,096 bytes.
        if (1..4200).contains(&mtu) {
            slow.push(format!("{link} has MTU {mtu}; set 9000 on both ends"));
        }
    }
    (lines, slow)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The map of `docs/switchless-ring.md`.
    pub fn example() -> String {
        let node = |rank: u32| {
            let cable = |to: u32, port: u32| format!("\"{to}\": [\"rocep1s0f{port}\", \"roceP2p1s0f{port}\"]");
            let nets = |port: u32, low: u32| {
                let net = [12, 23, 34, 14][low as usize];
                format!("\"rocep1s0f{port}\": \"10.{net}.1.0/24\", \"roceP2p1s0f{port}\": \"10.{net}.2.0/24\"")
            };
            format!(
                "{{\"name\": \"spark-0{}\", \"rank\": {rank}, \"roce_peer_hcas\": {{{}, {}}}, \
                 \"roce_subnets\": {{{}, {}}}}}",
                rank + 1,
                cable((rank + 1) % 4, 0),
                cable((rank + 3) % 4, 1),
                nets(0, rank),
                nets(1, (rank + 3) % 4)
            )
        };
        format!("{{\"schema_version\": 1, \"nodes\": [{}]}}", (0..4).map(node).collect::<Vec<_>>().join(", "))
    }

    #[test]
    fn the_example_is_a_ring() {
        let text = example();
        assert_eq!(warnings(text.as_bytes()), Vec::<String>::new());
        let map = Map::parse(text.as_bytes(), 1).unwrap();
        assert_eq!((map.lanes, map.devices.len()), (2, 4));
        assert_eq!(map.routes[..8], [2, 3, -1, -1, 0, 1, -1, -1]);
        assert_eq!((map.devices[2].network, map.devices[2].prefix), (0x0A0C_0100, 24));
        let (lines, slow) = describe(&map, &[Speed { gigabits: 200, mtu: 9000 }; 4]);
        assert!(lines[0].ends_with("rocep1s0f1 + roceP2p1s0f1 (2 of 2 PCIe functions, port 200 Gb/s, MTU 9000)"));
        assert!(lines.len() == 2 && slow.is_empty());
    }

    #[test]
    fn two_ends_of_a_cable_have_to_match() {
        let crossed = example().replacen("\"rocep1s0f1\", \"roceP2p1s0f1\"", "\"roceP2p1s0f1\", \"rocep1s0f1\"", 1);
        let found = warnings(crossed.as_bytes());
        assert!(found.len() == 2 && found[0].contains("different subnets"), "{found:?}");
    }

    #[test]
    fn a_message_names_the_card_and_its_cable() {
        let map = Map::parse(example().as_bytes(), 1).unwrap();
        let cards = ["rocep1s0f0", "roceP2p1s0f0"].map(String::from);
        let said = map.explain("RDMA device rocep1s0f1 not found", &cards);
        assert_eq!(
            said,
            "rank 1: RDMA device rocep1s0f1 not found. The map has rocep1s0f1, at the cable to rank 0. This node has \
             rocep1s0f0, roceP2p1s0f0"
        );
        let said = map.explain("RDMA device rocep1s0f0 port 1 not active", &cards);
        assert!(said.ends_with("has rocep1s0f0, at the cable to rank 2. Is that cable plugged in at both ends?"));
        assert_eq!(map.explain("no memory for rocep1s0f", &cards), "rank 1: no memory for rocep1s0f");

        // The opposite rank is reached both ways, and always through the first device of a cable.
        assert_eq!(map.way_to(0, 1), " through roceP2p1s0f1, at the cable to rank 0");
        assert_eq!(map.way_to(3, 0), " through rocep1s0f0, at the cable to rank 2");
        assert_eq!(map.way_to(3, 1), " through rocep1s0f1, at the cable to rank 0");
    }

    #[test]
    fn a_port_without_a_cable_is_dark() {
        let map = Map::parse(example().as_bytes(), 1).unwrap();
        let root = std::env::temp_dir().join(format!("ports-{}", std::process::id()));
        assert_eq!(map.dark_ports(&root), "");
        for (name, state) in [("rocep1s0f0", "4: ACTIVE\n"), ("rocep1s0f1", "1: DOWN\n")] {
            let folder = root.join(name).join("ports/1");
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::write(folder.join("state"), state).unwrap();
        }
        assert_eq!(map.dark_ports(&root), ". The port of rocep1s0f1, at the cable to rank 0, is down");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_zero_byte_is_refused() {
        for at in ["10.12.1.0/24", "rocep1s0f0"] {
            let text = example().replace(at, &format!("{}\0{}", &at[..at.len() - 3], &at[at.len() - 3..]));
            assert!(Map::parse(text.as_bytes(), 0).is_err());
        }
    }
}
