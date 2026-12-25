//! The orders that connect the ranks, the answers to them, and the words of both: kinds 33 to 36. The Rattle package
//! `cards` is the other side, and decides whether what the two or four ranks say fits together.
//!
//! The mover opens no sockets. It says what the others have to know of its network cards and its slab, and the engines
//! carry that to all ranks. So each rank gets the same orders with the same words here too.
//!
//! The ranks are joined by a switch or by a ring of cables. `Open` is for a switch, and for two ranks that are joined
//! directly. `OpenCables` is for a ring of cables, which has four. All that comes after them is of the same kind.

use crate::check;
use crate::error::Result;
use crate::words::{ABSENT, Reader, put_text, put_wide};
use mover_ring::cables;
use mover_ring::layout::RANKS;
use mover_ring::link::{Card, Cards, Gid};
use mover_ring::mesh::{Offer, Sizes, Way};
use std::path::PathBuf;

/// How many words an offer has. It has four ways, and at two ranks those of the others are zero.
const OFFER: usize = 105;
/// How many words an offer for cables has.
const CABLES: usize = 207;
/// The most bytes that a path may have, without the zero at its end.
const PATH: usize = 4095;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Order {
    /// Makes the slab, opens both network cards, and makes the queue pairs for all other ranks.
    Open(Cards),
    /// The same for a ring of cables. The file says which device is at which cable.
    OpenCables(PathBuf),
    /// Connects with all others. These are the answers of all ranks to `Open`, in their order.
    Connect(Box<[Offer]>),
    /// The same after `OpenCables`.
    ConnectCables(Box<[cables::Offer; RANKS]>),
    /// Starts the ring, once all ranks are connected. `messages` says whether every rank can send messages to every
    /// other one. The mover's own thread stays on `cpu` from then on, and the threads of the ring stay on others.
    /// Without it, all run anywhere.
    Start { messages: bool, cpu: Option<u32> },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Opened(Box<Offer>),
    OpenedCables(Box<cables::Offer>),
    /// For each rank, whether messages can go to and from it. A rank can't send itself any.
    Connected {
        messages: Vec<bool>,
    },
    /// This rank has heard from all others over the ring.
    Started,
}

/// Whether a message is one of these.
pub fn is_one(kind: u32) -> bool {
    (33..=36).contains(&kind)
}

impl Order {
    pub fn kind(&self) -> u32 {
        match self {
            Self::Open(_) => 33,
            Self::Connect(_) | Self::ConnectCables(_) => 34,
            Self::Start { .. } => 35,
            Self::OpenCables(_) => 36,
        }
    }

    pub fn words(&self) -> Vec<u32> {
        let mut words = Vec::new();
        match self {
            Self::Open(cards) => {
                words.push(u32::from(cards.gid));
                cards.names.iter().for_each(|name| put_text(&mut words, name));
            }
            // What isn't text is written as something else, and so it is refused.
            Self::OpenCables(path) => put_text(&mut words, &path.to_string_lossy()),
            Self::Connect(offers) => offers.iter().for_each(|offer| put_offer(&mut words, offer)),
            Self::ConnectCables(offers) => offers.iter().for_each(|offer| put_cables(&mut words, offer)),
            Self::Start { messages, cpu } => words.extend([u32::from(*messages), cpu.unwrap_or(ABSENT)]),
        }
        words
    }

    /// The order that has these words, and no others.
    pub fn read(kind: u32, words: &[u32]) -> Result<Self> {
        let mut from = Reader::new(words);
        let order = match kind {
            33 => Self::Open(Cards { gid: from.word() as u8, names: [from.text(), from.text()] }),
            // Two ranks, four, and four with cables have different lengths, and no other length is one.
            34 if words.len() == CABLES * RANKS => {
                Self::ConnectCables(Box::new(std::array::from_fn(|_| cable_offer(&mut from))))
            }
            34 => {
                let ranks = words.len() / OFFER;
                let fits = matches!(ranks, 2 | 3 | RANKS) && words.len() == OFFER * ranks;
                check!(fits, "{} words aren't the offers of 2, 3, or {RANKS} ranks", words.len());
                Self::Connect((0..ranks).map(|_| offer(&mut from)).collect())
            }
            36 => Self::OpenCables(from.text().into()),
            35 => Self::Start { messages: from.word() == 1, cpu: from.small() },
            _ => return Err(crate::error::Error::new(format!("there is no order {kind}"))),
        };
        check!(order.words() == words, "order {kind} has words that make no sense");
        if let Self::Open(cards) = &order {
            for name in &cards.names {
                let fine = |byte: u8| byte.is_ascii_alphanumeric() || b"_-.".contains(&byte);
                check!((1..64).contains(&name.len()) && name.bytes().all(fine), "a card can't have the name {name:?}");
            }
            check!(cards.names[0] != cards.names[1], "both rails have the card {}", cards.names[0]);
        }
        if let Self::OpenCables(path) = &order {
            let bytes = path.as_os_str().as_encoded_bytes();
            check!((1..=PATH).contains(&bytes.len()) && !bytes.contains(&0), "a map can't have the path {path:?}");
        }
        Ok(order)
    }
}

impl Answer {
    pub fn kind(&self) -> u32 {
        match self {
            Self::Opened(_) => 33,
            Self::Connected { .. } => 34,
            Self::Started => 35,
            Self::OpenedCables(_) => 36,
        }
    }

    pub fn words(&self) -> Vec<u32> {
        let mut words = Vec::new();
        match self {
            Self::Opened(offer) => put_offer(&mut words, offer),
            Self::OpenedCables(offer) => put_cables(&mut words, offer),
            Self::Connected { messages } => words.extend(messages.iter().map(|&one| u32::from(one))),
            Self::Started => {}
        }
        words
    }
}

/// What both kinds of offers begin with.
type Front = (u32, Sizes, u64, [Gid; 2]);

fn put_front(to: &mut Vec<u32>, (rank, sizes, slab, gids): Front) {
    to.push(rank);
    let Sizes { checksum, slab: bytes, both_rails, one_phase, most } = sizes;
    for size in [checksum, bytes, both_rails, one_phase, most, slab] {
        put_wide(to, size);
    }
    gids.iter().for_each(|gid| put_bytes(to, gid));
}

fn front(from: &mut Reader<'_>) -> Front {
    let rank = from.word();
    let sizes = Sizes {
        checksum: from.wide(),
        slab: from.wide(),
        both_rails: from.wide(),
        one_phase: from.wide(),
        most: from.wide(),
    };
    (rank, sizes, from.wide(), [bytes(from), bytes(from)])
}

/// Bytes as they are, four in a word: an address, or what only SparkNet's library understands.
fn put_bytes(to: &mut Vec<u32>, bytes: &[u8]) {
    to.extend(bytes.as_chunks::<4>().0.iter().map(|four| u32::from_le_bytes(*four)));
}

fn bytes<const N: usize>(from: &mut Reader<'_>) -> [u8; N] {
    let mut all = [0; N];
    for four in all.as_chunks_mut::<4>().0 {
        *four = from.word().to_le_bytes();
    }
    all
}

fn put_cables(to: &mut Vec<u32>, offer: &cables::Offer) {
    let cables::Offer { rank, sizes, slab, gids, mesh, host } = offer;
    put_front(to, (*rank, *sizes, *slab, *gids));
    put_bytes(to, mesh);
    put_bytes(to, host);
}

fn cable_offer(from: &mut Reader<'_>) -> cables::Offer {
    let (rank, sizes, slab, gids) = front(from);
    cables::Offer { rank, sizes, slab, gids, mesh: bytes(from), host: bytes(from) }
}

fn put_offer(to: &mut Vec<u32>, offer: &Offer) {
    put_front(to, (offer.rank, offer.sizes, offer.slab, offer.gids));
    for way in &offer.ways {
        for (card, key) in way.cards.iter().zip(way.keys) {
            to.extend([card.exchange.0, card.exchange.1, card.key]);
            put_wide(to, card.address);
            to.extend([card.direct.0, card.direct.1, key]);
        }
        // Only the first rail has messages.
        let card = &way.cards[0];
        to.extend([card.messages.0, card.messages.1, card.messages_key]);
        put_wide(to, card.messages_address);
    }
}

fn offer(from: &mut Reader<'_>) -> Offer {
    let (rank, sizes, slab, gids) = front(from);
    let ways = std::array::from_fn(|_| {
        let mut way = Way::default();
        for (card, key) in way.cards.iter_mut().zip(&mut way.keys) {
            card.exchange = (from.word(), from.word());
            card.key = from.word();
            card.address = from.wide();
            card.direct = (from.word(), from.word());
            *key = from.word();
        }
        let card: &mut Card = &mut way.cards[0];
        card.messages = (from.word(), from.word());
        card.messages_key = from.word();
        card.messages_address = from.wide();
        way
    });
    Offer { rank, sizes, slab, gids, ways }
}

#[cfg(test)]
mod both_sides;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Words that are all different, as an offer.
    pub(crate) fn some_offer(rank: u32) -> (Offer, Vec<u32>) {
        let words: Vec<u32> = std::iter::once(rank).chain((1..OFFER as u32).map(|i| 1000 * (rank + 1) + i)).collect();
        (offer(&mut Reader::new(&words)), words)
    }

    #[test]
    fn an_offer_has_105_words_and_keeps_each() {
        let (offer, words) = some_offer(2);
        let mut again = Vec::new();
        put_offer(&mut again, &offer);
        assert_eq!(again, words);
        assert_eq!((offer.rank, offer.sizes.checksum), (2, 3001 | 3002 << 32));
        assert_eq!(offer.gids[0][..4], 3013u32.to_le_bytes());
        assert_eq!(offer.ways[1].cards[1].direct, (3000 + 21 + 21 + 8 + 5, 3000 + 21 + 21 + 8 + 6));
        assert_eq!(offer.ways[3].cards[0].messages_address, 3103 | 3104 << 32);
        assert_eq!(offer.ways[3].cards[1].messages_address, 0);
    }

    pub(crate) fn some_cables(rank: u32) -> (cables::Offer, Vec<u32>) {
        let words: Vec<u32> = std::iter::once(rank).chain((1..CABLES as u32).map(|i| 1000 * (rank + 1) + i)).collect();
        (cable_offer(&mut Reader::new(&words)), words)
    }

    #[test]
    fn an_offer_for_cables_has_207_words_and_begins_like_the_other() {
        let (offer, words) = some_cables(2);
        assert_eq!(Answer::OpenedCables(Box::new(offer)).words(), words);
        let other = some_offer(2).0;
        assert_eq!((offer.rank, offer.sizes, offer.slab, offer.gids), (2, other.sizes, other.slab, other.gids));
        assert_eq!(offer.mesh[..4], 3021u32.to_le_bytes());
        assert_eq!(offer.host[..4], 3089u32.to_le_bytes());
        assert_eq!(offer.host[468..], 3206u32.to_le_bytes());
    }

    #[test]
    fn each_order_comes_back() {
        let offers = Box::new([0, 1, 2, 3].map(|rank| some_offer(rank).0));
        let with_cables = Box::new([0, 1, 2, 3].map(|rank| some_cables(rank).0));
        for order in [
            Order::Open(Cards::default()),
            Order::OpenCables("/etc/ds41/ring.json".into()),
            Order::Connect(offers),
            Order::ConnectCables(with_cables),
            Order::Start { messages: true, cpu: Some(5) },
            Order::Start { messages: false, cpu: None },
        ] {
            assert!(is_one(order.kind()));
            assert_eq!(Order::read(order.kind(), &order.words()), Ok(order.clone()));
            let words = order.words();
            assert!(Order::read(order.kind(), &words[1..]).is_err());
            assert!(Order::read(order.kind(), &[words, vec![0]].concat()).is_err());
        }
        assert_eq!(Order::Start { messages: true, cpu: Some(5) }.words(), [1, 5]);
        assert!(Order::read(35, &[2, 5]).is_err());
        assert!(Order::read(37, &[]).is_err());
    }

    /// Two, three, or four switch offers have 210, 315, or 420 words. Cables always need four ranks.
    #[test]
    fn two_ranks_have_half_the_words() {
        for (ranks, count) in [(2, 210), (3, 315), (4, 420)] {
            let offers: Box<[Offer]> = (0..ranks).map(|rank| some_offer(rank).0).collect();
            let order = Order::Connect(offers);
            assert_eq!(order.words().len(), count);
            let mut words = order.words();
            assert_eq!(Order::read(34, &words), Ok(order));
            assert!(Order::read(34, &words[..count - 1]).is_err());
            words.push(0);
            assert!(Order::read(34, &words).is_err());
            let messages: Vec<bool> = (0..ranks).map(|rank| rank != 1).collect();
            let answer = Answer::Connected { messages }.words();
            assert_eq!(answer, [1, 0, 1, 1][..ranks as usize]);
        }
        let words = |ranks: u32| (0..ranks).flat_map(|rank| some_offer(rank).1).collect::<Vec<_>>();
        for ranks in [0, 1, 5, 8] {
            assert!(Order::read(34, &words(ranks)).is_err(), "{ranks} ranks");
        }
        let cables: Vec<u32> = (0..2).flat_map(|rank| some_cables(rank).1).collect();
        assert!(Order::read(34, &cables).is_err());
    }

    /// The first word is the index of the address, and whatever the engine says there reaches the cards.
    #[test]
    fn the_index_of_an_address_stays() {
        let order = Order::Open(Cards { gid: 5, ..Cards::default() });
        assert_eq!(order.words()[0], 5);
        assert!(matches!(Order::read(33, &order.words()), Ok(Order::Open(Cards { gid: 5, .. }))));
    }

    #[test]
    fn a_path_has_1_to_4095_bytes() {
        let read = |path: &str| Order::read(36, &Order::OpenCables(path.into()).words());
        for path in ["m", "/a b/ü.json", &"x".repeat(4095)] {
            assert_eq!(read(path), Ok(Order::OpenCables(path.into())));
        }
        for path in ["", "a\0b", &"x".repeat(4096)] {
            assert!(read(path).is_err());
        }
        assert_eq!(Order::OpenCables("map.j".into()).words(), [5, u32::from_le_bytes(*b"map."), u32::from(b'j')]);
        // Bytes behind the end, a length that isn't there, and what isn't text.
        for words in [[5, u32::from_le_bytes(*b"map."), 0x6a6a], [9, 0x6a6a_6a6a, 0x6a6a_6a6a], [5, 0xff, 0x6a]] {
            assert!(Order::read(36, &words).is_err());
        }
    }

    #[test]
    fn a_name_has_to_be_one_of_a_card() {
        for (names, fine) in [
            (["a", "b"], true),
            (["mlx5_0", "roceP2p1s0f0"], true),
            (["a", "a"], false),
            (["", "b"], false),
            (["a", "../b"], false),
            (["a", "b\0"], false),
        ] {
            let order = Order::Open(Cards { names: names.map(String::from), gid: 3 });
            assert_eq!(Order::read(33, &order.words()).is_ok(), fine, "{names:?}");
        }
        let mut words = Order::Open(Cards::default()).words();
        words[0] = 256;
        assert!(Order::read(33, &words).is_err());
    }
}
