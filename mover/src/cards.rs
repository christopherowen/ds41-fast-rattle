//! The orders that connect the ranks, the answers to them, and the words of both: kinds 33 to 35. The Rattle package
//! `cards` is the other side, and decides whether what the four ranks say fits together.
//!
//! The mover opens no sockets. It says what the others have to know of its network cards and its slab, and the engines
//! carry that to all ranks. So each rank gets the same orders with the same words here too.

use crate::check;
use crate::error::Result;
use crate::words::{ABSENT, Reader, put_text, put_wide};
use mover_ring::layout::RANKS;
use mover_ring::link::{Card, Cards, Gid};
use mover_ring::mesh::{Offer, Sizes, Way};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Order {
    /// Makes the slab, opens both network cards, and makes the queue pairs for all other ranks.
    Open(Cards),
    /// Connects with all others. These are the answers of all ranks to `Open`, in their order.
    Connect(Box<[Offer; RANKS]>),
    /// Starts the ring, once all ranks are connected. `messages` says whether every rank can send messages to every
    /// other one. The mover's own thread stays on `cpu` from then on, and the threads of the ring stay on others.
    /// Without it, all run anywhere.
    Start { messages: bool, cpu: Option<u32> },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Opened(Box<Offer>),
    /// For each rank, whether messages can go to and from it. A rank can't send itself any.
    Connected {
        messages: [bool; RANKS],
    },
    /// This rank has heard from all others over the ring.
    Started,
}

/// Whether a message is one of these.
pub fn is_one(kind: u32) -> bool {
    (33..=35).contains(&kind)
}

impl Order {
    pub fn kind(&self) -> u32 {
        match self {
            Self::Open(_) => 33,
            Self::Connect(_) => 34,
            Self::Start { .. } => 35,
        }
    }

    pub fn words(&self) -> Vec<u32> {
        let mut words = Vec::new();
        match self {
            Self::Open(cards) => {
                words.push(u32::from(cards.gid));
                cards.names.iter().for_each(|name| put_text(&mut words, name));
            }
            Self::Connect(offers) => offers.iter().for_each(|offer| put_offer(&mut words, offer)),
            Self::Start { messages, cpu } => words.extend([u32::from(*messages), cpu.unwrap_or(ABSENT)]),
        }
        words
    }

    /// The order that has these words, and no others.
    pub fn read(kind: u32, words: &[u32]) -> Result<Self> {
        let mut from = Reader::new(words);
        let order = match kind {
            33 => Self::Open(Cards { gid: from.word() as u8, names: [from.text(), from.text()] }),
            34 => Self::Connect(Box::new(std::array::from_fn(|_| offer(&mut from)))),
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
        Ok(order)
    }
}

impl Answer {
    pub fn kind(&self) -> u32 {
        match self {
            Self::Opened(_) => 33,
            Self::Connected { .. } => 34,
            Self::Started => 35,
        }
    }

    pub fn words(&self) -> Vec<u32> {
        let mut words = Vec::new();
        match self {
            Self::Opened(offer) => put_offer(&mut words, offer),
            Self::Connected { messages } => words.extend(messages.map(u32::from)),
            Self::Started => {}
        }
        words
    }
}

/// Bytes of an address as they are, four in a word.
fn put_gid(to: &mut Vec<u32>, gid: &Gid) {
    to.extend(gid.as_chunks::<4>().0.iter().map(|four| u32::from_le_bytes(*four)));
}

fn gid(from: &mut Reader<'_>) -> Gid {
    let mut gid = [0; 16];
    for four in gid.as_chunks_mut::<4>().0 {
        *four = from.word().to_le_bytes();
    }
    gid
}

fn put_offer(to: &mut Vec<u32>, offer: &Offer) {
    to.push(offer.rank);
    let Sizes { checksum, slab, both_rails, one_phase, most } = offer.sizes;
    for size in [checksum, slab, both_rails, one_phase, most, offer.slab] {
        put_wide(to, size);
    }
    offer.gids.iter().for_each(|gid| put_gid(to, gid));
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
    let rank = from.word();
    let sizes = Sizes {
        checksum: from.wide(),
        slab: from.wide(),
        both_rails: from.wide(),
        one_phase: from.wide(),
        most: from.wide(),
    };
    let (slab, gids) = (from.wide(), [gid(from), gid(from)]);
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
        let words: Vec<u32> = std::iter::once(rank).chain((1..105).map(|i| 1000 * (rank + 1) + i)).collect();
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

    #[test]
    fn each_order_comes_back() {
        let offers = Box::new([0, 1, 2, 3].map(|rank| some_offer(rank).0));
        for order in [
            Order::Open(Cards::default()),
            Order::Connect(offers),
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
        assert!(Order::read(36, &[]).is_err());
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
