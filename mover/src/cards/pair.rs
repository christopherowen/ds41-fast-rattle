//! The mover end of a two-rank meeting. The owner knows the rank and width before Open, which has no count.
//! Only the two CPUs exchange data. A four-rank GPU ring has a separate lifetime in Cluster.

use super::{Answer, Order};
use crate::check;
use crate::error::{Error, Result};
use mover_ring::hosts::Pair;
use mover_ring::mesh::{ConnectedPair, OpenedPair};

pub struct Meeting(Stage);

enum Stage {
    Closed(u32),
    Open(Box<OpenedPair>),
    Connected(Box<ConnectedPair>),
    Started(Box<Pair>),
    Ended,
}

impl Meeting {
    pub fn new(rank: u32) -> Result<Self> {
        check!(rank < 2, "no rank {rank} in a pair");
        Ok(Self(Stage::Closed(rank)))
    }

    /// One answer for each order. Any error ends the meeting and closes the link.
    pub fn meet(&mut self, order: Order) -> Result<Answer> {
        let (next, reply) = match (std::mem::replace(&mut self.0, Stage::Ended), order) {
            (Stage::Closed(rank), Order::Open(cards)) => {
                let opened = OpenedPair::new(rank, &cards)?;
                let reply = Answer::Opened(Box::new(*opened.offer()));
                (Stage::Open(Box::new(opened)), reply)
            }
            (Stage::Open(opened), Order::Connect(offers)) => {
                let (connected, votes) = opened.connect(&offers)?;
                (Stage::Connected(Box::new(connected)), Answer::Connected { messages: votes.to_vec() })
            }
            (Stage::Connected(connected), Order::Start { messages, cpu }) => {
                if let Some(step) = cpu {
                    mover_ring::cpu::stay_on(step as usize)?;
                }
                (Stage::Started(Box::new(connected.start(messages)?)), Answer::Started)
            }
            (_, order) => return Err(Error::new(format!("unexpected order {} for a pair", order.kind()))),
        };
        self.0 = next;
        Ok(reply)
    }

    pub fn pair(&mut self) -> Result<&mut Pair> {
        match &mut self.0 {
            Stage::Started(pair) => Ok(pair),
            _ => Err(Error::new("the pair isn't connected")),
        }
    }

    /// Keep both ends alive until each rank has taken the other's last exchange.
    pub fn close(&mut self) -> Result<()> {
        if let Stage::Started(mut pair) = std::mem::replace(&mut self.0, Stage::Ended) {
            check!(pair.small(&[1])? == [1, 1], "the ranks did not agree to stop");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bad_order_ends_the_meeting() {
        assert!(Meeting::new(2).is_err());
        for rank in 0..2 {
            let mut meeting = Meeting::new(rank).unwrap();
            assert!(meeting.pair().is_err());
            assert!(meeting.meet(Order::OpenCables("map".into())).is_err());
            assert!(matches!(meeting.0, Stage::Ended));
            assert!(meeting.meet(Order::Start { messages: false, cpu: None }).is_err());
            assert!(meeting.pair().is_err());
        }
    }
}
