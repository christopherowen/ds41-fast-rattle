//! Whom a rank waits for if something doesn't come in time, in words for a person. ds41-fast only says that a peer is
//! late.

#![forbid(unsafe_code)]

use crate::layout::{Flag, PEERS, SLOTS, Slot, slot_of};
use crate::map::Map;
use crate::rounds::{Job, Route, Way, WorldJob, around, both_rails, both_rails_world, check, check_world, gives, partner, reads, route, turn};
use crate::slab::{Slab, is_up};
use crate::topology::WorldSize;
use std::sync::atomic::Ordering::{Acquire, Relaxed};

/// A part of what rank `from` sends, and whether it is there. Rank `by` hands it over: in a ring of cables what the
/// opposite rank sends comes through a neighbour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub from: u32,
    pub by: u32,
    pub came: bool,
}

/// Through which neighbour the opposite rank's part of a rail comes: the first one goes forward, the second one back.
pub fn hands_over(me: u32, from: u32, rail: usize) -> u32 {
    if from == me ^ 2 { (me + [3, 1][rail % 2]) % 4 } else { from }
}

/// Says what is missing, or nothing if all of it is there. `map` has the cables, if there are some.
pub fn say(me: u32, parts: &[Part], map: Option<&Map>) -> Option<String> {
    let missing = |from: u32, by: u32| parts.iter().any(|part| (part.from, part.by, part.came) == (from, by, false));
    let some =
        |from: u32| if parts.iter().any(|part| part.from == from && part.came) { "only a part" } else { "nothing" };
    let mut said = Vec::new();
    let Some(map) = map else {
        for from in (0..4).filter(|from| missing(*from, *from)) {
            said.push(format!(
                "{} came from rank {from}, which is late, waits itself or has stopped, or its network is down",
                some(from)
            ));
        }
        return (!said.is_empty()).then(|| said.join("; "));
    };
    let near = map.neighbours();
    let direct = near.map(|by| missing(by, by));
    let through = near.map(|by| parts.iter().any(|part| part.by == by && part.from != by && !part.came));
    if direct == [false; 2] && near.iter().all(|by| missing(me ^ 2, *by)) {
        return Some(format!(
            "nothing came from rank {}, neither way around. It is late, waits itself or has stopped",
            me ^ 2
        ));
    }
    for (i, by) in near.into_iter().enumerate() {
        let cable = map.cable_to(by);
        if direct[i] {
            said.push(format!(
                "{} came from rank {by} over {cable}. That rank is late, waits itself or has stopped, or the cable is \
                 dead",
                some(by)
            ));
        } else if through[i] {
            let from = (0..4).find(|from| *from != by && missing(*from, by)).unwrap_or(me ^ 2);
            said.push(format!(
                "rank {by} didn't pass on what rank {from} sent, over {cable}. Rank {by} has no time for it, or the \
                 cable between these two is dead"
            ));
        }
    }
    (!said.is_empty()).then(|| said.join("; "))
}

/// The parts of the first step of an operation that isn't complete. What comes later waits for it.
fn first_gap(steps: impl IntoIterator<Item = Vec<Part>>) -> Vec<Part> {
    steps.into_iter().find(|parts| parts.iter().any(|part| !part.came)).unwrap_or_default()
}

/// What a rank waits for in an operation, one step after the other.
struct Waits<'a> {
    me: u32,
    cables: bool,
    slot: &'a Slot,
    seq: u64,
    flags: u32,
}

impl Waits<'_> {
    fn part(&self, from: u32, by: u32, flag: &Flag) -> Part {
        Part { from, by, came: is_up(&flag.0, self.seq) }
    }

    /// A piece with `len` bytes from the peer of an area.
    fn piece(&self, area: u32, flags: &[Flag; 2], len: u64) -> impl Iterator<Item = Part> {
        let from = partner(self.me, area);
        let rails = if both_rails(self.flags, len, self.cables) { 2 } else { 1 };
        let by = |rail| if self.cables { hands_over(self.me, from, rail) } else { from };
        let parts: Vec<Part> = (0..rails).map(|rail| self.part(from, by(rail), &flags[rail])).collect();
        parts.into_iter()
    }

    /// Match Worker::run_world. The phase barrier involves all active peers,
    /// but only the root sends data for a broadcast. TP3 swaps the two RX areas at the sender.
    fn all_world(&self, job: &WorldJob, enabled: bool, threshold: u64) -> Vec<Part> {
        let (mut ready, mut shares, mut data) = (Vec::new(), Vec::new(), Vec::new());
        for area in 0..job.world.peers() {
            let Some((peer, remote)) = job.remote_area(self.me, area as u32) else { continue };
            if job.in_phases || job.needs_rx_credit {
                ready.push(self.part(peer, peer, &self.slot.phase[area]));
            }
            if !job.rank_sends(peer) {
                continue;
            }
            let piece = |out: &mut Vec<Part>, flags: &[Flag; 2], len| {
                let rails = 1 + usize::from(both_rails_world(self.flags, len, enabled, threshold));
                out.extend(flags[..rails].iter().map(|flag| self.part(peer, peer, flag)));
            };
            let first = job.first(0, self.me, remote).len;
            if job.has_sum() {
                piece(&mut shares, &self.slot.part_came[area], first);
                piece(&mut data, &self.slot.came[area], job.second(0, peer).len);
            } else {
                piece(&mut data, &self.slot.came[area], first);
            }
        }
        first_gap([ready, shares, data])
    }

    fn all(&self, op: u32, job: &Job) -> Vec<Part> {
        let (me, slot) = (self.me, self.slot);
        let areas = 0..PEERS as u32;
        let whole = job.first(0, me, 0).len;
        let turn_from = |area: u32, phase: usize| self.part(partner(me, area), partner(me, area), &slot.phase[phase]);
        // The one before says that it is ready in the first flag, and the one after in the last.
        let (before, after) = ((me + 3) % 4, (me + 1) % 4);
        let ready = [(before, 0), (after, 2)].map(|(rank, phase)| self.part(rank, rank, &slot.phase[phase]));
        let route = route(op, self.flags, whole, job.in_phases, self.cables);
        if route == Route::Around {
            let step = |step: u32| {
                let mut parts = Vec::new();
                for (half, (by, back)) in [(before, false), (after, true)].into_iter().enumerate() {
                    let area = around(by, step, back).1;
                    let flags = &slot.wave_came[area as usize][half];
                    parts.extend(flags.iter().map(|flag| self.part(partner(me, area), by, flag)));
                }
                parts
            };
            return first_gap([ready.to_vec(), step(0), step(1), step(2)]);
        }
        let came = |area: u32| self.piece(area, &slot.came[area as usize], job.first(0, me, area).len);
        // What comes from a rank straight away, over each rail that it takes.
        let straight = |from: u32, by: u32, flags: &[Flag; 2]| {
            let rails = if both_rails(self.flags, whole, self.cables) { 2 } else { 1 };
            flags[..rails].iter().map(|flag| self.part(from, by, flag)).collect::<Vec<_>>()
        };
        let way = match route {
            Route::InPairs => {
                let (one, other) = (partner(me, 0), partner(me, 2));
                let ready = vec![turn_from(0, 0), turn_from(2, 2)];
                let numbers = [&slot.wave_came[1][0], &slot.came[1], &slot.came[0]];
                let numbers = numbers.into_iter().flat_map(|flags| straight(one, one, flags)).collect();
                let sums = [&slot.wave_came[2][0], &slot.came[2]];
                return first_gap([
                    ready,
                    numbers,
                    sums.into_iter().flat_map(|flags| straight(other, other, flags)).collect(),
                ]);
            }
            Route::ToReaders => {
                let given = (0..4).filter(|from| reads(me, *from)).flat_map(|from| {
                    let by = (0..4).find(|by| gives(*by, me, from)).unwrap_or(from);
                    straight(from, by, &slot.came[((from ^ me) - 1) as usize])
                });
                // Rank `before` says so once it has heard from the opposite one too.
                let all_ready = Part { from: me ^ 2, ..self.part(before, before, &slot.phase[1]) };
                return first_gap([ready.to_vec(), given.collect(), vec![all_ready]]);
            }
            Route::Straight(way) => way,
            Route::Around | Route::PassedOn => Way::FarFirst,
        };
        match way {
            Way::Phases => {
                first_gap(areas.flat_map(|step| [vec![turn_from(step, step as usize)], came(step).collect()]))
            }
            Way::TwoPhases => {
                let [one, two, far] = [0, 1, 2].map(|step| turn(me, step, Way::TwoPhases).1);
                let ready = vec![turn_from(one, 0), turn_from(two, 2)];
                first_gap([ready, came(one).chain(came(two)).collect(), came(far).collect()])
            }
            _ => {
                let (one, waves) = (job.waves() == 1, 0..job.waves());
                let mut steps = Vec::new();
                for wave in waves {
                    let nth = wave as usize;
                    let mut before = Vec::new();
                    if job.has_sum() {
                        let share = job.first(wave, me, 0).len;
                        let flags =
                            |area: usize| if one { &slot.part_came[area] } else { &slot.wave_part_came[area][nth] };
                        before.extend(areas.clone().flat_map(|area| self.piece(area, flags(area as usize), share)));
                        steps.push(before.clone());
                    }
                    let len = |area| {
                        if job.has_sum() {
                            job.second(wave, partner(me, area)).len
                        } else {
                            job.first(wave, me, area).len
                        }
                    };
                    let flags = |area: usize| if one { &slot.came[area] } else { &slot.wave_came[area][nth] };
                    // With what came before, so that a rank that has sent some of it isn't taken for a silent one.
                    before.extend(areas.clone().flat_map(|area| self.piece(area, flags(area as usize), len(area))));
                    steps.push(before);
                }
                first_gap(steps)
            }
        }
    }
}

/// Looks at the oldest operation of the kernels that isn't complete, and says what it waits for.
pub fn in_slab(slab: &Slab, map: Option<&Map>) -> Option<String> {
    let (me, begun) = (slab.control().rank.load(Relaxed), slab.control().begun.load(Acquire));
    let world = WorldSize::try_from(slab.control().ranks.load(Relaxed) as usize).ok()?;
    let map = map.filter(|_| world == WorldSize::Tp4);
    for seq in begun.saturating_sub(SLOTS as u64 - 1).max(1)..=begun {
        let slot = slab.slot(slot_of(seq));
        if slot.ready.0.load(Acquire) != seq {
            continue;
        }
        let request = &slot.request;
        let (op, flags) = (request.op.load(Relaxed), request.flags.load(Relaxed));
        let (items, width, extra) =
            (request.items.load(Relaxed), request.width.load(Relaxed), request.extra.load(Relaxed));
        let waits = Waits { me, cables: map.is_some(), slot, seq, flags };
        let parts = if world == WorldSize::Tp4 {
            check(op, items, width, extra).map(|job| waits.all(op, &job))
        } else {
            check_world(world, op, items, width, extra).map(|job| {
                waits.all_world(
                    &job,
                    slab.control().both_rails.load(Relaxed) != 0,
                    slab.control().both_rails_from.load(Relaxed),
                )
            })
        };
        if let Some(said) = say(me, &parts.unwrap_or_default(), map) {
            return Some(format!(
                "operation {seq}: {said} (op={op} items={items} width={width} extra={extra} begun={begun})"
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{map, rounds};

    fn parts(missing: &[(u32, u32)]) -> Vec<Part> {
        // Rank 1, whose opposite is rank 3.
        [(0, 0), (2, 2), (3, 0), (3, 2)]
            .map(|(from, by)| Part { from, by, came: !missing.contains(&(from, by)) })
            .to_vec()
    }

    #[test]
    fn it_names_the_rank_and_the_cable() {
        let map = Map::parse(map::tests::example().as_bytes(), 1).expect("the map is fine");
        let said = |missing: &[(u32, u32)]| say(1, &parts(missing), Some(&map));
        assert_eq!(said(&[]), None);
        let stopped = said(&[(2, 2), (3, 2)]).expect("something is missing");
        assert!(stopped.starts_with("nothing came from rank 2 over the cable to rank 2 ("), "{stopped}");
        assert!(!stopped.contains("rank 0") && !stopped.contains("rank 3"), "{stopped}");
        let far = said(&[(3, 0), (3, 2)]).expect("something is missing");
        assert!(far.starts_with("nothing came from rank 3, neither way around"), "{far}");
        let between = said(&[(3, 0)]).expect("something is missing");
        assert!(between.starts_with("rank 0 didn't pass on what rank 3 sent, over the cable to rank 0 ("), "{between}");
        let both = said(&[(0, 0), (2, 2), (3, 0), (3, 2)]).expect("something is missing");
        assert!(both.contains("from rank 0 over") && both.contains("from rank 2 over"), "{both}");
    }

    #[test]
    fn a_switch_has_no_cables() {
        let part = |from, came| Part { from, by: from, came };
        let said = say(1, &[part(0, true), part(2, true), part(2, false), part(3, false)], None);
        let said = said.expect("something is missing");
        assert!(said.contains("only a part came from rank 2") && said.contains("nothing came from rank 3"), "{said}");
        assert!(!said.contains("rank 0") && !said.contains("cable"), "{said}");
    }

    /// Raises all flags of an operation but a few, in a ring of cables, and looks at what rank 1 says. Its neighbours are
    /// ranks 0 and 2, whose pieces are in areas 0 and 2, and rank 3 is opposite to it.
    #[test]
    fn it_finds_who_is_missing_on_each_route() {
        const NOT_0: &str = "nothing came from rank 0 over the cable to rank 0 (";
        const NOT_2: &str = "nothing came from rank 2 over the cable to rank 2 (";
        const PART_0: &str = "only a part came from rank 0 over the cable to rank 0 (";
        const PART_2: &str = "only a part came from rank 2 over the cable to rank 2 (";
        const FAR_BY_0: &str = "rank 0 didn't pass on what rank 3 sent, over the cable to rank 0 (";
        const FAR_BY_2: &str = "rank 2 didn't pass on what rank 3 sent, over the cable to rank 2 (";
        type Flags = fn(&Slot) -> Vec<&Flag>;
        type Case = (Flags, &'static str);
        fn waves(slot: &Slot, areas: impl Iterator<Item = usize>, wave: usize) -> Vec<&Flag> {
            areas.flat_map(|area| &slot.wave_came[area][wave]).collect()
        }
        let in_pairs: [Case; 6] = [
            (|slot| vec![&slot.phase[0]], NOT_0),
            (|slot| vec![&slot.phase[2]], NOT_2),
            (|slot| waves(slot, 1..2, 0).into_iter().chain(&slot.came[1]).chain(&slot.came[0]).collect(), NOT_0),
            (|slot| slot.came[0].iter().collect(), PART_0),
            (|slot| slot.came[2].iter().collect(), PART_2),
            // Nobody sends this one.
            (|slot| vec![&slot.phase[1]], ""),
        ];
        let to_readers: [Case; 6] = [
            (|slot| vec![&slot.phase[0]], NOT_0),
            (|slot| vec![&slot.phase[2]], NOT_2),
            (|slot| slot.came[0].iter().collect(), NOT_0),
            (|slot| slot.came[1].iter().collect(), FAR_BY_2),
            (|slot| vec![&slot.phase[1]], FAR_BY_0),
            // Rank 1 doesn't read the last rows of rank 2.
            (|slot| slot.came[2].iter().collect(), ""),
        ];
        let around: [Case; 6] = [
            (|slot| vec![&slot.phase[0]], NOT_0),
            (|slot| vec![&slot.phase[2]], NOT_2),
            (|slot| waves(slot, 0..PEERS, 0), NOT_0),
            (|slot| waves(slot, 0..PEERS, 1), NOT_2),
            (|slot| waves(slot, 1..2, 0), FAR_BY_0),
            (|slot| waves(slot, 1..2, 1), FAR_BY_2),
        ];
        let passed_on: [Case; 6] = [
            (|slot| slot.came[0].iter().collect(), NOT_0),
            (|slot| slot.came[2].iter().collect(), NOT_2),
            (|slot| vec![&slot.came[1][0]], FAR_BY_0),
            (|slot| vec![&slot.came[1][1]], FAR_BY_2),
            (|slot| slot.came[1].iter().collect(), "nothing came from rank 3, neither way around"),
            // This route has no phases.
            (|slot| slot.phase.iter().collect(), ""),
        ];
        let map = Map::parse(map::tests::example().as_bytes(), 1).expect("the map is fine");
        for (its, op, flags, items, width, cases) in [
            (Route::InPairs, 6, 1, 600_000, 4, in_pairs),
            (Route::ToReaders, 8, 1 | rounds::LAST_ROWS, 600_000, 1, to_readers),
            (Route::Around, 8, 1, 600_000, 1, around),
            (Route::PassedOn, 7, 1, 50_000, 2, passed_on),
        ] {
            let job = check(op, items, width, 0).expect("the kernels ask for this");
            assert_eq!(route(op, flags, job.first(0, 1, 0).len, job.in_phases, true), its);
            for (nth, (missing, expected)) in cases.into_iter().enumerate() {
                let slab = Slab::ordinary(1).expect("there is memory");
                let slot = slab.slot(slot_of(1));
                slab.control().begun.store(1, Relaxed);
                slot.request.op.store(op, Relaxed);
                slot.request.flags.store(flags, Relaxed);
                slot.request.items.store(items, Relaxed);
                slot.request.width.store(width, Relaxed);
                slot.ready.0.store(1, Relaxed);
                let waves = slot.wave_came.iter().flatten().chain(&slot.came).flatten();
                waves.chain(&slot.phase).for_each(|flag| flag.0.store(1, Relaxed));
                assert_eq!(in_slab(&slab, Some(&map)), None, "{its:?}");
                missing(slot).into_iter().for_each(|flag| flag.0.store(0, Relaxed));
                let said = in_slab(&slab, Some(&map)).unwrap_or_default();
                let start = if expected.is_empty() { String::new() } else { format!("operation 1: {expected}") };
                assert!(said.starts_with(&start) && said.is_empty() == start.is_empty(), "{its:?} {nth}: {said}");
            }
        }
    }

    #[test]
    fn tp2_w2_idle_scan_only_expects_the_other_rank() {
        for (me, seq) in [(0, 422), (1, 1262)] {
            let slab = Slab::ordinary(me).unwrap();
            slab.control().ranks.store(2, Relaxed);
            slab.control().begun.store(seq + 2, Relaxed);
            let slot = slab.slot(slot_of(seq));
            slot.request.op.store(crate::rounds::world_op::PREFILL_RS_F32_TO_BF16, Relaxed);
            slot.request.items.store(2_097_152, Relaxed);
            slot.request.width.store(4, Relaxed);
            slot.request.flags.store(1, Relaxed);
            slot.ready.0.store(seq, Relaxed);
            let missing = format!("operation {seq}: nothing came from rank {},", 1 - me);
            assert!(in_slab(&slab, None).unwrap().starts_with(&missing));
            slot.phase[0].0.store(seq, Relaxed);
            slot.came[0][0].0.store(seq, Relaxed);
            let partial = in_slab(&slab, None).unwrap();
            assert!(partial.contains(&format!("items=2097152 width=4 extra=0 begun={}", seq + 2)));
            assert!(partial.contains(&format!("only a part came from rank {}", 1 - me)));
            assert!(!partial.contains("rank 2") && !partial.contains("rank 3"));
            slab.control().both_rails.store(0, Relaxed);
            assert_eq!(in_slab(&slab, None), None);
            slot.request.flags.store(2, Relaxed);
            assert_eq!(in_slab(&slab, None), Some(partial));
            slot.came[0][1].0.store(seq, Relaxed);
            assert_eq!(in_slab(&slab, None), None);
        }
    }

    #[test]
    fn tp3_rooted_transfer_requires_only_the_root_payload() {
        for me in 0..3 {
            let slab = Slab::ordinary(me).unwrap();
            slab.control().ranks.store(3, Relaxed);
            slab.control().begun.store(1, Relaxed);
            let slot = slab.slot(slot_of(1));
            slot.request.op.store(crate::rounds::world_op::QTAIL_ROOT2_BF16, Relaxed);
            slot.request.items.store(3072, Relaxed);
            slot.request.width.store(2, Relaxed);
            slot.ready.0.store(1, Relaxed);
            // All say first that they have begun, whoever has something to send.
            assert!(in_slab(&slab, None).unwrap().contains(&format!("from rank {}", (me + 1) % 3)));
            slot.phase[..2].iter().for_each(|flag| flag.0.store(1, Relaxed));
            if me != 2 {
                assert!(in_slab(&slab, None).unwrap().contains("from rank 2"));
                let area = crate::topology::peer_index(me, 2, WorldSize::Tp3).unwrap();
                slot.came[area as usize][0].0.store(1, Relaxed);
            }
            assert_eq!(in_slab(&slab, None), None);
        }
    }

    /// Raises all flags of an operation but those of one rank, and looks whether that one is named.
    #[test]
    fn it_finds_who_is_missing_in_a_slab() {
        for (op, items, width, extra) in [
            (1, 5000, 4, 0),
            (3, 20_000, 4, 0),
            (8, 600_000, 1, 0),
            (10, 81_920, 4, 16),
            (12, 81_920, 4, 16),
            (4, 600_000, 1, 0),
        ] {
            for late in [0, 2, 3] {
                let slab = Slab::ordinary(1).expect("there is memory");
                let slot = slab.slot(slot_of(1));
                slab.control().begun.store(1, Relaxed);
                slot.request.op.store(op, Relaxed);
                slot.request.flags.store(1, Relaxed);
                slot.request.items.store(items, Relaxed);
                slot.request.width.store(width, Relaxed);
                slot.request.extra.store(extra, Relaxed);
                slot.ready.0.store(1, Relaxed);
                for area in (0..PEERS as u32).filter(|area| partner(1, *area) != late) {
                    slot.phase[area as usize].0.store(1, Relaxed);
                    let area = area as usize;
                    let waves = slot.wave_came[area].iter().chain(&slot.wave_part_came[area]);
                    for flags in waves.chain([&slot.came[area], &slot.part_came[area]]) {
                        flags.iter().for_each(|flag| flag.0.store(1, Relaxed));
                    }
                }
                let said = in_slab(&slab, None).expect("something is missing");
                assert!(said.starts_with(&format!("operation 1: nothing came from rank {late},")), "{op}: {said}");
            }
        }
    }
}
