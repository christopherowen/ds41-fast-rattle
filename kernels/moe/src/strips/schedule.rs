//! One ticket for four consecutive tasks in a full wave, then one per remaining task.
//! Each update still claims a single ticket. In particular the initial W13 claim
//! can precede the group-table build, even if some CTAs are scheduled late.

#[derive(Clone, Copy)]
pub(crate) struct Schedule(u32);

impl Schedule {
    #[inline(always)]
    pub(crate) fn new(enabled: bool, experts: usize, tasks: usize, grid: usize) -> Self {
        const BLOCKS: u32 = 96;
        Self(if enabled && experts >= 8 && grid == BLOCKS as usize {
            tasks as u32 / (4 * BLOCKS) * BLOCKS
        } else {
            0
        })
    }

    // Ticket i starts at 4i before the cut, i+3*cut afterwards.
    #[inline(always)]
    pub(crate) fn first(self, ticket: u32) -> u32 {
        ticket + 3 * ticket.min(self.0)
    }

    #[inline(always)]
    pub(crate) fn same_ticket(self, task: u32) -> bool {
        task < 4 * self.0 && task & 3 != 3
    }

    // W2 reserves two tasks per CTA before dynamic assignment. With grouping
    // the first wave covers the whole grid, so both come from the same ticket.
    #[inline(always)]
    pub(crate) fn second(self, first: u32, grid: u32) -> u32 {
        first + if self.0 == 0 { grid } else { 1 }
    }

    #[inline(always)]
    pub(crate) fn reserved(self, grid: u32) -> u32 {
        if self.0 == 0 { 2 * grid } else { grid }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRID: u32 = 96;
    const UP: u32 = 144;
    const DOWN: u32 = 160;

    #[test]
    fn tickets_cover_each_task_once_including_tail() {
        for groups in 1..=96 {
            for width in [UP, DOWN] {
                let tasks = groups * width;
                let plan = Schedule::new(true, groups as usize, tasks as usize, GRID as usize);
                let mut expected = 0;
                let mut ticket = 0;
                while expected < tasks {
                    let first = plan.first(ticket);
                    assert_eq!(first, expected);
                    let mut last = first;
                    while plan.same_ticket(last) {
                        last += 1;
                    }
                    assert_eq!(first / width, last / width);
                    assert!(last < tasks && (last == first || last == first + 3));
                    expected = last + 1;
                    ticket += 1;
                }
                assert_eq!(plan.first(ticket), tasks);
                assert_eq!(plan.0 % GRID, 0);
                if groups >= 8 {
                    assert!(tasks - 4 * plan.0 < 4 * GRID);
                } else {
                    assert_eq!(plan.0, 0);
                }
                for disabled in [
                    Schedule::new(false, groups as usize, tasks as usize, GRID as usize),
                    Schedule::new(true, groups as usize, tasks as usize, 48),
                    Schedule::new(true, 7, tasks as usize, GRID as usize),
                ] {
                    assert_eq!(disabled.0, 0);
                    assert_eq!(disabled.reserved(GRID), 2 * GRID);
                    assert_eq!(disabled.second(3, GRID), 3 + GRID);
                }
            }
        }
    }

    // Model the pipeline's cur/next/got lookahead, with both round-robin
    // and fully serialized CTA startup. Count work claims and row staging.
    fn simulate(groups: u32, width: u32, enabled: bool, serial: bool) -> (u32, u32) {
        let total = groups * width;
        let plan = Schedule::new(enabled, groups as usize, total as usize, GRID as usize);
        let mut claims = 0;
        let mut claim = || {
            let ticket = if width == UP {
                claims
            } else {
                claims + plan.reserved(GRID)
            };
            claims += 1;
            plan.first(ticket)
        };
        let mut stages = 0;
        let mut seen = vec![false; total as usize];
        let batch = if serial { 1 } else { GRID };
        let mut active = vec![(0, 0); batch as usize];
        for start in (0..GRID).step_by(batch as usize) {
            for (block, (cur, _)) in active.iter_mut().enumerate() {
                *cur = if width == UP {
                    claim()
                } else {
                    plan.first(start + block as u32)
                };
                stages += u32::from(*cur < total);
            }
            for (cur, next) in &mut active {
                let cur = *cur;
                *next = if width == DOWN {
                    plan.second(cur, GRID)
                } else if cur >= total {
                    total
                } else if plan.same_ticket(cur) {
                    cur + 1
                } else {
                    claim()
                };
            }
            while active.iter().any(|&(cur, _)| cur < total) {
                for state in &mut active {
                    let (cur, next) = *state;
                    if cur >= total {
                        continue;
                    }
                    assert!(!std::mem::replace(&mut seen[cur as usize], true));
                    let got = if width == DOWN && next >= total {
                        total
                    } else if plan.same_ticket(next) {
                        next + 1
                    } else {
                        claim()
                    };
                    stages += u32::from(next < total && next / width != cur / width);
                    *state = (next, got);
                }
            }
        }
        assert!(seen.into_iter().all(|task| task));
        (claims, stages)
    }

    #[test]
    fn dynamic_claims_preserve_coverage_and_reduce_reloads() {
        for groups in 1..=96 {
            for width in [UP, DOWN] {
                simulate(groups, width, true, true);
                let old = simulate(groups, width, false, false);
                let new = simulate(groups, width, true, false);
                if groups < 8 {
                    assert_eq!(new, old);
                } else {
                    assert!(new.0 < old.0 && new.1 < old.1);
                }
            }
        }
    }
}
