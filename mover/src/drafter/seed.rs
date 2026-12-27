//! Projection of a draft seed's three taps. A split assigns complete
//! output channels to each rank, with no cross-rank floating-point sum.
use std::sync::OnceLock;

const WIDTH: usize = 5120;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum SeedMain {
    Original,
    Local,
    Shard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Plan {
    pub first: usize,
    pub columns: usize,
    pub small: bool,
}

impl SeedMain {
    fn parse(raw: Option<&str>) -> Self {
        match raw {
            Some("local") => Self::Local,
            Some("shard") => Self::Shard,
            _ => Self::Original,
        }
    }

    pub(crate) fn get() -> Self {
        static MODE: OnceLock<SeedMain> = OnceLock::new();
        *MODE.get_or_init(|| Self::parse(std::env::var("DS41_TP2_SEED_MAIN").ok().as_deref()))
    }

    pub(super) fn plan(self, ranks: usize, rank: usize, rows: usize) -> Option<Plan> {
        if ranks != 2 || rank >= 2 || !(1..=128).contains(&rows) {
            return None;
        }
        match self {
            Self::Original => None,
            Self::Local if rows > 16 => None,
            Self::Local => Some(Plan { first: 0, columns: WIDTH, small: true }),
            Self::Shard => Some(Plan { first: rank * (WIDTH / 2), columns: WIDTH / 2, small: rows <= 16 }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_in_only_and_no_unexpected_tp_collectives() {
        for raw in [None, Some(""), Some("0"), Some("unknown")] {
            assert_eq!(SeedMain::parse(raw), SeedMain::Original);
        }
        for world in 1..=4 {
            for m in 0..=129 {
                for rank in 0..=world {
                    let eligible = world == 2 && rank < 2 && (1..=128).contains(&m);
                    assert!(SeedMain::Original.plan(world, rank, m).is_none());
                    let local = SeedMain::parse(Some("local")).plan(world, rank, m);
                    assert_eq!(local.is_some(), eligible && m <= 16);
                    if let Some(p) = local {
                        assert_eq!((p.first, p.columns, p.small), (0, WIDTH, true));
                    }
                    let split = SeedMain::parse(Some("shard")).plan(world, rank, m);
                    assert_eq!(split.is_some(), eligible);
                    if let Some(p) = split {
                        assert_eq!(p.small, m <= 16);
                        assert_eq!((p.first % 32, p.columns % 32), (0, 0));
                        assert!(p.first + p.columns <= WIDTH);
                    }
                }
            }
        }
    }

    #[test]
    fn rank_major_bands_restore_every_row_and_scale() {
        let band = WIDTH / 2 / 8;
        for m in 1..=128 {
            for r in 0..2 {
                let p = SeedMain::Shard.plan(2, r, m).unwrap();
                for i in 0..m {
                    for q in 0..band {
                        let column = p.first / 8 + q;
                        let src = ((column / band) * m + i) * band + column % band;
                        assert_eq!(src, (r * m + i) * band + q);
                        assert!(src < m * WIDTH / 8);
                        assert_eq!(column / 4, r * 80 + q / 4);
                    }
                }
            }
        }
    }
}
