//! Optional TP2 persistent W1/W3. The consumer owns one 96 x 192 tile at
//! a time. It can take either a host-filtered hot/cold list or the GPU CSR.

use super::{Buffer, CHOSEN, EXPERTS, HIDDEN, On, PROCESSORS, PagedExperts, Result, Rows, SCALED, TASKS, Tile};
use crate::check;
use crate::long::experts::Pairs;
use crate::memory::Read;
use std::ops::Range;
use std::sync::OnceLock;

const WIDTH: usize = 1152;
const PANELS: usize = WIDTH / 192;
const MIN_ROWS: usize = 10_240;
// As on TP4, reserve the last item of Pairs.tasks for the scheduler.
pub(super) const ROOM: usize = TASKS - 1;

#[derive(Clone, Copy)]
pub(super) struct Plan {
    pub persistent: bool,
    pub group: usize,
    pub descriptor: Tile,
}

impl Plan {
    pub fn new(world: u8, inner: usize, rows: usize) -> Self {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| std::env::var("DS41_TP2_PREFILL_PIPE").as_deref() == Ok("1"));
        Self::choose(world, inner, rows, enabled)
    }

    fn choose(world: u8, inner: usize, rows: usize, enabled: bool) -> Self {
        // Splitting the rows between experts adds at most one partial
        // tile per expert. The hot and cold sets partition these tiles.
        let persistent = enabled
            && world == 2
            && inner == WIDTH
            && rows >= MIN_ROWS
            && (rows.saturating_mul(CHOSEN).div_ceil(96) + EXPERTS) <= ROOM / PANELS;
        Self {
            persistent,
            group: if !persistent && rows >= 4096 { 3 } else { 1 },
            descriptor: Tile {
                columns: if persistent { 32 } else { 64 },
                rows: 96,
                fetch: 128,
            },
        }
    }
}

/// An address can survive a transition from a small chunk to a large one
/// and back. Matrix bases are 16-byte aligned, leaving a free geometry bit.
pub(super) fn cache_key(address: u64, tile: Tile) -> u64 {
    debug_assert_eq!(address & 15, 0);
    debug_assert!(matches!(tile.columns, 32 | 64) && tile.rows == 96 && tile.fetch == 128);
    address | u64::from(tile.columns == 32)
}

/// The next word is reset on the launch stream for *each* subset. All
/// readers and writers retain their original pair indices for the single W2.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch(
    on: On<'_>,
    pairs: &mut Pairs,
    rows: &Rows,
    count: usize,
    experts: &PagedExperts,
    maps: [&Buffer<[u64; 16]>; 2],
    desc: Range<usize>,
    weights: [&Read<'_, &[u128]>; 2],
    task_words: Range<usize>,
    subset: Option<(&Buffer<u32>, usize)>,
) -> Result<()> {
    let On { kernels, stream, .. } = on;
    let all = count * CHOSEN;
    let next_at = 2 * ROOM;
    check!(
        !task_words.is_empty() && task_words.end <= next_at && (task_words.start | task_words.end) & 1 == 0,
        "bad TP2 pipeline work range {task_words:?}"
    );
    let length = match subset {
        Some((counts, slot)) => stream.read(counts, slot..slot + 1)?,
        None => stream.read(&pairs.count, ..)?,
    };
    stream.fill(&mut pairs.tasks, next_at..next_at + 1, 0)?;
    let ([tasks], [next]) = stream.parts(&mut pairs.tasks, [task_words], [next_at..next_at + 1])?;
    let program = &kernels.prefill.up_by_sm_1152;
    program.up_by_sm_1152(
        stream,
        &*kernels.one_sharing(PROCESSORS, 512, 94720, |s| program.prepare_up_by_sm_1152(s))?,
        &*stream.tiles_of_buffer(maps[0], desc.clone())?,
        &*stream.tiles_of_buffer(maps[1], desc)?,
        &*stream.read(&rows.codes, ..count * HIDDEN)?.of()?,
        &*stream.nothing()?,
        &*stream.nothing()?,
        // Paged rows have a separate scale plane. No additional packing pass.
        &*stream.read(&rows.scales, ..count * HIDDEN / SCALED)?.of()?,
        [u32::MAX; 3],
        (HIDDEN / 16) as u32,
        &*stream.read(&pairs.rows, ..all)?,
        &*stream.read(&pairs.weights, ..all)?.of()?,
        &*stream.read(&pairs.starts, ..)?.of()?,
        &*stream.read(&pairs.active, ..)?,
        &**weights[0],
        &**weights[1],
        &*stream.places(&experts.w1.scales)?,
        &*stream.places(&experts.w1.rows)?,
        &*stream.places(&experts.w3.scales)?,
        &*stream.places(&experts.w3.rows)?,
        &mut *stream.write(&mut pairs.codes, ..all * WIDTH)?.of()?,
        &mut *stream.write(&mut pairs.scales, ..all * WIDTH / SCALED)?,
        &*tasks.of()?,
        &*length,
        &*next.shared()?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_reserves_its_counter_and_all_six_panels() {
        for count in [10_240, 12_288, 16_384, 32_768] {
            let plan = Plan::choose(2, WIDTH, count, true);
            assert!(plan.persistent);
            assert_eq!(plan.group, 1);
            assert_eq!(plan.descriptor.columns, 32);
            assert!(((count * CHOSEN).div_ceil(96) + EXPERTS) * PANELS <= ROOM);
        }
        for (world, inner, rows, enabled, group) in [
            (2, WIDTH, 10_239, true, 3),
            (2, WIDTH, 1024, true, 1),
            (2, WIDTH, 16_384, false, 3),
            (2, WIDTH, 65_536, true, 3),
            (1, 2304, 16_384, true, 3),
            (4, 576, 16_384, true, 3),
        ] {
            let plan = Plan::choose(world, inner, rows, enabled);
            assert!(!plan.persistent);
            assert_eq!(plan.group, group);
            assert_eq!(plan.descriptor.columns, 64);
        }
    }

    #[test]
    fn same_weight_address_changes_tma_geometry_across_chunks() {
        let mut keys = std::collections::HashSet::new();
        for addr in (16..=16 * EXPERTS as u64).step_by(16) {
            for rows in [8192, 16384] {
                assert!(keys.insert(cache_key(addr, Plan::choose(2, WIDTH, rows, true).descriptor)));
            }
        }
    }
}
