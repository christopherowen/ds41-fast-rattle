//! Both ranks must commit to the same schedule before either starts C0.
//! The startup handshake checks the LM opt-in, input and chunk geometry.
//! Sample again for each eligible pair, after KV mapping and previous work.

use super::{Control, Error, Result};
use mover_exec::WorldSize;
use mover_exec::prefill::{TP2_LM_EXTRA_SP_MIB, TP2_LM_SAFETY_HEADROOM_MIB, plan_tp2_layer_major_pair};
use mover_paging::ABS_MIN_FREE_RAM_MIB;

const TAG: u32 = u32::from_le_bytes(*b"TP2L");
const NEED_MIB: u64 = ABS_MIN_FREE_RAM_MIB + TP2_LM_SAFETY_HEADROOM_MIB + TP2_LM_EXTRA_SP_MIB;

fn agreement(frames: &[Vec<u32>]) -> Result<u64> {
    if let [first, second] = frames
        && first.len() == 6
        && second.len() == 6
        && first[0] == TAG
        && first[..5] == second[..5]
    {
        return Ok(u64::from(first[5].min(second[5])));
    }
    Err(Error(format!("TP2 prefill pair admission frames disagree: {frames:?}")))
}

pub(super) fn admit(
    control: &mut Control,
    rank: u32,
    slot: u32,
    start: u32,
    total: u32,
    max_rows: u32,
) -> Result<bool> {
    // A failed probe still participates. Returning early could strand the
    // peer in this exchange or send it down a different collective path.
    let available = mover_engram::store::available_mib().ok();
    let local = available.unwrap_or(0).min(u64::from(u32::MAX)) as u32;
    let own = [TAG, slot, start, total, max_rows, local];
    let free = agreement(&control.allgather_words(rank, 2, &own)?)?;
    let paired = plan_tp2_layer_major_pair(WorldSize::Two, total, max_rows, free, ABS_MIN_FREE_RAM_MIB).is_some();
    eprintln!(
        "TP2_PREFILL_ADMISSION rank={rank} slot={slot} start={start} probe_ok={} local_mib={local} \
         min_mib={free} required_mib={NEED_MIB} paired={paired}",
        available.is_some()
    );
    Ok(paired)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(mib: u32) -> Vec<u32> {
        vec![TAG, 0, 0, 32_768, 16_384, mib]
    }

    #[test]
    fn neither_rank_can_admit_a_pair_alone() {
        for (a, b, expected) in [
            (55, 111, false),
            (0, 7_400, false),
            (7_400, 3_904, false),
            (3_905, 7_400, true),
            (3_905, 3_905, true),
        ] {
            for frames in [[frame(a), frame(b)], [frame(b), frame(a)]] {
                let free = agreement(&frames).unwrap();
                assert_eq!(free, u64::from(a.min(b)));
                let plan = plan_tp2_layer_major_pair(WorldSize::Two, 32_768, 16_384, free, ABS_MIN_FREE_RAM_MIB);
                assert_eq!(plan.is_some(), expected);
            }
        }
    }

    #[test]
    fn malformed_or_stale_admission_is_an_error() {
        let good = frame(7_400);
        assert!(agreement(std::slice::from_ref(&good)).is_err());
        assert!(agreement(&[good.clone(), vec![]]).is_err());
        for i in 0..5 {
            let mut other = good.clone();
            other[i] ^= 1;
            assert!(agreement(&[good.clone(), other]).is_err());
        }
    }
}
