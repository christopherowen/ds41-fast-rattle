//! Independent offline TP2 calibration. Each byte grants the next slot
//! to one layer. The loader never changes the agreed total or minimum.

use crate::{EXPERTS, LAYERS, WorldSize, err, fnv};
use mover_common::error::Result;

const FLOOR: u32 = WorldSize::Two.min_layer_cap();
const PER_LAYER: usize = EXPERTS - FLOOR as usize;
const HEADER: usize = 16;
const BODY: usize = HEADER + PER_LAYER * LAYERS;
pub const BYTES: usize = BODY + 8;

pub struct CapOrder<'a> {
    pub runs: u32,
    pub frames: u32,
    pub digest: u64,
    steps: &'a [u8],
}

fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().copied().fold(fnv::OFFSET, fnv::mix_u8)
}

/// If the file could not be read, still join the same startup exchange
/// with an invalid frame. Neither peer can enter allocation after a veto.
pub fn vote(ready: Option<(&[u32; LAYERS], u64)>) -> [u32; LAYERS + 2] {
    let mut words = [0; LAYERS + 2];
    if let Some((caps, digest)) = ready {
        words[..LAYERS].copy_from_slice(caps);
        words[LAYERS..].copy_from_slice(&[digest as u32, (digest >> 32) as u32]);
    }
    words
}

pub fn unanimous(local: &[u32; LAYERS + 2], peers: &[Vec<u32>]) -> bool {
    local[0] >= FLOOR && peers.len() == 2 && peers.iter().all(|p| p.as_slice() == local)
}

impl<'a> CapOrder<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() != BYTES || &bytes[..8] != b"TP2CAP01" {
            return Err(err("expected a complete TP2CAP01 profile"));
        }
        let runs = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let frames = u32::from_le_bytes(bytes[12..HEADER].try_into().unwrap());
        if runs == 0 || runs > frames {
            return Err(err("invalid TP2 cap profile run or frame count"));
        }
        let digest = checksum(&bytes[..BODY]);
        if bytes[BODY..] != digest.to_le_bytes() {
            return Err(err("TP2 cap profile checksum mismatch"));
        }
        let steps = &bytes[HEADER..BODY];
        let mut counts = [0usize; LAYERS];
        for &layer in steps {
            let Some(n) = counts.get_mut(usize::from(layer)) else {
                return Err(err("invalid layer in TP2 cap profile"));
            };
            *n += 1;
        }
        if counts != [PER_LAYER; LAYERS] {
            return Err(err("unbalanced TP2 cap profile"));
        }
        Ok(Self {
            runs,
            frames,
            digest,
            steps,
        })
    }

    /// Both peers call this on the componentwise minimum of their original
    /// vectors, before allocating resident weights. The weakest layer fixes
    /// the staging size. Keep it at exactly the agreed floor, even near 384.
    pub fn assign(&self, agreed: [u32; LAYERS]) -> Result<[u32; LAYERS]> {
        if agreed
            .iter()
            .any(|&n| !(FLOOR..=EXPERTS as u32).contains(&n))
        {
            return Err(err("invalid TP2 base cap for calibration"));
        }
        let floor = *agreed.iter().min().unwrap();
        let total = agreed.iter().sum::<u32>();
        let mut remaining = total - LAYERS as u32 * floor;
        if remaining == 0 {
            return Ok(agreed);
        }
        // The last layer offered its first extra slot is the least valuable
        // at this floor. The other 39 can absorb the entire surplus because
        // at least one layer of the input was exactly at the floor.
        let mut at = [FLOOR; LAYERS];
        let mut reserve = 0;
        for &l in self.steps {
            let i = usize::from(l);
            at[i] += 1;
            if at[i] == floor + 1 {
                reserve = i;
            }
        }
        let mut caps = [floor; LAYERS];
        at.fill(FLOOR);
        for &l in self.steps {
            let i = usize::from(l);
            at[i] += 1;
            if i != reserve && at[i] > floor {
                caps[i] += 1;
                remaining -= 1;
                if remaining == 0 {
                    return Ok(caps);
                }
            }
        }
        Err(err("incomplete TP2 cap profile"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seal(bytes: &mut [u8]) {
        let digest = checksum(&bytes[..BODY]);
        bytes[BODY..].copy_from_slice(&digest.to_le_bytes());
    }

    fn profile() -> Vec<u8> {
        let mut bytes = Vec::from(b"TP2CAP01".as_slice());
        bytes.extend_from_slice(&15u32.to_le_bytes());
        bytes.extend_from_slice(&908u32.to_le_bytes());
        for step in 0..PER_LAYER {
            bytes.extend((0..LAYERS).map(|i| ((i * 13 + step * 7) % LAYERS) as u8));
        }
        bytes.resize(BYTES, 0);
        seal(&mut bytes);
        bytes
    }

    fn check_budget(order: &CapOrder<'_>, agreed: [u32; LAYERS]) {
        let caps = order.assign(agreed).unwrap();
        assert_eq!(caps.iter().sum::<u32>(), agreed.iter().sum::<u32>());
        assert_eq!(caps.iter().min(), agreed.iter().min());
        assert!(caps.iter().all(|&n| (FLOOR..=EXPERTS as u32).contains(&n)));
    }

    #[test]
    fn every_total_and_all_upper_floors_keep_staging_and_residency_exact() {
        let data = profile();
        let order = CapOrder::parse(&data).unwrap();
        for extra in 0..=PER_LAYER * LAYERS {
            let caps = std::array::from_fn(|i| {
                FLOOR + extra.saturating_sub(i * PER_LAYER).min(PER_LAYER) as u32
            });
            check_budget(&order, caps);
        }
        for floor in FLOOR..=EXPERTS as u32 {
            let mut almost_full = [EXPERTS as u32; LAYERS];
            almost_full[12] = floor;
            check_budget(&order, almost_full);
            assert_eq!(order.assign([floor; LAYERS]).unwrap(), [floor; LAYERS]);
        }
        for bad in [FLOOR - 1, EXPERTS as u32 + 1, u32::MAX] {
            let mut v = [FLOOR; LAYERS];
            v[3] = bad;
            assert!(order.assign(v).is_err());
        }
    }

    #[test]
    fn crossed_ranks_agree_before_reassigning() {
        let data = profile();
        let order = CapOrder::parse(&data).unwrap();
        let left = std::array::from_fn::<_, LAYERS, _>(|i| 248 + (i * 11 % 137) as u32);
        let right = std::array::from_fn::<_, LAYERS, _>(|i| 247 + (i * 53 % 138) as u32);
        let a = std::array::from_fn(|i| left[i].min(right[i]));
        let b = std::array::from_fn(|i| right[i].min(left[i]));
        let adapted = order.assign(a).unwrap();
        assert_eq!(adapted, order.assign(b).unwrap());
        assert_ne!(adapted, a);
        check_budget(&order, a);
        let physical =
            |v: [u32; LAYERS]| v.iter().sum::<u32>() + (384 - v.iter().min().unwrap()).max(128);
        assert!(physical(adapted) <= physical(left).min(physical(right)));
    }

    #[test]
    fn malformed_file_on_either_rank_and_disagreeing_caps_or_digest_fail_closed() {
        let good = vote(Some((&[280; LAYERS], 0x1234_5678_9abc_def0)));
        let failed = vote(None);
        assert!(unanimous(&good, &[good.to_vec(), good.to_vec()]));
        assert!(!unanimous(&failed, &[failed.to_vec(), failed.to_vec()]));
        assert!(!unanimous(&good, &[good.to_vec()]));
        for other in [failed.to_vec(), good[1..].to_vec()] {
            assert!(!unanimous(&good, &[good.to_vec(), other.clone()]));
            assert!(!unanimous(&good, &[other, good.to_vec()]));
        }
        for i in 0..good.len() {
            let mut other = good;
            other[i] ^= 1;
            assert!(!unanimous(&good, &[good.to_vec(), other.to_vec()]));
        }
    }

    #[test]
    fn reject_truncation_corruption_and_invalid_suffix_even_if_unused() {
        let mut bytes = profile();
        assert!(CapOrder::parse(&bytes[..BYTES - 1]).is_err());
        bytes.push(0);
        assert!(CapOrder::parse(&bytes).is_err());
        for index in [0, 8, 12, BODY - 1, BODY] {
            let mut broken = profile();
            broken[index] ^= 1;
            assert!(CapOrder::parse(&broken).is_err());
        }
        for index in [0, 8, 12] {
            let mut broken = profile();
            broken[index..index + 4].fill(0);
            seal(&mut broken);
            assert!(CapOrder::parse(&broken).is_err());
        }
        for invalid in [LAYERS as u8, 255, profile()[BODY - 2]] {
            let mut broken = profile();
            broken[BODY - 1] = invalid;
            seal(&mut broken);
            assert!(CapOrder::parse(&broken).is_err());
        }
    }
}
