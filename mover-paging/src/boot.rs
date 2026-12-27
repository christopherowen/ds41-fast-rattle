//! Optional TP2 boot permutation. Only the resident prefix is consumed. The
//! pack remains authoritative for every ID, offset, weight and scale.

use crate::{EXPERTS, LAYERS, err, fnv};
use mover_common::error::Result;

const MAGIC: &[u8; 8] = b"TP2HOT01";
const HEADER: usize = 16; // magic, observed runs and decode frames as two u32s
const BODY: usize = HEADER + 2 * EXPERTS * LAYERS;
pub const BYTES: usize = BODY + 8;

pub struct BootOrder {
    pub runs: u32,
    pub frames: u32,
    pub digest: u64,
    layers: Vec<[u16; EXPERTS]>,
}

fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().copied().fold(fnv::OFFSET, fnv::mix_u8)
}

impl BootOrder {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != BYTES || &bytes[..8] != MAGIC {
            return Err(err("expected a complete TP2HOT01 profile"));
        }
        let runs = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let frames = u32::from_le_bytes(bytes[12..HEADER].try_into().unwrap());
        if runs == 0 || runs > frames {
            return Err(err("invalid TP2 boot profile run or frame count"));
        }
        let digest = digest(&bytes[..BODY]);
        if bytes[BODY..] != digest.to_le_bytes() {
            return Err(err("TP2 boot profile checksum mismatch"));
        }
        let mut layers = Vec::with_capacity(LAYERS);
        for (layer, data) in bytes[HEADER..BODY].chunks_exact(2 * EXPERTS).enumerate() {
            let mut seen = [false; EXPERTS];
            let mut ids = [0; EXPERTS];
            for (id, pair) in ids.iter_mut().zip(data.chunks_exact(2)) {
                *id = u16::from_le_bytes([pair[0], pair[1]]);
                let e = usize::from(*id);
                if e >= EXPERTS || std::mem::replace(&mut seen[e], true) {
                    return Err(err(format!("invalid TP2 expert permutation at layer {layer}, ID {e}")));
                }
            }
            layers.push(ids);
        }
        Ok(Self {
            runs,
            frames,
            digest,
            layers,
        })
    }

    pub fn prefix(&self, layer: usize, cap: u32) -> Result<Vec<u32>> {
        let ids = self
            .layers
            .get(layer)
            .and_then(|ids| ids.get(..cap as usize))
            .ok_or_else(|| err("TP2 boot profile layer or capacity outside the model"))?;
        Ok(ids.iter().copied().map(u32::from).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seal(bytes: &mut [u8]) {
        let check = digest(&bytes[..BODY]);
        bytes[BODY..].copy_from_slice(&check.to_le_bytes());
    }

    fn profile() -> Vec<u8> {
        let mut bytes = Vec::from(MAGIC.as_slice());
        bytes.extend_from_slice(&7u32.to_le_bytes());
        bytes.extend_from_slice(&50u32.to_le_bytes());
        for layer in 0..LAYERS {
            for i in 0..EXPERTS {
                bytes.extend_from_slice(&(((i * 5 + layer) % EXPERTS) as u16).to_le_bytes());
            }
        }
        bytes.resize(BYTES, 0);
        seal(&mut bytes);
        bytes
    }

    #[test]
    fn unequal_rank_caps_take_identical_common_prefixes() {
        let p = BootOrder::parse(&profile()).unwrap();
        assert_eq!((p.runs, p.frames), (7, 50));
        for layer in 0..LAYERS {
            let all = p.prefix(layer, EXPERTS as u32).unwrap();
            for n in 0..=EXPERTS {
                assert_eq!(p.prefix(layer, n as u32).unwrap(), all[..n]);
            }
            assert_eq!(all[0], layer as u32);
        }
        assert!(p.prefix(LAYERS, 1).is_err());
        assert!(p.prefix(0, EXPERTS as u32 + 1).is_err());
    }

    #[test]
    fn reject_wrong_size_corruption_bad_metadata_or_duplicate_even_outside_prefix() {
        let good = profile();
        assert!(BootOrder::parse(&good[..BYTES - 1]).is_err());
        assert!(BootOrder::parse(&[good.as_slice(), &[0]].concat()).is_err());
        let mut bad = good.clone();
        bad[BODY + 4] ^= 1;
        assert!(BootOrder::parse(&bad).is_err());
        for at in [0, 8, 12, BODY - 2] {
            let mut bad = good.clone();
            bad[at] = 0;
            bad[at + 1] = if at == BODY - 2 { 2 } else { 0 };
            seal(&mut bad);
            assert!(BootOrder::parse(&bad).is_err());
        }
        let mut duplicate = good;
        duplicate.copy_within(BODY - 4..BODY - 2, BODY - 2);
        seal(&mut duplicate);
        assert!(BootOrder::parse(&duplicate).is_err());
    }
}
