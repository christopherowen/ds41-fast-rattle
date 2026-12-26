//! The boot list is a prefix of the pack's layer order. Take exactly the same
//! per-layer minima as Start before allocating or reading any of that prefix.

pub(super) fn agreed<const N: usize>(
    rank: usize,
    local: [u32; N],
    peers: &[Vec<u32>],
    floor: u32,
    maximum: u32,
) -> Result<[u32; N], &'static str> {
    if peers.len() != 2 || rank >= 2 || peers[rank].as_slice() != local.as_slice() {
        return Err("TP2 preallocation requires both ranks and the original local frame");
    }
    if !peers
        .iter()
        .all(|v| v.len() == N && v.iter().all(|n| (floor..=maximum).contains(n)))
    {
        return Err("invalid TP2 resident capacities before allocation");
    }
    Ok(std::array::from_fn(|i| local[i].min(peers[1 - rank][i])))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_totals_can_have_different_binding_prefixes() {
        let left = [226, 270, 384];
        let right = [227, 269, 384];
        let both = [left.to_vec(), right.to_vec()];
        for (rank, local) in [left, right].into_iter().enumerate() {
            let caps = agreed(rank, local, &both, 192, 384).unwrap();
            assert_eq!(caps, [226, 269, 384]);
        }
    }

    #[test]
    fn early_boot_matches_late_clamp_with_permuted_expert_ids() {
        use super::super::{EXPERTS, LAYERS, OffloadState, ResidencyMode};
        let load = |caps: [u32; LAYERS]| {
            let mut state = OffloadState::new(ResidencyMode::Tp2Offload, caps, true, false).unwrap();
            for (layer, &cap) in caps.iter().enumerate() {
                for slot in 0..cap {
                    let expert = (slot * 5 + layer as u32) % EXPERTS as u32;
                    state.record_gpu_loaded(layer, expert, slot as u16).unwrap();
                }
                state.mark_layer_materialized(layer).unwrap();
            }
            state
        };
        let local = [260; LAYERS];
        let peer = std::array::from_fn::<_, LAYERS, _>(|i| if i % 2 == 0 { 253 } else { 267 });
        let caps = agreed(0, local, &[local.to_vec(), peer.to_vec()], 192, EXPERTS as u32).unwrap();
        let early = load(caps);
        for mut late in [load(local), load(peer)] {
            late.lockstep_clamp_caps(&caps).unwrap();
            assert_eq!(early.boot_bindings().unwrap(), late.boot_bindings().unwrap());
        }
    }

    #[test]
    fn valid_caps_never_increase_the_total_with_staging() {
        for a in 192..=384 {
            for b in 192..=384 {
                let local = [a, 341, b];
                let peer = [b, 320, a];
                let both = [local.to_vec(), peer.to_vec()];
                let caps = agreed(0, local, &both, 192, 384).unwrap();
                assert_eq!(caps, agreed(1, peer, &both, 192, 384).unwrap());
                for old in [local, peer] {
                    assert!(caps.iter().zip(old).all(|(&x, y)| x <= y));
                    let physical = |v: [u32; 3]| v.iter().sum::<u32>() + (384 - v.iter().min().unwrap()).max(128);
                    assert!(physical(caps) <= physical(old));
                }
            }
        }
    }

    #[test]
    fn incomplete_malformed_or_swapped_vectors_fail_closed() {
        let a = [200, 300];
        let b = [220, 280];
        assert_eq!(agreed(0, a, &[a.to_vec(), a.to_vec()], 192, 384), Ok(a));
        for bad in [vec![195], vec![195, 220, 310], vec![191, 220], vec![384, 385]] {
            assert!(agreed(0, a, &[a.to_vec(), bad], 192, 384).is_err());
        }
        let both = [a.to_vec(), b.to_vec()];
        assert!(agreed(0, b, &both, 192, 384).is_err());
        assert!(agreed(1, a, &both, 192, 384).is_err());
        assert!(agreed(0, a, &both[..1], 192, 384).is_err());
        assert!(agreed(2, a, &both, 192, 384).is_err());
    }
}
