//! Prefill workspace loaning (`DS41_TP2_WS_LOAN`, one and two offloading ranks).
//!
//! Mirrors `include/ds41_tp2_ws_loan.hpp` with strict ownership & non-aliasing guarantees:
//! - Decode/draft passes use at most `head_rows + PAD_ROWS` (`640 + 16`) rows of scratch buffers.
//! - The 4096-byte aligned tails behind those heads lend extra resident expert slots (`loan slots`)
//!   after `SMALL_STREAK = 2` consecutive small passes.
//! - ANY pass with `claim_rows(rows, split, sliced) > head_rows` atomically reclaims ALL loaned
//!   slots (`Step::TakeBack`) BEFORE any prefill workspace write can begin, migrating hot experts
//!   into base slots (`reclaim_loan_keep_hot`) and clearing all loan slot indices.

use crate::fnv;
use crate::{EXPERTS, LAYERS, PAGE_BYTES, WorldSize, err};
use mover_common::error::{Error, Result};

pub const HEAD_ROWS: u32 = 640;
pub const MAX_HEAD_ROWS: u32 = 1152;
pub const PAD_ROWS: u32 = 16;
pub const ALL_ROWS: u32 = 1 << 30;
pub const SMALL_STREAK: u32 = 2;
pub const SLOT_ALIGN: u64 = PAGE_BYTES; // 4096 B

pub const VOTE_COMPACT: u64 = 1;
pub const VOTE_AUTO_CAP: u64 = 2;
pub const VOTE_LARGE_BANKS: u64 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WsLoanMode {
    Off = 0,
    On = 1,
    Check = 2,
}

impl WsLoanMode {
    pub const fn default_for_world(world: WorldSize) -> Self {
        if world.uses_nvme_offload() { Self::On } else { Self::Off }
    }

    pub fn parse(raw: Option<&str>, world: WorldSize) -> Result<Self> {
        match raw {
            None | Some("") => Ok(Self::default_for_world(world)),
            Some("0") => Ok(Self::Off),
            Some("1") => Ok(Self::On),
            Some("2") => Ok(Self::Check),
            Some(other) => Err(Error(format!("invalid DS41_TP2_WS_LOAN='{other}'"))),
        }
    }
}

pub fn parse_head_rows(raw: Option<&str>) -> Result<u32> {
    match raw {
        None | Some("") => Ok(HEAD_ROWS),
        Some(s) => {
            let n: u32 = s.parse().map_err(|_| Error(format!("invalid DS41_TP2_WS_LOAN_ROWS='{s}'")))?;
            if !(HEAD_ROWS..=MAX_HEAD_ROWS).contains(&n) {
                return Err(Error(format!(
                    "DS41_TP2_WS_LOAN_ROWS={n} outside [{HEAD_ROWS}..={MAX_HEAD_ROWS}]"
                )));
            }
            Ok(n)
        }
    }
}

/// Half-open byte span `[begin, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub begin: u64,
    pub end: u64,
}

/// A contiguous aligned run of loaned expert slots inside a workspace tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub first: u64,
    pub slots: u32,
}

/// Complement of `keep` inside `[0, bytes)`.
pub fn gaps(bytes: u64, mut keep: Vec<Span>) -> Vec<Span> {
    keep.sort_by_key(|s| s.begin);
    let mut out = Vec::new();
    let mut at = 0u64;
    for k in keep {
        if k.end <= k.begin {
            continue;
        }
        if k.begin > at {
            out.push(Span { begin: at, end: k.begin.min(bytes) });
        }
        at = at.max(k.end);
        if at >= bytes {
            return out;
        }
    }
    if at < bytes {
        out.push(Span { begin: at, end: bytes });
    }
    out
}

/// Tail span behind the protected head (`head_rows + PAD_ROWS`) of a workspace buffer.
pub fn tail_of(base: u64, rows: u64, row_bytes: u64, head_rows: u32) -> Option<Span> {
    let keep = u64::from(head_rows) + u64::from(PAD_ROWS);
    if rows <= keep || row_bytes == 0 {
        return None;
    }
    let begin = base.checked_add(keep.checked_mul(row_bytes)?)?;
    let end = base.checked_add(rows.checked_mul(row_bytes)?)?;
    Some(Span { begin, end })
}

/// Packs as many `stride`-byte slots as fit inside `[lo, hi)`, aligned to `SLOT_ALIGN` (4096 B),
/// placed as far back toward `hi` as possible so the gap before `first` stays unused.
pub fn slots_in(lo: u64, hi: u64, stride: u64) -> Region {
    let aligned_lo = match lo.checked_add(SLOT_ALIGN - 1) {
        Some(v) => v & !(SLOT_ALIGN - 1),
        None => return Region { first: 0, slots: 0 },
    };
    if stride == 0 || hi <= aligned_lo {
        return Region { first: 0, slots: 0 };
    }
    let slots = ((hi - aligned_lo) / stride).min(u32::MAX as u64) as u32;
    if slots == 0 {
        return Region { first: 0, slots: 0 };
    }
    let raw_first = hi - (slots as u64) * stride;
    let first = raw_first & !(SLOT_ALIGN - 1);
    if first < aligned_lo {
        // Rounding down crossed below aligned_lo: drop 1 slot to stay strictly inside [aligned_lo, hi).
        let reduced = slots - 1;
        if reduced == 0 {
            return Region { first: 0, slots: 0 };
        }
        let f2 = (hi - (reduced as u64) * stride) & !(SLOT_ALIGN - 1);
        return Region { first: f2, slots: reduced };
    }
    Region { first, slots }
}

pub fn cut_slots(tails: &[Span], stride: u64) -> Vec<Region> {
    tails
        .iter()
        .map(|t| slots_in(t.begin, t.end, stride))
        .filter(|r| r.slots > 0)
        .collect()
}

pub fn count_slots(regions: &[Region]) -> u32 {
    regions.iter().map(|r| r.slots).fold(0u32, u32::saturating_add)
}

/// Packs startup vote word matching `ds41::tp2_ws::slot_vote`.
pub const fn slot_vote(
    compact: bool,
    loan_compact: u32,
    loan_raw: u32,
    auto_cap: bool,
    large_banks: bool,
) -> u64 {
    let c = if loan_compact > 0xFFFF { 0xFFFF } else { loan_compact } as u64;
    let r = if loan_raw > 0xFFFF { 0xFFFF } else { loan_raw } as u64;
    (if compact { VOTE_COMPACT } else { 0 })
        | (if auto_cap { VOTE_AUTO_CAP } else { 0 })
        | (if large_banks { VOTE_LARGE_BANKS } else { 0 })
        | (c << 16)
        | (r << 32)
}

/// All ranks lend the exact minimum loan slot count across all peers (0 if any rank has 0).
pub fn loan_slots_agreed(compact: bool, own: u64, world: WorldSize, peer_votes: &[u64]) -> u32 {
    let extract = |vote: u64| ((vote >> if compact { 16 } else { 32 }) & 0xFFFF) as u32;
    if world == WorldSize::One {
        return extract(own);
    }
    if peer_votes.len() < world.as_usize() {
        return 0;
    }
    peer_votes[..world.as_usize()]
        .iter()
        .copied()
        .fold(extract(own), |acc, v| acc.min(extract(v)))
}

/// Distributes `loan` extra slots across the 40 layers up to `target[l] - base[l]`, then round-robin
/// up to `max_cap`, matching `ds41::tp2_ws::split_loan`.
pub fn split_loan(
    base: &[u32; LAYERS],
    target: &[u32; LAYERS],
    loan: u32,
    max_cap: u32,
) -> [u32; LAYERS] {
    let cap_limit = max_cap.min(EXPERTS as u32);
    let mut out = [0u32; LAYERS];
    let mut left = loan;
    for l in 0..LAYERS {
        let want = target[l].saturating_sub(base[l]).min(cap_limit.saturating_sub(base[l]));
        out[l] = left.min(want);
        left -= out[l];
    }
    let mut more = true;
    while left > 0 && more {
        more = false;
        for l in 0..LAYERS {
            if left == 0 {
                break;
            }
            if base[l] + out[l] >= cap_limit {
                continue;
            }
            out[l] += 1;
            left -= 1;
            more = true;
        }
    }
    out
}

/// Effective row demand of a pass: split or sliced prefills require the whole workspace (`ALL_ROWS`).
pub const fn claim_rows(rows: u32, split: bool, sliced: bool) -> u32 {
    if split || sliced { ALL_ROWS } else { rows }
}

/// Folds the per-layer loan split into the startup residency digest (`ds41::tp2_ws::fold_split`).
pub fn fold_split(mut digest: u64, loan: &[u32; LAYERS]) -> u64 {
    if loan.iter().all(|&n| n == 0) {
        return digest;
    }
    for &n in loan {
        digest = (digest ^ u64::from(n)).wrapping_mul(fnv::PRIME);
    }
    digest
}

/// Transition action returned by [`WsLoanOwner::next_pass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WsLoanStep {
    Keep,
    Lend,
    TakeBack,
}

/// Strict single-owner workspace / loan state machine (`ds41::tp2_ws::Owner`).
///
/// Invariant:
/// - Whenever a pass with `rows > head_rows` (or `split || sliced`) enters, `lent` becomes `false`
///   and `Step::TakeBack` is returned if it was previously lent.
/// - No pass with `large > 0` or `parked == true` can ever observe `lent == true`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WsLoanOwner {
    pub lent: bool,
    pub large: u32,
    pub streak: u32,
    pub head_rows: u32,
}

impl Default for WsLoanOwner {
    fn default() -> Self {
        Self::new(HEAD_ROWS)
    }
}

impl WsLoanOwner {
    pub const fn new(head_rows: u32) -> Self {
        let clamped = if head_rows < HEAD_ROWS {
            HEAD_ROWS
        } else if head_rows > MAX_HEAD_ROWS {
            MAX_HEAD_ROWS
        } else {
            head_rows
        };
        Self { lent: false, large: 0, streak: 0, head_rows: clamped }
    }

    /// Computes ownership transition before a pass of `rows` rows starts.
    /// `parked`: a sliced prefill has live state parked behind the head rows.
    pub fn next_pass(&mut self, rows: u32, parked: bool) -> WsLoanStep {
        if rows > self.head_rows {
            self.streak = 0;
            if self.lent {
                self.lent = false;
                return WsLoanStep::TakeBack;
            }
            return WsLoanStep::Keep;
        }
        if self.lent || self.large > 0 || parked {
            return WsLoanStep::Keep;
        }
        self.streak = self.streak.saturating_add(1);
        if self.streak < SMALL_STREAK {
            return WsLoanStep::Keep;
        }
        self.lent = true;
        WsLoanStep::Lend
    }

    /// Marks start of an active large prefill pass (must be called after `next_pass` took back loan).
    pub fn begin_large(&mut self) -> Result<()> {
        if self.lent {
            return Err(err("cannot begin large workspace pass while WS_LOAN is lent"));
        }
        self.large = self.large.checked_add(1).ok_or_else(|| err("large pass count overflow"))?;
        self.streak = 0;
        Ok(())
    }

    /// Marks completion of a large prefill pass.
    pub fn end_large(&mut self) -> Result<()> {
        self.large = self.large.checked_sub(1).ok_or_else(|| err("unbalanced end_large"))?;
        Ok(())
    }
}
