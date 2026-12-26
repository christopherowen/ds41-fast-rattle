//! Lockstep Suffix Automaton (`SuffixAutomaton`) + Baker-parameterized `SkeletonSam`
//! speculative drafter & post-DSpark tail chainer (`DS41_SAM_CHAIN=1`, `sam_chain_max=4`,
//! `sam_chain_max_b=2` from ds41-fast v0.19.0).
//!
//! Design properties:
//! - Pure integer & deterministic (`BTreeMap` / sorted `Vec` transitions — zero hash-seed
//!   nondeterminism across TP1–TP4 ranks).
//! - Read-only post-DSpark chaining: walks the immutable committed automaton along
//!   `[...committed_tail, dspark_0, ..., dspark_{k-1}]` without mutating any state, so
//!   rejected speculative tokens can never leak into the automaton.
//! - Lossless `K=0` greedy equivalence: all SAM-proposed and SAM-chained tokens pass through
//!   our AnTT-verified `verify_speculative_greedy` (`tp_exec::verify_sam_chained_greedy`).

use crate::spec::PldProposal;
use std::collections::BTreeMap;

/// Maximum extra tokens chained onto the tail of a DSpark draft (`DS41_SAM_CHAIN_MAX = 4`).
pub const SAM_CHAIN_MAX: u32 = 4;
/// Maximum concurrent active requests allowed to enable post-DSpark SAM chaining (`DS41_SAM_CHAIN_MAX_B = 2`).
pub const SAM_CHAIN_MAX_B: u32 = 2;
/// Minimum exact suffix match length to skip DSpark and propose a standalone SAM copy draft.
pub const SAM_MIN_MATCH_STANDALONE: usize = 4;
/// Minimum exact suffix match length to chain extra tokens after a DSpark draft.
pub const SAM_MIN_MATCH_CHAIN: usize = 3;
/// Minimum exact suffix match length in cross-session `CorpusSam` to skip GPU DSpark (`0.00 ms` draft).
/// Lowered from 6 -> 5 (requiring `>= 2` continuation tokens and respecting `u32::MAX` turn boundaries)
/// so recurring code/structured idioms trigger zero-GPU skips without false skips on short prose n-grams.
pub const CORPUS_SAM_SKIP_MIN_MATCH: usize = 5;
/// Minimum exact suffix match length in cross-session `CorpusSam` for post-DSpark tail chaining.
pub const CORPUS_SAM_CHAIN_MIN_MATCH: usize = 4;
/// Maximum draft length proposed by a zero-GPU-cost `CorpusSam` skip.
pub const CORPUS_SAM_MAX_SKIP_K: u32 = 16;
/// Multi-order N-gram orders for fixed-RAM persistent `SpecMemory` (`ds41_spec_memory.hpp`).
pub const SPEC_MEM_ORDERS: [usize; 3] = [3, 5, 8];
/// Sets per order (`2^13 = 8192`, 2 ways x 24 B = 384 KiB/order, `1.125 MiB` total < 2 MiB host RAM).
pub const SPEC_MEM_SETS_PER_ORDER: usize = 8_192;
/// Maximum chained tokens proposed by a single `SpecMemory` lookup (`kMaxDraftLen = 8`).
pub const SPEC_MEM_MAX_DRAFT_K: u32 = 8;
/// Maximum cold-miss EWMA (Q16, `0.25 = 16_384`) under which post-DSpark SAM chaining is enabled.
pub const SAM_CHAIN_MAX_P_COLD_Q16: u32 = 16_384;
/// Tail context length inspected when walking the read-only SAM for post-DSpark chaining.
const SAM_QUERY_TAIL: usize = 64;
/// Maximum history kept in the automaton (sliding rebuild cap to bound RAM on huge prompts).
const SAM_MAX_HISTORY: usize = 32_768;

/// Pure-integer concurrency, room, and cold-miss budget for post-DSpark SAM chaining.
/// Mirrors `tp_exec/src/lib.rt::sam_chain_total_k` (`k_neural + budget == sam_chain_total_k`).
#[inline]
pub const fn sam_chain_budget(
    active_reqs: u32,
    k_neural: u32,
    max_chain: u32,
    max_total_k: u32,
    p_cold_q16: u32,
) -> u32 {
    if active_reqs == 0
        || active_reqs > SAM_CHAIN_MAX_B
        || max_chain == 0
        || k_neural >= max_total_k
        || p_cold_q16 > SAM_CHAIN_MAX_P_COLD_Q16
    {
        return 0;
    }
    let room = max_total_k - k_neural;
    if room < max_chain { room } else { max_chain }
}

/// Pure-integer confidence-gated DSpark early-stop draft depth:
/// computes the deepest draft step `r in 1..=max_k` whose geometric survival `a^r >= tau_q16`
/// (matching `dead_rows` pruning), then grants `+1` optimistic headroom clamped to `[min_k.min(max_k), max_k]`
/// so low-survival prose steps avoid burning GPU Markov rollout steps on tails that `dead_rows` would prune,
/// while preserving upward promotion on high-confidence streaks.
#[inline]
pub const fn early_stop_draft_depth(accept_q16: u32, tau_q16: u32, min_k: u32, max_k: u32) -> u32 {
    if max_k == 0 {
        return 0;
    }
    let floor_k = if min_k < max_k { min_k } else { max_k };
    if tau_q16 == 0 || accept_q16 >= 65_536 {
        return max_k;
    }
    let a = accept_q16 as u64;
    let tau = tau_q16 as u64;
    let mut surv = 65_536u64;
    let mut last_live = 0u32;
    let mut r = 1u32;
    while r <= max_k {
        surv = (surv * a) / 65_536u64;
        if surv >= tau {
            last_live = r;
        } else {
            break;
        }
        r += 1;
    }
    let with_headroom = last_live + 1;
    if with_headroom < floor_k {
        floor_k
    } else if with_headroom > max_k {
        max_k
    } else {
        with_headroom
    }
}

/// Pure-integer length gate for zero-GPU-cost cross-session `CorpusSam` skips.
/// Mirrors `tp_exec/src/lib.rt::corpus_sam_skip_k` 1:1.
#[inline]
pub const fn corpus_sam_skip_k(match_len: u32, min_match: u32, cand_len: u32, max_k: u32) -> u32 {
    if match_len < min_match || cand_len < 2 || max_k == 0 {
        return 0;
    }
    let cap = if max_k < CORPUS_SAM_MAX_SKIP_K { max_k } else { CORPUS_SAM_MAX_SKIP_K };
    if cand_len < cap { cand_len } else { cap }
}

#[derive(Clone, Debug)]
struct SamState {
    len: usize,
    link: Option<usize>,
    /// Most recent end-position (0-based index in `history`) of an occurrence in this state's class.
    last_pos: usize,
    /// Immediately preceding occurrence end-position when `last_pos` was updated (enables
    /// matching the tip of `history` itself against its previous occurrence in O(1)).
    prev_pos: Option<usize>,
    /// Sorted `(token_id, next_state)` transitions (deterministic across all ranks).
    next: Vec<(u32, usize)>,
}

impl SamState {
    fn new(len: usize, link: Option<usize>, last_pos: usize, prev_pos: Option<usize>) -> Self {
        Self { len, link, last_pos, prev_pos, next: Vec::new() }
    }

    #[inline]
    fn get(&self, tok: u32) -> Option<usize> {
        self.next.binary_search_by_key(&tok, |&(k, _)| k).ok().map(|idx| self.next[idx].1)
    }

    #[inline]
    fn set(&mut self, tok: u32, target: usize) {
        match self.next.binary_search_by_key(&tok, |&(k, _)| k) {
            Ok(idx) => self.next[idx].1 = target,
            Err(idx) => self.next.insert(idx, (tok, target)),
        }
    }

    #[inline]
    fn record_pos(&mut self, pos: usize) {
        if pos != self.last_pos {
            self.prev_pos = Some(self.last_pos);
            self.last_pos = pos;
        }
    }
}

/// Online O(1)-amortized deterministic Suffix Automaton over token IDs (`u32`).
#[derive(Clone, Debug)]
pub struct SuffixAutomaton {
    history: Vec<u32>,
    states: Vec<SamState>,
    last: usize,
}

impl Default for SuffixAutomaton {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixAutomaton {
    pub fn new() -> Self {
        Self { history: Vec::new(), states: vec![SamState::new(0, None, 0, None)], last: 0 }
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.states.clear();
        self.states.push(SamState::new(0, None, 0, None));
        self.last = 0;
    }

    pub fn history(&self) -> &[u32] {
        &self.history
    }

    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    pub fn append(&mut self, token: u32) {
        if self.history.len() >= SAM_MAX_HISTORY {
            // Keep the most recent half so memory stays strictly bounded on very long sessions.
            let keep_from = self.history.len() - (SAM_MAX_HISTORY / 2);
            let tail = self.history[keep_from..].to_vec();
            self.reset();
            for t in tail {
                self.extend_one(t);
            }
        }
        self.extend_one(token);
    }

    pub fn append_slice(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.append(tok);
        }
    }

    /// Rolls back to exact committed length `len`, guaranteeing zero leaked speculative tokens.
    pub fn truncate_to(&mut self, len: usize) {
        if len >= self.history.len() {
            return;
        }
        let kept = self.history[..len].to_vec();
        self.reset();
        for tok in kept {
            self.extend_one(tok);
        }
    }

    fn extend_one(&mut self, tok: u32) {
        let pos = self.history.len();
        self.history.push(tok);

        let cur = self.states.len();
        let cur_len = self.states[self.last].len + 1;
        self.states.push(SamState::new(cur_len, None, pos, None));

        let mut p_opt = Some(self.last);
        while let Some(p) = p_opt {
            if self.states[p].get(tok).is_some() {
                break;
            }
            self.states[p].set(tok, cur);
            p_opt = self.states[p].link;
        }

        match p_opt {
            None => {
                self.states[cur].link = Some(0);
            }
            Some(p) => {
                let q = self.states[p].get(tok).unwrap();
                if self.states[p].len + 1 == self.states[q].len {
                    self.states[cur].link = Some(q);
                    // Every string in `q`'s class is a suffix of `history[..=pos]`.
                    self.states[q].record_pos(pos);
                } else {
                    let clone = self.states.len();
                    let mut cloned = self.states[q].clone();
                    cloned.len = self.states[p].len + 1;
                    // `q`'s prior `last_pos` becomes `prev_pos` and `pos` is the newest occurrence.
                    cloned.record_pos(pos);
                    self.states.push(cloned);

                    let mut walk = Some(p);
                    while let Some(w) = walk {
                        if self.states[w].get(tok) != Some(q) {
                            break;
                        }
                        self.states[w].set(tok, clone);
                        walk = self.states[w].link;
                    }
                    self.states[q].link = Some(clone);
                    self.states[cur].link = Some(clone);
                }
            }
        }
        self.last = cur;
    }

    /// Read-only query: finds the longest suffix of `query` (with length `>= min_match`) that has
    /// a valid continuation (`end_pos + 1 < history.len()`) and returns `(match_len, continuation)`.
    pub fn extend_chain(&self, query: &[u32], min_match: usize, max_extra: usize) -> (usize, Vec<u32>) {
        if max_extra == 0 || query.len() < min_match || self.history.len() <= min_match {
            return (0, Vec::new());
        }
        let mut state = 0usize;
        let mut matched = 0usize;
        for &tok in query {
            if let Some(nxt) = self.states[state].get(tok) {
                state = nxt;
                matched += 1;
            } else {
                while state != 0 && self.states[state].get(tok).is_none() {
                    state = self.states[state].link.unwrap_or(0);
                }
                if let Some(nxt) = self.states[state].get(tok) {
                    matched = self.states[state].len + 1;
                    state = nxt;
                } else {
                    state = 0;
                    matched = 0;
                }
            }
        }

        // Walk suffix links if the matched state only ends at the very tip of `history`.
        let hist_len = self.history.len();
        let mut cur_state = state;
        let mut cur_len = matched;
        while cur_len >= min_match && cur_state != 0 {
            let st = &self.states[cur_state];
            let end_pos = if st.last_pos + 1 < hist_len {
                Some(st.last_pos)
            } else {
                st.prev_pos.filter(|&pp| pp + 1 < hist_len)
            };
            if let Some(ep) = end_pos {
                let start = ep + 1;
                let end = (start + max_extra).min(hist_len);
                if end > start {
                    return (cur_len, self.history[start..end].to_vec());
                }
            }
            match st.link {
                Some(link) if link != 0 => {
                    cur_state = link;
                    cur_len = self.states[link].len;
                }
                _ => break,
            }
        }
        (0, Vec::new())
    }

    /// Proposes a standalone continuation from the current tip of `history` without GPU drafting.
    pub fn propose_standalone(&self, min_match: usize, max_k: usize) -> (usize, Vec<u32>) {
        let start = self.history.len().saturating_sub(SAM_QUERY_TAIL);
        self.extend_chain(&self.history[start..], min_match, max_k)
    }
}

/// Baker-parameterized structural Skeleton SAM (`SkeletonSamIndex` from ds41-fast v0.19.0):
/// matches repeated structural code/prose patterns with consistent variable renaming across
/// window sizes `[12, 8, 5]` and stops immediately on any unmapped token.
#[derive(Clone, Debug, Default)]
pub struct SkeletonSam {
    history: Vec<u32>,
    index: BTreeMap<u64, usize>,
    indexed_up_to: usize,
}

impl SkeletonSam {
    const WIN_SIZES: [usize; 3] = [12, 8, 5];
    const MIN_CONT: usize = 2;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.index.clear();
        self.indexed_up_to = 0;
    }

    pub fn append_slice(&mut self, tokens: &[u32]) {
        self.history.extend_from_slice(tokens);
        if self.history.len() > SAM_MAX_HISTORY {
            let keep_from = self.history.len() - (SAM_MAX_HISTORY / 2);
            let tail = self.history[keep_from..].to_vec();
            self.reset();
            self.history = tail;
        }
        self.index_new_windows();
    }

    pub fn truncate_to(&mut self, len: usize) {
        if len >= self.history.len() {
            return;
        }
        let kept = self.history[..len].to_vec();
        self.reset();
        self.history = kept;
        self.index_new_windows();
    }

    fn index_new_windows(&mut self) {
        let n = self.history.len();
        for &w in &Self::WIN_SIZES {
            if n < w + Self::MIN_CONT {
                continue;
            }
            let max_pos = n - w - Self::MIN_CONT;
            let start_pos = self.indexed_up_to.saturating_sub(w + Self::MIN_CONT - 1);
            for pos in start_pos..=max_pos {
                let key = Self::baker_hash(&self.history[pos..pos + w]);
                self.index.insert(key, pos);
            }
        }
        self.indexed_up_to = n;
    }

    fn baker_hash(win: &[u32]) -> u64 {
        let mut seen_tok = [0u32; 12];
        let mut seen_pos = [0usize; 12];
        let mut n_seen = 0usize;
        let mut h = 0xCBF2_9CE4_8422_2325u64 ^ (win.len() as u64);
        for (j, &t) in win.iter().enumerate() {
            let mut dist = 0usize;
            let mut found = false;
            for s in 0..n_seen {
                if seen_tok[s] == t {
                    dist = j - seen_pos[s];
                    seen_pos[s] = j;
                    found = true;
                    break;
                }
            }
            if !found && n_seen < 12 {
                seen_tok[n_seen] = t;
                seen_pos[n_seen] = j;
                n_seen += 1;
            }
            h ^= dist as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    /// Read-only parameterized continuation: verifies bijective renaming over the window and stops
    /// immediately on any unmapped token (never emits wild guesses).
    pub fn extend_chain(&self, context_tail: &[u32], max_extra: usize) -> Vec<u32> {
        if max_extra == 0 || self.history.is_empty() {
            return Vec::new();
        }
        let n = self.history.len();
        let qn = context_tail.len();
        for &w in &Self::WIN_SIZES {
            if qn < w {
                continue;
            }
            let qwin = &context_tail[qn - w..qn];
            let key = Self::baker_hash(qwin);
            let Some(&match_pos) = self.index.get(&key) else {
                continue;
            };
            if match_pos + w >= n {
                continue;
            }
            // Verify consistent renaming h_tok -> q_tok across the full window.
            let mut map_keys = [0u32; 12];
            let mut map_vals = [0u32; 12];
            let mut map_len = 0usize;
            let mut consistent = true;
            for j in 0..w {
                let h_tok = self.history[match_pos + j];
                let q_tok = qwin[j];
                if let Some(pos) = map_keys[..map_len].iter().position(|&k| k == h_tok) {
                    if map_vals[pos] != q_tok {
                        consistent = false;
                        break;
                    }
                } else {
                    map_keys[map_len] = h_tok;
                    map_vals[map_len] = q_tok;
                    map_len += 1;
                }
            }
            if !consistent {
                continue;
            }
            let mut out = Vec::with_capacity(max_extra);
            for step in 0..max_extra {
                let src = match_pos + w + step;
                if src >= n {
                    break;
                }
                let cand = self.history[src];
                if let Some(pos) = map_keys[..map_len].iter().position(|&k| k == cand) {
                    out.push(map_vals[pos]);
                } else {
                    // Hard safety rule: stop immediately on any unmapped token.
                    break;
                }
            }
            if out.len() >= Self::MIN_CONT {
                return out;
            }
        }
        Vec::new()
    }
}

/// Combined lossless SAM + SkeletonSAM drafter and post-DSpark tail chainer.
#[derive(Clone, Debug, Default)]
pub struct SamChainDrafter {
    exact: SuffixAutomaton,
    skeleton: SkeletonSam,
}

impl SamChainDrafter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.exact.reset();
        self.skeleton.reset();
    }

    pub fn history_len(&self) -> usize {
        self.exact.history_len()
    }

    /// Returns the most recent committed tail slice (`<= 64` tokens) for read-only cross-session queries.
    pub fn tail_slice(&self) -> &[u32] {
        let hist = self.exact.history();
        let start = hist.len().saturating_sub(SAM_QUERY_TAIL);
        &hist[start..]
    }

    pub fn append_slice(&mut self, tokens: &[u32]) {
        self.exact.append_slice(tokens);
        self.skeleton.append_slice(tokens);
    }

    pub fn truncate_to(&mut self, len: usize) {
        self.exact.truncate_to(len);
        self.skeleton.truncate_to(len);
    }

    /// Standalone high-confidence SAM copy proposal (zero GPU draft cost when matched).
    pub fn propose_standalone(&self, max_k: usize) -> Vec<u32> {
        self.propose_standalone_with_fallback(max_k, true)
    }

    /// The exact match always wins. Disabling renaming leaves the committed
    /// indices intact in case a later batch uses the structural fallback.
    pub fn propose_standalone_with_fallback(&self, max_k: usize, allow_skeleton: bool) -> Vec<u32> {
        let (_, toks) = self.exact.propose_standalone(SAM_MIN_MATCH_STANDALONE, max_k);
        if toks.len() >= 2 {
            return toks;
        }
        if !allow_skeleton {
            return Vec::new();
        }
        self.skeleton.extend_chain(self.tail_slice(), max_k)
    }

    /// Read-only post-DSpark SAM chaining: appends up to `SAM_CHAIN_MAX` (`4`) free suffix
    /// continuation tokens onto `dspark_tokens` when `active_reqs <= SAM_CHAIN_MAX_B (2)` and
    /// cold-miss pressure is below `SAM_CHAIN_MAX_P_COLD_Q16`. Never mutates automaton state.
    pub fn extend_post_dspark(
        &self,
        active_reqs: u32,
        dspark_tokens: &[u32],
        max_total_k: u32,
        p_cold_q16: u32,
    ) -> Vec<u32> {
        self.extend_post_dspark_with_fallback(active_reqs, dspark_tokens, max_total_k, p_cold_q16, true)
    }

    /// Keep the same chain budget and exact-match threshold for either policy.
    pub fn extend_post_dspark_with_fallback(
        &self,
        active_reqs: u32,
        dspark_tokens: &[u32],
        max_total_k: u32,
        p_cold_q16: u32,
        allow_skeleton: bool,
    ) -> Vec<u32> {
        let budget = sam_chain_budget(
            active_reqs,
            dspark_tokens.len() as u32,
            SAM_CHAIN_MAX,
            max_total_k,
            p_cold_q16,
        ) as usize;
        if budget < 2 {
            return Vec::new();
        }
        let hist = self.exact.history();
        let tail_start = hist.len().saturating_sub(SAM_QUERY_TAIL);
        let mut query = Vec::with_capacity((hist.len() - tail_start) + dspark_tokens.len());
        query.extend_from_slice(&hist[tail_start..]);
        query.extend_from_slice(dspark_tokens);

        let (_, exact_chain) = self.exact.extend_chain(&query, SAM_MIN_MATCH_CHAIN, budget);
        if exact_chain.len() >= 2 {
            return exact_chain;
        }
        if !allow_skeleton {
            return Vec::new();
        }
        self.skeleton.extend_chain(&query, budget)
    }
}

/// Persistent cross-session read-only Suffix Automaton (`CorpusSam`):
/// accumulates ONLY committed prompt & verified tokens across warmup rounds and prior requests
/// inside a persistent server process (never unverified drafts!).
/// - Triggers `0.00 ms` GPU DSpark skip whenever exact match `>= CORPUS_SAM_SKIP_MIN_MATCH (6)` tokens.
/// - Provides read-only post-DSpark tail extension (`match >= 4`, up to `+4` free tokens) as fallback.
/// - 100% lossless because every proposed token passes through `verify_speculative_greedy` (`K=0` exact).
#[derive(Clone, Debug, Default)]
pub struct CorpusSam {
    sam: SuffixAutomaton,
}

impl CorpusSam {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.sam.reset();
    }

    pub fn history_len(&self) -> usize {
        self.sam.history_len()
    }

    /// Appends committed tokens from a warmup or completed request, separated by a boundary sentinel
    /// (`u32::MAX`, outside vocabulary) so matches never straddle across unrelated request boundaries.
    pub fn append_turn_committed(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        if self.sam.history_len() > 0 {
            self.sam.append(u32::MAX);
        }
        self.sam.append_slice(tokens);
    }

    /// Appends committed streaming tokens within the current request (no boundary sentinel).
    pub fn append_committed(&mut self, tokens: &[u32]) {
        self.sam.append_slice(tokens);
    }

    /// Zero-GPU-cost standalone skip: proposes up to `min(max_k, 16)` tokens when `query_tail`
    /// matches `>= CORPUS_SAM_SKIP_MIN_MATCH` contiguous committed tokens in the corpus.
    /// Stops immediately before any `u32::MAX` turn boundary sentinel.
    pub fn propose_skip(&self, query_tail: &[u32], max_k: u32) -> Vec<u32> {
        self.propose_skip_with_match(query_tail, max_k).tokens
    }

    /// Retain the suffix match length for controllers that gate standalone skips.
    pub fn propose_skip_with_match(&self, query_tail: &[u32], max_k: u32) -> PldProposal {
        let cap = max_k.min(CORPUS_SAM_MAX_SKIP_K) as usize;
        if cap < 2 || query_tail.len() < CORPUS_SAM_SKIP_MIN_MATCH {
            return PldProposal::default();
        }
        let (mlen, mut toks) = self.sam.extend_chain(query_tail, CORPUS_SAM_SKIP_MIN_MATCH, cap);
        if let Some(pos) = toks.iter().position(|&t| t == u32::MAX) {
            toks.truncate(pos);
        }
        let keep = corpus_sam_skip_k(
            mlen as u32,
            CORPUS_SAM_SKIP_MIN_MATCH as u32,
            toks.len() as u32,
            max_k,
        ) as usize;
        toks.truncate(keep);
        PldProposal { tokens: toks, match_len: mlen as u32 }
    }

    /// Read-only post-DSpark corpus tail extension (`match >= 4`, gated by `sam_chain_budget`).
    pub fn extend_post_dspark(
        &self,
        active_reqs: u32,
        committed_tail: &[u32],
        dspark_tokens: &[u32],
        max_total_k: u32,
        p_cold_q16: u32,
    ) -> Vec<u32> {
        let budget = sam_chain_budget(
            active_reqs,
            dspark_tokens.len() as u32,
            SAM_CHAIN_MAX,
            max_total_k,
            p_cold_q16,
        ) as usize;
        if budget < 2 {
            return Vec::new();
        }
        let mut query = Vec::with_capacity(committed_tail.len() + dspark_tokens.len());
        query.extend_from_slice(committed_tail);
        query.extend_from_slice(dspark_tokens);
        let (_, mut toks) = self.sam.extend_chain(&query, CORPUS_SAM_CHAIN_MIN_MATCH, budget);
        if let Some(pos) = toks.iter().position(|&t| t == u32::MAX) {
            toks.truncate(pos);
        }
        if toks.len() >= 2 { toks } else { Vec::new() }
    }
}

/// Deterministic `splitmix64` mixer matching `ds41_spec_memory.hpp::splitmix64`.
#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Independent 128-bit context fingerprint `(idx_hash, tag)` with bit 0 forced to 1 (`tag == 0` = empty).
#[inline]
fn hash_context_128(order: usize, toks: &[u32]) -> (u64, u64) {
    let mut h1 = splitmix64(0x243F_6A88_85A3_08D3 ^ (order as u64));
    let mut h2 = splitmix64(0x1319_8A2E_0370_7344 ^ ((order as u64) << 32));
    for (i, &tok) in toks.iter().take(order).enumerate() {
        let t = tok as u64;
        let step = (i + 1) as u64;
        h1 = splitmix64(h1 ^ t.wrapping_add(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(step)));
        h2 = splitmix64(
            h2 ^ t
                .wrapping_mul(0xD6E8_FEB8_6659_FD93)
                .wrapping_add(0xA076_1D64_78BD_642F_u64.wrapping_mul(step)),
        );
    }
    (h1, h2 | 1)
}

/// Compact 24-byte 2-way N-gram slot (2 slots = 48 B/set; `1.125 MiB` total across `{3, 5, 8}`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SpecMemSlot {
    tag: u64,
    tok: [u32; 2],
    weight: [u32; 2],
}

impl SpecMemSlot {
    #[inline]
    fn record(&mut self, next_tok: u32) {
        if self.tok[0] == next_tok && self.weight[0] > 0 {
            self.weight[0] = self.weight[0].saturating_add(2);
        } else if self.tok[1] == next_tok && self.weight[1] > 0 {
            self.weight[1] = self.weight[1].saturating_add(2);
            if self.weight[1] > self.weight[0] {
                self.tok.swap(0, 1);
                self.weight.swap(0, 1);
            }
        } else if self.weight[0] == 0 {
            self.tok[0] = next_tok;
            self.weight[0] = 2;
        } else if self.weight[1] == 0 || self.weight[1] <= 2 {
            self.tok[1] = next_tok;
            self.weight[1] = 2;
        } else {
            self.weight[1] -= 1;
        }
        if self.weight[0] >= 1024 {
            self.weight[0] = (self.weight[0] >> 1).max(1);
            self.weight[1] >>= 1;
        }
    }

    #[inline]
    fn total_weight(&self) -> u32 {
        self.weight[0].saturating_add(self.weight[1])
    }

    #[inline]
    fn best_confident(&self, min_weight: u32) -> Option<u32> {
        if self.tag == 0 || self.weight[0] < min_weight {
            return None;
        }
        if self.weight[0] < self.weight[1].saturating_mul(2) {
            return None;
        }
        Some(self.tok[0])
    }
}

/// Fixed-RAM (`1.125 MiB` host RAM, `0 B` GPU VRAM), lockstep-deterministic 2-way set-associative
/// multi-order `{3, 5, 8}` N-gram speculative memory (`ds41_spec_memory.hpp`).
#[derive(Clone, Debug)]
pub struct SpecMemory {
    sets_per_order: usize,
    mask: usize,
    tables: [Vec<SpecMemSlot>; 3],
}

impl Default for SpecMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl SpecMemory {
    pub fn new() -> Self {
        Self::with_sets_per_order(SPEC_MEM_SETS_PER_ORDER)
    }

    pub fn with_sets_per_order(sets: usize) -> Self {
        let sets = sets.max(64).next_power_of_two();
        let len = sets * 2;
        Self {
            sets_per_order: sets,
            mask: sets - 1,
            tables: [
                vec![SpecMemSlot::default(); len],
                vec![SpecMemSlot::default(); len],
                vec![SpecMemSlot::default(); len],
            ],
        }
    }

    pub fn memory_bytes(&self) -> usize {
        3 * self.sets_per_order * 2 * core::mem::size_of::<SpecMemSlot>()
    }

    /// Strictly causal ingestion of verified committed tokens (never tentative speculative drafts!).
    pub fn ingest_committed(&mut self, tokens: &[u32]) {
        for (ord_idx, &order) in SPEC_MEM_ORDERS.iter().enumerate() {
            if tokens.len() <= order {
                continue;
            }
            for end in order..tokens.len() {
                let ctx = &tokens[end - order..end];
                let next_tok = tokens[end];
                if next_tok == u32::MAX || ctx.contains(&u32::MAX) {
                    continue;
                }
                let (idx_hash, tag) = hash_context_128(order, ctx);
                let base = ((idx_hash as usize) & self.mask) * 2;
                let tbl = &mut self.tables[ord_idx];
                if tbl[base].tag == tag {
                    tbl[base].record(next_tok);
                } else if tbl[base + 1].tag == tag {
                    tbl[base + 1].record(next_tok);
                } else if tbl[base].tag == 0 {
                    tbl[base] = SpecMemSlot { tag, tok: [next_tok, 0], weight: [2, 0] };
                } else if tbl[base + 1].tag == 0 {
                    tbl[base + 1] = SpecMemSlot { tag, tok: [next_tok, 0], weight: [2, 0] };
                } else {
                    let victim = if tbl[base].total_weight() < tbl[base + 1].total_weight() {
                        base
                    } else {
                        base + 1
                    };
                    tbl[victim] = SpecMemSlot { tag, tok: [next_tok, 0], weight: [2, 0] };
                }
            }
        }
    }

    #[inline]
    fn lookup_one(&self, ctx: &[u32], min_order: usize) -> Option<(u32, usize)> {
        for &(ord_idx, order) in &[(2usize, 8usize), (1, 5), (0, 3)] {
            if order < min_order || ctx.len() < order {
                continue;
            }
            let slice = &ctx[ctx.len() - order..];
            if slice.contains(&u32::MAX) {
                continue;
            }
            let (idx_hash, tag) = hash_context_128(order, slice);
            let base = ((idx_hash as usize) & self.mask) * 2;
            let tbl = &self.tables[ord_idx];
            let min_w = if order == 3 { 4 } else { 2 };
            for way in 0..2 {
                if tbl[base + way].tag == tag {
                    if let Some(tok) = tbl[base + way].best_confident(min_w) {
                        return Some((tok, order));
                    }
                }
            }
        }
        None
    }

    /// Zero-GPU-cost cross-session skip proposal: requires an initial order >= 5 match and
    /// chains up to `min(max_k, 8)` tokens (returns empty if fewer than 2 tokens chain).
    pub fn propose_skip(&self, committed_tail: &[u32], max_k: u32) -> Vec<u32> {
        self.propose_skip_with_match(committed_tail, max_k).tokens
    }

    /// The first lookup determines the match length. Later predictions may
    /// use shorter contexts and must never upgrade a weak initial match.
    pub fn propose_skip_with_match(&self, committed_tail: &[u32], max_k: u32) -> PldProposal {
        let cap = max_k.min(SPEC_MEM_MAX_DRAFT_K) as usize;
        if cap < 2 || committed_tail.len() < 5 {
            return PldProposal::default();
        }
        let mut match_len = 0;
        let mut window: Vec<u32> = committed_tail[committed_tail.len().saturating_sub(8)..].to_vec();
        let mut out = Vec::with_capacity(cap);
        for step in 0..cap {
            let min_ord = if step == 0 { 5 } else { 3 };
            let Some((tok, order)) = self.lookup_one(&window, min_ord) else {
                break;
            };
            if step == 0 {
                match_len = order as u32;
            }
            out.push(tok);
            window.push(tok);
            if window.len() > 8 {
                window.remove(0);
            }
        }
        if out.len() >= 2 {
            PldProposal { tokens: out, match_len }
        } else {
            PldProposal::default()
        }
    }

    /// Read-only post-DSpark tail chaining bounded by `sam_chain_budget` (`active_reqs <= 2`, `p_cold <= 0.25`).
    pub fn extend_post_dspark(
        &self,
        active_reqs: u32,
        committed_tail: &[u32],
        dspark_tokens: &[u32],
        max_total_k: u32,
        p_cold_q16: u32,
    ) -> Vec<u32> {
        let budget = sam_chain_budget(
            active_reqs,
            dspark_tokens.len() as u32,
            SAM_CHAIN_MAX,
            max_total_k,
            p_cold_q16,
        ) as usize;
        if budget == 0 {
            return Vec::new();
        }
        let mut window: Vec<u32> = committed_tail[committed_tail.len().saturating_sub(8)..].to_vec();
        window.extend_from_slice(dspark_tokens);
        if window.len() > 8 {
            let drop_n = window.len() - 8;
            window.drain(0..drop_n);
        }
        let mut out = Vec::with_capacity(budget);
        for _ in 0..budget {
            let Some((tok, _)) = self.lookup_one(&window, 3) else {
                break;
            };
            out.push(tok);
            window.push(tok);
            if window.len() > 8 {
                window.remove(0);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{StopReason, verify_speculative_greedy};

    #[test]
    fn suffix_automaton_matches_longest_recent_and_tip_repetition() {
        let mut sam = SuffixAutomaton::new();
        // Prompt with two occurrences of `[10, 20, 30, 40]` with different continuations.
        sam.append_slice(&[1, 10, 20, 30, 40, 100, 101, 102, 2, 10, 20, 30, 40, 200, 201, 202, 203]);
        // Query ending in `[10, 20, 30, 40]` picks the most recent continuation `[200, 201, 202, 203]`.
        let (mlen, ext) = sam.extend_chain(&[99, 10, 20, 30, 40], 3, 4);
        assert_eq!(mlen, 4);
        assert_eq!(ext, vec![200, 201, 202, 203]);

        // Now append `[10, 20, 30, 40]` to the tip of history: `propose_standalone` must use
        // `prev_pos` to predict `[200, 201, 202, 203]` even though `last_pos` is at the tip!
        sam.append_slice(&[10, 20, 30, 40]);
        let (tip_len, tip_ext) = sam.propose_standalone(4, 4);
        assert_eq!(tip_len, 4);
        assert_eq!(tip_ext, vec![200, 201, 202, 203]);
    }

    #[test]
    fn post_dspark_sam_chaining_is_readonly_and_respects_gates() {
        let mut drafter = SamChainDrafter::new();
        // Committed history has `fn foo(x: &mut Self) -> Result<u32>`.
        drafter.append_slice(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 99, 98, 97]);
        let before_len = drafter.history_len();
        // DSpark drafts `[12, 13, 14]` (matches 3-token suffix in committed history).
        let chain = drafter.extend_post_dspark(1, &[12, 13, 14], 8, 1_000);
        assert_eq!(chain, vec![15, 16, 17, 18]); // capped at SAM_CHAIN_MAX = 4
        // Read-only invariant: automaton history must be untouched!
        assert_eq!(drafter.history_len(), before_len);

        // Concurrency gate: active_reqs = 3 (> SAM_CHAIN_MAX_B = 2) -> empty!
        assert!(drafter.extend_post_dspark(3, &[12, 13, 14], 8, 1_000).is_empty());
        // Cold-miss gate: p_cold > 0.25 -> empty!
        assert!(drafter.extend_post_dspark(1, &[12, 13, 14], 8, SAM_CHAIN_MAX_P_COLD_Q16 + 1).is_empty());
        // Total K room cap: max_total_k = 5 with k_neural = 3 -> at most 2 chained tokens!
        assert_eq!(drafter.extend_post_dspark(1, &[12, 13, 14], 5, 1_000), vec![15, 16]);
    }

    #[test]
    fn skeleton_sam_renames_variables_and_stops_on_unmapped() {
        let mut sk = SkeletonSam::new();
        // Pattern with unique 5-token Baker signature [0, 0, 0, 2, 4]:
        // `a, b, c, b, a` followed by `c, b, a, 999` (where 999 is unseen in the window).
        sk.append_slice(&[100, 200, 300, 200, 100, 300, 200, 100, 999]);
        // Query with renamed variables: `100->10, 200->20, 300->30`.
        let ext = sk.extend_chain(&[10, 20, 30, 20, 10], 5);
        // Must emit mapped `[30, 20, 10]` and STOP immediately before unmapped `999`!
        assert_eq!(ext, vec![30, 20, 10]);
    }

    #[test]
    fn exact_only_omits_renamed_copies_without_mutating_either_index() {
        let mut drafter = SamChainDrafter::new();
        let hist = [100, 200, 300, 200, 100, 300, 200, 100, 999];
        drafter.append_slice(&hist);
        let renamed = [10, 20, 30, 20, 10];
        let exact = &hist[..5];
        for (query, expected, literal) in [
            (&renamed[..], vec![30, 20, 10], false),
            (exact, vec![300, 200, 100], true),
        ] {
            let chain = drafter.extend_post_dspark(1, query, 8, 0);
            assert_eq!(chain, expected);
            let filtered = drafter.extend_post_dspark_with_fallback(1, query, 8, 0, false);
            assert_eq!(filtered, if literal { chain.clone() } else { vec![] });
            assert_eq!(drafter.extend_post_dspark(1, query, 8, 0), chain);
            drafter.append_slice(query);
            assert_eq!(drafter.propose_standalone(3), expected);
            assert_eq!(drafter.propose_standalone_with_fallback(3, false), filtered);
            assert_eq!(drafter.propose_standalone(3), expected);
            drafter.truncate_to(hist.len());
            assert_eq!(drafter.tail_slice(), hist);
        }
    }

    #[test]
    fn truncate_to_prevents_leaked_tokens() {
        let mut drafter = SamChainDrafter::new();
        drafter.append_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        drafter.append_slice(&[500, 501, 502, 503, 504, 505]);
        assert!(!drafter.extend_post_dspark(1, &[500, 501, 502], 8, 0).is_empty());
        drafter.truncate_to(8);
        assert_eq!(drafter.history_len(), 8);
        assert!(drafter.extend_post_dspark(1, &[500, 501, 502], 8, 0).is_empty());
    }

    #[test]
    fn differential_dspark_plus_sam_chain_matches_k0_greedy_bit_exact() {
        // Deterministic target model with periodic code-like structure so SAM chains frequently.
        let model = |hist: &[u32]| -> u32 {
            let last = *hist.last().unwrap_or(&7);
            if hist.len() % 17 < 12 {
                100 + ((last.wrapping_mul(3) + 1) % 16)
            } else {
                200 + ((last.wrapping_mul(7) + hist.len() as u32) % 23)
            }
        };

        let prompt = vec![101, 104, 113, 108, 109, 112, 105, 100, 101, 104, 113, 108];
        let total_steps = 80usize;

        // K=0 reference run.
        let mut ref_hist = prompt.clone();
        let mut ref_out = Vec::new();
        for _ in 0..total_steps {
            let t = model(&ref_hist);
            ref_hist.push(t);
            ref_out.push(t);
        }

        // Speculative DSpark + SAM chain run.
        let mut spec_hist = prompt.clone();
        let mut spec_out = Vec::new();
        let mut sam = SamChainDrafter::new();
        sam.append_slice(&prompt);
        let mut total_chained = 0usize;

        while spec_out.len() < total_steps {
            let left = total_steps - spec_out.len();
            // Synthetic noisy DSpark draft (3 tokens: accurate on first 2, sometimes wrong on 3rd).
            let mut dspark = Vec::new();
            let mut tmp = spec_hist.clone();
            for j in 0..3.min(left.saturating_sub(1)) {
                let pred = if j < 2 { model(&tmp) } else { model(&tmp) ^ 1 };
                tmp.push(pred);
                dspark.push(pred);
            }
            let max_total_k = 7u32.min(left.saturating_sub(1) as u32);
            let chained = sam.extend_post_dspark(1, &dspark, max_total_k, 0);
            total_chained += chained.len();
            let mut combined = dspark;
            combined.extend_from_slice(&chained);

            // Target model verifies root + combined drafts in one pass.
            let mut winners = Vec::with_capacity(1 + combined.len());
            let mut v_hist = spec_hist.clone();
            winners.push(Some(model(&v_hist)));
            for &d in &combined {
                v_hist.push(d);
                winners.push(Some(model(&v_hist)));
            }

            let out = verify_speculative_greedy(&combined, &winners, combined.len() as u32, None, left).unwrap();
            assert_ne!(out.reason, Some(StopReason::Fault));
            spec_hist.extend_from_slice(&out.emitted);
            spec_out.extend_from_slice(&out.emitted);
            sam.append_slice(&out.emitted);
        }

        assert!(total_chained > 0, "expected SAM chaining to fire on structured token sequence");
        assert_eq!(spec_out, ref_out, "DSpark + SAM chain MUST match K=0 greedy 100% bit-exact");
    }

    #[test]
    fn corpus_sam_skips_gpu_draft_on_ge5_match_and_respects_turn_boundaries() {
        let mut corpus = CorpusSam::new();
        corpus.append_turn_committed(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]);
        corpus.append_turn_committed(&[200, 201, 202, 203, 204, 205]);

        // 4-token match (< 5) must NOT trigger GPU skip (fail-closed!).
        assert!(corpus.propose_skip(&[30, 40, 50, 60], 16).is_empty());
        // 5-token match triggers zero-GPU-cost skip and stops before turn boundary sentinel!
        assert_eq!(corpus.propose_skip(&[20, 30, 40, 50, 60], 16), vec![70, 80, 90, 100]);
        // Boundary sentinel never leaks into chained or skipped tokens.
        assert!(!corpus.propose_skip(&[10, 20, 30, 40, 50, 60], 16).contains(&u32::MAX));
        // Post-DSpark corpus extension fires on >= 4-token match up to 8 total drafts and stops before boundary.
        assert_eq!(
            corpus.extend_post_dspark(1, &[10, 20, 30], &[40, 50, 60], 8, 0),
            vec![70, 80, 90, 100]
        );
    }

    #[test]
    fn strict_cross_session_skips_use_the_initial_match_and_clipped_length() {
        let phrase: Vec<u32> = (10..21).collect();
        let mut corpus = CorpusSam::new();
        corpus.append_turn_committed(&phrase);
        corpus.append_turn_committed(&[71, 72, 73]);
        let mut mem = SpecMemory::new();
        mem.ingest_committed(&phrase);
        // Both would skip on the five-token suffix under the default policy.
        for p in [
            corpus.propose_skip_with_match(&phrase[..5], 5),
            mem.propose_skip_with_match(&phrase[..5], 5),
        ] {
            assert_eq!(p.tokens, phrase[5..10]);
            assert!(p.into_strict_copy(5).is_empty());
        }
        // A seven-token match with only four tokens before the sentinel is partial.
        assert!(corpus.propose_skip_with_match(&phrase[..7], 5).into_strict_copy(5).is_empty());
        for p in [
            corpus.propose_skip_with_match(&phrase[..8], 5),
            mem.propose_skip_with_match(&phrase[..8], 5),
        ] {
            assert_eq!(p.into_strict_copy(5), phrase[8..]);
        }
    }

    #[test]
    fn early_stop_draft_depth_shrinks_prose_and_preserves_code() {
        // Prose-like acceptance (0.58 = 38_011 Q16) with TP2 tau = 0.25 (16_384):
        // 0.58^2 = 0.34 >= 0.25, 0.58^3 = 0.20 < 0.25 -> last_live = 2 -> +1 headroom = 3!
        assert_eq!(early_stop_draft_depth(38_011, 16_384, 2, 5), 3);
        // Code-like acceptance (0.72 = 47_186 Q16): 0.72^4 = 0.27 >= 0.25 -> last_live = 4 -> +1 = 5!
        assert_eq!(early_stop_draft_depth(47_186, 16_384, 2, 5), 5);
        // High acceptance (0.90 = 58_982 Q16): stays at max_k = 7!
        assert_eq!(early_stop_draft_depth(58_982, 16_384, 2, 7), 7);
        // Very low acceptance (0.10): never drops below min_k = 2!
        assert_eq!(early_stop_draft_depth(6_554, 16_384, 2, 5), 2);
        // tau == 0 disables early stop.
        assert_eq!(early_stop_draft_depth(6_554, 0, 2, 5), 5);
    }

    #[test]
    fn spec_memory_2way_ngram_table_skips_and_chains_deterministically() {
        let mut mem = SpecMemory::new();
        assert!(mem.memory_bytes() < 2 * 1024 * 1024, "SpecMemory must stay < 2 MiB host RAM");
        let phrase = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        mem.ingest_committed(&phrase);
        assert_eq!(mem.propose_skip(&[10, 20, 30, 40, 50], 8), vec![60, 70, 80, 90, 100]);
        assert!(mem.propose_skip(&[999, 998, 997, 996, 995], 8).is_empty());
        assert_eq!(
            mem.extend_post_dspark(1, &[10, 20, 30], &[40, 50], 8, 0),
            vec![60, 70, 80, 90]
        );
        assert!(mem.extend_post_dspark(3, &[10, 20, 30], &[40, 50], 8, 0).is_empty());
    }
}
