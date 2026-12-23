//! Two corrections to what the drafter says. Its logits get scales that depend on the depth and on how unsure it is,
//! by the entropy of its distribution. And a token that followed the same few tokens earlier in the text (a suffix
//! table on the host finds it) takes the place of the drafter's with a probability that depends on both.
//!
//! The paths and lines are those of include/ds41_dspark_int8_head.cuh of ds41-fast, at the commit in upstreams.json.

use crate::learned::{finite, finite64};
use crate::noise::*;
use cuda_core::DeviceCopy;
use cuda_device::atomic::SystemAtomicU32;
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
};
use ds41_common::put;

/// `ShardEntropyStats` (include/ds41_propcal.hpp:279): the greatest of the scaled logits x of a rank, and the sums of
/// exp(x - most) and of (x - most) * exp(x - most).
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Spread {
    pub most: f64,
    pub sum: f64,
    pub moment: f64,
}

/// `DevicePropCalTable5x4` (include/ds41_propcal.hpp:190): the scales of the base's and of the Markov head's logits for
/// five depths and four ranges of the entropy.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Scales {
    pub base: [[f32; 4]; 5],
    pub markov: [[f32; 4]; 5],
}

/// `SuffixHashEntry` (include/ds41_propcal.hpp:938): a hash of some tokens (0 for none), and which one followed them.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Followed {
    pub hash: u64,
    pub token: i32,
    pub sure: f32,
}

/// `DeviceSlotSuffixTable` (include/ds41_propcal.hpp:946), a slot's suffix table.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Suffixes {
    pub active: u32,
    pub longest: u32,
    pub last: [i32; LAST],
    pub known: i32,
    pub most: f32,
    pub least: f32,
    pub pad: i32,
    pub chain_after: [i32; 8],
    pub chain_token: [i32; 8],
    pub chain_sure: [f32; 8],
    pub chain_order: [i32; 8],
    pub table: [Followed; 128],
}

/// `DsparkP19cGatherPkt` (include/ds41_propcal.hpp:1161): what a rank knows of a draft's step.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Part {
    pub score: f64,
    pub most: f64,
    pub sum: f64,
    pub logit: f64,
    pub token: i32,
    pub found: i32,
    pub suffix: i32,
    pub order: i32,
    pub suffix_sure: f32,
    pub sure: f32,
}

/// `DsparkP19cStepOut` (include/ds41_propcal.hpp:1142): how a draft's token was chosen.
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub struct Mixed {
    pub alpha: f64,
    pub chance: f64,
    pub token: i32,
    pub neural: i32,
    pub suffix: i32,
    pub order: i32,
    pub kind: u8,
    pub range: u8,
    pub pad: [u8; 2],
    pub sure: f32,
}

/// How many of the last tokens the suffix table goes by at most, and at least.
pub const LAST: usize = 5;
const FEWEST: usize = 3;

/// Whether a draft's tokens are drawn by chance. If so, its logits count 1 / (temperature * noise) times.
#[inline(always)]
fn sampled(temperature: f32, noise: f64) -> bool {
    finite(temperature) && temperature > 0.0 && finite64(noise) && noise > 0.0
}

/// A product that stays an instruction of its own. In `a * b - c` nvcc keeps the two steps apart, and Rust's compiler
/// makes one of them, which rounds differently.
#[inline(always)]
fn times(a: f64, b: f64) -> f64 {
    let product: f64;
    unsafe {
        ptx_asm!("mul.f64 %0, %1, %2;", out("=d") product, in("d") a, in("d") b, options(register_only));
    }
    product
}

/// `__float2bfloat16`: the nearest bf16, ties to even. A NaN becomes 0x7FFF, as the instruction has it, and not what
/// `convert::f32_to_bf16_rne` makes of it.
#[inline(always)]
fn to_bf16(value: f32) -> u16 {
    let twice: u32;
    unsafe {
        ptx_asm!("cvt.rn.bf16x2.f32 %0, %1, %1;", out("=r") twice, in("f") value, options(register_only));
    }
    twice as u16
}

/// `bv_clamp01` (include/ds41_block_verify.hpp:80).
#[inline(always)]
fn share(value: f64) -> f64 {
    if !finite64(value) || value < 0.0 {
        0.0
    } else if value > 1.0 {
        1.0
    } else {
        value
    }
}

/// `merge_entropy_pair` (include/ds41_propcal.hpp:297).
#[inline(always)]
fn join_spreads(a: Spread, b: Spread) -> Spread {
    if a.sum <= 0.0 {
        return b;
    }
    if b.sum <= 0.0 {
        return a;
    }
    let most = if a.most >= b.most { a.most } else { b.most };
    let (below_a, below_b) = (a.most - most, b.most - most);
    let by_a = if below_a > -745.0 { below_a.exp() } else { 0.0 };
    let by_b = if below_b > -745.0 { below_b.exp() } else { 0.0 };
    Spread {
        most,
        sum: a.sum.mul_add(by_a, by_b * b.sum),
        moment: a.sum.mul_add(below_a, a.moment).mul_add(by_a, by_b * below_b.mul_add(b.sum, b.moment)),
    }
}

/// `merge_logsumexp2` (include/ds41_block_verify.hpp:325), for a maximum and a sum each.
#[inline(always)]
fn join_sums(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let some_a = a.1 > 0.0 && a.0 > -1e290;
    let some_b = b.1 > 0.0 && b.0 > -1e290;
    if !some_a && !some_b {
        (-1e300, 0.0)
    } else if !some_a {
        b
    } else if !some_b {
        a
    } else if a.0 >= b.0 {
        (a.0, b.1.mul_add((b.0 - a.0).exp(), a.1))
    } else {
        (b.0, a.1.mul_add((a.0 - b.0).exp(), b.1))
    }
}

/// `suffix_splitmix64` (include/ds41_propcal.hpp:913).
#[inline(always)]
fn stir(x: u64) -> u64 {
    let x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ x >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ x >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ x >> 31
}

/// `lookup_causal_suffix` (include/ds41_propcal.hpp:1025): the token that followed the last tokens, how sure that is,
/// and how many tokens were the same. The longest match counts, of five to three. Else the host's guess for the depth.
#[inline(always)]
fn look_up(it: &Suffixes, last: &[i32], known: i32, depth: u32) -> (i32, f32, i32) {
    if it.active == 0 || known < FEWEST as i32 {
        return (-1, 0.0, 0);
    }
    let known = known as usize;
    let mut order = if (it.longest as i32) < LAST as i32 { it.longest as i32 } else { LAST as i32 };
    while order >= FEWEST as i32 {
        if known >= order as usize {
            let mut hash = stir((order as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let mut at = known - order as usize;
            while at < known {
                let more = (last[at] as u32 as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
                hash = stir(hash ^ more.wrapping_add(hash << 6).wrapping_add(hash >> 2));
                at += 1;
            }
            if hash == 0 {
                hash = 1;
            }
            let mut probe = 0;
            while probe < 8 {
                let one = &it.table[(hash as usize + probe) & 127];
                if one.hash == 0 {
                    break;
                }
                if one.hash == hash && one.token >= 0 && one.sure > 0.0 {
                    return (one.token, one.sure, order);
                }
                probe += 1;
            }
        }
        order -= 1;
    }
    let depth = depth as usize;
    if depth < 8
        && it.chain_token[depth] >= 0
        && it.chain_sure[depth] > 0.0
        && it.chain_after[depth] == last[known - 1]
    {
        return (it.chain_token[depth], it.chain_sure[depth], it.chain_order[depth]);
    }
    (-1, 0.0, 0)
}

/// The greatest finite logit of a row, or minus infinity. Leaves the warps' greatest ones in `$shared`.
macro_rules! greatest {
    (
        $logits:ident, $start:expr, $vocabulary:expr, $lane:ident, $shared:ident,
        |$at:ident, $logit:ident| $also:expr
    ) => {{
        let mut most = f32::NEG_INFINITY;
        let mut $at = $lane;
        while $at < $vocabulary {
            let $logit = $logits[$start + $at];
            $also;
            if finite($logit) && $logit > most {
                most = $logit;
            }
            $at += 256;
        }
        let mut off = 16;
        while off > 0 {
            most = most.max(warp::shuffle_down_f32(most, off));
            off >>= 1;
        }
        if $lane % 32 == 0 {
            unsafe { $shared[$lane / 32] = most };
        }
        thread::sync_threads();
        let mut most = f32::NEG_INFINITY;
        let mut part = 0;
        while part < 8 {
            most = most.max(unsafe { $shared[part] });
            part += 1;
        }
        most
    }};
}

/// Adds the lanes' values up, two by two as the C++ does, and leaves the warps' sums in `$shared`.
macro_rules! sum_of_warp {
    ($sum:ident, $lane:ident, $shared:ident) => {{
        let mut off = 16;
        while off > 0 {
            $sum += warp::shuffle_down_f64($sum, off);
            off >>= 1;
        }
        if $lane % 32 == 0 {
            unsafe { $shared[$lane / 32] = $sum };
        }
    }};
}

macro_rules! sum_of_block {
    ($shared:ident) => {
        unsafe {
            (($shared[0] + $shared[1]) + ($shared[2] + $shared[3]))
                + (($shared[4] + $shared[5]) + ($shared[6] + $shared[7]))
        }
    };
}

#[cuda_module]
mod kernels {
    use super::*;

    /// `dspark_p19c_base_entropy_kernel` (:5655): what the entropy of each row of this rank's logits is made of, for
    /// `depths` rows a draft. `kept` gets the logits in bf16, if it isn't empty.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (depths >= 1,))]
    pub fn measure_spread(
        logits: &[f32], temperatures: &[f32], mut spreads: DisjointSlice<Spread>, mut kept: DisjointSlice<u16>,
        noise: f64, drafts: u32, depths: u32, vocabulary: u32,
    ) {
        static mut MOST: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut MOMENTS: SharedArray<f64, 8> = SharedArray::UNINIT;
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if row >= (drafts * depths) as usize {
            return;
        }
        let draft = row / depths as usize;
        let temperature = if draft < temperatures.len() { temperatures[draft] } else { 1.0 };
        let by = if sampled(temperature, noise) { 1.0 / (temperature as f64 * noise) } else { 1.0 };
        let vocabulary = vocabulary as usize;
        let start = row * vocabulary;
        let keep = kept.len() > 0;
        let most = greatest!(logits, start, vocabulary, lane, MOST, |at, logit| if keep {
            put!(kept, start + at, to_bf16(logit));
        });
        let some = finite(most);
        let most = if some { most as f64 * by } else { -1e300 };
        let (mut sum, mut moment) = (0.0f64, 0.0f64);
        if some {
            let mut at = lane;
            while at < vocabulary {
                let logit = logits[start + at];
                if finite(logit) {
                    let below = times(logit as f64, by) - most;
                    if below > -745.0 {
                        let one = below.exp();
                        sum += one;
                        moment = below.mul_add(one, moment);
                    }
                }
                at += 256;
            }
        }
        sum_of_warp!(sum, lane, SUMS);
        sum_of_warp!(moment, lane, MOMENTS);
        thread::sync_threads();
        if lane == 0 {
            let (sum, moment) = (sum_of_block!(SUMS), sum_of_block!(MOMENTS));
            put!(spreads, row, Spread { most, sum, moment });
        }
    }

    /// `dspark_p19c_entropy_merge_and_scales_kernel` (:5752): joins the ranks' parts of each row's entropy, and looks
    /// up the scales for it. The results have the drafts of a depth side by side.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1), requires = (depths >= 1,))]
    pub fn choose_scales(
        spreads: &[Spread], tables: &[Scales], temperatures: &[f32], mut ranges: DisjointSlice<u8>,
        mut base: DisjointSlice<f32>, mut markov: DisjointSlice<f32>, drafts: u32, depths: u32, ranks: u32,
    ) {
        let _ = launch;
        let row = thread::blockIdx_x() as usize;
        let rows = (drafts * depths) as usize;
        if row >= rows {
            return;
        }
        let (draft, depth) = (row / depths as usize, row % depths as usize);
        let mut all = Spread { most: -1e300, sum: 0.0, moment: 0.0 };
        let mut rank = 0;
        while rank < ranks.clamp(1, 4) as usize {
            all = join_spreads(all, spreads[rank * rows + row]);
            rank += 1;
        }
        let mut entropy = 0.0;
        if finite64(all.sum) && all.sum > 0.0 {
            entropy = all.sum.ln() - all.moment / all.sum;
        }
        let range = if !finite64(entropy) || entropy < 0.5 {
            0
        } else if entropy < 1.5 {
            1
        } else if entropy < 3.0 {
            2
        } else {
            3
        };
        let temperature = if draft < temperatures.len() { temperatures[draft] } else { 0.0 };
        let (mut by_base, mut by_markov) = (1.0, 1.0);
        if finite(temperature) && temperature > 0.0 && draft < tables.len() {
            let table = &tables[draft];
            by_base = table.base[depth.min(4)][range];
            by_markov = table.markov[depth.min(4)][range];
        }
        let to = depth * drafts as usize + draft;
        if ranges.len() > 0 {
            put!(ranges, to, range as u8);
        }
        if base.len() > 0 {
            put!(base, to, by_base);
        }
        if markov.len() > 0 {
            put!(markov, to, by_markov);
        }
    }

    /// `dspark_p19c_scale_base_row_inplace_kernel` (:5790): multiplies the logits of depth `depth` with the
    /// draft's scale.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (256, 1, 1))]
    pub fn scale_rows(
        mut logits: DisjointSlice<f32>, scales: &[f32], drafts: u32, depths: u32, depth: u32, vocabulary: u32,
    ) {
        let _ = launch;
        let draft = thread::blockIdx_y() as usize;
        if draft >= drafts as usize || draft >= scales.len() || scales[draft] == 1.0 {
            return;
        }
        let scale = scales[draft];
        let start = (draft * depths as usize + depth as usize) * vocabulary as usize;
        let mut at = thread::blockIdx_x() as usize * 256 + thread::threadIdx_x() as usize;
        while at < vocabulary as usize {
            assert!(start + at < logits.len());
            unsafe { *logits.get_unchecked_mut(start + at) *= scale };
            at += thread::gridDim_x() as usize * 256;
        }
    }

    /// `dspark_p19c_init_ctx_kernel` (:5809): the last tokens of each draft's text, at most five, and how many they
    /// are. The C++ has one block with a thread for each draft. Here a block has 32 of them.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1))]
    pub fn start_suffix(
        tables: &[Suffixes], mut last: DisjointSlice<i32>, mut known: DisjointSlice<i32>, drafts: u32,
    ) {
        let _ = launch;
        let draft = thread::blockIdx_x() as usize * 32 + thread::threadIdx_x() as usize;
        if draft >= drafts as usize {
            return;
        }
        let table = &tables[draft];
        let n = table.known.clamp(0, LAST as i32);
        put!(known, draft, n);
        let mut at = 0;
        while at < LAST {
            put!(last, draft * LAST + at, if (at as i32) < n { table.last[at] } else { -1 });
            at += 1;
        }
    }

    /// `dspark_p19c_lookup_suffix_kernel` (:5830): looks up which token followed the last tokens of each draft.
    #[kernel(launch_context = launch)]
    #[launch_bounds(32)]
    #[launch_contract(domain = 1, coordinates = u32, block = (32, 1, 1))]
    pub fn look_up_suffix(
        tables: &[Suffixes], last: &[i32], known: &[i32], mut tokens: DisjointSlice<i32>,
        mut sure: DisjointSlice<f32>, mut orders: DisjointSlice<i32>, drafts: u32, depth: u32,
    ) {
        let _ = launch;
        let draft = thread::blockIdx_x() as usize * 32 + thread::threadIdx_x() as usize;
        if draft >= drafts as usize {
            return;
        }
        let found = look_up(&tables[draft], &last[draft * LAST..draft * LAST + LAST], known[draft], depth);
        put!(tokens, draft, found.0);
        put!(sure, draft, found.1);
        put!(orders, draft, found.2);
    }

    /// `dspark_p19c_pack_qmix_kernel` (:5857): the best of the `parts` blocks' tokens for each draft, and what this
    /// rank knows of the suffix token's probability: its logit, if it is one of this rank's, and the sum over the
    /// logits.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (parts <= 64,))]
    pub fn pack_parts(
        scores: &[f64], ids: &[i32], sure: &[f32], logits: &[f32], temperatures: &[f32], suffixes: &[i32],
        suffix_sure: &[f32], orders: &[i32], mut out: DisjointSlice<Part>, noise: f64, drafts: u32, depths: u32,
        depth: u32, vocabulary: u32, first_token: u32, parts: u32, first: u32,
    ) {
        static mut BEST: SharedArray<f64, 8> = SharedArray::UNINIT;
        static mut TOKENS: SharedArray<i32, 8> = SharedArray::UNINIT;
        static mut MOST: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SUMS: SharedArray<f64, 8> = SharedArray::UNINIT;
        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if draft >= drafts as usize {
            return;
        }
        let (mut best, mut chosen) = (-1e300f64, 1i32 << 30);
        if lane < parts as usize {
            best = scores[draft * parts as usize + lane];
            chosen = ids[draft * parts as usize + lane];
        }
        best_of_warp!(best, chosen);
        if lane % 32 == 0 {
            unsafe {
                BEST[lane / 32] = best;
                TOKENS[lane / 32] = chosen;
            }
        }
        let suffix = if draft < suffixes.len() { suffixes[draft] } else { -1 };
        let suffix_sure = if draft < suffix_sure.len() { suffix_sure[draft] } else { 0.0 };
        let order = if draft < orders.len() { orders[draft] } else { 0 };
        let temperature = if draft < temperatures.len() { temperatures[draft] } else { 0.0 };
        let needed = suffix >= 0 && suffix_sure > 0.0 && logits.len() > 0 && sampled(temperature, noise);
        let (mut most, mut sum, mut logit, mut found) = (-1e300f64, 0.0f64, f64::NEG_INFINITY, 0);
        if needed {
            let by = 1.0 / (temperature as f64 * noise);
            let vocabulary = vocabulary as usize;
            let start = (draft * depths as usize + depth as usize) * vocabulary;
            let greatest = greatest!(logits, start, vocabulary, lane, MOST, |at, _logit| ());
            if finite(greatest) {
                most = greatest as f64 * by;
                let mut at = lane;
                while at < vocabulary {
                    let logit = logits[start + at];
                    if finite(logit) {
                        let below = times(logit as f64, by) - most;
                        if below > -745.0 {
                            sum += below.exp();
                        }
                    }
                    at += 256;
                }
            }
            sum_of_warp!(sum, lane, SUMS);
            thread::sync_threads();
            if lane == 0 {
                sum = sum_of_block!(SUMS);
                let at = (suffix as u32).wrapping_sub(first_token) as usize;
                if at < vocabulary {
                    found = 1;
                    let one = logits[start + at];
                    logit = if finite(one) { one as f64 } else { f64::NEG_INFINITY };
                }
            }
        } else {
            thread::sync_threads();
        }
        if lane == 0 {
            let (other, token) = unsafe { (BEST[1], TOKENS[1]) };
            or_better!(best, chosen, other, token);
            let sure = if draft < sure.len() { sure[draft] } else { -1.0 };
            put!(out, first as usize + draft, Part {
                score: best, most, sum, logit, token: chosen, found, suffix, order, suffix_sure, sure,
            });
        }
    }

    /// `dspark_p19c_reduce_qmix_kernel` (:5997): the best token of all ranks for each draft, or else the suffix token,
    /// by chance. The chance makes the mixture closest to what the suffix table promises. The token goes on to the next
    /// step and to the draft's last tokens, and a single draft's to the host's mailbox too.
    #[kernel(launch_context = launch)]
    #[launch_bounds(1)]
    #[launch_contract(domain = 1, coordinates = u32, block = (1, 1, 1))]
    pub fn mix_suffix(
        gathered: &[Part], tables: &[Suffixes], seeds: &[u64], positions: &[u64], temperatures: &[f32], ranges: &[u8],
        mut out: DisjointSlice<u128>, mut mixed: DisjointSlice<Mixed>, mut previous: DisjointSlice<i32>,
        mut last: DisjointSlice<i32>, mut known: DisjointSlice<i32>, mut mail: DisjointSlice<i32>,
        published: &[SystemAtomicU32], noise: f64, drafts: u32, depth: u32, ranks: u32, rank: u32, first: u32,
    ) {
        let _ = launch;
        let draft = thread::blockIdx_x() as usize;
        let drafts = drafts as usize;
        if draft >= drafts {
            return;
        }
        let ranks = ranks.clamp(1, 4) as usize;
        let (mut best, mut neural) = (gathered[draft].score, gathered[draft].token);
        let mut other = 1;
        while other < ranks {
            let one = &gathered[other * drafts + draft];
            or_better!(best, neural, one.score, one.token);
            other += 1;
        }
        let mine = &gathered[if (rank as usize) < ranks { rank as usize } else { 0 } * drafts + draft];
        let temperature = if draft < temperatures.len() { temperatures[draft] } else { 0.0 };

        let (mut token, mut kind, mut alpha, mut chance) = (neural, 0u8, 0.0f64, 0.0f64);
        if sampled(temperature, noise) && mine.suffix >= 0 && mine.suffix_sure > 0.0 {
            let by = 1.0 / (temperature as f64 * noise);
            let part = |rank: usize| (gathered[rank * drafts + draft].most, gathered[rank * drafts + draft].sum);
            let all = if ranks == 4 {
                join_sums(join_sums(part(0), part(1)), join_sums(part(2), part(3)))
            } else {
                let mut all = (-1e300, 0.0);
                let mut rank = 0;
                while rank < ranks {
                    all = join_sums(all, part(rank));
                    rank += 1;
                }
                all
            };
            let mut log = -1e300;
            if all.1 > 0.0 && finite64(all.0) && finite64(all.1) {
                let whole = all.0 + all.1.ln();
                let mut logit = f64::NEG_INFINITY;
                let mut rank = 0;
                while rank < ranks {
                    if gathered[rank * drafts + draft].found != 0 {
                        logit = gathered[rank * drafts + draft].logit;
                        break;
                    }
                    rank += 1;
                }
                log = if finite64(logit) && finite64(whole) { times(logit, by) - whole } else { f64::NEG_INFINITY };
            }
            chance = if log > -745.0 { log.exp() } else { 0.0 };

            let (mut most, mut least) = (0.85, 0.02);
            if draft < tables.len() {
                (most, least) = (tables[draft].most as f64, tables[draft].least as f64);
            }
            let wanted = if finite64(chance) {
                let chance = share(chance);
                let rest = if 1.0 - chance > 1e-9 { 1.0 - chance } else { 1e-9 };
                let wanted = (share(mine.suffix_sure as f64) - chance) / rest;
                let wanted = if wanted < 0.0 { 0.0 } else { wanted };
                let most = share(most);
                if wanted > most { most } else { wanted }
            } else {
                0.0
            };
            if wanted >= least {
                let wanted = share(wanted);
                if wanted >= 1.0 {
                    (token, kind, alpha) = (mine.suffix, 2, 1.0);
                } else if wanted > 0.0 {
                    let seed = if draft < seeds.len() { seeds[draft] } else { 0 };
                    let position = if draft < positions.len() { positions[draft] } else { 0 };
                    let bits = random_bits!(seed, position.wrapping_add(depth as u64), depth, 0x534D_4D31);
                    if uniform!(bits) < wanted {
                        token = mine.suffix;
                    }
                    (kind, alpha) = (1, wanted);
                }
            }
        }

        if previous.len() > 0 {
            put!(previous, draft, token);
        }
        if known.len() > 0 {
            assert!(draft < known.len() && draft * LAST + LAST <= last.len());
            let n = unsafe { *known.get_unchecked_mut(draft) };
            if n < LAST as i32 {
                assert!(n >= 0);
                put!(last, draft * LAST + n as usize, token);
                put!(known, draft, n + 1);
            } else {
                let mut at = 0;
                while at < LAST - 1 {
                    let next = unsafe { *last.get_unchecked_mut(draft * LAST + at + 1) };
                    put!(last, draft * LAST + at, next);
                    at += 1;
                }
                put!(last, draft * LAST + LAST - 1, token);
            }
        }
        let to = first as usize + draft;
        if out.len() > 0 {
            put!(out, to, best.to_bits() as u128 | (token as u32 as u128) << 64 | (mine.sure.to_bits() as u128) << 96);
        }
        if mixed.len() > 0 {
            let (suffix, order) = if kind != 0 { (mine.suffix, mine.order) } else { (-1, 0) };
            let range = if draft < ranges.len() { ranges[draft] } else { 0 };
            put!(mixed, to, Mixed {
                alpha, chance, token, neural, suffix, order, kind, range, pad: [0; 2], sure: mine.sure,
            });
        }
        if drafts == 1 && published.len() > 0 {
            crate::mail!(put, mail, published, depth as usize, token);
        }
    }
}
