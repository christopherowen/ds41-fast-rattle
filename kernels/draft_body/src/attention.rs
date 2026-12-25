//! The drafter's attention, and the rotations next to it. The paths and lines are those of ds41-fast.

use crate::parts::{e4m3x2, product, scale_for, sin_cos};
use cuda_device::{
    DisjointSlice, convert, cuda_module, float, kernel, launch_bounds, launch_contract, thread, warp,
};
use ds41_common::{Grid, Quad, inverse, put};

/// The size of a head, and of a key.
const HEAD: usize = 512;
/// Positions in a slot's window.
const WINDOW: usize = 128;
const LOG2_E: f32 = core::f32::consts::LOG2_E;

/// Two bf16 values.
#[inline(always)]
fn bf16x2(low: f32, high: f32) -> u32 {
    convert::f32_to_bf16_rne(low) as u32 | (convert::f32_to_bf16_rne(high) as u32) << 16
}

/// Rotates a pair by the angle of its position.
#[inline(always)]
fn rotate(pair: u32, sine: f32, cosine: f32) -> u32 {
    let (x, y) = convert::cvt_f32x2_bf16x2(pair);
    bf16x2(cosine.mul_add(x, -(sine * y)), cosine.mul_add(y, sine * x))
}

/// The sixteen numbers that a lane has of a query or a key: 16 bytes of each half.
#[inline(always)]
fn sixteen(low: u128, high: u128) -> [f32; 16] {
    let two = |word: u128, at: u32| convert::cvt_f32x2_bf16x2((word >> at) as u32);
    let ((a, b), (c, d), (e, f), (g, h)) = (two(low, 0), two(low, 32), two(low, 64), two(low, 96));
    let ((i, j), (k, l), (m, n), (o, p)) = (two(high, 0), two(high, 32), two(high, 64), two(high, 96));
    [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p]
}

/// Runs a line for each of the sixteen.
macro_rules! each {
    ($i:ident, $body:expr) => {
        each!(@ $i, $body, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
    };
    (@ $i:ident, $body:expr, $($at:literal)+) => { $({ let $i: usize = $at; $body; })+ };
}

/// The logit of a key, in base two. It is for `ptxas` to fuse the product with the difference that follows.
#[inline(always)]
fn logit(query: &[f32; 16], key: &[f32; 16], by: f32) -> f32 {
    let mut sum = 0.0f32;
    each!(i, sum = query[i].mul_add(key[i], sum));
    sum += warp::shuffle_xor_f32(sum, 16);
    sum += warp::shuffle_xor_f32(sum, 8);
    sum += warp::shuffle_xor_f32(sum, 4);
    sum += warp::shuffle_xor_f32(sum, 2);
    sum += warp::shuffle_xor_f32(sum, 1);
    product(sum, by)
}

/// A softmax over keys that come one after another. All weights are relative to the largest logit so far.
struct Attending {
    most: f32,
    total: f32,
    out: [f32; 16],
}

impl Attending {
    /// Takes one more key.
    #[inline(always)]
    fn one(&mut self, query: &[f32; 16], key: [f32; 16], by: f32) {
        let logit = logit(query, &key, by);
        let most = self.most.max(logit);
        let old = float::ex2_approx_f32(self.most - most);
        let new = float::ex2_approx_f32(logit - most);
        self.total = self.total.mul_add(old, new);
        each!(i, self.out[i] = self.out[i].mul_add(old, new * key[i]));
        self.most = most;
    }

    /// Takes four more keys.
    #[inline(always)]
    fn four(&mut self, query: &[f32; 16], a: [f32; 16], b: [f32; 16], c: [f32; 16], d: [f32; 16], by: f32) {
        let (p, q, r, s) = (logit(query, &a, by), logit(query, &b, by), logit(query, &c, by), logit(query, &d, by));
        let most = self.most.max(p.max(q).max(r.max(s)));
        let (p, q) = (float::ex2_approx_f32(p - most), float::ex2_approx_f32(q - most));
        let (r, s) = (float::ex2_approx_f32(r - most), float::ex2_approx_f32(s - most));
        let weights = (p + q) + (r + s);
        if most > self.most {
            let old = float::ex2_approx_f32(self.most - most);
            self.total = self.total.mul_add(old, weights);
            each!(i, {
                let new = p.mul_add(a[i], q.mul_add(b[i], r.mul_add(c[i], s * d[i])));
                self.out[i] = self.out[i].mul_add(old, new);
            });
            self.most = most;
        } else {
            self.total += weights;
            each!(i, {
                self.out[i] = p.mul_add(a[i], q.mul_add(b[i], r.mul_add(c[i], s.mul_add(d[i], self.out[i]))));
            });
        }
    }
}

/// `rt_dspark_bidir_attn_kernel` (src/runtime/18_dspark_kernels.cuh:510): each query attends to its slot's window
/// and to the keys of its draft, on both sides. The keys are the values too, and a learned logit for nothing
/// takes part. A warp has one query of one head, and a block has `$heads` of them. `spans` packs what a draft sees:
/// the low byte is the count of the window's rows, the next one is how many keys of the draft count, and bit 16 hides
/// the later keys from the first five queries.
macro_rules! attend {
    ($name:ident, $heads:literal) => {
        #[cuda_module]
        pub mod $name {
            use super::*;

            #[kernel(launch_context = launch)]
            #[launch_bounds(256)]
            #[launch_contract(domain = 2, coordinates = u32, block = (32, $heads, 1), requires = (
                firsts.len() == slots.len(), spans.len() == slots.len(), out.len() == queries.len(),
                draft_keys.len() == 64 * length * slots.len(), queries.len() == 64 * heads * rows * slots.len(),
                heads <= $heads * grid.x, rows * slots.len() <= grid.y,
            ))]
            pub fn $name(
                queries: &[u128], windows: &[u128], slots: &[i32], firsts: &[i32], spans: &[i32], draft_keys: &[u128],
                wide: &[f32], narrow: &[u16], mut out: DisjointSlice<Quad, Grid>, scale: f32, length: u32, heads: u32,
                first_head: u32, rows: u32,
            ) {
                let _ = launch;
                let row = thread::blockIdx_y();
                let head = thread::blockIdx_x() * $heads + thread::threadIdx_y();
                if rows == 0 || row as usize >= slots.len() * rows as usize || head >= heads {
                    return;
                }
                let lane = thread::threadIdx_x() as usize;
                let (draft, step) = ((row / rows) as usize, row % rows);
                let place = (row as usize * heads as usize + head as usize) * 64 + lane;
                let query = sixteen(queries[place], queries[place + 32]);
                let by = scale * LOG2_E;
                let nothing = dense!(wide, narrow, (first_head + head) as usize);
                let mut it = Attending { most: product(nothing, LOG2_E), total: 1.0, out: [0.0; 16] };

                let span = spans[draft] as u32;
                let count = span & 255;
                let extent = span >> 8 & 255;
                let extent = if extent > 0 && extent < length { extent } else { length };
                let seen = if span & 0x1_0000 != 0 && step < 5 && extent > 5 { 5 } else { extent };
                let window = slots[draft] as usize * (WINDOW * 64);
                let first = firsts[draft] as u32;
                let key = |at: u32| {
                    let at = window + (first.wrapping_add(at) & (WINDOW as u32 - 1)) as usize * 64 + lane;
                    sixteen(windows[at], windows[at + 32])
                };
                let mut at = 0u32;
                while at + 3 < count {
                    it.four(&query, key(at), key(at + 1), key(at + 2), key(at + 3), by);
                    at += 4;
                }
                while at < count {
                    it.one(&query, key(at), by);
                    at += 1;
                }
                let mut at = 0u32;
                while at < seen {
                    let place = (draft * length as usize + at as usize) * 64 + lane;
                    it.one(&query, sixteen(draft_keys[place], draft_keys[place + 32]), by);
                    at += 1;
                }

                let by = 1.0 / it.total;
                let pair = |i: usize| bf16x2(it.out[i] * by, it.out[i + 1] * by);
                put!(out, place, Quad(pair(0), pair(2), pair(4), pair(6)));
                put!(out, place + 32, Quad(pair(8), pair(10), pair(12), pair(14)));
            }
        }
    };
}
attend!(attend_draft_1, 1);
attend!(attend_draft_2, 2);
attend!(attend_draft_4, 4);

#[cuda_module]
pub mod kernels {
    use super::*;

    /// `dspark_dedup_scatter_rope_tail64_bf16_kernel` (include/ds41_dspark_body_opt.cuh:267): the queries of all rows
    /// of the drafts, from one row for each draft's first token and one for the noise that all other rows have. The
    /// last 64 numbers of a head are rotated by the row's position.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (64, 1, 1), requires = (
        turns.len() == 32, positions.len() == drafts * length, full.len() == 64 * heads * positions.len(),
        queries.len() == 64 * heads * (drafts + 1), heads <= grid.x, positions.len() <= grid.y,
    ))]
    pub fn spread_queries(
        queries: &[Quad], positions: &[i32], turns: &[f32], mut full: DisjointSlice<Quad, Grid>, drafts: u32,
        length: u32, heads: u32,
    ) {
        let _ = launch;
        let (head, row) = (thread::blockIdx_x() as usize, thread::blockIdx_y());
        if row as usize >= positions.len() || head >= heads as usize || length == 0 {
            return;
        }
        let from = if row % length == 0 { row / length } else { drafts } as usize;
        let row = row as usize;
        let at = thread::threadIdx_x() as usize;
        let position = positions[row] as f32;
        let mut value = queries[(from * heads as usize + head) * 64 + at];
        if at >= 56 {
            let first = (at - 56) * 4;
            let turn = |pair: u32, k: usize| {
                let (sine, cosine) = sin_cos(position * turns[first + k]);
                rotate(pair, sine, cosine)
            };
            value = Quad(turn(value.0, 0), turn(value.1, 1), turn(value.2, 2), turn(value.3, 3));
        }
        put!(full, (row * heads as usize + head) * 64 + at, value);
    }

    /// `dspark_inv_rope_tail64_quant_fp8_kernel` (include/ds41_dspark_body_opt.cuh:565): takes the rotation back from
    /// the last 64 numbers of a head's result, and rounds all to e4m3 with a scale for each 32.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 2, coordinates = u32, block = (128, 1, 1), requires = (
        turns.len() == 32, results.len() == 128 * heads * positions.len(), codes.len() == results.len(),
        scales.len() == 16 * heads * positions.len(), heads <= grid.x, positions.len() <= grid.y,
    ))]
    pub fn turn_back_and_quantize(
        results: &[u64], positions: &[i32], turns: &[f32], mut codes: DisjointSlice<u32, Grid>,
        mut scales: DisjointSlice<u8, Grid>, heads: u32,
    ) {
        let _ = launch;
        let (head, row) = (thread::blockIdx_x() as usize, thread::blockIdx_y() as usize);
        if row >= positions.len() || head >= heads as usize {
            return;
        }
        let thread = thread::threadIdx_x() as usize;
        let place = row * heads as usize + head;
        let pairs = results[place * (HEAD / 4) + thread];
        let (mut low, mut high) = (pairs as u32, (pairs >> 32) as u32);
        if thread >= 112 {
            let first = (thread - 112) * 2;
            let position = positions[row] as f32;
            let (sine, cosine) = sin_cos(position * turns[first]);
            low = rotate(low, -sine, cosine);
            let (sine, cosine) = sin_cos(position * turns[first + 1]);
            high = rotate(high, -sine, cosine);
        }
        let ((a, b), (c, d)) = (convert::cvt_f32x2_bf16x2(low), convert::cvt_f32x2_bf16x2(high));
        let mut most = a.abs().max(b.abs()).max(c.abs().max(d.abs()));
        most = most.max(warp::shuffle_xor_f32(most, 4));
        most = most.max(warp::shuffle_xor_f32(most, 2));
        most = most.max(warp::shuffle_xor_f32(most, 1));
        let scale = scale_for(most);
        let by = inverse(scale);
        put!(codes, place * (HEAD / 4) + thread, e4m3x2(a, b, by) | e4m3x2(c, d, by) << 16);
        if thread % 8 == 0 {
            put!(scales, place * 16 + thread / 8, scale as u8);
        }
    }
}
