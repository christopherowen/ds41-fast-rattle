//! The heads of the drafter.
//!
//! `tests/ptx/draft_head.py` compares them with those of ds41-fast.

pub mod adapter;
pub mod calibrate;
pub mod candidates;
pub mod choose;
pub mod dense;
pub mod gather_once;
pub mod heads;
pub mod hint;
pub mod learned;
pub mod markov;
pub mod network;
pub mod noise;
pub mod reduce;
pub mod refiner;
pub mod ring;
pub mod shortlist;
pub mod svd;
pub mod values;
pub mod weights;

/// Four words as the sixteen bytes that a store takes at once.
#[inline(always)]
pub fn join(words: [u32; 4]) -> u128 {
    words[0] as u128 | (words[1] as u128) << 32 | (words[2] as u128) << 64 | (words[3] as u128) << 96
}

/// `publish_single` (include/ds41_dspark_int8_head.cuh:2633): puts the token of step `$step` into the host's mailbox,
/// with no second and no third one, and then tells how many steps are there. The mailbox has room for 512 tokens three
/// times. A fence and a release to the whole system come before that number, so the host that sees it sees the tokens.
macro_rules! mail {
    ($mail:ident, $published:ident, $step:expr, $token:expr) => {{
        let step: usize = $step;
        if step < 512 && 1024 + step < $mail.len() {
            ds41_common::put!($mail, step, $token);
            ds41_common::put!($mail, 512 + step, -1);
            ds41_common::put!($mail, 1024 + step, -1);
        }
        cuda_device::fence::threadfence_system();
        $published[0].store(step as u32 + 1, cuda_device::atomic::AtomicOrdering::Release);
    }};
}
pub(crate) use mail;

ds41_common::programs! {
    adapter = adapter::kernels,
    calibrate = calibrate::kernels,
    candidates = candidates::kernels,
    choose = choose::kernels,
    dense8 = dense::dense8,
    dense16 = dense::dense16,
    dense32 = dense::dense32,
    dense64 = dense::dense64,
    dense_sums8 = dense::dense_sums8,
    dense_sums16 = dense::dense_sums16,
    dense_sums32 = dense::dense_sums32,
    dense_sums64 = dense::dense_sums64,
    narrow_sums8 = dense::narrow_sums8,
    narrow_sums16 = dense::narrow_sums16,
    narrow_sums32 = dense::narrow_sums32,
    narrow_sums64 = dense::narrow_sums64,
    turned8 = dense::turned8,
    turned16 = dense::turned16,
    turned32 = dense::turned32,
    grouped8 = dense::grouped8,
    grouped16 = dense::grouped16,
    grouped32 = dense::grouped32,
    shared_rows8 = dense::shared_rows8,
    shared_rows16 = dense::shared_rows16,
    shared_rows32 = dense::shared_rows32,
    gated8 = dense::gated8,
    gated16 = dense::gated16,
    gated32 = dense::gated32,
    gather_once = gather_once::kernels,
    build_int4 = heads::build_int4,
    build_int4_split = heads::build_int4_split,
    draft_rows1 = heads::draft_rows1,
    draft_rows2 = heads::draft_rows2,
    draft_rows3 = heads::draft_rows3,
    draft_rows4 = heads::draft_rows4,
    draft_rows5 = heads::draft_rows5,
    draft_rows6 = heads::draft_rows6,
    draft_rows7 = heads::draft_rows7,
    draft_rows8 = heads::draft_rows8,
    packed_rows1 = heads::packed_rows1,
    packed_rows2 = heads::packed_rows2,
    packed_rows3 = heads::packed_rows3,
    packed_rows4 = heads::packed_rows4,
    packed_rows5 = heads::packed_rows5,
    packed_rows6 = heads::packed_rows6,
    packed_rows7 = heads::packed_rows7,
    packed_rows8 = heads::packed_rows8,
    int8_rows1 = heads::int8_rows1,
    int8_rows4 = heads::int8_rows4,
    int8_rows5 = heads::int8_rows5,
    int8_rows6 = heads::int8_rows6,
    int8_rows7 = heads::int8_rows7,
    int8_rows8 = heads::int8_rows8,
    heads = heads::kernels,
    int8_tiles16 = heads::int8_tiles16,
    int8_tiles32 = heads::int8_tiles32,
    int8_tiles48 = heads::int8_tiles48,
    int8_tiles64 = heads::int8_tiles64,
    int8_tiles80 = heads::int8_tiles80,
    int8_tiles96 = heads::int8_tiles96,
    int8_tiles112 = heads::int8_tiles112,
    int8_tiles128 = heads::int8_tiles128,
    int4_tiles16 = heads::int4_tiles16,
    int4_tiles32 = heads::int4_tiles32,
    int4_tiles48 = heads::int4_tiles48,
    int4_tiles64 = heads::int4_tiles64,
    int4_tiles80 = heads::int4_tiles80,
    int4_tiles96 = heads::int4_tiles96,
    int4_tiles112 = heads::int4_tiles112,
    int4_tiles128 = heads::int4_tiles128,
    learned = learned::kernels,
    rank16 = learned::rank16,
    rank32 = learned::rank32,
    best1 = markov::best1,
    best1_int8 = markov::best1_int8,
    best1_wide = markov::best1_wide,
    best1_wide_int8 = markov::best1_wide_int8,
    best4 = markov::best4,
    best4_int8 = markov::best4_int8,
    best4_wide = markov::best4_wide,
    best4_wide_int8 = markov::best4_wide_int8,
    best8 = markov::best8,
    best8_int8 = markov::best8_int8,
    best8_wide = markov::best8_wide,
    best8_wide_int8 = markov::best8_wide_int8,
    best16 = markov::best16,
    best16_int8 = markov::best16_int8,
    many1 = markov::many1,
    many1_int8 = markov::many1_int8,
    many1_wide = markov::many1_wide,
    many1_wide_int8 = markov::many1_wide_int8,
    many4 = markov::many4,
    many4_int8 = markov::many4_int8,
    many4_wide = markov::many4_wide,
    many4_wide_int8 = markov::many4_wide_int8,
    many8 = markov::many8,
    many8_int8 = markov::many8_int8,
    many16 = markov::many16,
    many16_int8 = markov::many16_int8,
    few4_wide = markov::few4_wide,
    few4_wide_int8 = markov::few4_wide_int8,
    few8 = markov::few8,
    few8_int8 = markov::few8_int8,
    few8_wide = markov::few8_wide,
    few8_wide_int8 = markov::few8_wide_int8,
    few16 = markov::few16,
    few16_int8 = markov::few16_int8,
    reduce = reduce::kernels,
    shorten_rows = refiner::from_rows,
    shorten_rows_f32 = refiner::from_rows_f32,
    project1 = refiner::one,
    project1_bf16 = refiner::one_bf16,
    project4 = refiner::four_rows,
    project5 = refiner::five_rows,
    project8 = refiner::eight_rows,
    project4_bf16 = refiner::four_rows_bf16,
    project5_bf16 = refiner::five_rows_bf16,
    project8_bf16 = refiner::eight_rows_bf16,
    step1 = refiner::step1,
    step4 = refiner::step4,
    step8 = refiner::step8,
    step1_bf16 = refiner::step1_bf16,
    step4_bf16 = refiner::step4_bf16,
    step8_bf16 = refiner::step8_bf16,
    shortlist = shortlist::kernels,
    factor1 = svd::factor1,
    factor4 = svd::factor4,
    factor5 = svd::factor5,
    factor7 = svd::factor7,
    factor8 = svd::factor8,
    screen1 = svd::screen1,
    screen4 = svd::screen4,
    screen5 = svd::screen5,
    screen7 = svd::screen7,
    screen8 = svd::screen8,
    factor_tiles16 = svd::factor_tiles16,
    factor_tiles32 = svd::factor_tiles32,
    factor_tiles64 = svd::factor_tiles64,
    screen_tiles16 = svd::screen_tiles16,
    screen_tiles32 = svd::screen_tiles32,
    screen_tiles48 = svd::screen_tiles48,
    screen_tiles64 = svd::screen_tiles64,
    screen_tiles80 = svd::screen_tiles80,
    screen_tiles96 = svd::screen_tiles96,
    screen_tiles128 = svd::screen_tiles128,
    best_of_share2 = svd::best_of_share2,
    best_of_share4 = svd::best_of_share4,
    best_of_share8 = svd::best_of_share8,
    best_of_share16 = svd::best_of_share16,
    rescore_int8 = svd::rescore_int8,
    rescore_int8_once = svd::rescore_int8_once,
    rescore_split = svd::rescore_split,
    rescore_split_once = svd::rescore_split_once,
    rescore_bf16 = svd::rescore_bf16,
    rescore_bf16_once = svd::rescore_bf16_once,
    svd = svd::kernels,
    weights = weights::kernels,
}
