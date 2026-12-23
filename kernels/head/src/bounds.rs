//! What the certified heads know of a token's score before they have its exact logit.
//!
//! A cheap head gives a logit that is off by at most the row's bound times the norm of X. With the noise's bounds
//! that gives an interval for the score, and only a token whose upper end reaches the best lower end needs its exact
//! logit. Every step rounds outward. The paths are those of ds41-fast.

use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU64};
use cuda_device::{float, ptx_asm, warp};
use ds41_common::HIDDEN;

/// The width of a row of X in the kernels whose rows have a fixed one.
pub const WIDTH: usize = HIDDEN;

/// The greatest noise of each 256th of the random numbers but the last 8: `kLinUb`.
const MOST: &[f32; 248] = &[
    -1.71290863, -1.57937717, -1.49211192, -1.42522657, -1.3700788, -1.32264686, -1.28071034, -1.24290502,
    -1.20832908, -1.1763531, -1.1465193, -1.11848342, -1.09197986, -1.06679893, -1.04277205, -1.01976144,
    -0.997653127, -0.97635144, -0.95577544, -0.935855746, -0.916532695, -0.897754371, -0.879475296, -0.861655533,
    -0.844259739, -0.827256262, -0.810617089, -0.794316828, -0.778332651, -0.762643933, -0.747231901, -0.732079387,
    -0.717170715, -0.702491641, -0.688028872, -0.673770308, -0.659704566, -0.645821333, -0.632110894, -0.618564188,
    -0.605172813, -0.591929018, -0.578825355, -0.565854907, -0.553011298, -0.540288329, -0.527680337, -0.515181899,
    -0.502787828, -0.490493387, -0.478293896, -0.466185004, -0.454162598, -0.442222714, -0.430361599, -0.418575704,
    -0.406861544, -0.395215929, -0.38363567, -0.372117788, -0.36065942, -0.349257797, -0.337910265, -0.326614261,
    -0.315367341, -0.304167151, -0.293011367, -0.281897783, -0.270824313, -0.259788841, -0.2487894, -0.237824023,
    -0.226890847, -0.21598804, -0.205113813, -0.194266438, -0.183444262, -0.172645599, -0.161868885, -0.151112542,
    -0.140375033, -0.129654884, -0.118950628, -0.108260825, -0.0975840837, -0.0869190097, -0.0762642622,
    -0.0656185076, -0.0549804345, -0.0443487614, -0.0337222107, -0.0230995398, -0.0124795064, -0.00186089217,
    0.00875750836, 0.0193768889, 0.029998431, 0.0406233035, 0.0512526706, 0.0618876815, 0.0725294799, 0.0831792057,
    0.0938379914, 0.104506955, 0.115187228, 0.125879928, 0.136586159, 0.147307038, 0.158043683, 0.16879721,
    0.179568708, 0.190359324, 0.201170161, 0.212002322, 0.222856954, 0.233735174, 0.2446381, 0.255566895, 0.266522676,
    0.27750662, 0.288519889, 0.299563617, 0.310638994, 0.321747243, 0.332889557, 0.344067097, 0.355281144,
    0.366532922, 0.377823681, 0.389154673, 0.400527239, 0.411942631, 0.42340219, 0.434907258, 0.446459204, 0.4580594,
    0.469709247, 0.481410205, 0.493163675, 0.504971206, 0.516834259, 0.528754413, 0.540733159, 0.552772164,
    0.56487298, 0.577037394, 0.589267015, 0.601563573, 0.613928854, 0.626364708, 0.638872921, 0.651455462,
    0.664114296, 0.676851332, 0.689668655, 0.702568352, 0.715552568, 0.728623569, 0.741783559, 0.755034864,
    0.768379927, 0.781821132, 0.795361042, 0.80900234, 0.822747588, 0.836599648, 0.850561321, 0.864635527,
    0.878825366, 0.893133879, 0.907564402, 0.922120154, 0.936804652, 0.951621532, 0.966574371, 0.981667042,
    0.996903539, 1.01228797, 1.02782452, 1.04351759, 1.05937195, 1.07539213, 1.09158337, 1.10795045, 1.12449908,
    1.14123476, 1.15816307, 1.17529047, 1.1926229, 1.21016729, 1.22793031, 1.24591935, 1.2641418, 1.28260577,
    1.30131948, 1.32029152, 1.33953106, 1.35904789, 1.37885177, 1.39895356, 1.41936445, 1.44009602, 1.4611609,
    1.4825722, 1.50434387, 1.52649057, 1.54902792, 1.57197249, 1.59534204, 1.61915517, 1.64343202, 1.6681937,
    1.69346321, 1.71926475, 1.74562466, 1.77257097, 1.80013371, 1.82834566, 1.85724187, 1.88686037, 1.91724241,
    1.9484328, 1.98048043, 2.0134387, 2.0473659, 2.08232617, 2.11839008, 2.15563607, 2.19415045, 2.23402977,
    2.2753818, 2.31832743, 2.36300302, 2.4095633, 2.45818424, 2.50906801, 2.56244755, 2.61859369, 2.67782378,
    2.74051309, 2.80710888, 2.87815213, 2.95430326, 3.0363822, 3.12542295, 3.22275543, 3.33013177, 3.44992352,
];

/// The least noise of each: `kLinLb`.
const LEAST: &[f32; 248] = &[
    -3.6037991, -1.71294868, -1.57941723, -1.49215198, -1.4252665, -1.37011886, -1.32268691, -1.28075027, -1.24294496,
    -1.20836902, -1.17639315, -1.14655924, -1.11852336, -1.0920198, -1.06683886, -1.04281199, -1.0198015,
    -0.997693121, -0.976391435, -0.955815434, -0.935895741, -0.91657269, -0.897794366, -0.87951529, -0.861695528,
    -0.844299734, -0.827296317, -0.810657084, -0.794356823, -0.778372645, -0.762683928, -0.747271895, -0.732119381,
    -0.71721077, -0.702531636, -0.688068926, -0.673810303, -0.659744561, -0.645861328, -0.632150888, -0.618604183,
    -0.605212867, -0.591969013, -0.578865349, -0.565894902, -0.553051293, -0.540328324, -0.527720332, -0.515221894,
    -0.502827883, -0.490533382, -0.47833389, -0.466224998, -0.454202592, -0.442262709, -0.430401593, -0.418615699,
    -0.406901568, -0.395255923, -0.383675665, -0.372157782, -0.360699415, -0.349297792, -0.337950259, -0.326654255,
    -0.315407336, -0.304207146, -0.293051362, -0.281937808, -0.270864308, -0.259828836, -0.248829395, -0.237864032,
    -0.226930842, -0.216028035, -0.205153808, -0.194306448, -0.183484256, -0.172685608, -0.16190888, -0.151152536,
    -0.140415043, -0.129694894, -0.11899063, -0.108300827, -0.0976240784, -0.0869590119, -0.0763042644, -0.0656585097,
    -0.0550204366, -0.0443887599, -0.0337622128, -0.0231395401, -0.0125195058, -0.00190089224, 0.00871750806,
    0.0193368886, 0.0299584307, 0.0405833051, 0.0512126721, 0.061847683, 0.0724894851, 0.0831392109, 0.0937979892,
    0.10446696, 0.115147226, 0.125839919, 0.13654615, 0.147267029, 0.158003688, 0.1687572, 0.179528713, 0.19031933,
    0.201130152, 0.211962327, 0.222816959, 0.233695164, 0.244598106, 0.2555269, 0.266482681, 0.277466625, 0.288479865,
    0.299523622, 0.310598999, 0.321707249, 0.332849532, 0.344027102, 0.35524115, 0.366492927, 0.377783686,
    0.389114678, 0.400487244, 0.411902636, 0.423362195, 0.434867263, 0.446419209, 0.458019406, 0.469669253,
    0.481370211, 0.49312368, 0.504931211, 0.516794264, 0.528714359, 0.540693164, 0.55273217, 0.564832985, 0.576997399,
    0.589226961, 0.601523578, 0.61388886, 0.626324713, 0.638832927, 0.651415467, 0.664074302, 0.676811337,
    0.689628661, 0.702528358, 0.715512574, 0.728583574, 0.741743565, 0.754994869, 0.768339872, 0.781781137,
    0.795321047, 0.808962345, 0.822707593, 0.836559653, 0.850521326, 0.864595532, 0.878785372, 0.893093884,
    0.907524347, 0.922080159, 0.936764657, 0.951581538, 0.966534376, 0.981627047, 0.996863544, 1.01224792, 1.02778447,
    1.04347765, 1.05933189, 1.07535219, 1.09154332, 1.10791051, 1.12445915, 1.1411947, 1.15812314, 1.17525041,
    1.19258296, 1.21012723, 1.22789025, 1.24587929, 1.26410186, 1.28256583, 1.30127943, 1.32025146, 1.33949113,
    1.35900784, 1.37881184, 1.39891362, 1.4193244, 1.44005597, 1.46112096, 1.48253226, 1.50430381, 1.52645051,
    1.54898787, 1.57193255, 1.5953021, 1.61911523, 1.64339197, 1.66815376, 1.69342315, 1.71922481, 1.74558473,
    1.77253091, 1.80009377, 1.8283056, 1.85720181, 1.88682032, 1.91720235, 1.94839287, 1.9804405, 2.01339865,
    2.04732585, 2.08228612, 2.11835003, 2.15559602, 2.19411039, 2.23398972, 2.27534175, 2.31828737, 2.36296296,
    2.40952325, 2.45814419, 2.50902796, 2.56240749, 2.61855388, 2.67778397, 2.74047303, 2.80706882, 2.87811208,
    2.95426321, 3.03634214, 3.1253829, 3.22271562, 3.33009171,
];

/// What to add to the exponent's part for the greatest noise of the last 8: `kTailUb`.
const TAIL_MOST: &[f32; 64] = &[
    0.000199999995, -0.0153041864, -0.0305716582, -0.0456095375, -0.0604246221, -0.0750234202, -0.0894121602,
    -0.103596792, -0.117583036, -0.131376356, -0.14498201, -0.158405036, -0.171650261, -0.184722334, -0.197625741,
    -0.210364774, -0.222943544, -0.235366076, -0.247636169, -0.259757519, -0.271733701, -0.283568174, -0.295264214,
    -0.306825042, -0.318253726, -0.329553276, -0.340726584, -0.351776421, -0.362705499, -0.373516411, -0.384211689,
    -0.394793808, -0.405265123, -0.415627897, -0.425884396, -0.436036766, -0.446087092, -0.456037432, -0.465889722,
    -0.4756459, -0.485307813, -0.494877279, -0.504356027, -0.513745725, -0.523048162, -0.532264769, -0.541397274,
    -0.550447106, -0.559415817, -0.568304718, -0.577115357, -0.585849047, -0.594507098, -0.603090823, -0.611601532,
    -0.620040417, -0.62840867, -0.636707485, -0.644937932, -0.653101265, -0.661198497, -0.66923064, -0.677198827,
    -0.685104012,
];

/// And for the least: `kTailLb`.
const TAIL_LEAST: &[f32; 64] = &[
    -0.0317045264, -0.0469719991, -0.0620098785, -0.0768249631, -0.0914237648, -0.105812497, -0.119997136,
    -0.133983374, -0.147776693, -0.161382347, -0.174805373, -0.188050598, -0.201122686, -0.214026079, -0.226765111,
    -0.239343897, -0.251766413, -0.264036506, -0.276157856, -0.288134068, -0.299968511, -0.311664551, -0.323225379,
    -0.334654063, -0.345953614, -0.357126921, -0.368176758, -0.379105836, -0.389916748, -0.400612026, -0.411194146,
    -0.42166546, -0.432028234, -0.442284733, -0.452437103, -0.462487429, -0.472437769, -0.482290059, -0.492046237,
    -0.50170815, -0.511277616, -0.520756364, -0.530146122, -0.5394485, -0.548665166, -0.557797611, -0.566847444,
    -0.575816154, -0.584705055, -0.593515694, -0.602249384, -0.610907435, -0.61949122, -0.628001869, -0.636440754,
    -0.644809008, -0.653107822, -0.661338329, -0.669501603, -0.677598834, -0.685630977, -0.693599164, -0.70150435,
    -0.709347546,
];

/// Starts a kernel. A `chained` one may start while the kernel before it still runs, so it waits for that one before it
/// touches anything that it writes.
macro_rules! begin {
    (chained) => {
        unsafe { cuda_device::grid::dependency::wait() }
    };
    (alone) => {};
}

/// Ends a kernel. The one after a `chained` kernel may start already.
macro_rules! end {
    (chained) => {
        unsafe { cuda_device::grid::dependency::trigger_dependents() }
    };
    (alone) => {};
}

/// The greatest f32 that is no more than `x`.
#[inline(always)]
pub fn f32_below(x: f64) -> f32 {
    let r: f32;
    unsafe { ptx_asm!("cvt.rm.f32.f64 %0, %1;", out("=f") r, in("d") x, options(register_only)) };
    r
}

/// The least f32 that is no less than `x`.
#[inline(always)]
pub fn f32_above(x: f64) -> f32 {
    let r: f32;
    unsafe { ptx_asm!("cvt.rp.f32.f64 %0, %1;", out("=f") r, in("d") x, options(register_only)) };
    r
}

/// An f64 as an integer in the same order: `p17c_f64_to_ordered_u64`.
#[inline(always)]
pub fn ordered(x: f64) -> u64 {
    let bits = x.to_bits();
    if bits >> 63 != 0 { !bits } else { bits ^ 1 << 63 }
}

/// And back.
#[inline(always)]
pub fn of_ordered(it: u64) -> f64 {
    f64::from_bits(if it >> 63 != 0 { it ^ 1 << 63 } else { !it })
}

/// An f32 as an integer in the same order: `p17c_f32_to_ordered_u32`.
#[inline(always)]
pub fn ordered_f32(x: f32) -> u32 {
    let bits = x.to_bits() as i32;
    (if bits >= 0 { bits } else { bits ^ 0x7FFF_FFFF }) as u32 ^ 0x8000_0000
}

/// The 52 random bits of a token, by ten rounds of Philox4x32: `philox_bits52` (ds41_cert_head_tc.hpp:193).
#[inline(always)]
pub fn random_bits(seed: u64, position: u64, token: u32) -> u64 {
    let (mut k0, mut k1) = (seed as u32, (seed >> 32) as u32);
    let (mut c0, mut c1, mut c2, mut c3) = (token, position as u32, (position >> 32) as u32, 0x4453_3431u32);
    let mut round = 0u32;
    while round < 10 {
        let (p0, p1) = (0xD251_1F53u64 * c0 as u64, 0xCD9E_8D57u64 * c2 as u64);
        (c0, c1, c2, c3) = ((p1 >> 32) as u32 ^ c1 ^ k0, p1 as u32, (p0 >> 32) as u32 ^ c3 ^ k1, p0 as u32);
        k0 = k0.wrapping_add(0x9E37_79B9);
        k1 = k1.wrapping_add(0xBB67_AE85);
        round += 1;
    }
    let _ = (c2, c3);
    ((c0 as u64) << 20 ^ (c1 & 0xF_FFFF) as u64) & ((1 << 52) - 1)
}

/// The Gumbel noise of 52 random bits: `dev_philox_gumbel_f64`.
#[inline(always)]
pub fn noise(bits: u64) -> f64 {
    let uniform = (bits as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0);
    -(-uniform.ln()).ln()
}

/// The least and the greatest that `noise` can be, without a logarithm: `gumbel_bounds_from_bits52`
/// (ds41_cert_head_tc.hpp:242).
#[inline(always)]
pub fn noise_bounds(bits: u64) -> (f32, f32) {
    let top = (bits >> 44) as usize;
    if top < 248 {
        return (LEAST[top], MOST[top]);
    }
    let rest = (1u64 << 52) - 1 - bits;
    if rest == 0 {
        return (36.73676, 36.73684);
    }
    let exponent = 63 - rest.leading_zeros();
    let at = if exponent >= 6 { rest >> (exponent - 6) } else { rest << (6 - exponent) } as usize & 63;
    let by = (52 - exponent as i32) as f32;
    let least = if exponent >= 6 { TAIL_LEAST[at] } else { TAIL_LEAST[at] - 0.42 };
    (by.mul_add(0.693_147_12, least), by.mul_add(0.693_147_24, TAIL_MOST[at]))
}

/// How a row's token is chosen.
#[derive(Clone, Copy)]
pub struct Row {
    pub seed: u64,
    pub position: u64,
    /// One over the temperature, and f32 values below and above it.
    pub by: f64,
    by_least: f32,
    by_most: f32,
    /// The norm of the row's hidden state, rounded up.
    norm: f32,
    /// The best token is taken, without noise.
    pub greedy: bool,
}

impl Row {
    /// `Row` (16b_lm_head_g16.cuh:47).
    #[inline(always)]
    pub fn of(seed: u64, position: u64, temperature: f32, norm: f32) -> Self {
        let greedy = !(temperature.abs() < f32::INFINITY) || temperature <= 0.0;
        let by = if greedy { 1.0 } else { 1.0 / temperature as f64 };
        let by_least = if greedy { 1.0 } else { f32_below(by).max(0.0) };
        let by_most = if greedy { 1.0 } else { f32_above(by) };
        Self { seed, position, by, by_least, by_most, norm, greedy }
    }

    /// The same from tables, of which any may be empty. A row without a temperature takes the best token.
    #[inline(always)]
    pub fn at(row: usize, seeds: &[u64], positions: &[u64], temperatures: &[f32], norm: f32) -> Self {
        Self::of(
            if row < seeds.len() { seeds[row] } else { 0 },
            if row < positions.len() { positions[row] } else { 0 },
            if row < temperatures.len() { temperatures[row] } else { 0.0 },
            norm,
        )
    }

    /// The least and the greatest score that a token can have, and one between: `certified_score_bounds_f32`
    /// (ds41_cert_head_tc.hpp:471). The token may have any score if its logit is not finite or could overflow. The last
    /// one adds the noise to a product that is `EXACT` or rounded first, as the C++ compiler chose for each kernel.
    #[inline(always)]
    pub fn bounds<const EXACT: bool>(&self, logit: f32, bound: f32, token: u32) -> (f32, f32, f32) {
        const ANY: (f32, f32, f32) = (-3.4e38, f32::INFINITY, -3.4e38);
        if !finite(logit) {
            return ANY;
        }
        let off = float::mul_rp_f32(bound, self.norm);
        let (high, low) = (float::add_rp_f32(logit, off), float::add_rm_f32(logit, -off));
        if !finite(off) || off >= 2.0e35 || !finite(high) || !finite(low) {
            return ANY;
        }
        if self.greedy {
            return (low, high, logit);
        }
        let (least_noise, most_noise) = noise_bounds(random_bits(self.seed, self.position, token));
        let most = float::mul_rp_f32(high, if high >= 0.0 { self.by_most } else { self.by_least });
        let least = float::mul_rm_f32(low, if low >= 0.0 { self.by_least } else { self.by_most });
        let (most, least) = (float::add_rp_f32(most, most_noise), float::add_rm_f32(least, least_noise));
        (
            if finite(least) { next_down(least) } else { -3.4e38 },
            if finite(most) { next_up(most) } else { f32::INFINITY },
            if EXACT {
                logit.mul_add(self.by_most, 0.5 * (least_noise + most_noise))
            } else {
                (least_noise + most_noise).mul_add(0.5, float::mul_rn_f32(logit, self.by_most))
            },
        )
    }

    /// What a token's score has beside its logit.
    #[inline(always)]
    pub fn noise(&self, token: u32) -> f64 {
        if self.greedy { 0.0 } else { noise(random_bits(self.seed, self.position, token)) }
    }

    /// The score of a token by its exact logit, as the kernel without a certificate has it. An infinity stands for a
    /// logit that is not finite.
    #[inline(always)]
    pub fn score(&self, logit: f32, token: u32) -> f64 {
        if !finite(logit) {
            f64::INFINITY
        } else if self.greedy {
            logit as f64
        } else {
            (logit as f64).mul_add(self.by, self.noise(token))
        }
    }
}

#[inline(always)]
pub fn finite(x: f32) -> bool {
    x.abs() < f32::INFINITY
}

/// The next f32, or the same if there is none: `f32_next_up`.
#[inline(always)]
pub fn next_up_or_inf(x: f32) -> f32 {
    if finite(x) { next_up(x) } else { x }
}

/// The next f32 after a finite one.
#[inline(always)]
pub fn next_up(x: f32) -> f32 {
    let bits = x.to_bits() as i32;
    f32::from_bits(if x == 0.0 { 1 } else if bits >= 0 { bits + 1 } else { bits - 1 } as u32)
}

/// The one before a finite one: `f32_next_down`.
#[inline(always)]
pub fn next_down(x: f32) -> f32 {
    let bits = x.to_bits() as i32;
    f32::from_bits(if x == 0.0 { i32::MIN + 1 } else if bits > 0 { bits - 1 } else { bits + 1 } as u32)
}

/// The best that a thread or a block has seen of a row: the greatest lower bound of a score, and the token with the
/// greatest middle of its bounds, below that middle in the word.
#[derive(Clone, Copy)]
pub struct Seen(pub f32, pub u64);

impl Seen {
    pub const NOTHING: Self = Self(-3.4e38, 0);

    /// Adds a token by its bounds.
    #[inline(always)]
    pub fn add(&mut self, token: usize, least: f32, middle: f32) {
        if finite(least) && least > self.0 {
            self.0 = least;
        }
        if finite(middle) {
            let it = (ordered_f32(middle) as u64) << 32 | token as u32 as u64;
            if it > self.1 {
                self.1 = it;
            }
        }
    }

    #[inline(always)]
    pub fn join(&mut self, other: Self) {
        self.0 = self.0.max(other.0);
        if other.1 > self.1 {
            self.1 = other.1;
        }
    }

    /// Joins this lane's with that of the lane whose number differs in the bit `off`.
    #[inline(always)]
    pub fn join_lane(&mut self, off: u32) {
        self.join(Self(warp::shuffle_xor_f32(self.0, off), warp::shuffle_xor_u64(self.1, off)));
    }

    /// Raises the row's bound and token to these.
    #[inline(always)]
    pub fn raise(self, best: &DeviceAtomicU64, token: &DeviceAtomicU64) {
        if self.0 > -1e37 {
            best.fetch_max(ordered(self.0 as f64), Relaxed);
        }
        if self.1 > 0 {
            token.fetch_max(self.1, Relaxed);
        }
    }
}

/// The norm and the best score of a row are such as the certificate relies on: `row_norm_ok` and `score_faulted`
/// (ds41_numeric_guard.hpp:60).
#[inline(always)]
pub fn sound(norm: f32, score: f64) -> bool {
    norm_sound(norm) && score > -1e299 && score < 1e300
}

#[inline(always)]
pub fn norm_sound(norm: f32) -> bool {
    finite(norm) && norm > 1e-30
}
