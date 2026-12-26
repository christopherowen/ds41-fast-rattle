//! Greedy TP2 C=1 depth and optional one-row sibling, after DSpark and before
//! SAM. Rank zero scores the raw probabilities and broadcasts ordinary tokens.
//! Public reference: ds41_c1_{adaptive_depth,opt_tree,tree_cost_v2}.hpp.
use super::{KEEP_SHIPPED_FROM_K, Q16_ONE, StreamPriceCurve, WorldSize, calibrated_opt_tree_probs};

pub const MAX_K: usize = 5;
pub const MAX_ROWS: usize = 8;

#[derive(Clone, Copy, Debug)]
pub struct Level {
    pub confidence: f32,
    pub p1: f32,
    pub p2: f32,
    pub sibling_ok: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub k: usize,
    pub fork_at: Option<usize>,
    pub calibrated: bool,
    cost_us: u64,
}

fn sibling_us(cold: u32) -> u64 {
    // kTwoRankStream.expert * kDefaultSiblingMs, rounded once to us.
    let q = u64::from(Q16_ONE);
    let p = u64::from(cold).min(q / 2);
    (1780 * (210 * q + 1800 * p) + 50 * q) / (100 * q)
}

fn primary_us(k: usize, cold: u32) -> u64 {
    StreamPriceCurve::Tp2V019.verify_step_us(WorldSize::Two, k, cold)
}

fn kv_delta_us(pos: u32) -> u64 {
    // StaticSpecCostTable::floor_us(pos) - floor_us(0) at TP2 context scale 1.5.
    let mut lo = 8192;
    let mut delta = 0;
    if pos <= lo {
        return 0;
    }
    for next in [22_500, 43_500, 76_500, 139_500] {
        if pos <= lo * 2 {
            return delta + (u64::from(pos - lo) * (next - delta) + u64::from(lo / 2)) / u64::from(lo);
        }
        lo *= 2;
        delta = next;
    }
    delta
}

/// Per request. The renewal price is a ratio of two averages. Only verified
/// steps which retained the planned topology provide observations.
#[derive(Debug)]
pub struct Renewal {
    steps: u32,
    ema_emit: f64,
    ema_us: f64,
}

impl Default for Renewal {
    fn default() -> Self {
        Self {
            steps: 0,
            // Public TreeCostV2Config canonicalizes the six-row cost and
            // 90 * 31.77 / T(5) independently at p=0.02 before Q16 telemetry.
            ema_emit: 43.5767 * 0.065615,
            ema_us: 65_615.0,
        }
    }
}

impl Renewal {
    pub fn hurdle_tps(&self) -> f64 {
        (self.ema_emit * 1e6 / self.ema_us).clamp(20.0, 180.0)
    }

    pub fn observe(&mut self, plan: Plan, primary: usize, fork_rows: usize, emitted: usize, terminal: bool) {
        if terminal || emitted == 0 || plan.k != primary || usize::from(plan.fork_at.is_some()) != fork_rows {
            return;
        }
        self.steps += 1;
        let alpha = (1.0 / (6.0 + f64::from(self.steps))).max(0.1);
        self.ema_emit += alpha * (emitted as f64 - self.ema_emit);
        self.ema_us += alpha * (plan.cost_us as f64 - self.ema_us);
    }

    /// A missing confidence head leaves the proposal untouched. Missing top-2
    /// metadata or a confident long chain selects the raw linear rate optimum.
    pub fn plan(&self, levels: &[Level], cold: u32, pos: u32, max_rows: usize, tree: bool) -> Option<Plan> {
        let rows = max_rows.min(MAX_ROWS);
        let n = levels.len().min(MAX_K).min(rows.saturating_sub(1));
        let levels = &levels[..n];
        let valid = |v: f32| (0.0..=1.0).contains(&v);
        if n == 0 || !levels.iter().all(|l| valid(l.confidence)) {
            return None;
        }
        let kv = kv_delta_us(pos);
        let cost = |k| primary_us(k, cold) + kv;
        let linear = |k| Plan {
            k,
            fork_at: None,
            calibrated: false,
            cost_us: cost(k),
        };
        let mut shipped = linear(0);
        let mut best_rate = 1.0 / shipped.cost_us as f64;
        let mut reach = 1.0;
        let mut emit = 1.0;
        let mut shipped_reach = 1.0;
        for (d, level) in levels.iter().enumerate() {
            reach *= f64::from(level.confidence);
            emit += reach;
            let rate = emit / cost(d + 1) as f64;
            if rate > best_rate {
                best_rate = rate;
                shipped = linear(d + 1);
                shipped_reach = reach;
            }
        }
        if (shipped.k >= KEEP_SHIPPED_FROM_K && shipped_reach >= 0.40)
            || !levels.iter().all(|l| valid(l.p1) && valid(l.p2))
        {
            return Some(shipped);
        }

        // Check room *before* pruning, as can_try_spec_fork does. Never turn
        // the space freed by a late cutoff into permission to add a sibling.
        let can_fork = tree && n + 2 <= rows;
        let lambda = self.hurdle_tps() / 1e6;
        let price = sibling_us(cold);
        let mut best = Plan {
            calibrated: true,
            ..linear(0)
        };
        let mut best_value = 1.0 - lambda * best.cost_us as f64;
        let mut best_gain = 0.0;
        let mut fork_at = None;
        reach = 1.0;
        emit = 1.0;
        for (d, level) in levels.iter().enumerate() {
            let (q, s) =
                calibrated_opt_tree_probs(f64::from(level.confidence), f64::from(level.p1), f64::from(level.p2), d);
            let gain = reach * s;
            if can_fork && level.sibling_ok && gain > lambda * price as f64 && gain > best_gain {
                best_gain = gain;
                fork_at = Some(d);
            }
            reach *= q;
            emit += reach;
            let cost_us = cost(d + 1) + if fork_at.is_some() { price } else { 0 };
            let value = emit + best_gain - lambda * cost_us as f64;
            if value > best_value {
                best_value = value;
                best = Plan {
                    k: d + 1,
                    fork_at,
                    calibrated: true,
                    cost_us,
                };
            }
        }
        Some(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEVEL: Level = Level {
        confidence: 0.65,
        p1: 0.51,
        p2: 0.47,
        sibling_ok: true,
    };

    #[test]
    fn public_v019_greedy_tp2_choices() {
        // Fixtures from select_verify_k_linear + plan_opt_tree at p=cold/65536.
        // Every level is identical, with one valid runner-up at each depth.
        for (conf, p1, p2, cold, tree, k, fork, calibrated) in [
            (0.65, 0.51, 0.47, 1311, false, 2, None, true),
            (0.65, 0.51, 0.47, 1311, true, 2, Some(0), true),
            (0.72, 0.65, 0.30, 0, true, 3, Some(0), true),
            (0.72, 0.65, 0.30, 6554, true, 1, None, true),
            (0.65, 0.51, 0.47, 32768, true, 0, None, true),
            (0.90, 0.10, 0.01, 1311, true, 5, None, false),
            (0.65, 0.51, -1.0, 1311, true, 3, None, false),
        ] {
            let levels = [Level {
                confidence: conf,
                p1,
                p2,
                ..LEVEL
            }; 5];
            let plan = Renewal::default().plan(&levels, cold, 0, 8, tree).unwrap();
            assert_eq!((plan.k, plan.fork_at, plan.calibrated), (k, fork, calibrated));
        }
    }

    #[test]
    fn sibling_uses_prefix_reach_and_pre_prune_budget() {
        let mut levels = [Level {
            confidence: 0.60,
            ..LEVEL
        }; 5];
        levels[0] = Level {
            confidence: 0.97,
            p1: 0.95,
            p2: 0.04,
            ..LEVEL
        };
        levels[1] = LEVEL;
        let renewal = Renewal::default();
        let plan = |rows| renewal.plan(&levels, 1311, 0, rows, true).unwrap();
        assert_eq!((plan(8).k, plan(8).fork_at), (2, Some(1)));
        assert_eq!((plan(6).k, plan(6).fork_at), (2, None));
        assert_eq!(plan(2).k, 1);
        assert!(renewal.plan(&levels, 0, 0, 1, true).is_none());
        levels[0].confidence = f32::NAN;
        assert!(renewal.plan(&levels, 0, 0, 8, true).is_none());
    }

    #[test]
    fn renewal_matches_public_ratio_and_skips_modified_or_terminal_steps() {
        let mut r = Renewal::default();
        let plan = r.plan(&[LEVEL; 5], 1311, 0, 8, true).unwrap();
        r.observe(plan, 3, 1, 3, false); // appended SAM
        r.observe(plan, 2, 0, 2, false); // clipped fork
        r.observe(plan, 2, 1, 2, true);
        r.observe(plan, 2, 1, 0, false);
        assert_eq!(r.steps, 0);
        assert!((r.hurdle_tps() - 43.5767).abs() < 1e-6);
        r.observe(plan, 2, 1, 2, false);
        assert!((r.hurdle_tps() - 42.8785).abs() < 0.0001);
        r.observe(plan, 2, 1, 3, false);
        assert!((r.hurdle_tps() - 44.3293).abs() < 0.0001);
        assert_eq!(kv_delta_us(8192), 0);
        assert_eq!(kv_delta_us(12288), 11_250);
        assert_eq!(kv_delta_us(65536), 76_500);
        assert_eq!(kv_delta_us(u32::MAX), 139_500);
        assert_eq!(sibling_us(0), 3738);
        assert_eq!(sibling_us(u32::MAX), 19758);
    }
}
