//! A read-only prediction. Never replace verified routing with these IDs.

use crate::router::best_six;
use crate::tools::{EXPERTS, PICKS};
use cuda_device::atomic::{
    AtomicOrdering::{Relaxed, Release},
    SystemAtomicU32,
};
use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract, thread};

#[cuda_module]
pub mod publish_forecast {
    use super::*;

    /// Each warp publishes a row in prediction order. The following kernel
    /// notifies the proxy through the normal hit or miss path. No GPU wait.
    #[kernel(launch_context = launch)]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, coordinates = u32, block = (256, 1, 1), requires = (
        1 <= rows, rows <= 16, scores.len() == 384 * rows, bias.len() == 384, words.len() == 97, grid.x == 1,
    ))]
    pub fn publish_forecast(scores: &[f32], bias: &[f32], words: &[SystemAtomicU32], rows: u32) {
        let _ = launch;
        let idx = thread::threadIdx_x() as usize;
        let lane = idx % 32;
        let mut row = idx / 32;
        while row < rows as usize {
            let mut raw = [0.0f32; 12];
            let mut biased = [0.0f32; 12];
            crate::each!(I in [0 1 2 3 4 5 6 7 8 9 10 11] {
                let eid = I * 32 + lane;
                raw[I] = scores[row * EXPERTS + eid];
                biased[I] = raw[I] + bias[eid];
            });
            let (ids, _) = best_six(raw, biased, lane);
            if lane < PICKS {
                words[1 + row * PICKS + lane].store(ids[lane], Relaxed);
            }
            row += 8;
        }
        thread::sync_threads();
        if idx == 0 {
            words[0].store(rows, Release);
        }
    }
}
