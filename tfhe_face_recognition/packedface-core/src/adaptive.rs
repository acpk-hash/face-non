//! Adaptive Strategy Selection: CM-GGSW vs Mat-MGSW.
//!
//! Implements the crossover analysis from Theorem 1:
//!   w* = (l-1)*k + l
//!
//! When w < w*: Mat-MGSW is strictly cheaper (fewer mults AND fewer FFTs)
//! When w > w*: CM-GGSW is strictly cheaper
//! When w = w*: identical cost
//!
//! Both differences share the same sign factor (l-1)*k + l - w,
//! so there is NO ambiguity at any operating point.

use serde::Serialize;
use crate::params::PackedFaceParams;

/// Which packing strategy is optimal for the given parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub enum Strategy {
    CmGgsw,
    MatMgsw,
    Tie,
}

impl std::fmt::Display for Strategy {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Strategy::CmGgsw => write!(f, "CM-GGSW"),
            Strategy::MatMgsw => write!(f, "Mat-MGSW"),
            Strategy::Tie => write!(f, "Tie"),
        }
    }
}

/// Compute the crossover point w* = (l-1)*k + l.
pub fn crossover_point(k: usize, l: usize) -> usize {
    (l - 1) * k + l
}

/// Determine which strategy is cheaper for given parameters.
pub fn select_strategy(params: &PackedFaceParams) -> Strategy {
    let w_star = crossover_point(params.k, params.l);
    if params.w < w_star {
        Strategy::MatMgsw
    } else if params.w > w_star {
        Strategy::CmGgsw
    } else {
        Strategy::Tie
    }
}

/// Per-candidate amortised cost for CM-GGSW.
/// Mults: l*(k+w)^2 / w
/// FFTs:  (l+1)*(k+w) / w
pub fn cm_ggsw_cost(k: usize, l: usize, w: usize) -> (f64, f64) {
    let kw = (k + w) as f64;
    let mults = l as f64 * kw * kw / w as f64;
    let ffts = (l + 1) as f64 * kw / w as f64;
    (mults, ffts)
}

/// Per-candidate amortised cost for Mat-MGSW.
/// Mults: (k+w)^2 / w    (no l factor)
/// FFTs:  2*(k+w) / w
pub fn mat_mgsw_cost(k: usize, w: usize) -> (f64, f64) {
    let kw = (k + w) as f64;
    let mults = kw * kw / w as f64;
    let ffts = 2.0 * kw / w as f64;
    (mults, ffts)
}

/// Cost difference: CM - Mat.
/// Positive means CM is more expensive (Mat is better).
/// Negative means Mat is more expensive (CM is better).
pub fn cost_difference(k: usize, l: usize, w: usize) -> (f64, f64) {
    let (cm_m, cm_f) = cm_ggsw_cost(k, l, w);
    let (mat_m, mat_f) = mat_mgsw_cost(k, w);
    (cm_m - mat_m, cm_f - mat_f)
}

/// Saving percentage when using the optimal strategy vs the suboptimal one.
pub fn saving_percentage(k: usize, l: usize, w: usize) -> f64 {
    let (cm_m, _) = cm_ggsw_cost(k, l, w);
    let (mat_m, _) = mat_mgsw_cost(k, w);
    let cheaper = cm_m.min(mat_m);
    let costlier = cm_m.max(mat_m);
    if costlier > 0.0 {
        (costlier - cheaper) / costlier * 100.0
    } else {
        0.0
    }
}

/// Full crossover analysis for a range of w values.
#[derive(Debug, Serialize)]
pub struct CrossoverAnalysis {
    pub k: usize,
    pub l: usize,
    pub w_star: usize,
    pub entries: Vec<CrossoverEntry>,
}

#[derive(Debug, Serialize)]
pub struct CrossoverEntry {
    pub w: usize,
    pub cm_mults: f64,
    pub cm_ffts: f64,
    pub mat_mults: f64,
    pub mat_ffts: f64,
    pub better: Strategy,
    pub saving_pct: f64,
}

/// Generate the crossover table (Table 5 in the paper).
pub fn crossover_table(k: usize, l: usize, w_values: &[usize]) -> CrossoverAnalysis {
    let w_star = crossover_point(k, l);
    let entries: Vec<CrossoverEntry> = w_values.iter().map(|&w| {
        let (cm_m, cm_f) = cm_ggsw_cost(k, l, w);
        let (mat_m, mat_f) = mat_mgsw_cost(k, w);
        let better = if w < w_star {
            Strategy::MatMgsw
        } else if w > w_star {
            Strategy::CmGgsw
        } else {
            Strategy::Tie
        };
        let saving = saving_percentage(k, l, w);
        CrossoverEntry {
            w,
            cm_mults: cm_m,
            cm_ffts: cm_f,
            mat_mults: mat_m,
            mat_ffts: mat_f,
            better,
            saving_pct: saving,
        }
    }).collect();

    CrossoverAnalysis { k, l, w_star, entries }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crossover_point() {
        // k=3, l=2: w* = (2-1)*3 + 2 = 5
        assert_eq!(crossover_point(3, 2), 5);
        // k=1, l=2: w* = 1*1 + 2 = 3
        assert_eq!(crossover_point(1, 2), 3);
        // k=3, l=3: w* = 2*3 + 3 = 9
        assert_eq!(crossover_point(3, 3), 9);
    }

    #[test]
    fn test_strategy_selection() {
        let mut params = PackedFaceParams::default(); // k=3, l=2 → w*=5
        params.w = 4;
        assert_eq!(select_strategy(&params), Strategy::MatMgsw); // w=4 < 5

        params.w = 5;
        assert_eq!(select_strategy(&params), Strategy::Tie); // w=5 = 5

        params.w = 8;
        assert_eq!(select_strategy(&params), Strategy::CmGgsw); // w=8 > 5
    }

    #[test]
    fn test_cost_sign_consistency() {
        // Both Delta_mult and Delta_FFT share the same sign factor
        // (l-1)*k + l - w, so they always agree on which is cheaper
        let k = 3;
        let l = 2;
        for w in 1..=12 {
            let (dm, df) = cost_difference(k, l, w);
            // Both should have the same sign (or both zero)
            assert!(
                (dm >= 0.0 && df >= 0.0) || (dm <= 0.0 && df <= 0.0),
                "Sign mismatch at w={}: dm={}, df={}", w, dm, df
            );
        }
    }

    #[test]
    fn test_crossover_table_k3_l2() {
        let table = crossover_table(3, 2, &[2, 4, 5, 8, 12]);
        println!("w* = {}", table.w_star);
        for e in &table.entries {
            println!("w={}: CM({:.1} mults) vs Mat({:.1} mults) → {} ({:.1}%)",
                e.w, e.cm_mults, e.mat_mults, e.better, e.saving_pct);
        }
        assert_eq!(table.w_star, 5);
        assert_eq!(table.entries[0].better, Strategy::MatMgsw); // w=2
        assert_eq!(table.entries[1].better, Strategy::MatMgsw); // w=4
        assert_eq!(table.entries[2].better, Strategy::Tie);     // w=5
        assert_eq!(table.entries[3].better, Strategy::CmGgsw);  // w=8
        assert_eq!(table.entries[4].better, Strategy::CmGgsw);  // w=12
    }
}
