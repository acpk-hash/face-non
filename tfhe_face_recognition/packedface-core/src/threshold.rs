//! Threshold comparison for face matching decisions.
//!
//! Given a similarity score s, decide d = 1[s >= tau].

use crate::params::PackedFaceParams;

/// Simple threshold decision on a decrypted score.
pub fn threshold_decision(score: f64, threshold: f64) -> bool {
    score >= threshold
}

/// Batch threshold decisions with per-candidate thresholds.
pub fn batch_threshold(scores: &[f64], thresholds: &[f64]) -> Vec<bool> {
    scores.iter()
        .zip(thresholds.iter())
        .map(|(&s, &t)| threshold_decision(s, t))
        .collect()
}

/// Find the best match (highest score above threshold).
pub fn find_match(scores: &[f64], threshold: f64) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    for (i, &s) in scores.iter().enumerate() {
        if s >= threshold {
            match best {
                None => best = Some((i, s)),
                Some((_, best_score)) if s > best_score => best = Some((i, s)),
                _ => {}
            }
        }
    }
    best
}

/// Communication cost analysis for different approaches.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CommCost {
    pub upload_kb: f64,
    pub download_kb: f64,
    pub total_kb: f64,
}

pub fn compute_comm_cost(
    n_candidates: usize,
    params: &PackedFaceParams,
    use_cm: bool,
) -> CommCost {
    let upload_kb = params.glwe_bytes() as f64 / 1024.0;

    let download_kb = if use_cm {
        let n_batches = (n_candidates + params.w - 1) / params.w;
        n_batches as f64 * params.cm_glwe_bytes() as f64 / 1024.0
    } else {
        n_candidates as f64 * params.glwe_bytes() as f64 / 1024.0
    };

    CommCost {
        upload_kb,
        download_kb,
        total_kb: upload_kb + download_kb,
    }
}
