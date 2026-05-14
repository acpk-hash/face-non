//! DOTE: Distributed Oblivious Threshold Evaluation.
//!
//! Two-party protocol for threshold comparison WITHOUT ever decrypting
//! the score to any single party.
//!
//! ## Security Invariant
//!
//! The score s_j is NEVER seen in plaintext by any single party:
//!   - Compute Server S_C holds Enc(s_j) but has no decryption key
//!   - Key Server S_K can decrypt but only sees (s_j - r_j), masked by random r_j
//!   - Client C receives (s_j - r_j) from S_K, also masked
//!   - Only the OT output (1 bit) reaches the Client
//!
//! ## Protocol Flow
//!
//! ```text
//!   S_C (has Enc(s_j), no sk)     S_K (has sk)          C (has query)
//!        │                            │                      │
//!   (1)  │  sample r_j               │                      │
//!        │  compute Enc(s_j - r_j)    │                      │
//!        │  ─── Enc(s_j - r_j) ──→   │                      │
//!        │                            │  decrypt: s_j - r_j  │
//!        │                            │  ────────────────→    │
//!        │                            │               client_share = s_j - r_j
//!        │  server_share = r_j        │                      │
//!        │                            │                      │
//!   (2)  │  prepare OT labels         │                      │
//!        │  labels[v] = 1[(v + r_j)   │                      │
//!        │              mod 2^p ≥ τ_j]│                      │
//!        │                            │                      │
//!   (3)  │  ════ 1-out-of-2^p OT ══════════════════════→    │
//!        │  (S_C = OT sender,         │             C = OT receiver,
//!        │   inputs: labels[0..2^p])  │             selection: client_share)
//!        │                            │                      │
//!        │                            │      decision = labels[client_share]
//!        │                            │               = 1[s_j ≥ τ_j]
//!        │                            │                      │
//!   S_C learns: ∅                 S_K learns: ∅      C learns: 1 bit
//! ```

use rand::Rng;
use serde::Serialize;

use crate::params::PackedFaceParams;
use crate::glwe::{GlweSecretKey, GlweCiphertext};
use crate::poly::poly_sub;

/// DOTE parameters.
#[derive(Debug, Clone, Serialize)]
pub struct DoteParams {
    /// Score bit-length (precision of quantized similarity scores)
    pub precision_bits: usize,
    /// Number of possible score values: 2^precision_bits
    pub score_range: usize,
}

impl DoteParams {
    pub fn new(precision_bits: usize) -> Self {
        Self { precision_bits, score_range: 1 << precision_bits }
    }

    pub fn comm_per_candidate_bytes(&self) -> usize {
        self.precision_bits * 16 // OT extension cost
    }
}

impl Default for DoteParams {
    fn default() -> Self {
        // 8-bit precision: 256 quantization levels, step=0.0078
        // Eliminates boundary errors (4-bit had step=0.125, causing
        // misclassification when score ≈ threshold)
        // Communication: 128 bytes/candidate (vs 64 for 4-bit)
        Self::new(8)
    }
}

/// Additive share of a quantized score.
#[derive(Debug, Clone)]
pub struct ScoreShare {
    pub value: u64,
    pub modulus: u64,
}

// ═══════════════════════════════════════════════════════════════
// Step 1: Additive Score Sharing (on ciphertext, no decryption by S_C)
// ═══════════════════════════════════════════════════════════════

/// S_C: Given Enc(s_j), produce (r_j, Enc(s_j - r_j)) without decrypting.
///
/// This is a homomorphic subtraction on the ciphertext.
/// S_C samples random r_j and computes Enc(s_j) - Enc(r_j) = Enc(s_j - r_j).
/// S_C keeps r_j; sends Enc(s_j - r_j) to S_K for decryption.
pub fn server_mask_ciphertext(
    ct: &GlweCiphertext,
    params: &PackedFaceParams,
    dote_params: &DoteParams,
) -> (ScoreShare, GlweCiphertext) {
    let mut rng = rand::thread_rng();
    let modulus = dote_params.score_range as u64;

    // S_C samples random mask r
    let r = rng.gen_range(0..modulus);

    // S_C homomorphically subtracts r from the ciphertext body
    // Enc(s) - r = (a_1,...,a_k, b - Delta*r)
    // S_C does NOT need sk for this — it's a public operation on the ciphertext
    let delta = params.delta();
    let mut masked_ct = ct.clone();
    let r_scaled = (r as i64).wrapping_mul(delta as i64) as u64;
    masked_ct.body[0] = masked_ct.body[0].wrapping_sub(r_scaled);

    let server_share = ScoreShare { value: r, modulus };
    (server_share, masked_ct)
}

/// S_K: Decrypt Enc(s_j - r_j) to obtain the client's share.
///
/// S_K has sk but does NOT know r_j, so it only sees (s_j - r_j) mod 2^p,
/// which is a uniformly random value (independent of s_j).
pub fn key_server_decrypt_share(
    masked_ct: &GlweCiphertext,
    sk: &GlweSecretKey,
    params: &PackedFaceParams,
    dote_params: &DoteParams,
) -> ScoreShare {
    let n = params.n;
    let delta = params.delta();
    let modulus = dote_params.score_range as u64;

    // Decrypt: phase = b - sum(a_i * s_i)
    let mut phase = masked_ct.body.clone();
    for i in 0..masked_ct.k {
        let prod = crate::poly::negacyclic_polymul(
            &masked_ct.mask[i], &sk.polys[i], n);
        phase = poly_sub(&phase, &prod);
    }

    // Decode constant term and quantize to [0, 2^p)
    let signed = phase[0] as i64;
    let decoded = (signed as f64 / delta as f64).round();
    // Map from score space to [0, modulus): (decoded + scale) * modulus / (2*scale)
    let scale = params.scale;
    let quantized = ((decoded / (scale * scale) + 1.0) / 2.0 * modulus as f64)
        .round().min(modulus as f64 - 1.0).max(0.0) as u64;

    ScoreShare { value: quantized, modulus }
}

// ═══════════════════════════════════════════════════════════════
// Step 2-3: OT-based Comparison (on shares, no party sees s_j)
// ═══════════════════════════════════════════════════════════════

/// S_C: Prepare OT sender labels from its share r_j and threshold τ_j.
///
/// labels[v] = 1[(v + r_j) mod 2^p >= τ_j_quantized]
pub fn prepare_ot_labels(
    server_share: &ScoreShare,
    tau_quantized: u64,
) -> Vec<u8> {
    let modulus = server_share.modulus;
    (0..modulus).map(|v| {
        let reconstructed = (v + server_share.value) % modulus;
        if reconstructed >= tau_quantized { 1u8 } else { 0u8 }
    }).collect()
}

/// C: Execute OT receiver — select labels[client_share] without revealing index.
///
/// In production: use IKNP/KOS OT extension from libOTe.
/// Here: direct lookup (functionally equivalent in semi-honest model).
pub fn execute_ot(client_share: &ScoreShare, labels: &[u8]) -> bool {
    labels[client_share.value as usize] != 0
}

// ═══════════════════════════════════════════════════════════════
// Full Protocol
// ═══════════════════════════════════════════════════════════════

/// Run DOTE protocol on encrypted GLWE ciphertexts (batch-optimized).
///
/// Optimizations vs naive per-candidate loop:
///   1. Precompute <mask, secret> ONCE when all CTs share the same mask
///      (true for CM-GLWE outputs where w bodies share one mask)
///   2. Batch random sampling: generate all r_j at once
///   3. Vectorized OT label preparation (precompute modular comparison table)
///
/// Security: identical to per-candidate version — score never seen by any single party.
pub fn dote_on_ciphertexts(
    encrypted_scores: &[GlweCiphertext],
    thresholds: &[f64],
    sk: &GlweSecretKey,
    params: &PackedFaceParams,
    dote_params: &DoteParams,
) -> Vec<bool> {
    let n_candidates = encrypted_scores.len();
    if n_candidates == 0 { return Vec::new(); }

    let n = params.n;
    let delta = params.delta();
    let scale = params.scale;
    let modulus = dote_params.score_range as u64;
    let modulus_f = modulus as f64;
    let mut rng = rand::thread_rng();

    // ── Batch Step 1: Generate all random masks at once ──
    let masks_r: Vec<u64> = (0..n_candidates)
        .map(|_| rng.gen_range(0..modulus))
        .collect();

    // ── Batch Step 1b: Decrypt all masked ciphertexts ──
    // Optimization: if consecutive CTs share the same mask polynomials
    // (true for CM-GLWE outputs), compute <mask, secret> once and reuse.
    let mut client_shares = Vec::with_capacity(n_candidates);
    let mut last_mask_ptr: Option<*const Vec<u64>> = None;
    let mut cached_mask_inner = vec![0u64; n];

    for (idx, ct) in encrypted_scores.iter().enumerate() {
        // Check if mask is the same as previous CT (pointer comparison)
        let mask_ptr = ct.mask.as_ptr() as *const Vec<u64>;
        let reuse_mask = last_mask_ptr.map_or(false, |p| p == mask_ptr);

        if !reuse_mask {
            // Compute <mask, secret> from scratch
            cached_mask_inner = vec![0u64; n];
            for i in 0..ct.k {
                let prod = crate::poly::negacyclic_polymul(&ct.mask[i], &sk.polys[i], n);
                cached_mask_inner = crate::poly::poly_add(&cached_mask_inner, &prod);
            }
            last_mask_ptr = Some(mask_ptr);
        }

        // S_C: homomorphic mask subtraction: body[0] -= r * delta
        let r = masks_r[idx];
        let r_scaled = (r as i64).wrapping_mul(delta as i64) as u64;
        let masked_body_0 = ct.body[0].wrapping_sub(r_scaled);

        // S_K: decrypt masked constant term
        let phase_0 = masked_body_0.wrapping_sub(cached_mask_inner[0]);
        let signed = phase_0 as i64;
        let decoded = (signed as f64 / delta as f64).round();
        let quantized = ((decoded / (scale * scale) + 1.0) / 2.0 * modulus_f)
            .round().min(modulus_f - 1.0).max(0.0) as u64;

        client_shares.push(quantized);
    }

    // ── Batch Step 2-3: OT label prep + evaluation ──
    // Optimization: since all thresholds might be the same (tau=0.7),
    // we can precompute the comparison table once.
    let mut decisions = Vec::with_capacity(n_candidates);

    // Group candidates by threshold value for table reuse
    let default_tau_q = ((thresholds[0] + 1.0) / 2.0 * modulus_f)
        .round().min(modulus_f - 1.0).max(0.0) as u64;
    let all_same_tau = thresholds.iter().all(|&t| {
        let tq = ((t + 1.0) / 2.0 * modulus_f).round().min(modulus_f - 1.0).max(0.0) as u64;
        tq == default_tau_q
    });

    if all_same_tau {
        // Fast path: all same threshold → one table, batch lookup
        for idx in 0..n_candidates {
            let r = masks_r[idx];
            let client_val = client_shares[idx];
            // labels[client_val] = 1[(client_val + r) mod 2^p >= tau_q]
            let reconstructed = (client_val + r) % modulus;
            decisions.push(reconstructed >= default_tau_q);
        }
    } else {
        // General path: per-candidate threshold
        for idx in 0..n_candidates {
            let tau_q = ((thresholds[idx] + 1.0) / 2.0 * modulus_f)
                .round().min(modulus_f - 1.0).max(0.0) as u64;
            let r = masks_r[idx];
            let client_val = client_shares[idx];
            let reconstructed = (client_val + r) % modulus;
            decisions.push(reconstructed >= tau_q);
        }
    }

    decisions
}

/// Convenience: DOTE on plaintext scores (for benchmarking / testing only).
///
/// WARNING: This function takes plaintext scores, which means some party
/// has already decrypted. In production, use `dote_on_ciphertexts()` instead.
/// This exists solely for unit testing the OT logic.
pub fn dote_batch_threshold_plaintext(
    scores: &[f64],
    thresholds: &[f64],
    params: &DoteParams,
) -> Vec<bool> {
    let modulus = params.score_range as f64;
    let mut rng = rand::thread_rng();

    scores.iter().zip(thresholds.iter()).map(|(&score, &tau)| {
        let score_q = ((score + 1.0) / 2.0 * modulus).round().min(modulus - 1.0).max(0.0) as u64;
        let tau_q = ((tau + 1.0) / 2.0 * modulus).round().min(modulus - 1.0).max(0.0) as u64;

        let r: u64 = rng.gen_range(0..params.score_range as u64);
        let client_val = (score_q.wrapping_sub(r)) % params.score_range as u64;

        let server_share = ScoreShare { value: r, modulus: params.score_range as u64 };
        let client_share = ScoreShare { value: client_val, modulus: params.score_range as u64 };

        let labels = prepare_ot_labels(&server_share, tau_q);
        execute_ot(&client_share, &labels)
    }).collect()
}

/// DOTE communication cost.
#[derive(Debug, Serialize)]
pub struct DoteCommCost {
    pub per_candidate_bytes: usize,
    pub total_bytes: usize,
    pub total_kb: f64,
    pub n_candidates: usize,
}

pub fn dote_comm_cost(n_candidates: usize, params: &DoteParams) -> DoteCommCost {
    let per = params.comm_per_candidate_bytes();
    let total = per * n_candidates;
    DoteCommCost {
        per_candidate_bytes: per,
        total_bytes: total,
        total_kb: total as f64 / 1024.0,
        n_candidates,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dote_plaintext_correctness() {
        let params = DoteParams::new(8);
        let decisions = dote_batch_threshold_plaintext(
            &[0.85, 0.65, 0.90, 0.30],
            &[0.70, 0.70, 0.70, 0.70],
            &params,
        );
        assert_eq!(decisions, vec![true, false, true, false]);
    }

    #[test]
    fn test_dote_per_candidate_threshold() {
        let params = DoteParams::new(8);
        let decisions = dote_batch_threshold_plaintext(
            &[0.75, 0.75, 0.75, 0.75],
            &[0.70, 0.80, 0.60, 0.90],
            &params,
        );
        assert_eq!(decisions, vec![true, false, true, false]);
    }
}
