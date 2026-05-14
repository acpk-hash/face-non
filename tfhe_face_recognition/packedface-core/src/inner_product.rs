//! Negacyclic inner product for face matching.
//!
//! Two modes:
//!   - Online-only: build GGSW from templates on-the-fly (original)
//!   - Precomputed gallery (T4 optimization): GGSW ciphertexts built offline,
//!     online phase only does external products
//!
//! Phase 1 output: ENCRYPTED score ciphertexts → go to DOTE Phase 2.

use crate::params::PackedFaceParams;
use crate::glwe::{GlweSecretKey, GlweCiphertext, encode_feature, encrypt_glwe, twist_query, decrypt_glwe};
use crate::cm_ggsw::{build_cm_ggsw,
                      FourierCmGgsw, cm_ggsw_to_fourier,
                      cm_external_product_fourier_cached, precompute_query_decomp_cm};
use crate::mat_mgsw::{VecMlweCiphertext, build_mat_mgsw,
                       FourierMatMgsw, mat_mgsw_to_fourier,
                       mat_external_product_fourier_cached, precompute_query_decomp_mat};

/// Phase 1 result.
pub struct Phase1Result {
    pub encrypted_scores: Vec<GlweCiphertext>,
    pub n_ext_prods: usize,
}

// ═══════════════════════════════════════════════════════════════
// Precomputed Gallery (offline: encrypt + FFT)
// ═══════════════════════════════════════════════════════════════

/// Offline: encrypt + FFT gallery → Fourier-domain CM-GGSW ciphertexts.
/// Done once during enrollment. Online phase does only pointwise ops.
pub fn precompute_gallery_cm(
    sk: &GlweSecretKey,
    templates: &[Vec<f64>],
    params: &PackedFaceParams,
) -> Vec<FourierCmGgsw> {
    let n = params.n;
    let w = params.w;
    let mut gallery = Vec::new();

    for batch in templates.chunks(w) {
        let mut padded: Vec<Vec<u64>> = batch.iter()
            .map(|t| encode_feature(t, params.scale, n))
            .collect();
        while padded.len() < w { padded.push(vec![0u64; n]); }
        let ggsw = build_cm_ggsw(sk, &padded, params);
        gallery.push(cm_ggsw_to_fourier(&ggsw));  // Pre-FFT offline
    }
    gallery
}

/// Offline: encrypt + FFT gallery → Fourier-domain Mat-MGSW ciphertexts.
pub fn precompute_gallery_mat(
    sk: &GlweSecretKey,
    templates: &[Vec<f64>],
    params: &PackedFaceParams,
) -> Vec<FourierMatMgsw> {
    let n = params.n;
    let w = params.w;
    let mut gallery = Vec::new();

    for batch in templates.chunks(w) {
        let mut padded: Vec<Vec<u64>> = batch.iter()
            .map(|t| encode_feature(t, params.scale, n))
            .collect();
        while padded.len() < w { padded.push(vec![0u64; n]); }
        let mat = build_mat_mgsw(sk, &padded, params);
        gallery.push(mat_mgsw_to_fourier(&mat));  // Pre-FFT offline
    }
    gallery
}

// ═══════════════════════════════════════════════════════════════
// Online: external product only (with precomputed gallery)
// ═══════════════════════════════════════════════════════════════

/// Online CM-GGSW with query decomposition caching.
///
/// The query is decomposed + FFT'd ONCE, then reused for every batch.
/// Per-batch cost: ONLY pointwise accumulate + (k+w) IFFTs.
pub fn cm_online_match(
    precomputed: &[FourierCmGgsw],
    query_ct: &GlweCiphertext,
    batch_sizes: &[usize],
    params: &PackedFaceParams,
) -> Phase1Result {
    let n = params.n;
    let w = params.w;

    // Decompose + FFT query ONCE (shared across all batches)
    let query_decomp = precompute_query_decomp_cm(query_ct, params, w);

    let mut encrypted_scores = Vec::new();
    let mut n_ext_prods = 0;

    for (batch_idx, fourier_ggsw) in precomputed.iter().enumerate() {
        // Per batch: only pointwise + IFFT (zero forward FFTs)
        let cm_result = cm_external_product_fourier_cached(fourier_ggsw, &query_decomp, params);
        n_ext_prods += 1;

        let actual_size = batch_sizes.get(batch_idx).copied().unwrap_or(w);
        for j in 0..actual_size {
            encrypted_scores.push(GlweCiphertext {
                mask: cm_result.mask.clone(),
                body: cm_result.bodies[j].clone(),
                k: params.k, n,
            });
        }
    }
    Phase1Result { n_ext_prods, encrypted_scores }
}

/// Online Mat-MGSW with query decomposition caching.
pub fn mat_online_match(
    precomputed: &[FourierMatMgsw],
    query_ct: &GlweCiphertext,
    batch_sizes: &[usize],
    params: &PackedFaceParams,
) -> Phase1Result {
    let n = params.n;
    let w = params.w;

    // Build VecMLWE input and decompose ONCE
    let query_vec = VecMlweCiphertext {
        bodies: vec![query_ct.body.clone(); w],
        mask: query_ct.mask.clone(),
        k: params.k, r: w, n,
    };
    let query_decomp = precompute_query_decomp_mat(&query_vec, params);

    let mut encrypted_scores = Vec::new();
    let mut n_ext_prods = 0;

    for (batch_idx, fourier_mat) in precomputed.iter().enumerate() {
        let result = mat_external_product_fourier_cached(fourier_mat, &query_decomp, params);
        n_ext_prods += 1;

        let actual_size = batch_sizes.get(batch_idx).copied().unwrap_or(w);
        for j in 0..actual_size {
            encrypted_scores.push(GlweCiphertext {
                mask: result.mask.clone(),
                body: result.bodies[j].clone(),
                k: params.k, n,
            });
        }
    }
    Phase1Result { n_ext_prods, encrypted_scores }
}

// ═══════════════════════════════════════════════════════════════
// Original: build + match in one call (for comparison / no precompute)
// ═══════════════════════════════════════════════════════════════

pub fn cm_face_match_encrypted(
    sk: &GlweSecretKey,
    query: &[f64],
    templates: &[Vec<f64>],
    params: &PackedFaceParams,
) -> Phase1Result {
    let n = params.n;
    let twisted = twist_query(query, n);
    let query_poly = encode_feature(&twisted, params.scale, n);
    let query_ct = encrypt_glwe(sk, &query_poly, params);

    let batch_sizes: Vec<usize> = templates.chunks(params.w)
        .map(|b| b.len()).collect();
    let precomputed = precompute_gallery_cm(sk, templates, params);

    cm_online_match(&precomputed, &query_ct, &batch_sizes, params)
}

pub fn mat_face_match_encrypted(
    sk: &GlweSecretKey,
    query: &[f64],
    templates: &[Vec<f64>],
    params: &PackedFaceParams,
) -> Phase1Result {
    let n = params.n;
    let twisted = twist_query(query, n);
    let query_poly = encode_feature(&twisted, params.scale, n);
    let query_ct = encrypt_glwe(sk, &query_poly, params);

    let batch_sizes: Vec<usize> = templates.chunks(params.w)
        .map(|b| b.len()).collect();
    let precomputed = precompute_gallery_mat(sk, templates, params);

    mat_online_match(&precomputed, &query_ct, &batch_sizes, params)
}

/// Decrypt encrypted scores to plaintext (ONLY for accuracy verification).
pub fn decrypt_scores(
    encrypted_scores: &[GlweCiphertext],
    sk: &GlweSecretKey,
    params: &PackedFaceParams,
) -> Vec<f64> {
    encrypted_scores.iter().map(|ct| {
        let decrypted = decrypt_glwe(sk, ct, params);
        decrypted[0] as f64 / (params.scale * params.scale)
    }).collect()
}
