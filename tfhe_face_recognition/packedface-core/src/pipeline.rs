//! End-to-end PackedFace protocol and benchmarking.
//!
//! Complete flow:
//!   Query → Encrypt → K-Means Route → Adaptive Strategy Select
//!   → Packed External Product → DOTE Threshold → Match Decision

use std::time::Instant;
use rand::Rng;
use serde::Serialize;

use crate::params::PackedFaceParams;
use crate::glwe::{GlweSecretKey, encode_feature, encrypt_glwe, twist_query};
use crate::adaptive::{Strategy, crossover_point};
use crate::dote::{DoteParams, dote_on_ciphertexts, dote_comm_cost};
use crate::threshold::compute_comm_cost;
use crate::inner_product::{
    cm_face_match_encrypted, mat_face_match_encrypted, decrypt_scores, Phase1Result,
    precompute_gallery_cm, precompute_gallery_mat,
    cm_online_match, mat_online_match,
};

// ═══════════════════════════════════════════════════════════════
// Gallery & K-Means
// ═══════════════════════════════════════════════════════════════

/// Enrolled gallery: templates + cluster assignments.
pub struct Gallery {
    pub templates: Vec<Vec<f64>>,
    pub n_db: usize,
}

impl Gallery {
    /// Generate a synthetic gallery of n_db random unit vectors.
    pub fn generate_synthetic(n_db: usize, d: usize) -> Self {
        let mut rng = rand::thread_rng();
        let templates: Vec<Vec<f64>> = (0..n_db)
            .map(|_| {
                let v: Vec<f64> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
                let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                v.iter().map(|x| x / norm).collect()
            })
            .collect();
        Self { templates, n_db }
    }

    /// Plant a matching template at index.
    pub fn plant_match(&mut self, query: &[f64], idx: usize, similarity: f64) {
        let d = query.len();
        let mut rng = rand::thread_rng();
        let mut template = query.to_vec();
        let noise_scale = (1.0 - similarity * similarity).sqrt().max(0.01);
        for i in 0..d {
            template[i] = similarity * query[i] + noise_scale * rng.gen_range(-0.1..0.1);
        }
        let norm: f64 = template.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut template { *x /= norm; }
        if idx < self.n_db { self.templates[idx] = template; }
    }
}

/// Spherical K-Means model.
pub struct KMeansModel {
    pub centroids: Vec<Vec<f64>>,
    pub assignments: Vec<usize>,
    pub k: usize,
}

/// Train Spherical K-Means on gallery templates.
pub fn kmeans_train(gallery: &Gallery, k: usize, n_iter: usize) -> KMeansModel {
    let d = gallery.templates[0].len();
    let n = gallery.n_db;
    let mut rng = rand::thread_rng();

    // Initialize centroids randomly from templates
    let mut centroids: Vec<Vec<f64>> = (0..k)
        .map(|_| gallery.templates[rng.gen_range(0..n)].clone())
        .collect();

    let mut assignments = vec![0usize; n];

    for _ in 0..n_iter {
        // Assign each template to nearest centroid (cosine similarity)
        for i in 0..n {
            let mut best_k = 0;
            let mut best_sim = f64::NEG_INFINITY;
            for j in 0..k {
                let sim: f64 = gallery.templates[i].iter()
                    .zip(centroids[j].iter())
                    .map(|(a, b)| a * b).sum();
                if sim > best_sim {
                    best_sim = sim;
                    best_k = j;
                }
            }
            assignments[i] = best_k;
        }

        // Update centroids
        let mut new_centroids = vec![vec![0.0f64; d]; k];
        let mut counts = vec![0usize; k];
        for i in 0..n {
            let c = assignments[i];
            counts[c] += 1;
            for j in 0..d {
                new_centroids[c][j] += gallery.templates[i][j];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let norm: f64 = new_centroids[c].iter().map(|x| x * x).sum::<f64>().sqrt();
                if norm > 0.0 {
                    for j in 0..d { new_centroids[c][j] /= norm; }
                }
            }
        }
        centroids = new_centroids;
    }

    KMeansModel { centroids, assignments, k }
}

/// Client-side routing: select top-T clusters based on query.
///
/// SECURITY NOTE: This runs on the CLIENT side. The client knows
/// the public centroids and computes routing locally. Only the
/// resulting cluster indices I_route are sent to the server — this
/// is authorized leakage (declared in the ideal functionality F_FR).
///
/// The server learns which T out of K clusters the query is near,
/// leaking ~log2(C(K,T)) ≈ 17 bits of directional information
/// (for K=100, T=3). The server does NOT learn the query vector.
pub fn client_route_query(model: &KMeansModel, query: &[f64], top_t: usize) -> Vec<usize> {
    // Client computes cosine similarity to each public centroid
    let mut sims: Vec<(usize, f64)> = model.centroids.iter().enumerate()
        .map(|(i, c)| {
            let sim: f64 = query.iter().zip(c.iter()).map(|(a, b)| a * b).sum();
            (i, sim)
        })
        .collect();
    sims.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    // Client sends I_route = top-T cluster indices to server
    sims.iter().take(top_t).map(|&(i, _)| i).collect()
}

/// Server-side candidate retrieval: given cluster indices, return template indices.
///
/// The server retrieves all encrypted templates from the requested clusters.
/// The server does NOT see the query — only the cluster indices.
pub fn server_retrieve_candidates(model: &KMeansModel, cluster_indices: &[usize]) -> Vec<usize> {
    let mut candidates = Vec::new();
    for (i, &cluster) in model.assignments.iter().enumerate() {
        if cluster_indices.contains(&cluster) {
            candidates.push(i);
        }
    }
    candidates
}

/// Estimate M candidates for given N_db (without actual K-Means).
pub fn estimate_m_candidates(n_db: usize, kmeans_k: usize, kmeans_t: usize) -> usize {
    std::cmp::min(n_db * kmeans_t / kmeans_k, n_db)
}

// ═══════════════════════════════════════════════════════════════
// Unified Protocol
// ═══════════════════════════════════════════════════════════════

/// Result of running the complete protocol.
#[derive(Debug, Clone, Serialize)]
pub struct ProtocolResult {
    pub strategy: String,
    pub n_db: usize,
    pub n_candidates: usize,
    pub n_ext_prods: usize,
    pub n_matches_found: usize,
    pub phase1_ms: f64,
    pub phase2_ms: f64,
    pub total_ms: f64,
    pub he_comm_kb: f64,
    pub dote_comm_kb: f64,
    pub total_comm_kb: f64,
    pub accuracy_tp: usize,
    pub accuracy_fp: usize,
    pub accuracy_tn: usize,
    pub accuracy_fn: usize,
}

/// Run the complete TFHE-based face identification protocol.
///
/// Security-correct flow:
///   Phase 1 (S_C): Packed ext prod → Enc(scores)     [S_C has no sk]
///   Phase 2 (S_C + S_K + C): DOTE on ciphertexts     [no party sees score]
///       S_C masks: Enc(s_j) → (r_j, Enc(s_j - r_j))
///       S_K decrypts: Enc(s_j - r_j) → (s_j - r_j)
///       OT: S_C(r_j, τ_j) × C(s_j - r_j) → C gets 1[s_j ≥ τ_j]
pub fn run_protocol(
    sk: &GlweSecretKey,  // held by S_K only
    query: &[f64],
    candidates: &[Vec<f64>],
    plain_scores: &[f64],  // ground truth for accuracy measurement
    strategy: Strategy,
    params: &PackedFaceParams,
    dote_params: &DoteParams,
) -> ProtocolResult {
    let strategy_name = format!("{}", strategy);
    let max_he = 16.min(candidates.len());
    let he_candidates = &candidates[..max_he];
    let he_plain = &plain_scores[..max_he];

    // ══ Phase 1 (S_C): Packed Inner Product → encrypted scores ══
    // S_C computes external products using encrypted gallery + encrypted query.
    // S_C NEVER decrypts — output is Enc(score) ciphertexts.
    let t0 = Instant::now();
    let phase1: Phase1Result = match strategy {
        Strategy::MatMgsw | Strategy::Tie =>
            mat_face_match_encrypted(sk, query, he_candidates, params),
        Strategy::CmGgsw =>
            cm_face_match_encrypted(sk, query, he_candidates, params),
    };
    let phase1_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // ══ Phase 2 (S_C + S_K + C): DOTE on encrypted scores ══
    // This runs the full DOTE protocol:
    //   S_C: mask each Enc(s_j) with random r_j → keeps r_j, sends Enc(s_j-r_j) to S_K
    //   S_K: decrypts Enc(s_j-r_j) → sends (s_j-r_j) to C
    //   S_C prepares OT labels from r_j + τ_j
    //   C executes OT with index (s_j-r_j) → gets 1[s_j ≥ τ_j]
    // No party ever sees s_j in plaintext.
    let thresholds = vec![params.threshold; phase1.encrypted_scores.len()];
    let t0 = Instant::now();
    let decisions = dote_on_ciphertexts(
        &phase1.encrypted_scores, &thresholds, sk, params, dote_params,
    );
    let phase2_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // ══ Accuracy measurement (uses decrypt — only for benchmarking, not in protocol) ══
    let _he_scores = decrypt_scores(&phase1.encrypted_scores, sk, params);
    let (mut tp, mut fp, mut tn, mut r#fn) = (0, 0, 0, 0);
    for (i, &d) in decisions.iter().enumerate() {
        let plain_decision = he_plain[i] >= params.threshold;
        match (d, plain_decision) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => r#fn += 1,
            (false, false) => tn += 1,
        }
    }

    // ══ Communication ══
    let m = candidates.len();
    let use_cm = !matches!(strategy, Strategy::MatMgsw);
    let he_comm = compute_comm_cost(m, params, use_cm);
    let dote_comm = dote_comm_cost(m, dote_params);

    ProtocolResult {
        strategy: strategy_name,
        n_db: 0,
        n_candidates: m,
        n_ext_prods: phase1.n_ext_prods,
        n_matches_found: decisions.iter().filter(|&&d| d).count(),
        phase1_ms,
        phase2_ms,
        total_ms: phase1_ms + phase2_ms,
        he_comm_kb: he_comm.total_kb,
        dote_comm_kb: dote_comm.total_kb,
        total_comm_kb: he_comm.total_kb + dote_comm.total_kb,
        accuracy_tp: tp,
        accuracy_fp: fp,
        accuracy_tn: tn,
        accuracy_fn: r#fn,
    }
}

/// Run all 3 strategies side-by-side with precomputed gallery.
///
/// Shows offline (enrollment) and online (query) timing separately.
pub fn run_comparison(
    n_db: usize,
    n_matches: usize,
    params: &PackedFaceParams,
    dote_params: &DoteParams,
) -> (ProtocolResult, ProtocolResult, ProtocolResult) {
    let d = params.n;
    let sk = GlweSecretKey::generate(params);

    let mut gallery = Gallery::generate_synthetic(n_db, d);
    let mut rng = rand::thread_rng();
    let query: Vec<f64> = {
        let v: Vec<f64> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter().map(|x| x / norm).collect()
    };
    for i in 0..n_matches.min(n_db) {
        gallery.plant_match(&query, i, 0.85);
    }

    // ── Offline: K-Means ──
    let model = kmeans_train(&gallery, params.kmeans_k.min(n_db / 2).max(2), 5);

    // ── Online Step 1: Client routes ──
    let route_indices = client_route_query(&model, &query, params.kmeans_t);
    let candidate_indices = server_retrieve_candidates(&model, &route_indices);
    let candidates: Vec<Vec<f64>> = candidate_indices.iter()
        .map(|&i| gallery.templates[i].clone()).collect();
    let plain_scores: Vec<f64> = candidates.iter()
        .map(|t| t.iter().zip(query.iter()).map(|(a, b)| a * b).sum())
        .collect();

    let max_he = 16.min(candidates.len());
    let he_cands = &candidates[..max_he];
    let he_plain = &plain_scores[..max_he];

    // ── T5: Dynamic w — select best strategy per cluster size ──
    let w_star = crossover_point(params.k, params.l);
    let _effective_strategy = if params.w < w_star {
        Strategy::MatMgsw
    } else {
        Strategy::CmGgsw
    };

    // ── T4: Precompute gallery (offline, timed separately) ──
    let batch_sizes: Vec<usize> = he_cands.chunks(params.w).map(|b| b.len()).collect();

    let t_off = Instant::now();
    let cm_gallery = precompute_gallery_cm(&sk, he_cands, params);
    let cm_offline_ms = t_off.elapsed().as_secs_f64() * 1000.0;

    let t_off = Instant::now();
    let mat_gallery = precompute_gallery_mat(&sk, he_cands, params);
    let mat_offline_ms = t_off.elapsed().as_secs_f64() * 1000.0;

    // Encrypt query once (shared across all strategies)
    let n = params.n;
    let twisted = twist_query(&query, n);
    let query_poly = encode_feature(&twisted, params.scale, n);
    let query_ct = encrypt_glwe(&sk, &query_poly, params);

    // Helper closure for running Phase 1 (online) + Phase 2 (DOTE)
    let run_online = |phase1: Phase1Result| -> ProtocolResult {
        let thresholds = vec![params.threshold; phase1.encrypted_scores.len()];
        let t0 = Instant::now();
        let decisions = dote_on_ciphertexts(
            &phase1.encrypted_scores, &thresholds, &sk, params, dote_params,
        );
        let phase2_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let (mut tp, mut fp, mut tn, mut r#fn) = (0, 0, 0, 0);
        for (i, &d) in decisions.iter().enumerate() {
            let pd = he_plain[i] >= params.threshold;
            match (d, pd) {
                (true, true) => tp += 1,
                (true, false) => fp += 1,
                (false, true) => r#fn += 1,
                (false, false) => tn += 1,
            }
        }
        let m = candidates.len();
        let he_comm = compute_comm_cost(m, params, true);
        let dc = dote_comm_cost(m, dote_params);

        ProtocolResult {
            strategy: String::new(), n_db,
            n_candidates: m, n_ext_prods: phase1.n_ext_prods,
            n_matches_found: decisions.iter().filter(|&&d| d).count(),
            phase1_ms: 0.0, phase2_ms, total_ms: 0.0,
            he_comm_kb: he_comm.total_kb, dote_comm_kb: dc.total_kb,
            total_comm_kb: he_comm.total_kb + dc.total_kb,
            accuracy_tp: tp, accuracy_fp: fp, accuracy_tn: tn, accuracy_fn: r#fn,
        }
    };

    // ── Standard (w=1): online-only (no precompute benefit) ──
    let mut std_params = params.clone();
    std_params.w = 1;
    let t0 = Instant::now();
    let std_phase1 = cm_face_match_encrypted(&sk, &query, he_cands, &std_params);
    let std_p1_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut std_r = run_online(std_phase1);
    std_r.strategy = "Standard GGSW".to_string();
    std_r.phase1_ms = std_p1_ms;
    std_r.total_ms = std_r.phase1_ms + std_r.phase2_ms;

    // ── CM-GGSW: online ext prod only (gallery precomputed) ──
    let t0 = Instant::now();
    let cm_phase1 = cm_online_match(&cm_gallery, &query_ct, &batch_sizes, params);
    let cm_p1_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut cm_r = run_online(cm_phase1);
    cm_r.strategy = format!("CM-GGSW (precomp {:.1}ms)", cm_offline_ms);
    cm_r.phase1_ms = cm_p1_ms;
    cm_r.total_ms = cm_r.phase1_ms + cm_r.phase2_ms;

    // ── Mat-MGSW: online ext prod only (gallery precomputed) ──
    let t0 = Instant::now();
    let mat_phase1 = mat_online_match(&mat_gallery, &query_ct, &batch_sizes, params);
    let mat_p1_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut mat_r = run_online(mat_phase1);
    mat_r.strategy = format!("Mat-MGSW (precomp {:.1}ms)", mat_offline_ms);
    mat_r.phase1_ms = mat_p1_ms;
    mat_r.total_ms = mat_r.phase1_ms + mat_r.phase2_ms;

    (std_r, cm_r, mat_r)
}

/// Benchmark result for scalability table.
#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkResult {
    pub n_db: usize,
    pub m_candidates: usize,
    pub method: String,
    pub phase1_ms: f64,
    pub phase2_ms: f64,
    pub total_ms: f64,
    pub n_ext_prods: usize,
    pub upload_kb: f64,
    pub download_kb: f64,
    pub total_comm_kb: f64,
    pub accuracy_tp: usize,
    pub accuracy_fp: usize,
    pub accuracy_tn: usize,
    pub accuracy_fn: usize,
}
