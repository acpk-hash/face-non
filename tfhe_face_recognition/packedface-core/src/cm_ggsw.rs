//! CM-GGSW: Composite Message GGSW with shared mask.
//!
//! Packs w templates into one ciphertext with a shared mask,
//! enabling one external product to compute w inner products simultaneously.
//!
//! CM-GGSW structure: (k+w) × (k+w) × l matrix
//! vs standard GGSW: (k+1) × (k+1) × l matrix per template
//!
//! Trade-off: single operation cost increases from l*(k+1)^2 to l*(k+w)^2,
//! but total calls decrease from w to 1 → net saving when amortised.

use rand::Rng;
use crate::params::PackedFaceParams;
use crate::poly::{poly_add, poly_scalar_mul, gadget_decompose, negacyclic_polymul};
use crate::glwe::GlweSecretKey;

/// CM-GLWE ciphertext: shared mask (a_1,...,a_k) + w body polynomials (b_1,...,b_w).
/// Total: (k + w) polynomials.
#[derive(Clone)]
pub struct CmGlweCiphertext {
    /// Shared mask: k polynomials
    pub mask: Vec<Vec<u64>>,
    /// Bodies: w polynomials (one per packed message)
    pub bodies: Vec<Vec<u64>>,
    pub k: usize,
    pub w: usize,
    pub n: usize,
}

impl CmGlweCiphertext {
    pub fn zero(k: usize, w: usize, n: usize) -> Self {
        Self {
            mask: vec![vec![0u64; n]; k],
            bodies: vec![vec![0u64; n]; w],
            k, w, n,
        }
    }

    pub fn size_bytes(&self) -> usize {
        (self.k + self.w) * self.n * 8
    }

    /// Flatten to a vector of (k+w)*N values: [mask_1, ..., mask_k, body_1, ..., body_w]
    pub fn as_flat(&self) -> Vec<u64> {
        let mut flat = Vec::with_capacity((self.k + self.w) * self.n);
        for m in &self.mask {
            flat.extend_from_slice(m);
        }
        for b in &self.bodies {
            flat.extend_from_slice(b);
        }
        flat
    }
}

/// CM-GGSW ciphertext: l*(k+w) rows, each being a CM-GLWE ciphertext.
///
/// Row layout:
///   For each mask index m = 0..k-1:
///     l rows: CM-GLWE encryptions with mu_j * g added to mask[m]
///   For each body index j = 0..w-1:
///     l rows: CM-GLWE encryptions with mu_j * g added to bodies[j]
#[derive(Clone)]
pub struct CmGgswCiphertext {
    pub rows: Vec<CmGlweCiphertext>,
    pub k: usize,
    pub w: usize,
    pub l: usize,
    pub n: usize,
}

impl CmGgswCiphertext {
    pub fn size_bytes(&self) -> usize {
        self.rows.len() * (self.k + self.w) * self.n * 8
    }
}

/// Encrypt zero as a CM-GLWE ciphertext with shared mask.
fn encrypt_cm_glwe_zero(
    sk: &GlweSecretKey,
    w: usize,
    params: &PackedFaceParams,
) -> CmGlweCiphertext {
    let n = params.n;
    let k = params.k;
    let mut rng = rand::thread_rng();

    // Sample shared random mask
    let mask: Vec<Vec<u64>> = (0..k)
        .map(|_| (0..n).map(|_| rng.gen::<u64>()).collect())
        .collect();

    // Compute w bodies: b_j = sum(a_i * s_i) + e_j (encryption of zero)
    let mut inner = vec![0u64; n];
    for i in 0..k {
        let prod = negacyclic_polymul(&mask[i], &sk.polys[i], n);
        inner = poly_add(&inner, &prod);
    }

    let noise_bound = (params.noise_std * (1u64 << 32) as f64) as i64;
    let bodies: Vec<Vec<u64>> = (0..w)
        .map(|_| {
            let mut body = inner.clone();
            for j in 0..n {
                let e: i64 = rng.gen_range(-noise_bound..=noise_bound);
                body[j] = body[j].wrapping_add(e as u64);
            }
            body
        })
        .collect();

    CmGlweCiphertext { mask, bodies, k, w, n }
}

/// Build a CM-GGSW ciphertext from w template polynomials.
///
/// Correct CM-GGSW construction for shared-mask packing:
///
/// The CM-GGSW encrypts w templates (mu_0,...,mu_{w-1}) into a (k+w)*l matrix
/// of CM-GLWE rows (each with k shared mask polys + w body polys).
///
/// For the external product with a standard GLWE query (padded to k+w dims
/// with w-1 zeros), only the first k+1 input components are non-zero.
/// Therefore:
///   - Mask rows (c < k): encode per-slot template info in the BODIES
///     (not the shared mask), specifically -s[c]*mu_s*g_j in bodies[s].
///   - Body row (c = k): encode mu_s*g_j in bodies[s] for ALL slots.
///   - Rows c > k: remain as encryption of zero (dead for GLWE input).
///
/// After ext prod, body slot s decrypts to:
///   sum_c a_c*(-s[c]*mu_s) + b*mu_s = mu_s*(b - <a,s>) = mu_s * msg_query
pub fn build_cm_ggsw(
    sk: &GlweSecretKey,
    templates: &[Vec<u64>],
    params: &PackedFaceParams,
) -> CmGgswCiphertext {
    let k = params.k;
    let w = templates.len();
    let l = params.l;
    let n = params.n;
    let base_log = params.base_log;

    let total_rows = (k + w) * l;
    let mut rows = Vec::with_capacity(total_rows);

    // For each component c = 0..(k+w-1) and level j = 0..l-1:
    for c in 0..(k + w) {
        for j in 0..l {
            let shift = 64 - (j + 1) * base_log;
            let gadget_power = 1u64 << shift;

            // Start with CM-GLWE encryption of zero
            let mut row = encrypt_cm_glwe_zero(sk, w, params);

            if c < k {
                // Mask row c: encode -s_key[c] * mu_s * g_j in bodies[s]
                // for each template slot s independently.
                //
                // This ensures that after the external product, body slot s
                // gets the contribution: a_c * (-s[c] * mu_s), which combined
                // with the body row's mu_s * b gives mu_s * phase(query).
                for slot in 0..w {
                    let mu_times_sc = negacyclic_polymul(
                        &templates[slot], &sk.polys[c], n);
                    let scaled = poly_scalar_mul(gadget_power, &mu_times_sc);
                    for i in 0..n {
                        row.bodies[slot][i] =
                            row.bodies[slot][i].wrapping_sub(scaled[i]);
                    }
                }
            } else if c == k {
                // First body row: add mu_s * g_j to bodies[s] for ALL slots.
                // This is the row multiplied by G^{-1}(query.body), providing
                // the mu_s * b contribution for every slot s.
                for slot in 0..w {
                    let scaled = poly_scalar_mul(gadget_power, &templates[slot]);
                    row.bodies[slot] = poly_add(&row.bodies[slot], &scaled);
                }
            } else {
                // Rows c = k+1..k+w-1: leave as encryption of zero.
                // These rows are multiplied by G^{-1}(0) = 0 when the input
                // is a standard GLWE (padded with w-1 zeros), so they
                // contribute nothing. They exist for structural compatibility
                // with the (k+w)-dimensional CM-GGSW format.
            }

            rows.push(row);
        }
    }

    CmGgswCiphertext { rows, k, w, l, n }
}

/// CM-GGSW ⊡ CM-GLWE external product.
///
/// Input: CM-GGSW (w templates) and a standard GLWE query
/// Output: CM-GLWE with w inner product results
///
/// One call computes w inner products simultaneously.
pub fn cm_external_product(
    cm_ggsw: &CmGgswCiphertext,
    query_glwe: &crate::glwe::GlweCiphertext,
    params: &PackedFaceParams,
) -> CmGlweCiphertext {
    let k = params.k;
    let w = cm_ggsw.w;
    let l = cm_ggsw.l;
    let n = params.n;
    let base_log = params.base_log;

    // Output CM-GLWE (initialized to zero)
    let mut result = CmGlweCiphertext::zero(k, w, n);

    // Gadget-decompose the input GLWE (k+1 polynomials → (k+1)*l digits)
    let mut decomposed: Vec<Vec<Vec<u64>>> = Vec::new();
    for i in 0..k {
        decomposed.push(gadget_decompose(&query_glwe.mask[i], n, l, base_log));
    }
    decomposed.push(gadget_decompose(&query_glwe.body, n, l, base_log));

    // Note: The input is a standard GLWE (k+1 polys), but the CM-GGSW has
    // (k+w) rows per level. We extend the decomposition with zeros for the
    // w extra components, or equivalently, only iterate over the first (k+1)
    // input components.

    // For CM external product, we need to decompose the FULL (k+w) dimensional
    // input. Since the input query is a standard GLWE (k+1 polys), we pad
    // with zeros for the w-1 extra body slots.
    for _ in 0..(w - 1) {
        let zero_poly = vec![0u64; n];
        decomposed.push(gadget_decompose(&zero_poly, n, l, base_log));
    }

    // Matrix-vector product: result += sum_{c,j} decomposed[c][j] * cm_ggsw.rows[c*l+j]
    for c in 0..(k + w) {
        for j in 0..l {
            let row_idx = c * l + j;
            if row_idx >= cm_ggsw.rows.len() {
                continue;
            }
            let digit = &decomposed[c][j];
            let ggsw_row = &cm_ggsw.rows[row_idx];

            // Multiply digit with each polynomial of the CM-GLWE row
            for m in 0..k {
                let prod = negacyclic_polymul(digit, &ggsw_row.mask[m], n);
                result.mask[m] = poly_add(&result.mask[m], &prod);
            }
            for s in 0..w {
                let prod = negacyclic_polymul(digit, &ggsw_row.bodies[s], n);
                result.bodies[s] = poly_add(&result.bodies[s], &prod);
            }
        }
    }

    result
}

// ═══════════════════════════════════════════════════════════════
// Fourier-domain cached external product (10x faster)
// ═══════════════════════════════════════════════════════════════

use crate::poly::{FourierPoly, to_fourier, from_fourier, fourier_zero, fourier_pointwise_mul_acc};

/// CM-GGSW in the Fourier domain. Pre-FFT all polynomials offline.
/// Online external product does only pointwise ops + (k+w) IFFTs.
pub struct FourierCmGgsw {
    /// rows[row_idx] = (mask_fourier[0..k], bodies_fourier[0..w])
    pub rows: Vec<(Vec<FourierPoly>, Vec<FourierPoly>)>,
    pub k: usize,
    pub w: usize,
    pub l: usize,
    pub n: usize,
}

/// Offline: convert CM-GGSW to Fourier domain. Done once per gallery batch.
pub fn cm_ggsw_to_fourier(ggsw: &CmGgswCiphertext) -> FourierCmGgsw {
    let rows = ggsw.rows.iter().map(|row| {
        let mask_f: Vec<FourierPoly> = row.mask.iter()
            .map(|p| to_fourier(p, ggsw.n)).collect();
        let bodies_f: Vec<FourierPoly> = row.bodies.iter()
            .map(|p| to_fourier(p, ggsw.n)).collect();
        (mask_f, bodies_f)
    }).collect();
    FourierCmGgsw { rows, k: ggsw.k, w: ggsw.w, l: ggsw.l, n: ggsw.n }
}

/// Precomputed query decomposition in Fourier domain.
/// Computed ONCE per query, reused across ALL gallery batches.
pub struct FourierQueryDecomp {
    /// decomposed_fourier[c][j] = FFT(gadget_decompose(query[c])[j])
    pub digits: Vec<Vec<FourierPoly>>,
}

/// Pre-decompose + FFT a GLWE query for use with CM-GGSW.
/// This is done ONCE per query; the result is used for every batch.
pub fn precompute_query_decomp_cm(
    query_glwe: &crate::glwe::GlweCiphertext,
    params: &PackedFaceParams,
    w: usize,
) -> FourierQueryDecomp {
    let k = params.k;
    let l = params.l;
    let n = params.n;
    let base_log = params.base_log;

    let mut decomposed_raw: Vec<Vec<Vec<u64>>> = Vec::new();
    for i in 0..k {
        decomposed_raw.push(gadget_decompose(&query_glwe.mask[i], n, l, base_log));
    }
    decomposed_raw.push(gadget_decompose(&query_glwe.body, n, l, base_log));
    for _ in 0..(w - 1) {
        decomposed_raw.push(gadget_decompose(&vec![0u64; n], n, l, base_log));
    }

    let digits = decomposed_raw.iter()
        .map(|levels| levels.iter().map(|p| to_fourier(p, n)).collect())
        .collect();

    FourierQueryDecomp { digits }
}

/// Fourier-domain CM external product with PRECOMPUTED query decomposition.
///
/// This is the fastest path:
///   - Gallery: pre-FFT'd offline (FourierCmGgsw)
///   - Query:   pre-decomposed + pre-FFT'd once (FourierQueryDecomp)
///   - Per batch: ONLY pointwise accumulate + (k+w) IFFTs
///
/// FFT count per batch: 0 forward + (k+w) inverse = 7 IFFTs only.
pub fn cm_external_product_fourier_cached(
    fourier_ggsw: &FourierCmGgsw,
    query_decomp: &FourierQueryDecomp,
    params: &PackedFaceParams,
) -> CmGlweCiphertext {
    let k = params.k;
    let w = fourier_ggsw.w;
    let l = fourier_ggsw.l;
    let n = params.n;

    let mut acc_mask: Vec<FourierPoly> = (0..k).map(|_| fourier_zero(n)).collect();
    let mut acc_bodies: Vec<FourierPoly> = (0..w).map(|_| fourier_zero(n)).collect();

    for c in 0..(k + w) {
        for j in 0..l {
            let row_idx = c * l + j;
            if row_idx >= fourier_ggsw.rows.len() { continue; }
            let digit_f = &query_decomp.digits[c][j];
            let (ref row_mask_f, ref row_bodies_f) = fourier_ggsw.rows[row_idx];

            for m in 0..k {
                fourier_pointwise_mul_acc(&mut acc_mask[m], digit_f, &row_mask_f[m]);
            }
            for s in 0..w {
                fourier_pointwise_mul_acc(&mut acc_bodies[s], digit_f, &row_bodies_f[s]);
            }
        }
    }

    let mask: Vec<Vec<u64>> = acc_mask.iter().map(|f| from_fourier(f)).collect();
    let bodies: Vec<Vec<u64>> = acc_bodies.iter().map(|f| from_fourier(f)).collect();

    CmGlweCiphertext { mask, bodies, k, w, n }
}

/// Original Fourier external product (decomposes query internally).
/// Kept for API compatibility when query decomp is not pre-cached.
pub fn cm_external_product_fourier(
    fourier_ggsw: &FourierCmGgsw,
    query_glwe: &crate::glwe::GlweCiphertext,
    params: &PackedFaceParams,
) -> CmGlweCiphertext {
    let query_decomp = precompute_query_decomp_cm(query_glwe, params, fourier_ggsw.w);
    cm_external_product_fourier_cached(fourier_ggsw, &query_decomp, params)
}

/// Extract w individual cosine similarity scores from a CM-GLWE result.
///
/// After the external product, each body slot s contains an encrypted
/// polynomial whose constant term ≈ delta * scale² * <template_s, query>.
/// We decrypt (phase = body - <mask,s>) and decode by dividing by
/// delta * scale² to obtain the cosine similarity.
pub fn extract_cm_scores(
    cm_ct: &CmGlweCiphertext,
    sk: &GlweSecretKey,
    params: &PackedFaceParams,
) -> Vec<f64> {
    let n = params.n;
    let delta = params.delta();
    let scale_sq = params.scale * params.scale;

    // Compute shared inner product: sum(mask[i] * s_i)
    let mut mask_inner = vec![0u64; n];
    for i in 0..cm_ct.k {
        let prod = negacyclic_polymul(&cm_ct.mask[i], &sk.polys[i], n);
        mask_inner = poly_add(&mask_inner, &prod);
    }

    // For each body slot, compute phase and decode as cosine similarity
    cm_ct.bodies.iter().map(|body| {
        let mut phase = vec![0u64; n];
        for j in 0..n {
            phase[j] = body[j].wrapping_sub(mask_inner[j]);
        }
        // Decode constant term: phase / (delta * scale²) = cosine_similarity
        let signed = phase[0] as i64;
        signed as f64 / (delta as f64 * scale_sq)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glwe::{GlweSecretKey, encode_feature, encrypt_glwe, twist_query};

    #[test]
    fn test_cm_ggsw_batch_inner_product() {
        let params = PackedFaceParams {
            k: 1,
            n: 16,
            l: 2,
            base_log: 16,
            w: 2,
            scale: 50.0,
            noise_std: 1e-15,
            ..PackedFaceParams::default()
        };

        let sk = GlweSecretKey::generate(&params);

        // Create 2 templates and a query
        let t1: Vec<f64> = (0..params.n).map(|i| if i == 0 { 0.8 } else { 0.0 }).collect();
        let t2: Vec<f64> = (0..params.n).map(|i| if i == 0 { 0.3 } else { 0.0 }).collect();
        let q: Vec<f64> = (0..params.n).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();

        // Expected inner products: t1·q = 0.8, t2·q = 0.3
        let template_polys: Vec<Vec<u64>> = vec![
            encode_feature(&t1, params.scale, params.n),
            encode_feature(&t2, params.scale, params.n),
        ];

        let twisted = twist_query(&q, params.n);
        let query_poly = encode_feature(&twisted, params.scale, params.n);
        let query_ct = encrypt_glwe(&sk, &query_poly, &params);

        let cm_ggsw = build_cm_ggsw(&sk, &template_polys, &params);
        let cm_result = cm_external_product(&cm_ggsw, &query_ct, &params);
        // extract_cm_scores now returns cosine similarity directly
        let scores = extract_cm_scores(&cm_result, &sk, &params);

        println!("Score 0 (expected ~0.8): {:.4}", scores[0]);
        println!("Score 1 (expected ~0.3): {:.4}", scores[1]);

        // Verify within noise tolerance
        assert!((scores[0] - 0.8).abs() < 0.1, "Score 0: {}", scores[0]);
        assert!((scores[1] - 0.3).abs() < 0.1, "Score 1: {}", scores[1]);
    }
}
