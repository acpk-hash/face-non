//! Mat-MGSW: Squared-Gadget External Product (Strategy II).
//!
//! Reference: Wang et al., "Accelerating FHEW-like Bootstrapping via New
//! Configurations of the Underlying Cryptosystems".
//! C++ reference: /xzy/0329project/mbfhe-mb/src/libtfhe/tgsw-fft-operations.cpp
//!
//! Key differences from CM-GGSW (Strategy I):
//! - (k+r) × (k+r) **square** matrix (vs CM-GGSW's l*(k+w) × (k+w) rectangle)
//! - **No gadget decomposition G^{-1}**: uses scale-based product C * c * (Q/T)
//! - Effectively l=1 (single decomposition level)
//! - Noise does NOT contain B_g^2 factor (no decomposition → no rounding noise)
//! - Requires T > Q^2/Delta for rounding correctness
//!
//! Cost per-candidate: (k+r)^2 / r mults, 2*(k+r)/r FFTs
//! vs CM-GGSW:         l*(k+w)^2 / w mults, (l+1)*(k+w)/w FFTs
//!
//! Crossover at w* = (l-1)*k + l.

use rand::Rng;
use crate::params::PackedFaceParams;
use crate::poly::{poly_add, poly_scalar_mul, negacyclic_polymul, gadget_decompose};
use crate::glwe::GlweSecretKey;

/// Mat-MGSW ciphertext: (k+r) × (k+r) square matrix of polynomials.
///
/// Following the mbfhe-mb implementation (matrixTGswSymEncryptInt):
/// The matrix is a MLWE encryption of the message matrix
/// M = diag(m_1, ..., m_r) embedded into a (k+r) × (k+r) structure.
///
/// Row layout (from matrixTGswAddMuIntH in tgsw-functions.cpp:140-169):
///   Rows 0..k-1: mask rows, encode -m_j * s_{row} for each slot j
///   Rows k..k+r-1: body rows, encode m_j on the diagonal
///
/// All rows start as MLWE encryptions of zero (shared structure).
#[derive(Clone)]
pub struct MatMgswCiphertext {
    /// (k+r) rows, each row has (k+r) polynomials
    /// Layout per row: [body_0, ..., body_{r-1}, mask_0, ..., mask_{k-1}]
    pub rows: Vec<Vec<Vec<u64>>>,
    pub k: usize,
    pub r: usize,
    pub n: usize,
}

impl MatMgswCiphertext {
    pub fn size_bytes(&self) -> usize {
        let dim = self.k + self.r;
        dim * dim * self.n * 8
    }

    /// Number of polynomial multiplications for one external product.
    /// This is (k+r)^2 — no factor of l.
    pub fn ext_prod_poly_muls(&self) -> usize {
        let dim = self.k + self.r;
        dim * dim
    }
}

/// Vec-MLWE ciphertext (input/output for Mat-MGSW external product).
///
/// Structure follows PVW08 multi-bit variant from mbfhe-mb:
///   c = (b_0, ..., b_{r-1}, a_0, ..., a_{k-1})
///   where b_j = <a, s> + Delta * m_j + e_j
///
/// All r bodies share the same mask a = (a_0, ..., a_{k-1}).
#[derive(Clone)]
pub struct VecMlweCiphertext {
    /// r body polynomials (message + noise + mask*secret)
    pub bodies: Vec<Vec<u64>>,
    /// k mask polynomials (shared across all r slots)
    pub mask: Vec<Vec<u64>>,
    pub k: usize,
    pub r: usize,
    pub n: usize,
}

impl VecMlweCiphertext {
    pub fn zero(k: usize, r: usize, n: usize) -> Self {
        Self {
            bodies: vec![vec![0u64; n]; r],
            mask: vec![vec![0u64; n]; k],
            k, r, n,
        }
    }

    pub fn size_bytes(&self) -> usize {
        (self.k + self.r) * self.n * 8
    }

    /// Flatten: [body_0, ..., body_{r-1}, mask_0, ..., mask_{k-1}]
    pub fn as_flat(&self) -> Vec<Vec<u64>> {
        let mut flat = Vec::with_capacity(self.k + self.r);
        for b in &self.bodies { flat.push(b.clone()); }
        for a in &self.mask { flat.push(a.clone()); }
        flat
    }
}

/// Encrypt zero as a Vec-MLWE ciphertext (shared mask, r bodies).
fn encrypt_vec_mlwe_zero(
    sk: &GlweSecretKey,
    r: usize,
    params: &PackedFaceParams,
) -> VecMlweCiphertext {
    let n = params.n;
    let k = params.k;
    let mut rng = rand::thread_rng();
    let noise_bound = (params.noise_std * (1u64 << 32) as f64) as i64;

    // Random mask
    let mask: Vec<Vec<u64>> = (0..k)
        .map(|_| (0..n).map(|_| rng.gen::<u64>()).collect())
        .collect();

    // Compute <a, s>
    let mut as_inner = vec![0u64; n];
    for i in 0..k {
        let prod = negacyclic_polymul(&mask[i], &sk.polys[i], n);
        as_inner = poly_add(&as_inner, &prod);
    }

    // r bodies: b_j = <a, s> + e_j
    let bodies: Vec<Vec<u64>> = (0..r)
        .map(|_| {
            let mut body = as_inner.clone();
            for j in 0..n {
                let e: i64 = rng.gen_range(-noise_bound..=noise_bound);
                body[j] = body[j].wrapping_add(e as u64);
            }
            body
        })
        .collect();

    VecMlweCiphertext { bodies, mask, k, r, n }
}

/// Build a Mat-MGSW ciphertext from r template polynomials.
///
/// Following matrixTGswAddMuIntH (tgsw-functions.cpp:140-169):
/// 1. Start each row as encryption of zero
/// 2. For body rows (k..k+r-1): add m_j * h to the diagonal position
/// 3. For mask rows (0..k-1): add -m_j * s[row] * h to body[j] position
///
/// Here h = gadget power = 2^(64 - base_log) for l=1.
pub fn build_mat_mgsw(
    sk: &GlweSecretKey,
    templates: &[Vec<u64>],
    params: &PackedFaceParams,
) -> MatMgswCiphertext {
    let k = params.k;
    let r = templates.len();
    let n = params.n;
    let dim = k + r;

    // Gadget power h for l=1: h = 2^(64 - base_log)
    let h: u64 = 1u64 << (64 - params.base_log);

    let mut rows = Vec::with_capacity(dim);

    for row_idx in 0..dim {
        // Start with encryption of zero (k+r polynomials)
        let enc_zero = encrypt_vec_mlwe_zero(sk, r, params);
        let mut row_polys: Vec<Vec<u64>> = Vec::with_capacity(dim);

        // First r polynomials: body slots
        for j in 0..r {
            let mut poly = enc_zero.bodies[j].clone();

            if row_idx < k {
                // Mask row: add -m_j * s[row_idx] * h
                // (from matrixTGswAddMuIntH: messages[ii] = mult * (-key[i][ii]))
                let ms = negacyclic_polymul(&templates[j], &sk.polys[row_idx], n);
                let scaled = poly_scalar_mul(h, &ms);
                // Subtract (add negation)
                for i in 0..n {
                    poly[i] = poly[i].wrapping_sub(scaled[i]);
                }
            } else {
                // Body row k+slot_idx: add m_j * h on the diagonal
                let slot_idx = row_idx - k;
                if slot_idx == j {
                    let scaled = poly_scalar_mul(h, &templates[j]);
                    poly = poly_add(&poly, &scaled);
                }
            }
            row_polys.push(poly);
        }

        // Last k polynomials: mask
        for i in 0..k {
            row_polys.push(enc_zero.mask[i].clone());
        }

        rows.push(row_polys);
    }

    MatMgswCiphertext { rows, k, r, n }
}

/// Mat-MGSW scale-based external product.
///
/// Following matrixTGswFFTExternMulToTLwe (tgsw-fft-operations.cpp:118-152):
///
/// Algorithm (no gadget decomposition for l=1):
///   1. Decompose the input Vec-MLWE (k+r polynomials) into digits
///   2. Matrix-vector multiply: result[i] = sum_j rows[i][j] * decomposed[j]
///   3. (For l>1: rescale by Q/T. For l=1: decomposition serves this role)
///
/// Cost: (k+r)^2 polynomial multiplications.
pub fn mat_external_product(
    mat_mgsw: &MatMgswCiphertext,
    input: &VecMlweCiphertext,
    params: &PackedFaceParams,
) -> VecMlweCiphertext {
    let k = params.k;
    let r = mat_mgsw.r;
    let n = params.n;
    let dim = k + r;
    let base_log = params.base_log;
    // For Mat-MGSW, effective l=1 (single decomposition level)
    let l_eff = 1;

    // Flatten input: [body_0, ..., body_{r-1}, mask_0, ..., mask_{k-1}]
    let input_flat = input.as_flat();

    // Step 1: Gadget decompose each input polynomial (l=1 level)
    // Following tGswTorus32PolynomialDecompH from tgsw-functions.cpp:367
    let mut decomposed: Vec<Vec<u64>> = Vec::with_capacity(dim);
    for poly in &input_flat {
        let levels = gadget_decompose(poly, n, l_eff, base_log);
        decomposed.push(levels[0].clone()); // l=1, take only first level
    }

    // Step 2: Matrix-vector product
    // result[i] = sum_j mat[i][j] * decomposed[j]
    let mut result_flat: Vec<Vec<u64>> = vec![vec![0u64; n]; dim];
    for i in 0..dim {
        for j in 0..dim {
            let prod = negacyclic_polymul(&mat_mgsw.rows[i][j], &decomposed[j], n);
            result_flat[i] = poly_add(&result_flat[i], &prod);
        }
    }

    // Split back: first r = bodies, last k = mask
    let bodies = result_flat[..r].to_vec();
    let mask = result_flat[r..].to_vec();

    VecMlweCiphertext { bodies, mask, k, r, n }
}

// ═══════════════════════════════════════════════════════════════
// Fourier-domain cached Mat-MGSW external product
// ═══════════════════════════════════════════════════════════════

use crate::poly::{FourierPoly, to_fourier, from_fourier, fourier_zero, fourier_pointwise_mul_acc};

/// Mat-MGSW in Fourier domain.
pub struct FourierMatMgsw {
    /// rows[i][j] = FFT(mat.rows[i][j])
    pub rows: Vec<Vec<FourierPoly>>,
    pub k: usize,
    pub r: usize,
    pub n: usize,
}

/// Offline: convert Mat-MGSW to Fourier domain.
pub fn mat_mgsw_to_fourier(mat: &MatMgswCiphertext) -> FourierMatMgsw {
    let rows = mat.rows.iter().map(|row| {
        row.iter().map(|p| to_fourier(p, mat.n)).collect()
    }).collect();
    FourierMatMgsw { rows, k: mat.k, r: mat.r, n: mat.n }
}

/// Precomputed query decomposition for Mat-MGSW.
pub struct FourierMatQueryDecomp {
    pub digits: Vec<FourierPoly>,
}

/// Pre-decompose + FFT a VecMLWE input for use with Mat-MGSW.
pub fn precompute_query_decomp_mat(
    input: &VecMlweCiphertext,
    params: &PackedFaceParams,
) -> FourierMatQueryDecomp {
    let n = params.n;
    let base_log = params.base_log;
    let input_flat = input.as_flat();
    let digits = input_flat.iter()
        .map(|poly| {
            let levels = gadget_decompose(poly, n, 1, base_log);
            to_fourier(&levels[0], n)
        }).collect();
    FourierMatQueryDecomp { digits }
}

/// Fourier Mat-MGSW with PRECOMPUTED query decomposition.
/// Per batch: ONLY pointwise accumulate + dim IFFTs. Zero forward FFTs.
pub fn mat_external_product_fourier_cached(
    fourier_mat: &FourierMatMgsw,
    query_decomp: &FourierMatQueryDecomp,
    params: &PackedFaceParams,
) -> VecMlweCiphertext {
    let k = params.k;
    let r = fourier_mat.r;
    let n = params.n;
    let dim = k + r;

    let mut acc: Vec<FourierPoly> = (0..dim).map(|_| fourier_zero(n)).collect();
    for i in 0..dim {
        for j in 0..dim {
            fourier_pointwise_mul_acc(&mut acc[i], &fourier_mat.rows[i][j], &query_decomp.digits[j]);
        }
    }

    let result_flat: Vec<Vec<u64>> = acc.iter().map(|f| from_fourier(f)).collect();
    let bodies = result_flat[..r].to_vec();
    let mask = result_flat[r..].to_vec();
    VecMlweCiphertext { bodies, mask, k, r, n }
}

/// Original Fourier Mat external product (decomposes query internally).
pub fn mat_external_product_fourier(
    fourier_mat: &FourierMatMgsw,
    input: &VecMlweCiphertext,
    params: &PackedFaceParams,
) -> VecMlweCiphertext {
    let query_decomp = precompute_query_decomp_mat(input, params);
    mat_external_product_fourier_cached(fourier_mat, &query_decomp, params)
}

/// Extract scores from Vec-MLWE after Mat-MGSW external product.
///
/// The external product constant term ≈ delta * scale² * <template, query>
/// (same as CM-GGSW, because both template and query were encoded with `scale`).
/// Divide by (delta * scale²) to recover cosine similarity.
pub fn extract_mat_scores(
    ct: &VecMlweCiphertext,
    sk: &GlweSecretKey,
    params: &PackedFaceParams,
) -> Vec<f64> {
    let n = params.n;
    let delta = params.delta();
    let scale_sq = params.scale * params.scale;

    // Compute <mask, secret>
    let mut mask_inner = vec![0u64; n];
    for i in 0..ct.k {
        let prod = negacyclic_polymul(&ct.mask[i], &sk.polys[i], n);
        mask_inner = poly_add(&mask_inner, &prod);
    }

    // For each body: phase = body - <mask, secret>, decode constant term
    ct.bodies.iter().map(|body| {
        let phase_0 = body[0].wrapping_sub(mask_inner[0]);
        let signed = phase_0 as i64;
        signed as f64 / (delta as f64 * scale_sq)
    }).collect()
}

/// Per-candidate amortised cost of Mat-MGSW.
/// Mults: (k+r)^2 / r     (no l factor)
/// FFTs:  2*(k+r) / r
pub fn mat_per_candidate_cost(k: usize, r: usize) -> (f64, f64) {
    let dim = (k + r) as f64;
    (dim * dim / r as f64, 2.0 * dim / r as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mat_mgsw_size() {
        let params = PackedFaceParams::default(); // k=3, w=4
        // Mat-MGSW: (k+r)^2 = 49 polys (for r=4)
        // CM-GGSW:  l*(k+w)^2 = 2*49 = 98 polys
        let mat_polys = (params.k + params.w) * (params.k + params.w);
        let cm_polys = params.l * (params.k + params.w) * (params.k + params.w);
        println!("Mat-MGSW polys: {} (l=1)", mat_polys);
        println!("CM-GGSW polys:  {} (l={})", cm_polys, params.l);
        println!("Ratio: {:.2}x", cm_polys as f64 / mat_polys as f64);
        assert!(mat_polys < cm_polys, "Mat-MGSW should use fewer polys than CM-GGSW");
    }
}
