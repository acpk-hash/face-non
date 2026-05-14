//! GLWE (General Learning With Errors) encryption in Z_q[X]/(X^N+1).
//!
//! A GLWE ciphertext encrypting message polynomial mu under secret key s = (s_1, ..., s_k) is:
//!   ct = (a_1, ..., a_k, b) where b = sum(a_i * s_i) + Delta * mu + e

use rand::Rng;
use rand_distr::{Distribution, Normal};
use crate::params::PackedFaceParams;
use crate::poly::{poly_add, poly_sub, negacyclic_polymul};

/// GLWE secret key: k polynomials in Z_q[X]/(X^N+1) with binary coefficients.
#[derive(Clone)]
pub struct GlweSecretKey {
    pub polys: Vec<Vec<u64>>,
    pub k: usize,
    pub n: usize,
}

impl GlweSecretKey {
    /// Generate a binary GLWE secret key.
    pub fn generate(params: &PackedFaceParams) -> Self {
        let mut rng = rand::thread_rng();
        let polys: Vec<Vec<u64>> = (0..params.k)
            .map(|_| (0..params.n).map(|_| rng.gen_range(0..2)).collect())
            .collect();
        Self { polys, k: params.k, n: params.n }
    }
}

/// GLWE ciphertext: (a_1, ..., a_k, b) — (k+1) polynomials of degree N.
#[derive(Clone)]
pub struct GlweCiphertext {
    /// Mask polynomials a_1, ..., a_k
    pub mask: Vec<Vec<u64>>,
    /// Body polynomial b = sum(a_i * s_i) + Delta * mu + e
    pub body: Vec<u64>,
    pub k: usize,
    pub n: usize,
}

impl GlweCiphertext {
    /// Create a zero ciphertext (all polynomials are zero).
    pub fn zero(k: usize, n: usize) -> Self {
        Self {
            mask: vec![vec![0u64; n]; k],
            body: vec![0u64; n],
            k, n,
        }
    }

    /// Flatten to a single vector of (k+1)*N u64 values.
    pub fn as_flat(&self) -> Vec<u64> {
        let mut flat = Vec::with_capacity((self.k + 1) * self.n);
        for m in &self.mask {
            flat.extend_from_slice(m);
        }
        flat.extend_from_slice(&self.body);
        flat
    }

    /// Reconstruct from a flat vector.
    pub fn from_flat(flat: &[u64], k: usize, n: usize) -> Self {
        let mut mask = Vec::with_capacity(k);
        for i in 0..k {
            mask.push(flat[i * n..(i + 1) * n].to_vec());
        }
        let body = flat[k * n..(k + 1) * n].to_vec();
        Self { mask, body, k, n }
    }

    /// Size in bytes.
    pub fn size_bytes(&self) -> usize {
        (self.k + 1) * self.n * 8
    }
}

/// Encrypt a message polynomial under GLWE.
///
/// ct = (a_1, ..., a_k, b) where:
///   a_i ~ uniform in R_q
///   b = sum(a_i * s_i) + Delta * mu + e
pub fn encrypt_glwe(
    sk: &GlweSecretKey,
    msg: &[u64],
    params: &PackedFaceParams,
) -> GlweCiphertext {
    let n = params.n;
    let k = params.k;
    let delta = params.delta();
    let mut rng = rand::thread_rng();

    // Sample random mask polynomials
    let mask: Vec<Vec<u64>> = (0..k)
        .map(|_| (0..n).map(|_| rng.gen::<u64>()).collect())
        .collect();

    // Compute b = sum(a_i * s_i) + delta * msg + e
    let mut body = vec![0u64; n];
    for i in 0..k {
        let prod = negacyclic_polymul(&mask[i], &sk.polys[i], n);
        body = poly_add(&body, &prod);
    }

    // Add scaled message: delta * msg
    for j in 0..n {
        body[j] = body[j].wrapping_add((delta as i64).wrapping_mul(msg[j] as i64) as u64);
    }

    // Add Gaussian noise: e ~ N(0, noise_std * 2^32) rounded to integer
    let sigma = params.noise_std * (1u64 << 32) as f64;
    let normal = Normal::new(0.0_f64, sigma).expect("valid sigma");
    for j in 0..n {
        let e = normal.sample(&mut rng).round() as i64;
        body[j] = body[j].wrapping_add(e as u64);
    }

    GlweCiphertext { mask, body, k, n }
}

/// Encrypt zero under GLWE (for GGSW rows).
pub fn encrypt_glwe_zero(
    sk: &GlweSecretKey,
    params: &PackedFaceParams,
) -> GlweCiphertext {
    let zero_msg = vec![0u64; params.n];
    encrypt_glwe(sk, &zero_msg, params)
}

/// Decrypt a GLWE ciphertext.
///
/// mu_noisy = b - sum(a_i * s_i)
/// mu = round(mu_noisy / delta)
pub fn decrypt_glwe(
    sk: &GlweSecretKey,
    ct: &GlweCiphertext,
    params: &PackedFaceParams,
) -> Vec<i64> {
    let n = params.n;
    let delta = params.delta();

    // Compute phase: b - sum(a_i * s_i)
    let mut phase = ct.body.clone();
    for i in 0..ct.k {
        let prod = negacyclic_polymul(&ct.mask[i], &sk.polys[i], n);
        phase = poly_sub(&phase, &prod);
    }

    // Decode: round(phase / delta)
    phase.iter().map(|&p| {
        let signed = p as i64;
        // Round to nearest integer of (signed / delta)
        let quotient = signed as f64 / delta as f64;
        quotient.round() as i64
    }).collect()
}

/// Encode a floating-point feature vector into a polynomial for GLWE encryption.
///
/// Quantizes each component: encoded[i] = round(feature[i] * scale)
pub fn encode_feature(feature: &[f64], scale: f64, n: usize) -> Vec<u64> {
    let mut poly = vec![0u64; n];
    for (i, &v) in feature.iter().enumerate().take(n) {
        poly[i] = (v * scale).round() as i64 as u64;
    }
    poly
}

/// Decode a polynomial back to floating-point values.
pub fn decode_feature(poly: &[i64], scale: f64) -> Vec<f64> {
    poly.iter().map(|&v| v as f64 / scale).collect()
}

/// Twist query for negacyclic inner product.
///
/// twisted[0] = query[0]
/// twisted[i] = -query[N-i] for i > 0
///
/// This ensures that the constant term of the negacyclic product
/// equals the standard inner product.
pub fn twist_query(query: &[f64], n: usize) -> Vec<f64> {
    let mut twisted = vec![0.0; n];
    twisted[0] = query[0];
    for i in 1..n {
        twisted[i] = -query[n - i];
    }
    twisted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encrypt_decrypt_roundtrip() {
        let params = PackedFaceParams::default();
        let sk = GlweSecretKey::generate(&params);
        let msg: Vec<u64> = vec![5, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut full_msg = vec![0u64; params.n];
        for (i, &v) in msg.iter().enumerate() {
            full_msg[i] = v;
        }
        let ct = encrypt_glwe(&sk, &full_msg, &params);
        let decrypted = decrypt_glwe(&sk, &ct, &params);
        assert_eq!(decrypted[0], 5);
        assert_eq!(decrypted[1], 3);
    }

    #[test]
    fn test_twist_inner_product() {
        use crate::poly::negacyclic_polymul;
        let n = 8;
        let q = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let t = vec![2.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0];
        // Standard inner product: 1*2 + 2*1 + 3*0 + 4*1 + 7*1 = 15
        let dot: f64 = q.iter().zip(t.iter()).map(|(a, b)| a * b).sum();

        let twisted = twist_query(&q, n);
        // The twist is designed so that the CONSTANT TERM of the
        // negacyclic polynomial product t(X) * twisted_q(X) equals
        // the standard inner product <t, q>.
        let scale = 1000.0;
        let t_poly: Vec<u64> = t.iter().map(|&v| (v * scale).round() as i64 as u64).collect();
        let q_poly: Vec<u64> = twisted.iter().map(|&v| (v * scale).round() as i64 as u64).collect();
        let prod = negacyclic_polymul(&t_poly, &q_poly, n);
        let neg_dot = prod[0] as i64 as f64 / (scale * scale);
        assert!((dot - neg_dot).abs() < 0.01, "dot={dot}, neg_dot={neg_dot}");
    }
}
