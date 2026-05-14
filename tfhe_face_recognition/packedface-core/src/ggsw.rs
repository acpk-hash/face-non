//! Standard GGSW encryption and external product.
//!
//! A GGSW ciphertext encrypting mu is a matrix of (k+1) * l rows,
//! each row being a GLWE ciphertext (encryption of zero + gadget * mu).
//!
//! External product: GGSW(mu1) ⊡ GLWE(mu2) → GLWE(mu1 * mu2)

use crate::params::PackedFaceParams;
use crate::poly::{poly_add, poly_scalar_mul, gadget_decompose, negacyclic_polymul};
use crate::glwe::{GlweSecretKey, GlweCiphertext, encrypt_glwe_zero};

/// Standard GGSW ciphertext: l*(k+1) rows of GLWE ciphertexts.
///
/// Row layout (following the standard GGSW construction):
///   For each mask index m = 0..k-1:
///     l rows encrypting -s_m * mu * g_j (j = 0..l-1)
///   For the body:
///     l rows encrypting mu * g_j
///
/// where g_j = B^(l-1-j) * q / B^l (gadget powers at MSB positions)
#[derive(Clone)]
pub struct GgswCiphertext {
    /// Flattened rows: each row is a GLWE ciphertext (k+1 polynomials)
    pub rows: Vec<GlweCiphertext>,
    pub k: usize,
    pub l: usize,
    pub n: usize,
}

impl GgswCiphertext {
    pub fn size_bytes(&self) -> usize {
        self.rows.len() * (self.k + 1) * self.n * 8
    }
}

/// Encrypt a message polynomial as a GGSW ciphertext.
pub fn encrypt_ggsw(
    sk: &GlweSecretKey,
    msg: &[u64],
    params: &PackedFaceParams,
) -> GgswCiphertext {
    let k = params.k;
    let l = params.l;
    let n = params.n;
    let base_log = params.base_log;

    let total_rows = (k + 1) * l;
    let mut rows = Vec::with_capacity(total_rows);

    // For each component index c = 0..k (mask indices 0..k-1, then body)
    for c in 0..=k {
        for j in 0..l {
            // Gadget power: g_j = B^(l-1-j) placed at MSB position
            // Shift = 64 - (j+1) * base_log
            let shift = 64 - (j + 1) * base_log;
            let gadget_power = 1u64 << shift;

            // Start with encryption of zero
            let mut row = encrypt_glwe_zero(sk, params);

            // Add gadget * mu to the c-th polynomial
            // For c < k: add to mask[c] with -s_c * mu * g_j
            // For c = k: add to body with mu * g_j
            let scaled_msg = poly_scalar_mul(gadget_power, msg);

            if c < k {
                // Add -s_c * mu * g_j to the c-th mask polynomial
                // Actually: the standard GGSW adds mu*g to specific columns
                // Row (c*l + j) adds mu * g_j to column c of the GLWE
                for i in 0..n {
                    row.mask[c][i] = row.mask[c][i].wrapping_add(scaled_msg[i]);
                }
            } else {
                // Add mu * g_j to the body
                for i in 0..n {
                    row.body[i] = row.body[i].wrapping_add(scaled_msg[i]);
                }
            }

            rows.push(row);
        }
    }

    GgswCiphertext { rows, k, l, n }
}

/// Standard GGSW ⊡ GLWE external product.
///
/// Given GGSW(mu1) and GLWE(mu2), computes GLWE(mu1 * mu2).
///
/// Algorithm:
/// 1. Gadget-decompose each polynomial of the input GLWE into l digits
/// 2. Multiply decomposed digits with corresponding GGSW rows
/// 3. Sum all contributions
pub fn external_product(
    ggsw: &GgswCiphertext,
    glwe: &GlweCiphertext,
    params: &PackedFaceParams,
) -> GlweCiphertext {
    let k = params.k;
    let l = params.l;
    let n = params.n;
    let base_log = params.base_log;

    // Output GLWE ciphertext (initialized to zero)
    let mut result = GlweCiphertext::zero(k, n);

    // Gadget-decompose each of the (k+1) input polynomials
    let mut decomposed_polys: Vec<Vec<Vec<u64>>> = Vec::new();

    // Decompose mask polynomials
    for i in 0..k {
        decomposed_polys.push(gadget_decompose(&glwe.mask[i], n, l, base_log));
    }
    // Decompose body
    decomposed_polys.push(gadget_decompose(&glwe.body, n, l, base_log));

    // For each component c = 0..k and level j = 0..l-1:
    //   result += decomposed[c][j] * ggsw.rows[c*l + j]
    for c in 0..=k {
        for j in 0..l {
            let row_idx = c * l + j;
            let digit = &decomposed_polys[c][j];
            let ggsw_row = &ggsw.rows[row_idx];

            // Multiply digit polynomial with each polynomial of the GGSW row
            for m in 0..k {
                let prod = negacyclic_polymul(digit, &ggsw_row.mask[m], n);
                result.mask[m] = poly_add(&result.mask[m], &prod);
            }
            let prod_body = negacyclic_polymul(digit, &ggsw_row.body, n);
            result.body = poly_add(&result.body, &prod_body);
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ggsw_external_product() {
        let params = PackedFaceParams {
            k: 1,
            n: 16,
            l: 2,
            base_log: 16,
            scale: 10.0,  // small scale for integer test (delta = q/200, large headroom)
            noise_std: 1e-15,
            ..PackedFaceParams::default()
        };

        let sk = GlweSecretKey::generate(&params);

        // Encrypt msg1 in GGSW, msg2 in GLWE
        let mut msg1 = vec![0u64; params.n];
        msg1[0] = 3; // constant polynomial = 3

        let mut msg2 = vec![0u64; params.n];
        msg2[0] = 5; // constant polynomial = 5

        let ggsw = encrypt_ggsw(&sk, &msg1, &params);
        let glwe = crate::glwe::encrypt_glwe(&sk, &msg2, &params);

        // External product should give GLWE(3 * 5) = GLWE(15)
        let result = external_product(&ggsw, &glwe, &params);
        let decrypted = crate::glwe::decrypt_glwe(&sk, &result, &params);

        // The constant term should be 15 (within noise tolerance)
        assert!(
            (decrypted[0] - 15).abs() <= 1,
            "Expected ~15, got {}",
            decrypted[0]
        );
    }
}
