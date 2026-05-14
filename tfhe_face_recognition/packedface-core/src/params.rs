use serde::{Deserialize, Serialize};

/// Parameters for the PackedFace CM-GGSW face matching protocol.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackedFaceParams {
    /// GLWE dimension (number of mask polynomials)
    pub k: usize,
    /// Polynomial ring degree N (must be power of 2, matches feature dim)
    pub n: usize,
    /// Gadget decomposition levels
    pub l: usize,
    /// Gadget decomposition base log (base = 2^base_log)
    pub base_log: usize,
    /// CM packing width (templates per CM-GGSW ciphertext)
    pub w: usize,
    /// Feature quantization scale
    pub scale: f64,
    /// Similarity threshold for face matching
    pub threshold: f64,
    /// Gaussian noise standard deviation for GLWE encryption
    pub noise_std: f64,
    /// K-Means cluster count
    pub kmeans_k: usize,
    /// K-Means routing depth (top-T clusters)
    pub kmeans_t: usize,
}

impl Default for PackedFaceParams {
    fn default() -> Self {
        Self {
            k: 3,
            n: 512,
            l: 2,
            base_log: 16,
            w: 4,
            scale: 200.0,
            threshold: 0.7,
            noise_std: 3.2e-11,
            kmeans_k: 100,
            kmeans_t: 3,
        }
    }
}

impl PackedFaceParams {
    /// Ciphertext modulus (use 64-bit native for simplicity)
    pub fn q(&self) -> u64 {
        u64::MAX
    }

    /// Gadget base B = 2^base_log
    pub fn gadget_base(&self) -> u64 {
        1u64 << self.base_log
    }

    /// Delta = floor(q / (2 * scale²)) for message encoding.
    ///
    /// In face matching, GGSW encrypts a template polynomial with coefficients
    /// up to `scale`, and GLWE encrypts a query polynomial with coefficients
    /// up to `scale`. After the external product, the result message is the
    /// negacyclic product of the two, with coefficients up to `scale²`.
    /// Delta must accommodate the full product range: `delta * scale² ≤ q/2`.
    pub fn delta(&self) -> u64 {
        (self.q() as f64 / (2.0 * self.scale * self.scale)) as u64
    }

    /// Standard GGSW size: (k+1)^2 * l polynomials
    pub fn std_ggsw_poly_count(&self) -> usize {
        (self.k + 1) * (self.k + 1) * self.l
    }

    /// CM-GGSW size: (k+w) * (k+w) * l polynomials (for w packed templates)
    pub fn cm_ggsw_poly_count(&self) -> usize {
        (self.k + self.w) * (self.k + self.w) * self.l
    }

    /// Standard GGSW FMA groups for w templates: w * (k+1)^2 * l
    pub fn std_fma_groups(&self, w: usize) -> usize {
        w * (self.k + 1) * (self.k + 1) * self.l
    }

    /// CM-GGSW FMA groups for w templates: (k+w)^2 * l (one call)
    pub fn cm_fma_groups(&self) -> usize {
        (self.k + self.w) * (self.k + self.w) * self.l
    }

    /// GLWE ciphertext size in bytes: (k+1) * N * 8
    pub fn glwe_bytes(&self) -> usize {
        (self.k + 1) * self.n * 8
    }

    /// CM-GLWE ciphertext size in bytes: (k+w) * N * 8
    pub fn cm_glwe_bytes(&self) -> usize {
        (self.k + self.w) * self.n * 8
    }

    /// Standard GGSW ciphertext size in bytes
    pub fn ggsw_bytes(&self) -> usize {
        self.std_ggsw_poly_count() * self.n * 8
    }

    /// CM-GGSW ciphertext size in bytes
    pub fn cm_ggsw_bytes(&self) -> usize {
        self.cm_ggsw_poly_count() * self.n * 8
    }
}
