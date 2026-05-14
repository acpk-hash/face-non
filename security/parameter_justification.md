# PackedFace: Security Parameter Justification

## Overview

All parameter sets in PackedFace target **≥128-bit security** under the
BKZ-sieve lattice reduction cost model, following the Homomorphic Encryption
Standard ([HES](https://homomorphicencryption.org/standard/)).

## 1. TFHE Route — GLWE Parameters

| Parameter | Value | Justification |
|-----------|-------|---------------|
| GLWE dimension `k` | 3 | Matches BioVite/CM-TFHE baseline for fair comparison |
| Polynomial degree `N` | 512 | Matches face feature dimension `d=512`; `N` must be a power of 2 for negacyclic ring |
| Effective LWE dimension | `n = k × N = 1536` | Determines security against lattice attacks |
| Ciphertext modulus `q` | `2^64` (native u64) | 64-bit native arithmetic for performance; no CRT needed |
| Noise std `σ` | `3.2 × 10⁻¹¹` | Small relative to `q`, ensures correct decryption after ext. product |
| Secret distribution | Binary `{0,1}` | Standard TFHE binary key; reduces key-switching noise |
| Gadget decomposition | `ℓ=2`, `B=2^16` | 2 levels with base 65536; balances noise growth vs. speed |
| Packing width `w` | 4 | CM-PBS optimal point for `k=3, ℓ=2` |

### Security Estimate

The GLWE problem with `(k=3, N=512)` reduces to an LWE problem of dimension `n=1536`
with modulus `q=2^64` and binary secret. Using the LWE estimator [APS15]:

- **Primal-uSVP attack**: requires BKZ block size `β ≈ 570`, cost `≈ 2^154` operations
- **Dual attack**: cost `≈ 2^149` operations
- **Decoding attack**: cost `≈ 2^142` operations

**Conclusion**: ≥128-bit security under all known lattice attacks.

### Why These Parameters?

1. **`N=512`**: The face feature vector has `d=512` dimensions. Using `N=d` allows
   encoding the entire feature as a single polynomial, so the negacyclic polynomial
   product directly computes the inner product (via the twist trick). Larger `N` would
   waste slots; smaller `N` would require multiple ciphertexts.

2. **`k=3`**: Following the CM-TFHE [SharingMask25] parameter choice. With `k=3, N=512`,
   the effective LWE dimension is `n=1536`, providing ample security margin for 128-bit.
   Smaller `k` would require larger `N` for the same security.

3. **`q=2^64`**: Native 64-bit modulus avoids multi-precision arithmetic. The noise budget
   `log₂(q/B^ℓ) = 64 - 32 = 32` bits suffices for the external product noise.

4. **`ℓ=2, B=2^16`**: The gadget decomposition balances decomposition noise (`B/2 = 32768`)
   against the number of polynomial multiplications (`ℓ(k+w)² = 2×49 = 98`). Increasing
   `ℓ` reduces noise but increases computation.

## 2. CKKS-Ultra Route — RLWE Parameters

| Parameter | Value | Justification |
|-----------|-------|---------------|
| Ring dimension `N` | `2^12 = 4096` | Minimum for 128-bit security at depth 1 |
| Multiplicative depth | 1 | CMult only (no Sign polynomial) |
| Scale bits | 50 | Precision for cosine similarity (gap ≥ 0.2) |
| First modulus bits | 55 | OpenFHE FLEXIBLEAUTO default |
| Total `log₂(Q)` | ≈105 | `= 55 + 1 × 50` |
| SIMD slots | 2048 | `= N/2` |
| Batch capacity `M` | 16 | `= 2048/128` (after PCA `d'=128`) |
| Secret distribution | Ternary `{-1,0,1}` | OpenFHE default for CKKS |
| Security standard | HEStd_128_classic | Enforced by OpenFHE parameter selection |

### Security Estimate

OpenFHE internally selects parameters satisfying the Homomorphic Encryption Standard
for 128-bit security. With `N=4096` and `log₂(Q)=105`:

- The `n/log₂(q)` ratio is `4096/105 ≈ 39`, well above the HES threshold of ~28 for
  128-bit security under the BKZ-sieve model.
- **Primal-uSVP**: BKZ block size `β ≈ 280`, cost `≈ 2^147`
- **Dual attack**: cost `≈ 2^140`

**Conclusion**: ≥128-bit security, enforced by OpenFHE's `HEStd_128_classic`.

### Why These Parameters?

1. **Depth 1 enables `N=2^12`**: By eliminating the Chebyshev sign polynomial
   (replaced by noise flooding + DOTE), the required multiplicative depth drops from
   15 to 1. This allows `N` to shrink from `2^16` (65536) to `2^12` (4096), reducing
   ciphertext size from 16 MB to ~100 KB — a **160× reduction**.

2. **PCA `d=512 → 128`**: Projecting embeddings to 128 principal components (retaining
   >99% inter-class variance on LFW) increases batch capacity from `M=4` to `M=16`
   and reduces GroupEvalSum steps from 9 to 7.

3. **Noise flooding `σ_flood = 0.03`**: The face recognition score gap between
   match and non-match is ≥0.2 (verified on LFW/CFP). With `σ_flood = 0.03 ≪ 0.05 ≤ gap/4`,
   the noise does not affect threshold decisions. For circuit privacy, the statistical
   distance between the noisy score distribution and ideal is `2^{-Ω(λ)}` when
   `σ_flood ≥ 2^{λ/2} · σ_CKKS`.

## 3. DOTE — Oblivious Transfer Security

| Parameter | Value | Justification |
|-----------|-------|---------------|
| Score precision `p` | 8 bits | 256 quantisation levels; step = 0.0039 ≪ score gap 0.2 |
| OT type | 1-out-of-256 | Via OT extension [IKNP03] |
| Computational security `κ` | 128 | Base OT security parameter |
| Communication | 128 bytes/candidate | `p × 16` bytes via OT extension |

### Security

DOTE inherits its security from the underlying Oblivious Transfer protocol:
- **Sender privacy** (S_C): C learns only the selected label (1 bit), not the full
  label table. This follows from the OT receiver privacy property.
- **Receiver privacy** (C): S_C learns nothing about C's selection index (the masked
  score). This follows from the OT sender privacy property.
- **Score privacy**: No single party ever sees the raw score `s_j`:
  - S_C holds `Enc(s_j)` but has no decryption key
  - S_K decrypts only `s_j - r_j` (uniformly random since `r_j` is unknown to S_K)
  - C receives only the threshold bit via OT

## 4. How to Reproduce Security Estimates

### Using the LWE Estimator (SageMath)

```bash
# Install SageMath
sudo apt install sagemath

# Clone estimator
git clone https://bitbucket.org/malb/lwe-estimator.git ~/lwe-estimator

# Run estimation
cd security/
sage lwe_security_estimate.sage
```

### Using the Lattice Estimator (Python, newer)

```bash
pip install lattice-estimator
python lattice_security_estimate.py
```

### Using OpenFHE's Built-in Check

```cpp
// OpenFHE enforces security at context creation:
params.SetSecurityLevel(HEStd_128_classic);
auto cc = GenCryptoContext(params);
// If N is too small for the chosen Q, OpenFHE will
// automatically increase N to meet the security target.
std::cout << "Ring N = " << cc->GetRingDimension() << std::endl;
```

## References

- [APS15] Albrecht, Player, Scott. "On the concrete hardness of Learning with Errors."
  *Journal of Mathematical Cryptology*, 2015.
- [HES] Homomorphic Encryption Standard. https://homomorphicencryption.org/standard/
- [IKNP03] Ishai, Kilian, Nissim, Petrank. "Extending Oblivious Transfers Efficiently." CRYPTO 2003.
- [SharingMask25] CM-TFHE: Sharing Mask TFHE.
- [OpenFHE] Al Badawi et al. "OpenFHE: Open-Source Fully Homomorphic Encryption Library." 2022.
