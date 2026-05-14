# TFHE-Based Face Identification

From-scratch Rust implementation of the complete TFHE face identification protocol.
No external HE library -- only `rand`, `rand_distr`, and `serde` from crates.io.

## Protocol

```
Offline:  Gallery -> K-Means cluster -> GGSW encrypt -> Fourier pre-FFT
Online:   Query -> twist -> GLWE encrypt -> K-Means route -> adaptive select
          -> Fourier-cached external product -> DOTE threshold -> match
```

## Build & Run

```bash
cargo build --release      # zero warnings
cargo test                 # 15/15 tests pass
./run_benchmark.sh         # full benchmark with detailed output
```

## Test Results

```
running 15 tests
test adaptive::tests::test_crossover_point          ... ok
test adaptive::tests::test_crossover_table_k3_l2    ... ok
test adaptive::tests::test_strategy_selection       ... ok
test adaptive::tests::test_cost_sign_consistency    ... ok
test dote::tests::test_dote_per_candidate_threshold ... ok
test dote::tests::test_dote_plaintext_correctness   ... ok
test glwe::tests::test_twist_inner_product          ... ok
test glwe::tests::test_encrypt_decrypt_roundtrip    ... ok
test ggsw::tests::test_ggsw_external_product        ... ok
test cm_ggsw::tests::test_cm_ggsw_batch_inner_product ... ok
test mat_mgsw::tests::test_mat_mgsw_size            ... ok
test poly::tests::test_negacyclic_naive             ... ok
test poly::tests::test_fft_matches_naive            ... ok
test poly::tests::test_fft_negacyclic_property      ... ok
test poly::tests::test_avx512_detected              ... ok
test result: ok. 15 passed; 0 failed
```

## Source Files

| File | Description |
|------|-------------|
| `poly.rs` | Negacyclic FFT (O(N log N), AVX-512 when available) |
| `glwe.rs` | GLWE encryption, decryption, feature encoding, query twist; discrete Gaussian noise |
| `ggsw.rs` | Standard GGSW external product (baseline) |
| `cm_ggsw.rs` | CM-GGSW: shared-mask packing + Fourier-cached external product |
| `mat_mgsw.rs` | Mat-MGSW: squared-gadget + Fourier-cached external product; scale^2 decoding |
| `dote.rs` | DOTE: non-decrypting OT-based threshold (additive sharing + OT) |
| `adaptive.rs` | Crossover analysis: w* = (l-1)k+l, auto-select CM vs Mat |
| `inner_product.rs` | Gallery precompute + query decomp reuse across batches |
| `pipeline.rs` | End-to-end: K-Means -> 3-strategy comparison -> DOTE |
| `params.rs` | Parameters: k=3, N=512, L=2, w=4, scale=200 |
| `threshold.rs` | Communication cost model |

## Optimization Stack

```
Per-op timing evolution:
  Schoolbook O(N^2):     31.0 ms/ext_prod
  + FFT O(N log N):       4.5 ms   (6.9x)
  + Fourier gallery:      0.38 ms  (82x cumulative)
  + Query decomp reuse:   0.28 ms  (130x cumulative)
```

## Strategy Selection (adaptive.rs)

Two packing strategies with crossover at w* = (l-1)*k + l:

| Strategy | Per-cand mults | Per-cand FFTs | Best when |
|----------|:-------------:|:-------------:|-----------|
| CM-GGSW  | l*(k+w)^2/w   | (l+1)*(k+w)/w | w < w*    |
| Mat-MGSW | (k+r)^2/r     | 2*(k+r)/r     | w >= w*   |

For default params (k=3, l=2): w* = 5. With w=4 < 5, CM-GGSW is selected.

## Correctness Notes

- **GLWE noise**: discrete Gaussian via `rand_distr::Normal`, not uniform bounded.
  Uniform noise violates the LWE hardness assumption.
- **Mat-MGSW score decoding**: constant term of external product is
  `delta * scale^2 * <template, query>`. Must divide by `delta * scale^2`,
  not just `delta` (both template and query are encoded with `scale`).
- **Query twist**: `twisted[0] = query[0]`, `twisted[i] = -query[N-i]` for i>0,
  ensures constant term of negacyclic product equals standard inner product.

## Python Simulation (optional)

```bash
pip install numpy scipy scikit-learn
cd cm_simulation
python3 -c "from cm_simulation.cm_core import CmCryptoEngine; print('OK')"
```
