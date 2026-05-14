# PackedFace

Privacy-preserving 1-to-N face identification via adaptive TFHE-packed evaluations and CKKS-Ultra.

## One-Click Deployment (Fresh Machine)

For a brand-new Ubuntu/Debian machine with only internet access:

```bash
git clone https://github.com/acpk-hash/face-non.git
cd face-non
bash setup.sh
```

This single script will automatically:
1. Install system packages (build-essential, cmake, g++, python3, etc.)
2. Install Rust toolchain via rustup
3. Create Python virtual environment and install all dependencies
4. Build the TFHE protocol (Rust)
5. Install OpenFHE and build the CKKS-Ultra protocol (C++)
6. Download face datasets (LFW + CFP)

After setup completes, run all benchmarks:

```bash
source .venv/bin/activate
bash scripts/run_all.sh
```

---

## System Requirements

| Requirement | Minimum |
|-------------|---------|
| OS | Ubuntu 20.04+ / Debian 11+ |
| RAM | 8 GB (16 GB recommended) |
| Disk | 10 GB free space |
| Network | Internet access (for downloading dependencies and datasets) |
| CPU | x86_64 (AVX2 recommended for TFHE FFT optimization) |

---

## Manual Setup (Step by Step)

If you prefer manual installation:

### Step 1: System Dependencies

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake g++ git curl wget unzip \
    python3 python3-pip python3-venv pkg-config libssl-dev
```

### Step 2: Rust Toolchain

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source ~/.cargo/env
```

### Step 3: Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy scipy scikit-learn torch torchvision facenet-pytorch Pillow
```

### Step 4: Build TFHE Protocol (Rust)

```bash
cd tfhe_face_recognition
cargo build --release
cargo run --release --bin packedface-bench
```

### Step 5: Build CKKS-Ultra Protocol (C++ OpenFHE)

```bash
# Install OpenFHE
git clone --depth 1 --branch v1.2.3 https://github.com/openfheorg/openfhe-development.git /tmp/openfhe
cd /tmp/openfhe && mkdir build && cd build
cmake .. && make -j$(nproc) && sudo make install && sudo ldconfig

# Build CKKS benchmarks
cd ckks_face_recognition
mkdir build && cd build
cmake .. -DCMAKE_CXX_COMPILER=g++ && make -j$(nproc)
./ckks_ultra_bench
```

### Step 6: End-to-End Demo (Real Face Images)

```bash
cd end_to_end_demo
bash download_datasets.sh
python3 run_e2e_test.py                    # LFW, 200 gallery, 100 queries
python3 run_e2e_test.py --all-datasets     # LFW + CFP-FP + CFP-FF
python3 run_e2e_test.py --sweep            # gallery size sweep (50-500)
```

---

## Quick Run Commands

```bash
# Activate environment first
source .venv/bin/activate

# 1. TFHE protocol benchmark (Rust, from scratch)
cd tfhe_face_recognition && cargo run --release --bin packedface-bench

# 2. CKKS-Ultra benchmark (C++ OpenFHE)
cd ckks_face_recognition/build && ./ckks_ultra_bench

# 3. End-to-end test on real face images
cd end_to_end_demo && python3 run_e2e_test.py

# 4. Funshade FSS baseline
cd baseline_comparison/funshade && python3 benchmark_funshade.py

# 5. Run everything at once
bash scripts/run_all.sh
```

---

## Results

### End-to-End Accuracy (100 queries, 200 gallery, VGGFace2 d=512 → PCA d'=128)

| Dataset | Protocol | TPR | Accuracy | Avg time/query |
|---------|----------|:---:|:--------:|:--------------:|
| LFW (frontal) | TFHE (Mat-MGSW + DOTE) | 100.0% | 97.0% | 0.58 ms |
| LFW (frontal) | CKKS-Ultra (BSGS GES + DOTE) | 97.6% | 97.0% | 2.80 ms |
| CFP-FP (frontal→profile) | TFHE | 100.0% | 92.6% | 0.50 ms |
| CFP-FP (frontal→profile) | CKKS-Ultra | 100.0% | 92.6% | 2.41 ms |
| CFP-FF (frontal→frontal) | TFHE | 100.0% | 100.0% | 0.51 ms |
| CFP-FF (frontal→frontal) | CKKS-Ultra | 96.6% | 96.0% | 2.43 ms |

Threshold τ=0.6 (LFW/CFP-FF), τ=0.4 (CFP-FP). CFP-FP is the hardest benchmark (cross-pose).

### CKKS-Ultra C++ Benchmark (OpenFHE, single-threaded)

| Config | N | d | CMult | GES | Flood | Total | Per-cand | CT |
|--------|---|---|-------|-----|-------|-------|----------|----|
| CKKS-Ultra (d=128, BSGS) | 8192 | 128 | 0.18 ms | 94.7 ms | 1.4 ms | 96.3 ms | 3.0 ms | 0.25 MB |
| Standard GES (d=128) | 8192 | 128 | 0.13 ms | 29.3 ms | 1.4 ms | 30.8 ms | 1.0 ms | 0.25 MB |
| Hoisted BSGS (d=512) | 8192 | 512 | 0.12 ms | 286 ms | 1.4 ms | 288 ms | 36 ms | 0.25 MB |

All configurations: TP=5, FP=0, TN=27, FN=0, Accuracy=100%.
Sign evaluation: 0 ms (eliminated by noise flooding + DOTE).

---

## Project Structure

```
face-non/
├── setup.sh                         # ONE-CLICK setup script (start here)
├── scripts/run_all.sh               # Run all benchmarks
├── requirements.txt                 # Root Python dependencies
│
├── tfhe_face_recognition/           # TFHE protocol (Rust, from scratch)
│   ├── Cargo.toml                   #   Workspace: packedface-core + packedface-bench
│   ├── packedface-core/src/         #   Core library:
│   │   ├── lib.rs                   #     Module root
│   │   ├── glwe.rs                  #     GLWE encryption/decryption
│   │   ├── ggsw.rs                  #     GGSW ciphertext operations
│   │   ├── cm_ggsw.rs              #     CM-GGSW (Coefficient-Message GGSW)
│   │   ├── mat_mgsw.rs            #     Mat-MGSW (Matrix-Message GSW)
│   │   ├── poly.rs                  #     FFT polynomial arithmetic (AVX-512)
│   │   ├── inner_product.rs         #     Batched inner product (w=4 packing)
│   │   ├── dote.rs                  #     DOTE threshold evaluation
│   │   ├── adaptive.rs             #     Adaptive strategy selection
│   │   ├── pipeline.rs             #     Full protocol pipeline
│   │   ├── threshold.rs            #     Threshold comparison
│   │   └── params.rs               #     Parameter configuration
│   ├── packedface-bench/src/        #   Benchmark binary
│   │   └── main.rs                  #     Entry point, JSON output
│   ├── cm_simulation/               #   Python simulation (validation)
│   └── run_benchmark.sh             #   Convenience script
│
├── ckks_face_recognition/           # CKKS-Ultra protocol (C++ OpenFHE)
│   ├── CMakeLists.txt               #   Build configuration
│   ├── src/
│   │   ├── ckks_ultra_bench.cpp    #   Main: depth=1, BSGS GES, DOTE
│   │   ├── ckks_face_bench.cpp     #   Baseline with Chebyshev Sign
│   │   └── ckks_param_sweep.cpp    #   Parameter sweep
│   ├── ckks_protocol.py            #   Python simulation
│   ├── ckks_core.py                #   Core CKKS operations
│   └── ckks_params.py              #   Parameter definitions
│
├── end_to_end_demo/                 # Real face image tests
│   ├── run_e2e_test.py             #   Full pipeline: image → FHE → match
│   ├── download_datasets.sh        #   Downloads LFW + CFP datasets
│   └── requirements.txt            #   Python dependencies for E2E
│
├── face_model_training/             # Face encoder
│   ├── facenet_encoder.py          #   VGGFace2 InceptionResnetV1 wrapper
│   ├── image_masker.py             #   Image preprocessing
│   ├── config.py                   #   Training configuration
│   └── results/                    #   Pre-computed accuracy results
│       ├── encoder_accuracy.json
│       ├── encoder_timing.json
│       └── training_history.json
│
├── baseline_comparison/             # Baseline comparisons
│   ├── funshade/                   #   FSS baseline (real measurements)
│   │   └── benchmark_funshade.py
│   ├── paper_baselines.json        #   IDFace, Grote, PANTHER numbers
│   ├── table1_cm_timing.json       #   Table 1 data
│   ├── table2_e2e_comparison.json  #   Table 2 data
│   └── table_generator.py         #   Generate LaTeX tables
│
└── security/                        # Security analysis
    ├── lwe_security_estimate.sage  #   SageMath LWE estimator
    ├── lattice_security_estimate.py #  Python lattice security
    └── parameter_justification.md  #   Parameter choices explained
```

---

## TFHE Optimizations (130x total speedup)

| Optimization | Speedup | Description |
|-------------|:-------:|-------------|
| FFT polynomial multiply | 6.9x | Negacyclic FFT in Z_q[X]/(X^N+1), AVX-512 vectorized |
| Fourier-domain gallery cache | 10.5x | Gallery pre-FFT'd offline, only pointwise ops online |
| Query decomposition reuse | 1.6x | Single gadget decomposition shared across all batches |
| Adaptive strategy (Mat-MGSW) | 1.3x | Automatic CM-GGSW vs Mat-MGSW selection |

Combined: **130x** faster than naive implementation.

---

## CKKS-Ultra: Depth=1, No Sign Polynomial

Eliminates the Chebyshev sign evaluation entirely by using noise flooding + DOTE.
Ring dimension drops from N=2^16 to N=2^12, CT size from 16 MB to 250 KB.

**BSGS GroupEvalSum** restructures the standard prefix-doubling sum into baby+giant phases.
For d=128 (nSteps=7, B=8, G=16): baby phase sums 8 consecutive dims (3 rotations), giant phase
tiles the block across all 16 groups (15 rotations). Giant stride is linear: g*B*M for g=1..G-1.

---

## Implementation Correctness

All implementations are validated:
- **Rust (TFHE)**: 15/15 unit tests pass (`cargo test`)
- **C++ (CKKS)**: 3/3 benchmark configurations produce 100% accuracy
- **Python (E2E)**: Multi-dataset validation confirms protocol correctness end-to-end

Key correctness properties:
- GLWE noise: discrete Gaussian (LWE security requirement)
- Mat-MGSW score decoding: correct `scale^2` factor in denominator
- BSGS GroupEvalSum: baby-phase rotates original `ct` (not accumulator);
  giant-phase uses linear stride `g*B*M` (not exponential `2^(nBaby*g)*M`)
- PCA: SVD-fitted projection matrix with L2-renormalization

---

## Troubleshooting

### Rust build fails
```bash
# Ensure Rust is in PATH
source ~/.cargo/env
# Update Rust
rustup update stable
```

### OpenFHE cmake not found
```bash
# Verify installation
ls /usr/local/lib/libOPENFHE*
# If missing, reinstall
cd /tmp/openfhe-development/build && sudo make install && sudo ldconfig
```

### Python import errors
```bash
# Ensure virtual environment is active
source .venv/bin/activate
# Reinstall dependencies
pip install -r requirements.txt
pip install -r end_to_end_demo/requirements.txt
```

### Dataset download fails
```bash
# LFW mirror
wget http://vis-www.cs.umass.edu/lfw/lfw.tgz
# CFP — if cfpw.io is down, the E2E test will skip CFP datasets
```

### CUDA not available (slow feature extraction)
The end-to-end demo works on CPU but is slower. For GPU acceleration:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## Dependencies Summary

| Component | Language | Key Dependencies |
|-----------|----------|-----------------|
| TFHE Protocol | Rust | rand, serde_json (no external HE crate) |
| CKKS-Ultra | C++17 | OpenFHE v1.2.3+ |
| End-to-End Demo | Python 3.8+ | torch, facenet-pytorch, numpy |
| Funshade Baseline | Python | funshade (github.com/ibarrond/funshade) |
| Security Analysis | Python/Sage | SageMath (optional) |
