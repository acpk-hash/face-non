#!/bin/bash
# PackedFace: Run all real benchmarks (no simulations)
#
# Components:
#   1. TFHE protocol (Rust) — from-scratch implementation
#   2. CKKS-Ultra protocol (C++ OpenFHE) — real HE operations
#   3. Funshade baseline (C/Python) — FSS-based comparison
#
# Other baselines (IDFace, Grote, PANTHER) have no public code;
# their numbers are in baseline_comparison/paper_baselines.json.

# Don't exit on error — report and continue
set +e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "============================================="
echo "  PackedFace — Benchmark Suite"
echo "  (Real implementations only, no simulations)"
echo "============================================="

# ── 1. TFHE Protocol (Rust) ──
echo -e "\n=== 1. TFHE Protocol (Rust, from scratch) ==="
echo "  Optimizations: FFT + Fourier gallery cache + query decomp reuse + DOTE"
cd "$ROOT/tfhe_face_recognition"
cargo build --release 2>&1 | tail -1
# Run benchmark: stderr = detailed human output, stdout = JSON
cargo run --release --bin packedface-bench > results/benchmark.json
echo "  → JSON saved to results/benchmark.json"

# ── 2. CKKS-Ultra Protocol (C++ OpenFHE) ──
echo -e "\n=== 2. CKKS-Ultra Protocol (C++ OpenFHE) ==="
echo "  Optimizations: depth=1, no Sign, Hybrid DOTE, PCA d=128"
cd "$ROOT/ckks_face_recognition"
if [ ! -f "build/ckks_ultra_bench" ]; then
    echo "  Building with OpenFHE..."
    mkdir -p build && cd build
    # Try g++-12 first, fallback to g++-11, then default g++
    CXX=""
    for cc in g++-12 g++-11 g++; do
        if command -v $cc &>/dev/null; then CXX=$cc; break; fi
    done
    cmake .. -DCMAKE_CXX_COMPILER=$CXX 2>&1 | tail -3
    make -j$(nproc) 2>&1 | tail -3
    cd ..
fi
if [ -f "build/ckks_ultra_bench" ]; then
    echo "  Running CKKS-Ultra benchmark..."
    ./build/ckks_ultra_bench 2>&1
else
    echo "  ERROR: build failed. Check OpenFHE installation."
    echo "  Install: git clone https://github.com/openfheorg/openfhe-development.git"
    echo "           cd openfhe-development && mkdir build && cd build"
    echo "           cmake .. && make -j && sudo make install"
fi

# ── 3. Funshade Baseline ──
echo -e "\n=== 3. Funshade Baseline (FSS) ==="
cd "$ROOT/baseline_comparison/funshade"
if python3 -c "import funshade" 2>/dev/null; then
    python3 benchmark_funshade.py 2>&1
else
    echo "  funshade not installed. Install with:"
    echo "    git clone https://github.com/ibarrond/funshade.git"
    echo "    cd funshade && pip install ."
fi

# ── Summary ──
echo -e "\n============================================="
echo "  Other baselines (no public code):"
echo "    IDFace:    0.126s for 1M (paper-reported)"
echo "    Grote:     3.4s for 16K (paper-reported)"
echo "    PANTHER:   18s for 10M, 284 MB comm (paper-reported)"
echo "    CryptoFace: 1364s per image (paper-reported)"
echo "  See baseline_comparison/paper_baselines.json"
echo "============================================="
echo "  All benchmarks complete."
echo "============================================="
