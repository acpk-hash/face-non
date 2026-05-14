#!/bin/bash
# PackedFace TFHE-Based Face Identification Benchmark
#
# Runs the complete protocol:
#   Step 0: Gallery enrollment + K-Means + GGSW encrypt + Fourier pre-FFT
#   Step 1: Query encrypt + K-Means routing
#   Step 2: Adaptive strategy select + Fourier-cached external product
#   Step 3: DOTE non-decrypting threshold comparison
#
# Output:
#   Terminal (stderr): detailed protocol steps, timing, scalability table
#   JSON (stdout → results/benchmark.json): machine-readable results
#
# Prerequisites: Rust stable >= 1.70
#   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "Building PackedFace (release mode)..."
cargo build --release 2>&1

echo ""
echo "Running benchmark..."
mkdir -p results

# stdout → JSON file, stderr → terminal (human-readable output)
cargo run --release --bin packedface-bench > results/benchmark.json

echo ""
echo "Results saved to results/benchmark.json"
