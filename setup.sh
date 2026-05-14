#!/bin/bash
# PackedFace — One-Click Setup for Fresh Ubuntu/Debian Machine
# Usage: bash setup.sh
set -e

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  PackedFace: Automated Environment Setup                 ║"
echo "╚══════════════════════════════════════════════════════════╝"

ROOT="$(cd "$(dirname "$0")" && pwd)"

# ── 1. System packages ──
echo -e "\n[1/6] Installing system dependencies..."
sudo apt-get update -qq
sudo apt-get install -y -qq \
    build-essential cmake g++ git curl wget unzip \
    python3 python3-pip python3-venv \
    pkg-config libssl-dev

# ── 2. Rust toolchain ──
echo -e "\n[2/6] Installing Rust toolchain..."
if ! command -v cargo &>/dev/null; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source "$HOME/.cargo/env"
else
    echo "  Rust already installed: $(rustc --version)"
fi

# ── 3. Python virtual environment ──
echo -e "\n[3/6] Setting up Python virtual environment..."
cd "$ROOT"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q
pip install -r end_to_end_demo/requirements.txt -q

# ── 4. Build TFHE (Rust) ──
echo -e "\n[4/6] Building TFHE protocol (Rust)..."
cd "$ROOT/tfhe_face_recognition"
source "$HOME/.cargo/env" 2>/dev/null || true
cargo build --release 2>&1 | tail -3
echo "  Build complete: target/release/packedface-bench"

# ── 5. OpenFHE (C++ CKKS) — optional ──
echo -e "\n[5/6] Building CKKS-Ultra (C++ OpenFHE)..."
OPENFHE_INSTALLED=false
if pkg-config --exists openfhe 2>/dev/null || [ -f /usr/local/lib/libOPENFHEpke.so ]; then
    OPENFHE_INSTALLED=true
fi

if [ "$OPENFHE_INSTALLED" = false ]; then
    echo "  OpenFHE not found. Installing from source (this takes ~5 min)..."
    cd /tmp
    if [ ! -d "openfhe-development" ]; then
        git clone --depth 1 --branch v1.2.3 https://github.com/openfheorg/openfhe-development.git
    fi
    cd openfhe-development
    mkdir -p build && cd build
    cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local 2>&1 | tail -3
    make -j$(nproc) 2>&1 | tail -3
    sudo make install 2>&1 | tail -3
    sudo ldconfig
    echo "  OpenFHE installed successfully."
fi

cd "$ROOT/ckks_face_recognition"
mkdir -p build && cd build
CXX=""
for cc in g++-12 g++-11 g++; do
    if command -v $cc &>/dev/null; then CXX=$cc; break; fi
done
cmake .. -DCMAKE_CXX_COMPILER=$CXX 2>&1 | tail -3
make -j$(nproc) 2>&1 | tail -3
echo "  Build complete: build/ckks_ultra_bench"

# ── 6. Download datasets ──
echo -e "\n[6/6] Downloading face datasets..."
cd "$ROOT/end_to_end_demo"
bash download_datasets.sh

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  Setup Complete!                                         ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║  Activate environment:                                   ║"
echo "║    source .venv/bin/activate                             ║"
echo "║                                                          ║"
echo "║  Run all benchmarks:                                     ║"
echo "║    bash scripts/run_all.sh                               ║"
echo "║                                                          ║"
echo "║  Or run individually:                                    ║"
echo "║    cd tfhe_face_recognition && cargo run --release       ║"
echo "║    cd ckks_face_recognition/build && ./ckks_ultra_bench  ║"
echo "║    cd end_to_end_demo && python3 run_e2e_test.py         ║"
echo "╚══════════════════════════════════════════════════════════╝"
