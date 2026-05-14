# HyDia Baseline

HyDia: Hybrid Diagonal Matrix Encoding for Privacy-Preserving Face Identification (PoPETs 2025).

## Setup (Docker)

```bash
git clone https://github.com/nd-dsp-lab/HyDia.git
cd HyDia
docker build -t hydia .
docker run --rm hydia
```

## Manual Build (requires OpenFHE v1.2.3)

```bash
git clone https://github.com/nd-dsp-lab/HyDia.git
cd HyDia
# Follow OpenFHE installation from https://github.com/openfheorg/openfhe-development
mkdir build && cd build
cmake ..
make -j$(nproc)
./hydia_bench
```

## Reported Numbers (from paper)

- 5.2x to 227.4x faster than Grote depending on network bandwidth
- F1 score: 0.9968 (identical to plaintext baseline)
- Uses CKKS via OpenFHE with hybrid Chebyshev approximation
