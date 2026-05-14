# CKKS-Ultra Face Matching

C++ OpenFHE implementation of the optimized CKKS protocol.
Depth=1 (no Chebyshev Sign polynomial), threshold via noise flooding + DOTE.

## Protocol

```
Client:  CKKS.Enc(column-wise query)  ->  Server
Server:  CMult(ct x pt)  ->  BSGS GroupEvalSum  ->  noise flood  ->  Client
Client:  Decrypt noisy score  ->  DOTE threshold  ->  match/no-match
```

## Build & Run (requires OpenFHE v1.4.2)

```bash
mkdir build && cd build
cmake .. -DCMAKE_CXX_COMPILER=g++-12
make -j$(nproc)

./ckks_ultra_bench     # depth=1, d=128, BSGS GES, no Sign
./ckks_face_bench      # baseline: depth=15, Chebyshev Sign (comparison)
```

## Measured Results (single-threaded, OpenFHE on Linux)

```
Config                      N      d    M    CMult    GES    Flood  Total  Per-cand  CT     Acc
-----------------------------------------------------------------------------------------------
CKKS-Ultra (d=128, BSGS)  8192   128   32   0.18ms  94.7ms  1.4ms  96.3ms   3.0ms  0.25MB  100%
Standard GES (d=128)       8192   128   32   0.13ms  29.3ms  1.4ms  30.8ms   1.0ms  0.25MB  100%
Hoisted BSGS (d=512)      8192   512    8   0.12ms  286ms   1.4ms  288ms   36ms   0.25MB  100%
```

Sign evaluation: 0ms (eliminated). All configs: TP=5, FP=0, TN=27, FN=0.

## BSGS GroupEvalSum

The standard GroupEvalSum sums d dimension blocks via log2(d) sequential rotate-and-add steps
(prefix doubling). The BSGS variant restructures this as:

```
GES(ct) = sum_{g=0}^{G-1} Rot(baby, g*B*M)
where baby = sum_{b=0}^{B-1} Rot(ct, b*M)
      B = 2^ceil(sqrt(log2(d))),  G = ceil(d/B)
```

For d=128 (nSteps=7, nBaby=3, B=8, G=16):
- Baby phase: 3 rotations, each from original ct (not accumulator)
- Giant phase: 15 rotations at strides B*M, 2*B*M, ..., 15*B*M (linear, not exponential)
- Total: 18 rotations vs 7 standard; real benefit from shared key-switching in hoisted mode

## Files

| File | Description |
|------|-------------|
| `src/ckks_ultra_bench.cpp` | CKKS-Ultra: depth=1, BSGS GroupEvalSum, noise flood, DOTE |
| `src/ckks_face_bench.cpp` | Baseline: Chebyshev Sign evaluation (comparison) |
| `src/ckks_param_sweep.cpp` | Parameter space exploration |
| `ckks_protocol.py` | Python simulation (optional, no OpenFHE needed) |
| `CMakeLists.txt` | Build configuration |

## Install OpenFHE

```bash
git clone https://github.com/openfheorg/openfhe-development.git
cd openfhe-development && mkdir build && cd build
cmake .. && make -j$(nproc) && sudo make install && sudo ldconfig
```
