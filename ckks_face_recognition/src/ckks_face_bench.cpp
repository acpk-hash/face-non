/**
 * CKKS Face Matching Protocol — OpenFHE Benchmark
 * =================================================
 * Complete C++ implementation of CKKS-based privacy-preserving face
 * identification with:
 *   - Column-wise batch encoding (Prism technique)
 *   - GroupEvalSum for batched inner products (zero multiplicative depth)
 *   - EvalChebyshev-based Sign evaluation for threshold comparison
 *   - End-to-end benchmark with real timing and communication measurement
 *
 * Build: mkdir build && cd build && cmake .. && make -j
 * Run:   ./ckks_face_bench
 *
 * Reference:
 *   Prism: Column-wise CKKS encoding for Fuzzy PSI (2025)
 *   CKK+20: Composite minimax Sign for CKKS (ASIACRYPT 2020)
 */

#include "openfhe.h"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using namespace lbcrypto;
using Clock = std::chrono::high_resolution_clock;
using Ms    = std::chrono::duration<double, std::milli>;

// ═══════════════════════════════════════════════════════════════════════
// Configuration
// ═══════════════════════════════════════════════════════════════════════

struct BenchConfig {
    uint32_t d;           // embedding dimension
    uint32_t multDepth;   // multiplicative depth
    uint32_t scaleBits;   // scale bits
    double   threshold;   // similarity threshold τ
    std::string name;
};

// ═══════════════════════════════════════════════════════════════════════
// 1. Column-wise Batch Encoding
// ═══════════════════════════════════════════════════════════════════════

/**
 * Encode query vector in column-wise layout for batch inner product.
 * slot[i*M + m] = query[i] for all m in [0, M)
 *
 * @param query  d-dimensional unit-norm query vector
 * @param d      embedding dimension
 * @param M      batch capacity (nSlots / d)
 * @return slot vector of length d * M
 */
std::vector<double> encodeQueryColumnWise(
    const std::vector<double>& query, uint32_t d, uint32_t M) {
    std::vector<double> slots(d * M, 0.0);
    for (uint32_t i = 0; i < d; ++i) {
        for (uint32_t m = 0; m < M; ++m) {
            slots[i * M + m] = query[i];
        }
    }
    return slots;
}

/**
 * Encode L candidate templates in column-wise layout (plaintext).
 * slot[i*M + m] = candidates[m][i]
 *
 * @param candidates  L vectors of dimension d (L <= M)
 * @param d           embedding dimension
 * @param M           batch capacity
 * @return slot vector of length d * M
 */
std::vector<double> encodeCandidatesColumnWise(
    const std::vector<std::vector<double>>& candidates,
    uint32_t d, uint32_t M) {

    uint32_t L = candidates.size();
    std::vector<double> slots(d * M, 0.0);
    for (uint32_t m = 0; m < L; ++m) {
        for (uint32_t i = 0; i < d; ++i) {
            slots[i * M + m] = candidates[m][i];
        }
    }
    return slots;
}

// ═══════════════════════════════════════════════════════════════════════
// 2. GroupEvalSum (rotation-and-add)
// ═══════════════════════════════════════════════════════════════════════

/**
 * GroupEvalSum: accumulate d dimension contributions using log2(d) rotations.
 * After column-wise multiply: slot[i*M + m] = q[i] * x[m][i]
 * After GES: slot[m] = sum_i q[i]*x[m][i] = <q, x_m>
 *
 * Consumes ZERO multiplicative levels.
 *
 * @param cc     CryptoContext
 * @param ct     ciphertext after column-wise multiplication
 * @param d      embedding dimension
 * @param M      batch capacity
 * @return ciphertext with inner products in slots [0..M-1]
 */
Ciphertext<DCRTPoly> groupEvalSum(
    CryptoContext<DCRTPoly>& cc,
    Ciphertext<DCRTPoly>& ct,
    uint32_t d, uint32_t M) {

    auto result = ct;
    uint32_t nSteps = (uint32_t)std::ceil(std::log2(d));

    for (uint32_t k = 0; k < nSteps; ++k) {
        int32_t offset = (1 << k) * (int32_t)M;
        auto rotated = cc->EvalRotate(result, offset);
        result = cc->EvalAdd(result, rotated);
    }
    return result;
}

// ═══════════════════════════════════════════════════════════════════════
// 3. Utility: Generate random unit-norm vectors
// ═══════════════════════════════════════════════════════════════════════

std::vector<double> randomUnitVector(uint32_t d, std::mt19937& rng) {
    std::normal_distribution<double> dist(0.0, 1.0);
    std::vector<double> v(d);
    double norm = 0.0;
    for (auto& x : v) { x = dist(rng); norm += x * x; }
    norm = std::sqrt(norm);
    for (auto& x : v) x /= norm;
    return v;
}

std::vector<double> plantMatch(const std::vector<double>& query,
                                double targetSim, std::mt19937& rng) {
    uint32_t d = query.size();
    std::normal_distribution<double> dist(0.0, 1.0);

    // Generate orthogonal random vector
    std::vector<double> r(d);
    double dot = 0.0;
    for (uint32_t i = 0; i < d; ++i) { r[i] = dist(rng); dot += r[i] * query[i]; }
    for (uint32_t i = 0; i < d; ++i) r[i] -= dot * query[i];
    double rNorm = 0.0;
    for (auto x : r) rNorm += x * x;
    rNorm = std::sqrt(rNorm);
    for (auto& x : r) x /= rNorm;

    // Interpolate: c = α*q + sqrt(1-α²)*r
    double alpha = targetSim;
    std::vector<double> c(d);
    double cNorm = 0.0;
    for (uint32_t i = 0; i < d; ++i) {
        c[i] = alpha * query[i] + std::sqrt(1.0 - alpha * alpha) * r[i];
        cNorm += c[i] * c[i];
    }
    cNorm = std::sqrt(cNorm);
    for (auto& x : c) x /= cNorm;
    return c;
}

// ═══════════════════════════════════════════════════════════════════════
// 4. Main Benchmark
// ═══════════════════════════════════════════════════════════════════════

void runBenchmark(const BenchConfig& cfg) {
    std::cout << "\n" << std::string(70, '=') << "\n";
    std::cout << "CKKS Face Matching Benchmark: " << cfg.name << "\n";
    std::cout << std::string(70, '=') << "\n";

    // ── Setup CKKS parameters ──────────────────────────────────────
    CCParams<CryptoContextCKKSRNS> params;
    params.SetMultiplicativeDepth(cfg.multDepth);
    params.SetScalingModSize(cfg.scaleBits);
    params.SetBatchSize(0);  // auto
    params.SetSecurityLevel(HEStd_128_classic);
    params.SetScalingTechnique(FLEXIBLEAUTO);
    params.SetFirstModSize(std::min(cfg.scaleBits + 5, (uint32_t)59));

    auto cc = GenCryptoContext(params);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);

    uint32_t nSlots = cc->GetRingDimension() / 2;
    uint32_t M = nSlots / cfg.d;  // batch capacity

    std::cout << "  Ring dim N    = " << cc->GetRingDimension() << "\n";
    std::cout << "  Slots         = " << nSlots << "\n";
    std::cout << "  Batch cap M   = " << M << "\n";
    std::cout << "  Mult depth    = " << cfg.multDepth << "\n";
    std::cout << "  Scale bits    = " << cfg.scaleBits << "\n\n";

    // ── Key generation ─────────────────────────────────────────────
    auto t0 = Clock::now();
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    // Rotation keys for GroupEvalSum: offsets = 2^k * M for k in [0, ceil(log2(d)))
    std::vector<int32_t> rotIndices;
    uint32_t gesSteps = (uint32_t)std::ceil(std::log2(cfg.d));
    for (uint32_t k = 0; k < gesSteps; ++k) {
        rotIndices.push_back((1 << k) * (int32_t)M);
    }
    cc->EvalRotateKeyGen(keys.secretKey, rotIndices);
    auto keygenTime = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();
    std::cout << "  KeyGen time   = " << std::fixed << std::setprecision(1)
              << keygenTime << " ms\n";

    // ── Generate test data ─────────────────────────────────────────
    std::mt19937 rng(42);
    auto query = randomUnitVector(cfg.d, rng);

    uint32_t L = std::min(M, (uint32_t)50);  // 50 candidates per batch
    std::vector<std::vector<double>> candidates(L);
    for (uint32_t j = 0; j < L; ++j)
        candidates[j] = randomUnitVector(cfg.d, rng);

    // Plant 5 matches with similarity ≈ 0.8-0.9
    uint32_t nMatch = std::min((uint32_t)5, L);
    for (uint32_t j = 0; j < nMatch; ++j) {
        double sim = 0.80 + 0.10 * (double)j / nMatch;
        candidates[j] = plantMatch(query, sim, rng);
    }

    // Verify true similarities
    std::cout << "\n  True similarities (first 10):\n    ";
    for (uint32_t j = 0; j < std::min(L, (uint32_t)10); ++j) {
        double sim = 0.0;
        for (uint32_t i = 0; i < cfg.d; ++i) sim += query[i] * candidates[j][i];
        std::cout << std::fixed << std::setprecision(3) << sim << " ";
    }
    std::cout << "\n\n";

    // ── Client: Encrypt query ──────────────────────────────────────
    auto querySlots = encodeQueryColumnWise(query, cfg.d, M);
    auto ptQuery = cc->MakeCKKSPackedPlaintext(querySlots);

    t0 = Clock::now();
    auto ctQuery = cc->Encrypt(keys.publicKey, ptQuery);
    auto encryptTime = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();

    // ── Server: Plaintext assembly ─────────────────────────────────
    auto candSlots = encodeCandidatesColumnWise(candidates, cfg.d, M);
    auto ptCand = cc->MakeCKKSPackedPlaintext(candSlots);

    // ── Server: Cipher × Plain multiplication ──────────────────────
    t0 = Clock::now();
    auto ctProd = cc->EvalMult(ctQuery, ptCand);
    auto multTime = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();

    // ── Server: GroupEvalSum ────────────────────────────────────────
    t0 = Clock::now();
    auto ctDot = groupEvalSum(cc, ctProd, cfg.d, M);
    auto gesTime = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();

    // ── Server: Threshold subtraction ──────────────────────────────
    // Subtract threshold: slot[m] -> <q, x_m> - τ
    std::vector<double> tauVec(nSlots, cfg.threshold);
    auto ptTau = cc->MakeCKKSPackedPlaintext(tauVec);
    auto ctShifted = cc->EvalSub(ctDot, ptTau);

    // ── Server: Sign evaluation via EvalChebyshev ──────────────────
    // Approximate sign function using Chebyshev polynomial
    // f(x) ≈ sgn(x) on [-1, 1], outputs ≈ +1 or -1
    t0 = Clock::now();
    // Use Chebyshev approximation of the sign function
    // The sign function: f(x) = 1 if x > 0, -1 if x < 0
    // OpenFHE's EvalChebyshevFunction evaluates a function via Chebyshev interpolation
    uint32_t polyDeg = std::min(cfg.multDepth - 2, (uint32_t)27);
    auto ctSign = cc->EvalChebyshevFunction(
        [](double x) -> double {
            // Smooth sign approximation: tanh(k*x) with large k
            return std::tanh(8.0 * x);
        },
        ctShifted, -1.0, 1.0, polyDeg
    );
    auto signTime = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();

    double serverTotal = multTime + gesTime + signTime;

    // ── Client: Decrypt ────────────────────────────────────────────
    t0 = Clock::now();
    Plaintext ptResult;
    cc->Decrypt(keys.secretKey, ctSign, &ptResult);
    ptResult->SetLength(L);
    auto decryptTime = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();

    auto resultVec = ptResult->GetRealPackedValue();

    // ── Evaluate results ───────────────────────────────────────────
    uint32_t tp = 0, fp = 0, tn = 0, fn = 0;
    std::cout << "  Sign output (first 10):\n    ";
    for (uint32_t j = 0; j < std::min(L, (uint32_t)10); ++j) {
        std::cout << std::fixed << std::setprecision(3) << resultVec[j] << " ";
    }
    std::cout << "\n\n";

    for (uint32_t j = 0; j < L; ++j) {
        double trueSim = 0.0;
        for (uint32_t i = 0; i < cfg.d; ++i) trueSim += query[i] * candidates[j][i];

        bool predicted = resultVec[j] > 0.0;
        bool actual = trueSim >= cfg.threshold;

        if (actual && predicted)       ++tp;
        else if (!actual && predicted) ++fp;
        else if (actual && !predicted) ++fn;
        else                           ++tn;
    }

    // ── Ciphertext size estimation ─────────────────────────────────
    // Estimate CT size from ring parameters
    double ctMB = 2.0 * cc->GetRingDimension() * (cfg.multDepth + 1) * 8.0 / (1024.0 * 1024.0);

    // ── Report ─────────────────────────────────────────────────────
    std::cout << "  ┌─────────────────────────────────────────┐\n";
    std::cout << "  │       Performance Results                │\n";
    std::cout << "  ├─────────────────────────────────────────┤\n";
    std::cout << "  │ Candidates    : " << std::setw(8) << L << "               │\n";
    std::cout << "  │ Matches (TP)  : " << std::setw(8) << tp << "               │\n";
    std::cout << "  │ False Pos     : " << std::setw(8) << fp << "               │\n";
    std::cout << "  │ Accuracy      : " << std::setw(7) << std::setprecision(1)
              << 100.0 * (tp + tn) / L << "%              │\n";
    std::cout << "  ├─────────────────────────────────────────┤\n";
    std::cout << "  │ Encrypt       : " << std::setw(8) << std::setprecision(2)
              << encryptTime << " ms            │\n";
    std::cout << "  │ Mult (ct×pt)  : " << std::setw(8) << multTime << " ms            │\n";
    std::cout << "  │ GroupEvalSum  : " << std::setw(8) << gesTime << " ms            │\n";
    std::cout << "  │ Sign eval     : " << std::setw(8) << signTime << " ms            │\n";
    std::cout << "  │ Server total  : " << std::setw(8) << serverTotal << " ms            │\n";
    std::cout << "  │ Decrypt       : " << std::setw(8) << decryptTime << " ms            │\n";
    std::cout << "  │ Per-candidate : " << std::setw(8) << std::setprecision(3)
              << serverTotal / L << " ms            │\n";
    std::cout << "  ├─────────────────────────────────────────┤\n";
    std::cout << "  │ CT size       : " << std::setw(8) << std::setprecision(1)
              << ctMB << " MB            │\n";
    std::cout << "  │ Uplink (1 CT) : " << std::setw(8) << ctMB << " MB            │\n";
    std::cout << "  │ Downlink(1 CT): " << std::setw(8) << ctMB << " MB            │\n";
    std::cout << "  │ KeyGen        : " << std::setw(8) << std::setprecision(0)
              << keygenTime << " ms            │\n";
    std::cout << "  └─────────────────────────────────────────┘\n";

    // Output JSON for comparison scripts
    std::cout << "\n  JSON: {\"config\":\"" << cfg.name
              << "\",\"d\":" << cfg.d
              << ",\"M\":" << M
              << ",\"L\":" << L
              << ",\"N\":" << cc->GetRingDimension()
              << ",\"multDepth\":" << cfg.multDepth
              << ",\"tp\":" << tp << ",\"fp\":" << fp
              << ",\"tn\":" << tn << ",\"fn\":" << fn
              << ",\"mult_ms\":" << std::setprecision(3) << multTime
              << ",\"ges_ms\":" << gesTime
              << ",\"sign_ms\":" << signTime
              << ",\"server_total_ms\":" << serverTotal
              << ",\"encrypt_ms\":" << encryptTime
              << ",\"decrypt_ms\":" << decryptTime
              << ",\"ct_MB\":" << std::setprecision(2) << ctMB
              << ",\"keygen_ms\":" << std::setprecision(0) << keygenTime
              << "}\n";
}

// ═══════════════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════════════

int main() {
    std::cout << "╔══════════════════════════════════════════════════════════╗\n";
    std::cout << "║  CKKS Face Matching Benchmark (OpenFHE)                 ║\n";
    std::cout << "║  Column-wise Encoding + GroupEvalSum + Sign              ║\n";
    std::cout << "╚══════════════════════════════════════════════════════════╝\n";

    // Configuration 1: Minimal depth (smallest possible)
    runBenchmark({
        .d = 512,
        .multDepth = 10,
        .scaleBits = 40,
        .threshold = 0.7,
        .name = "Minimal (depth=10, d=512)"
    });

    // Configuration 2: Low depth
    runBenchmark({
        .d = 512,
        .multDepth = 15,
        .scaleBits = 40,
        .threshold = 0.7,
        .name = "Low (depth=15, d=512)"
    });

    // Configuration 3: Medium depth (recommended)
    runBenchmark({
        .d = 512,
        .multDepth = 25,
        .scaleBits = 50,
        .threshold = 0.7,
        .name = "Medium (depth=25, d=512)"
    });

    // Configuration 4: Low depth with d=128 (smaller embedding → higher M)
    runBenchmark({
        .d = 128,
        .multDepth = 15,
        .scaleBits = 40,
        .threshold = 0.7,
        .name = "Low (depth=15, d=128)"
    });

    return 0;
}
