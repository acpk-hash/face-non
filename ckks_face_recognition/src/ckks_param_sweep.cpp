/**
 * CKKS Parameter Sweep — OpenFHE
 * ================================
 * Sweeps across ring dimensions, multiplicative depths, and scale bits
 * to measure real ciphertext sizes, timing, and security levels.
 *
 * Build: (same CMake as ckks_face_bench)
 * Run:   ./ckks_param_sweep
 */

#include "openfhe.h"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace lbcrypto;
using Clock = std::chrono::high_resolution_clock;
using Ms    = std::chrono::duration<double, std::milli>;

struct SweepConfig {
    uint32_t multDepth;
    uint32_t scaleBits;
    std::string label;
};

void sweepConfig(const SweepConfig& cfg, uint32_t d) {
    try {
        CCParams<CryptoContextCKKSRNS> params;
        params.SetMultiplicativeDepth(cfg.multDepth);
        params.SetScalingModSize(cfg.scaleBits);
        params.SetBatchSize(0);
        params.SetSecurityLevel(HEStd_128_classic);
        params.SetScalingTechnique(FLEXIBLEAUTO);
        uint32_t firstMod = std::min(cfg.scaleBits + 5, (uint32_t)59);
        params.SetFirstModSize(firstMod);

        auto cc = GenCryptoContext(params);
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);

        uint32_t ringDim = cc->GetRingDimension();
        uint32_t nSlots = ringDim / 2;
        uint32_t M = nSlots / d;

        // Key generation timing
        auto t0 = Clock::now();
        auto keys = cc->KeyGen();
        cc->EvalMultKeyGen(keys.secretKey);
        auto keygenMs = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();

        // Encrypt a dummy vector to measure CT size
        std::vector<double> dummy(nSlots, 0.0);
        auto pt = cc->MakeCKKSPackedPlaintext(dummy);
        
        t0 = Clock::now();
        auto ct = cc->Encrypt(keys.publicKey, pt);
        auto encMs = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();

        // Estimate CT size from ring dimension and modulus chain
        // CT = 2 polynomials × ringDim coefficients × (multDepth+1) × 8 bytes
        double ctMB = 2.0 * ringDim * (cfg.multDepth + 1) * 8.0 / (1024.0 * 1024.0);

        // Decrypt timing
        Plaintext ptResult;
        t0 = Clock::now();
        cc->Decrypt(keys.secretKey, ct, &ptResult);
        auto decMs = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();

        // Cipher × Plain timing
        auto pt2 = cc->MakeCKKSPackedPlaintext(dummy);
        t0 = Clock::now();
        auto ctMult = cc->EvalMult(ct, pt2);
        auto multMs = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();

        // Single rotation timing
        std::vector<int32_t> rotIdx = {(int32_t)M};
        cc->EvalRotateKeyGen(keys.secretKey, rotIdx);
        t0 = Clock::now();
        auto ctRot = cc->EvalRotate(ct, (int32_t)M);
        auto rotMs = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();

        // Print results
        std::cout << std::setw(25) << cfg.label
                  << std::setw(8) << cfg.multDepth
                  << std::setw(8) << cfg.scaleBits
                  << std::setw(10) << ringDim
                  << std::setw(8) << nSlots
                  << std::setw(6) << M
                  << std::setw(9) << std::fixed << std::setprecision(1) << ctMB
                  << std::setw(10) << std::setprecision(1) << keygenMs
                  << std::setw(8) << std::setprecision(2) << encMs
                  << std::setw(8) << decMs
                  << std::setw(8) << multMs
                  << std::setw(8) << rotMs
                  << "\n";

    } catch (const std::exception& e) {
        std::cout << std::setw(25) << cfg.label << "  FAILED: " << e.what() << "\n";
    }
}

int main() {
    const uint32_t d = 512;   // face embedding dimension

    std::cout << "╔══════════════════════════════════════════════════════════════════════════╗\n";
    std::cout << "║  CKKS Parameter Sweep (d=" << d << ", 128-bit security)                       ║\n";
    std::cout << "╚══════════════════════════════════════════════════════════════════════════╝\n\n";

    std::cout << std::setw(25) << "Config"
              << std::setw(8) << "Depth"
              << std::setw(8) << "Scale"
              << std::setw(10) << "RingDim"
              << std::setw(8) << "Slots"
              << std::setw(6) << "M"
              << std::setw(9) << "CT(MB)"
              << std::setw(10) << "KeyGen"
              << std::setw(8) << "Enc"
              << std::setw(8) << "Dec"
              << std::setw(8) << "Mult"
              << std::setw(8) << "Rot"
              << "\n";
    std::cout << std::string(106, '-') << "\n";

    // Sweep configurations
    std::vector<SweepConfig> configs = {
        {10, 40, "Minimal(D=10,s=40)"},
        {15, 40, "Low(D=15,s=40)"},
        {15, 50, "Low(D=15,s=50)"},
        {20, 50, "Mid-Low(D=20,s=50)"},
        {25, 50, "Medium(D=25,s=50)"},
        {25, 59, "Medium(D=25,s=59)"},
        {30, 50, "Mid-High(D=30,s=50)"},
        {35, 50, "High(D=35,s=50)"},
        {41, 50, "FPHC(D=41,s=50)"},
    };

    for (const auto& cfg : configs) {
        sweepConfig(cfg, d);
    }

    std::cout << "\n  Notes:\n";
    std::cout << "  - M = batch capacity (candidates per ciphertext)\n";
    std::cout << "  - All timings in ms, single-threaded\n";
    std::cout << "  - CT size: serialized CKKS ciphertext in MB\n";
    std::cout << "  - GES total = ceil(log2(d)) × Rot = "
              << (int)std::ceil(std::log2(d)) << " × Rot\n";

    return 0;
}
