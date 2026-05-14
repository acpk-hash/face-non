"""
CKKS Parameter Explorer for Privacy-Preserving Face Identification
===================================================================
Explores the trade-off space between security, performance, and communication
for CKKS-based homomorphic face matching.

Key parameters to explore:
  - Ring dimension N (security ↔ slot count)
  - Multiplicative depth D (Sign precision ↔ ciphertext size)
  - Scale Δ (precision ↔ noise budget)
  - Batch capacity M = N/(2d) (throughput ↔ per-CT cost)

Reference: HE Standard v1.1 (https://homomorphicencryption.org/standard/)
"""

import numpy as np
import json
import os

# ── HE Standard Security Estimates ──────────────────────────────────────
# Based on the Homomorphic Encryption Standard (2018)
# Table 1: Minimum ring dimension N for 128-bit security
# Format: {log2(q): min_log2(N)}
HE_SECURITY_TABLE = {
    # log2(q) : min log2(N) for 128-bit security
    27:  10,   # q ≈ 2^27  → N ≥ 2^10 = 1024
    54:  11,   # q ≈ 2^54  → N ≥ 2^11 = 2048
    109: 12,   # q ≈ 2^109 → N ≥ 2^12 = 4096
    218: 13,   # q ≈ 2^218 → N ≥ 2^13 = 8192
    438: 14,   # q ≈ 2^438 → N ≥ 2^14 = 16384
    881: 15,   # q ≈ 2^881 → N ≥ 2^15 = 32768
    1770: 16,  # q ≈ 2^1770→ N ≥ 2^16 = 65536
    3557: 17,  # q ≈ 2^3557→ N ≥ 2^17 = 131072
}

def min_ring_dim_for_security(log_q, target_security=128):
    """
    Given log2(q), return minimum log2(N) for target security level.
    Uses linear interpolation between HE Standard table entries.
    """
    log_qs = sorted(HE_SECURITY_TABLE.keys())
    log_ns = [HE_SECURITY_TABLE[q] for q in log_qs]
    
    if log_q <= log_qs[0]:
        return log_ns[0]
    if log_q >= log_qs[-1]:
        return log_ns[-1]
    
    for i in range(len(log_qs) - 1):
        if log_qs[i] <= log_q <= log_qs[i + 1]:
            frac = (log_q - log_qs[i]) / (log_qs[i + 1] - log_qs[i])
            return int(np.ceil(log_ns[i] + frac * (log_ns[i + 1] - log_ns[i])))
    return log_ns[-1]


# ── Sign Function Depth Configurations ──────────────────────────────────
# Composite minimax polynomial: f = f_G ∘ f_F^{n_F}
# Each f_F or f_G of degree-(2k+1) uses Paterson-Stockmeyer: depth ≈ 2*ceil(log2(k+1))
SIGN_CONFIGS = {
    "high_precision": {  # FPHC baseline (α=66, ε=2^{-16})
        "name": "FPHC (α=66)",
        "alpha": 66, "epsilon": 2**(-16),
        "g": 5, "ell": 3, "n_F": 2,
        "depth_sign": 40,    # 10 polynomial evaluations
        "precision_bits": 16,
    },
    "medium_precision": {  # Our scheme (α=28, ε=2^{-8})
        "name": "Ours-Medium (α=28)",
        "alpha": 28, "epsilon": 2**(-8),
        "g": 4, "ell": 2, "n_F": 2,
        "depth_sign": 24,    # 6 polynomial evaluations
        "precision_bits": 8,
    },
    "low_precision": {  # Aggressive (α=14, ε=2^{-4})
        "name": "Ours-Low (α=14)",
        "alpha": 14, "epsilon": 2**(-4),
        "g": 3, "ell": 2, "n_F": 1,
        "depth_sign": 14,    # 3 polynomial evaluations
        "precision_bits": 4,
    },
}


def compute_ckks_params(d, sign_config_name, scale_bits=60, special_primes=1):
    """
    Compute full CKKS parameter set for face identification.
    
    Args:
        d: embedding dimension (512 for FaceNet)
        sign_config_name: key into SIGN_CONFIGS
        scale_bits: bits per scale level (typically 40-60)
        special_primes: number of special primes for key-switching
    
    Returns:
        dict with all parameters and derived quantities
    """
    sign_cfg = SIGN_CONFIGS[sign_config_name]
    D_sign = sign_cfg["depth_sign"]
    
    # Total multiplicative depth
    # 1 (cipher×plain mult) + 0 (GroupEvalSum, free) + D_sign
    mult_depth = 1 + D_sign
    
    # Modulus chain: mult_depth regular primes + special_primes
    # Each regular prime ≈ scale_bits
    # Special primes ≈ mult_depth * scale_bits (for key-switching)
    num_regular_primes = mult_depth + 1  # +1 for initial level
    log_q = num_regular_primes * scale_bits + special_primes * scale_bits
    
    # Ring dimension for 128-bit security
    log_N = min_ring_dim_for_security(log_q)
    N = 2 ** log_N
    N_slots = N // 2
    
    # Batch capacity
    M = N_slots // d
    
    # Ciphertext size (bytes)
    # CKKS CT = 2 polynomials × N coefficients × ceil(log_q/8) bytes each
    ct_bytes = 2 * N * (log_q // 8 + 1)
    ct_MB = ct_bytes / (1024 * 1024)
    
    # Rotation keys size
    # log2(d) rotation keys for GroupEvalSum, each ≈ 2 × ct_size
    n_rot_keys = int(np.ceil(np.log2(d)))
    rot_key_bytes = n_rot_keys * 2 * ct_bytes
    rot_key_MB = rot_key_bytes / (1024 * 1024)
    
    # Communication analysis (per query)
    # Uplink: 1 CT (query)
    uplink_MB = ct_MB
    # Downlink: ceil(M_candidates / M) CTs (results)
    # M_candidates depends on K-Means routing, we parametrize it
    
    return {
        "d": d,
        "sign_config": sign_cfg["name"],
        "sign_precision_bits": sign_cfg["precision_bits"],
        "epsilon": sign_cfg["epsilon"],
        "mult_depth": mult_depth,
        "scale_bits": scale_bits,
        "log_q": log_q,
        "log_N": log_N,
        "N": N,
        "N_slots": N_slots,
        "M_batch": M,
        "ct_bytes": ct_bytes,
        "ct_MB": round(ct_MB, 2),
        "rot_key_MB": round(rot_key_MB, 2),
        "uplink_MB": round(uplink_MB, 2),
        "n_rot_keys": n_rot_keys,
        "security_bits": 128,
    }


def analyze_tradeoffs(d=512):
    """
    Comprehensive trade-off analysis across parameter choices.
    """
    print("=" * 80)
    print(f"CKKS Parameter Trade-off Analysis (d={d})")
    print("=" * 80)
    
    results = []
    
    for sign_name in ["low_precision", "medium_precision", "high_precision"]:
        for scale_bits in [40, 50, 60]:
            params = compute_ckks_params(d, sign_name, scale_bits)
            results.append(params)
            
    # Print table
    print(f"\n{'Config':<22} {'Depth':>5} {'log₂q':>6} {'log₂N':>5} "
          f"{'N_slots':>8} {'M_batch':>7} {'|CT| MB':>8} {'↑ MB':>6} "
          f"{'ε':>10} {'Prec':>4}")
    print("-" * 100)
    
    for p in results:
        print(f"{p['sign_config']+'(Δ='+str(p['scale_bits'])+')' :<22} "
              f"{p['mult_depth']:>5} {p['log_q']:>6} {p['log_N']:>5} "
              f"{p['N_slots']:>8} {p['M_batch']:>7} {p['ct_MB']:>8.1f} "
              f"{p['uplink_MB']:>6.1f} "
              f"{p['epsilon']:>10.1e} {p['sign_precision_bits']:>4}")
    
    # Communication comparison with TFHE
    print("\n" + "=" * 80)
    print("Communication Comparison: CKKS vs TFHE (CM-BioVite)")
    print("=" * 80)
    
    # TFHE numbers from BioVite experiments
    tfhe_glwe_bytes = 12386     # GLWE query
    tfhe_ggsw_bytes = 172019    # per GGSW template
    tfhe_score_bytes = 9315     # per encrypted score
    
    print(f"\n{'Metric':<30} {'TFHE (w=4)':>15} {'CKKS (α=28,Δ=50)':>18} {'CKKS (α=14,Δ=40)':>18}")
    print("-" * 85)
    
    for M_cand in [6, 50, 176]:
        p_med = compute_ckks_params(d, "medium_precision", 50)
        p_low = compute_ckks_params(d, "low_precision", 40)
        
        # TFHE
        tfhe_up = tfhe_glwe_bytes / 1024  # KB
        tfhe_down = (M_cand // 4 + 1) * tfhe_score_bytes * 4 / 1024  # KB (CM-GLWE returns)
        tfhe_total = tfhe_up + tfhe_down
        
        # CKKS
        n_cts_med = max(1, int(np.ceil(M_cand / p_med['M_batch'])))
        n_cts_low = max(1, int(np.ceil(M_cand / p_low['M_batch'])))
        ckks_up_med = p_med['ct_MB'] * 1024  # KB
        ckks_down_med = n_cts_med * p_med['ct_MB'] * 1024
        ckks_up_low = p_low['ct_MB'] * 1024
        ckks_down_low = n_cts_low * p_low['ct_MB'] * 1024
        
        print(f"  M={M_cand:>3} candidates:")
        print(f"    {'Uplink':<26} {tfhe_up:>12.1f} KB {ckks_up_med:>15.1f} KB {ckks_up_low:>15.1f} KB")
        print(f"    {'Downlink':<26} {tfhe_down:>12.1f} KB {ckks_down_med:>15.1f} KB {ckks_down_low:>15.1f} KB")
        print(f"    {'Total':<26} {tfhe_total:>12.1f} KB {(ckks_up_med+ckks_down_med):>15.1f} KB {(ckks_up_low+ckks_down_low):>15.1f} KB")
        print(f"    {'# CTs (down)':<26} {M_cand//4+1:>12d}    {n_cts_med:>15d}    {n_cts_low:>15d}")
    
    # Computation comparison
    print("\n" + "=" * 80)
    print("Computation Analysis")
    print("=" * 80)
    
    # BioVite TFHE timings (from EXPERIMENT_REPORT.md)
    tfhe_inner_prod_ms = 0.101  # per pair
    tfhe_ggsw_encrypt_ms = 6.244
    
    # CKKS estimated timings (based on OpenFHE benchmarks for similar params)
    # Reference: OpenFHE benchmark results, CKKS N=2^16
    # Mult(ct,pt): ~0.5ms, Rotation: ~3ms, EvalPoly(degree 9): ~15ms
    ckks_timings = {
        "low_precision": {
            "mult_ct_pt_ms": 0.3,     # cipher × plain (cheaper than ct×ct)
            "rotation_ms": 2.0,        # per rotation
            "sign_eval_ms": 50,        # 3 polynomial evaluations
            "n_rotations": int(np.ceil(np.log2(d))),
        },
        "medium_precision": {
            "mult_ct_pt_ms": 0.5,
            "rotation_ms": 3.0,
            "sign_eval_ms": 120,       # 6 polynomial evaluations  
            "n_rotations": int(np.ceil(np.log2(d))),
        },
        "high_precision": {
            "mult_ct_pt_ms": 0.8,
            "rotation_ms": 5.0,
            "sign_eval_ms": 300,       # 10 polynomial evaluations
            "n_rotations": int(np.ceil(np.log2(d))),
        },
    }
    
    print(f"\n{'Config':<25} {'Mult':>8} {'GES':>8} {'Sign':>8} {'Total':>8} {'Per-cand':>10}")
    print("-" * 75)
    
    for name, t in ckks_timings.items():
        params = compute_ckks_params(d, name, 50)
        mult_time = t["mult_ct_pt_ms"]
        ges_time = t["n_rotations"] * t["rotation_ms"]
        sign_time = t["sign_eval_ms"]
        total = mult_time + ges_time + sign_time
        per_cand = total / params["M_batch"]
        
        print(f"  CKKS {SIGN_CONFIGS[name]['name']:<19} "
              f"{mult_time:>6.1f}ms {ges_time:>6.1f}ms {sign_time:>6.1f}ms "
              f"{total:>6.1f}ms {per_cand:>8.3f}ms")
    
    # TFHE comparison
    for M_cand in [6, 176]:
        cm_groups = M_cand // 4 + 1
        tfhe_phase1 = M_cand * tfhe_inner_prod_ms  # standard BioVite
        cm_phase1 = cm_groups * tfhe_inner_prod_ms * 4 / 1.31  # CM-GGSW amortized
        # CM-PBS phase 2 (estimated ~12ms per w=4 batch at N=512)
        cm_pbs_per_batch = 12.0
        cm_phase2 = cm_groups * cm_pbs_per_batch
        
        print(f"\n  TFHE BioVite (M={M_cand}):   Phase1={tfhe_phase1:.1f}ms")
        print(f"  TFHE CM-BioVite (M={M_cand}): Phase1={cm_phase1:.1f}ms + Phase2(PBS)={cm_phase2:.1f}ms = {cm_phase1+cm_phase2:.1f}ms")
    
    return results


def recommended_params(d=512):
    """
    Return the recommended parameter set for the paper.
    """
    # We recommend medium precision (α=28) with scale=50 bits
    # This gives the best trade-off:
    #  - 8-bit threshold precision (sufficient for cos similarity)
    #  - Moderate ciphertext size (~34 MB)
    #  - 128-bit security
    
    params = compute_ckks_params(d, "medium_precision", scale_bits=50)
    
    # Also compute the aggressive low-precision variant for comparison
    params_low = compute_ckks_params(d, "low_precision", scale_bits=40)
    
    print("\n" + "=" * 80)
    print("RECOMMENDED PARAMETER SETS")
    print("=" * 80)
    
    for label, p in [("Primary (α=28, Δ=50)", params), 
                      ("Aggressive (α=14, Δ=40)", params_low)]:
        print(f"\n  {label}:")
        print(f"    Ring dim N        = 2^{p['log_N']} = {p['N']:,}")
        print(f"    Slot count        = {p['N_slots']:,}")
        print(f"    Batch capacity M  = {p['M_batch']}")
        print(f"    Mult depth        = {p['mult_depth']}")
        print(f"    log₂(q)           = {p['log_q']} bits")
        print(f"    Scale Δ           = 2^{p['scale_bits']}")
        print(f"    |CT|              = {p['ct_MB']:.1f} MB")
        print(f"    Uplink            = {p['uplink_MB']:.1f} MB")
        print(f"    Rot keys          = {p['rot_key_MB']:.1f} MB ({p['n_rot_keys']} keys)")
        print(f"    Security          = {p['security_bits']}-bit")
        print(f"    Sign precision    = {p['sign_precision_bits']}-bit (ε={p['epsilon']:.1e})")
    
    return params, params_low


def save_params(output_dir=None):
    """Save recommended parameters to JSON config files."""
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "config")
    params_med, params_low = recommended_params()
    
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, "params_ckks_medium.json"), 'w') as f:
        json.dump(params_med, f, indent=2, default=str)
    
    with open(os.path.join(output_dir, "params_ckks_low.json"), 'w') as f:
        json.dump(params_low, f, indent=2, default=str)
    
    # TFHE params (from BioVite)
    tfhe_params = {
        "k": 3,
        "N": 512,
        "decomp_level": 2,
        "decomp_base_log": 10,
        "w": 4,  # CM batch width
        "scale": 500,
        "glwe_dim": 3,
        "lwe_dim_after_ks": 783,
        "pbs_N": 512,
        "security_bits": 128,
        "ggsw_bytes": 172019,
        "glwe_bytes": 12386,
        "score_bytes": 9315,
        "inner_prod_ms": 0.101,
        "ggsw_encrypt_ms": 6.244,
        "glwe_encrypt_ms": 0.364,
        "cm_speedup": 1.31,
        "cm_pbs_per_batch_ms": 12.0,
    }
    
    with open(os.path.join(output_dir, "params_tfhe.json"), 'w') as f:
        json.dump(tfhe_params, f, indent=2)
    
    print(f"\nSaved to {output_dir}/")


if __name__ == "__main__":
    results = analyze_tradeoffs(d=512)
    save_params()
