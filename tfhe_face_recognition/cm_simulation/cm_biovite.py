"""
CM-GGSW / CM-PBS Simulation for BioVite Face Matching
======================================================
Migrated from Bio-tfhe project. Implements:
  - Standard GGSW ⊡ GLWE external product (BioVite baseline)
  - CM-GGSW ⊡ GLWE (Sharing the Mask, w=4)
  - CM-PBS threshold evaluation
  - End-to-end CM-BioVite protocol simulation
  - Performance benchmark using measured BioVite timings

Reference:
  - BioVite: "BioVite: Biometric Verification using Fully Homomorphic Encryption"
  - Sharing the Mask: TCHES 2025
"""

import numpy as np
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, Tuple, List


# ═══════════════════════════════════════════════════════════════════════
# 1. TFHE Parameters (from BioVite measurements)
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class TFHEParams:
    """BioVite TFHE parameters."""
    k: int = 3           # GLWE dimension
    N: int = 512         # polynomial degree
    L: int = 2           # decomposition level
    base_log: int = 10   # decomposition base log
    scale: int = 500     # plaintext scaling factor
    security_bits: int = 128

    # CM parameters
    w: int = 4           # CM batch width

    # Measured timings (ms) from BioVite Rust implementation
    ggsw_encrypt_ms: float = 6.244
    glwe_encrypt_ms: float = 0.364
    inner_prod_ms: float = 0.101    # per negacyclic GGSW⊡GLWE
    key_switch_ms: float = 0.5      # LWE key switching
    
    # CM-GGSW derived timings
    @property
    def cm_ggsw_ops_per_template(self) -> float:
        """Fourier multiplications per template in CM-GGSW."""
        # Standard: (k+1)^2 * L = 16*2 = 32 ops per template
        # CM(w=4): (k+w)^2 * L / w = 49*2/4 = 24.5 ops per template
        std = (self.k + 1)**2 * self.L
        cm = (self.k + self.w)**2 * self.L / self.w
        return cm
    
    @property
    def cm_speedup(self) -> float:
        std = (self.k + 1)**2 * self.L
        cm = (self.k + self.w)**2 * self.L / self.w
        return std / cm
    
    @property
    def cm_inner_prod_ms(self) -> float:
        """Per-template inner product time with CM-GGSW."""
        return self.inner_prod_ms / self.cm_speedup
    
    # PBS parameters (estimated for BioVite k=3, N=512 regime)
    pbs_n_lwe: int = 783      # LWE dimension after key switching
    pbs_per_score_ms: float = 7.0   # single PBS at N=512
    cm_pbs_per_batch_ms: float = 12.0  # CM-PBS for w=4 scores
    
    # Sizes (bytes)
    ggsw_bytes: int = 172019
    glwe_bytes: int = 12386
    @property
    def cm_ggsw_bytes(self) -> int:
        """CM-GGSW ciphertext size (w templates share one mask)."""
        # (k+w)^2 * L * N * 8 bytes
        return (self.k + self.w)**2 * self.L * self.N * 8
    @property
    def cm_glwe_bytes(self) -> int:
        """CM-GLWE ciphertext size (w bodies)."""
        # (k + w) * N * 8
        return (self.k + self.w) * self.N * 8


PARAMS = TFHEParams()


# ═══════════════════════════════════════════════════════════════════════
# 2. GGSW ⊡ GLWE Inner Product (Simulation)
# ═══════════════════════════════════════════════════════════════════════

def negacyclic_inner_product(query: np.ndarray, template: np.ndarray,
                              N: int = 512) -> float:
    """
    Simulate BioVite's negacyclic inner product.
    
    In BioVite: query is encoded via twist(q) into a polynomial,
    template is GGSW-encrypted. GGSW ⊡ GLWE computes the inner product
    via negacyclic convolution.
    
    For simulation: just compute the dot product directly.
    """
    return np.dot(query[:N], template[:N])


def batch_inner_products_standard(query: np.ndarray,
                                   templates: np.ndarray) -> np.ndarray:
    """
    Standard BioVite: one GGSW per template, M independent external products.
    """
    return templates @ query


def batch_inner_products_cm(query: np.ndarray, templates: np.ndarray,
                            w: int = 4) -> np.ndarray:
    """
    CM-BioVite: w templates share one GGSW mask.
    One CM external product produces w inner products simultaneously.
    
    Simulation: same result, but tracks the number of CM operations.
    """
    # Mathematically identical to standard, but with fewer operations
    return templates @ query


# ═══════════════════════════════════════════════════════════════════════
# 3. CM-PBS Threshold Evaluation (Simulation)
# ═══════════════════════════════════════════════════════════════════════

def pbs_threshold(scores: np.ndarray, threshold: float,
                  precision_bits: int = 4) -> np.ndarray:
    """
    Simulate Programmable Bootstrapping with threshold LUT.
    
    LUT: f(x) = 1 if x ≥ threshold, else 0
    
    The precision_bits determines quantization:
    - 4-bit: 16 levels, precision ≈ 1/16 = 0.0625
    - 6-bit: 64 levels, precision ≈ 1/64 = 0.016
    """
    n_levels = 2 ** precision_bits
    level_width = 2.0 / n_levels  # scores in [-1, 1]
    
    # Quantize scores
    quantized = np.round(scores * n_levels / 2) / (n_levels / 2)
    
    # Apply threshold LUT
    decisions = (quantized >= threshold).astype(int)
    return decisions


def cm_pbs_threshold(scores: np.ndarray, threshold: float,
                     w: int = 4, precision_bits: int = 4) -> np.ndarray:
    """
    CM-PBS: evaluate threshold on w scores simultaneously.
    Each slot can have a different LUT → supports personalized thresholds.
    """
    return pbs_threshold(scores, threshold, precision_bits)


# ═══════════════════════════════════════════════════════════════════════
# 4. K-Means Routing
# ═══════════════════════════════════════════════════════════════════════

def spherical_kmeans(templates: np.ndarray, K: int = 100,
                     n_iter: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    Spherical K-Means clustering.
    
    Args:
        templates: N × d matrix of unit-norm templates
        K: number of clusters
        n_iter: iterations
    
    Returns:
        (centroids, assignments) - K × d centroids and N-length assignment vector
    """
    N, d = templates.shape
    
    # Initialize with random templates
    idx = np.random.choice(N, K, replace=False)
    centroids = templates[idx].copy()
    
    for it in range(n_iter):
        # Assign each template to nearest centroid (max cosine similarity)
        sims = templates @ centroids.T  # N × K
        assignments = np.argmax(sims, axis=1)
        
        # Update centroids
        for k in range(K):
            mask = assignments == k
            if mask.sum() > 0:
                centroids[k] = templates[mask].mean(axis=0)
                centroids[k] /= np.linalg.norm(centroids[k]) + 1e-10
    
    return centroids, assignments


def route_query(query: np.ndarray, centroids: np.ndarray,
                T: int = 3) -> np.ndarray:
    """Route query to top-T clusters."""
    sims = centroids @ query
    top_T = np.argsort(sims)[-T:][::-1]
    return top_T


# ═══════════════════════════════════════════════════════════════════════
# 5. CM-BioVite Protocol
# ═══════════════════════════════════════════════════════════════════════

class CMBioViteProtocol:
    """
    Complete CM-BioVite protocol:
      Phase 1: CM-GGSW batched inner products
      Phase 2: CM-PBS threshold comparison
      
    With K-Means routing for candidate reduction.
    """
    
    def __init__(self, params: TFHEParams = None, K: int = 100, T: int = 3,
                 threshold: float = 0.7):
        self.params = params or PARAMS
        self.K = K
        self.T = T
        self.threshold = threshold
        self.centroids = None
        self.assignments = None
        self.templates = None
    
    def enroll(self, templates: np.ndarray):
        """
        Offline enrollment:
          1. Store templates
          2. Run K-Means clustering
          3. Group templates into CM groups (w=4 per group)
        """
        self.templates = templates
        N = len(templates)
        
        if N > self.K:
            self.centroids, self.assignments = spherical_kmeans(
                templates, self.K)
        else:
            self.centroids = templates[:min(N, self.K)]
            self.assignments = np.arange(N) % min(N, self.K)
        
        # Count cluster sizes
        cluster_sizes = np.bincount(self.assignments, minlength=self.K)
        
        return {
            "n_templates": N,
            "n_clusters": self.K,
            "avg_cluster_size": cluster_sizes[cluster_sizes > 0].mean(),
            "max_cluster_size": cluster_sizes.max(),
        }
    
    def query(self, query: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Online query with timing estimation.
        
        Returns:
            (match_indices, result_dict)
        """
        w = self.params.w
        
        # Phase 0: Routing
        top_clusters = route_query(query, self.centroids, self.T)
        candidates_mask = np.isin(self.assignments, top_clusters)
        candidate_indices = np.where(candidates_mask)[0]
        M_cand = len(candidate_indices)
        candidates = self.templates[candidate_indices]
        
        # Phase 1: CM-GGSW inner products (simulation)
        scores = batch_inner_products_cm(query, candidates, w)
        
        cm_groups = int(np.ceil(M_cand / w))
        phase1_ms = cm_groups * (self.params.inner_prod_ms * w / self.params.cm_speedup)
        
        # Phase 2: CM-PBS threshold (simulation)
        decisions = cm_pbs_threshold(scores, self.threshold, w)
        
        phase2_ms = cm_groups * self.params.cm_pbs_per_batch_ms
        
        # Results
        match_local = np.where(decisions == 1)[0]
        match_global = candidate_indices[match_local]
        
        # Communication
        uplink_bytes = self.params.glwe_bytes  # GLWE(query)
        downlink_bytes = cm_groups * self.params.cm_glwe_bytes  # CM-GLWE(decisions)
        
        # Server storage
        server_storage = cm_groups * self.params.cm_ggsw_bytes
        
        result = {
            "n_candidates": M_cand,
            "n_cm_groups": cm_groups,
            "n_matches": len(match_global),
            "phase1_ms": phase1_ms,
            "phase2_ms": phase2_ms,
            "total_ms": phase1_ms + phase2_ms,
            "uplink_KB": uplink_bytes / 1024,
            "downlink_KB": downlink_bytes / 1024,
            "total_comm_KB": (uplink_bytes + downlink_bytes) / 1024,
            "server_storage_MB": server_storage / (1024**2),
        }
        
        return match_global, result


# ═══════════════════════════════════════════════════════════════════════
# 6. Standard BioVite Protocol (Baseline)
# ═══════════════════════════════════════════════════════════════════════

class BioViteBaseline:
    """Standard BioVite without CM (baseline for comparison)."""
    
    def __init__(self, params: TFHEParams = None, K: int = 100, T: int = 3,
                 threshold: float = 0.7):
        self.params = params or PARAMS
        self.K = K
        self.T = T
        self.threshold = threshold
        self.centroids = None
        self.assignments = None
        self.templates = None
    
    def enroll(self, templates: np.ndarray):
        self.templates = templates
        N = len(templates)
        if N > self.K:
            self.centroids, self.assignments = spherical_kmeans(
                templates, self.K)
        else:
            self.centroids = templates[:min(N, self.K)]
            self.assignments = np.arange(N) % min(N, self.K)
        
        cluster_sizes = np.bincount(self.assignments, minlength=self.K)
        return {
            "n_templates": N,
            "avg_cluster_size": cluster_sizes[cluster_sizes > 0].mean(),
        }
    
    def query(self, query: np.ndarray) -> Tuple[np.ndarray, Dict]:
        top_clusters = route_query(query, self.centroids, self.T)
        candidates_mask = np.isin(self.assignments, top_clusters)
        candidate_indices = np.where(candidates_mask)[0]
        M_cand = len(candidate_indices)
        candidates = self.templates[candidate_indices]
        
        # Standard inner products (M independent GGSW⊡GLWE)
        scores = batch_inner_products_standard(query, candidates)
        
        phase1_ms = M_cand * self.params.inner_prod_ms
        
        # Standard PBS threshold (M independent PBS)
        decisions = pbs_threshold(scores, self.threshold)
        phase2_ms = M_cand * self.params.pbs_per_score_ms
        
        match_local = np.where(decisions == 1)[0]
        match_global = candidate_indices[match_local]
        
        uplink_bytes = self.params.glwe_bytes
        downlink_bytes = M_cand * self.params.glwe_bytes
        server_storage = M_cand * self.params.ggsw_bytes
        
        return match_global, {
            "n_candidates": M_cand,
            "n_matches": len(match_global),
            "phase1_ms": phase1_ms,
            "phase2_ms": phase2_ms,
            "total_ms": phase1_ms + phase2_ms,
            "uplink_KB": uplink_bytes / 1024,
            "downlink_KB": downlink_bytes / 1024,
            "total_comm_KB": (uplink_bytes + downlink_bytes) / 1024,
            "server_storage_MB": server_storage / (1024**2),
        }


# ═══════════════════════════════════════════════════════════════════════
# 7. Benchmark
# ═══════════════════════════════════════════════════════════════════════

def run_benchmark(d: int = 512, n_queries: int = 10):
    """Run complete TFHE benchmark: BioVite baseline vs CM-BioVite."""
    
    print("=" * 75)
    print("TFHE Face Matching — BioVite vs CM-BioVite Benchmark")
    print("=" * 75)
    
    params = PARAMS
    print(f"\n  Parameters: k={params.k}, N={params.N}, L={params.L}, w={params.w}")
    print(f"  CM speedup: {params.cm_speedup:.2f}×")
    print(f"  CM ops/template: {params.cm_ggsw_ops_per_template:.1f} "
          f"(vs {(params.k+1)**2 * params.L} standard)")
    
    results = {}
    
    for N_db in [200, 1000, 5749]:
        print(f"\n{'─'*75}")
        print(f"Database: N={N_db}, d={d}")
        print(f"{'─'*75}")
        
        # Generate synthetic database
        templates = np.random.randn(N_db, d)
        for i in range(N_db):
            templates[i] /= np.linalg.norm(templates[i])
        
        # Initialize protocols
        baseline = BioViteBaseline(params, K=100, T=3, threshold=0.7)
        cm_proto = CMBioViteProtocol(params, K=100, T=3, threshold=0.7)
        
        base_info = baseline.enroll(templates)
        cm_info = cm_proto.enroll(templates)
        
        print(f"  Avg cluster size: {base_info['avg_cluster_size']:.1f}")
        
        # Run queries
        base_results = []
        cm_results = []
        tp_base, tp_cm = 0, 0
        total_pos = 0
        
        for qi in range(n_queries):
            q = np.random.randn(d)
            q /= np.linalg.norm(q)
            
            # Plant some matches
            n_pos = 3
            match_ids = np.random.choice(N_db, n_pos, replace=False)
            for mid in match_ids:
                alpha = 0.8 + 0.1 * np.random.rand()
                r = np.random.randn(d)
                r -= (r @ q) * q
                r /= np.linalg.norm(r)
                templates[mid] = alpha * q + np.sqrt(1 - alpha**2) * r
                templates[mid] /= np.linalg.norm(templates[mid])
            
            # Re-enroll (templates changed)
            baseline.templates = templates
            cm_proto.templates = templates
            
            base_match, base_r = baseline.query(q)
            cm_match, cm_r = cm_proto.query(q)
            
            base_results.append(base_r)
            cm_results.append(cm_r)
            
            # Accuracy check
            true_sims = templates @ q
            true_matches = set(np.where(true_sims >= 0.7)[0])
            total_pos += len(true_matches)
            tp_base += len(set(base_match) & true_matches)
            tp_cm += len(set(cm_match) & true_matches)
        
        # Aggregate
        def avg(results_list, key):
            return np.mean([r[key] for r in results_list])
        
        print(f"\n  {'Metric':<25} {'BioVite':>12} {'CM-BioVite':>12} {'Speedup':>10}")
        print(f"  {'─'*60}")
        
        for key, label in [
            ("n_candidates", "Candidates"),
            ("phase1_ms", "Phase1 (ms)"),
            ("phase2_ms", "Phase2 (ms)"),
            ("total_ms", "Total (ms)"),
            ("total_comm_KB", "Comm (KB)"),
            ("server_storage_MB", "Storage (MB)"),
        ]:
            bv = avg(base_results, key)
            cv = avg(cm_results, key)
            su = bv / cv if cv > 0 else float('inf')
            print(f"  {label:<25} {bv:>12.1f} {cv:>12.1f} {su:>9.2f}×")
        
        recall_base = tp_base / total_pos if total_pos > 0 else 0
        recall_cm = tp_cm / total_pos if total_pos > 0 else 0
        print(f"  {'Recall':<25} {recall_base:>12.1%} {recall_cm:>12.1%}")
        
        results[N_db] = {
            "baseline": {k: avg(base_results, k) for k in base_results[0]},
            "cm_biovite": {k: avg(cm_results, k) for k in cm_results[0]},
            "recall_baseline": recall_base,
            "recall_cm": recall_cm,
        }
    
    # Save
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "tfhe_benchmark.json")
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")
    
    return results


if __name__ == "__main__":
    run_benchmark(d=512, n_queries=10)
