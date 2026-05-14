"""
Funshade Baseline Benchmark for Privacy-Preserving Face Matching.
================================================================
Benchmarks the FSS-based face matching protocol from:
  de Cock et al., "Funshade: Function Secret Sharing for Two-Party
  Secure Thresholded Distance Evaluation", PoPETs 2023.

Prerequisites:
  git clone https://github.com/ibarrond/funshade.git
  cd funshade && pip install .

Usage:
  python benchmark_funshade.py
"""

import time
import json
import numpy as np

try:
    import funshade
except ImportError:
    print("ERROR: funshade not installed.")
    print("Install with: git clone https://github.com/ibarrond/funshade.git && cd funshade && pip install .")
    exit(1)


def run_funshade_benchmark(K, l=512, theta=0.7, max_el=2**12, n_runs=3):
    """Run funshade FSS-based face matching benchmark.

    Args:
        K: Number of templates in database
        l: Feature vector dimension (512 for face)
        theta: Matching threshold
        max_el: Quantization max element
        n_runs: Number of runs for averaging
    """
    rng = np.random.default_rng(seed=42)

    # Generate random templates
    def sample_templates(n, d):
        t = rng.uniform(-1, 1, size=(n, d))
        return t / np.linalg.norm(t, axis=1, keepdims=True)

    x_float = sample_templates(1, l).flatten()
    Y_float = sample_templates(K, l)

    # Quantize
    x = (x_float * max_el).astype(funshade.DTYPE)
    Y = (Y_float * max_el).astype(funshade.DTYPE)
    theta_fp = int(theta * (max_el ** 2))

    timings = {"setup": [], "share": [], "online": [], "total": []}
    comm_bytes = 0

    for run in range(n_runs):
        # --- Offline: Setup ---
        t0 = time.perf_counter()
        d_x0, d_x1, d_y0, d_y1, d_xy0, d_xy1, r_in0, r_in1, k0, k1 = \
            funshade.setup(K, l, theta_fp)
        t_setup = time.perf_counter() - t0

        # Secret share Y
        d_y = d_y0 + d_y1
        t0 = time.perf_counter()
        D_y = funshade.share(K, l, Y.flatten(), d_y)
        t_share = time.perf_counter() - t0

        # --- Online: Query ---
        d_x = d_x0 + d_x1
        t0 = time.perf_counter()

        # Share query
        D_x = funshade.share(K, l, np.tile(x, K), d_x)

        # Compute masked distances (both parties)
        z_hat_0 = funshade.eval_dist(K, l, 0,
            r_in0, D_x, D_y, d_x0, d_y0, d_xy0)
        z_hat_1 = funshade.eval_dist(K, l, 1,
            r_in1, D_x, D_y, d_x1, d_y1, d_xy1)

        # Evaluate sign (threshold comparison)
        # eval_sign(K, j, k_j, z_hat_j, z_hat_nj)
        o_0 = funshade.eval_sign(K, 0, k0, z_hat_0, z_hat_1)
        o_1 = funshade.eval_sign(K, 1, k1, z_hat_1, z_hat_0)
        result = o_0 + o_1  # Additive shares → reconstruct

        t_online = time.perf_counter() - t0

        timings["setup"].append(t_setup * 1000)
        timings["share"].append(t_share * 1000)
        timings["online"].append(t_online * 1000)
        timings["total"].append((t_setup + t_share + t_online) * 1000)

        # Communication: D_x (K*l elements) + D_y (K*l elements) + z_hat (K elements) x 2
        if run == 0:
            elem_bytes = np.dtype(funshade.DTYPE).itemsize
            comm_bytes = (2 * K * l + 2 * K) * elem_bytes

    # Compute plaintext ground truth for accuracy
    plain_scores = x_float @ Y_float.T
    plain_decisions = (plain_scores > theta).astype(int)
    fss_decisions = result[:K] if len(result) >= K else result

    n_correct = np.sum(plain_decisions == fss_decisions)
    accuracy = n_correct / K * 100

    return {
        "K": K,
        "d": l,
        "theta": theta,
        "setup_ms": np.mean(timings["setup"]),
        "share_ms": np.mean(timings["share"]),
        "online_ms": np.mean(timings["online"]),
        "total_ms": np.mean(timings["total"]),
        "comm_bytes": comm_bytes,
        "comm_kb": comm_bytes / 1024,
        "accuracy_pct": accuracy,
        "n_runs": n_runs,
    }


def main():
    print("=" * 60)
    print("  Funshade FSS Baseline Benchmark")
    print("  d=512, theta=0.7, max_el=4096")
    print("=" * 60)
    print()

    results = []
    for K in [30, 122, 491, 1966]:
        print(f"Running K={K}...", end=" ", flush=True)
        r = run_funshade_benchmark(K, l=512, theta=0.7)
        results.append(r)
        print(f"total={r['total_ms']:.1f}ms, online={r['online_ms']:.1f}ms, "
              f"comm={r['comm_kb']:.0f}KB, acc={r['accuracy_pct']:.1f}%")

    output = {
        "system": "Funshade (FSS)",
        "paper": "de Cock et al., PoPETs 2023",
        "repo": "https://github.com/ibarrond/funshade",
        "feature_dim": 512,
        "threshold": 0.7,
        "results": results,
    }

    with open("funshade_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to funshade_results.json")


if __name__ == "__main__":
    main()
