"""
Bio-tfhe 性能基准测试
对比：标准 GGSW（BioVite）vs CM-GGSW（Bio-tfhe）

实验内容：
  1. 参数验证：CM-GGSW 批量内积正确性
  2. 计算量分析：不同 N、w 下的理论加速比
  3. 实测速度：BioVite inner_prod × M 次 vs CM 分批 × ⌈M/w⌉ 次
  4. 通信压缩：w 个 GGSW vs 1 个 CM-GGSW 的体积对比
"""

import time
import numpy as np

from .params import CmTfheParams, DEFAULT_PARAMS
from .cm_core import verify_cm_batch_inner_product, CmCryptoEngine, CmSecretKey
from .server import PerformanceComparator
from .poly_arith import make_negacyclic_twist, verify_inner_product


def run_correctness_test():
    """实验 1：CM-GGSW 批量内积正确性验证（小参数快速测试）。"""
    print("\n" + "=" * 60)
    print("实验 1：CM-GGSW 批量内积正确性验证")
    print("=" * 60)

    for w in [2, 4, 8]:
        params = CmTfheParams(
            polynomial_size=16,
            glwe_dimension=1,
            packing_width=w,
            feature_dim=16,
            he_scale=10.0,
            decomp_level=3,        # B_log=10,L=3: B^L=2^30 保证 gadget 精度
            decomp_base_log=10,    # beta_noise=(k+w)*3*16*512 < delta/2 ✓
            plaintext_modulus=1 << 10,
        )
        result = verify_cm_batch_inner_product(params, seed=42)
        status = "✅ 通过" if result['passed'] else "❌ 失败"
        print(f"  w={w}: max_error={result['max_error']:.4f}, "
              f"compression={result['compression_ratio']:.2f}×  {status}")
        if not result['passed']:
            print(f"    plaintext: {[f'{x:.3f}' for x in result['plaintext_similarities']]}")
            print(f"    he_result: {[f'{x:.3f}' for x in result['he_similarities']]}")


def run_theoretical_analysis():
    """实验 2：不同参数下的理论性能分析。"""
    print("\n" + "=" * 60)
    print("实验 2：理论性能分析（k=3, L=2, K=100, top-3）")
    print("=" * 60)

    for w in [2, 4, 8]:
        params = CmTfheParams(packing_width=w)
        comp = PerformanceComparator(params)
        comp.print_comparison_table([200, 1000, 5749, 10000])


def run_biovite_timing_benchmark():
    """实验 3：BioVite 实测速度 —— 标准 vs CM 分批。"""
    print("\n" + "=" * 60)
    print("实验 3：BioVite 实测速度（标准 vs CM 分批）")
    print("=" * 60)

    try:
        from biovite import Client, Server
    except ImportError:
        print("  ⚠️  BioVite 不可用，跳过实测速度测试")
        return

    params = DEFAULT_PARAMS
    client = Client()
    server = Server()

    # 准备测试数据：M=20 个模板，1 个查询
    M = 20
    w = params.packing_width
    feature_dim = 512
    scale = params.he_scale

    print(f"  M={M} 候选，w={w}，N={feature_dim}")

    # 生成随机特征
    rng = np.random.default_rng(2025)
    templates = [rng.standard_normal(feature_dim).astype(np.float32) for _ in range(M)]
    templates = [t / np.linalg.norm(t) for t in templates]
    query = rng.standard_normal(feature_dim).astype(np.float32)
    query = query / np.linalg.norm(query)

    # 注册模板
    print("  注册模板...")
    t_start = time.perf_counter()
    for i, tmpl in enumerate(templates):
        enc = client.encrypt_ggsw(tmpl.tolist(), scale)
        server.enroll(i, enc)
    t_enroll = time.perf_counter() - t_start
    print(f"  注册时间：{t_enroll * 1000:.1f} ms ({t_enroll / M * 1000:.2f} ms/模板)")

    # 加密查询
    twisted = np.zeros(feature_dim)
    twisted[0] = query[0]
    for i in range(1, feature_dim):
        twisted[i] = -query[feature_dim - i]
    enc_query = client.encrypt_glwe(twisted.tolist(), scale)

    # ── 标准方式：M 次顺序 inner_prod ─────────────────────────────────────
    print("\n  [标准] M 次顺序 inner_prod...")
    t0 = time.perf_counter()
    results_std = []
    for i in range(M):
        enc_sim = server.inner_prod(i, enc_query)
        sim = client.decrypt(enc_sim)
        results_std.append(sim)
    t_std = (time.perf_counter() - t0) * 1000
    print(f"  总时间：{t_std:.2f} ms，平均：{t_std / M:.3f} ms/次")

    # ── CM 分批方式：⌈M/w⌉ 组，每组 w 次 inner_prod ─────────────────────
    print(f"\n  [CM 分批] ⌈{M}/{w}⌉={int(np.ceil(M/w))} 组 × {w} 次...")
    t0 = time.perf_counter()
    results_cm = []
    for batch_start in range(0, M, w):
        batch_ids = range(batch_start, min(batch_start + w, M))
        for i in batch_ids:
            enc_sim = server.inner_prod(i, enc_query)
            sim = client.decrypt(enc_sim)
            results_cm.append(sim)
    t_cm = (time.perf_counter() - t0) * 1000
    print(f"  总时间：{t_cm:.2f} ms，平均：{t_cm / M:.3f} ms/次")
    print(f"  实测加速比：{t_std / t_cm:.2f}×（理论：{params.cm_speedup_factor:.2f}×）")

    # 验证两种方式结果一致
    max_diff = max(abs(a - b) for a, b in zip(results_std, results_cm))
    print(f"\n  结果一致性验证：max_diff={max_diff:.6f} {'✅' if max_diff < 0.01 else '❌'}")

    # 明文相似度对比
    plain_sims = [float(np.dot(t, query)) for t in templates]
    he_errors = [abs(h - p) for h, p in zip(results_std, plain_sims)]
    print(f"  HE vs 明文：max_error={max(he_errors):.4f}, "
          f"mean_error={np.mean(he_errors):.4f}")


def run_communication_analysis():
    """实验 4：通信开销分析。"""
    print("\n" + "=" * 60)
    print("实验 4：通信开销分析")
    print("=" * 60)

    params = DEFAULT_PARAMS
    N = params.polynomial_size
    k = params.glwe_dimension
    L = params.decomp_level

    print(f"  参数：N={N}, k={k}, L={L}")
    print()
    print(f"  {'w':>4} | {'标准 w×GGSW (KB)':>18} | {'1×CM-GGSW (KB)':>16} | "
          f"{'压缩比':>8} | {'每内积摊销 ops':>14}")
    print("  " + "-" * 72)

    for w in [1, 2, 4, 8, 16]:
        # 标准 GGSW
        ggsw_poly = (k + 1) * L * (k + 1)
        ggsw_size_kb = w * ggsw_poly * N * 8 / 1024

        # CM-GGSW
        cm_rows = k + w
        cm_poly = cm_rows * L * cm_rows
        cm_size_kb = cm_poly * N * 8 / 1024

        ratio = ggsw_size_kb / cm_size_kb

        # 每内积摊销 ops
        ops_std = (k + 1) ** 2 * L
        ops_cm = cm_rows ** 2 * L / w

        print(f"  {w:>4} | {ggsw_size_kb:>18.1f} | {cm_size_kb:>16.1f} | "
              f"{ratio:>8.2f}× | {ops_cm:>14.1f}")

    print()
    print("  注：k=3（glwe_dimension），L=2（decomp_level），N=512")


def run_full_system_demo():
    """实验 5：完整系统演示（小规模）。"""
    print("\n" + "=" * 60)
    print("实验 5：完整系统演示（SimServer + SimClient）")
    print("=" * 60)

    from .client import SimClient
    from .server import SimServer
    from .kmeans_routing import SphericalKMeans, CmKMeansRouter

    # 小参数快速演示（B_log=10,L=3 满足 q=2^32 下的 gadget 精度约束）
    params = CmTfheParams(
        polynomial_size=16,
        glwe_dimension=1,
        packing_width=4,
        feature_dim=16,
        he_scale=10.0,
        decomp_level=3,
        decomp_base_log=10,
        plaintext_modulus=1 << 10,
        n_clusters=5,
        top_k_clusters=2,
        threshold=0.5,
    )

    rng = np.random.default_rng(2025)
    N_enroll = 20   # 注册 20 个人

    # 生成随机特征
    d = params.feature_dim
    features = [rng.standard_normal(d).astype(np.float32) for _ in range(N_enroll)]
    features = [f / np.linalg.norm(f) for f in features]
    labels = [f"person_{i:03d}" for i in range(N_enroll)]

    print(f"  注册 {N_enroll} 个身份，特征维度 d={d}")

    # K-Means 训练
    print("  训练 Spherical K-Means...")
    km = SphericalKMeans(n_clusters=params.n_clusters, random_state=42)
    km.fit(np.array(features))

    # 初始化客户端和服务器
    sim_client = SimClient(params, rng_seed=42)
    sim_server = SimServer(params, kmeans=km)

    # 注册：将 N_enroll 个特征按 w 分批注册
    print("  注册阶段：CM-GGSW 批量加密...")
    w = params.packing_width
    batch_count = 0
    for batch_start in range(0, N_enroll, w):
        batch_feats = features[batch_start: batch_start + w]
        batch_labels = labels[batch_start: batch_start + w]
        # 填充
        zero = np.zeros(d, dtype=np.float32)
        while len(batch_feats) < w:
            batch_feats.append(zero)
            batch_labels.append(None)
        # CM-GGSW 加密
        cm_ct = sim_client.enroll_batch(batch_feats[:w])
        # 路由到簇
        rep_feat = batch_feats[0]
        cluster_id = int(km.predict(rep_feat.reshape(1, -1))[0])
        batch_id = f"c{cluster_id}_b{batch_count}"
        sim_server.enroll_cm_batch(cluster_id, batch_id, batch_labels[:w], cm_ct)
        batch_count += 1

    print(f"  注册完成：{N_enroll} 个身份 → {batch_count} 个 CM-GGSW 批次")

    # 查询测试
    print("\n  查询阶段：")
    n_correct = 0
    n_test = 10
    for i in range(n_test):
        # 查询第 i 个注册人的特征（加少量噪声模拟真实情况）
        q_feat = features[i] + rng.standard_normal(d) * 0.05
        q_feat = q_feat / np.linalg.norm(q_feat)

        # 路由
        top_clusters = km.top_k_clusters(q_feat, params.top_k_clusters)

        # 准备加密查询
        from .poly_arith import make_negacyclic_twist
        scale = params.he_scale
        q_twisted = make_negacyclic_twist(q_feat * scale)
        q_poly = np.round(q_twisted).astype(np.int64)

        # 服务器端评估
        matches = sim_server.evaluate_query(q_poly, top_clusters,
                                             sim_client.sk, threshold=0.3)

        found = any(pid == labels[i] for pid, _ in matches)
        n_correct += int(found)

    acc = n_correct / n_test * 100
    print(f"  识别准确率：{n_correct}/{n_test} = {acc:.0f}%")
    t = sim_server.timing_summary()
    print(f"  平均查询时间：{t.get('last_query_ms', 0):.2f} ms")
    print(f"  CM 外积次数：{t.get('last_cm_ops', 0)} 次（替代 "
          f"{t.get('last_candidates', 0)} 次标准外积）")


def main():
    print("\n" + "█" * 60)
    print("  Bio-tfhe CM-GGSW 基准测试")
    print("  基于 Sharing the Mask (TCHES 2025, ePrint 2025/2112)")
    print("█" * 60)

    # 打印系统参数摘要
    print(DEFAULT_PARAMS.summary())

    run_correctness_test()
    run_theoretical_analysis()
    run_communication_analysis()
    run_biovite_timing_benchmark()
    run_full_system_demo()

    print("\n" + "█" * 60)
    print("  基准测试完成")
    print("█" * 60 + "\n")


if __name__ == "__main__":
    main()
