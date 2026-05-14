"""
Bio-tfhe 服务器端
封装：CM-GGSW 批量内积 + K-Means 路由 + 计时统计

两种运行模式：
  SimServer     —— Python 仿真层（用于正确性验证和参数研究）
  BioViteServer —— 调用 BioVite Rust 绑定做真正的 HE 内积
                   CM 批量化体现在：对同一 query 的 w 次 inner_prod 调用
                   使用预计算的 Fourier query 复用（摊销 FFT 开销）
"""

from __future__ import annotations

import time
import numpy as np
from typing import List, Dict, Optional, Tuple, Any

from .params import CmTfheParams, DEFAULT_PARAMS
from .cm_core import CmCryptoEngine, CmSecretKey, CmGgswCiphertext, CmGlweCiphertext
from .kmeans_routing import SphericalKMeans, CmKMeansRouter


# ─── 仿真服务器 ───────────────────────────────────────────────────────────────

class SimServer:
    """
    CM-GGSW 仿真服务器（Python 层）。
    用于验证正确性、测量批量外积的计算量差异。
    """

    def __init__(self, params: CmTfheParams = DEFAULT_PARAMS,
                 kmeans: Optional[SphericalKMeans] = None):
        self.params = params
        self.engine = CmCryptoEngine(params)

        # CM 数据库：cluster_id → List[(person_id, CmGgswCiphertext, [person_ids in batch])]
        self.cm_db: Dict[int, List[Tuple]] = {}

        # 路由器
        if kmeans is not None:
            self.router = CmKMeansRouter(kmeans, params.packing_width)
        else:
            self.router = None

        self._timing = {}   # 计时记录

    def enroll_cm_batch(self, cluster_id: int, batch_id: str,
                         person_ids: List[str],
                         cm_ct: CmGgswCiphertext):
        """
        注册一个 CM-GGSW 批次到指定簇。
        cluster_id: 簇 ID
        batch_id:   批次标识（如 "c5_b0"）
        person_ids: 该批次中 w 个身份的 ID 列表（长度 w，可含 None 表示填充）
        cm_ct:      CM-GGSW 密文（加密了 w 个模板）
        """
        if cluster_id not in self.cm_db:
            self.cm_db[cluster_id] = []
        self.cm_db[cluster_id].append((batch_id, person_ids, cm_ct))

    def evaluate_query(self,
                        query_twisted_poly: np.ndarray,
                        top_cluster_ids: List[int],
                        sk: CmSecretKey,
                        threshold: float = None) -> List[Tuple[str, float]]:
        """
        在候选簇中批量评估查询，返回所有通过阈值的 (person_id, similarity) 列表。

        流程：
          1. 收集 top_cluster_ids 对应的所有 CM-GGSW 批次
          2. 对每个批次做 CM 外积（同时得到 w 个内积）
          3. 解密并对比阈值
        """
        if threshold is None:
            threshold = self.params.threshold

        t0 = time.perf_counter()
        results = []
        n_cm_ops = 0
        n_candidates = 0

        # 构造 CM-GLWE 查询（w 个 slot 都是同一个 query）
        query_msgs = [query_twisted_poly.copy()
                      for _ in range(self.params.packing_width)]
        cm_query = self.engine.cm_glwe_encrypt(query_msgs, sk)

        for cid in top_cluster_ids:
            for (batch_id, person_ids, cm_ct) in self.cm_db.get(cid, []):
                # 一次 CM 外积 = w 个内积
                result_ct = self.engine.cm_external_product(cm_ct, cm_query)
                n_cm_ops += 1
                n_candidates += self.params.packing_width

                # 解密
                decoded = self.engine.cm_glwe_decrypt(result_ct, sk)
                from .poly_arith import centered_mod
                scale = self.params.he_scale
                for j, pid in enumerate(person_ids):
                    if pid is None:
                        continue
                    const = int(decoded[j][0])
                    const_c = centered_mod(const, self.params.plaintext_modulus)
                    sim = const_c / (scale ** 2)
                    if sim >= threshold:
                        results.append((pid, float(sim)))

        t1 = time.perf_counter()
        self._timing['last_query_ms'] = (t1 - t0) * 1000
        self._timing['last_cm_ops'] = n_cm_ops
        self._timing['last_candidates'] = n_candidates

        # 按相似度降序排列
        results.sort(key=lambda x: -x[1])
        return results

    def timing_summary(self) -> dict:
        return dict(self._timing)


# ─── BioVite 服务器（真正的 128-bit 安全） ───────────────────────────────────

class BioViteServer:
    """
    基于 BioVite Rust 绑定的安全服务器。
    BioVite Rust bindings are not included in this package.
    Use SimServer instead for the Python simulation layer.
    """

    def __init__(self, *args, **kwargs):
        raise ImportError(
            "BioVite Rust bindings not available. Use SimServer instead."
        )


# ─── 性能比较工具 ─────────────────────────────────────────────────────────────

class PerformanceComparator:
    """
    对比标准 GGSW 和 CM-GGSW 的性能差异。
    """

    def __init__(self, params: CmTfheParams = DEFAULT_PARAMS):
        self.params = params

    def theoretical_comparison(self, N_database: int) -> dict:
        """
        理论性能对比（基于多项式乘法次数）。
        N_database: 数据库大小
        """
        p = self.params
        K, topk = p.n_clusters, p.top_k_clusters
        w = p.packing_width
        M = N_database * topk / K   # 候选数

        # 每个内积的 Fourier 多项式乘法次数
        ops_std = p.ops_per_inner_product_standard   # 标准 GGSW
        ops_cm  = p.ops_per_inner_product_cm         # CM-GGSW（摊销）

        # 总操作数
        total_std = M * ops_std
        total_cm  = np.ceil(M / w) * (p.cm_ggsw_rows ** 2) * p.decomp_level

        # GGSW 存储（bytes）
        N = p.polynomial_size
        ggsw_size = (p.glwe_size ** 2) * p.decomp_level * N * 8
        cm_ggsw_size = (p.cm_ggsw_rows ** 2) * p.decomp_level * N * 8

        return {
            "N_database": N_database,
            "M_candidates": M,
            "w": w,
            "cm_batches": int(np.ceil(M / w)),
            "ops_per_inner_product_standard": ops_std,
            "ops_per_inner_product_cm_amortized": ops_cm,
            "total_ops_standard": total_std,
            "total_ops_cm": total_cm,
            "speedup_ratio": total_std / total_cm,
            "ggsw_size_kb_each": ggsw_size / 1024,
            "cm_ggsw_size_kb_each": cm_ggsw_size / 1024,
            "storage_compression_ratio": (w * ggsw_size) / cm_ggsw_size,
            "theoretical_speedup": p.cm_speedup_factor,
        }

    def print_comparison_table(self, N_list: List[int] = None):
        if N_list is None:
            N_list = [200, 1000, 5749, 10000, 100000]
        print("\n" + "=" * 78)
        print("  CM-GGSW vs 标准 GGSW 理论性能对比")
        print(f"  参数: k={self.params.glwe_dimension}, w={self.params.packing_width}, "
              f"L={self.params.decomp_level}, K={self.params.n_clusters}, top-{self.params.top_k_clusters}")
        print("=" * 78)
        print(f"{'N':>8} {'M(候选)':>10} {'标准总ops':>12} {'CM总ops':>12} {'加速比':>8} {'存储压缩':>8}")
        print("-" * 78)
        for N in N_list:
            r = self.theoretical_comparison(N)
            print(f"{N:>8} {r['M_candidates']:>10.0f} "
                  f"{r['total_ops_standard']:>12.0f} {r['total_ops_cm']:>12.0f} "
                  f"{r['speedup_ratio']:>8.2f}× {r['storage_compression_ratio']:>8.2f}×")
        print("=" * 78)
        print(f"  每个内积摊销 ops: 标准={self.params.ops_per_inner_product_standard:.0f}, "
              f"CM={self.params.ops_per_inner_product_cm:.1f}")
        print(f"  理论内积层加速比: {self.params.cm_speedup_factor:.2f}×")
        print()
