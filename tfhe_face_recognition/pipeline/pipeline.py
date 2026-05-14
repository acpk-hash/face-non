"""
Bio-tfhe 完整人脸识别流水线
整合：Gaussian Masking + FaceNet + CM-GGSW + K-Means 路由

支持两种模式：
  mode='sim'     — Python 仿真（小参数，快速验证）
  mode='biovite' — BioVite Rust 绑定（128-bit 安全，真实性能）
"""

from __future__ import annotations

import os
import numpy as np
import time
from typing import List, Optional, Dict, Tuple
import pickle

from cm_simulation.params import CmTfheParams, DEFAULT_PARAMS
from cm_simulation.masking import GaussianMasker
from cm_simulation.kmeans_routing import SphericalKMeans, CmKMeansRouter
from cm_simulation.client import SimClient
from cm_simulation.server import SimServer
from cm_simulation.poly_arith import make_negacyclic_twist


class BioTfhePipeline:
    """
    Bio-tfhe 端到端人脸识别流水线。

    架构（三层防御，与 BioShield 一致，增加 CM-GGSW 批量化）：
      Layer 1 - Anti-inversion:  Gaussian Masking (σ=0.1)
      Layer 2 - Exact HE:        TFHE GGSW/GLWE 精确内积 + CM 批量化
      Layer 3 - Sub-linear:      Spherical K-Means 路由 (O(dNk/K) → O(dM/w))
    """

    def __init__(self, params: CmTfheParams = DEFAULT_PARAMS,
                 mode: str = 'sim',
                 save_dir: str = './bio_tfhe_db'):
        self.params = params
        self.mode = mode
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self.masker = GaussianMasker(sigma=params.gaussian_sigma)
        self.kmeans: Optional[SphericalKMeans] = None
        self.router: Optional[CmKMeansRouter] = None

        self._client = SimClient(params)
        self._server = SimServer(params)

        # 注册记录
        self._enrolled_features: List[np.ndarray] = []
        self._enrolled_labels: List[str] = []
        self._batch_count = 0

        print(params.summary())

    # ─── Phase 0: K-Means 训练 ─────────────────────────────────────────────

    def train_kmeans(self, features: np.ndarray, labels: List[str] = None):
        """
        在明文特征上训练 Spherical K-Means。
        features: shape (N, d)
        """
        print(f"\n[K-Means] 训练 K={self.params.n_clusters} 个簇...")
        self.kmeans = SphericalKMeans(
            n_clusters=self.params.n_clusters,
            random_state=42,
        )
        self.kmeans.fit(features)
        self.router = CmKMeansRouter(self.kmeans, self.params.packing_width)
        if hasattr(self._server, 'router'):
            self._server.router = self.router
        print(f"[K-Means] 训练完成，{len(features)} 个样本")

    # ─── Phase 1: 注册 ─────────────────────────────────────────────────────

    def enroll(self, person_id: str, image=None,
               feature: np.ndarray = None) -> bool:
        """
        注册一个身份（单个特征，自动按 w 分批后加密为 CM-GGSW）。
        image:   PIL Image 或 numpy array（优先）
        feature: 预计算的特征向量（若 image 为 None）
        """
        if self.kmeans is None:
            print("  请先调用 train_kmeans()")
            return False

        # 特征提取
        if image is not None:
            masked = self.masker(image)
            feat = self._client.extractor.extract(masked)
            if feat is None:
                return False
        elif feature is not None:
            feat = feature / np.linalg.norm(feature)
        else:
            return False

        # 加密为 CM-GGSW（单个特征，补零填充到 w）
        cm_ct = self._client.enroll_single_as_batch([feat])

        # 路由到簇
        cluster_id = int(self.kmeans.predict(feat.reshape(1, -1))[0])
        batch_id = f"c{cluster_id}_b{self._batch_count}"
        w = self.params.packing_width
        person_ids = [person_id] + [None] * (w - 1)
        self._server.enroll_cm_batch(cluster_id, batch_id, person_ids, cm_ct)
        self._batch_count += 1

        self._enrolled_labels.append(person_id)
        self._enrolled_features.append(feat)
        return True

    def enroll_batch_features(self, features: List[np.ndarray],
                               labels: List[str]) -> int:
        """批量注册已提取特征，返回成功注册数。"""
        if self.kmeans is None:
            self.train_kmeans(np.array(features), labels)
        n_ok = 0
        for feat, label in zip(features, labels):
            ok = self.enroll(label, feature=feat)
            n_ok += int(ok)
        return n_ok

    # ─── Phase 2: 认证 ─────────────────────────────────────────────────────

    def authenticate(self, image=None, feature: np.ndarray = None,
                     threshold: float = None) -> Tuple[Optional[str], float, dict]:
        """
        认证一个查询。
        返回：(matched_person_id 或 None, best_similarity, timing_dict)
        """
        if threshold is None:
            threshold = self.params.threshold

        t_total_start = time.perf_counter()
        timing = {}

        # 1. 特征提取
        t0 = time.perf_counter()
        if image is not None:
            masked = self.masker(image)
            feat = self._client.extractor.extract(masked)
        elif feature is not None:
            feat = feature / np.linalg.norm(feature)
        else:
            return None, 0.0, {}
        timing['feature_ms'] = (time.perf_counter() - t0) * 1000

        if feat is None:
            return None, 0.0, timing

        # 2. K-Means 路由
        t0 = time.perf_counter()
        top_clusters = self.kmeans.top_k_clusters(feat, self.params.top_k_clusters)
        timing['routing_ms'] = (time.perf_counter() - t0) * 1000

        # 3. 准备查询多项式
        t0 = time.perf_counter()
        query_poly = self._client.prepare_query(feat)
        timing['enc_query_ms'] = (time.perf_counter() - t0) * 1000

        # 4. 服务器端 CM 批量评估
        t0 = time.perf_counter()
        matches = self._server.evaluate_query(
            query_poly, top_clusters, self._client.sk, threshold
        )
        timing['he_ms'] = (time.perf_counter() - t0) * 1000
        timing.update(self._server.timing_summary())

        # 5. 判决
        timing['total_ms'] = (time.perf_counter() - t_total_start) * 1000

        if matches:
            best_pid, best_sim = matches[0]
            return best_pid, float(best_sim), timing
        return None, 0.0, timing

    # ─── 持久化 ────────────────────────────────────────────────────────────

    def save(self):
        """保存 K-Means 模型和数据库索引。"""
        if self.kmeans:
            self.kmeans.save(os.path.join(self.save_dir, 'kmeans.pkl'))
        db_meta = {
            'labels': self._enrolled_labels,
            'params': self.params,
            'server_cm_db': self._server.cm_db,
        }
        with open(os.path.join(self.save_dir, 'db_meta.pkl'), 'wb') as f:
            pickle.dump(db_meta, f)
        print(f"[Bio-tfhe] 数据库已保存至 {self.save_dir}/")

    def load(self):
        """加载 K-Means 模型和数据库索引。"""
        km_path = os.path.join(self.save_dir, 'kmeans.pkl')
        if os.path.exists(km_path):
            self.kmeans = SphericalKMeans.load(km_path)
            self.router = CmKMeansRouter(self.kmeans, self.params.packing_width)
        meta_path = os.path.join(self.save_dir, 'db_meta.pkl')
        if os.path.exists(meta_path):
            with open(meta_path, 'rb') as f:
                meta = pickle.load(f)
            self._enrolled_labels = meta.get('labels', [])
            self._server.cm_db = meta.get('server_cm_db', {})
            print(f"[Bio-tfhe] 数据库加载完成，{len(self._enrolled_labels)} 个身份")

    # ─── 统计信息 ──────────────────────────────────────────────────────────

    def stats(self) -> dict:
        n = len(self._enrolled_labels)
        w = self.params.packing_width
        K = self.params.n_clusters
        topk = self.params.top_k_clusters
        M_expected = n * topk / K if K > 0 else n
        cm_batches = int(np.ceil(M_expected / w))
        return {
            "enrolled": n,
            "clusters": K,
            "top_k": topk,
            "expected_candidates_M": M_expected,
            "cm_batches": cm_batches,
            "packing_width_w": w,
            "theoretical_speedup": self.params.cm_speedup_factor,
        }
