"""
K-Means 路由模块（Spherical K-Means）
与 BioShield 保持一致，进一步支持 CM-GGSW 的分组优化：
  - 传统路由：返回 top-k 个 cluster 内的 M 个候选
  - CM 路由：额外将 M 个候选按 CM 打包宽度 w 分组，便于批量外积
"""
import numpy as np
from typing import List, Tuple, Optional, Dict
import pickle
import os

try:
    from sklearn.preprocessing import normalize
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class SphericalKMeans:
    """
    Spherical K-Means：在单位球面 S^{d-1} 上做 K-Means 聚类。
    目标：最大化簇内余弦相似度（等价于最小化 1 - ⟨x, μ_c(x)⟩）。
    """

    def __init__(self, n_clusters: int = 100, max_iter: int = 300,
                 tol: float = 1e-4, random_state: int = 42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids: Optional[np.ndarray] = None   # (K, d)
        self.labels_: Optional[np.ndarray] = None

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return X / norms

    def fit(self, X: np.ndarray) -> 'SphericalKMeans':
        """
        在 ℓ₂-归一化数据 X 上训练 Spherical K-Means。
        X: shape (N, d)，已归一化或未归一化均可。
        """
        rng = np.random.default_rng(self.random_state)
        X = self._normalize(X.astype(np.float32))
        N, d = X.shape

        # 初始化：从数据中随机选 K 个中心
        idx = rng.choice(N, self.n_clusters, replace=False)
        centroids = X[idx].copy()
        centroids = self._normalize(centroids)

        for it in range(self.max_iter):
            # 分配：余弦相似度 = X @ centroids.T
            sims = X @ centroids.T          # (N, K)
            labels = np.argmax(sims, axis=1)  # (N,)

            # 更新：取均值后重新归一化
            new_centroids = np.zeros_like(centroids)
            for c in range(self.n_clusters):
                mask = labels == c
                if mask.sum() > 0:
                    new_centroids[c] = X[mask].mean(axis=0)
                else:
                    new_centroids[c] = centroids[c]
            new_centroids = self._normalize(new_centroids)

            # 收敛检测
            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids
            if shift < self.tol:
                print(f"  Spherical K-Means 收敛于第 {it+1} 次迭代 (shift={shift:.6f})")
                break

        self.centroids = centroids
        self.labels_ = labels
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """返回每个样本的最近簇 ID。"""
        X = self._normalize(X.astype(np.float32))
        sims = X @ self.centroids.T
        return np.argmax(sims, axis=1)

    def top_k_clusters(self, query: np.ndarray, k: int) -> List[int]:
        """
        返回与 query 余弦相似度最高的 top-k 个簇 ID。
        这是客户端路由的核心操作，O(K) 明文计算。
        """
        query_norm = query / (np.linalg.norm(query) + 1e-12)
        sims = self.centroids @ query_norm
        return list(np.argsort(sims)[::-1][:k])

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump({'centroids': self.centroids,
                         'n_clusters': self.n_clusters}, f)

    @classmethod
    def load(cls, path: str) -> 'SphericalKMeans':
        with open(path, 'rb') as f:
            data = pickle.load(f)
        obj = cls(n_clusters=data['n_clusters'])
        obj.centroids = data['centroids']
        return obj


class CmKMeansRouter:
    """
    CM-GGSW 感知的 K-Means 路由器。

    除了标准的 top-k 路由，还将候选集按 CM 打包宽度 w 分组：
      候选集 E（大小 M ≈ N·k/K）→ ⌈M/w⌉ 组，每组 w 个候选
    这样每组可以用一次 CM 外积处理，而非 w 次独立外积。
    """

    def __init__(self, kmeans: SphericalKMeans, packing_width: int = 4):
        self.kmeans = kmeans
        self.packing_width = packing_width
        # cluster_id → [(person_id, template_vec/ciphertext), ...]
        self.cluster_db: Dict[int, List] = {c: [] for c in range(kmeans.n_clusters)}

    def enroll(self, person_id: str, feature: np.ndarray, ciphertext) -> int:
        """
        注册一个身份：将 feature 分配到对应簇，存储密文。
        返回：分配的 cluster_id
        """
        cluster_id = int(self.kmeans.predict(feature.reshape(1, -1))[0])
        self.cluster_db[cluster_id].append((person_id, ciphertext))
        return cluster_id

    def route_query(self, query: np.ndarray, top_k: int) -> List[Tuple]:
        """
        给定查询 query，返回候选集（按簇路由）。
        返回：[(person_id, ciphertext), ...] 大小约 M = N·top_k/K
        """
        top_clusters = self.kmeans.top_k_clusters(query, top_k)
        candidates = []
        for c in top_clusters:
            candidates.extend(self.cluster_db[c])
        return candidates

    def route_query_cm_grouped(self, query: np.ndarray,
                                top_k: int) -> List[List[Tuple]]:
        """
        CM 路由：返回按 packing_width 分组后的候选集。

        返回：[[batch_0], [batch_1], ...]
              每个 batch 包含最多 w 个 (person_id, ciphertext) 元组
              最后一个 batch 可能不足 w 个（用 None 填充）
        """
        candidates = self.route_query(query, top_k)
        w = self.packing_width
        # 按 w 分组
        groups = []
        for i in range(0, len(candidates), w):
            batch = candidates[i:i + w]
            # 填充到 w 个（不足时用 None 补位）
            while len(batch) < w:
                batch.append(None)
            groups.append(batch)
        return groups

    def stats(self) -> dict:
        """返回数据库统计信息。"""
        sizes = [len(v) for v in self.cluster_db.values()]
        total = sum(sizes)
        nonempty = sum(1 for s in sizes if s > 0)
        return {
            "total_enrolled": total,
            "n_clusters": self.kmeans.n_clusters,
            "nonempty_clusters": nonempty,
            "avg_cluster_size": total / max(nonempty, 1),
            "max_cluster_size": max(sizes),
            "min_cluster_size": min(s for s in sizes if s > 0) if nonempty > 0 else 0,
        }

    def expected_candidates(self, top_k: int) -> float:
        """估算 top-k 路由后的期望候选数 M ≈ N·k/K。"""
        stats = self.stats()
        return stats["total_enrolled"] * top_k / self.kmeans.n_clusters

    def expected_cm_batches(self, top_k: int) -> float:
        """估算 CM 分批后的批数 ⌈M/w⌉。"""
        M = self.expected_candidates(top_k)
        return np.ceil(M / self.packing_width)
