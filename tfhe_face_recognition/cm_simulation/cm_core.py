"""
CM-GGSW 核心实现
基于论文：Sharing the Mask: TFHE Bootstrapping on Packed Messages
          Bergerat et al., TCHES 2025 (ePrint 2025/2112)

本文件实现 CM-GLWE / CM-GGSW 的：
  1. 数据结构（Python 仿真层）
  2. 密钥生成
  3. 加密 / 解密
  4. CM-GGSW ⊡ CM-GLWE 外积（批量内积）

设计说明：
  仿真层（本文件）使用 numpy 的整数算术，明文模数 t 较小（便于验证正确性）。
  实际部署层（server.py）调用 BioVite 的 Rust 绑定获得真正的 128-bit 安全性。
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .params import CmTfheParams, DEFAULT_PARAMS
from .poly_arith import (
    negacyclic_polymul_fft, poly_add, poly_sub, poly_scalar_mul,
    gadget_decompose, centered_mod, make_negacyclic_twist,
)


# ─── 密钥结构 ─────────────────────────────────────────────────────────────────

@dataclass
class CmSecretKey:
    """
    CM-GGSW 密钥结构。

    标准 GLWE 密钥：sk ∈ {0,1}^{k×N}（k 个二进制多项式）
    CM-GLWE 密钥：S ∈ {0,1}^{k×w×N}（k×w 矩阵，每个 slot 有独立密钥）

    Paper Definition 7：CM-GLWE 密钥是 k 个"列密钥"向量，
    但每列对应一个 slot，因此是 k×w 个多项式。
    """
    params: CmTfheParams
    # sk_matrix[i][j] : i-th row, j-th slot secret polynomial, shape (N,)
    sk_matrix: np.ndarray   # shape: (k, w, N)

    @classmethod
    def generate(cls, params: CmTfheParams,
                 rng: Optional[np.random.Generator] = None) -> 'CmSecretKey':
        """生成随机二进制密钥矩阵 S ∈ {0,1}^{k×w×N}。"""
        if rng is None:
            rng = np.random.default_rng()
        k, w, N = params.glwe_dimension, params.packing_width, params.polynomial_size
        sk = rng.integers(0, 2, size=(k, w, N), dtype=np.int64)
        return cls(params=params, sk_matrix=sk)

    def get_slot_sk(self, slot: int) -> np.ndarray:
        """返回第 slot 个 slot 的密钥向量，shape (k, N)。"""
        return self.sk_matrix[:, slot, :]   # (k, N)


# ─── CM-GLWE 密文 ─────────────────────────────────────────────────────────────

@dataclass
class CmGlweCiphertext:
    """
    CM-GLWE 密文（Definition 7, Bergerat et al. 2025）。

    结构：CT = (A, B_1, B_2, ..., B_w)
      A:   共享 mask，形状 (k, N)，每个 slot 都使用同一个 mask
      B_i: 第 i 个 slot 的 body，B_i = A·sk_i + Δ·M_i + e_i

    与标准 GLWE 的区别：
      - 标准 GLWE: (A, B)，一个 mask 加密一条消息
      - CM-GLWE:   (A, B_1,...,B_w)，同一 mask 加密 w 条消息（k×w 密钥）
    """
    params: CmTfheParams
    mask: np.ndarray        # shape (k, N) — 共享 mask A
    bodies: np.ndarray      # shape (w, N) — w 个 body B_1,...,B_w

    @property
    def w(self) -> int:
        return self.bodies.shape[0]

    def size_bytes(self) -> int:
        """密文字节大小：(k + w) 个多项式 × N × 8 bytes"""
        k, w, N = self.params.glwe_dimension, self.w, self.params.polynomial_size
        return (k + w) * N * 8

    def to_array(self) -> np.ndarray:
        """展平为 (k+w, N) 数组（mask 在前，bodies 在后）。"""
        return np.concatenate([self.mask, self.bodies], axis=0)   # (k+w, N)


@dataclass
class CmGlevCiphertext:
    """
    CM-GLev 密文：ℓ 层 CM-GLWE 密文的序列（Definition 9）。
    用于构成 CM-GGSW 的行。
    """
    levels: List[CmGlweCiphertext]   # ℓ 个 CM-GLWE，每层编码不同 scale

    @property
    def ell(self) -> int:
        return len(self.levels)


# ─── CM-GGSW 密文 ────────────────────────────────────────────────────────────

@dataclass
class CmGgswCiphertext:
    """
    CM-GGSW 密文（Definition 10, Bergerat et al. 2025）。

    结构：(k+w) 行的 CM-GLev 密文。
      行 0..k-1  (mask 行): CM-GLev(-S_{i,:} ⊙ M)  i=0..k-1
      行 k..k+w-1 (body 行): CM-GLev(e_j) 其中 e_j 是第 j 个 one-hot

    一个 CM-GGSW 同时加密 w 个消息多项式 M_1,...,M_w。
    在人脸识别中：M_j = 第 j 个模板的量化特征多项式。

    与标准 GGSW 比较：
      标准 GGSW(M)：  (k+1) 行的 GLev
      CM-GGSW(M_1..w)：(k+w) 行的 CM-GLev  （每个 body row 对应一个 slot）
    """
    params: CmTfheParams
    rows: List[CmGlevCiphertext]    # (k+w) 行

    @property
    def k(self) -> int:
        return self.params.glwe_dimension

    @property
    def w(self) -> int:
        return self.params.packing_width

    @property
    def n_rows(self) -> int:
        return len(self.rows)   # k + w

    def size_bytes(self) -> int:
        """
        密文字节大小：
          每行 = ℓ 层 × (k+w) 多项式 × N × 8 bytes
          总共 (k+w) 行
        """
        k, w, ell = self.k, self.w, self.params.decomp_level
        N = self.params.polynomial_size
        return (k + w) * ell * (k + w) * N * 8

    def compression_ratio_vs_standard(self) -> float:
        """
        相对于 w 个独立标准 GGSW 的通信压缩比。
        标准 w 个 GGSW：w × (k+1) × ℓ × (k+1) × N × 8
        一个 CM-GGSW：(k+w) × ℓ × (k+w) × N × 8
        """
        k, w, ell = self.k, self.w, self.params.decomp_level
        N = self.params.polynomial_size
        std_size = w * (k + 1) * ell * (k + 1) * N * 8
        cm_size = self.size_bytes()
        return std_size / cm_size


# ─── CM-GGSW 加密 / 解密 ─────────────────────────────────────────────────────

class CmCryptoEngine:
    """
    CM-GGSW 密码学引擎：密钥生成、加密、解密、外积。

    这是一个 Python 仿真层（用于算法验证和论文实验）。
    底层使用 Z_q 算术，其中 q = 2^{32}（FFT 精度范围内）。
    实际 128-bit 安全的加密通过 BioVite Rust 绑定完成（见 client.py）。
    """

    # 仿真用 q（比 BioVite 的 2^64 小，以避免 FFT 精度问题）
    SIM_Q = 1 << 32

    def __init__(self, params: CmTfheParams = DEFAULT_PARAMS,
                 rng_seed: Optional[int] = None):
        self.params = params
        self.rng = np.random.default_rng(rng_seed)
        self.q = self.SIM_Q
        self._delta_sim = self.q >> 13   # 仿真用 Δ（保证解码正确）

    # ── 辅助：仿真 GLWE 加密单个消息多项式 ──────────────────────────────────

    def _glwe_enc_single(self, message_poly: np.ndarray,
                         sk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        加密单个多项式消息 m ∈ Z_q[X]/(X^N+1)，使用密钥 sk ∈ {0,1}^{k×N}。
        返回 (mask A, body B) 其中 A ∈ Z_q^{k×N}，B ∈ Z_q^N。
        B = A[0]·sk[0] + ... + A[k-1]·sk[k-1] + Δ·m + e
        """
        k, N = self.params.glwe_dimension, self.params.polynomial_size
        A = self.rng.integers(0, self.q, size=(k, N), dtype=np.int64)
        # B = Σ_i A[i] * sk[i]  (negacyclic)
        B = np.zeros(N, dtype=np.int64)
        for i in range(k):
            B = (B + negacyclic_polymul_fft(A[i], sk[i], self.q)) % self.q
        # Δ·m
        B = (B + self._delta_sim * message_poly) % self.q
        # 噪声 e
        noise = np.round(self.rng.normal(0, 1.0, N)).astype(np.int64)
        B = (B + noise) % self.q
        return A, B

    def _cm_glwe_enc_raw(self, messages: List[np.ndarray],
                          sk: CmSecretKey) -> 'CmGlweCiphertext':
        """
        CM-GLWE 原始加密（不施加 Δ_sim 缩放），专用于 GGSW 层级构造。

        GGSW 层级的消息已经在 ciphertext 空间（magnitude ≈ q/B^l），
        不能再乘以 Δ_sim（否则溢出归零）。
        B_j = A·sk_j + messages[j] + e  （无额外缩放）
        """
        k, N = self.params.glwe_dimension, self.params.polynomial_size
        w = self.params.packing_width
        A = self.rng.integers(0, self.q, size=(k, N), dtype=np.int64)
        bodies = []
        for j in range(w):
            sk_j = sk.get_slot_sk(j)  # (k, N)
            B_j = np.zeros(N, dtype=np.int64)
            for i in range(k):
                B_j = (B_j + negacyclic_polymul_fft(A[i], sk_j[i], self.q)) % self.q
            # 直接加消息（无 Δ 缩放）
            B_j = (B_j + messages[j]) % self.q
            noise = np.round(self.rng.normal(0, 1.0, N)).astype(np.int64)
            B_j = (B_j + noise) % self.q
            bodies.append(B_j)
        return CmGlweCiphertext(
            params=self.params,
            mask=A,
            bodies=np.array(bodies, dtype=np.int64),
        )

    def _glwe_dec_single(self, A: np.ndarray, B: np.ndarray,
                         sk: np.ndarray) -> np.ndarray:
        """
        解密单个 GLWE 密文 (A, B)，密钥 sk ∈ {0,1}^{k×N}。
        返回解码的消息多项式（四舍五入到最近整数）。
        """
        N = self.params.polynomial_size
        # m = B - Σ_i A[i] * sk[i]
        AS = np.zeros(N, dtype=np.int64)
        for i in range(self.params.glwe_dimension):
            AS = (AS + negacyclic_polymul_fft(A[i], sk[i], self.q)) % self.q
        raw = (B - AS) % self.q
        # 解码：round(raw / Δ)
        decoded = np.round(raw.astype(float) / self._delta_sim).astype(np.int64)
        decoded = decoded % (self.params.plaintext_modulus)
        return decoded

    # ── CM-GLWE 加密 ─────────────────────────────────────────────────────────

    def cm_glwe_encrypt(self, messages: List[np.ndarray],
                        sk: CmSecretKey) -> CmGlweCiphertext:
        """
        CM-GLWE 加密 w 个消息多项式，共享 mask。

        Paper Def 7: 生成一个随机 mask A ∈ Z_q^{k×N}，
        对每个 slot j：B_j = A·sk_j + Δ·M_j + e_j

        messages: List[np.ndarray], 长度 w，每个 shape (N,)
        """
        assert len(messages) == self.params.packing_width, \
            f"期望 w={self.params.packing_width} 个消息，得到 {len(messages)}"
        k, N = self.params.glwe_dimension, self.params.polynomial_size
        w = self.params.packing_width

        # 生成共享 mask A（关键：所有 body 共享同一个 A）
        A = self.rng.integers(0, self.q, size=(k, N), dtype=np.int64)

        bodies = []
        for j in range(w):
            sk_j = sk.get_slot_sk(j)       # (k, N)
            # B_j = A · sk_j (negacyclic)
            B_j = np.zeros(N, dtype=np.int64)
            for i in range(k):
                B_j = (B_j + negacyclic_polymul_fft(A[i], sk_j[i], self.q)) % self.q
            # B_j += Δ·M_j
            B_j = (B_j + self._delta_sim * messages[j]) % self.q
            # 噪声
            noise = np.round(self.rng.normal(0, 1.0, N)).astype(np.int64)
            B_j = (B_j + noise) % self.q
            bodies.append(B_j)

        return CmGlweCiphertext(
            params=self.params,
            mask=A,
            bodies=np.array(bodies, dtype=np.int64),   # (w, N)
        )

    def cm_glwe_decrypt(self, ct: CmGlweCiphertext,
                        sk: CmSecretKey) -> List[np.ndarray]:
        """解密 CM-GLWE，返回 w 个消息多项式。"""
        k = self.params.glwe_dimension
        N = self.params.polynomial_size
        results = []
        for j in range(ct.w):
            sk_j = sk.get_slot_sk(j)
            # m_j = B_j - A·sk_j
            AS = np.zeros(N, dtype=np.int64)
            for i in range(k):
                AS = (AS + negacyclic_polymul_fft(ct.mask[i], sk_j[i], self.q)) % self.q
            raw = (ct.bodies[j] - AS) % self.q
            decoded = np.round(raw.astype(float) / self._delta_sim).astype(np.int64)
            decoded = decoded % self.params.plaintext_modulus
            results.append(decoded)
        return results

    # ── CM-GGSW 加密 ─────────────────────────────────────────────────────────

    def cm_ggsw_encrypt(self, template_polys: List[np.ndarray],
                        sk: CmSecretKey) -> CmGgswCiphertext:
        """
        CM-GGSW 加密 w 个模板多项式（Definition 10）。

        template_polys: List[np.ndarray]，长度 w，每个 shape (N,)
                        代表 w 个量化后的人脸特征向量

        CM-GGSW 结构（k+w 行，每行是 ℓ 层 CM-GLev）：
          行 i (0≤i<k, mask 行): 加密 -S_{i,:} ⊙ M（第 i 行密钥与消息的逐 slot 乘积）
          行 k+j (0≤j<w, body 行): 加密第 j 个 one-hot（e_j）
        """
        assert len(template_polys) == self.params.packing_width
        k, w = self.params.glwe_dimension, self.params.packing_width
        ell, B_log = self.params.decomp_level, self.params.decomp_base_log
        N = self.params.polynomial_size
        B = 1 << B_log
        M_arr = np.array(template_polys, dtype=np.int64)   # (w, N)

        rows = []

        # ── mask 行 i = 0..k-1 ────────────────────────────────────────────
        # 注意：GGSW 层级消息已在 ciphertext 空间，使用 _cm_glwe_enc_raw（无 Δ 缩放）
        for i in range(k):
            levels_i = []
            for lev in range(ell):
                scale = self.q >> (B_log * (lev + 1))   # q / B^{lev+1}
                # 每个 slot j：消息 = -sk_{i,j} * M_j * scale（逐系数相乘）
                level_messages = []
                for j in range(w):
                    sk_ij = sk.sk_matrix[i, j]        # (N,) 二进制多项式
                    msg = negacyclic_polymul_fft(sk_ij, M_arr[j], self.q)
                    msg = (-msg * scale) % self.q
                    level_messages.append(msg)
                levels_i.append(self._cm_glwe_enc_raw(level_messages, sk))
            rows.append(CmGlevCiphertext(levels=levels_i))

        # ── body 行 j = k..k+w-1 ──────────────────────────────────────────
        for j in range(w):
            levels_j = []
            for lev in range(ell):
                scale = self.q >> (B_log * (lev + 1))
                # 第 j 个 body 行：只有 slot j 有消息 M_j，其余为 0
                level_messages = []
                for jj in range(w):
                    if jj == j:
                        msg = (M_arr[j] * scale) % self.q
                    else:
                        msg = np.zeros(N, dtype=np.int64)
                    level_messages.append(msg)
                levels_j.append(self._cm_glwe_enc_raw(level_messages, sk))
            rows.append(CmGlevCiphertext(levels=levels_j))

        return CmGgswCiphertext(params=self.params, rows=rows)

    # ── CM-GGSW ⊡ CM-GLWE 外积（Definition 11）──────────────────────────────

    def cm_external_product(self,
                             cm_ggsw: CmGgswCiphertext,
                             cm_glwe: CmGlweCiphertext) -> CmGlweCiphertext:
        """
        CM-GGSW ⊡ CM-GLWE 外积。

        语义（Theorem 2 / Definition 11）：
          CM-GGSW(M̃_1,...,M̃_w) ⊡ CM-GLWE(M_1,...,M_w)
          = CM-GLWE(M_1·M̃_1, ..., M_w·M̃_w)

        其中每个 slot 独立完成 negacyclic 多项式乘法。
        对于人脸识别：
          M̃_j = 第 j 个模板的量化特征多项式
          M_j  = 查询的 negacyclic twist 多项式（所有 slot 相同）
          M_j·M̃_j 的常数项 = ⟨template_j, query⟩

        计算流程（简化版仿真）：
          1. 对 CM-GLWE(query) 的每个 slot 做 gadget 分解：g^{-1}(B_j)
          2. 计算 Σ_l g^{-1}(B_j)[l] × CM-GGSW row[l]（CM 矩阵-向量积）
          3. 输出 w 个 slot 的结果

        注：完整实现需对 mask 和 body 都做分解，这里给出仿真层的简化版。
        """
        k, w = cm_ggsw.k, cm_ggsw.w
        ell, B_log = self.params.decomp_level, self.params.decomp_base_log
        N = self.params.polynomial_size
        B = 1 << B_log
        n_rows = k + w   # CM-GGSW 行数

        # 结果 mask 和 bodies（初始化为 0）
        result_mask = np.zeros((k, N), dtype=np.int64)
        result_bodies = np.zeros((w, N), dtype=np.int64)

        # 对 CM-GLWE 的共享 mask 和每个 body 分别做 gadget 分解
        # 简化：将 CM-GLWE 的 (k+w) 个多项式展平后分解
        ct_arr = cm_glwe.to_array()   # (k+w, N)

        for row_idx in range(n_rows):
            # 分解 CT[row_idx]（得到 ell 个小系数多项式）
            beta_list = gadget_decompose(ct_arr[row_idx], B_log, ell, self.q)

            for lev in range(ell):
                beta = beta_list[lev]   # (N,) 小系数多项式
                # 取 CM-GGSW 第 row_idx 行，第 lev 层的 CM-GLWE
                glev_ct: CmGlweCiphertext = cm_ggsw.rows[row_idx].levels[lev]

                # 累加到结果 mask
                for i in range(k):
                    prod = negacyclic_polymul_fft(beta, glev_ct.mask[i], self.q)
                    result_mask[i] = (result_mask[i] + prod) % self.q

                # 累加到结果 bodies（每个 slot 独立）
                for j in range(w):
                    prod = negacyclic_polymul_fft(beta, glev_ct.bodies[j], self.q)
                    result_bodies[j] = (result_bodies[j] + prod) % self.q

        return CmGlweCiphertext(
            params=self.params,
            mask=result_mask % self.q,
            bodies=result_bodies % self.q,
        )

    # ── 批量内积（人脸识别核心） ─────────────────────────────────────────────

    def batch_inner_products(self,
                              cm_ggsw: CmGgswCiphertext,
                              query_twisted_poly: np.ndarray,
                              sk: CmSecretKey) -> List[float]:
        """
        同时计算 w 个模板与 query 的内积（解密后）。

        query_twisted_poly: shape (N,)，negacyclic twist 后的量化查询向量
        返回：w 个 float，每个是模板与查询的余弦相似度估计值
        """
        w = self.params.packing_width
        # 构造 CM-GLWE：w 个 slot 都是同一个查询（复制 w 份）
        query_msgs = [query_twisted_poly.copy() for _ in range(w)]
        cm_query = self.cm_glwe_encrypt(query_msgs, sk)

        # CM 外积 → w 个内积结果
        result_ct = self.cm_external_product(cm_ggsw, cm_query)

        # 解密
        decoded_polys = self.cm_glwe_decrypt(result_ct, sk)

        # 提取常数项（constant term = inner product）并归一化
        scale = self.params.he_scale
        similarities = []
        for j in range(w):
            # 常数项 / Δ_sim / scale^2 = cosine similarity
            const_term = int(decoded_polys[j][0])
            # 中心化
            const_centered = centered_mod(const_term, self.params.plaintext_modulus)
            sim = const_centered / (scale ** 2)
            similarities.append(sim)
        return similarities


# ─── 便捷函数：仿真验证 ────────────────────────────────────────────────────────

def verify_cm_batch_inner_product(params: CmTfheParams = None,
                                   seed: int = 42) -> dict:
    """
    端到端仿真验证：加密 w 个模板，加密查询，外积，解密，对比明文结果。
    """
    if params is None:
        # 用更小的参数做仿真（加快速度）
        # 约束：B^L 足够大以保证 gadget 精度，B 足够小以控制 beta 噪声
        # q=2^32, delta=2^19, N=16, max_template≈10:
        #   gadget_err ≤ N*q/B^L*max_template < delta/2  → B^L > 16*10*2^13 = 2^20.3 → B_log*L≥21
        #   beta_noise  = (k+w)*L*N*B/2 < delta/2=2^18   → (k+w)*L*N*B/2 < 2^18
        # B_log=10, L=3: B^L=2^30 (精确), beta_noise=(k+w)*3*16*512 满足条件
        params = CmTfheParams(
            polynomial_size=16,    # 小维度便于调试
            glwe_dimension=1,
            packing_width=4,
            feature_dim=16,
            he_scale=10.0,
            decomp_level=3,
            decomp_base_log=10,
            plaintext_modulus=1 << 10,
        )

    rng = np.random.default_rng(seed)
    engine = CmCryptoEngine(params, rng_seed=seed)
    sk = CmSecretKey.generate(params, rng=np.random.default_rng(seed + 1))

    N = params.polynomial_size
    w = params.packing_width

    # 随机模板和查询（归一化）
    templates = []
    for _ in range(w):
        t = rng.standard_normal(N)
        t = t / np.linalg.norm(t)
        templates.append(t)
    query = rng.standard_normal(N)
    query = query / np.linalg.norm(query)

    # 明文内积
    plain_sims = [float(np.dot(t, query)) for t in templates]

    # 量化
    scale = params.he_scale
    template_polys = [np.round(t * scale).astype(np.int64) for t in templates]
    query_poly = np.round(make_negacyclic_twist(query * scale)).astype(np.int64)

    # CM-GGSW 加密 + 外积 + 解密
    cm_ggsw = engine.cm_ggsw_encrypt(template_polys, sk)
    he_sims = engine.batch_inner_products(cm_ggsw, query_poly, sk)

    errors = [abs(p - h) for p, h in zip(plain_sims, he_sims)]
    return {
        "plaintext_similarities": plain_sims,
        "he_similarities": he_sims,
        "max_error": max(errors),
        "mean_error": sum(errors) / len(errors),
        "passed": max(errors) < 0.1,
        "compression_ratio": cm_ggsw.compression_ratio_vs_standard(),
    }
