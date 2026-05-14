"""
Bio-tfhe 系统参数定义
基于 BioVite (ICICS 2025) 参数，扩展支持 CM-GGSW (Sharing the Mask, TCHES 2025)

参数设计：
  - polynomial_size N=512：与特征维度 d=512 对应，支持 negacyclic 内积技巧
  - glwe_dimension k=3：GLWE 密钥维数（对应 glwe_size = k+1 = 4）
  - decomp_level L=2, base_log B=16：分解参数
  - plaintext_modulus t=2^19, delta=2^45：编码参数
  - packing_width w：CM-GGSW 的打包宽度（同时处理 w 个模板）
"""

from dataclasses import dataclass, field
from typing import Optional

# ─── 固定 TFHE 参数（与 BioVite 保持一致，128-bit LWE 安全） ──────────────────

N = 512                    # 多项式环度数  Z_q[X]/(X^512 + 1)
K = 3                      # GLWE 密钥维数（glwe_size = K+1 = 4）
STD_DEV = 3.2 / (2**24)   # 噪声标准差（等效于 q=2^40 下的 3.2/q）
PLAINTEXT_MODULUS = 1 << 19    # 明文模数 t = 2^19
DELTA = 1 << 45            # 编码缩放因子 Δ = 2^45（对应 q=2^64）
DECOMP_BASE_LOG = 16       # 分解基数对数 B = 2^16
DECOMP_LEVEL = 2           # 分解层数 L = 2

# ─── 人脸识别应用参数 ─────────────────────────────────────────────────────────

FEATURE_DIM = 512          # FaceNet 特征维度 d = 512
HE_SCALE = 500.0           # 量化缩放因子（特征值 × 500 取整）
SIMILARITY_THRESHOLD = 0.7 # 余弦相似度判决阈值 τ

# ─── CM-GGSW 打包参数 ─────────────────────────────────────────────────────────

DEFAULT_PACKING_WIDTH = 4  # 默认打包宽度 w=4（同时处理 4 个模板）

# ─── K-Means 路由参数 ─────────────────────────────────────────────────────────

KMEANS_N_CLUSTERS = 100    # 聚类数 K = 100
KMEANS_TOP_K = 3           # 查询时选取 top-k 个候选簇

# ─── Gaussian Masking 参数 ────────────────────────────────────────────────────

GAUSSIAN_SIGMA = 0.1       # 高斯噪声标准差 σ = 0.1

@dataclass
class CmTfheParams:
    """
    CM-GGSW 系统完整参数封装。
    封装了 TFHE 参数 + CM 打包宽度 + 应用层参数。
    """
    # TFHE core params
    polynomial_size: int = N
    glwe_dimension: int = K          # k，密钥多项式数量（glwe_size = k+1）
    std_dev: float = STD_DEV
    plaintext_modulus: int = PLAINTEXT_MODULUS
    delta: int = DELTA
    decomp_base_log: int = DECOMP_BASE_LOG
    decomp_level: int = DECOMP_LEVEL

    # CM-GGSW packing
    packing_width: int = DEFAULT_PACKING_WIDTH   # w

    # face recognition
    feature_dim: int = FEATURE_DIM
    he_scale: float = HE_SCALE
    threshold: float = SIMILARITY_THRESHOLD

    # K-Means routing
    n_clusters: int = KMEANS_N_CLUSTERS
    top_k_clusters: int = KMEANS_TOP_K

    # Gaussian masking
    gaussian_sigma: float = GAUSSIAN_SIGMA

    # ── 派生属性 ─────────────────────────────────────────────────────────────

    @property
    def glwe_size(self) -> int:
        """glwe_size = k + 1"""
        return self.glwe_dimension + 1

    @property
    def cm_ggsw_rows(self) -> int:
        """CM-GGSW 矩阵行数 = (k + w)（比标准 GGSW 多 w-1 行）"""
        return self.glwe_dimension + self.packing_width

    @property
    def standard_ggsw_rows(self) -> int:
        """标准 GGSW 矩阵行数 = k + 1"""
        return self.glwe_size

    @property
    def cm_ggsw_poly_count(self) -> int:
        """
        CM-GGSW 存储的多项式数量（Fourier 域）。
        矩阵尺寸：(k+w) × L × (k+w)
        标准 GGSW：(k+1) × L × (k+1)
        """
        r = self.cm_ggsw_rows
        return r * self.decomp_level * r

    @property
    def standard_ggsw_poly_count(self) -> int:
        """标准 GGSW 存储的多项式数量。"""
        r = self.standard_ggsw_rows
        return r * self.decomp_level * r

    @property
    def ops_per_inner_product_standard(self) -> int:
        """标准 GGSW ⊡ GLWE：每个内积所需的 Fourier 多项式乘法次数。"""
        return (self.glwe_size ** 2) * self.decomp_level

    @property
    def ops_per_inner_product_cm(self) -> int:
        """
        CM-GGSW ⊡ CM-GLWE：w 个内积共用的总多项式乘法次数，
        摊销到每个内积的代价。
        """
        total = (self.cm_ggsw_rows ** 2) * self.decomp_level
        return total / self.packing_width   # 摊销

    @property
    def cm_speedup_factor(self) -> float:
        """CM-GGSW 相对于标准 GGSW 的理论加速比（仅外积层面）。"""
        std = self.ops_per_inner_product_standard
        cm  = self.ops_per_inner_product_cm
        return std / cm

    def summary(self) -> str:
        lines = [
            "=" * 58,
            "  Bio-tfhe CM-GGSW 系统参数",
            "=" * 58,
            f"  TFHE:  N={self.polynomial_size}, k={self.glwe_dimension}, "
            f"L={self.decomp_level}, B=2^{self.decomp_base_log}",
            f"  CM:    w={self.packing_width} (packing width)",
            f"  Face:  d={self.feature_dim}, scale={self.he_scale}, τ={self.threshold}",
            f"  Index: K={self.n_clusters} clusters, top-{self.top_k_clusters}",
            f"  Mask:  Gaussian σ={self.gaussian_sigma}",
            "-" * 58,
            f"  GGSW 矩阵: 标准 {self.standard_ggsw_rows}×{self.decomp_level}×{self.standard_ggsw_rows}",
            f"             CM    {self.cm_ggsw_rows}×{self.decomp_level}×{self.cm_ggsw_rows}",
            f"  每内积 Fourier 乘法: 标准={self.ops_per_inner_product_standard:.0f}",
            f"                       CM  ={self.ops_per_inner_product_cm:.1f} (摊销)",
            f"  理论加速比 (外积层): {self.cm_speedup_factor:.2f}×",
            "=" * 58,
        ]
        return "\n".join(lines)


# 默认参数实例
DEFAULT_PARAMS = CmTfheParams()
