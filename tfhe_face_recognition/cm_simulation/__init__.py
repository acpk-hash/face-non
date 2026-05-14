"""
Bio-tfhe：CM-GGSW 加速的隐私保护人脸识别系统
基于：
  - BioVite (ICICS 2025)：TFHE 精确算术人脸识别
  - Sharing the Mask (TCHES 2025, ePrint 2025/2112)：CM-GGSW 批量外积
  - BioShield：K-Means 路由 + Gaussian Masking 三层架构
"""

from .params import CmTfheParams, DEFAULT_PARAMS
from .cm_core import (
    CmSecretKey, CmGlweCiphertext, CmGlevCiphertext,
    CmGgswCiphertext, CmCryptoEngine, verify_cm_batch_inner_product,
)
from .client import SimClient
from .server import SimServer, PerformanceComparator
from .masking import GaussianMasker
from .kmeans_routing import SphericalKMeans, CmKMeansRouter

__version__ = "1.0.0"
__all__ = [
    "CmTfheParams", "DEFAULT_PARAMS",
    "CmSecretKey", "CmGlweCiphertext", "CmGgswCiphertext", "CmCryptoEngine",
    "SimClient",
    "SimServer", "PerformanceComparator",
    "GaussianMasker", "SphericalKMeans", "CmKMeansRouter",
    "verify_cm_batch_inner_product",
]
