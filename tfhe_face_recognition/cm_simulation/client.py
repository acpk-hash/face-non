"""
Bio-tfhe 客户端
封装：特征提取 + Gaussian Masking + CM-GGSW 加密 + 解密

两层 API：
  SimClient   —— 使用本文件的 Python 仿真层（正确性验证）
  BioViteClient —— 调用 BioVite Rust 绑定（真正的 128-bit 安全）
"""

from __future__ import annotations

import numpy as np
import time
from typing import List, Optional, Tuple

from .params import CmTfheParams, DEFAULT_PARAMS
from .poly_arith import make_negacyclic_twist
from .masking import GaussianMasker
from .cm_core import (
    CmCryptoEngine, CmSecretKey, CmGgswCiphertext, CmGlweCiphertext
)


# ─── 特征提取器 ───────────────────────────────────────────────────────────────

class FaceNetExtractor:
    """
    FaceNet 特征提取器（InceptionResnetV1 pretrained on VGGFace2）。
    与 BioVite_sim 使用相同的模型。
    """

    def __init__(self):
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from facenet_pytorch import InceptionResnetV1, MTCNN
            import torch
            self._mtcnn = MTCNN(image_size=160, margin=0)
            self._model = InceptionResnetV1(pretrained='vggface2').eval()
            self._device = 'cpu'
            print("✅ FaceNet 模型加载成功")
        except Exception as e:
            print(f"⚠️  FaceNet 加载失败（{e}），使用随机特征模拟")
            self._model = None

    def extract(self, image) -> Optional[np.ndarray]:
        """
        从图像提取 512-d 特征向量（ℓ₂ 归一化）。
        image: PIL Image 或 numpy array
        返回: shape (512,) 的 float32 数组，如失败返回 None
        """
        self._load()
        if self._model is None:
            # 仿真模式：返回随机归一化向量
            v = np.random.randn(512).astype(np.float32)
            return v / np.linalg.norm(v)

        try:
            import torch
            from PIL import Image as PILImage
            if isinstance(image, np.ndarray):
                image = PILImage.fromarray((image * 255).astype(np.uint8))
            face = self._mtcnn(image)
            if face is None:
                return None
            face = face.unsqueeze(0)
            with torch.no_grad():
                emb = self._model(face).squeeze().numpy()
            emb = emb / np.linalg.norm(emb)
            return emb.astype(np.float32)
        except Exception as e:
            print(f"  特征提取错误: {e}")
            return None


# ─── 仿真客户端（Python 层，用于正确性验证） ────────────────────────────────

class SimClient:
    """
    CM-GGSW 仿真客户端（Python 仿真层）。
    用于验证 CM-GGSW 批量内积的正确性，以及测量理论加速比。

    注意：本客户端的加密是 Python 级仿真，不具备真正的 128-bit 安全性。
         真正的安全性由 BioViteClient 提供。
    """

    def __init__(self, params: CmTfheParams = DEFAULT_PARAMS,
                 rng_seed: int = 42):
        self.params = params
        self.engine = CmCryptoEngine(params, rng_seed=rng_seed)
        self.sk = CmSecretKey.generate(params, rng=np.random.default_rng(rng_seed))
        self.masker = GaussianMasker(sigma=params.gaussian_sigma)
        self.extractor = FaceNetExtractor()

    # ── 注册流程 ───────────────────────────────────────────────────────────

    def enroll_batch(self, features: List[np.ndarray]) -> CmGgswCiphertext:
        """
        加密一批（w 个）模板特征，生成一个 CM-GGSW 密文。

        features: List[np.ndarray]，长度 w，每个 shape (512,)，已归一化
        返回: CM-GGSW 密文（可以发给服务器存储）

        通信开销：1 个 CM-GGSW 替代 w 个独立 GGSW
          - 标准 w 个 GGSW：w × (k+1)² × L × N × 8 bytes
          - 1 个 CM-GGSW：(k+w)² × L × N × 8 bytes
          - 压缩比 ≈ w(k+1)²/(k+w)²（例如 k=3,w=4: 64/49 ≈ 1.3×）
        """
        w = self.params.packing_width
        assert len(features) == w, f"需要 w={w} 个特征，得到 {len(features)}"
        scale = self.params.he_scale
        # 量化
        template_polys = [
            np.round(f * scale).astype(np.int64) for f in features
        ]
        return self.engine.cm_ggsw_encrypt(template_polys, self.sk)

    def enroll_single_as_batch(self,
                                features: List[np.ndarray]) -> CmGgswCiphertext:
        """
        将任意数量的模板特征按 w 分批后加密。
        不足 w 时用零向量补位。
        """
        w = self.params.packing_width
        batch = list(features)
        zero = np.zeros(self.params.feature_dim, dtype=np.float32)
        while len(batch) < w:
            batch.append(zero.copy())
        return self.enroll_batch(batch[:w])

    # ── 查询流程 ───────────────────────────────────────────────────────────

    def prepare_query(self, feature: np.ndarray) -> np.ndarray:
        """
        将查询特征向量量化并做 negacyclic twist。
        这是发给服务器的 CM-GLWE 明文（服务器端 CM 外积使用）。
        """
        scale = self.params.he_scale
        q_scaled = feature * scale
        twisted = make_negacyclic_twist(q_scaled)
        return np.round(twisted).astype(np.int64)

    def decrypt_similarities(self, result_ct: CmGlweCiphertext) -> List[float]:
        """
        解密 CM-GLWE 密文，提取 w 个余弦相似度。
        result_ct: 服务器返回的 CM 外积结果密文
        """
        w = self.params.packing_width
        scale = self.params.he_scale
        decoded = self.engine.cm_glwe_decrypt(result_ct, self.sk)
        from .poly_arith import centered_mod
        sims = []
        for j in range(w):
            const = int(decoded[j][0])
            const_c = centered_mod(const, self.params.plaintext_modulus)
            sims.append(const_c / (scale ** 2))
        return sims


# ─── BioVite 客户端（真正的 128-bit 安全） ───────────────────────────────────

class BioViteClient:
    """
    基于 BioVite Rust 绑定的安全客户端。
    BioVite Rust bindings are not included in this package.
    Use SimClient instead for the Python simulation layer.
    """

    def __init__(self, *args, **kwargs):
        raise ImportError(
            "BioVite Rust bindings not available. Use SimClient instead."
        )
