"""
Gaussian Image Masking（抗反演层）
与 BioShield 保持一致：σ=0.1 的高斯噪声作为 pre-extraction anti-inversion 防御。
"""
import numpy as np
from typing import Union
try:
    import torch
    from torchvision import transforms
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def gaussian_mask_numpy(image: np.ndarray, sigma: float = 0.1) -> np.ndarray:
    """
    对 numpy 图像数组添加高斯噪声并 clip 到 [0,1]。
    image: shape (H, W, C)，float32，值域 [0,1]
    """
    noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
    masked = np.clip(image + noise, 0.0, 1.0)
    return masked


def gaussian_mask_pil(image, sigma: float = 0.1):
    """
    对 PIL Image 添加高斯噪声。
    image: PIL Image（RGB）
    返回: 添加噪声后的 PIL Image
    """
    if not HAS_PIL:
        raise ImportError("需要 Pillow: pip install Pillow")
    arr = np.array(image).astype(np.float32) / 255.0
    masked = gaussian_mask_numpy(arr, sigma)
    return Image.fromarray((masked * 255).astype(np.uint8))


def gaussian_mask_tensor(image_tensor, sigma: float = 0.1):
    """
    对 PyTorch Tensor 添加高斯噪声。
    image_tensor: torch.Tensor shape (C, H, W)，值域 [0,1]
    返回: 添加噪声后的 Tensor
    """
    if not HAS_TORCH:
        raise ImportError("需要 torch: pip install torch")
    import torch
    noise = torch.randn_like(image_tensor) * sigma
    return torch.clamp(image_tensor + noise, 0.0, 1.0)


class GaussianMasker:
    """
    统一的 Gaussian Masking 接口，支持 PIL、numpy、Tensor 三种输入。
    """
    def __init__(self, sigma: float = 0.1):
        self.sigma = sigma

    def __call__(self, image):
        if HAS_TORCH:
            import torch
            if isinstance(image, torch.Tensor):
                return gaussian_mask_tensor(image, self.sigma)
        if HAS_PIL and isinstance(image, Image.Image):
            return gaussian_mask_pil(image, self.sigma)
        if isinstance(image, np.ndarray):
            return gaussian_mask_numpy(image, self.sigma)
        raise TypeError(f"不支持的图像类型: {type(image)}")

    def ssim_degradation_estimate(self, n_samples: int = 100) -> float:
        """
        估算 Gaussian Masking 导致的 SSIM 下降（基于随机噪声统计）。
        δSSIM ≈ -σ² / (σ² + 0.0001)  （近似）
        """
        return -self.sigma ** 2 / (self.sigma ** 2 + 1e-4)
