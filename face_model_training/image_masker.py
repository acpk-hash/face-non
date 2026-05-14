"""
图像 Mask 处理模块
提供多种图像遮挡和噪声添加方法，用于增强模型的安全性
"""

import numpy as np
from PIL import Image
from typing import Optional, Tuple
import cv2
import config


class ImageMasker:
    """图像 Mask 处理工具类"""

    @staticmethod
    def add_gaussian_noise(image: np.ndarray, std: float = config.GAUSSIAN_NOISE_STD) -> np.ndarray:
        """
        添加高斯噪声

        Args:
            image: 输入图像 (H, W, C), 范围 [0, 255]
            std: 噪声标准差

        Returns:
            带噪声的图像
        """
        image_float = image.astype(np.float32) / 255.0
        noise = np.random.normal(0, std, image.shape)
        noisy_image = np.clip(image_float + noise, 0, 1)
        return (noisy_image * 255).astype(np.uint8)

    @staticmethod
    def random_block_occlusion(image: np.ndarray, block_size: int = config.BLOCK_MASK_SIZE) -> np.ndarray:
        """
        随机块遮挡

        Args:
            image: 输入图像 (H, W, C)
            block_size: 遮挡块大小

        Returns:
            遮挡后的图像
        """
        h, w, _ = image.shape
        x = np.random.randint(0, w - block_size)
        y = np.random.randint(0, h - block_size)

        masked_image = image.copy()
        masked_image[y:y+block_size, x:x+block_size] = np.random.randint(0, 256, (block_size, block_size, 3), dtype=np.uint8)

        return masked_image

    @staticmethod
    def partial_occlusion(image: np.ndarray, occlusion_ratio: float = config.OCCLUSION_RATIO) -> np.ndarray:
        """
        部分遮挡（随机像素遮挡）

        Args:
            image: 输入图像 (H, W, C)
            occlusion_ratio: 遮挡比例 (0-1)

        Returns:
            遮挡后的图像
        """
        h, w, _ = image.shape
        mask = np.random.rand(h, w) < occlusion_ratio

        masked_image = image.copy()
        masked_image[mask] = np.random.randint(0, 256, mask.sum() * 3, dtype=np.uint8).reshape(-1, 3)

        return masked_image

    @staticmethod
    def gaussian_blur(image: np.ndarray, kernel_size: int = config.BLUR_KERNEL_SIZE) -> np.ndarray:
        """
        高斯模糊

        Args:
            image: 输入图像 (H, W, C)
            kernel_size: 模糊核大小

        Returns:
            模糊后的图像
        """
        if kernel_size % 2 == 0:
            kernel_size += 1

        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    @staticmethod
    def apply_mask(image: np.ndarray, mask_type: str = config.MASK_TYPE) -> np.ndarray:
        """
        根据配置应用相应的 mask 方法

        Args:
            image: 输入图像
            mask_type: mask 类型

        Returns:
            处理后的图像
        """
        if mask_type == 'gaussian':
            return ImageMasker.add_gaussian_noise(image)
        elif mask_type == 'random_block':
            return ImageMasker.random_block_occlusion(image)
        elif mask_type == 'partial_occlusion':
            return ImageMasker.partial_occlusion(image)
        elif mask_type == 'blur':
            return ImageMasker.gaussian_blur(image)
        else:
            raise ValueError(f"Unsupported mask type: {mask_type}")

    @staticmethod
    def mask_image_pil(image: Image.Image, mask_type: str = config.MASK_TYPE) -> Image.Image:
        """
        处理 PIL Image 对象

        Args:
            image: PIL Image 对象
            mask_type: mask 类型

        Returns:
            处理后的 PIL Image 对象
        """
        image_array = np.array(image)
        masked_array = ImageMasker.apply_mask(image_array, mask_type)
        return Image.fromarray(masked_array)


def test_image_masker():
    """测试图像 mask 处理功能"""
    print("\n" + "="*60)
    print("测试图像 Mask 处理")
    print("="*60)

    # 创建测试图像（人脸大小）
    test_image = Image.fromarray(np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8))
    print(f"原始图像大小: {test_image.size}")

    # 测试各种 mask 类型
    mask_types = ['gaussian', 'random_block', 'partial_occlusion', 'blur']

    for mask_type in mask_types:
        try:
            masked_image = ImageMasker.mask_image_pil(test_image, mask_type)
            print(f"✅ {mask_type} 处理成功")
            assert masked_image.size == test_image.size
        except Exception as e:
            print(f"❌ {mask_type} 处理失败: {e}")

    # 保存示例
    try:
        test_image.save('./results/original_test_image.png')
        for mask_type in mask_types:
            masked_img = ImageMasker.mask_image_pil(test_image, mask_type)
            masked_img.save(f'./results/masked_test_image_{mask_type}.png')
        print(f"✅ 示例图像已保存到 results/ 目录")
    except Exception as e:
        print(f"⚠️ 保存示例图像失败: {e}")

    print("\n" + "="*60)


if __name__ == '__main__':
    test_image_masker()
