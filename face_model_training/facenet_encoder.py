"""
Masked FaceNet 特征提取封装
支持对输入图像进行 mask 处理后提取特征
"""

import torch
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
from typing import Optional, Tuple
import config
from image_masker import ImageMasker
import os
from pathlib import Path


class MaskedFaceNetEncoder:
    """Masked FaceNet特征提取器，使用128维度特征（适配BioVite库）"""

    def __init__(self, device: str = 'cuda', use_mask: bool = False, model_path: str = None):
        """
        初始化Masked FaceNet模型

        Args:
            device: 'cuda' or 'cpu'
            use_mask: 是否在提取特征前对图像进行mask处理
            model_path: 预训练模型路径（如果为None，则使用默认的vggface2预训练）
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.use_mask = use_mask
        print(f"🔧 使用设备: {self.device}")
        print(f"🎭 是否使用Mask: {self.use_mask}")

        # 初始化MTCNN（人脸检测和对齐）
        self.mtcnn = MTCNN(
            image_size=config.IMAGE_SIZE,
            margin=0,
            min_face_size=20,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=True,
            device=self.device
        )

        # 初始化FaceNet编码器
        # 直接使用原始预训练模型，不加载自定义训练的模型
        self.encoder = InceptionResnetV1(
            pretrained='vggface2',
            classify=False,
            device=self.device
        ).eval()
        print(f"✅ FaceNet模型加载完成: vggface2")

    def extract_feature(self, image: Image.Image, apply_mask: Optional[bool] = None) -> Optional[np.ndarray]:
        """
        从PIL Image提取512维特征向量（与原始BioVite代码一致）

        Args:
            image: PIL Image对象
            apply_mask: 是否应用mask（默认使用初始化时的设置）

        Returns:
            feature: 归一化的512维numpy数组，如果检测失败返回None
        """
        try:
            if apply_mask is None:
                apply_mask = self.use_mask

            # 转换为numpy数组
            image_array = np.array(image)

            # 应用 mask 处理
            if apply_mask:
                image_array = ImageMasker.apply_mask(image_array)

            # MTCNN检测和对齐
            face_tensor = self.mtcnn(image_array)

            if face_tensor is None:
                return None

            # 提取特征
            with torch.no_grad():
                face_tensor = face_tensor.unsqueeze(0).to(self.device)
                feature = self.encoder(face_tensor)
                feature = feature.cpu().numpy().squeeze()

            return feature.astype(np.float32)

        except Exception as e:
            print(f"❌ 特征提取失败: {e}")
            return None

    def extract_features_batch(self, images: list, apply_mask: Optional[bool] = None) -> Tuple[list, list]:
        """
        批量提取特征

        Args:
            images: PIL Image列表
            apply_mask: 是否应用mask（默认使用初始化时的设置）

        Returns:
            features: 特征向量列表（成功的）
            indices: 成功的索引列表
        """
        features = []
        success_indices = []

        for i, image in enumerate(images):
            feature = self.extract_feature(image, apply_mask)
            if feature is not None:
                features.append(feature)
                success_indices.append(i)

        return features, success_indices

    @staticmethod
    def normalize(feature: np.ndarray) -> list:
        """
        归一化特征向量并转换为列表（与原始BioVite代码一致）

        Args:
            feature: 512维numpy数组

        Returns:
            normalized_list: 归一化后的列表
        """
        feature = feature / np.linalg.norm(feature)
        # 与原始BioVite代码一致，进行量化操作
        return [round(v * 512) / 512 for v in feature]

    @staticmethod
    def twist_feature(feature: list) -> list:
        """
        对特征进行twist变换（用于GLWE查询）

        这是原BioVite代码中的操作，用于同态内积计算

        Args:
            feature: 512维特征列表

        Returns:
            twisted: twist后的特征列表
        """
        twisted = feature[:]
        for i in range(512):
            if i > 0:
                twisted[i] = -feature[512 - i]
        return twisted


def test_encoder():
    """测试编码器功能"""
    print("\n" + "="*60)
    print("测试 Masked FaceNet 编码器")
    print("="*60)

    # 测试1: 使用默认预训练模型（带 mask）
    print(f"\n--- 测试1: 带 Mask 的特征提取 ---")
    encoder1 = MaskedFaceNetEncoder(use_mask=True)

    # 创建测试图像（随机噪声）
    test_image = Image.fromarray(np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8))

    # 提取特征
    feature = encoder1.extract_feature(test_image)

    if feature is not None:
        print(f"✅ 特征提取成功")
        print(f"   维度: {feature.shape}")
        print(f"   范围: [{feature.min():.4f}, {feature.max():.4f}]")
        print(f"   L2范数: {np.linalg.norm(feature):.6f}")

        # 测试归一化
        normalized = encoder1.normalize(feature)
        print(f"\n归一化列表长度: {len(normalized)}")
        print(f"归一化后L2范数: {np.linalg.norm(normalized):.6f}")

        # 测试twist
        twisted = encoder1.twist_feature(normalized)
        print(f"Twist后长度: {len(twisted)}")

    else:
        print("⚠️ 未检测到人脸（这是正常的，因为使用了随机噪声）")

    # 测试2: 同一图像，不带 mask
    print(f"\n--- 测试2: 不带 Mask 的特征提取 ---")
    encoder2 = MaskedFaceNetEncoder(use_mask=False)
    feature2 = encoder2.extract_feature(test_image, apply_mask=False)

    if feature2 is not None:
        print(f"✅ 特征提取成功")
        print(f"   维度: {feature2.shape}")

    print("\n" + "="*60)


if __name__ == '__main__':
    test_encoder()
