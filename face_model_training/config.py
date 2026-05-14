"""
配置文件 - BioVite + Masked FaceNet 系统参数
"""

# ==================== LSH 参数 ====================
LSH_NUM_TABLES = 10          # 哈希表数量
LSH_HASH_SIZE = 16           # 每个哈希的位数（2^16 = 65536 buckets）
LSH_FEATURE_DIM = 512        # FaceNet输出维度

# ==================== FaceNet 参数 ====================
FACENET_MODEL = 'vggface2'   # 预训练模型（与原始BioVite代码一致）
IMAGE_SIZE = 160             # 输入图像大小
FEATURE_DIM = 512            # 特征向量维度
MASKED_MODEL_PATH = './trained_models/masked_facenet.pth'  # 训练后的模型路径

TRAINED_MODEL_DIR = './trained_models'  # 训练后的模型路径

# ==================== 图像 Mask 参数 ====================
MASK_TYPE = 'gaussian'       # mask 类型: 'gaussian', 'random_block', 'partial_occlusion', 'blur'
GAUSSIAN_NOISE_STD = 0.1     # 高斯噪声标准差
BLOCK_MASK_SIZE = 40         # 随机块遮挡大小
OCCLUSION_RATIO = 0.3        # 部分遮挡比例
BLUR_KERNEL_SIZE = 15        # 模糊核大小

# ==================== 同态加密参数 ====================
HE_SCALE = 500.0             # 同态加密缩放因子（与原始BioVite代码一致）
SIMILARITY_THRESHOLD = 0.7   # 相似度阈值（与原始BioVite代码一致）

# ==================== 数据库参数 ====================
DATABASE_SIZE = 200        # 数据库中的人脸数量
DATABASE_PATH = './database'  # 数据库存储路径

# ==================== LFW 数据集参数 ====================
LFW_DATASET_PATH = './lfw_dataset'         # LFW数据集路径
LFW_MIN_IMAGES_PER_PERSON = 2              # 每个人至少需要的图片数（用于测试）

# ==================== 测试参数 ====================
TEST_POSITIVE_SAMPLES = 50   # 正样本数量（数据库中的人）
TEST_NEGATIVE_SAMPLES = 50   # 负样本数量（不在数据库的人）
TEST_TOTAL_SAMPLES = TEST_POSITIVE_SAMPLES + TEST_NEGATIVE_SAMPLES

# ==================== 训练参数 ====================
TRAIN_EPOCHS = 50            # 训练轮数
TRAIN_BATCH_SIZE = 32        # 批次大小
TRAIN_LEARNING_RATE = 1e-4   # 学习率
TRAIN_VALIDATION_SPLIT = 0.2 # 验证集比例

# ==================== 设备参数 ====================
DEVICE = 'cuda'              # 'cuda' or 'cpu'

# ==================== 日志参数 ====================
VERBOSE = True               # 是否打印详细信息
LOG_FILE = './logs/system.log'  # 日志文件路径
