"""
配置文件：包含所有项目配置参数
"""
import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据路径配置
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_PATH = os.path.join(DATA_DIR, 'raw', 'online_shopping_10_cats.csv')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')
TRAIN_DATA_PATH = os.path.join(PROCESSED_DIR, 'train.csv')
VAL_DATA_PATH = os.path.join(PROCESSED_DIR, 'val.csv')
TEST_DATA_PATH = os.path.join(PROCESSED_DIR, 'test.csv')

# 模型路径配置
MODEL_DIR = os.path.join(BASE_DIR, 'models')
SAVED_MODEL_PATH = os.path.join(MODEL_DIR, 'saved_model')
PRETRAINED_MODEL_NAME = 'bert-base-chinese'  # Hugging Face模型名称

# 日志路径
LOG_DIR = os.path.join(BASE_DIR, 'logs')
os.makedirs(LOG_DIR, exist_ok=True)

# 数据预处理配置
TRAIN_RATIO = 0.7      # 训练集比例
VAL_RATIO = 0.15       # 验证集比例
TEST_RATIO = 0.15      # 测试集比例
RANDOM_SEED = 42       # 随机种子，确保可复现

# 模型训练配置
MAX_LENGTH = 128       # 文本最大长度
BATCH_SIZE = 32        # 批次大小
NUM_EPOCHS = 3         # 训练轮数
LEARNING_RATE = 2e-5   # 学习率
WARMUP_STEPS = 500     # 预热步数
WEIGHT_DECAY = 0.01    # 权重衰减

# 设备配置
DEVICE = 'cuda'        # 使用GPU，如果没有GPU会自动改为cpu

# 标签配置
NUM_LABELS = 2         # 二分类：0-负面，1-正面
LABEL_NAMES = ['负面', '正面']
