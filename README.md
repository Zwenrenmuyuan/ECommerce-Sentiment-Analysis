# 基于BERT的电商评论情感分析系统

## 项目简介

本项目基于BERT中文预训练模型（bert-base-chinese）实现电商用户评论的情感分析，能够自动判断评论的情感倾向（正面/负面）。

## 项目结构

```
电商评论情感分析/
├── config.py                      # 配置文件
├── requirements.txt               # 依赖包列表
├── README.md                      # 项目说明
├── .gitignore                     # Git忽略文件
├── data/                          # 数据目录
│   ├── raw/                       # 原始数据
│   │   └── online_shopping_10_cats.csv
│   └── processed/                 # 预处理后的数据
│       ├── train.csv             # 训练集
│       ├── val.csv               # 验证集
│       └── test.csv              # 测试集
├── models/                        # 模型目录
│   └── saved_model/              # 训练好的模型
├── logs/                          # 日志目录
│   └── training_history.json    # 训练历史
├── scripts/                       # 辅助脚本
│   └── analyze_dataset.py        # 数据分析脚本
└── src/                          # 源代码目录
    ├── data_preprocessing.py     # 数据预处理
    ├── train.py                  # 模型训练
    ├── predict.py                # 模型推理
    └── utils.py                  # 工具函数
```

## 环境配置

### 1. 创建虚拟环境（推荐）

为了避免依赖冲突，强烈建议使用虚拟环境：

```bash
# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境
# Windows:
.venv\Scripts\activate

# Linux/Mac:
source .venv/bin/activate
```

激活后，命令行前会显示 `(.venv)` 标识。

### 2. 安装 PyTorch

**重要**: 需要先根据您的系统和 CUDA 版本安装 PyTorch。

#### 查看 CUDA 版本

在命令行执行以下命令查看您的 CUDA 版本：

```bash
# Windows / Linux
nvidia-smi

# 或者
nvcc --version
```

`nvidia-smi` 命令会在右上角显示 CUDA Version（如：CUDA Version: 12.6）。如果命令不存在或显示错误，说明您没有安装 CUDA，请选择 CPU 版本。

#### 选择安装命令

访问 [PyTorch 官网](https://pytorch.org/get-started/locally/) 选择适合您的配置，或参考以下常用命令：

**Windows 系统：**

```bash
# CUDA 12.6
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# CUDA 12.8
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# CUDA 13.0
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# CPU 版本（无 GPU）
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**Linux/Mac 系统：**

```bash
# CUDA 12.6
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# CPU 版本
pip3 install torch torchvision
```

**系统要求**：Python 3.10 或更高版本

### 3. 安装其他依赖

```bash
pip install -r requirements.txt
```

### 4. 硬件要求

- **推荐**: NVIDIA GPU (8GB+ 显存) + CUDA
- **最低**: CPU (训练时间较长)

## 使用说明

### 步骤1: 数据预处理

运行数据预处理脚本，将原始数据清洗并划分为训练集、验证集和测试集：

```bash
python src/data_preprocessing.py
```

**输出**:
- `data/processed/train.csv` - 训练集（70%）
- `data/processed/val.csv` - 验证集（15%）
- `data/processed/test.csv` - 测试集（15%）

### 步骤2: 模型训练

运行训练脚本开始训练BERT模型：

```bash
python src/train.py
```

**训练过程**:
- 默认训练3个epoch
- 使用AdamW优化器，学习率2e-5
- 自动保存验证集上表现最好的模型
- 训练完成后在测试集上评估

**输出**:
- `models/saved_model/` - 训练好的模型
- `logs/training_history.json` - 训练历史记录

### 步骤3: 模型预测

#### 3.1 交互式预测（推荐）

```bash
python src/predict.py --mode interactive
```

在交互界面输入评论文本，实时获取预测结果。

#### 3.2 演示预测

```bash
python src/predict.py --mode demo
```

使用预设的测试样例进行预测演示。

#### 3.3 批量预测

```bash
python src/predict.py --mode batch --input input.txt --output output.csv
```

从文件读取评论（每行一条），批量预测并保存结果。

## 模型性能

基于实际训练结果（在NVIDIA GeForce RTX 3060 Laptop GPU上测试）：

### 测试集性能指标
- **准确率 (Accuracy)**: 94.86%
- **精确率 (Precision)**: 94.98%
- **召回率 (Recall)**: 94.85%
- **F1分数 (F1-Score)**: 94.91%

### 训练效率
- **训练时间**: 34.08分钟（3个epoch，RTX 3060 Laptop GPU）
- **最佳验证准确率**: 95.06%（Epoch 2）
- **推理速度**: 约100-200条/秒（GPU）

### 混淆矩阵
```
预测\实际    负面   正面
负面        4451    240
正面         247   4545
```

模型在正面和负面情感分类上均表现优秀，错误分类率约5%。

## 配置参数

可在 `config.py` 中修改以下参数：

```python
# 训练参数
MAX_LENGTH = 128        # 文本最大长度
BATCH_SIZE = 32         # 批次大小
NUM_EPOCHS = 3          # 训练轮数
LEARNING_RATE = 2e-5    # 学习率

# 数据划分
TRAIN_RATIO = 0.7       # 训练集比例
VAL_RATIO = 0.15        # 验证集比例
TEST_RATIO = 0.15       # 测试集比例
```

## 注意事项

1. **首次运行**: 会自动从Hugging Face下载bert-base-chinese模型（约400MB），需要联网（国际互联网）
2. **显存不足**: 如果GPU显存不足，可以减小`BATCH_SIZE`
3. **训练时间**: CPU训练较慢，建议使用GPU加速

## 技术栈

- **深度学习框架**: PyTorch, Transformers
- **预训练模型**: bert-base-chinese
- **数据处理**: Pandas, NumPy, Scikit-learn
- **文本处理**: Hugging Face Tokenizer
