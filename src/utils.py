"""
工具函数模块：提供通用功能函数
"""
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from transformers import BertTokenizer
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


class SentimentDataset(Dataset):
    """情感分析数据集类"""
    
    def __init__(self, texts, labels, tokenizer, max_length):
        """
        初始化数据集
        
        Args:
            texts: 评论文本列表
            labels: 标签列表
            tokenizer: BERT分词器
            max_length: 最大序列长度
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        """获取单个样本"""
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # 使用BERT tokenizer进行编码
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,        # 添加[CLS]和[SEP]
            max_length=self.max_length,
            padding='max_length',           # 填充到max_length
            truncation=True,                # 截断超长文本
            return_attention_mask=True,     # 返回attention mask
            return_tensors='pt'             # 返回PyTorch张量
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


def load_dataset(data_path, tokenizer, max_length):
    """
    加载数据集
    
    Args:
        data_path: 数据文件路径
        tokenizer: BERT分词器
        max_length: 最大序列长度
    
    Returns:
        SentimentDataset对象
    """
    df = pd.read_csv(data_path)
    texts = df['review'].tolist()
    labels = df['label'].tolist()
    
    return SentimentDataset(texts, labels, tokenizer, max_length)


def get_device():
    """获取可用的设备（GPU或CPU）"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("使用CPU")
    return device


def save_model(model, tokenizer, save_path):
    """
    保存模型和tokenizer
    
    Args:
        model: 训练好的模型
        tokenizer: 分词器
        save_path: 保存路径
    """
    os.makedirs(save_path, exist_ok=True)
    
    # 保存模型
    model.save_pretrained(save_path)
    # 保存tokenizer
    tokenizer.save_pretrained(save_path)
    
    print(f"模型已保存至: {save_path}")


def load_model_for_inference(model_path):
    """
    加载训练好的模型用于推理
    
    Args:
        model_path: 模型路径
    
    Returns:
        model, tokenizer, device
    """
    from transformers import BertForSequenceClassification
    
    device = get_device()
    
    # 加载模型
    model = BertForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    # 加载tokenizer
    tokenizer = BertTokenizer.from_pretrained(model_path)
    
    return model, tokenizer, device


def calculate_metrics(predictions, labels):
    """
    计算评估指标
    
    Args:
        predictions: 预测结果
        labels: 真实标签
    
    Returns:
        dict: 包含各项指标的字典
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average='binary')
    recall = recall_score(labels, predictions, average='binary')
    f1 = f1_score(labels, predictions, average='binary')
    cm = confusion_matrix(labels, predictions)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm
    }


def print_metrics(metrics):
    """打印评估指标"""
    print("\n" + "="*60)
    print("模型评估结果")
    print("="*60)
    print(f"准确率 (Accuracy):  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"精确率 (Precision): {metrics['precision']:.4f}")
    print(f"召回率 (Recall):    {metrics['recall']:.4f}")
    print(f"F1分数 (F1-Score):  {metrics['f1_score']:.4f}")
    print("\n混淆矩阵:")
    print(metrics['confusion_matrix'])
    print("="*60)
