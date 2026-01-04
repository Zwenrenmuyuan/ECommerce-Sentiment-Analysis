"""
模型训练模块：负责BERT模型的训练和评估
"""
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import numpy as np
import sys
import os
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *
from src.utils import load_dataset, get_device, save_model, calculate_metrics, print_metrics


def train_epoch(model, data_loader, optimizer, scheduler, device):
    """
    训练一个epoch
    
    Args:
        model: BERT模型
        data_loader: 数据加载器
        optimizer: 优化器
        scheduler: 学习率调度器
        device: 设备
    
    Returns:
        平均损失
    """
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(data_loader, desc="训练中")
    
    for batch in progress_bar:
        # 将数据移到设备上
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        # 清空梯度
        optimizer.zero_grad()
        
        # 前向传播
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        total_loss += loss.item()
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # 更新参数
        optimizer.step()
        scheduler.step()
        
        # 更新进度条
        progress_bar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(data_loader)
    return avg_loss


def evaluate(model, data_loader, device):
    """
    评估模型
    
    Args:
        model: BERT模型
        data_loader: 数据加载器
        device: 设备
    
    Returns:
        平均损失, 预测结果, 真实标签
    """
    model.eval()
    total_loss = 0
    predictions = []
    true_labels = []
    
    progress_bar = tqdm(data_loader, desc="评估中")
    
    with torch.no_grad():
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            # 前向传播
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            total_loss += loss.item()
            
            # 获取预测结果
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)
            
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(data_loader)
    return avg_loss, predictions, true_labels


def train():
    """主训练流程"""
    print("="*60)
    print("BERT情感分析模型训练")
    print("="*60)
    
    # 设置设备
    device = get_device()
    
    # 加载tokenizer
    print("\n正在加载BERT tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(PRETRAINED_MODEL_NAME)
    
    # 加载数据集
    print("\n正在加载数据集...")
    train_dataset = load_dataset(TRAIN_DATA_PATH, tokenizer, MAX_LENGTH)
    val_dataset = load_dataset(VAL_DATA_PATH, tokenizer, MAX_LENGTH)
    test_dataset = load_dataset(TEST_DATA_PATH, tokenizer, MAX_LENGTH)
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    
    # 加载BERT模型
    print(f"\n正在加载预训练模型: {PRETRAINED_MODEL_NAME}")
    model = BertForSequenceClassification.from_pretrained(
        PRETRAINED_MODEL_NAME,
        num_labels=NUM_LABELS
    )
    model.to(device)
    
    # 设置优化器
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # 设置学习率调度器
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=WARMUP_STEPS,
        num_training_steps=total_steps
    )
    
    # 训练循环
    print("\n" + "="*60)
    print("开始训练")
    print("="*60)
    
    best_val_loss = float('inf')
    training_history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': []
    }
    
    start_time = time.time()
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        print("-" * 60)
        
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        print(f"训练损失: {train_loss:.4f}")
        
        # 验证
        val_loss, val_preds, val_labels = evaluate(model, val_loader, device)
        val_metrics = calculate_metrics(val_preds, val_labels)
        
        print(f"验证损失: {val_loss:.4f}")
        print(f"验证准确率: {val_metrics['accuracy']:.4f} ({val_metrics['accuracy']*100:.2f}%)")
        
        # 记录历史
        training_history['train_loss'].append(train_loss)
        training_history['val_loss'].append(val_loss)
        training_history['val_accuracy'].append(val_metrics['accuracy'])
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_model(model, tokenizer, SAVED_MODEL_PATH)
            print(f"✓ 最佳模型已保存 (验证损失: {val_loss:.4f})")
    
    training_time = time.time() - start_time
    print(f"\n训练总耗时: {training_time/60:.2f} 分钟")
    
    # 在测试集上评估
    print("\n" + "="*60)
    print("在测试集上评估最佳模型")
    print("="*60)
    
    # 重新加载最佳模型
    model = BertForSequenceClassification.from_pretrained(SAVED_MODEL_PATH)
    model.to(device)
    
    test_loss, test_preds, test_labels = evaluate(model, test_loader, device)
    test_metrics = calculate_metrics(test_preds, test_labels)
    
    print(f"\n测试损失: {test_loss:.4f}")
    print_metrics(test_metrics)
    
    # 保存训练历史
    import json
    history_path = os.path.join(LOG_DIR, 'training_history.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        # 转换numpy类型为Python原生类型
        def convert_to_python_type(obj):
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj
        
        history_to_save = {
            'train_loss': [float(x) for x in training_history['train_loss']],
            'val_loss': [float(x) for x in training_history['val_loss']],
            'val_accuracy': [float(x) for x in training_history['val_accuracy']],
            'test_metrics': {k: convert_to_python_type(v) for k, v in test_metrics.items()}
        }
        json.dump(history_to_save, f, indent=4, ensure_ascii=False)
    
    print(f"\n训练历史已保存至: {history_path}")
    print("\n训练完成！")


if __name__ == '__main__':
    train()
