"""
数据预处理模块：负责数据清洗、分割和保存
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


def load_raw_data():
    """加载原始数据"""
    print("正在加载原始数据...")
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"原始数据加载完成，共 {len(df)} 条记录")
    return df


def clean_data(df):
    """数据清洗"""
    print("\n正在进行数据清洗...")
    
    # 删除类别列（只做二分类情感分析，不需要商品类别）
    if 'cat' in df.columns:
        df = df.drop('cat', axis=1)
        print("已删除商品类别列")
    
    # 处理缺失值
    initial_count = len(df)
    df = df.dropna(subset=['review'])
    dropped_count = initial_count - len(df)
    if dropped_count > 0:
        print(f"删除了 {dropped_count} 条缺失评论数据")
    
    # 去除重复数据
    initial_count = len(df)
    df = df.drop_duplicates(subset=['review'])
    dropped_count = initial_count - len(df)
    if dropped_count > 0:
        print(f"删除了 {dropped_count} 条重复评论数据")
    
    # 文本清洗：去除空白字符、特殊标记
    df['review'] = df['review'].str.strip()
    df['review'] = df['review'].str.replace('\r\n', ' ', regex=False)
    df['review'] = df['review'].str.replace('\n', ' ', regex=False)
    df['review'] = df['review'].str.replace('\r', ' ', regex=False)
    df['review'] = df['review'].str.replace('\t', ' ', regex=False)
    df['review'] = df['review'].str.replace('﻿', '', regex=False)  # 去除BOM标记
    
    # 过滤过短或过长的评论
    df['review_length'] = df['review'].str.len()
    df = df[(df['review_length'] >= 5) & (df['review_length'] <= 500)]
    print(f"过滤后剩余 {len(df)} 条有效数据")
    df = df.drop('review_length', axis=1)
    
    # 重置索引
    df = df.reset_index(drop=True)
    
    print("数据清洗完成")
    return df


def analyze_data_distribution(df):
    """分析数据分布"""
    print("\n数据分布统计：")
    print(df['label'].value_counts().sort_index())
    print(f"\n正面评论占比: {(df['label']==1).sum() / len(df) * 100:.2f}%")
    print(f"负面评论占比: {(df['label']==0).sum() / len(df) * 100:.2f}%")
    
    # 评论长度统计
    review_lengths = df['review'].str.len()
    print(f"\n评论长度统计：")
    print(f"平均长度: {review_lengths.mean():.2f}")
    print(f"最短长度: {review_lengths.min()}")
    print(f"最长长度: {review_lengths.max()}")


def split_data(df):
    """划分训练集、验证集和测试集"""
    print(f"\n正在划分数据集...")
    print(f"训练集比例: {TRAIN_RATIO}, 验证集比例: {VAL_RATIO}, 测试集比例: {TEST_RATIO}")
    
    # 先分出训练集
    train_df, temp_df = train_test_split(
        df, 
        test_size=(1 - TRAIN_RATIO),
        random_state=RANDOM_SEED,
        stratify=df['label']  # 按标签分层采样，保持比例
    )
    
    # 再从剩余数据中分出验证集和测试集
    val_ratio_adjusted = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_ratio_adjusted),
        random_state=RANDOM_SEED,
        stratify=temp_df['label']
    )
    
    print(f"训练集: {len(train_df)} 条")
    print(f"验证集: {len(val_df)} 条")
    print(f"测试集: {len(test_df)} 条")
    
    return train_df, val_df, test_df


def save_processed_data(train_df, val_df, test_df):
    """保存处理后的数据"""
    print("\n正在保存处理后的数据...")
    
    # 确保目录存在
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    # 保存为CSV
    train_df.to_csv(TRAIN_DATA_PATH, index=False, encoding='utf-8')
    val_df.to_csv(VAL_DATA_PATH, index=False, encoding='utf-8')
    test_df.to_csv(TEST_DATA_PATH, index=False, encoding='utf-8')
    
    print(f"训练集已保存至: {TRAIN_DATA_PATH}")
    print(f"验证集已保存至: {VAL_DATA_PATH}")
    print(f"测试集已保存至: {TEST_DATA_PATH}")


def main():
    """主流程"""
    print("="*60)
    print("数据预处理流程开始")
    print("="*60)
    
    # 1. 加载原始数据
    df = load_raw_data()
    
    # 2. 数据清洗
    df = clean_data(df)
    
    # 3. 数据分布分析
    analyze_data_distribution(df)
    
    # 4. 划分数据集
    train_df, val_df, test_df = split_data(df)
    
    # 5. 保存处理后的数据
    save_processed_data(train_df, val_df, test_df)
    
    print("\n" + "="*60)
    print("数据预处理流程完成！")
    print("="*60)


if __name__ == '__main__':
    main()
