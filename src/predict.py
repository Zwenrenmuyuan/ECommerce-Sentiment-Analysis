"""
模型推理模块：使用训练好的模型进行预测
"""
import torch
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *
from src.utils import load_model_for_inference


class SentimentPredictor:
    """情感预测器类"""
    
    def __init__(self, model_path=None):
        """
        初始化预测器
        
        Args:
            model_path: 模型路径，默认使用配置文件中的路径
        """
        if model_path is None:
            model_path = SAVED_MODEL_PATH
        
        print(f"正在加载模型: {model_path}")
        self.model, self.tokenizer, self.device = load_model_for_inference(model_path)
        print("模型加载完成！\n")
    
    def predict(self, text):
        """
        预测单条文本的情感
        
        Args:
            text: 评论文本
        
        Returns:
            dict: 包含预测标签、标签名称和置信度
        """
        # 编码文本
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=MAX_LENGTH,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # 预测
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            logits = outputs.logits
            
            # 获取预测结果
            probs = torch.softmax(logits, dim=1)
            predicted_label = torch.argmax(logits, dim=1).item()
            confidence = probs[0][predicted_label].item()
        
        return {
            'label': predicted_label,
            'label_name': LABEL_NAMES[predicted_label],
            'confidence': confidence,
            'probabilities': {
                LABEL_NAMES[i]: probs[0][i].item() 
                for i in range(NUM_LABELS)
            }
        }
    
    def predict_batch(self, texts):
        """
        批量预测
        
        Args:
            texts: 文本列表
        
        Returns:
            list: 预测结果列表
        """
        results = []
        for text in texts:
            result = self.predict(text)
            results.append(result)
        return results


def interactive_predict():
    """交互式预测"""
    print("="*60)
    print("BERT情感分析模型 - 交互式预测")
    print("="*60)
    print("输入 'q' 或 'quit' 退出\n")
    
    # 初始化预测器
    predictor = SentimentPredictor()
    
    while True:
        # 获取用户输入
        text = input("请输入评论文本: ").strip()
        
        # 退出条件
        if text.lower() in ['q', 'quit', 'exit']:
            print("\n感谢使用！再见~")
            break
        
        # 跳过空输入
        if not text:
            print("输入为空，请重新输入。\n")
            continue
        
        # 预测
        result = predictor.predict(text)
        
        # 显示结果
        print("\n" + "-"*60)
        print(f"预测结果: {result['label_name']}")
        print(f"置信度: {result['confidence']*100:.2f}%")
        print(f"详细概率分布:")
        for label_name, prob in result['probabilities'].items():
            print(f"  {label_name}: {prob*100:.2f}%")
        print("-"*60 + "\n")


def batch_predict_from_file(input_file, output_file=None):
    """
    从文件批量预测
    
    Args:
        input_file: 输入文件路径（每行一条评论）
        output_file: 输出文件路径，默认为None则打印到控制台
    """
    import pandas as pd
    
    print(f"正在从文件加载数据: {input_file}")
    
    # 读取文件
    with open(input_file, 'r', encoding='utf-8') as f:
        texts = [line.strip() for line in f if line.strip()]
    
    print(f"共读取 {len(texts)} 条评论\n")
    
    # 初始化预测器
    predictor = SentimentPredictor()
    
    # 批量预测
    print("开始预测...")
    results = predictor.predict_batch(texts)
    
    # 整理结果
    df = pd.DataFrame({
        '评论': texts,
        '预测标签': [r['label'] for r in results],
        '情感倾向': [r['label_name'] for r in results],
        '置信度': [f"{r['confidence']*100:.2f}%" for r in results]
    })
    
    # 输出结果
    if output_file:
        df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n预测结果已保存至: {output_file}")
    else:
        print("\n预测结果:")
        print(df.to_string(index=False))
    
    # 统计信息
    print(f"\n情感分布统计:")
    print(df['情感倾向'].value_counts())


def demo_predict():
    """演示预测功能"""
    print("="*60)
    print("BERT情感分析模型 - 演示预测")
    print("="*60)
    
    # 测试样例
    test_reviews = [
        "这个商品质量非常好，物流很快，非常满意！",
        "太差劲了，用了一天就坏了，强烈不推荐！",
        "价格有点贵，但是质量还可以，总体还算满意。",
        "物流速度很快，包装也很好，商品符合预期。",
        "完全不值这个价格，质量太差，后悔购买。"
    ]
    
    # 初始化预测器
    predictor = SentimentPredictor()
    
    # 预测并显示结果
    print("\n测试样例预测结果:\n")
    for i, text in enumerate(test_reviews, 1):
        result = predictor.predict(text)
        print(f"{i}. 评论: {text}")
        print(f"   预测: {result['label_name']} (置信度: {result['confidence']*100:.2f}%)")
        print()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='BERT情感分析模型预测')
    parser.add_argument('--mode', type=str, default='interactive', 
                       choices=['interactive', 'demo', 'batch'],
                       help='预测模式: interactive(交互式), demo(演示), batch(批量)')
    parser.add_argument('--input', type=str, help='批量预测输入文件')
    parser.add_argument('--output', type=str, help='批量预测输出文件')
    
    args = parser.parse_args()
    
    if args.mode == 'interactive':
        interactive_predict()
    elif args.mode == 'demo':
        demo_predict()
    elif args.mode == 'batch':
        if not args.input:
            print("错误: batch模式需要指定 --input 参数")
        else:
            batch_predict_from_file(args.input, args.output)
