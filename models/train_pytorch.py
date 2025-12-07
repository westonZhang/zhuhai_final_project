#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyTorch模型训练和评估脚本
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.common import load_config, save_object

# 检查是否有可用的GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备：{device}")

class CustomDataset(Dataset):
    """
    自定义PyTorch数据集
    """
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class NeuralNetwork(nn.Module):
    """
    神经网络模型
    """
    def __init__(self, input_dim):
        super(NeuralNetwork, self).__init__()
        config = load_config('config/config.yaml')
        pytorch_config = config['pytorch']
        layers = pytorch_config['layers']
        
        # 构建神经网络层
        self.network = nn.Sequential()
        
        # 输入层到第一个隐藏层
        self.network.add_module('fc1', nn.Linear(input_dim, layers[0]))
        self.network.add_module('relu1', nn.ReLU())
        self.network.add_module('dropout1', nn.Dropout(p=pytorch_config['dropout']))
        
        # 隐藏层
        for i in range(1, len(layers)):
            self.network.add_module(f'fc{i+1}', nn.Linear(layers[i-1], layers[i]))
            self.network.add_module(f'relu{i+1}', nn.ReLU())
            self.network.add_module(f'dropout{i+1}', nn.Dropout(p=pytorch_config['dropout']))
        
        # 输出层
        self.network.add_module('fc_out', nn.Linear(layers[-1], 1))
        self.network.add_module('sigmoid', nn.Sigmoid())
    
    def forward(self, x):
        return self.network(x)

def load_featured_data():
    """
    加载特征工程处理后的数据
    """
    X_processed = np.load('data/X_processed.npy')
    X_selected = np.load('data/X_selected.npy')
    y = np.load('data/y.npy')
    
    print(f"特征工程处理后的数据维度：{X_processed.shape}")
    print(f"特征选择后的数据维度：{X_selected.shape}")
    print(f"目标变量维度：{y.shape}")
    
    return X_processed, X_selected, y

def split_train_test(X, y):
    """
    划分训练集和测试集
    """
    config = load_config('config/config.yaml')
    test_size = 1 - config['data']['train_test_split']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    print(f"训练集大小：{X_train.shape[0]}，测试集大小：{X_test.shape[0]}")
    return X_train, X_test, y_train, y_test

def create_dataloaders(X_train, y_train, X_test, y_test):
    """
    创建数据加载器
    """
    config = load_config('config/config.yaml')
    batch_size = config['pytorch']['batch_size']
    
    # 创建数据集
    train_dataset = CustomDataset(X_train, y_train)
    test_dataset = CustomDataset(X_test, y_test)
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

def train_model(train_loader, input_dim):
    """
    训练神经网络模型
    """
    config = load_config('config/config.yaml')
    pytorch_config = config['pytorch']
    
    # 创建模型
    model = NeuralNetwork(input_dim).to(device)
    print(model)
    
    # 定义损失函数和优化器
    criterion = nn.BCELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=pytorch_config['learning_rate'],
        weight_decay=pytorch_config['weight_decay']
    )
    
    # 训练模型
    num_epochs = pytorch_config['epochs']
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            # 前向传播
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
        
        # 计算平均损失
        train_loss = train_loss / len(train_loader.dataset)
        train_losses.append(train_loss)
        
        if (epoch+1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {train_loss:.4f}")
    
    return model, train_losses

def evaluate_model(model, test_loader, X_test, y_test):
    """
    评估模型性能
    """
    model.eval()
    y_pred = []
    y_pred_proba = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            
            # 概率值
            y_pred_proba_batch = outputs.cpu().numpy()
            y_pred_batch = (y_pred_proba_batch >= 0.5).astype(int)
            
            y_pred_proba.extend(y_pred_proba_batch.flatten())
            y_pred.extend(y_pred_batch.flatten())
    
    # 计算评估指标
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    # 打印评估结果
    print("\n模型评估结果：")
    print(f"准确率：{accuracy:.4f}")
    print(f"精确率：{precision:.4f}")
    print(f"召回率：{recall:.4f}")
    print(f"F1分数：{f1:.4f}")
    print(f"ROC-AUC：{roc_auc:.4f}")
    
    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    print("\n混淆矩阵：")
    print(cm)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }

def main():
    """
    主函数
    """
    # 加载数据
    X_processed, X_selected, y = load_featured_data()
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = split_train_test(X_selected, y)
    
    # 创建数据加载器
    train_loader, test_loader = create_dataloaders(X_train, y_train, X_test, y_test)
    
    # 训练模型
    print("\n开始训练PyTorch模型...")
    input_dim = X_train.shape[1]
    model, train_losses = train_model(train_loader, input_dim)
    
    # 评估模型
    evaluate_model(model, test_loader, X_test, y_test)
    
    # 保存模型
    model_path = 'models/pytorch_model.pt'
    torch.save(model.state_dict(), model_path)
    print(f"\n模型已保存到：{model_path}")
    
    # 保存模型类
    save_object(model, 'models/pytorch_model.joblib')

if __name__ == "__main__":
    main()
