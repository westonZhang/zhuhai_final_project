#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LightGBM模型训练和评估脚本
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.common import load_config, save_object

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

def train_lgb_model(X_train, y_train, X_test, y_test):
    """
    训练LightGBM模型
    """
    config = load_config('config/config.yaml')
    lgb_config = config['lgb']
    
    # 创建LightGBM数据集
    train_data = lgb.Dataset(X_train, label=y_train)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
    
    # 模型参数
    params = lgb_config['params']
    
    # 训练模型
    model = lgb.train(
        params,
        train_data,
        num_boost_round=lgb_config['num_boost_round'],
        valid_sets=[test_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=lgb_config['early_stopping_rounds']),
            lgb.log_evaluation(100)
        ]
    )
    
    return model

def tune_hyperparameters(X_train, y_train):
    """
    超参数调优
    """
    print("开始超参数调优...")
    
    # 定义参数网格
    param_grid = {
        'num_leaves': [31, 63, 127],
        'learning_rate': [0.01, 0.05, 0.1],
        'feature_fraction': [0.8, 0.9, 1.0],
        'bagging_fraction': [0.8, 0.9, 1.0],
        'bagging_freq': [5, 10, 15]
    }
    
    # 创建LightGBM分类器
    lgb_clf = lgb.LGBMClassifier(
        objective='binary',
        metric='binary_logloss',
        random_state=42
    )
    
    # 网格搜索
    grid_search = GridSearchCV(
        estimator=lgb_clf,
        param_grid=param_grid,
        scoring='roc_auc',
        cv=3,
        verbose=2,
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"最佳参数：{grid_search.best_params_}")
    print(f"最佳交叉验证分数：{grid_search.best_score_}")
    
    return grid_search.best_estimator_

def evaluate_model(model, X_test, y_test):
    """
    评估模型性能
    """
    # 预测概率
    y_pred_proba = model.predict(X_test, num_iteration=model.best_iteration if hasattr(model, 'best_iteration') else None)
    
    # 预测类别
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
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
    
    # 可视化混淆矩阵
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('预测类别')
    plt.ylabel('真实类别')
    plt.title('混淆矩阵')
    plt.savefig('models/confusion_matrix_lgb.png')
    plt.close()
    
    # 特征重要性
    if hasattr(model, 'feature_importances_'):
        feature_importances = model.feature_importances_
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(feature_importances)), feature_importances)
        plt.xlabel('特征索引')
        plt.ylabel('特征重要性')
        plt.title('LightGBM特征重要性')
        plt.savefig('models/feature_importance_lgb.png')
        plt.close()
    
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
    
    # 训练模型
    print("\n开始训练LightGBM模型...")
    model = train_lgb_model(X_train, y_train, X_test, y_test)
    
    # 超参数调优（可选）
    # print("\n开始超参数调优...")
    # best_model = tune_hyperparameters(X_train, y_train)
    
    # 评估模型
    evaluate_model(model, X_test, y_test)
    
    # 保存模型
    model_path = 'models/lgb_model.joblib'
    save_object(model, model_path)
    print(f"\n模型已保存到：{model_path}")

if __name__ == "__main__":
    main()
