#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
特征工程脚本
负责特征提取、转换和选择
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.common import load_config, save_object

def load_processed_data():
    """
    加载预处理后的数据
    """
    data_path = 'data/processed_data.csv'
    df = pd.read_csv(data_path)
    print(f"成功加载预处理后的数据，共{len(df)}行")
    return df

def create_feature_engineering_pipeline():
    """
    创建特征工程流水线
    """
    config = load_config('config/config.yaml')
    
    numerical_features = config['features']['numerical_features']
    categorical_features = config['features']['categorical_features']
    binary_features = config['features']['binary_features']
    
    # 数值特征处理流水线：标准化
    numerical_pipeline = Pipeline([
        ('scaler', StandardScaler())
    ])
    
    # 分类特征处理流水线：独热编码
    categorical_pipeline = Pipeline([
        ('onehot', OneHotEncoder(drop='first', sparse_output=False))
    ])
    
    # 组合所有特征处理流水线
    preprocessor = ColumnTransformer([
        ('num', numerical_pipeline, numerical_features),
        ('cat', categorical_pipeline, categorical_features),
        ('bin', 'passthrough', binary_features)  # 二进制特征直接通过
    ])
    
    return preprocessor

def generate_new_features(df):
    """
    生成新特征
    """
    # 收入与年龄的比值
    df['income_age_ratio'] = df['income'] / (df['age'] + 1)  # +1避免除零
    
    # 交易金额与交易次数的比值（平均交易金额）
    df['avg_transaction_amount'] = df['transaction_amount'] / (df['transaction_count'] + 1)  # +1避免除零
    
    # 信用评分与收入的比值
    df['credit_income_ratio'] = df['credit_score'] / (df['income'] / 1000)  # 收入除以1000以缩放
    
    # 账户余额与收入的比值
    df['balance_income_ratio'] = df['account_balance'] / df['income']
    
    # 客户活跃度得分（基于交易次数和交易金额）
    df['activity_score'] = df['transaction_count'] * 0.5 + df['transaction_amount'] / 1000 * 0.5
    
    # 客户价值得分（基于收入、账户余额和活跃度）
    df['value_score'] = df['income'] / 1000 * 0.4 + df['account_balance'] / 1000 * 0.3 + df['activity_score'] * 0.3
    
    return df

def feature_selection(X, y, k=10):
    """
    特征选择
    
    Args:
        X: 特征矩阵
        y: 目标变量
        k: 选择的特征数量
        
    Returns:
        选择后的特征矩阵
        特征选择器
    """
    selector = SelectKBest(score_func=f_classif, k=k)
    X_selected = selector.fit_transform(X, y)
    
    # 打印特征得分
    feature_scores = pd.DataFrame({
        'feature': range(X.shape[1]),
        'score': selector.scores_
    })
    feature_scores = feature_scores.sort_values('score', ascending=False)
    print("特征得分排序：")
    print(feature_scores)
    
    return X_selected, selector

def main():
    """
    主函数
    """
    # 加载数据
    df = load_processed_data()
    
    # 生成新特征
    df = generate_new_features(df)
    
    # 分离特征和目标变量
    config = load_config('config/config.yaml')
    target_variable = config['features']['target_variable']
    
    # 更新数值特征列表，添加新生成的特征
    numerical_features = config['features']['numerical_features'] + [
        'income_age_ratio', 'avg_transaction_amount', 'credit_income_ratio',
        'balance_income_ratio', 'activity_score', 'value_score'
    ]
    
    # 更新配置中的数值特征
    config['features']['numerical_features'] = numerical_features
    
    # 准备特征和目标变量
    X = df.drop(columns=[target_variable, 'customer_id'])
    y = df[target_variable]
    
    # 创建特征工程流水线
    preprocessor = create_feature_engineering_pipeline()
    
    # 拟合并转换特征
    X_processed = preprocessor.fit_transform(X)
    
    print(f"特征工程完成，处理后的特征维度：{X_processed.shape}")
    
    # 特征选择
    X_selected, selector = feature_selection(X_processed, y, k=15)
    
    print(f"特征选择完成，选择后的特征维度：{X_selected.shape}")
    
    # 保存处理后的特征数据
    np.save('data/X_processed.npy', X_processed)
    np.save('data/X_selected.npy', X_selected)
    np.save('data/y.npy', y.values)
    
    # 保存特征工程流水线和特征选择器
    save_object(preprocessor, 'models/preprocessor.joblib')
    save_object(selector, 'models/selector.joblib')
    
    print("特征工程结果已保存")

if __name__ == "__main__":
    main()
