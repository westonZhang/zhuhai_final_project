#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据预处理脚本
负责从SQL数据库获取数据并进行初步处理
"""

import pandas as pd
import sqlite3
from sqlalchemy import create_engine
import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.common import load_config

def create_sample_database():
    """
    创建示例数据库和表
    """
    # 连接到SQLite数据库（如果不存在则创建）
    conn = sqlite3.connect('data/sample.db')
    cursor = conn.cursor()
    
    # 创建客户表
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS customer_data (
        customer_id INTEGER PRIMARY KEY,
        age INTEGER,
        gender TEXT,
        occupation TEXT,
        education TEXT,
        income INTEGER,
        credit_score INTEGER,
        account_balance INTEGER,
        transaction_count INTEGER,
        transaction_amount INTEGER,
        tenure INTEGER,
        has_loan INTEGER,
        has_credit_card INTEGER,
        churn INTEGER
    )
    ''')
    
    # 生成更多示例数据
    import random
    
    # 定义可能的值
    genders = ['Male', 'Female']
    occupations = ['Engineer', 'Doctor', 'Teacher', 'Manager', 'Artist', 'Nurse', 'Lawyer', 'Accountant', 'Student', 'Retired']
    educations = ['High School', 'Bachelor', 'Master', 'PhD', 'MBA']
    
    sample_data = []
    for i in range(1, 101):  # 生成100条示例数据
        age = random.randint(18, 70)
        gender = random.choice(genders)
        occupation = random.choice(occupations)
        education = random.choice(educations)
        
        # 根据教育程度和职业生成收入
        if education == 'PhD' or education == 'MBA' or occupation == 'Doctor' or occupation == 'Lawyer':
            income = random.randint(80000, 200000)
        elif education == 'Master' or occupation == 'Manager' or occupation == 'Engineer':
            income = random.randint(50000, 120000)
        elif education == 'Bachelor' or occupation == 'Accountant' or occupation == 'Nurse':
            income = random.randint(30000, 80000)
        else:
            income = random.randint(20000, 50000)
        
        # 信用评分与收入相关
        credit_score = random.randint(550, 850)
        if income > 100000:
            credit_score = random.randint(700, 850)
        elif income < 40000:
            credit_score = random.randint(550, 700)
        
        account_balance = random.randint(2000, 50000)
        transaction_count = random.randint(5, 100)
        transaction_amount = random.randint(1000, 100000)
        tenure = random.randint(1, 60)  # 客户在公司的年限（月）
        
        # 根据多个因素决定是否流失
        has_loan = random.randint(0, 1)
        has_credit_card = random.randint(0, 1)
        
        # 构建流失概率
        churn_prob = 0.1  # 基础概率
        
        # 年龄因素（年轻人更可能流失）
        if age < 30:
            churn_prob += 0.2
        elif age > 60:
            churn_prob += 0.15
        
        # 收入因素（低收入更可能流失）
        if income < 40000:
            churn_prob += 0.25
        
        # 信用评分因素（低信用评分更可能流失）
        if credit_score < 650:
            churn_prob += 0.2
        
        # 账户余额因素（低余额更可能流失）
        if account_balance < 5000:
            churn_prob += 0.15
        
        # 交易次数因素（交易少更可能流失）
        if transaction_count < 20:
            churn_prob += 0.2
        
        # 年限因素（新客户更可能流失）
        if tenure < 12:
            churn_prob += 0.3
        
        # 贷款因素（有贷款更可能流失）
        if has_loan:
            churn_prob += 0.15
        
        # 最终决定是否流失
        churn = 1 if random.random() < churn_prob else 0
        
        sample_data.append((i, age, gender, occupation, education, income, credit_score, 
                            account_balance, transaction_count, transaction_amount, 
                            tenure, has_loan, has_credit_card, churn))
    
    cursor.executemany('''
    INSERT OR REPLACE INTO customer_data VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', sample_data)
    
    conn.commit()
    conn.close()
    print("示例数据库创建成功")

def load_data_from_sql():
    """
    从SQL数据库加载数据
    """
    config = load_config('config/config.yaml')
    db_path = config['data']['database_path']
    table_name = config['data']['table_name']
    
    # 使用SQLAlchemy创建数据库连接
    engine = create_engine(f'sqlite:///{db_path}')
    
    # 执行SQL查询
    query = f"SELECT * FROM {table_name}"
    df = pd.read_sql(query, engine)
    
    print(f"成功加载数据，共{len(df)}行")
    return df

def preprocess_data(df):
    """
    数据预处理
    """
    # 处理缺失值
    df = df.dropna()
    
    # 数据类型转换
    df['age'] = df['age'].astype(int)
    df['income'] = df['income'].astype(int)
    df['churn'] = df['churn'].astype(int)
    
    return df

def main():
    """
    主函数
    """
    # 创建示例数据库
    create_sample_database()
    
    # 从SQL加载数据
    df = load_data_from_sql()
    
    # 数据预处理
    df = preprocess_data(df)
    
    # 保存预处理后的数据
    df.to_csv('data/processed_data.csv', index=False)
    print("数据预处理完成，已保存到data/processed_data.csv")

if __name__ == "__main__":
    main()
