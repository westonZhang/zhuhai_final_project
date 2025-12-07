#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用工具函数
"""

import yaml
import os
from dotenv import load_dotenv

def load_config(config_path):
    """
    加载YAML配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def load_env(env_path=None):
    """
    加载环境变量
    
    Args:
        env_path: 环境变量文件路径，默认为当前目录下的.env文件
        
    Returns:
        环境变量字典
    """
    if env_path:
        load_dotenv(env_path)
    else:
        load_dotenv()
    
    # 返回环境变量字典
    return dict(os.environ)

def get_project_root():
    """
    获取项目根目录路径
    
    Returns:
        项目根目录路径
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def save_object(obj, file_path):
    """
    保存对象到文件
    
    Args:
        obj: 要保存的对象
        file_path: 文件路径
    """
    import joblib
    with open(file_path, 'wb') as f:
        joblib.dump(obj, f)

def load_object(file_path):
    """
    从文件加载对象
    
    Args:
        file_path: 文件路径
        
    Returns:
        加载的对象
    """
    import joblib
    with open(file_path, 'rb') as f:
        return joblib.load(f)
