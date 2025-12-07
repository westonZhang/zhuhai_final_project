#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API部署服务
"""

import os
import sys
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import logging

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.common import load_config, load_object
from api.models import PredictionRequest, PredictionResponse
from models.train_pytorch import NeuralNetwork

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 加载配置
config = load_config('config/config.yaml')

# 检查是否有可用的GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备：{device}")

# 创建FastAPI应用
app = FastAPI(
    title="客户流失预测API",
    description="使用LightGBM和PyTorch模型预测客户流失",
    version="1.0.0"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该设置具体的域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 模型缓存
global_models = {
    'lgb': None,
    'pytorch': None
}

# 加载特征工程组件
global_preprocessor = None
global_selector = None
def load_models():
    """
    加载训练好的模型
    """
    global global_models, global_preprocessor, global_selector
    
    try:
        # 加载LightGBM模型
        logger.info("正在加载LightGBM模型...")
        global_models['lgb'] = load_object('models/lgb_model.joblib')
        logger.info("LightGBM模型加载成功")
        
        # 加载PyTorch模型
        logger.info("正在加载PyTorch模型...")
        # 创建模型实例
        pytorch_model = NeuralNetwork(15).to(device)
        # 加载模型权重
        pytorch_model.load_state_dict(torch.load('models/pytorch_model.pt', map_location=device))
        pytorch_model.eval()
        global_models['pytorch'] = pytorch_model
        logger.info("PyTorch模型加载成功")
        
        # 加载特征工程组件
        logger.info("正在加载特征工程组件...")
        global_preprocessor = load_object('models/preprocessor.joblib')
        global_selector = load_object('models/selector.joblib')
        logger.info("特征工程组件加载成功")
        
        return True
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        return False

# 启动时加载模型
@app.on_event("startup")
def startup_event():
    """
    启动事件
    """
    logger.info("正在启动API服务...")
    if not load_models():
        logger.error("模型加载失败，API服务启动失败")
        sys.exit(1)
    logger.info("API服务启动成功")

@app.get("/health")
def health_check():
    """
    健康检查接口
    """
    return {
        "status": "healthy",
        "service": "customer-churn-prediction-api",
        "models": {
            "lightgbm": global_models['lgb'] is not None,
            "pytorch": global_models['pytorch'] is not None
        }
    }

def preprocess_input(data):
    """
    预处理输入数据
    """
    try:
        # 转换为特征数组
        feature_array = np.array([
            data.account_balance,
            data.income,
            data.credit_score,
            data.age,
            data.transaction_count,
            data.transaction_amount,
            data.tenure,
            data.has_loan,
            data.has_credit_card,
            data.gender,
            data.education,
            data.marital_status
        ]).reshape(1, -1)
        
        # 应用特征预处理
        feature_processed = global_preprocessor.transform(feature_array)
        
        # 应用特征选择
        feature_selected = global_selector.transform(feature_processed)
        
        return feature_selected
    except Exception as e:
        logger.error(f"输入数据预处理失败: {e}")
        raise HTTPException(status_code=400, detail="输入数据预处理失败")

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    预测接口
    """
    try:
        # 预处理输入数据
        features = preprocess_input(request)
        
        # LightGBM预测
        if global_models['lgb']:
            lgb_pred_proba = global_models['lgb'].predict(features)[0]
            lgb_pred = 1 if lgb_pred_proba >= 0.5 else 0
        else:
            lgb_pred_proba = 0.0
            lgb_pred = 0
        
        # PyTorch预测
        if global_models['pytorch']:
            with torch.no_grad():
                features_tensor = torch.tensor(features, dtype=torch.float32).to(device)
                pytorch_pred_proba = global_models['pytorch'](features_tensor).cpu().numpy()[0][0]
                pytorch_pred = 1 if pytorch_pred_proba >= 0.5 else 0
        else:
            pytorch_pred_proba = 0.0
            pytorch_pred = 0
        
        # 返回预测结果
        return PredictionResponse(
            customer_id=request.customer_id,
            lgb_prediction=lgb_pred,
            lgb_probability=float(lgb_pred_proba),
            pytorch_prediction=pytorch_pred,
            pytorch_probability=float(pytorch_pred_proba)
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"预测失败: {e}")
        raise HTTPException(status_code=500, detail="预测过程中发生错误")

@app.get("/")
def root():
    """
    根路径
    """
    return {
        "message": "客户流失预测API",
        "version": "1.0.0",
        "endpoints": {
            "/health": "健康检查",
            "/predict": "预测接口",
            "/docs": "API文档"
        }
    }

if __name__ == "__main__":
    import uvicorn
    
    # 从配置文件获取API配置
    api_config = config['api']
    host = api_config['host']
    port = api_config['port']
    
    logger.info(f"正在启动API服务，监听地址：{host}:{port}")
    uvicorn.run("app:app", host=host, port=port, reload=True)
