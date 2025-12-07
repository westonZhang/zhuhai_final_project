#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API模型定义
"""

from pydantic import BaseModel, Field

class PredictionRequest(BaseModel):
    """
    预测请求模型
    """
    customer_id: str = Field(..., description="客户ID")
    account_balance: float = Field(..., description="账户余额")
    income: float = Field(..., description="收入")
    credit_score: float = Field(..., description="信用评分")
    age: int = Field(..., description="年龄")
    transaction_count: int = Field(..., description="交易次数")
    transaction_amount: float = Field(..., description="交易金额")
    tenure: int = Field(..., description="在网时长")
    has_loan: int = Field(..., ge=0, le=1, description="是否有贷款，0表示没有，1表示有")
    has_credit_card: int = Field(..., ge=0, le=1, description="是否有信用卡，0表示没有，1表示有")
    gender: int = Field(..., ge=0, le=1, description="性别，0表示女性，1表示男性")
    education: int = Field(..., ge=0, le=3, description="教育程度，0:初中及以下,1:高中,2:本科,3:研究生及以上")
    marital_status: int = Field(..., ge=0, le=2, description="婚姻状况，0:未婚,1:已婚,2:离婚")

class PredictionResponse(BaseModel):
    """
    预测响应模型
    """
    customer_id: str = Field(..., description="客户ID")
    lgb_prediction: int = Field(..., ge=0, le=1, description="LightGBM模型预测结果，0表示不流失，1表示流失")
    lgb_probability: float = Field(..., ge=0, le=1, description="LightGBM模型预测概率")
    pytorch_prediction: int = Field(..., ge=0, le=1, description="PyTorch模型预测结果，0表示不流失，1表示流失")
    pytorch_probability: float = Field(..., ge=0, le=1, description="PyTorch模型预测概率")
