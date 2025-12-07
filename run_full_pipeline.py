#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
项目完整流程执行脚本

这个脚本将执行整个项目流程：
1. 数据预处理和SQL数据处理
2. 特征工程
3. LightGBM模型训练和评估
4. PyTorch模型训练和评估
5. API服务部署（可选）
"""

import os
import sys
import subprocess
import logging
import argparse

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_command(cmd, cwd=None):
    """
    执行命令并返回结果
    """
    logger.info(f"正在执行命令：{cmd}")
    process = subprocess.Popen(
        cmd, 
        shell=True, 
        cwd=cwd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.PIPE,
        text=True
    )
    stdout, stderr = process.communicate()
    
    if stdout:
        logger.info(f"命令输出：\n{stdout}")
    if stderr:
        logger.warning(f"命令错误输出：\n{stderr}")
    
    return process.returncode, stdout, stderr

def main(args):
    """
    主函数
    """
    logger.info("开始执行完整项目流程")
    
    # 1. 数据预处理和SQL数据处理
    logger.info("=== 步骤1：数据预处理和SQL数据处理 ===")
    ret, _, _ = run_command("python sql/data_preprocessing.py")
    if ret != 0:
        logger.error("数据预处理失败，流程终止")
        return 1
    logger.info("数据预处理完成")
    
    # 2. 特征工程
    logger.info("\n=== 步骤2：特征工程 ===")
    ret, _, _ = run_command("python features/feature_engineering.py")
    if ret != 0:
        logger.error("特征工程失败，流程终止")
        return 1
    logger.info("特征工程完成")
    
    # 3. LightGBM模型训练和评估
    logger.info("\n=== 步骤3：LightGBM模型训练和评估 ===")
    ret, _, _ = run_command("python models/train_lgb.py")
    if ret != 0:
        logger.error("LightGBM模型训练失败，流程终止")
        return 1
    logger.info("LightGBM模型训练和评估完成")
    
    # 4. PyTorch模型训练和评估
    logger.info("\n=== 步骤4：PyTorch模型训练和评估 ===")
    ret, _, _ = run_command("python models/train_pytorch.py")
    if ret != 0:
        logger.error("PyTorch模型训练失败，流程终止")
        return 1
    logger.info("PyTorch模型训练和评估完成")
    
    # 5. API服务部署（可选）
    if args.deploy_api:
        logger.info("\n=== 步骤5：API服务部署 ===")
        logger.info("正在启动API服务...")
        logger.info("API服务将在 http://0.0.0.0:8000 上运行")
        logger.info("API文档地址：http://0.0.0.0:8000/docs")
        
        # 启动API服务
        ret, _, _ = run_command(
            "uvicorn api.app:app --host 0.0.0.0 --port 8000",
            blocking=False
        )
        
        logger.info("API服务启动成功")
    
    logger.info("\n=== 完整项目流程执行完成 ===")
    return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="项目完整流程执行脚本")
    parser.add_argument(
        "--deploy-api", 
        action="store_true", 
        help="是否部署API服务"
    )
    
    args = parser.parse_args()
    
    try:
        sys.exit(main(args))
    except KeyboardInterrupt:
        logger.info("流程被用户中断")
        sys.exit(0)
