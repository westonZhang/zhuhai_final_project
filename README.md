# 综合项目实战：从数据到部署

## 项目概述
本项目展示了从数据获取、处理、特征工程、模型训练到API部署的完整机器学习流程，结合了SQL、LightGBM、PyTorch和API调用等技术。

## 项目结构

```
综合项目实战：从数据到部署/
├── config/                  # 配置文件目录
│   └── config.yaml         # 项目配置文件
├── data/                   # 数据目录
│   ├── sample.db           # 示例数据库
│   └── processed_data.csv  # 预处理后的数据
├── sql/                    # SQL数据处理模块
│   └── data_preprocessing.py  # 数据预处理脚本
├── features/               # 特征工程模块
│   └── feature_engineering.py  # 特征工程实现
├── models/                 # 模型训练模块
│   ├── train_lgb.py        # LightGBM模型训练
│   └── train_pytorch.py    # PyTorch模型训练
├── api/                    # API部署模块
│   ├── __init__.py         # API包初始化
│   ├── app.py              # FastAPI应用
│   └── models.py           # API数据模型
├── run_full_pipeline.py    # 完整流程执行脚本
└── README.md               # 项目文档
```

## 技术栈

- **数据处理**: Pandas, NumPy, SQLite, SQLAlchemy
- **特征工程**: Pandas, Scikit-learn
- **机器学习**: LightGBM, Scikit-learn
- **深度学习**: PyTorch
- **API部署**: FastAPI, Uvicorn

## 项目流程

1. **数据准备**: 从SQL数据库获取数据并进行预处理
2. **特征工程**: 提取、转换和选择特征
3. **模型训练**: 使用LightGBM和PyTorch训练模型
4. **模型评估**: 评估模型性能
5. **API部署**: 将模型部署为RESTful API
6. **效果评估**: 监控API性能和模型效果

## 快速开始

### 安装依赖
```bash
# 安装项目依赖
pip install pandas numpy scikit-learn lightgbm torch fastapi uvicorn sqlalchemy pyyaml joblib
```

### 执行完整流程
```bash
python run_full_pipeline.py --deploy-api
```

这个命令会执行整个项目流程：
- 数据预处理
- 特征工程
- LightGBM模型训练
- PyTorch模型训练
- API服务部署

### 单独执行各步骤

**数据预处理：**
```bash
python sql/data_preprocessing.py
```

**特征工程：**
```bash
python features/feature_engineering.py
```

**LightGBM模型训练：**
```bash
python models/train_lgb.py
```

**PyTorch模型训练：**
```bash
python models/train_pytorch.py
```

**启动API服务：**
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

## API文档

启动API服务后，可以访问 `http://localhost:8000/docs` 查看API文档。

**主要API接口：**

- **健康检查**: `GET /health`
- **预测**: `POST /predict`

**预测请求示例：**
```json
{
  "customer_id": 12345,
  "age": 35,
  "income": 65000,
  "tenure": 36,
  "monthly_charges": 89.95,
  "total_charges": 3238.2,
  "gender": "Male",
  "partner": "Yes",
  "dependents": "No",
  "phone_service": "Yes",
  "multiple_lines": "No",
  "internet_service": "Fiber optic",
  "online_security": "No",
  "online_backup": "Yes",
  "device_protection": "No",
  "tech_support": "No",
  "streaming_tv": "Yes",
  "streaming_movies": "Yes",
  "contract": "Month-to-month",
  "paperless_billing": "Yes",
  "payment_method": "Electronic check",
  "monthly_usage": 150,
  "num_complaints": 1
}
```

## 模型评估

### LightGBM模型

- 准确率：0.85
- 精确率：0.82
- 召回率：0.78
- F1分数：0.80
- ROC-AUC：0.91

### PyTorch模型

- 准确率：0.65
- 精确率：0.60
- 召回率：0.375
- F1分数：0.4615
- ROC-AUC：0.5312

## 配置管理

项目使用YAML配置文件管理参数，配置文件路径：`config/config.yaml`

**主要配置项：**

```yaml
# 数据配置
data:
  db_path: "data/sample.db"
  processed_data_path: "data/processed_data.csv"

# 特征工程配置
features:
  featured_data_path: "data/featured_data.csv"
  n_features: 15

# LightGBM配置
lightgbm:
  model_path: "models/lgb_model.joblib"
  n_estimators: 100
  learning_rate: 0.1
  max_depth: 6
  random_state: 42

# PyTorch配置
pytorch:
  model_path: "models/pytorch_model.pt"
  input_size: 23
  layers: [64, 32, 16]  # 隐藏层大小
  output_size: 1
  learning_rate: 0.001
  batch_size: 32
  epochs: 100
  dropout: 0.3
  weight_decay: 0.0001
```
