# 淘宝用户流失预测优化系统

本项目旨在通过系统化的特征工程、先进模型算法、样本不平衡处理和集成学习等优化手段,将淘宝用户流失预测模型性能从ROC-AUC 0.57提升至0.75+。

## 数据说明

原始 `UserBehavior.csv` 来自阿里云天池公开数据集：[User Behavior Data from Taobao for Recommendation](https://tianchi.aliyun.com/dataset/649)。完整文件约 3.4GB、1 亿行，不适合直接提交到 GitHub。仓库内提供 `data/UserBehavior_sample.csv` 作为小样本演示数据；如需运行完整实验，请从天池下载完整 `UserBehavior.csv` 并放在项目根目录，文件已通过 `.gitignore` 排除。

## 项目结构

```
.
├── src/                          # 源代码
│   ├── data/                     # 数据类定义
│   │   ├── __init__.py
│   │   └── data_classes.py       # 核心数据类
│   ├── features/                 # 特征工程模块
│   │   ├── __init__.py
│   │   ├── feature_engineer.py   # 特征工程核心类
│   │   └── feature_selector.py   # 特征选择核心类
│   ├── sampling/                 # 样本平衡模块
│   │   ├── __init__.py
│   │   └── sample_balancer.py    # 样本平衡核心类
│   ├── models/                   # 模型训练模块
│   │   ├── __init__.py
│   │   ├── model_trainer.py      # 模型训练核心类
│   │   ├── hyperparameter_optimizer.py  # 超参数优化
│   │   └── ensemble_learner.py   # 集成学习核心类
│   ├── evaluation/               # 模型评估模块
│   │   ├── __init__.py
│   │   └── model_evaluator.py    # 模型评估核心类
│   └── experiment/               # 实验管理模块
│       ├── __init__.py
│       └── experiment_tracker.py # 实验追踪核心类
├── tests/                        # 测试代码
│   ├── unit/                     # 单元测试
│   ├── property/                 # 属性测试
│   └── conftest.py               # Pytest配置
├── mlflow_config.py              # MLflow配置
├── pytest.ini                    # Pytest配置文件
├── requirements.txt              # 项目依赖
├── data/
│   └── UserBehavior_sample.csv   # 小样本演示数据
├── docs/                         # 需求设计说明和示例图
└── README.md                     # 项目说明

```

## 核心模块

### 1. 数据模块 (src/data/)
- **UserBehavior**: 用户行为数据类
- **UserFeatures**: 用户特征数据类
- **ModelMetadata**: 模型元数据类
- **ExperimentRecord**: 实验记录类

### 2. 特征工程模块 (src/features/)
- **FeatureEngineer**: 特征工程核心类,支持多种特征提取方法
- **FeatureSelector**: 特征选择核心类,支持多种特征选择算法

### 3. 样本平衡模块 (src/sampling/)
- **SampleBalancer**: 样本平衡核心类,支持SMOTE、ADASYN等采样方法

### 4. 模型训练模块 (src/models/)
- **ModelTrainer**: 模型训练核心类,支持XGBoost、LightGBM、CatBoost等
- **HyperparameterOptimizer**: 超参数优化类
- **EnsembleLearner**: 集成学习类

### 5. 评估模块 (src/evaluation/)
- **ModelEvaluator**: 模型评估核心类,支持多种评估指标和可视化

### 6. 实验管理模块 (src/experiment/)
- **ExperimentTracker**: 实验追踪核心类,集成MLflow

## 安装

```bash
# 安装依赖
pip install -r requirements.txt
```

## 演示

```bash
# 使用样本数据演示加载与缓存
python demo_data_loader.py

# 如果使用完整公开数据，请将 UserBehavior.csv 放到项目根目录
```

## 测试

```bash
# 运行所有测试
pytest tests/ -v

# 运行单元测试
pytest tests/unit/ -v

# 运行属性测试
pytest tests/property/ -v

# 生成覆盖率报告
pytest tests/ --cov=src --cov-report=html
```

## MLflow实验追踪

```bash
# 设置MLflow
python mlflow_config.py

# 启动MLflow UI
mlflow ui
```

## 性能目标

- ROC-AUC >= 0.75 (当前: 0.57)
- KS值 >= 0.35
- Top 10%召回率 >= 0.40
- Top 20%召回率 >= 0.60
- 训练时间 <= 30分钟
- 单样本预测延迟 <= 100毫秒

## 技术栈

- **编程语言**: Python 3.7+
- **核心框架**: scikit-learn, XGBoost, LightGBM, CatBoost
- **深度学习**: PyTorch, TabNet
- **数据处理**: pandas, numpy
- **采样技术**: imbalanced-learn
- **超参数优化**: Optuna, scikit-optimize
- **实验追踪**: MLflow
- **测试框架**: pytest, hypothesis
- **可视化**: matplotlib, seaborn, shap

## 开发指南

### 代码规范
- 遵循PEP 8代码风格
- 使用类型注解
- 编写文档字符串
- 保持函数简洁

### 测试规范
- 单元测试覆盖核心功能
- 属性测试验证通用性质
- 每个测试引用需求条款

## 许可证

MIT License
