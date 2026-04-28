# 淘宝用户流失预测优化方案设计文档

## 概述

本设计文档针对淘宝用户流失预测系统的性能优化,提供完整的技术架构和实现方案。当前系统的ROC-AUC仅为0.57,通过系统化的特征工程、先进模型算法、样本不平衡处理和集成学习等优化手段,目标是将模型性能提升至ROC-AUC >= 0.75。

### 设计目标

1. **性能提升**: 将ROC-AUC从0.57提升至0.75+,提升幅度超过30%
2. **工程化**: 建立模块化、可扩展的机器学习pipeline
3. **可维护性**: 提供清晰的代码结构和完整的实验追踪机制
4. **可解释性**: 通过特征重要性和SHAP值提供模型决策依据
5. **生产就绪**: 满足实时预测和批量预测的性能要求

### 技术栈

- **编程语言**: Python 3.7+
- **核心框架**: scikit-learn, XGBoost, LightGBM, CatBoost
- **深度学习**: PyTorch, TabNet
- **数据处理**: pandas, numpy
- **采样技术**: imbalanced-learn
- **超参数优化**: Optuna, scikit-optimize
- **实验追踪**: MLflow
- **可视化**: matplotlib, seaborn, shap

## 架构

### 系统架构图

```mermaid
graph TB
    A[原始数据] --> B[数据预处理模块]
    B --> C[特征工程模块]
    C --> D[特征选择模块]
    D --> E[样本平衡模块]
    E --> F[模型训练模块]
    F --> G[超参数优化模块]
    G --> H[集成学习模块]
    H --> I[模型评估模块]
    I --> J[实验管理模块]
    J --> K[模型部署]
    
    F --> F1[XGBoost]
    F --> F2[LightGBM]
    F --> F3[CatBoost]
    F --> F4[深度神经网络]
    F --> F5[TabNet]
    
    E --> E1[SMOTE]
    E --> E2[ADASYN]
    E --> E3[Borderline-SMOTE]
    E --> E4[类别权重]
    
    H --> H1[Stacking]
    H --> H2[Blending]
    H --> H3[加权平均]
```

### 数据流程

```mermaid
sequenceDiagram
    participant Raw as 原始数据
    participant FE as 特征工程
    participant FS as 特征选择
    participant SB as 样本平衡
    participant MT as 模型训练
    participant EN as 集成学习
    participant EV as 模型评估
    
    Raw->>FE: 用户行为数据
    FE->>FE: 构建73个基础特征
    FE->>FE: 构建高级特征(序列/趋势/RFM)
    FE->>FS: 完整特征集
    FS->>FS: 互信息/RFE/L1正则化
    FS->>SB: 选择后的特征
    SB->>SB: SMOTE/ADASYN采样
    SB->>MT: 平衡后的训练集
    MT->>MT: 训练多个基础模型
    MT->>EN: 基础模型预测
    EN->>EN: Stacking/Blending
    EN->>EV: 集成模型预测
    EV->>EV: 计算AUC/KS/召回率
```

### 模块职责

#### 1. 数据预处理模块
- 数据加载和缓存
- 缺失值处理
- 异常值检测和处理
- 数据类型转换
- 观察期和表现期数据分割

#### 2. 特征工程模块
- 基础统计特征计算
- 行为序列特征提取
- 趋势特征构建
- RFM模型特征
- 用户-商品交互特征
- 时间衰减权重特征
- 生命周期特征
- 类目偏好多样性特征
- 行为转化漏斗特征
- 活跃度波动特征

#### 3. 特征选择模块
- 互信息评估
- 递归特征消除(RFE)
- L1正则化特征选择
- 相关性分析
- PCA降维
- 特征重要性可视化

#### 4. 样本平衡模块
- SMOTE过采样
- ADASYN自适应采样
- Borderline-SMOTE
- 聚类欠采样
- Tomek Links清洗
- 类别权重调整
- 代价敏感学习

#### 5. 模型训练模块
- XGBoost训练
- LightGBM训练
- CatBoost训练
- 深度神经网络训练
- TabNet训练
- Wide & Deep训练
- 早停机制
- 增量学习支持

#### 6. 超参数优化模块
- 网格搜索
- 随机搜索
- 贝叶斯优化
- 遗传算法优化
- 并行搜索
- 参数重要性分析

#### 7. 集成学习模块
- Stacking集成
- Blending集成
- 加权平均
- 投票机制
- 动态权重分配
- 模型多样性度量

#### 8. 模型评估模块
- 分层K折交叉验证
- 时间序列交叉验证
- 多指标计算(AUC/Precision/Recall/F1/KS)
- 混淆矩阵生成
- ROC曲线和PR曲线绘制
- 业务指标计算
- PSI稳定性测试
- SHAP可解释性分析

#### 9. 实验管理模块
- 实验配置记录
- 模型文件保存
- 性能指标追踪
- 实验对比可视化
- 版本控制
- 最佳模型选择

## 组件和接口

### 核心类设计

#### FeatureEngineer类

```python
class FeatureEngineer:
    """特征工程核心类"""
    
    def __init__(self, observation_start: str, observation_end: str):
        """
        初始化特征工程器
        
        Args:
            observation_start: 观察期开始日期
            observation_end: 观察期结束日期
        """
        pass
    
    def extract_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取基础统计特征"""
        pass
    
    def extract_sequence_features(self, df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
        """提取行为序列特征"""
        pass
    
    def extract_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取趋势特征(一阶和二阶导数)"""
        pass
    
    def extract_rfm_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取RFM模型特征"""
        pass
    
    def extract_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取用户-商品交互特征"""
        pass
    
    def extract_time_decay_features(self, df: pd.DataFrame, decay_rate: float = 0.9) -> pd.DataFrame:
        """提取时间衰减权重特征"""
        pass
    
    def extract_lifecycle_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取用户生命周期特征"""
        pass
    
    def extract_diversity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取类目偏好多样性特征"""
        pass
    
    def extract_funnel_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取行为转化漏斗特征"""
        pass
    
    def extract_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取活跃度波动特征"""
        pass
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """执行完整的特征工程流程"""
        pass
```

#### FeatureSelector类

```python
class FeatureSelector:
    """特征选择核心类"""
    
    def __init__(self, method: str = 'mutual_info', n_features: int = None):
        """
        初始化特征选择器
        
        Args:
            method: 特征选择方法 ('mutual_info', 'rfe', 'l1', 'correlation', 'pca')
            n_features: 要选择的特征数量
        """
        pass
    
    def select_by_mutual_info(self, X: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
        """基于互信息选择特征"""
        pass
    
    def select_by_rfe(self, X: np.ndarray, y: np.ndarray, n_features: int) -> np.ndarray:
        """递归特征消除"""
        pass
    
    def select_by_l1(self, X: np.ndarray, y: np.ndarray, threshold: float) -> np.ndarray:
        """基于L1正则化选择特征"""
        pass
    
    def remove_correlated_features(self, X: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
        """移除高度相关的特征"""
        pass
    
    def apply_pca(self, X: np.ndarray, variance_ratio: float = 0.85) -> np.ndarray:
        """应用PCA降维"""
        pass
    
    def get_feature_importance(self) -> pd.DataFrame:
        """获取特征重要性"""
        pass
    
    def visualize_importance(self, top_n: int = 20) -> None:
        """可视化特征重要性"""
        pass
```

#### SampleBalancer类

```python
class SampleBalancer:
    """样本平衡核心类"""
    
    def __init__(self, method: str = 'smote', sampling_strategy: float = 0.5):
        """
        初始化样本平衡器
        
        Args:
            method: 采样方法 ('smote', 'adasyn', 'borderline_smote', 'cluster_undersample')
            sampling_strategy: 采样策略比例
        """
        pass
    
    def apply_smote(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """应用SMOTE过采样"""
        pass
    
    def apply_adasyn(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """应用ADASYN自适应采样"""
        pass
    
    def apply_borderline_smote(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """应用Borderline-SMOTE"""
        pass
    
    def apply_cluster_undersample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """应用聚类欠采样"""
        pass
    
    def apply_tomek_links(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """应用Tomek Links清洗"""
        pass
    
    def get_class_weights(self, y: np.ndarray) -> dict:
        """计算类别权重"""
        pass
    
    def fit_resample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """执行采样"""
        pass
```

#### ModelTrainer类

```python
class ModelTrainer:
    """模型训练核心类"""
    
    def __init__(self, model_type: str, params: dict = None):
        """
        初始化模型训练器
        
        Args:
            model_type: 模型类型 ('xgboost', 'lightgbm', 'catboost', 'dnn', 'tabnet')
            params: 模型参数
        """
        pass
    
    def train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray, 
                      X_val: np.ndarray, y_val: np.ndarray) -> Any:
        """训练XGBoost模型"""
        pass
    
    def train_lightgbm(self, X_train: np.ndarray, y_train: np.ndarray,
                       X_val: np.ndarray, y_val: np.ndarray) -> Any:
        """训练LightGBM模型"""
        pass
    
    def train_catboost(self, X_train: np.ndarray, y_train: np.ndarray,
                       X_val: np.ndarray, y_val: np.ndarray) -> Any:
        """训练CatBoost模型"""
        pass
    
    def train_dnn(self, X_train: np.ndarray, y_train: np.ndarray,
                  X_val: np.ndarray, y_val: np.ndarray) -> Any:
        """训练深度神经网络"""
        pass
    
    def train_tabnet(self, X_train: np.ndarray, y_train: np.ndarray,
                     X_val: np.ndarray, y_val: np.ndarray) -> Any:
        """训练TabNet模型"""
        pass
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测"""
        pass
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测概率"""
        pass
    
    def save_model(self, path: str) -> None:
        """保存模型"""
        pass
    
    def load_model(self, path: str) -> None:
        """加载模型"""
        pass
```

#### HyperparameterOptimizer类

```python
class HyperparameterOptimizer:
    """超参数优化核心类"""
    
    def __init__(self, method: str = 'bayesian', n_trials: int = 100):
        """
        初始化超参数优化器
        
        Args:
            method: 优化方法 ('grid', 'random', 'bayesian', 'genetic')
            n_trials: 尝试次数
        """
        pass
    
    def optimize_grid_search(self, model: Any, param_grid: dict, 
                            X: np.ndarray, y: np.ndarray) -> dict:
        """网格搜索优化"""
        pass
    
    def optimize_random_search(self, model: Any, param_distributions: dict,
                              X: np.ndarray, y: np.ndarray) -> dict:
        """随机搜索优化"""
        pass
    
    def optimize_bayesian(self, model: Any, param_space: dict,
                         X: np.ndarray, y: np.ndarray) -> dict:
        """贝叶斯优化"""
        pass
    
    def optimize_genetic(self, model: Any, param_bounds: dict,
                        X: np.ndarray, y: np.ndarray) -> dict:
        """遗传算法优化"""
        pass
    
    def get_best_params(self) -> dict:
        """获取最优参数"""
        pass
    
    def get_optimization_history(self) -> pd.DataFrame:
        """获取优化历史"""
        pass
    
    def visualize_param_importance(self) -> None:
        """可视化参数重要性"""
        pass
```

#### EnsembleLearner类

```python
class EnsembleLearner:
    """集成学习核心类"""
    
    def __init__(self, method: str = 'stacking', base_models: list = None):
        """
        初始化集成学习器
        
        Args:
            method: 集成方法 ('stacking', 'blending', 'weighted_average', 'voting')
            base_models: 基础模型列表
        """
        pass
    
    def fit_stacking(self, X_train: np.ndarray, y_train: np.ndarray,
                    X_val: np.ndarray, y_val: np.ndarray, n_folds: int = 5) -> None:
        """训练Stacking集成模型"""
        pass
    
    def fit_blending(self, X_train: np.ndarray, y_train: np.ndarray,
                    X_val: np.ndarray, y_val: np.ndarray) -> None:
        """训练Blending集成模型"""
        pass
    
    def fit_weighted_average(self, X_val: np.ndarray, y_val: np.ndarray) -> None:
        """训练加权平均集成"""
        pass
    
    def fit_voting(self, X_train: np.ndarray, y_train: np.ndarray,
                  voting: str = 'soft') -> None:
        """训练投票集成"""
        pass
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测概率"""
        pass
    
    def calculate_diversity(self) -> float:
        """计算模型多样性"""
        pass
    
    def get_model_weights(self) -> dict:
        """获取模型权重"""
        pass
```

#### ModelEvaluator类

```python
class ModelEvaluator:
    """模型评估核心类"""
    
    def __init__(self, n_folds: int = 5):
        """
        初始化模型评估器
        
        Args:
            n_folds: 交叉验证折数
        """
        pass
    
    def cross_validate(self, model: Any, X: np.ndarray, y: np.ndarray) -> dict:
        """分层K折交叉验证"""
        pass
    
    def time_series_cv(self, model: Any, X: np.ndarray, y: np.ndarray) -> dict:
        """时间序列交叉验证"""
        pass
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                         y_proba: np.ndarray) -> dict:
        """计算评估指标"""
        pass
    
    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray) -> None:
        """绘制ROC曲线"""
        pass
    
    def plot_pr_curve(self, y_true: np.ndarray, y_proba: np.ndarray) -> None:
        """绘制PR曲线"""
        pass
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """绘制混淆矩阵"""
        pass
    
    def calculate_business_metrics(self, y_true: np.ndarray, y_proba: np.ndarray,
                                   top_percentages: list = [0.1, 0.2]) -> dict:
        """计算业务指标"""
        pass
    
    def calculate_psi(self, expected: np.ndarray, actual: np.ndarray) -> float:
        """计算PSI稳定性指标"""
        pass
    
    def explain_with_shap(self, model: Any, X: np.ndarray) -> None:
        """使用SHAP进行模型解释"""
        pass
    
    def generate_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                       y_proba: np.ndarray) -> dict:
        """生成完整评估报告"""
        pass
```

#### ExperimentTracker类

```python
class ExperimentTracker:
    """实验管理核心类"""
    
    def __init__(self, experiment_name: str, tracking_uri: str = None):
        """
        初始化实验追踪器
        
        Args:
            experiment_name: 实验名称
            tracking_uri: MLflow追踪URI
        """
        pass
    
    def log_params(self, params: dict) -> None:
        """记录参数"""
        pass
    
    def log_metrics(self, metrics: dict) -> None:
        """记录指标"""
        pass
    
    def log_model(self, model: Any, artifact_path: str) -> None:
        """记录模型"""
        pass
    
    def log_artifact(self, file_path: str) -> None:
        """记录文件"""
        pass
    
    def compare_experiments(self, experiment_ids: list) -> pd.DataFrame:
        """比较实验"""
        pass
    
    def get_best_run(self, metric: str = 'auc') -> dict:
        """获取最佳运行"""
        pass
    
    def visualize_comparison(self, metric: str) -> None:
        """可视化实验对比"""
        pass
    
    def export_results(self, format: str = 'csv') -> None:
        """导出结果"""
        pass
```

### 接口规范

#### 数据接口

```python
# 输入数据格式
InputData = {
    'user_id': int,
    'item_id': int,
    'category_id': int,
    'behavior_type': str,  # 'pv', 'buy', 'cart', 'fav'
    'timestamp': datetime
}

# 特征数据格式
FeatureData = {
    'user_id': int,
    'features': np.ndarray,  # shape: (n_features,)
    'label': int  # 0: 未流失, 1: 流失
}

# 预测结果格式
PredictionResult = {
    'user_id': int,
    'churn_probability': float,
    'churn_prediction': int,
    'confidence': float
}
```

#### 配置接口

```python
# 特征工程配置
FeatureConfig = {
    'observation_start': '2017-11-25',
    'observation_end': '2017-11-29',
    'performance_start': '2017-12-01',
    'performance_end': '2017-12-03',
    'sequence_length': 5,
    'decay_rate': 0.9,
    'enable_advanced_features': True
}

# 模型训练配置
TrainingConfig = {
    'model_type': 'xgboost',
    'params': {
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 100
    },
    'early_stopping_rounds': 10,
    'eval_metric': 'auc'
}

# 集成学习配置
EnsembleConfig = {
    'method': 'stacking',
    'base_models': ['xgboost', 'lightgbm', 'catboost'],
    'meta_model': 'logistic_regression',
    'n_folds': 5
}
```

## 数据模型

### 核心数据结构

#### 用户行为数据

```python
@dataclass
class UserBehavior:
    """用户行为数据"""
    user_id: int
    item_id: int
    category_id: int
    behavior_type: str  # 'pv', 'buy', 'cart', 'fav'
    timestamp: datetime
    
    def to_dict(self) -> dict:
        """转换为字典"""
        pass
```

#### 用户特征

```python
@dataclass
class UserFeatures:
    """用户特征数据"""
    user_id: int
    
    # 基础统计特征
    pv_count: int
    buy_count: int
    cart_count: int
    fav_count: int
    
    # 行为序列特征
    last_n_intervals: List[float]
    interval_mean: float
    interval_std: float
    
    # 趋势特征
    behavior_first_derivative: float
    behavior_second_derivative: float
    
    # RFM特征
    recency: float
    frequency: int
    monetary: float
    
    # 交互特征
    repeat_purchase_rate: float
    browse_depth: float
    
    # 时间衰减特征
    weighted_pv: float
    weighted_buy: float
    
    # 生命周期特征
    first_active_days: int
    active_days_ratio: float
    
    # 多样性特征
    category_entropy: float
    category_gini: float
    
    # 漏斗特征
    pv_to_cart_rate: float
    cart_to_buy_rate: float
    pv_to_buy_rate: float
    
    # 波动特征
    activity_volatility: float
    interval_cv: float
    
    # 标签
    label: int  # 0: 未流失, 1: 流失
    
    def to_array(self) -> np.ndarray:
        """转换为numpy数组"""
        pass
    
    def to_dataframe(self) -> pd.DataFrame:
        """转换为DataFrame"""
        pass
```

#### 模型元数据

```python
@dataclass
class ModelMetadata:
    """模型元数据"""
    model_id: str
    model_type: str
    version: str
    created_at: datetime
    
    # 训练信息
    training_samples: int
    training_time: float
    memory_usage: float
    
    # 参数
    hyperparameters: dict
    
    # 性能指标
    train_auc: float
    val_auc: float
    test_auc: float
    train_ks: float
    val_ks: float
    test_ks: float
    
    # 特征信息
    n_features: int
    feature_names: List[str]
    feature_importance: dict
    
    def to_dict(self) -> dict:
        """转换为字典"""
        pass
    
    def save(self, path: str) -> None:
        """保存元数据"""
        pass
    
    @classmethod
    def load(cls, path: str) -> 'ModelMetadata':
        """加载元数据"""
        pass
```

#### 实验记录

```python
@dataclass
class ExperimentRecord:
    """实验记录"""
    experiment_id: str
    experiment_name: str
    run_id: str
    created_at: datetime
    
    # 配置
    feature_config: dict
    sampling_config: dict
    model_config: dict
    ensemble_config: dict
    
    # 结果
    metrics: dict
    artifacts: List[str]
    
    # 状态
    status: str  # 'running', 'completed', 'failed'
    duration: float
    
    def to_dict(self) -> dict:
        """转换为字典"""
        pass
    
    def save(self, path: str) -> None:
        """保存实验记录"""
        pass
    
    @classmethod
    def load(cls, path: str) -> 'ExperimentRecord':
        """加载实验记录"""
        pass
```

### 数据库模式

虽然当前实现主要使用文件存储,但为未来扩展定义数据库模式:

```sql
-- 用户特征表
CREATE TABLE user_features (
    user_id BIGINT PRIMARY KEY,
    feature_vector BLOB,
    label INT,
    created_at TIMESTAMP,
    updated_at TIMESTAMP
);

-- 模型表
CREATE TABLE models (
    model_id VARCHAR(50) PRIMARY KEY,
    model_type VARCHAR(50),
    version VARCHAR(20),
    model_file_path VARCHAR(255),
    metadata JSON,
    created_at TIMESTAMP
);

-- 实验表
CREATE TABLE experiments (
    experiment_id VARCHAR(50) PRIMARY KEY,
    experiment_name VARCHAR(100),
    config JSON,
    metrics JSON,
    status VARCHAR(20),
    created_at TIMESTAMP,
    completed_at TIMESTAMP
);

-- 预测结果表
CREATE TABLE predictions (
    prediction_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    user_id BIGINT,
    model_id VARCHAR(50),
    churn_probability FLOAT,
    churn_prediction INT,
    predicted_at TIMESTAMP,
    FOREIGN KEY (model_id) REFERENCES models(model_id)
);
```

### 数据流转

```mermaid
graph LR
    A[UserBehavior.csv] --> B[Parquet缓存]
    B --> C[UserFeatures]
    C --> D[训练集/验证集/测试集]
    D --> E[采样后数据]
    E --> F[模型训练]
    F --> G[ModelMetadata]
    F --> H[预测结果]
    G --> I[MLflow追踪]
    H --> I
```


## 正确性属性

*属性是一个特征或行为,应该在系统的所有有效执行中保持为真——本质上是关于系统应该做什么的形式化陈述。属性作为人类可读规范和机器可验证正确性保证之间的桥梁。*

### 属性反思

在编写正确性属性之前,我对需求文档中的所有可测试验收标准进行了分析。经过反思,我识别出以下冗余和可合并的属性:

1. **特征计算范围属性**: 需求1.3, 1.5, 1.7的特征值范围检查可以合并为一个通用的"特征值合理性"属性
2. **采样比例属性**: 需求4.1, 4.2, 4.3的采样后类别比例检查可以合并为一个通用的"采样效果"属性
3. **统计量属性**: 需求1.6, 1.8的统计量计算可以合并为一个"统计量正确性"属性
4. **模型实现属性**: 需求3.1-3.6的模型实现可以合并为一个"模型可用性"属性

经过反思和合并,以下是精简后的正确性属性:

### 属性1: 特征工程计算正确性

*对于任意*用户行为数据集,特征工程模块计算的所有特征值应该在数学上合理的范围内(如概率值在[0,1],计数值非负,比率值有界)

**验证需求: 1.3, 1.5, 1.7**

### 属性2: 时间衰减单调性

*对于任意*用户行为序列,时间衰减权重特征应该满足单调性:越近期的行为权重越高

**验证需求: 1.4**

### 属性3: 行为趋势导数正确性

*对于任意*用户行为时间序列,计算的一阶和二阶导数应该正确反映行为频率的变化趋势

**验证需求: 1.2**

### 属性4: 统计量数学性质

*对于任意*用户行为数据,计算的统计量(熵、基尼系数、标准差、变异系数)应该满足其数学定义的性质(如熵非负、基尼系数在[0,1])

**验证需求: 1.6, 1.8**

### 属性5: 互信息非负性

*对于任意*特征和标签,计算的互信息值应该非负

**验证需求: 2.1**

### 属性6: 相关性矩阵对称性

*对于任意*特征集,计算的相关性矩阵应该是对称矩阵且对角线元素为1

**验证需求: 2.4**

### 属性7: PCA方差解释比例

*对于任意*特征集,PCA降维后保留的特征应该能解释至少85%的总方差

**验证需求: 2.5, 2.8**

### 属性8: 采样效果一致性

*对于任意*不平衡数据集,应用SMOTE/ADASYN/Borderline-SMOTE后,少数类样本数量应该增加,且新样本应该在特征空间中合理分布

**验证需求: 4.1, 4.2, 4.3**

### 属性9: 欠采样样本减少

*对于任意*数据集,应用聚类欠采样或Tomek Links后,多数类样本数量应该减少

**验证需求: 4.4, 4.5**

### 属性10: 类别权重反比关系

*对于任意*不平衡数据集,自动计算的类别权重应该与类别样本数量成反比

**验证需求: 4.7**

### 属性11: 早停机制有效性

*对于任意*训练过程,当验证集性能连续N轮不提升时,早停机制应该终止训练

**验证需求: 3.9, 6.5**

### 属性12: 集成权重归一化

*对于任意*加权平均集成,所有基础模型的权重之和应该等于1

**验证需求: 5.3**

### 属性13: 动态权重性能相关性

*对于任意*集成学习场景,验证集性能更好的基础模型应该获得更高的权重

**验证需求: 5.6**

### 属性14: 模型多样性范围

*对于任意*模型集合,计算的多样性度量值应该在[0,1]范围内

**验证需求: 5.7**

### 属性15: 分层K折类别比例一致性

*对于任意*数据集,分层K折交叉验证的每一折应该保持与原始数据集相同的类别比例

**验证需求: 8.1**

### 属性16: 评估指标合理性

*对于任意*预测结果,计算的评估指标(AUC, Precision, Recall, F1, KS)应该在其定义的合理范围内

**验证需求: 8.3**

### 属性17: 业务指标计算正确性

*对于任意*预测概率排序,Top K%用户的召回率计算应该正确反映该比例下捕获的真实流失用户占比

**验证需求: 8.6**

### 属性18: PSI稳定性范围

*对于任意*两个分布,计算的PSI值应该非负,且PSI<0.1表示稳定,0.1-0.25表示轻微变化,>0.25表示显著变化

**验证需求: 8.7**

### 属性19: 半监督置信度过滤

*对于任意*伪标签样本,当其置信度低于设定阈值时,该样本应该被拒绝不参与训练

**验证需求: 7.8**

### 属性20: 增量学习知识保留

*对于任意*已训练模型,增量学习新数据后,模型在旧数据上的性能不应该显著下降(遗忘率<10%)

**验证需求: 3.7**


## 错误处理

### 错误分类

#### 1. 数据错误

**数据缺失错误**
- **场景**: 输入数据文件不存在或路径错误
- **处理**: 抛出`FileNotFoundError`,记录错误日志,提示用户检查文件路径
- **恢复**: 无法自动恢复,需要用户提供正确的数据文件

**数据格式错误**
- **场景**: 数据列缺失、数据类型不匹配
- **处理**: 抛出`ValueError`,记录详细的格式错误信息
- **恢复**: 提供数据格式修复建议,支持自动类型转换

**数据质量错误**
- **场景**: 缺失值比例过高(>50%)、异常值过多
- **处理**: 发出警告,记录数据质量报告
- **恢复**: 提供数据清洗选项,支持自动填充或删除

**标签不平衡错误**
- **场景**: 某一类别样本数量过少(<10个)
- **处理**: 发出警告,建议使用采样技术
- **恢复**: 自动触发样本平衡模块

#### 2. 特征工程错误

**特征计算错误**
- **场景**: 除零错误、数值溢出、无效数学运算
- **处理**: 捕获异常,使用默认值(0或NaN)替代,记录警告
- **恢复**: 继续处理其他特征,在最终报告中标记异常特征

**特征维度错误**
- **场景**: 特征数量与预期不符
- **处理**: 抛出`DimensionError`,记录期望维度和实际维度
- **恢复**: 检查特征工程配置,重新生成特征

**特征选择错误**
- **场景**: 选择的特征数量超过总特征数量
- **处理**: 自动调整为总特征数量,发出警告
- **恢复**: 使用调整后的特征数量继续

#### 3. 模型训练错误

**内存不足错误**
- **场景**: 训练数据或模型参数占用内存超过可用内存
- **处理**: 捕获`MemoryError`,记录内存使用情况
- **恢复**: 建议减少批次大小、使用增量学习或分布式训练

**收敛失败错误**
- **场景**: 模型训练达到最大迭代次数仍未收敛
- **处理**: 发出警告,返回当前最优模型
- **恢复**: 建议调整学习率、增加迭代次数或更换优化器

**过拟合错误**
- **场景**: 训练集性能远高于验证集性能(差距>20%)
- **处理**: 发出警告,记录过拟合指标
- **恢复**: 建议增加正则化、使用早停或增加训练数据

**模型保存错误**
- **场景**: 磁盘空间不足、权限不足
- **处理**: 捕获`IOError`,记录错误原因
- **恢复**: 提示用户清理磁盘空间或更改保存路径

#### 4. 超参数优化错误

**搜索空间错误**
- **场景**: 参数范围定义不合理(如max < min)
- **处理**: 抛出`ValueError`,记录错误的参数定义
- **恢复**: 提供参数范围修正建议

**优化超时错误**
- **场景**: 优化时间超过预设阈值
- **处理**: 终止优化,返回当前最优参数
- **恢复**: 记录已尝试的参数组合,支持断点续传

**无有效结果错误**
- **场景**: 所有参数组合都导致训练失败
- **处理**: 抛出`OptimizationError`,记录所有失败原因
- **恢复**: 建议检查数据质量和模型配置

#### 5. 集成学习错误

**基础模型不足错误**
- **场景**: 可用的基础模型数量少于要求的最小数量
- **处理**: 抛出`ValueError`,记录可用模型数量
- **恢复**: 建议训练更多基础模型或降低最小数量要求

**模型不兼容错误**
- **场景**: 基础模型输出维度不一致
- **处理**: 抛出`DimensionError`,记录不兼容的模型
- **恢复**: 自动过滤不兼容的模型或统一输出维度

**权重计算错误**
- **场景**: 权重优化失败或权重为负
- **处理**: 使用均匀权重替代,发出警告
- **恢复**: 记录权重计算失败原因,建议检查验证集

#### 6. 评估错误

**指标计算错误**
- **场景**: 预测结果全为同一类别、标签缺失
- **处理**: 捕获异常,返回NaN或默认值,记录警告
- **恢复**: 检查模型预测逻辑和数据标签

**交叉验证错误**
- **场景**: 某一折训练失败
- **处理**: 跳过该折,使用其他折的结果
- **恢复**: 记录失败的折数,在最终报告中标注

### 错误处理策略

#### 1. 分层错误处理

```python
try:
    # 核心业务逻辑
    result = train_model(data)
except DataError as e:
    logger.error(f"数据错误: {e}")
    # 尝试数据修复
    data = repair_data(data)
    result = train_model(data)
except ModelError as e:
    logger.error(f"模型错误: {e}")
    # 使用备用模型
    result = train_fallback_model(data)
except Exception as e:
    logger.critical(f"未知错误: {e}")
    # 记录完整堆栈信息
    logger.exception(e)
    raise
```

#### 2. 优雅降级

当某个模块失败时,系统应该能够降级到更简单但可用的方案:

- **特征工程失败**: 使用基础统计特征
- **高级模型失败**: 回退到传统模型(如逻辑回归)
- **集成学习失败**: 使用单个最优模型
- **超参数优化失败**: 使用默认参数

#### 3. 错误日志

所有错误都应该记录到日志文件,包含:
- 时间戳
- 错误类型
- 错误消息
- 堆栈跟踪
- 上下文信息(数据大小、模型参数等)

#### 4. 用户友好的错误消息

错误消息应该:
- 清晰描述问题
- 提供可能的原因
- 给出解决建议
- 包含相关文档链接

示例:
```
错误: 特征维度不匹配
原因: 期望73个特征,实际得到65个特征
建议: 
  1. 检查特征工程配置是否完整
  2. 确认所有特征提取函数都已执行
  3. 查看特征工程日志了解详情
文档: https://docs.example.com/feature-engineering
```


## 测试策略

### 测试方法论

本项目采用**双重测试方法**:单元测试和基于属性的测试(Property-Based Testing, PBT)相结合,确保全面的代码覆盖和正确性验证。

#### 单元测试 vs 属性测试

**单元测试**:
- 验证特定示例和边界情况
- 测试组件间的集成点
- 检查错误条件和异常处理
- 适合具体场景和已知边界情况

**属性测试**:
- 验证跨所有输入的通用属性
- 通过随机化实现全面的输入覆盖
- 发现意外的边界情况
- 适合数学性质和不变量验证

**互补性**: 单元测试捕获具体的bug,属性测试验证通用正确性。两者结合提供全面覆盖。

### 属性测试配置

**测试库选择**: 使用`Hypothesis`库进行Python的属性测试

**配置要求**:
- 每个属性测试最少运行100次迭代(由于随机化)
- 每个测试必须引用设计文档中的属性
- 标签格式: `# Feature: taobao-churn-optimization, Property {number}: {property_text}`
- 每个正确性属性必须由单个属性测试实现

**示例配置**:
```python
from hypothesis import given, settings, strategies as st

@settings(max_examples=100)
@given(
    user_behaviors=st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=1000000),  # user_id
            st.integers(min_value=1, max_value=1000000),  # item_id
            st.integers(min_value=1, max_value=10000),    # category_id
            st.sampled_from(['pv', 'buy', 'cart', 'fav']), # behavior_type
            st.datetimes(min_value=datetime(2017, 11, 25), 
                        max_value=datetime(2017, 11, 29))  # timestamp
        ),
        min_size=10,
        max_size=1000
    )
)
def test_feature_value_reasonableness(user_behaviors):
    """
    Feature: taobao-churn-optimization, Property 1: 特征工程计算正确性
    
    对于任意用户行为数据集,特征工程模块计算的所有特征值应该在数学上合理的范围内
    """
    # 转换为DataFrame
    df = pd.DataFrame(user_behaviors, 
                     columns=['user_id', 'item_id', 'category_id', 
                             'behavior_type', 'timestamp'])
    
    # 提取特征
    feature_engineer = FeatureEngineer(
        observation_start='2017-11-25',
        observation_end='2017-11-29'
    )
    features = feature_engineer.fit_transform(df)
    
    # 验证特征值范围
    # 概率值应该在[0, 1]
    prob_features = ['buy_pv_ratio', 'cart_pv_ratio', 'fav_pv_ratio']
    for feat in prob_features:
        if feat in features.columns:
            assert (features[feat] >= 0).all() and (features[feat] <= 1).all()
    
    # 计数值应该非负
    count_features = ['pv', 'buy', 'cart', 'fav', 'total_actions']
    for feat in count_features:
        if feat in features.columns:
            assert (features[feat] >= 0).all()
    
    # 活跃天数应该在合理范围内
    if 'active_days' in features.columns:
        assert (features['active_days'] >= 1).all()
        assert (features['active_days'] <= 5).all()  # 观察期5天
```

### 测试覆盖范围

#### 1. 特征工程测试

**单元测试**:
```python
def test_basic_feature_extraction():
    """测试基础特征提取"""
    # 准备测试数据
    df = pd.DataFrame({
        'user_id': [1, 1, 1, 2, 2],
        'behavior_type': ['pv', 'cart', 'buy', 'pv', 'pv'],
        'timestamp': pd.date_range('2017-11-25', periods=5, freq='D')
    })
    
    # 提取特征
    features = extract_basic_features(df)
    
    # 验证
    assert features.loc[1, 'pv'] == 1
    assert features.loc[1, 'cart'] == 1
    assert features.loc[1, 'buy'] == 1
    assert features.loc[2, 'pv'] == 2

def test_empty_data_handling():
    """测试空数据处理"""
    df = pd.DataFrame(columns=['user_id', 'behavior_type', 'timestamp'])
    features = extract_basic_features(df)
    assert features.empty

def test_missing_behavior_types():
    """测试缺失行为类型"""
    df = pd.DataFrame({
        'user_id': [1, 1],
        'behavior_type': ['pv', 'pv'],
        'timestamp': pd.date_range('2017-11-25', periods=2)
    })
    features = extract_basic_features(df)
    assert features.loc[1, 'buy'] == 0
    assert features.loc[1, 'cart'] == 0
```

**属性测试**:
```python
@settings(max_examples=100)
@given(behaviors=st.lists(st.tuples(...), min_size=1))
def test_time_decay_monotonicity(behaviors):
    """
    Feature: taobao-churn-optimization, Property 2: 时间衰减单调性
    
    对于任意用户行为序列,时间衰减权重特征应该满足单调性
    """
    df = create_dataframe(behaviors)
    features = extract_time_decay_features(df)
    
    # 验证近期行为权重更高
    sorted_behaviors = df.sort_values('timestamp')
    weights = calculate_weights(sorted_behaviors)
    
    # 权重应该递增(越近期越高)
    assert all(weights[i] <= weights[i+1] 
              for i in range(len(weights)-1))
```

#### 2. 样本平衡测试

**单元测试**:
```python
def test_smote_basic():
    """测试SMOTE基本功能"""
    X = np.array([[1, 2], [2, 3], [3, 4], [10, 11]])
    y = np.array([0, 0, 0, 1])
    
    balancer = SampleBalancer(method='smote')
    X_resampled, y_resampled = balancer.fit_resample(X, y)
    
    # 验证少数类样本增加
    assert np.sum(y_resampled == 1) > np.sum(y == 1)
    assert np.sum(y_resampled == 0) == np.sum(y == 0)

def test_class_weight_calculation():
    """测试类别权重计算"""
    y = np.array([0, 0, 0, 1])
    balancer = SampleBalancer()
    weights = balancer.get_class_weights(y)
    
    # 少数类权重应该更高
    assert weights[1] > weights[0]
```

**属性测试**:
```python
@settings(max_examples=100)
@given(
    X=st.lists(st.lists(st.floats(min_value=-100, max_value=100), 
                       min_size=5, max_size=5), 
              min_size=20, max_size=100),
    imbalance_ratio=st.floats(min_value=2.0, max_value=10.0)
)
def test_sampling_effect_consistency(X, imbalance_ratio):
    """
    Feature: taobao-churn-optimization, Property 8: 采样效果一致性
    
    对于任意不平衡数据集,应用采样后少数类样本数量应该增加
    """
    X = np.array(X)
    n_minority = int(len(X) / (imbalance_ratio + 1))
    y = np.array([1] * n_minority + [0] * (len(X) - n_minority))
    
    balancer = SampleBalancer(method='smote')
    X_resampled, y_resampled = balancer.fit_resample(X, y)
    
    # 验证少数类样本增加
    assert np.sum(y_resampled == 1) > np.sum(y == 1)
    
    # 验证新样本在特征空间中合理分布
    minority_original = X[y == 1]
    minority_resampled = X_resampled[y_resampled == 1]
    
    # 新样本应该在原始少数类样本的范围内
    assert minority_resampled.min() >= minority_original.min() - 1
    assert minority_resampled.max() <= minority_original.max() + 1
```

#### 3. 模型训练测试

**单元测试**:
```python
def test_xgboost_training():
    """测试XGBoost训练"""
    X_train, y_train = generate_sample_data(n_samples=100)
    X_val, y_val = generate_sample_data(n_samples=20)
    
    trainer = ModelTrainer(model_type='xgboost')
    model = trainer.train_xgboost(X_train, y_train, X_val, y_val)
    
    # 验证模型可以预测
    predictions = trainer.predict_proba(X_val)
    assert predictions.shape == (20, 2)
    assert np.all((predictions >= 0) & (predictions <= 1))

def test_early_stopping():
    """测试早停机制"""
    # 创建会过拟合的数据
    X_train = np.random.randn(50, 10)
    y_train = np.random.randint(0, 2, 50)
    X_val = np.random.randn(20, 10)
    y_val = np.random.randint(0, 2, 20)
    
    trainer = ModelTrainer(
        model_type='xgboost',
        params={'early_stopping_rounds': 5}
    )
    model = trainer.train_xgboost(X_train, y_train, X_val, y_val)
    
    # 验证训练在早停前停止
    assert model.best_iteration < model.n_estimators
```

**属性测试**:
```python
@settings(max_examples=100)
@given(
    n_rounds_no_improvement=st.integers(min_value=3, max_value=10)
)
def test_early_stopping_effectiveness(n_rounds_no_improvement):
    """
    Feature: taobao-churn-optimization, Property 11: 早停机制有效性
    
    对于任意训练过程,当验证集性能连续N轮不提升时应该终止训练
    """
    # 模拟训练过程
    val_scores = [0.7, 0.72, 0.73, 0.73, 0.73, 0.73, 0.72, 0.71]
    
    should_stop, best_iteration = check_early_stopping(
        val_scores, 
        patience=n_rounds_no_improvement
    )
    
    # 验证在连续N轮无提升后停止
    assert should_stop
    assert best_iteration == 2  # 第3个epoch(index=2)是最佳
```

#### 4. 集成学习测试

**单元测试**:
```python
def test_stacking_ensemble():
    """测试Stacking集成"""
    X_train, y_train = generate_sample_data(n_samples=100)
    X_val, y_val = generate_sample_data(n_samples=20)
    
    base_models = [
        ModelTrainer(model_type='xgboost'),
        ModelTrainer(model_type='lightgbm'),
        ModelTrainer(model_type='logistic_regression')
    ]
    
    ensemble = EnsembleLearner(method='stacking', base_models=base_models)
    ensemble.fit_stacking(X_train, y_train, X_val, y_val)
    
    predictions = ensemble.predict_proba(X_val)
    assert predictions.shape == (20,)
    assert np.all((predictions >= 0) & (predictions <= 1))

def test_weighted_average_weights():
    """测试加权平均权重"""
    predictions = [
        np.array([0.7, 0.8, 0.6]),
        np.array([0.6, 0.7, 0.5]),
        np.array([0.8, 0.9, 0.7])
    ]
    y_true = np.array([1, 1, 0])
    
    weights = calculate_optimal_weights(predictions, y_true)
    
    # 权重应该和为1
    assert np.isclose(np.sum(weights), 1.0)
    # 权重应该非负
    assert np.all(weights >= 0)
```

**属性测试**:
```python
@settings(max_examples=100)
@given(
    n_models=st.integers(min_value=2, max_value=10)
)
def test_ensemble_weight_normalization(n_models):
    """
    Feature: taobao-churn-optimization, Property 12: 集成权重归一化
    
    对于任意加权平均集成,所有基础模型的权重之和应该等于1
    """
    # 生成随机权重
    raw_weights = np.random.rand(n_models)
    
    # 归一化
    normalized_weights = normalize_weights(raw_weights)
    
    # 验证权重和为1
    assert np.isclose(np.sum(normalized_weights), 1.0)
    # 验证权重非负
    assert np.all(normalized_weights >= 0)
```

#### 5. 评估测试

**单元测试**:
```python
def test_stratified_kfold():
    """测试分层K折交叉验证"""
    X = np.random.randn(100, 10)
    y = np.array([0] * 75 + [1] * 25)
    
    evaluator = ModelEvaluator(n_folds=5)
    folds = evaluator.get_stratified_folds(X, y)
    
    # 验证每折的类别比例
    for train_idx, val_idx in folds:
        y_train, y_val = y[train_idx], y[val_idx]
        train_ratio = np.mean(y_train)
        val_ratio = np.mean(y_val)
        
        # 比例应该接近原始比例(0.25)
        assert abs(train_ratio - 0.25) < 0.05
        assert abs(val_ratio - 0.25) < 0.05

def test_metrics_calculation():
    """测试指标计算"""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    y_proba = np.array([0.1, 0.6, 0.8, 0.9])
    
    evaluator = ModelEvaluator()
    metrics = evaluator.calculate_metrics(y_true, y_pred, y_proba)
    
    # 验证指标在合理范围内
    assert 0 <= metrics['auc'] <= 1
    assert 0 <= metrics['precision'] <= 1
    assert 0 <= metrics['recall'] <= 1
    assert 0 <= metrics['f1'] <= 1
```

**属性测试**:
```python
@settings(max_examples=100)
@given(
    y_true=st.lists(st.integers(min_value=0, max_value=1), 
                   min_size=20, max_size=100),
    noise_level=st.floats(min_value=0.0, max_value=0.5)
)
def test_metrics_reasonableness(y_true, noise_level):
    """
    Feature: taobao-churn-optimization, Property 16: 评估指标合理性
    
    对于任意预测结果,计算的评估指标应该在其定义的合理范围内
    """
    y_true = np.array(y_true)
    # 生成带噪声的预测
    y_proba = y_true + np.random.randn(len(y_true)) * noise_level
    y_proba = np.clip(y_proba, 0, 1)
    y_pred = (y_proba > 0.5).astype(int)
    
    evaluator = ModelEvaluator()
    metrics = evaluator.calculate_metrics(y_true, y_pred, y_proba)
    
    # 验证所有指标在[0, 1]范围内
    assert 0 <= metrics['auc'] <= 1
    assert 0 <= metrics['precision'] <= 1
    assert 0 <= metrics['recall'] <= 1
    assert 0 <= metrics['f1'] <= 1
    assert 0 <= metrics['ks'] <= 1
```

### 测试执行

#### 测试命令

```bash
# 运行所有测试
pytest tests/ -v

# 运行单元测试
pytest tests/unit/ -v

# 运行属性测试
pytest tests/property/ -v

# 运行特定模块测试
pytest tests/unit/test_feature_engineering.py -v

# 生成覆盖率报告
pytest tests/ --cov=src --cov-report=html

# 运行性能测试
pytest tests/performance/ -v --benchmark-only
```

#### 持续集成

在CI/CD流程中自动运行测试:

```yaml
# .github/workflows/test.yml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: 3.8
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install pytest pytest-cov hypothesis
      - name: Run tests
        run: |
          pytest tests/ -v --cov=src --cov-report=xml
      - name: Upload coverage
        uses: codecov/codecov-action@v2
```

### 测试数据管理

#### 测试数据生成

```python
def generate_sample_data(n_samples=1000, n_features=73, 
                        imbalance_ratio=3.0):
    """生成测试数据"""
    from sklearn.datasets import make_classification
    
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=20,
        n_redundant=10,
        n_classes=2,
        weights=[imbalance_ratio/(imbalance_ratio+1), 
                1/(imbalance_ratio+1)],
        random_state=42
    )
    
    return X, y
```

#### 测试数据固定

使用固定的随机种子确保测试可重现:

```python
import numpy as np
import random

def setup_test_environment():
    """设置测试环境"""
    np.random.seed(42)
    random.seed(42)
    # 设置其他库的随机种子
```

### 测试覆盖率目标

- **代码覆盖率**: >= 80%
- **分支覆盖率**: >= 70%
- **核心模块覆盖率**: >= 90%
  - 特征工程模块
  - 样本平衡模块
  - 模型训练模块
  - 集成学习模块
  - 评估模块

### 测试文档

每个测试应该包含:
- 清晰的测试名称
- 测试目的说明
- 引用的需求或属性
- 测试步骤
- 预期结果

示例:
```python
def test_feature_value_range():
    """
    测试目的: 验证特征值在合理范围内
    引用属性: Property 1 - 特征工程计算正确性
    验证需求: 1.3, 1.5, 1.7
    
    测试步骤:
    1. 生成随机用户行为数据
    2. 提取所有特征
    3. 检查每个特征的值范围
    
    预期结果:
    - 概率特征在[0, 1]
    - 计数特征非负
    - 比率特征有界
    """
    pass
```

