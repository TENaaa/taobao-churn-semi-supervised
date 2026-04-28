"""核心数据类定义"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Any
import numpy as np
import pandas as pd
import json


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
        return {
            'user_id': self.user_id,
            'item_id': self.item_id,
            'category_id': self.category_id,
            'behavior_type': self.behavior_type,
            'timestamp': self.timestamp.isoformat()
        }


@dataclass
class UserFeatures:
    """用户特征数据"""
    user_id: int
    features: Dict[str, float] = field(default_factory=dict)
    label: int = 0  # 0: 未流失, 1: 流失
    
    def to_array(self, feature_names: List[str] = None) -> np.ndarray:
        """转换为numpy数组"""
        if feature_names is None:
            feature_names = sorted(self.features.keys())
        return np.array([self.features.get(name, 0.0) for name in feature_names])
    
    def to_dataframe(self) -> pd.DataFrame:
        """转换为DataFrame"""
        data = {'user_id': self.user_id, **self.features, 'label': self.label}
        return pd.DataFrame([data])


@dataclass
class ModelMetadata:
    """模型元数据"""
    model_id: str
    model_type: str
    version: str
    created_at: datetime
    
    # 训练信息
    training_samples: int = 0
    training_time: float = 0.0
    memory_usage: float = 0.0
    
    # 参数
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    
    # 性能指标
    train_auc: float = 0.0
    val_auc: float = 0.0
    test_auc: float = 0.0
    train_ks: float = 0.0
    val_ks: float = 0.0
    test_ks: float = 0.0
    
    # 特征信息
    n_features: int = 0
    feature_names: List[str] = field(default_factory=list)
    feature_importance: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'model_id': self.model_id,
            'model_type': self.model_type,
            'version': self.version,
            'created_at': self.created_at.isoformat(),
            'training_samples': self.training_samples,
            'training_time': self.training_time,
            'memory_usage': self.memory_usage,
            'hyperparameters': self.hyperparameters,
            'train_auc': self.train_auc,
            'val_auc': self.val_auc,
            'test_auc': self.test_auc,
            'train_ks': self.train_ks,
            'val_ks': self.val_ks,
            'test_ks': self.test_ks,
            'n_features': self.n_features,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance
        }
    
    def save(self, path: str) -> None:
        """保存元数据"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load(cls, path: str) -> 'ModelMetadata':
        """加载元数据"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        data['created_at'] = datetime.fromisoformat(data['created_at'])
        return cls(**data)


@dataclass
class ExperimentRecord:
    """实验记录"""
    experiment_id: str
    experiment_name: str
    run_id: str
    created_at: datetime
    
    # 配置
    feature_config: Dict[str, Any] = field(default_factory=dict)
    sampling_config: Dict[str, Any] = field(default_factory=dict)
    model_config: Dict[str, Any] = field(default_factory=dict)
    ensemble_config: Dict[str, Any] = field(default_factory=dict)
    
    # 结果
    metrics: Dict[str, float] = field(default_factory=dict)
    artifacts: List[str] = field(default_factory=list)
    
    # 状态
    status: str = 'running'  # 'running', 'completed', 'failed'
    duration: float = 0.0
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'experiment_id': self.experiment_id,
            'experiment_name': self.experiment_name,
            'run_id': self.run_id,
            'created_at': self.created_at.isoformat(),
            'feature_config': self.feature_config,
            'sampling_config': self.sampling_config,
            'model_config': self.model_config,
            'ensemble_config': self.ensemble_config,
            'metrics': self.metrics,
            'artifacts': self.artifacts,
            'status': self.status,
            'duration': self.duration
        }
    
    def save(self, path: str) -> None:
        """保存实验记录"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load(cls, path: str) -> 'ExperimentRecord':
        """加载实验记录"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        data['created_at'] = datetime.fromisoformat(data['created_at'])
        return cls(**data)
