"""测试核心数据类"""

import pytest
from datetime import datetime
import numpy as np
import pandas as pd

from src.data.data_classes import (
    UserBehavior,
    UserFeatures,
    ModelMetadata,
    ExperimentRecord
)


class TestUserBehavior:
    """测试UserBehavior类"""
    
    def test_create_user_behavior(self):
        """测试创建用户行为对象"""
        behavior = UserBehavior(
            user_id=1,
            item_id=100,
            category_id=10,
            behavior_type='pv',
            timestamp=datetime(2017, 11, 25)
        )
        
        assert behavior.user_id == 1
        assert behavior.item_id == 100
        assert behavior.category_id == 10
        assert behavior.behavior_type == 'pv'
        assert behavior.timestamp == datetime(2017, 11, 25)
    
    def test_to_dict(self):
        """测试转换为字典"""
        behavior = UserBehavior(
            user_id=1,
            item_id=100,
            category_id=10,
            behavior_type='buy',
            timestamp=datetime(2017, 11, 25)
        )
        
        result = behavior.to_dict()
        
        assert result['user_id'] == 1
        assert result['item_id'] == 100
        assert result['behavior_type'] == 'buy'
        assert 'timestamp' in result


class TestUserFeatures:
    """测试UserFeatures类"""
    
    def test_create_user_features(self):
        """测试创建用户特征对象"""
        features = UserFeatures(
            user_id=1,
            features={'pv': 10, 'buy': 2},
            label=1
        )
        
        assert features.user_id == 1
        assert features.features['pv'] == 10
        assert features.features['buy'] == 2
        assert features.label == 1
    
    def test_to_array(self):
        """测试转换为numpy数组"""
        features = UserFeatures(
            user_id=1,
            features={'pv': 10, 'buy': 2, 'cart': 3}
        )
        
        feature_names = ['buy', 'cart', 'pv']
        result = features.to_array(feature_names)
        
        assert isinstance(result, np.ndarray)
        assert len(result) == 3
        assert result[0] == 2  # buy
        assert result[1] == 3  # cart
        assert result[2] == 10  # pv
    
    def test_to_dataframe(self):
        """测试转换为DataFrame"""
        features = UserFeatures(
            user_id=1,
            features={'pv': 10, 'buy': 2},
            label=1
        )
        
        result = features.to_dataframe()
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1
        assert result['user_id'].iloc[0] == 1
        assert result['pv'].iloc[0] == 10
        assert result['label'].iloc[0] == 1


class TestModelMetadata:
    """测试ModelMetadata类"""
    
    def test_create_model_metadata(self):
        """测试创建模型元数据对象"""
        metadata = ModelMetadata(
            model_id='xgb_001',
            model_type='xgboost',
            version='1.0',
            created_at=datetime.now()
        )
        
        assert metadata.model_id == 'xgb_001'
        assert metadata.model_type == 'xgboost'
        assert metadata.version == '1.0'
    
    def test_to_dict(self):
        """测试转换为字典"""
        metadata = ModelMetadata(
            model_id='xgb_001',
            model_type='xgboost',
            version='1.0',
            created_at=datetime.now(),
            train_auc=0.75,
            val_auc=0.73
        )
        
        result = metadata.to_dict()
        
        assert result['model_id'] == 'xgb_001'
        assert result['train_auc'] == 0.75
        assert result['val_auc'] == 0.73


class TestExperimentRecord:
    """测试ExperimentRecord类"""
    
    def test_create_experiment_record(self):
        """测试创建实验记录对象"""
        record = ExperimentRecord(
            experiment_id='exp_001',
            experiment_name='baseline',
            run_id='run_001',
            created_at=datetime.now()
        )
        
        assert record.experiment_id == 'exp_001'
        assert record.experiment_name == 'baseline'
        assert record.run_id == 'run_001'
        assert record.status == 'running'
    
    def test_to_dict(self):
        """测试转换为字典"""
        record = ExperimentRecord(
            experiment_id='exp_001',
            experiment_name='baseline',
            run_id='run_001',
            created_at=datetime.now(),
            metrics={'auc': 0.75, 'ks': 0.35}
        )
        
        result = record.to_dict()
        
        assert result['experiment_id'] == 'exp_001'
        assert result['metrics']['auc'] == 0.75
        assert result['metrics']['ks'] == 0.35
