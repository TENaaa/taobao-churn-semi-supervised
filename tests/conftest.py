"""Pytest配置和共享fixtures"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from hypothesis import settings


# 配置Hypothesis
settings.register_profile("default", max_examples=100, deadline=None)
settings.load_profile("default")


@pytest.fixture
def setup_test_environment():
    """设置测试环境"""
    np.random.seed(42)
    

@pytest.fixture
def sample_user_behavior_data():
    """生成示例用户行为数据"""
    n_samples = 100
    start_date = datetime(2017, 11, 25)
    
    data = {
        'user_id': np.random.randint(1, 20, n_samples),
        'item_id': np.random.randint(1, 100, n_samples),
        'category_id': np.random.randint(1, 20, n_samples),
        'behavior_type': np.random.choice(['pv', 'buy', 'cart', 'fav'], n_samples),
        'timestamp': [start_date + timedelta(days=np.random.randint(0, 5)) for _ in range(n_samples)]
    }
    
    return pd.DataFrame(data)


@pytest.fixture
def sample_features_and_labels():
    """生成示例特征和标签"""
    n_samples = 100
    n_features = 10
    
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 2, n_samples)
    
    return X, y


@pytest.fixture
def imbalanced_data():
    """生成不平衡数据集"""
    n_samples = 100
    n_features = 10
    
    X = np.random.randn(n_samples, n_features)
    # 75% 流失, 25% 未流失
    y = np.array([1] * 75 + [0] * 25)
    
    # 打乱顺序
    indices = np.random.permutation(n_samples)
    X = X[indices]
    y = y[indices]
    
    return X, y
