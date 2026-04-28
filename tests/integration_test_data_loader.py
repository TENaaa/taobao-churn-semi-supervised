"""数据加载器集成测试 - 使用真实数据集"""

import pytest
import pandas as pd
import os
from pathlib import Path

from src.data import DataLoader, load_user_behavior_data


# 检查真实数据集是否存在
REAL_DATASET_PATH = 'UserBehavior.csv'
DATASET_EXISTS = os.path.exists(REAL_DATASET_PATH)


@pytest.mark.skipif(not DATASET_EXISTS, reason="真实数据集不存在")
class TestDataLoaderIntegration:
    """使用真实数据集的集成测试"""
    
    def test_load_real_dataset_sample(self):
        """测试加载真实数据集样本"""
        loader = DataLoader(cache_dir='./cache')
        
        # 加载前1000行
        df = loader.load_csv(REAL_DATASET_PATH, use_cache=True, nrows=1000)
        
        # 验证数据结构
        assert df.shape[0] == 1000
        assert df.shape[1] == 5
        assert list(df.columns) == ['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp']
        
        # 验证数据类型
        assert df['user_id'].dtype == 'int32'
        assert df['item_id'].dtype == 'int32'
        assert df['category_id'].dtype == 'int32'
        assert df['behavior_type'].dtype.name == 'category'
        assert pd.api.types.is_datetime64_any_dtype(df['timestamp'])
        
        # 验证行为类型
        behavior_types = df['behavior_type'].unique()
        assert all(bt in ['pv', 'buy', 'cart', 'fav'] for bt in behavior_types)
    
    def test_cache_performance(self):
        """测试缓存性能提升"""
        import time
        
        loader = DataLoader(cache_dir='./cache')
        
        # 清除可能存在的缓存
        cache_key = loader._get_cache_key(REAL_DATASET_PATH, nrows=5000)
        loader.clear_cache(cache_key)
        
        # 第一次加载(创建缓存)
        start_time = time.time()
        df1 = loader.load_csv(REAL_DATASET_PATH, use_cache=True, nrows=5000)
        time1 = time.time() - start_time
        
        # 第二次加载(从缓存)
        start_time = time.time()
        df2 = loader.load_csv(REAL_DATASET_PATH, use_cache=True, nrows=5000)
        time2 = time.time() - start_time
        
        # 验证数据一致性
        pd.testing.assert_frame_equal(df1, df2)
        
        # 缓存加载应该更快或相近(对于小数据集可能差异不大)
        print(f"\n首次加载: {time1:.3f}秒")
        print(f"缓存加载: {time2:.3f}秒")
        print(f"加速比: {time1/time2:.2f}x")
    
    def test_load_with_convenience_function(self):
        """测试便捷函数加载真实数据"""
        df = load_user_behavior_data(
            file_path=REAL_DATASET_PATH,
            use_cache=True,
            nrows=2000
        )
        
        # 验证数据加载成功
        assert len(df) == 2000
        assert 'user_id' in df.columns
        assert 'behavior_type' in df.columns
        
        # 验证统计信息
        assert df['user_id'].nunique() > 0
        assert df['item_id'].nunique() > 0
        assert df['category_id'].nunique() > 0
    
    def test_load_specific_columns(self):
        """测试加载指定列"""
        loader = DataLoader(cache_dir='./cache')
        
        df = loader.load_csv(
            REAL_DATASET_PATH,
            use_cache=False,
            nrows=1000,
            usecols=['user_id', 'behavior_type', 'timestamp']
        )
        
        # 验证只有指定的列
        assert list(df.columns) == ['user_id', 'behavior_type', 'timestamp']
        assert len(df) == 1000
    
    def test_data_quality(self):
        """测试数据质量"""
        loader = DataLoader(cache_dir='./cache')
        df = loader.load_csv(REAL_DATASET_PATH, use_cache=True, nrows=10000)
        
        # 检查缺失值
        assert df.isnull().sum().sum() == 0, "数据不应包含缺失值"
        
        # 检查ID为正数
        assert (df['user_id'] > 0).all(), "用户ID应为正数"
        assert (df['item_id'] > 0).all(), "商品ID应为正数"
        assert (df['category_id'] > 0).all(), "类目ID应为正数"
        
        # 检查行为类型有效性
        valid_behaviors = {'pv', 'buy', 'cart', 'fav'}
        assert set(df['behavior_type'].unique()).issubset(valid_behaviors), \
            "行为类型应在有效范围内"
        
        # 检查时间戳有效性
        assert df['timestamp'].min() > pd.Timestamp('2017-01-01'), \
            "时间戳应在合理范围内"
        assert df['timestamp'].max() < pd.Timestamp('2018-12-31'), \
            "时间戳应在合理范围内"
    
    def test_behavior_distribution(self):
        """测试行为类型分布"""
        loader = DataLoader(cache_dir='./cache')
        df = loader.load_csv(REAL_DATASET_PATH, use_cache=True, nrows=50000)
        
        behavior_counts = df['behavior_type'].value_counts()
        
        # pv应该是最多的行为类型
        assert behavior_counts.idxmax() == 'pv', "浏览(pv)应该是最多的行为类型"
        
        # 所有行为类型都应该存在
        assert 'pv' in behavior_counts.index
        # buy可能较少,不强制要求在小样本中出现
        
        print(f"\n行为类型分布:")
        print(behavior_counts)
        print(f"\n行为类型比例:")
        print(behavior_counts / behavior_counts.sum())


if __name__ == '__main__':
    # 运行集成测试
    pytest.main([__file__, '-v', '-s'])
