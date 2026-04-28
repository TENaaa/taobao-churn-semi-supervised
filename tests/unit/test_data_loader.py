"""数据加载器单元测试"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import os
from pathlib import Path
from datetime import datetime

from src.data.data_loader import DataLoader, load_user_behavior_data


@pytest.fixture
def temp_dir():
    """创建临时目录"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def sample_csv_file(temp_dir):
    """创建示例CSV文件"""
    csv_path = os.path.join(temp_dir, 'test_data.csv')
    
    # 创建示例数据
    data = {
        'user_id': [1, 1, 2, 2, 3],
        'item_id': [100, 101, 102, 103, 104],
        'category_id': [10, 11, 12, 13, 14],
        'behavior_type': ['pv', 'cart', 'buy', 'pv', 'fav'],
        'timestamp': [1511544070, 1511561733, 1511572885, 1511593493, 1511596146]
    }
    df = pd.DataFrame(data)
    
    # 保存为CSV(不带表头)
    df.to_csv(csv_path, index=False, header=False)
    
    return csv_path


@pytest.fixture
def sample_parquet_file(temp_dir):
    """创建示例Parquet文件"""
    parquet_path = os.path.join(temp_dir, 'test_data.parquet')
    
    # 创建示例数据
    data = {
        'user_id': [1, 1, 2, 2, 3],
        'item_id': [100, 101, 102, 103, 104],
        'category_id': [10, 11, 12, 13, 14],
        'behavior_type': ['pv', 'cart', 'buy', 'pv', 'fav'],
        'timestamp': pd.to_datetime([1511544070, 1511561733, 1511572885, 1511593493, 1511596146], unit='s')
    }
    df = pd.DataFrame(data)
    
    # 保存为Parquet
    df.to_parquet(parquet_path, index=False)
    
    return parquet_path


class TestDataLoader:
    """数据加载器测试类"""
    
    def test_init(self, temp_dir):
        """测试初始化"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        assert loader.cache_dir == Path(cache_dir)
        assert loader.cache_dir.exists()
    
    def test_load_csv_basic(self, sample_csv_file, temp_dir):
        """测试基本CSV加载"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        df = loader.load_csv(sample_csv_file, use_cache=False)
        
        # 验证数据形状
        assert df.shape == (5, 5)
        
        # 验证列名
        assert list(df.columns) == ['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp']
        
        # 验证数据类型
        assert df['user_id'].dtype == np.int32
        assert df['item_id'].dtype == np.int32
        assert df['category_id'].dtype == np.int32
        assert df['behavior_type'].dtype.name == 'category'
        assert pd.api.types.is_datetime64_any_dtype(df['timestamp'])
    
    def test_load_csv_with_cache(self, sample_csv_file, temp_dir):
        """测试带缓存的CSV加载"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        # 第一次加载(创建缓存)
        df1 = loader.load_csv(sample_csv_file, use_cache=True)
        
        # 验证缓存文件已创建
        cache_files = list(Path(cache_dir).glob("*.parquet"))
        assert len(cache_files) == 1
        
        # 第二次加载(从缓存)
        df2 = loader.load_csv(sample_csv_file, use_cache=True)
        
        # 验证数据一致
        pd.testing.assert_frame_equal(df1, df2)
    
    def test_load_csv_with_nrows(self, sample_csv_file, temp_dir):
        """测试限制行数的CSV加载"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        df = loader.load_csv(sample_csv_file, use_cache=False, nrows=3)
        
        # 验证只读取了3行
        assert len(df) == 3
    
    def test_load_csv_with_usecols(self, sample_csv_file, temp_dir):
        """测试指定列的CSV加载"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        df = loader.load_csv(
            sample_csv_file,
            use_cache=False,
            usecols=['user_id', 'item_id', 'behavior_type']
        )
        
        # 验证只有指定的列
        assert list(df.columns) == ['user_id', 'item_id', 'behavior_type']
    
    def test_load_parquet_basic(self, sample_parquet_file, temp_dir):
        """测试基本Parquet加载"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        df = loader.load_parquet(sample_parquet_file)
        
        # 验证数据形状
        assert df.shape == (5, 5)
        
        # 验证列名
        assert list(df.columns) == ['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp']
    
    def test_load_parquet_with_columns(self, sample_parquet_file, temp_dir):
        """测试指定列的Parquet加载"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        df = loader.load_parquet(
            sample_parquet_file,
            columns=['user_id', 'behavior_type']
        )
        
        # 验证只有指定的列
        assert list(df.columns) == ['user_id', 'behavior_type']
    
    def test_load_data_auto_detect_csv(self, sample_csv_file, temp_dir):
        """测试自动识别CSV格式"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        df = loader.load_data(sample_csv_file, use_cache=False)
        
        assert df.shape == (5, 5)
    
    def test_load_data_auto_detect_parquet(self, sample_parquet_file, temp_dir):
        """测试自动识别Parquet格式"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        df = loader.load_data(sample_parquet_file)
        
        assert df.shape == (5, 5)
    
    def test_load_data_unsupported_format(self, temp_dir):
        """测试不支持的文件格式"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        # 创建一个不支持的文件
        unsupported_file = os.path.join(temp_dir, 'test.txt')
        with open(unsupported_file, 'w') as f:
            f.write("test")
        
        with pytest.raises(ValueError, match="不支持的文件格式"):
            loader.load_data(unsupported_file)
    
    def test_file_not_found(self, temp_dir):
        """测试文件不存在"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        with pytest.raises(FileNotFoundError):
            loader.load_csv('nonexistent_file.csv')
    
    def test_clear_cache_all(self, sample_csv_file, temp_dir):
        """测试清除所有缓存"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        # 创建一些缓存
        loader.load_csv(sample_csv_file, use_cache=True)
        
        # 验证缓存存在
        cache_files = list(Path(cache_dir).glob("*.parquet"))
        assert len(cache_files) > 0
        
        # 清除缓存
        loader.clear_cache()
        
        # 验证缓存已清除
        cache_files = list(Path(cache_dir).glob("*.parquet"))
        assert len(cache_files) == 0
    
    def test_get_cache_info(self, sample_csv_file, temp_dir):
        """测试获取缓存信息"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        # 创建缓存
        loader.load_csv(sample_csv_file, use_cache=True)
        
        # 获取缓存信息
        info = loader.get_cache_info()
        
        assert info['cache_dir'] == cache_dir
        assert info['num_files'] == 1
        assert info['total_size_mb'] > 0
        assert len(info['files']) == 1
    
    def test_cache_key_generation(self, sample_csv_file, temp_dir):
        """测试缓存键生成"""
        cache_dir = os.path.join(temp_dir, 'cache')
        loader = DataLoader(cache_dir=cache_dir)
        
        # 相同参数应该生成相同的缓存键
        key1 = loader._get_cache_key(sample_csv_file, nrows=100)
        key2 = loader._get_cache_key(sample_csv_file, nrows=100)
        assert key1 == key2
        
        # 不同参数应该生成不同的缓存键
        key3 = loader._get_cache_key(sample_csv_file, nrows=200)
        assert key1 != key3


class TestLoadUserBehaviorData:
    """测试便捷加载函数"""
    
    def test_load_user_behavior_data_basic(self, sample_csv_file, temp_dir):
        """测试基本加载功能"""
        cache_dir = os.path.join(temp_dir, 'cache')
        
        df = load_user_behavior_data(
            file_path=sample_csv_file,
            use_cache=False,
            cache_dir=cache_dir
        )
        
        # 验证数据加载成功
        assert df.shape == (5, 5)
        assert 'user_id' in df.columns
        assert 'behavior_type' in df.columns
        assert 'timestamp' in df.columns
    
    def test_load_user_behavior_data_with_nrows(self, sample_csv_file, temp_dir):
        """测试限制行数加载"""
        cache_dir = os.path.join(temp_dir, 'cache')
        
        df = load_user_behavior_data(
            file_path=sample_csv_file,
            use_cache=False,
            nrows=2,
            cache_dir=cache_dir
        )
        
        assert len(df) == 2
