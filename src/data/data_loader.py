"""数据加载和缓存模块

支持CSV和Parquet格式的数据读取,并实现缓存机制提升加载速度。
"""

import os
import hashlib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, Tuple
import logging
from datetime import datetime

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """数据加载器,支持CSV和Parquet格式,实现缓存机制"""
    
    def __init__(self, cache_dir: str = './cache'):
        """
        初始化数据加载器
        
        Args:
            cache_dir: 缓存目录路径
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"数据加载器初始化完成,缓存目录: {self.cache_dir}")
    
    def _get_cache_key(self, file_path: str, **kwargs) -> str:
        """
        生成缓存键
        
        Args:
            file_path: 数据文件路径
            **kwargs: 其他参数(如nrows, usecols等)
        
        Returns:
            缓存键(MD5哈希)
        """
        # 获取文件的修改时间和大小
        file_stat = os.stat(file_path)
        file_info = f"{file_path}_{file_stat.st_mtime}_{file_stat.st_size}"
        
        # 添加其他参数
        for key, value in sorted(kwargs.items()):
            if value is not None:
                file_info += f"_{key}_{value}"
        
        # 生成MD5哈希
        cache_key = hashlib.md5(file_info.encode()).hexdigest()
        return cache_key
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """
        获取缓存文件路径
        
        Args:
            cache_key: 缓存键
        
        Returns:
            缓存文件路径
        """
        return self.cache_dir / f"{cache_key}.parquet"
    
    def load_csv(
        self,
        file_path: str,
        use_cache: bool = True,
        nrows: Optional[int] = None,
        usecols: Optional[list] = None,
        dtype: Optional[dict] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        加载CSV文件,支持缓存
        
        Args:
            file_path: CSV文件路径
            use_cache: 是否使用缓存
            nrows: 读取的行数限制
            usecols: 读取的列名列表
            dtype: 列的数据类型字典
            **kwargs: 传递给pd.read_csv的其他参数
        
        Returns:
            DataFrame
        """
        # 检查文件是否存在
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"数据文件不存在: {file_path}")
        
        # 生成缓存键
        cache_params = {
            'nrows': nrows,
            'usecols': str(usecols) if usecols else None
        }
        cache_key = self._get_cache_key(file_path, **cache_params)
        cache_path = self._get_cache_path(cache_key)
        
        # 尝试从缓存加载
        if use_cache and cache_path.exists():
            logger.info(f"从缓存加载数据: {cache_path}")
            try:
                df = pd.read_parquet(cache_path)
                logger.info(f"成功从缓存加载数据,形状: {df.shape}")
                return df
            except Exception as e:
                logger.warning(f"缓存加载失败: {e},将重新读取原始文件")
        
        # 从CSV文件加载
        logger.info(f"从CSV文件加载数据: {file_path}")
        start_time = datetime.now()
        
        # 设置默认列名和数据类型
        all_columns = ['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp']
        
        if dtype is None:
            # 只为实际使用的列设置数据类型
            dtype = {}
            if usecols is None or 'user_id' in usecols:
                dtype['user_id'] = 'int32'
            if usecols is None or 'item_id' in usecols:
                dtype['item_id'] = 'int32'
            if usecols is None or 'category_id' in usecols:
                dtype['category_id'] = 'int32'
            if usecols is None or 'behavior_type' in usecols:
                dtype['behavior_type'] = 'category'
        
        # 读取CSV
        if usecols is None:
            # 读取所有列
            df = pd.read_csv(
                file_path,
                names=all_columns,
                dtype=dtype,
                nrows=nrows,
                **kwargs
            )
        else:
            # 读取指定列 - 需要先读取所有列再选择
            df = pd.read_csv(
                file_path,
                names=all_columns,
                dtype=dtype,
                nrows=nrows,
                **kwargs
            )
            df = df[usecols]
        
        # 转换时间戳
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
        
        load_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"CSV加载完成,形状: {df.shape},耗时: {load_time:.2f}秒")
        
        # 保存到缓存
        if use_cache:
            try:
                logger.info(f"保存数据到缓存: {cache_path}")
                df.to_parquet(cache_path, index=False, compression='snappy')
                logger.info("缓存保存成功")
            except Exception as e:
                logger.warning(f"缓存保存失败: {e}")
        
        return df
    
    def load_parquet(
        self,
        file_path: str,
        columns: Optional[list] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        加载Parquet文件
        
        Args:
            file_path: Parquet文件路径
            columns: 读取的列名列表
            **kwargs: 传递给pd.read_parquet的其他参数
        
        Returns:
            DataFrame
        """
        # 检查文件是否存在
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"数据文件不存在: {file_path}")
        
        logger.info(f"从Parquet文件加载数据: {file_path}")
        start_time = datetime.now()
        
        df = pd.read_parquet(file_path, columns=columns, **kwargs)
        
        load_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"Parquet加载完成,形状: {df.shape},耗时: {load_time:.2f}秒")
        
        return df
    
    def load_data(
        self,
        file_path: str,
        use_cache: bool = True,
        **kwargs
    ) -> pd.DataFrame:
        """
        自动识别文件格式并加载数据
        
        Args:
            file_path: 数据文件路径
            use_cache: 是否使用缓存(仅对CSV有效)
            **kwargs: 传递给具体加载函数的参数
        
        Returns:
            DataFrame
        """
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.csv':
            return self.load_csv(file_path, use_cache=use_cache, **kwargs)
        elif file_ext == '.parquet':
            return self.load_parquet(file_path, **kwargs)
        else:
            raise ValueError(f"不支持的文件格式: {file_ext},仅支持.csv和.parquet")
    
    def clear_cache(self, cache_key: Optional[str] = None):
        """
        清除缓存
        
        Args:
            cache_key: 指定要清除的缓存键,如果为None则清除所有缓存
        """
        if cache_key:
            cache_path = self._get_cache_path(cache_key)
            if cache_path.exists():
                cache_path.unlink()
                logger.info(f"已清除缓存: {cache_path}")
        else:
            # 清除所有缓存
            for cache_file in self.cache_dir.glob("*.parquet"):
                cache_file.unlink()
                logger.info(f"已清除缓存: {cache_file}")
            logger.info("所有缓存已清除")
    
    def get_cache_info(self) -> dict:
        """
        获取缓存信息
        
        Returns:
            缓存信息字典
        """
        cache_files = list(self.cache_dir.glob("*.parquet"))
        total_size = sum(f.stat().st_size for f in cache_files)
        
        return {
            'cache_dir': str(self.cache_dir),
            'num_files': len(cache_files),
            'total_size_mb': total_size / (1024 * 1024),
            'files': [f.name for f in cache_files]
        }


def load_user_behavior_data(
    file_path: str = 'UserBehavior.csv',
    use_cache: bool = True,
    nrows: Optional[int] = None,
    cache_dir: str = './cache'
) -> pd.DataFrame:
    """
    便捷函数:加载用户行为数据
    
    Args:
        file_path: 数据文件路径
        use_cache: 是否使用缓存
        nrows: 读取的行数限制
        cache_dir: 缓存目录
    
    Returns:
        用户行为数据DataFrame
    """
    loader = DataLoader(cache_dir=cache_dir)
    df = loader.load_data(file_path, use_cache=use_cache, nrows=nrows)
    
    logger.info(f"用户行为数据加载完成:")
    logger.info(f"  - 总记录数: {len(df):,}")
    logger.info(f"  - 唯一用户数: {df['user_id'].nunique():,}")
    logger.info(f"  - 时间范围: {df['timestamp'].min()} 至 {df['timestamp'].max()}")
    logger.info(f"  - 行为类型分布:\n{df['behavior_type'].value_counts()}")
    
    return df
