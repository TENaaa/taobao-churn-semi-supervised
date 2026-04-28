"""特征选择核心类"""

import pandas as pd
import numpy as np
from typing import Optional


class FeatureSelector:
    """特征选择核心类"""
    
    def __init__(self, method: str = 'mutual_info', n_features: Optional[int] = None):
        """
        初始化特征选择器
        
        Args:
            method: 特征选择方法 ('mutual_info', 'rfe', 'l1', 'correlation', 'pca')
            n_features: 要选择的特征数量
        """
        self.method = method
        self.n_features = n_features
        self.selected_features_ = None
        self.feature_importance_ = None
    
    def select_by_mutual_info(self, X: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
        """基于互信息选择特征"""
        raise NotImplementedError
    
    def select_by_rfe(self, X: np.ndarray, y: np.ndarray, n_features: int) -> np.ndarray:
        """递归特征消除"""
        raise NotImplementedError
    
    def select_by_l1(self, X: np.ndarray, y: np.ndarray, threshold: float) -> np.ndarray:
        """基于L1正则化选择特征"""
        raise NotImplementedError
    
    def remove_correlated_features(self, X: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
        """移除高度相关的特征"""
        raise NotImplementedError
    
    def apply_pca(self, X: np.ndarray, variance_ratio: float = 0.85) -> np.ndarray:
        """应用PCA降维"""
        raise NotImplementedError
    
    def get_feature_importance(self) -> pd.DataFrame:
        """获取特征重要性"""
        raise NotImplementedError
    
    def visualize_importance(self, top_n: int = 20) -> None:
        """可视化特征重要性"""
        raise NotImplementedError
