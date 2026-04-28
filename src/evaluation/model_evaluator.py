"""模型评估核心类"""

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional


class ModelEvaluator:
    """模型评估核心类"""
    
    def __init__(self, n_folds: int = 5):
        """
        初始化模型评估器
        
        Args:
            n_folds: 交叉验证折数
        """
        self.n_folds = n_folds
    
    def cross_validate(self, model: Any, X: np.ndarray, y: np.ndarray) -> dict:
        """分层K折交叉验证"""
        raise NotImplementedError
    
    def time_series_cv(self, model: Any, X: np.ndarray, y: np.ndarray) -> dict:
        """时间序列交叉验证"""
        raise NotImplementedError
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                         y_proba: np.ndarray) -> dict:
        """计算评估指标"""
        raise NotImplementedError
    
    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray) -> None:
        """绘制ROC曲线"""
        raise NotImplementedError
    
    def plot_pr_curve(self, y_true: np.ndarray, y_proba: np.ndarray) -> None:
        """绘制PR曲线"""
        raise NotImplementedError
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """绘制混淆矩阵"""
        raise NotImplementedError
    
    def calculate_business_metrics(self, y_true: np.ndarray, y_proba: np.ndarray,
                                   top_percentages: List[float] = [0.1, 0.2]) -> dict:
        """计算业务指标"""
        raise NotImplementedError
    
    def calculate_psi(self, expected: np.ndarray, actual: np.ndarray) -> float:
        """计算PSI稳定性指标"""
        raise NotImplementedError
    
    def explain_with_shap(self, model: Any, X: np.ndarray) -> None:
        """使用SHAP进行模型解释"""
        raise NotImplementedError
    
    def generate_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                       y_proba: np.ndarray) -> dict:
        """生成完整评估报告"""
        raise NotImplementedError
