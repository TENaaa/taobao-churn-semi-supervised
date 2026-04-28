"""MLflow实验追踪配置"""

import os
import mlflow
from pathlib import Path


# MLflow配置
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'file:./mlruns')
MLFLOW_EXPERIMENT_NAME = 'taobao-churn-optimization'
MLFLOW_ARTIFACT_LOCATION = os.getenv('MLFLOW_ARTIFACT_LOCATION', './mlartifacts')


def setup_mlflow():
    """设置MLflow追踪系统"""
    # 创建必要的目录
    Path('./mlruns').mkdir(exist_ok=True)
    Path('./mlartifacts').mkdir(exist_ok=True)
    
    # 设置追踪URI
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    # 创建或获取实验
    try:
        experiment_id = mlflow.create_experiment(
            MLFLOW_EXPERIMENT_NAME,
            artifact_location=MLFLOW_ARTIFACT_LOCATION
        )
    except Exception:
        # 实验已存在
        experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
        experiment_id = experiment.experiment_id
    
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    
    return experiment_id


def start_run(run_name=None):
    """开始一个新的MLflow运行"""
    return mlflow.start_run(run_name=run_name)


def end_run():
    """结束当前MLflow运行"""
    mlflow.end_run()


def log_params(params):
    """记录参数"""
    mlflow.log_params(params)


def log_metrics(metrics):
    """记录指标"""
    mlflow.log_metrics(metrics)


def log_model(model, artifact_path):
    """记录模型"""
    mlflow.sklearn.log_model(model, artifact_path)


def log_artifact(file_path):
    """记录文件"""
    mlflow.log_artifact(file_path)


if __name__ == '__main__':
    # 测试MLflow配置
    experiment_id = setup_mlflow()
    print(f"MLflow实验已设置: {MLFLOW_EXPERIMENT_NAME}")
    print(f"实验ID: {experiment_id}")
    print(f"追踪URI: {MLFLOW_TRACKING_URI}")
