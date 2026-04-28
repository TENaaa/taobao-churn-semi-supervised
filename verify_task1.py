"""验证Task 1完成情况的脚本"""

import sys
from pathlib import Path

def check_directory_structure():
    """检查目录结构"""
    print("检查目录结构...")
    required_dirs = [
        'src',
        'src/data',
        'src/features',
        'src/sampling',
        'src/models',
        'src/evaluation',
        'src/experiment',
        'tests',
        'tests/unit',
        'tests/property'
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"  ✓ {dir_path}")
        else:
            print(f"  ✗ {dir_path} 不存在")
            all_exist = False
    
    return all_exist

def check_core_files():
    """检查核心文件"""
    print("\n检查核心文件...")
    required_files = [
        'src/data/data_classes.py',
        'src/features/feature_engineer.py',
        'src/features/feature_selector.py',
        'src/sampling/sample_balancer.py',
        'src/models/model_trainer.py',
        'src/models/hyperparameter_optimizer.py',
        'src/models/ensemble_learner.py',
        'src/evaluation/model_evaluator.py',
        'src/experiment/experiment_tracker.py',
        'mlflow_config.py',
        'pytest.ini',
        'requirements.txt',
        'tests/conftest.py',
        'README.md'
    ]
    
    all_exist = True
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"  ✓ {file_path}")
        else:
            print(f"  ✗ {file_path} 不存在")
            all_exist = False
    
    return all_exist

def check_data_classes():
    """检查数据类定义"""
    print("\n检查数据类定义...")
    try:
        from src.data.data_classes import (
            UserBehavior,
            UserFeatures,
            ModelMetadata,
            ExperimentRecord
        )
        print("  ✓ UserBehavior")
        print("  ✓ UserFeatures")
        print("  ✓ ModelMetadata")
        print("  ✓ ExperimentRecord")
        return True
    except ImportError as e:
        print(f"  ✗ 导入失败: {e}")
        return False

def check_core_interfaces():
    """检查核心接口类"""
    print("\n检查核心接口类...")
    interfaces = [
        ('src.features.feature_engineer', 'FeatureEngineer'),
        ('src.features.feature_selector', 'FeatureSelector'),
        ('src.sampling.sample_balancer', 'SampleBalancer'),
        ('src.models.model_trainer', 'ModelTrainer'),
        ('src.models.hyperparameter_optimizer', 'HyperparameterOptimizer'),
        ('src.models.ensemble_learner', 'EnsembleLearner'),
        ('src.evaluation.model_evaluator', 'ModelEvaluator'),
        ('src.experiment.experiment_tracker', 'ExperimentTracker')
    ]
    
    all_exist = True
    for module_name, class_name in interfaces:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
            print(f"  ✓ {class_name}")
        except (ImportError, AttributeError) as e:
            print(f"  ✗ {class_name}: {e}")
            all_exist = False
    
    return all_exist

def check_test_framework():
    """检查测试框架配置"""
    print("\n检查测试框架配置...")
    try:
        import pytest
        print("  ✓ pytest已安装")
    except ImportError:
        print("  ✗ pytest未安装")
        return False
    
    try:
        import hypothesis
        print("  ✓ hypothesis已安装")
    except ImportError:
        print("  ✗ hypothesis未安装")
        return False
    
    if Path('pytest.ini').exists():
        print("  ✓ pytest.ini配置文件存在")
    else:
        print("  ✗ pytest.ini配置文件不存在")
        return False
    
    if Path('tests/conftest.py').exists():
        print("  ✓ conftest.py配置文件存在")
    else:
        print("  ✗ conftest.py配置文件不存在")
        return False
    
    return True

def check_mlflow_setup():
    """检查MLflow配置"""
    print("\n检查MLflow配置...")
    try:
        import mlflow
        print("  ✓ mlflow已安装")
    except ImportError:
        print("  ✗ mlflow未安装")
        return False
    
    if Path('mlflow_config.py').exists():
        print("  ✓ mlflow_config.py存在")
    else:
        print("  ✗ mlflow_config.py不存在")
        return False
    
    # 检查MLflow目录
    if Path('mlruns').exists():
        print("  ✓ mlruns目录存在")
    else:
        print("  ℹ mlruns目录不存在(首次运行时会自动创建)")
    
    return True

def main():
    """主函数"""
    print("=" * 60)
    print("Task 1 验证: 建立项目结构和核心接口")
    print("=" * 60)
    
    results = []
    
    # 1. 检查目录结构
    results.append(("目录结构", check_directory_structure()))
    
    # 2. 检查核心文件
    results.append(("核心文件", check_core_files()))
    
    # 3. 检查数据类
    results.append(("数据类定义", check_data_classes()))
    
    # 4. 检查核心接口
    results.append(("核心接口类", check_core_interfaces()))
    
    # 5. 检查测试框架
    results.append(("测试框架", check_test_framework()))
    
    # 6. 检查MLflow
    results.append(("MLflow配置", check_mlflow_setup()))
    
    # 总结
    print("\n" + "=" * 60)
    print("验证总结")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ Task 1 所有验证项通过!")
        print("\n需求覆盖:")
        print("  ✓ 9.1 - 创建模块化的目录结构")
        print("  ✓ 9.2 - 定义核心数据类和接口")
        print("  ✓ 9.6 - 配置测试框架(pytest, hypothesis)")
        print("  ✓ 9.6 - 设置实验追踪系统(MLflow)")
        return 0
    else:
        print("✗ Task 1 部分验证项失败,请检查上述错误")
        return 1

if __name__ == '__main__':
    sys.exit(main())
