"""演示数据加载和缓存功能"""

from pathlib import Path
import time
from src.data.data_loader import DataLoader, load_user_behavior_data

DATA_FILE = Path('UserBehavior.csv')
if not DATA_FILE.exists():
    DATA_FILE = Path('data/UserBehavior_sample.csv')

def main():
    print("=" * 80)
    print("淘宝用户行为数据加载演示")
    print("=" * 80)
    
    # 创建数据加载器
    loader = DataLoader(cache_dir='./cache')
    
    # 演示1: 加载小样本数据(不使用缓存)
    print("\n【演示1】加载前1000行数据(不使用缓存)")
    print("-" * 80)
    start_time = time.time()
    df_sample = loader.load_csv(str(DATA_FILE), use_cache=False, nrows=1000)
    load_time = time.time() - start_time
    print(f"加载时间: {load_time:.2f}秒")
    print(f"数据形状: {df_sample.shape}")
    print(f"\n前5行数据:")
    print(df_sample.head())
    
    # 演示2: 第一次加载数据(创建缓存)
    print("\n\n【演示2】第一次加载10000行数据(创建缓存)")
    print("-" * 80)
    start_time = time.time()
    df1 = loader.load_csv(str(DATA_FILE), use_cache=True, nrows=10000)
    load_time1 = time.time() - start_time
    print(f"加载时间: {load_time1:.2f}秒")
    print(f"数据形状: {df1.shape}")
    
    # 演示3: 第二次加载相同数据(从缓存)
    print("\n\n【演示3】第二次加载相同数据(从缓存)")
    print("-" * 80)
    start_time = time.time()
    df2 = loader.load_csv(str(DATA_FILE), use_cache=True, nrows=10000)
    load_time2 = time.time() - start_time
    print(f"加载时间: {load_time2:.2f}秒")
    print(f"数据形状: {df2.shape}")
    print(f"加速比: {load_time1/load_time2:.2f}x")
    
    # 演示4: 查看缓存信息
    print("\n\n【演示4】缓存信息")
    print("-" * 80)
    cache_info = loader.get_cache_info()
    print(f"缓存目录: {cache_info['cache_dir']}")
    print(f"缓存文件数: {cache_info['num_files']}")
    print(f"缓存总大小: {cache_info['total_size_mb']:.2f} MB")
    print(f"缓存文件列表:")
    for file in cache_info['files']:
        print(f"  - {file}")
    
    # 演示5: 加载Parquet格式
    print("\n\n【演示5】加载Parquet格式数据")
    print("-" * 80)
    parquet_files = list(loader.cache_dir.glob("*.parquet"))
    if parquet_files:
        parquet_file = parquet_files[0]
        start_time = time.time()
        df_parquet = loader.load_parquet(str(parquet_file))
        load_time = time.time() - start_time
        print(f"文件: {parquet_file.name}")
        print(f"加载时间: {load_time:.2f}秒")
        print(f"数据形状: {df_parquet.shape}")
    
    # 演示6: 使用便捷函数加载数据
    print("\n\n【演示6】使用便捷函数加载数据")
    print("-" * 80)
    df_convenient = load_user_behavior_data(
        file_path=str(DATA_FILE),
        use_cache=True,
        nrows=5000
    )
    print(f"数据形状: {df_convenient.shape}")
    
    # 演示7: 数据统计信息
    print("\n\n【演示7】数据统计信息")
    print("-" * 80)
    print(f"唯一用户数: {df_convenient['user_id'].nunique():,}")
    print(f"唯一商品数: {df_convenient['item_id'].nunique():,}")
    print(f"唯一类目数: {df_convenient['category_id'].nunique():,}")
    print(f"\n行为类型分布:")
    print(df_convenient['behavior_type'].value_counts())
    print(f"\n时间范围:")
    print(f"  开始: {df_convenient['timestamp'].min()}")
    print(f"  结束: {df_convenient['timestamp'].max()}")
    
    print("\n" + "=" * 80)
    print("演示完成!")
    print("=" * 80)

if __name__ == '__main__':
    main()
