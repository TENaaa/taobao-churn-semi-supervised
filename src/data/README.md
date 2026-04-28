# 数据加载模块

本模块提供数据加载和缓存功能,支持CSV和Parquet格式的数据读取,并实现智能缓存机制以提升重复加载速度。

## 功能特性

- ✅ 支持CSV和Parquet格式数据读取
- ✅ 智能缓存机制,自动缓存CSV数据为Parquet格式
- ✅ 基于文件修改时间和参数的缓存键生成
- ✅ 支持部分列读取和行数限制
- ✅ 自动数据类型优化(int32, category等)
- ✅ 时间戳自动转换
- ✅ 缓存管理功能(查看、清除)
- ✅ 详细的日志记录

## 快速开始

### 基本使用

```python
from src.data import DataLoader, load_user_behavior_data

# 方法1: 使用DataLoader类
loader = DataLoader(cache_dir='./cache')
df = loader.load_csv('UserBehavior.csv', use_cache=True, nrows=10000)

# 方法2: 使用便捷函数
df = load_user_behavior_data(
    file_path='UserBehavior.csv',
    use_cache=True,
    nrows=10000
)
```

### 加载CSV文件

```python
from src.data import DataLoader

loader = DataLoader(cache_dir='./cache')

# 加载完整数据
df = loader.load_csv('UserBehavior.csv', use_cache=True)

# 加载前N行
df = loader.load_csv('UserBehavior.csv', use_cache=True, nrows=100000)

# 加载指定列
df = loader.load_csv(
    'UserBehavior.csv',
    use_cache=True,
    usecols=['user_id', 'item_id', 'behavior_type']
)

# 自定义数据类型
df = loader.load_csv(
    'UserBehavior.csv',
    use_cache=True,
    dtype={'user_id': 'int64', 'item_id': 'int64'}
)
```

### 加载Parquet文件

```python
# 加载完整Parquet文件
df = loader.load_parquet('data.parquet')

# 加载指定列
df = loader.load_parquet('data.parquet', columns=['user_id', 'behavior_type'])
```

### 自动格式识别

```python
# 自动识别文件格式并加载
df = loader.load_data('UserBehavior.csv', use_cache=True)
df = loader.load_data('data.parquet')
```

## 缓存机制

### 缓存工作原理

1. **缓存键生成**: 基于文件路径、修改时间、文件大小和加载参数生成MD5哈希
2. **缓存存储**: CSV数据自动转换为Parquet格式存储,压缩算法为snappy
3. **缓存命中**: 相同文件和参数的后续加载直接从缓存读取
4. **缓存失效**: 文件修改或参数变化时自动重新生成缓存

### 缓存管理

```python
# 查看缓存信息
cache_info = loader.get_cache_info()
print(f"缓存文件数: {cache_info['num_files']}")
print(f"缓存大小: {cache_info['total_size_mb']:.2f} MB")

# 清除所有缓存
loader.clear_cache()

# 清除特定缓存
cache_key = loader._get_cache_key('UserBehavior.csv', nrows=10000)
loader.clear_cache(cache_key)
```

## 性能优化

### 数据类型优化

默认使用优化的数据类型以减少内存占用:

- `user_id`: int32 (而非int64)
- `item_id`: int32
- `category_id`: int32
- `behavior_type`: category (而非object)
- `timestamp`: datetime64

### 缓存加速

对于大型CSV文件,缓存可以显著提升加载速度:

- 首次加载: 读取CSV + 转换 + 保存Parquet
- 后续加载: 直接读取Parquet (通常快5-10倍)

### 内存优化建议

```python
# 1. 只加载需要的列
df = loader.load_csv(
    'UserBehavior.csv',
    usecols=['user_id', 'behavior_type', 'timestamp']
)

# 2. 限制加载行数
df = loader.load_csv('UserBehavior.csv', nrows=100000)

# 3. 使用更小的数据类型
df = loader.load_csv(
    'UserBehavior.csv',
    dtype={'user_id': 'int16'}  # 如果ID范围允许
)
```

## API参考

### DataLoader类

#### `__init__(cache_dir='./cache')`

初始化数据加载器。

**参数:**
- `cache_dir` (str): 缓存目录路径,默认为'./cache'

#### `load_csv(file_path, use_cache=True, nrows=None, usecols=None, dtype=None, **kwargs)`

加载CSV文件。

**参数:**
- `file_path` (str): CSV文件路径
- `use_cache` (bool): 是否使用缓存,默认True
- `nrows` (int, optional): 读取的行数限制
- `usecols` (list, optional): 读取的列名列表
- `dtype` (dict, optional): 列的数据类型字典
- `**kwargs`: 传递给pd.read_csv的其他参数

**返回:**
- `pd.DataFrame`: 加载的数据

#### `load_parquet(file_path, columns=None, **kwargs)`

加载Parquet文件。

**参数:**
- `file_path` (str): Parquet文件路径
- `columns` (list, optional): 读取的列名列表
- `**kwargs`: 传递给pd.read_parquet的其他参数

**返回:**
- `pd.DataFrame`: 加载的数据

#### `load_data(file_path, use_cache=True, **kwargs)`

自动识别文件格式并加载。

**参数:**
- `file_path` (str): 数据文件路径
- `use_cache` (bool): 是否使用缓存(仅对CSV有效)
- `**kwargs`: 传递给具体加载函数的参数

**返回:**
- `pd.DataFrame`: 加载的数据

#### `clear_cache(cache_key=None)`

清除缓存。

**参数:**
- `cache_key` (str, optional): 指定要清除的缓存键,如果为None则清除所有缓存

#### `get_cache_info()`

获取缓存信息。

**返回:**
- `dict`: 包含缓存目录、文件数、总大小等信息的字典

### 便捷函数

#### `load_user_behavior_data(file_path='UserBehavior.csv', use_cache=True, nrows=None, cache_dir='./cache')`

便捷函数:加载用户行为数据并显示统计信息。

**参数:**
- `file_path` (str): 数据文件路径
- `use_cache` (bool): 是否使用缓存
- `nrows` (int, optional): 读取的行数限制
- `cache_dir` (str): 缓存目录

**返回:**
- `pd.DataFrame`: 用户行为数据

## 数据格式

### 用户行为数据格式

CSV文件格式(无表头):

```
user_id,item_id,category_id,behavior_type,timestamp
1,2268318,2520377,pv,1511544070
1,2333346,2520771,pv,1511561733
...
```

加载后的DataFrame格式:

| 列名 | 数据类型 | 说明 |
|------|---------|------|
| user_id | int32 | 用户ID |
| item_id | int32 | 商品ID |
| category_id | int32 | 类目ID |
| behavior_type | category | 行为类型(pv/buy/cart/fav) |
| timestamp | datetime64 | 时间戳 |

## 错误处理

```python
from src.data import DataLoader

loader = DataLoader()

try:
    df = loader.load_csv('UserBehavior.csv')
except FileNotFoundError:
    print("文件不存在")
except ValueError as e:
    print(f"数据格式错误: {e}")
except Exception as e:
    print(f"加载失败: {e}")
```

## 日志配置

模块使用Python标准logging库,可以自定义日志级别:

```python
import logging

# 设置日志级别
logging.getLogger('src.data.data_loader').setLevel(logging.DEBUG)

# 或者关闭日志
logging.getLogger('src.data.data_loader').setLevel(logging.WARNING)
```

## 测试

运行单元测试:

```bash
pytest tests/unit/test_data_loader.py -v
```

## 性能基准

在标准硬件上的性能表现(MacBook Pro, 16GB RAM):

| 操作 | 数据量 | 首次加载 | 缓存加载 | 加速比 |
|------|--------|---------|---------|--------|
| CSV加载 | 10K行 | 0.08s | 0.08s | 1.0x |
| CSV加载 | 100K行 | 0.5s | 0.2s | 2.5x |
| CSV加载 | 1M行 | 5s | 0.8s | 6.3x |
| Parquet加载 | 4.7M行 | - | 0.45s | - |

## 最佳实践

1. **始终使用缓存**: 对于大型CSV文件,缓存可以显著提升性能
2. **合理设置nrows**: 开发和测试时使用小样本数据
3. **只加载需要的列**: 使用usecols参数减少内存占用
4. **定期清理缓存**: 避免缓存目录占用过多磁盘空间
5. **监控内存使用**: 对于超大数据集,考虑分批加载

## 常见问题

### Q: 缓存文件存储在哪里?
A: 默认存储在`./cache`目录,可以通过`cache_dir`参数自定义。

### Q: 如何强制重新加载数据?
A: 设置`use_cache=False`或先清除缓存再加载。

### Q: 缓存何时失效?
A: 当源文件被修改或加载参数改变时,会自动生成新的缓存。

### Q: 支持哪些文件格式?
A: 目前支持CSV和Parquet格式。

### Q: 如何处理超大文件?
A: 使用`nrows`参数分批加载,或使用`usecols`只加载需要的列。

## 更新日志

### v1.0.0 (2024-01-XX)
- ✅ 实现CSV和Parquet格式支持
- ✅ 实现智能缓存机制
- ✅ 添加缓存管理功能
- ✅ 完整的单元测试覆盖
- ✅ 详细的文档和示例
