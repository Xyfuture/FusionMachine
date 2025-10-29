# Pass 框架使用文档

## 概述

FusionMachine 的 Pass 框架提供了一套完整的计算图优化基础设施，支持编写、组合和执行各种图优化 pass。

## 核心组件

### 1. Pass 基类 (`fusionmachine.passes.Pass`)

所有优化 pass 的抽象基类。自定义 pass 需要继承此类并实现 `run` 方法。

```python
from fusionmachine.passes import Pass
from fusionmachine.core.graph import NxComputationGraph

class MyCustomPass(Pass):
    def __init__(self, **kwargs):
        super().__init__(name="MyPass", description="My custom optimization")
        # 初始化 pass 参数

    def run(self, graph: NxComputationGraph) -> bool:
        # 实现优化逻辑
        # 返回 True 如果图被修改，False 否则
        modified = False
        # ... 优化逻辑 ...
        return modified
```

### 2. PassManager (`fusionmachine.passes.PassManager`)

管理和执行多个 pass 的管理器，支持两种执行模式：

- **sequential**: 顺序执行所有 pass 一次
- **iterative**: 迭代执行直到图不再变化或达到最大迭代次数

```python
from fusionmachine.passes import PassManager

manager = PassManager(verbose=True, max_iterations=10)
manager.add_pass(pass1)
manager.add_pass(pass2)

# 顺序执行
stats = manager.run(graph, mode="sequential")

# 或迭代执行直到收敛
stats = manager.run(graph, mode="iterative")
```

### 3. FusionMatrix (`fusionmachine.ops.FusionMatrix`)

表示融合后的矩阵运算的特殊操作节点，记录：
- 共享的输入节点
- 融合的矩阵信息（包括最晚开工时间）
- 融合策略（sequential 或 interleaved）

## 矩阵融合 Pass

### MatrixFusionPass

识别并融合共享相同输入的矩阵运算，使用最晚开工时间（Latest Start Time）算法优化执行顺序。

#### 工作原理

1. **识别矩阵运算**: 根据以下条件识别：
   - 是 `call_function`、`call_method` 或 `call_module` 节点
   - 输出形状是 2D 及以上
   - 不是纯 reshape/view 操作

2. **分组**: 将共享相同输入的矩阵运算分组

3. **计算最晚开工时间**: 使用关键路径方法（CPM）：
   - 矩阵运算（2D+张量）：执行时间 = 1
   - 向量运算（1D 或标量）：执行时间 = 0
   - 正向计算最早开始时间
   - 反向计算最晚开工时间

4. **融合和排序**:
   - 按最晚开工时间排序（早的先执行）
   - 时间相同的可以交错执行（interleaved 模式）

5. **图改写**:
   - 创建 `FusionMatrix` 节点
   - 创建 `getitem` 节点提取各个输出
   - 重定向所有使用到新节点
   - 删除原始节点

#### 使用示例

```python
from fusionmachine.core.graph import NxComputationGraph
from fusionmachine.passes import MatrixFusionPass, PassManager

# 创建图
graph = NxComputationGraph()
# ... 构建图 ...

# 创建矩阵融合 pass
fusion_pass = MatrixFusionPass(
    fusion_strategy="sequential",  # 或 "interleaved"
    min_fusion_size=2,  # 最小融合大小
)

# 使用 PassManager 执行
manager = PassManager(verbose=True)
manager.add_pass(fusion_pass)
stats = manager.run(graph)

# 查看统计信息
print(f"Modified: {stats['modified']}")
print(f"Fusion groups: {stats['pass_executions']['MatrixFusion']['metadata']['fusion_groups']}")
```

#### 参数说明

- `fusion_strategy`: 融合策略
  - `"sequential"`: 严格按最晚开工时间顺序执行
  - `"interleaved"`: 相同时间的矩阵交错执行

- `min_fusion_size`: 最小融合大小，少于此数量的组不会被融合

## 完整示例

见 `test_pass_framework.py` 文件，展示了：
1. 如何创建包含共享输入矩阵运算的测试图
2. 如何使用 MatrixFusionPass 进行优化
3. 如何查看优化结果和统计信息

## 扩展框架

### 编写自定义 Pass

1. 继承 `Pass` 基类
2. 实现 `run(graph: NxComputationGraph) -> bool` 方法
3. 使用 `self._metadata` 记录统计信息
4. 返回 `True` 表示图被修改，`False` 表示未修改

```python
class DeadCodeEliminationPass(Pass):
    def __init__(self):
        super().__init__(
            name="DeadCodeElimination",
            description="Remove unused nodes"
        )

    def run(self, graph: NxComputationGraph) -> bool:
        removed_count = 0

        # 找到所有没有后继的非输出节点
        for node_name in list(graph.nodes()):
            record = graph.node_record(node_name)
            if record.op != "output" and not graph.successors(node_name):
                graph.remove_node(node_name, safe=False)
                removed_count += 1

        self._metadata["removed_nodes"] = removed_count
        return removed_count > 0
```

### 组合多个 Pass

```python
manager = PassManager(verbose=True)
manager.add_pass(MatrixFusionPass())
manager.add_pass(DeadCodeEliminationPass())
manager.add_pass(ConstantFoldingPass())

# 迭代执行直到收敛
stats = manager.run(graph, mode="iterative")
```

## 设计考虑

1. **无状态设计**: Pass 应该是无状态的，可以重复使用
2. **元数据收集**: 使用 `_metadata` 字典记录优化统计信息
3. **返回值语义**: `run()` 方法必须正确返回图是否被修改
4. **安全性**: 图改写时注意保持图的一致性和正确性
5. **可组合性**: Pass 应该可以任意组合和迭代执行

## 目录结构

```
fusionmachine/
├── passes/
│   ├── __init__.py          # Pass, PassManager, MatrixFusionPass
│   ├── base.py              # Pass 基类和 PassManager 实现
│   └── matrix_fusion.py     # 矩阵融合 pass 实现
├── ops/
│   ├── __init__.py          # FusionMatrix, MatrixFusionInfo
│   └── fusionmatrix.py      # FusionMatrix 操作定义
└── core/
    └── graph.py             # NxComputationGraph 实现
```
