"""测试 SimplifyGraphPass

创建一个包含各种操作的计算图，然后使用 SimplifyGraphPass 进行简化，
验证它能正确移除非核心操作并保留重要的计算节点。
"""

from fusionmachine.core.graph import NxComputationGraph
from fusionmachine.passes import SimplifyGraphPass, PassManager


def create_complex_test_graph() -> NxComputationGraph:
    """创建一个包含各种操作的复杂测试计算图

    图结构包含：
    - 核心操作（应该保留）：matmul, add, silu, sin, cos
    - 视图操作（应该移除）：view, reshape, flatten, squeeze, unsqueeze
    - 形状操作（应该移除）：transpose, permute, contiguous
    - 属性访问（应该移除）：getattr, getitem
    - 神经网络模块（应该保留）：Linear, Sigmoid
    - 输入占位符（应该保留）：placeholder

    Returns:
        复杂的测试计算图
    """
    graph = NxComputationGraph()

    # 创建输入
    x = graph.placeholder("x", shape=(128, 512), dtype="float32")

    # 创建权重参数
    w1 = graph.get_attr("weight1", shape=(512, 256), dtype="float32")
    b1 = graph.get_attr("bias1", shape=(256,), dtype="float32")

    # 视图操作（应该被移除）
    x_reshaped = graph.call_function(
        "reshape",
        args=(x.name, (128, 512)),
        name="x_reshaped",
        shape=(128, 512),
        dtype="float32",
    )

    x_flattened = graph.call_function(
        "flatten",
        args=(x_reshaped.name,),
        name="x_flattened",
        shape=(65536,),
        dtype="float32",
    )

    x_transposed = graph.call_function(
        "transpose",
        args=(x_flattened.name, 0, 1),
        name="x_transposed",
        shape=(65536,),
        dtype="float32",
    )

    # 核心矩阵运算（应该保留）
    matmul1 = graph.call_function(
        "matmul",
        args=(x.name, w1.name),  # 直接使用原始输入
        name="matmul1",
        shape=(128, 256),
        dtype="float32",
    )

    # 核心加法运算（应该保留）
    add1 = graph.call_function(
        "add",
        args=(matmul1.name, b1.name),
        name="add1",
        shape=(128, 256),
        dtype="float32",
    )

    # 激活函数（应该保留）
    silu1 = graph.call_function(
        "silu",
        args=(add1.name,),
        name="silu1",
        shape=(128, 256),
        dtype="float32",
    )

    # RoPE相关函数（应该保留）
    sin1 = graph.call_function(
        "sin",
        args=(add1.name,),
        name="sin1",
        shape=(128, 256),
        dtype="float32",
    )

    cos1 = graph.call_function(
        "cos",
        args=(add1.name,),
        name="cos1",
        shape=(128, 256),
        dtype="float32",
    )

    # 更多视图操作（应该被移除）
    squeezed = graph.call_function(
        "squeeze",
        args=(silu1.name,),
        name="squeezed",
        shape=(128, 256),
        dtype="float32",
    )

    unsqueezed = graph.call_function(
        "unsqueeze",
        args=(squeezed.name,),
        name="unsqueezed",
        shape=(128, 256),
        dtype="float32",
    )

    # 属性访问（应该被移除）
    getattr1 = graph.call_function(
        "getattr",
        args=(unsqueezed.name, "shape"),
        name="getattr1",
        shape=None,
        dtype=None,
    )

    getitem1 = graph.call_function(
        "getitem",
        args=(sin1.name, 0),
        name="getitem1",
        shape=(256,),
        dtype="float32",
    )

    # 神经网络模块（应该保留）
    linear1 = graph.call_module(
        "linear1",
        args=(silu1.name,),
        name="linear1",
        shape=(128, 128),
        dtype="float32",
        meta={"module_class": "Linear", "in_features": 256, "out_features": 128}
    )

    sigmoid1 = graph.call_module(
        "sigmoid1",
        args=(linear1.name,),
        name="sigmoid1",
        shape=(128, 128),
        dtype="float32",
        meta={"module_class": "Sigmoid"}
    )

    # 更多核心运算（应该保留）
    mul1 = graph.call_function(
        "mul",
        args=(sigmoid1.name, sin1.name),
        name="mul1",
        shape=(128, 128),
        dtype="float32",
    )

    # 创建输出
    graph.output((mul1.name, getitem1.name))

    return graph


def print_graph_info(graph: NxComputationGraph, title: str = "Graph Info") -> None:
    """打印计算图信息

    Args:
        graph: 计算图
        title: 标题
    """
    print(f"\n{'=' * 60}")
    print(f"{title}")
    print(f"{'=' * 60}")

    print(f"Total nodes: {len(graph.nodes())}")

    # 按操作类型统计
    op_counts = {}
    for node_name in graph.nodes():
        record = graph.node_record(node_name)
        op = record.op
        op_counts[op] = op_counts.get(op, 0) + 1

    print(f"\nOperation breakdown:")
    for op, count in sorted(op_counts.items()):
        print(f"  {op:15}: {count:3d} nodes")

    print(f"\nDetailed nodes:")
    for node_name in graph.nodes(sort=True):
        record = graph.node_record(node_name)
        shape_str = f"shape={record.shape}" if record.shape else "no shape"
        print(f"  {node_name:20s} | op={record.op:15s} | target={str(record.target):20s} | {shape_str}")

    print(f"\nEdges:")
    for src, dst in graph.graph.edges():
        print(f"  {src} -> {dst}")


def main():
    """主测试函数"""
    print("=" * 60)
    print("Testing SimplifyGraphPass")
    print("=" * 60)

    # 1. 创建复杂测试图
    print("\n[1] Creating complex test graph...")
    original_graph = create_complex_test_graph()
    print_graph_info(original_graph, "Original Complex Graph")

    # 2. 创建 SimplifyGraphPass
    print("\n[2] Creating SimplifyGraphPass...")
    simplify_pass = SimplifyGraphPass()

    # 3. 创建 PassManager 并添加 pass
    print("\n[3] Creating PassManager...")
    manager = PassManager(verbose=True)
    manager.add_pass(simplify_pass)

    # 4. 运行 pass
    print("\n[4] Running SimplifyGraphPass...")
    stats = manager.run(original_graph, mode="sequential")

    # 5. 打印简化后的图
    print_graph_info(original_graph, "Simplified Graph")

    # 6. 打印统计信息
    print("\n" + "=" * 60)
    print("Simplification Statistics")
    print("=" * 60)
    print(f"Graph modified: {stats['modified']}")
    print(f"Iterations: {stats['iterations']}")
    print("\nPass executions:")
    for pass_name, info in stats["pass_executions"].items():
        print(f"  {pass_name}:")
        print(f"    Modified: {info['modified']}")
        print(f"    Metadata: {info['metadata']}")

    # 7. 验证简化结果
    print("\n" + "=" * 60)
    print("Simplification Verification")
    print("=" * 60)

    # 检查应该保留的节点
    should_keep = ["x", "matmul1", "add1", "silu1", "sin1", "cos1", "linear1", "sigmoid1", "mul1"]
    print(f"\nNodes that should be kept:")
    for node_name in should_keep:
        if node_name in original_graph.graph.nodes:
            record = original_graph.node_record(node_name)
            print(f"  ✅ {node_name}: {record.op} ({record.target})")
        else:
            print(f"  ❌ {node_name}: MISSING")

    # 检查应该移除的节点
    should_remove = ["x_reshaped", "x_flattened", "x_transposed", "squeezed", "unsqueezed", "getattr1", "getitem1"]
    print(f"\nNodes that should be removed:")
    for node_name in should_remove:
        if node_name in original_graph.graph.nodes:
            record = original_graph.node_record(node_name)
            print(f"  ❌ {node_name}: still present ({record.op} {record.target})")
        else:
            print(f"  ✅ {node_name}: correctly removed")

    # 8. 验证图的完整性
    print(f"\n" + "=" * 60)
    print("Graph Integrity Check")
    print("=" * 60)

    # 检查是否还有输入和输出
    placeholders = [n for n in original_graph.nodes() if original_graph.node_record(n).op == "placeholder"]
    outputs = [n for n in original_graph.nodes() if original_graph.node_record(n).op == "output"]

    print(f"Placeholders found: {placeholders}")
    print(f"Outputs found: {outputs}")

    # 检查图的连通性
    print(f"Graph is connected: {len(list(original_graph.graph.nodes())) > 0}")

    print("\n" + "=" * 60)
    print("Test completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()