"""测试 Pass 框架和矩阵融合

创建一个简单的计算图，其中包含多个共享输入的矩阵运算，
然后使用 PassManager 和 MatrixFusionPass 进行优化。
"""

from fusionmachine.core.graph import NxComputationGraph
from fusionmachine.passes import MatrixFusionPass, PassManager


def create_test_graph() -> NxComputationGraph:
    """创建一个测试计算图

    图结构：
        x (placeholder) -> matmul1 -> add1 -> output
                        -> matmul2 -> add2 -> output
                        -> matmul3 -> add3 -> output

    其中 matmul1, matmul2, matmul3 共享输入 x，应该被融合。

    Returns:
        测试计算图
    """
    graph = NxComputationGraph()

    # 创建输入
    x = graph.placeholder("x", shape=(128, 512), dtype="float32")

    # 创建权重参数
    w1 = graph.get_attr("weight1", shape=(512, 256), dtype="float32")
    w2 = graph.get_attr("weight2", shape=(512, 256), dtype="float32")
    w3 = graph.get_attr("weight3", shape=(512, 256), dtype="float32")

    # 创建偏置
    b1 = graph.get_attr("bias1", shape=(256,), dtype="float32")
    b2 = graph.get_attr("bias2", shape=(256,), dtype="float32")
    b3 = graph.get_attr("bias3", shape=(256,), dtype="float32")

    # 三个矩阵乘法，都使用 x 作为输入
    matmul1 = graph.call_function(
        "matmul",
        args=(x.name, w1.name),
        name="matmul1",
        shape=(128, 256),
        dtype="float32",
    )

    matmul2 = graph.call_function(
        "matmul",
        args=(x.name, w2.name),
        name="matmul2",
        shape=(128, 256),
        dtype="float32",
    )

    matmul3 = graph.call_function(
        "matmul",
        args=(x.name, w3.name),
        name="matmul3",
        shape=(128, 256),
        dtype="float32",
    )

    # 添加偏置（向量运算）
    add1 = graph.call_function(
        "add",
        args=(matmul1.name, b1.name),
        name="add1",
        shape=(128, 256),
        dtype="float32",
    )

    add2 = graph.call_function(
        "add",
        args=(matmul2.name, b2.name),
        name="add2",
        shape=(128, 256),
        dtype="float32",
    )

    add3 = graph.call_function(
        "add",
        args=(matmul3.name, b3.name),
        name="add3",
        shape=(128, 256),
        dtype="float32",
    )

    # 创建输出
    graph.output((add1.name, add2.name, add3.name))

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
    print(f"\nNodes:")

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
    print("Testing Pass Framework and Matrix Fusion")
    print("=" * 60)

    # 1. 创建测试图
    print("\n[1] Creating test graph...")
    graph = create_test_graph()
    print_graph_info(graph, "Original Graph")

    # 2. 创建 MatrixFusionPass
    print("\n[2] Creating MatrixFusionPass...")
    matrix_fusion = MatrixFusionPass(
        fusion_strategy="sequential",
        min_fusion_size=2,
    )

    # 3. 创建 PassManager 并添加 pass
    print("\n[3] Creating PassManager...")
    manager = PassManager(verbose=True)
    manager.add_pass(matrix_fusion)

    # 4. 运行 pass
    print("\n[4] Running passes...")
    stats = manager.run(graph, mode="sequential")

    # 5. 打印优化后的图
    print_graph_info(graph, "Optimized Graph")

    # 6. 打印统计信息
    print("\n" + "=" * 60)
    print("Optimization Statistics")
    print("=" * 60)
    print(f"Graph modified: {stats['modified']}")
    print(f"Iterations: {stats['iterations']}")
    print("\nPass executions:")
    for pass_name, info in stats["pass_executions"].items():
        print(f"  {pass_name}:")
        print(f"    Modified: {info['modified']}")
        print(f"    Metadata: {info['metadata']}")

    # 7. 检查融合节点
    print("\n" + "=" * 60)
    print("Fusion Details")
    print("=" * 60)

    for node_name in graph.nodes():
        record = graph.node_record(node_name)
        if "fusion_info" in record.meta:
            print(f"\nFusion node: {node_name}")
            print(f"Fusion info: {record.meta['fusion_info']}")

    print("\n" + "=" * 60)
    print("Test completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
