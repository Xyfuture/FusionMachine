"""SimplifyGraphPass 使用示例

展示如何使用新的 SimplifyGraphPass 来简化计算图。
"""

from fusionmachine.core.graph import NxComputationGraph
from fusionmachine.passes import SimplifyGraphPass, PassManager


def create_sample_graph() -> NxComputationGraph:
    """创建一个示例计算图，包含各种操作类型"""
    graph = NxComputationGraph()

    # 输入
    x = graph.placeholder("input", shape=(32, 64), dtype="float32")

    # 参数
    weight = graph.get_attr("weight", shape=(64, 128), dtype="float32")
    bias = graph.get_attr("bias", shape=(128,), dtype="float32")

    # 一些视图操作（会被移除）
    reshaped = graph.call_function("reshape", args=(x.name, (32, 64)), name="reshape", shape=(32, 64), dtype="float32")
    transposed = graph.call_function("transpose", args=(reshaped.name, 0, 1), name="transpose", shape=(64, 32), dtype="float32")

    # 核心操作（会保留）
    matmul = graph.call_function("matmul", args=(x.name, weight.name), name="matmul", shape=(32, 128), dtype="float32")
    add = graph.call_function("add", args=(matmul.name, bias.name), name="add", shape=(32, 128), dtype="float32")
    relu = graph.call_function("relu", args=(add.name,), name="relu", shape=(32, 128), dtype="float32")

    # 输出
    graph.output((relu.name,))

    return graph


def main():
    """主函数"""
    print("SimplifyGraphPass 使用示例")
    print("=" * 50)

    # 创建示例图
    graph = create_sample_graph()

    print(f"原始图节点数: {len(graph.nodes())}")
    print("原始图节点:")
    for node in graph.nodes():
        print(f"  - {node}")

    # 使用 SimplifyGraphPass
    simplify_pass = SimplifyGraphPass()
    manager = PassManager()
    manager.add_pass(simplify_pass)

    # 运行简化
    stats = manager.run(graph)

    print(f"\n简化后图节点数: {len(graph.nodes())}")
    print("简化后图节点:")
    for node in graph.nodes():
        print(f"  - {node}")

    print(f"\n统计信息:")
    print(f"  图被修改: {stats['modified']}")
    print(f"  移除的节点数: {stats['pass_executions']['SimplifyGraph']['metadata']['nodes_removed']}")
    print(f"  节点减少率: {stats['pass_executions']['SimplifyGraph']['metadata']['nodes_removed'] / stats['pass_executions']['SimplifyGraph']['metadata']['original_node_count'] * 100:.1f}%")


if __name__ == "__main__":
    main()