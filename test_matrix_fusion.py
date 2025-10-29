"""Test script for matrix fusion pass

This script tests the matrix fusion functionality:
1. Build computation graph from model card
2. Normalize and simplify the graph
3. Apply MatrixFusionPass to fuse matrices with shared inputs
4. Analyze fusion results

The test identifies matrices that share the same inputs and fuses them together.
"""

from pathlib import Path
import torch

from fusionmachine.core.converter import build_computation_graph, summarize_graph
from fusionmachine.core.graph import NxComputationGraph
from fusionmachine.passes.matrix_fusion import MatrixFusionPass


def print_graph_summary(graph: NxComputationGraph, title: str = "Graph Summary") -> None:
    """Print a summary of the computation graph."""
    print(f"\n{'=' * 80}")
    print(f"{title}")
    print(f"{'=' * 80}")
    print(f"Total nodes: {len(list(graph.nodes()))}")
    print(f"\nNode details:")
    print("-" * 80)

    for i, line in enumerate(summarize_graph(graph)):
        print(f"{i+1:3}. {line}")


def print_matrix_nodes(graph: NxComputationGraph, title: str = "Matrix Nodes") -> None:
    """Print detailed information about matrix operation nodes."""
    print(f"\n{'=' * 80}")
    print(f"{title}")
    print(f"{'=' * 80}")

    matrix_nodes = []
    for node_name in graph.nodes():
        record = graph.node_record(node_name)

        # Check if this is a matrix operation (2D+ output)
        op_type = getattr(record, 'op', None) or getattr(record, 'op_type', None)
        shape = getattr(record.metadata, 'shape', None) if hasattr(record, 'metadata') else None

        # Include both call operations and native matrix operations
        is_matrix_op = (
            (op_type in ("call_function", "call_method", "call_module") and shape and len(shape) >= 2) or
            (op_type in ("matmul",) and shape and len(shape) >= 2)
        )

        if is_matrix_op:
            matrix_nodes.append((node_name, record))

    print(f"Found {len(matrix_nodes)} matrix operation nodes:")
    print("-" * 80)

    for i, (node_name, record) in enumerate(matrix_nodes):
        predecessors = list(graph.predecessors(node_name))
        op_type = getattr(record, 'op', None) or getattr(record, 'op_type', None)
        target = getattr(record, 'target', op_type)
        print(f"\n{i+1:3}. Node: {node_name}")
        print(f"     Target: {target}")
        shape = getattr(record.metadata, 'shape', None) if hasattr(record, 'metadata') else None
        dtype = getattr(record.metadata, 'dtype', None) if hasattr(record, 'metadata') else None
        print(f"     Shape: {shape}")
        print(f"     Dtype: {dtype}")
        print(f"     Inputs ({len(predecessors)}): {predecessors}")


def analyze_fusion_groups(graph: NxComputationGraph) -> None:
    """Analyze potential fusion groups in the graph."""
    print(f"\n{'=' * 80}")
    print("FUSION GROUP ANALYSIS")
    print(f"{'=' * 80}")

    # Group matrix nodes by their inputs
    input_groups: dict[tuple[str, ...], list[str]] = {}

    for node_name in graph.nodes():
        record = graph.node_record(node_name)

        # Check if this is a matrix operation
        op_type = getattr(record, 'op', None) or getattr(record, 'op_type', None)
        shape = getattr(record.metadata, 'shape', None) if hasattr(record, 'metadata') else None

        # Include both call operations and native matrix operations
        is_matrix_op = (
            (op_type in ("call_function", "call_method", "call_module") and shape and len(shape) >= 2) or
            (op_type in ("matmul",) and shape and len(shape) >= 2)
        )

        if is_matrix_op:

            # Get data inputs
            predecessors = graph.predecessors(node_name)
            data_inputs = []
            for pred in predecessors:
                pred_record = graph.node_record(pred)
                pred_op_type = getattr(pred_record, 'op', None) or getattr(pred_record, 'op_type', None)
                if pred_op_type in ("placeholder", "call_function", "call_method", "call_module", "rmsnorm", "silu", "softmax", "vector_mul"):
                    data_inputs.append(pred)

            if data_inputs:
                inputs_key = tuple(sorted(data_inputs))
                if inputs_key not in input_groups:
                    input_groups[inputs_key] = []
                input_groups[inputs_key].append(node_name)

    # Show groups with 2+ matrices (potential fusion candidates)
    fusion_candidates = {inputs: nodes for inputs, nodes in input_groups.items() if len(nodes) >= 2}

    print(f"Total input groups: {len(input_groups)}")
    print(f"Fusion candidates (groups with >=2 matrices): {len(fusion_candidates)}")

    for i, (inputs, nodes) in enumerate(fusion_candidates.items()):
        print(f"\nFusion Group {i+1}:")
        print(f"  Shared inputs: {inputs}")
        print(f"  Matrices to fuse ({len(nodes)}):")
        for j, node in enumerate(nodes):
            record = graph.node_record(node)
            shape = getattr(record.metadata, 'shape', None) if hasattr(record, 'metadata') else None
            print(f"    {j+1}. {node} -> {shape}")



def test_matrix_fusion() -> None:
    """Test the matrix fusion pipeline."""

    # Find a model card file
    card_path = Path(__file__).parent / "archeive/model/model_cards/Meta-Llama-3-8B.json"

    if not card_path.exists():
        print(f"Error: Model card not found at {card_path}")
        print("Please provide a valid model card path.")
        return

    print(f"Using model card: {card_path}")

    # Step 1: Build simplified computation graph
    print("\n" + "=" * 80)
    print("STEP 1: Building Simplified Computation Graph")
    print("=" * 80)

    _, comp_graph = build_computation_graph(
        card_path,
        batch_size=1,
        seq_len=4,
        normalize=True,  # Convert torch ops to native ops
        simplify=True,   # Remove non-essential operations
    )

    print_graph_summary(comp_graph, "Simplified Graph (Before Fusion)")

    # Show matrix nodes before fusion
    print_matrix_nodes(comp_graph, "Matrix Nodes (Before Fusion)")

    # Analyze potential fusion groups
    # analyze_fusion_groups(comp_graph)

    # Step 2: Apply Matrix Fusion Pass
    print("\n" + "=" * 80)
    print("STEP 2: Applying Matrix Fusion Pass")
    print("=" * 80)

    # Create and run the matrix fusion pass
    fusion_pass = MatrixFusionPass(
        fusion_strategy="sequential",
        min_fusion_size=2,  # Only fuse groups with 2+ matrices
    )

    print(f"Matrix fusion pass configuration:")
    print(f"  Fusion strategy: {fusion_pass.fusion_strategy}")
    print(f"  Minimum fusion size: {fusion_pass.min_fusion_size}")

    modified = fusion_pass.run(comp_graph)

    print(f"\nFusion pass completed. Graph modified: {modified}")

    # Show fusion statistics
    print(f"\nFusion Statistics:")
    print(f"  Matrix nodes found: {fusion_pass._metadata.get('matrix_nodes_found', 0)}")
    print(f"  Fusion groups created: {fusion_pass._metadata.get('fusion_groups', 0)}")
    print(f"  Total nodes fused: {fusion_pass._metadata.get('total_fused_nodes', 0)}")

    # Step 3: Analyze fusion results
    print("\n" + "=" * 80)
    print("STEP 3: Analyzing Fusion Results")
    print("=" * 80)

    print_graph_summary(comp_graph, "Graph (After Fusion)")

    # Show matrix nodes after fusion
    print_matrix_nodes(comp_graph, "Matrix Nodes (After Fusion)")

    # Count fusion nodes
    fusion_nodes = []
    for node_name in comp_graph.nodes():
        record = comp_graph.node_record(node_name)
        if hasattr(record, 'target') and hasattr(record.target, '__class__'):
            if hasattr(record.target, '__class__') and 'FusionMatrix' in str(type(record.target)):
                fusion_nodes.append((node_name, record.target))

    print(f"\nFusion Nodes Created: {len(fusion_nodes)}")
    for i, (node_name, fusion_op) in enumerate(fusion_nodes):
        print(f"\nFusion Node {i+1}: {node_name}")
        print(f"  Shared inputs: {fusion_op.shared_inputs}")
        print(f"  Fused matrices: {fusion_op.get_matrix_count()}")
        print(f"  Fusion strategy: {fusion_op.fusion_strategy}")
        print(f"  Output nodes: {fusion_op.get_output_nodes()}")

    # Step 4: Summary
    print("\n" + "=" * 80)
    print("FUSION SUMMARY")
    print("=" * 80)

    if len(fusion_nodes) > 0:
        total_matrices_fused = sum(op.get_matrix_count() for _, op in fusion_nodes)
        print(f"✓ Successfully created {len(fusion_nodes)} fusion nodes")
        print(f"✓ Total matrices fused: {total_matrices_fused}")

        for i, (node_name, fusion_op) in enumerate(fusion_nodes):
            matrix_count = fusion_op.get_matrix_count()
            print(f"  Fusion {i+1}: {matrix_count} matrices with shared inputs {fusion_op.shared_inputs}")
    else:
        print("✗ No fusion nodes were created")


if __name__ == "__main__":
    test_matrix_fusion()