# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FusionMachine is a Python project for analyzing and optimizing neural network computation graphs. The project focuses on converting PyTorch models into NetworkX-based computation graphs, simplifying them, and extracting meaningful insights about model structure.

## Architecture

### Core Components

- **fusionmachine/core/graph.py**: Implements `NxComputationGraph` - a NetworkX-based computation graph that provides a lightweight, serializable alternative to torch.fx.Graph. Includes node creation, manipulation, and analysis capabilities.

- **fusionmachine/core/converter.py**: Contains conversion utilities from torch.fx graphs to NetworkX computation graphs. Key functions:
  - `trace_module()`: Symbolically traces PyTorch modules
  - `fx_to_computation_graph()`: Converts FX graphs to NetworkX format with enhanced metadata
  - `build_computation_graph()`: End-to-end pipeline from model card to computation graph
  - `simplify_computation_graph()`: Removes non-essential operations while preserving core computation

- **fusionmachine/model/model.py**: Defines the LLaMA model architecture including:
  - `ModelConfig`: Configuration dataclass for model parameters
  - `LLaMALayer`: Complete transformer layer implementation
  - `RotaryPositionEmbedding`: RoPE position encoding implementation

### Key Design Patterns

- **Graph Abstraction**: Uses NetworkX DiGraph as the underlying storage for computation graphs, providing access to NetworkX's rich graph algorithms
- **Node Serialization**: All node data is stored in a serializable format using `NodeRecord` dataclass
- **Automatic Edge Inference**: Edges are automatically created from node arguments rather than manually managed
- **Shape Propagation**: Uses torch.fx.passes.ShapeProp to propagate tensor shape information through the graph

## Common Development Tasks

### Running Tests

The project has one main test file:
```bash
python archeive/test_converter.py
```

This test demonstrates the complete pipeline of building and simplifying a computation graph from a LLaMA model configuration.

### Building Computation Graphs

To create a computation graph from a model configuration:

```python
from fusionmachine.core.converter import build_computation_graph

# Requires a model card JSON file with model configuration
graph, comp_graph = build_computation_graph(
    "path/to/model_card.json",
    batch_size=1,
    seq_len=4,
    dtype=torch.float32,
    device="cpu"
)
```

### Simplifying Graphs

To simplify a computation graph by removing non-essential operations:

```python
from fusionmachine.core.converter import simplify_computation_graph

simplified_graph = simplify_computation_graph(comp_graph)
```

This removes view operations (reshape, flatten, etc.) while preserving core mathematical operations.

### Dependencies

Core dependencies (from archeive/ref/H2-LLM-ISCA-2025/requirements.txt):
- `torch>=2.0.1`
- `networkx>=3.1`
- `numpy>=1.25.2`
- `matplotlib>=3.8.0`
- `tqdm>=4.66.1`

## Model Configuration

The project expects JSON model configuration files with these required fields:
- `hidden_size`: Hidden dimension size
- `intermediate_size`: FFN intermediate dimension
- `num_hidden_layers`: Number of transformer layers
- `num_attention_heads`: Number of attention heads
- `num_key_value_heads`: Number of KV heads (0 for MHA)
- `model_type`: Model architecture type ('llama', 'gpt', etc.)

## Important Notes

- The archeive/ directory contains deprecated code that should not be modified
- All new development should focus on the fusionmachine/ package
- The computation graph implementation prioritizes serializability and NetworkX ecosystem compatibility over exact torch.fx compatibility
- Shape propagation requires sample inputs for proper tensor metadata extraction