"""Operations for FusionMachine"""

# Base classes
from fusionmachine.ops.base import Op, OpMetadata

# Native operations
from fusionmachine.ops.native import (
    NATIVE_OPS,
    MatMulOp,
    RMSNormOp,
    SiLUOp,
    SoftmaxOp,
    VectorAddOp,
    VectorDotOp,
)

# Torch compatibility layer
from fusionmachine.ops.torch_compat import (
    TorchCallFunctionOp,
    TorchCallMethodOp,
    TorchCallModuleOp,
    TorchFxOp,
    TorchGetAttrOp,
    TorchOutputOp,
    TorchPlaceholderOp,
    TorchRootOp,
    create_torch_op_from_fx,
)

# Fusion operations
from fusionmachine.ops.fusionmatrix import FusionMatrix, FusionMatrixOp, MatrixFusionInfo

__all__ = [
    # Base
    "Op",
    "OpMetadata",
    # Native ops
    "MatMulOp",
    "VectorAddOp",
    "VectorDotOp",
    "SiLUOp",
    "SoftmaxOp",
    "RMSNormOp",
    "NATIVE_OPS",
    # Torch.fx compat
    "TorchFxOp",
    "TorchPlaceholderOp",
    "TorchCallFunctionOp",
    "TorchCallMethodOp",
    "TorchCallModuleOp",
    "TorchGetAttrOp",
    "TorchOutputOp",
    "TorchRootOp",
    "create_torch_op_from_fx",
    # Fusion
    "FusionMatrix",
    "FusionMatrixOp",
    "MatrixFusionInfo",
]

