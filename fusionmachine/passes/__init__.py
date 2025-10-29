"""Passes framework for computation graph optimization"""

from fusionmachine.passes.base import Pass, PassManager
from fusionmachine.passes.matrix_fusion import MatrixFusionPass
from fusionmachine.passes.simplify import SimplifyGraphPass

__all__ = ["Pass", "PassManager", "MatrixFusionPass", "SimplifyGraphPass"]
