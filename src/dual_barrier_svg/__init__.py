"""Public API for dual-barrier SVG discovery."""

from .benchmark import DualBarrierSimulator, PhaseTransitionAnalyzer
from .engine import (
    CausalRobustnessScorer,
    DualBarrierScorer,
    LinearCorrectionScorer,
    MoranIScorer,
    SpatialHardnessScorer,
)
from .evaluation import SVGPerformanceEvaluator, SVGVisualizer

__all__ = [
    "CausalRobustnessScorer", "DualBarrierScorer", "DualBarrierSimulator",
    "LinearCorrectionScorer", "MoranIScorer", "PhaseTransitionAnalyzer",
    "SVGPerformanceEvaluator", "SVGVisualizer", "SpatialHardnessScorer",
]
__version__ = "0.1.0"
