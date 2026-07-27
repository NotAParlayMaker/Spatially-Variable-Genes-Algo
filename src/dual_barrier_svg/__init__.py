"""Public API for dual-barrier SVG discovery."""

from .benchmark import DualBarrierSimulator, PhaseTransitionAnalyzer
from .engine import (
    CausalRobustnessScorer,
    DualBarrierScorer,
    LinearCorrectionScorer,
    MoranIScorer,
    SpatialHardnessScorer,
    SpatialAssociationScorer,
    ConfounderSensitivityScorer,
    LinearResidualSensitivityScorer,
    SpatialSensitivityPipeline,
)
from .computational import SelectionInstance, SolverResult, bounded_select, exact_select
from .causal import CausalAmbiguityInstance, equivalent_pair
from .oracle import PolicyResult, four_policy_experiment
from .evaluation import SVGPerformanceEvaluator, SVGVisualizer

__all__ = [
    "CausalRobustnessScorer",
    "DualBarrierScorer",
    "DualBarrierSimulator",
    "LinearCorrectionScorer",
    "MoranIScorer",
    "PhaseTransitionAnalyzer",
    "SVGPerformanceEvaluator",
    "SVGVisualizer",
    "SpatialHardnessScorer",
    "SpatialAssociationScorer",
    "ConfounderSensitivityScorer",
    "LinearResidualSensitivityScorer",
    "SpatialSensitivityPipeline",
    "SelectionInstance",
    "SolverResult",
    "bounded_select",
    "exact_select",
    "CausalAmbiguityInstance",
    "equivalent_pair",
    "PolicyResult",
    "four_policy_experiment",
]
__version__ = "0.2.0"
