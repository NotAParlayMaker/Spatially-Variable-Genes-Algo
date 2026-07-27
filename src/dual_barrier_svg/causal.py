"""Exact finite causal-information ambiguity benchmark."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CausalAmbiguityInstance:
    utilities: np.ndarray  # compatible-model by action
    observational_signatures: np.ndarray
    true_model: int = 0

    @property
    def compatible_model_count(self) -> int:
        return int(self.utilities.shape[0])

    @property
    def observational_equivalence_gap(self) -> float:
        return float(np.ptp(self.observational_signatures, axis=0).max(initial=0))

    def identification_regret(self) -> tuple[int, float]:
        """Compute min_a max_M [max_b U_M(b)-U_M(a)] exactly."""
        regret = self.utilities.max(axis=1)[:, None] - self.utilities
        worst = regret.max(axis=0)
        action = int(np.argmin(worst))
        return action, float(worst[action])

    def interventional_regret(self, action: int) -> float:
        true = self.utilities[self.true_model]
        return float(true.max() - true[action])


def equivalent_pair(causal_ambiguity: float = 1.0) -> CausalAmbiguityInstance:
    """Two observationally identical models with opposing intervention rankings."""
    return CausalAmbiguityInstance(
        np.array([[1.0, 1.0 - causal_ambiguity], [1.0 - causal_ambiguity, 1.0]]),
        np.zeros((2, 2)),
    )
