"""Four-policy experiment separating search and causal-information limitations."""

from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .causal import CausalAmbiguityInstance


@dataclass(frozen=True)
class PolicyResult:
    policy: str
    selected_intervention: int
    surrogate_objective: float
    true_utility: float
    optimality_gap: float
    identification_regret: float
    runtime: float
    solver_status: str
    causal_model_error: float


def four_policy_experiment(
    instance: CausalAmbiguityInstance, bounded_actions: int = 1
) -> dict[str, object]:
    true = instance.utilities[instance.true_model]
    estimated = instance.utilities.mean(axis=0)
    robust_action, id_regret = instance.identification_regret()
    policies = [
        ("dual_oracle", true, len(true)),
        ("search_oracle", estimated, len(true)),
        ("causal_oracle", true, bounded_actions),
        ("bounded_baseline", estimated, bounded_actions),
    ]
    results: dict[str, PolicyResult] = {}
    for name, surrogate, limit in policies:
        start = perf_counter()
        available = np.arange(min(limit, len(true)))
        action = int(available[np.argmax(surrogate[available])])
        results[name] = PolicyResult(
            name,
            action,
            float(surrogate[action]),
            float(true[action]),
            float(true.max() - true[action]),
            id_regret,
            perf_counter() - start,
            "optimal" if limit == len(true) else "bounded",
            float(np.abs(surrogate - true).mean()),
        )
    base = results["bounded_baseline"].optimality_gap
    search = results["causal_oracle"].optimality_gap
    causal = results["search_oracle"].optimality_gap
    return {
        "policies": results,
        "robust_action": robust_action,
        "decomposition": {
            "search_limitation": search,
            "causal_information_limitation": causal,
            "interaction": base - search - causal,
        },
    }
