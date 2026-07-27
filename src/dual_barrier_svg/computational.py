"""Finite cardinality-constrained selection benchmark (no complexity-class claim)."""

from dataclasses import dataclass
from itertools import combinations
from time import perf_counter
import numpy as np


@dataclass(frozen=True)
class SelectionInstance:
    utilities: np.ndarray
    cardinality: int
    search_difficulty: float = 0.0


@dataclass(frozen=True)
class SolverResult:
    selected: tuple[int, ...]
    objective: float
    optimality_gap: float | None
    runtime: float
    status: str
    nodes: int


def exact_select(
    instance: SelectionInstance, node_budget: int | None = None
) -> SolverResult:
    """Enumerate the feasible set {S: |S|=k}; exact unless the node budget is reached."""
    start = perf_counter()
    best: tuple[int, ...] = ()
    value, nodes = -np.inf, 0
    for choice in combinations(range(len(instance.utilities)), instance.cardinality):
        if node_budget is not None and nodes >= node_budget:
            return SolverResult(
                best, float(value), None, perf_counter() - start, "node_limit", nodes
            )
        nodes += 1
        candidate = float(instance.utilities[list(choice)].sum())
        if candidate > value:
            best, value = choice, candidate
    return SolverResult(
        best, float(value), 0.0, perf_counter() - start, "optimal", nodes
    )


def bounded_select(instance: SelectionInstance, candidate_budget: int) -> SolverResult:
    return exact_select(instance, node_budget=candidate_budget)
