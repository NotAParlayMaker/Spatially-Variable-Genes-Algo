"""Spatial graph construction and dual-barrier scoring."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree


def _matrix(adata: Any) -> np.ndarray:
    """Return expression as a finite, dense spot-by-gene float matrix."""
    value = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    value = np.asarray(value, dtype=float)
    if value.ndim != 2 or value.shape != (adata.n_obs, adata.n_vars):
        raise ValueError("adata.X must have shape (n_obs, n_vars)")
    if not np.isfinite(value).all():
        raise ValueError("adata.X contains non-finite values")
    return value


def spatial_graph(
    coordinates: np.ndarray, n_neighbors: int = 6, adaptive: bool = True
) -> sparse.csr_matrix:
    """Build a symmetric k-nearest-neighbor graph with Gaussian weights."""
    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] not in (2, 3) or len(coords) < 2:
        raise ValueError("spatial coordinates must be an (n_obs, 2|3) array")
    k = min(int(n_neighbors), len(coords) - 1)
    if k < 1:
        raise ValueError("n_neighbors must be positive")
    distances, indices = cKDTree(coords).query(coords, k=k + 1)
    distances, indices = distances[:, 1:], indices[:, 1:]
    if adaptive:
        scales = np.maximum(distances[:, -1], np.finfo(float).eps)
        weights = np.exp(-((distances / scales[:, None]) ** 2))
    else:
        weights = np.ones_like(distances)
    rows = np.repeat(np.arange(len(coords)), k)
    graph = sparse.csr_matrix((weights.ravel(), (rows, indices.ravel())),
                              shape=(len(coords), len(coords)))
    graph = graph.maximum(graph.T)
    graph.setdiag(0)
    graph.eliminate_zeros()
    return graph


class SpatialHardnessScorer(ABC):
    """Interface for Barrier-A spatial scoring methods."""

    p_values: np.ndarray | None = None

    @abstractmethod
    def compute(self, adata: Any, spatial_key: str = "spatial") -> np.ndarray:
        """Return one spatial score per gene."""


class CausalRobustnessScorer(ABC):
    """Interface for Barrier-B robustness methods."""

    @abstractmethod
    def compute(
        self, adata: Any, spatial_scores: np.ndarray | None = None
    ) -> np.ndarray:
        """Return one robustness score per gene."""


class MoranIScorer(SpatialHardnessScorer):
    """Vectorized Moran's I with reproducible permutation p-values."""

    def __init__(self, n_neighbors: int = 6, n_permutations: int = 100,
                 random_state: int = 0) -> None:
        self.n_neighbors = n_neighbors
        self.n_permutations = n_permutations
        self.random_state = random_state
        self.p_values = None

    @staticmethod
    def _score(x: np.ndarray, graph: sparse.csr_matrix) -> np.ndarray:
        centered = x - x.mean(axis=0)
        denominator = np.square(centered).sum(axis=0)
        numerator = (centered * (graph @ centered)).sum(axis=0)
        factor = x.shape[0] / graph.sum()
        return np.divide(factor * numerator, denominator, out=np.zeros_like(numerator),
                         where=denominator > 0)

    def compute(self, adata: Any, spatial_key: str = "spatial") -> np.ndarray:
        if spatial_key not in adata.obsm:
            raise KeyError(f"adata.obsm[{spatial_key!r}] is required")
        graph = spatial_graph(adata.obsm[spatial_key], self.n_neighbors)
        observed = self._score(_matrix(adata), graph)
        exceedances = np.zeros(adata.n_vars, dtype=int)
        rng = np.random.default_rng(self.random_state)
        x = _matrix(adata)
        for _ in range(self.n_permutations):
            permuted = self._score(x[rng.permutation(adata.n_obs)], graph)
            exceedances += np.abs(permuted) >= np.abs(observed)
        self.p_values = (exceedances + 1) / (self.n_permutations + 1)
        adata.obsp["spatial_graph"] = graph
        return np.maximum(observed, 0.0)


class LinearCorrectionScorer(CausalRobustnessScorer):
    """Measure retained spatial signal after regressing observed confounders."""

    def __init__(self, confounders: Sequence[str] = ("batch", "cell_type", "density"),
                 n_neighbors: int = 6) -> None:
        self.confounders = tuple(confounders)
        self.n_neighbors = n_neighbors

    def compute(self, adata: Any,
                spatial_scores: np.ndarray | None = None) -> np.ndarray:
        x = _matrix(adata)
        available = [name for name in self.confounders if name in adata.obs]
        if not available:
            return np.ones(adata.n_vars)
        design = np.ones((adata.n_obs, 1))
        for name in available:
            column = adata.obs[name]
            if pd.api.types.is_numeric_dtype(column.dtype):
                values = np.asarray(column, dtype=float)[:, None]
            else:
                values = np.asarray(pd.get_dummies(column, drop_first=True), dtype=float)
            design = np.column_stack((design, values))
        residual = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
        graph = adata.obsp.get("spatial_graph")
        if graph is None:
            graph = spatial_graph(adata.obsm["spatial"], self.n_neighbors)
        before = np.asarray(spatial_scores) if spatial_scores is not None else np.ones(adata.n_vars)
        after = np.maximum(MoranIScorer._score(residual, graph), 0.0)
        ratio = np.divide(after, np.maximum(before, np.finfo(float).eps))
        return np.clip(ratio, 0.0, 1.0)


class DualBarrierScorer:
    """Orchestrate scoring and store an auditable result in AnnData."""

    def __init__(self, spatial_scorer: SpatialHardnessScorer | None = None,
                 causal_scorer: CausalRobustnessScorer | None = None,
                 combine_method: str = "multiplicative", spatial_weight: float = 0.5) -> None:
        self.spatial_scorer = spatial_scorer or MoranIScorer()
        self.causal_scorer = causal_scorer or LinearCorrectionScorer()
        self.combine_method = combine_method
        self.spatial_weight = spatial_weight

    def _combine(self, spatial: np.ndarray, causal: np.ndarray) -> np.ndarray:
        if self.combine_method == "multiplicative":
            return spatial * causal
        if self.combine_method == "weighted":
            return self.spatial_weight * spatial + (1 - self.spatial_weight) * causal
        if self.combine_method == "logistic":
            return 1 / (1 + np.exp(-(spatial + causal)))
        raise ValueError("combine_method must be multiplicative, weighted, or logistic")

    def score(self, adata: Any) -> Any:
        spatial = self.spatial_scorer.compute(adata)
        causal = self.causal_scorer.compute(adata, spatial)
        combined = self._combine(spatial, causal)
        p = self.spatial_scorer.p_values
        p = np.ones(adata.n_vars) if p is None else p
        order = np.argsort(p)
        adjusted = np.empty_like(p, dtype=float)
        adjusted[order] = np.minimum.accumulate(
            (p[order] * len(p) / np.arange(1, len(p) + 1))[::-1]
        )[::-1]
        adata.var["spatial_hardness"] = spatial
        adata.var["causal_robustness"] = causal
        adata.var["svg_score"] = combined
        adata.var["p_value"] = p
        adata.var["fdr"] = np.clip(adjusted, 0, 1)
        adata.var["svg_rank"] = (-combined).argsort().argsort() + 1
        adata.uns["svg_metadata"] = {
            "version": "0.1.0", "combine_method": self.combine_method,
            "spatial_scorer": type(self.spatial_scorer).__name__,
            "causal_scorer": type(self.causal_scorer).__name__,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        return adata
