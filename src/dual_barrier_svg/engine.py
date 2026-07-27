"""Conservative spatial-association and measured-confounder sensitivity analysis."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree


def _source(adata: Any, layer: str | None) -> Any:
    value = adata.X if layer is None else adata.layers[layer]
    if value.shape != (adata.n_obs, adata.n_vars):
        raise ValueError("expression matrix must have shape (n_obs, n_vars)")
    return value


def _chunk(value: Any, start: int, stop: int) -> np.ndarray:
    part = value[:, start:stop]
    out = part.toarray() if sparse.issparse(part) else np.asarray(part)
    out = np.asarray(out, dtype=float)
    if not np.isfinite(out).all():
        raise ValueError("expression contains non-finite values")
    return out


def spatial_graph(
    coordinates: np.ndarray,
    n_neighbors: int = 6,
    adaptive: bool = True,
    row_normalize: bool = False,
) -> sparse.csr_matrix:
    """Build a symmetric k-nearest-neighbour graph; duplicate coordinates are valid."""
    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] not in (2, 3) or len(coords) < 2:
        raise ValueError("spatial coordinates must be an (n_obs, 2|3) array")
    if not np.isfinite(coords).all():
        raise ValueError("spatial coordinates contain missing or non-finite values")
    k = min(int(n_neighbors), len(coords) - 1)
    if k < 1:
        raise ValueError("n_neighbors must be positive")
    distances, indices = cKDTree(coords).query(coords, k=k + 1)
    distances, indices = distances[:, 1:], indices[:, 1:]
    scales = np.maximum(distances[:, -1], np.finfo(float).eps)
    weights = (
        np.exp(-np.square(distances / scales[:, None]))
        if adaptive
        else np.ones_like(distances)
    )
    rows = np.repeat(np.arange(len(coords)), k)
    graph = sparse.csr_matrix(
        (weights.ravel(), (rows, indices.ravel())), shape=(len(coords),) * 2
    )
    graph = graph.maximum(graph.T).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    if graph.sum() <= 0 or np.any(np.asarray(graph.sum(axis=1)).ravel() == 0):
        raise ValueError("spatial graph has an invalid zero-neighbour node")
    if row_normalize:
        graph = sparse.diags(1 / np.asarray(graph.sum(axis=1)).ravel()) @ graph
    return graph.tocsr()


class SpatialAssociationScorer(ABC):
    """Interface for observational spatial-association statistics."""

    p_values: np.ndarray | None = None

    @abstractmethod
    def compute(self, adata: Any, spatial_key: str = "spatial") -> np.ndarray: ...


class ConfounderSensitivityScorer(ABC):
    """Interface for sensitivity to measured nuisance covariates (not causality)."""

    adjusted_association: np.ndarray | None = None
    status: str = "not_evaluated"
    used: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()

    @abstractmethod
    def compute(
        self, adata: Any, spatial_scores: np.ndarray | None = None
    ) -> np.ndarray: ...


class MoranIScorer(SpatialAssociationScorer):
    """Signed Moran's I with explicit permutation alternative and bounded chunks."""

    def __init__(
        self,
        n_neighbors: int = 6,
        n_permutations: int = 100,
        random_state: int = 0,
        alternative: str = "two-sided",
        chunk_size: int = 256,
        layer: str | None = None,
        input_scale: str = "normalized",
        row_normalize: bool = False,
    ) -> None:
        if alternative not in {"two-sided", "greater"}:
            raise ValueError("alternative must be 'two-sided' or 'greater'")
        if n_permutations < 0 or chunk_size < 1:
            raise ValueError(
                "n_permutations must be nonnegative and chunk_size positive"
            )
        if input_scale == "raw_counts":
            raise ValueError(
                "raw counts are not accepted implicitly; provide a normalized/log layer"
            )
        self.n_neighbors, self.n_permutations = n_neighbors, n_permutations
        self.random_state, self.alternative, self.chunk_size = (
            random_state,
            alternative,
            chunk_size,
        )
        self.layer, self.input_scale, self.row_normalize = (
            layer,
            input_scale,
            row_normalize,
        )
        self.p_values = None

    @staticmethod
    def _score(x: np.ndarray, graph: sparse.csr_matrix) -> np.ndarray:
        centered = x - x.mean(axis=0)
        denominator = np.square(centered).sum(axis=0)
        numerator = (centered * (graph @ centered)).sum(axis=0)
        return np.divide(
            x.shape[0] * numerator,
            float(graph.sum()) * denominator,
            out=np.full(x.shape[1], np.nan),
            where=denominator > np.finfo(float).eps,
        )

    def compute(self, adata: Any, spatial_key: str = "spatial") -> np.ndarray:
        if spatial_key not in adata.obsm:
            raise KeyError(f"adata.obsm[{spatial_key!r}] is required")
        graph = spatial_graph(
            adata.obsm[spatial_key], self.n_neighbors, row_normalize=self.row_normalize
        )
        value = _source(adata, self.layer)
        observed = np.empty(adata.n_vars)
        exceed = np.zeros(adata.n_vars, dtype=int)
        rng = np.random.default_rng(self.random_state)
        permutations = [
            rng.permutation(adata.n_obs) for _ in range(self.n_permutations)
        ]
        for start in range(0, adata.n_vars, self.chunk_size):
            stop = min(start + self.chunk_size, adata.n_vars)
            x = _chunk(value, start, stop)
            score = self._score(x, graph)
            observed[start:stop] = score
            for permutation in permutations:
                permuted = self._score(x[permutation], graph)
                if self.alternative == "two-sided":
                    exceed[start:stop] += np.abs(permuted) >= np.abs(score)
                else:
                    exceed[start:stop] += permuted >= score
        self.p_values = (exceed + 1) / (self.n_permutations + 1)
        self.p_values[np.isnan(observed)] = np.nan
        adata.obsp["spatial_graph"] = graph
        return observed


class LinearResidualSensitivityScorer(ConfounderSensitivityScorer):
    """Retention after linear residualization of available measured covariates."""

    def __init__(
        self,
        confounders: Sequence[str] = ("batch", "cell_type", "density"),
        n_neighbors: int = 6,
        chunk_size: int = 256,
        layer: str | None = None,
    ) -> None:
        self.confounders, self.n_neighbors = tuple(confounders), n_neighbors
        self.chunk_size, self.layer = chunk_size, layer
        self.adjusted_association = None

    def compute(
        self, adata: Any, spatial_scores: np.ndarray | None = None
    ) -> np.ndarray:
        self.used = tuple(x for x in self.confounders if x in adata.obs)
        self.missing = tuple(x for x in self.confounders if x not in adata.obs)
        if not self.used:
            self.status = "not_evaluated"
            self.adjusted_association = np.full(adata.n_vars, np.nan)
            return np.full(adata.n_vars, np.nan)
        pieces: list[np.ndarray] = [np.ones((adata.n_obs, 1))]
        for name in self.used:
            column = adata.obs[name]
            if column.isna().any():
                self.status = "not_evaluated"
                self.adjusted_association = np.full(adata.n_vars, np.nan)
                return np.full(adata.n_vars, np.nan)
            if pd.api.types.is_numeric_dtype(column.dtype):
                pieces.append(np.asarray(column, dtype=float)[:, None])
            else:
                pieces.append(
                    np.asarray(pd.get_dummies(column, drop_first=True), dtype=float)
                )
        design = np.column_stack(pieces)
        graph = adata.obsp.get("spatial_graph")
        if graph is None:
            graph = spatial_graph(adata.obsm["spatial"], self.n_neighbors)
        value = _source(adata, self.layer)
        after = np.empty(adata.n_vars)
        for start in range(0, adata.n_vars, self.chunk_size):
            stop = min(start + self.chunk_size, adata.n_vars)
            x = _chunk(value, start, stop)
            residual = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
            after[start:stop] = MoranIScorer._score(residual, graph)
        before = np.asarray(spatial_scores, dtype=float)
        self.adjusted_association = after
        self.status = "evaluated"
        return np.divide(
            after,
            before,
            out=np.full_like(after, np.nan),
            where=np.abs(before) > np.finfo(float).eps,
        )


def _bh(p: np.ndarray) -> np.ndarray:
    result = np.full_like(p, np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return result
    order = valid[np.argsort(p[valid])]
    values = np.minimum.accumulate(
        (p[order] * len(valid) / np.arange(1, len(valid) + 1))[::-1]
    )[::-1]
    result[order] = np.clip(values, 0, 1)
    return result


class SpatialSensitivityPipeline:
    """Store separate association, test, and sensitivity dimensions in AnnData."""

    def __init__(
        self,
        spatial_scorer: SpatialAssociationScorer | None = None,
        sensitivity_scorer: ConfounderSensitivityScorer | None = None,
    ) -> None:
        self.spatial_scorer = spatial_scorer or MoranIScorer()
        self.sensitivity_scorer = (
            sensitivity_scorer or LinearResidualSensitivityScorer()
        )

    def score(self, adata: Any) -> Any:
        association = self.spatial_scorer.compute(adata)
        retention = self.sensitivity_scorer.compute(adata, association)
        p = self.spatial_scorer.p_values
        p = np.full(adata.n_vars, np.nan) if p is None else p
        adjusted = self.sensitivity_scorer.adjusted_association
        adata.var["spatial_association"] = association
        adata.var["moran_i"] = association
        adata.var["confounder_adjusted_association"] = adjusted
        adata.var["observed_confounder_retention"] = retention
        adata.var["p_value"] = p
        adata.var["fdr"] = _bh(p)
        adata.var["evaluation_status"] = self.sensitivity_scorer.status
        scorer = self.spatial_scorer
        adata.uns["svg_audit"] = {
            "original_scientific_question": "Which genes exhibit spatial association?",
            "selected_objective": "Moran's I and measured-confounder sensitivity",
            "preprocessing": getattr(scorer, "input_scale", "user-specified"),
            "expression_layer": getattr(scorer, "layer", None),
            "graph_construction": {
                "method": "symmetric_knn",
                "n_neighbors": getattr(scorer, "n_neighbors", None),
                "normalization": "row"
                if getattr(scorer, "row_normalize", False)
                else "global",
            },
            "hypothesis_test": {
                "alternative": getattr(scorer, "alternative", None),
                "permutations": getattr(scorer, "n_permutations", None),
                "seed": getattr(scorer, "random_state", None),
            },
            "confounders_used": list(self.sensitivity_scorer.used),
            "confounders_requested_but_unavailable": list(
                self.sensitivity_scorer.missing
            ),
            "heuristic_aggregation_rule": None,
            "transformations": [
                "graph_construction",
                "centering",
                "linear_residualization",
            ],
            "package_version": "0.2.0",
        }
        return adata


# Compatibility names are intentionally noisy and retain the new multidimensional output.
SpatialHardnessScorer = SpatialAssociationScorer
CausalRobustnessScorer = ConfounderSensitivityScorer
LinearCorrectionScorer = LinearResidualSensitivityScorer


class DualBarrierScorer(SpatialSensitivityPipeline):
    def __init__(
        self,
        spatial_scorer: SpatialAssociationScorer | None = None,
        causal_scorer: ConfounderSensitivityScorer | None = None,
        **_: Any,
    ) -> None:
        warnings.warn(
            "DualBarrierScorer is deprecated; use SpatialSensitivityPipeline. "
            "Observational scoring does not evaluate dual barriers.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(spatial_scorer, causal_scorer)
