"""Controlled paired simulation and phase-transition analysis."""

from __future__ import annotations

from typing import Any, Iterable

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


class DualBarrierSimulator:
    """Generate count data with independently controlled spatial complexity and confounding."""

    def __init__(self, n_spots: int = 400, n_genes: int = 100, n_svgs: int = 10,
                 random_state: int = 0) -> None:
        if not 0 < n_svgs <= n_genes or n_spots < 4:
            raise ValueError("require n_spots >= 4 and 0 < n_svgs <= n_genes")
        self.n_spots, self.n_genes, self.n_svgs = n_spots, n_genes, n_svgs
        self.random_state = random_state
        self._generation = 0

    def generate(self, H_c: float, A_c: float) -> ad.AnnData:
        """Return reproducible synthetic AnnData for axes in the closed unit interval."""
        if not 0 <= H_c <= 1 or not 0 <= A_c <= 1:
            raise ValueError("H_c and A_c must lie in [0, 1]")
        rng = np.random.default_rng(self.random_state + self._generation)
        self._generation += 1
        side = int(np.ceil(np.sqrt(self.n_spots)))
        grid = np.stack(np.meshgrid(np.linspace(0, 1, side), np.linspace(0, 1, side)), -1)
        coords = grid.reshape(-1, 2)[:self.n_spots] + rng.normal(0, .005, (self.n_spots, 2))
        frequencies = rng.integers(1, 2 + int(7 * H_c), self.n_svgs)
        angles = rng.uniform(0, np.pi, self.n_svgs)
        projections = (coords[:, 0, None] * np.cos(angles)
                       + coords[:, 1, None] * np.sin(angles))
        factors = (np.sin(2 * np.pi * projections * frequencies) + 1) / 2
        means = rng.lognormal(1, .4, self.n_genes)[None, :]
        means = np.repeat(means, self.n_spots, axis=0)
        means[:, :self.n_svgs] *= 1 + 3 * factors
        batch = (coords[:, 0] > .5).astype(str)
        cell_type = np.where(coords[:, 1] > .5, "upper", "lower")
        confounder = (batch == "1").astype(float) + (cell_type == "upper")
        effects = rng.normal(0, .8, self.n_genes)
        means *= np.exp(A_c * confounder[:, None] * effects)
        counts = rng.poisson(np.maximum(means, .01)).astype(float)
        dropout = rng.random(counts.shape) < A_c * .35
        counts[dropout] = 0
        result = ad.AnnData(counts)
        result.obsm["spatial"] = coords
        result.obs["batch"], result.obs["cell_type"] = batch, cell_type
        result.var_names = [f"gene_{i}" for i in range(self.n_genes)]
        result.var["is_svg"] = np.arange(self.n_genes) < self.n_svgs
        result.uns["svg_ground_truth"] = {
            "H_c": H_c, "A_c": A_c, "svg_names": result.var_names[:self.n_svgs].tolist(),
        }
        return result


class PhaseTransitionAnalyzer:
    """Evaluate a scorer over the paired hardness/ambiguity grid."""

    def __init__(self, scorer: Any, simulator: DualBarrierSimulator,
                 robust_threshold: float = .7) -> None:
        self.scorer, self.simulator = scorer, simulator
        self.robust_threshold = robust_threshold

    def scan(self, H_c_range: Iterable[float], A_c_range: Iterable[float],
             n_replicates: int = 5) -> pd.DataFrame:
        if n_replicates < 1:
            raise ValueError("n_replicates must be positive")
        rows = []
        for hardness in H_c_range:
            for ambiguity in A_c_range:
                for replicate in range(n_replicates):
                    data = self.scorer.score(self.simulator.generate(hardness, ambiguity))
                    rows.append({"H_c": hardness, "A_c": ambiguity, "rep": replicate,
                                 "aupr": average_precision_score(data.var["is_svg"],
                                                                 data.var["svg_score"])})
        return pd.DataFrame(rows)

    def compute_phase_transition(self, frame: pd.DataFrame) -> dict[str, Any]:
        required = {"H_c", "A_c", "aupr"}
        if not required.issubset(frame):
            raise ValueError(f"frame must contain {sorted(required)}")
        means = frame.groupby(["H_c", "A_c"], as_index=False)["aupr"].mean()
        robust = means[means.aupr >= self.robust_threshold]
        failed = means[means.aupr < self.robust_threshold]
        boundary = failed.groupby("A_c")["H_c"].min().to_dict()
        return {"transition_boundary": boundary,
                "robustness_region": list(robust[["H_c", "A_c"]].itertuples(False, None)),
                "failure_region": list(failed[["H_c", "A_c"]].itertuples(False, None)),
                "threshold": self.robust_threshold}
