"""Evaluation metrics and diagnostic plots."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score


class SVGPerformanceEvaluator:
    """Evaluate rankings and p-value calibration against AnnData ground truth."""

    def __init__(self, ground_truth_key: str = "is_svg") -> None:
        self.ground_truth_key = ground_truth_key

    def compute_aupr(self, adata: Any, score_key: str = "spatial_association") -> float:
        return float(
            average_precision_score(
                adata.var[self.ground_truth_key], adata.var[score_key]
            )
        )

    def compute_qq(
        self, adata: Any, p_value_key: str = "p_value"
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.clip(
            np.asarray(adata.var[p_value_key], dtype=float), np.finfo(float).tiny, 1
        )
        expected = -np.log10((np.arange(1, len(values) + 1) - 0.5) / len(values))
        observed = -np.log10(np.sort(values))
        return np.sort(expected), np.sort(observed)


class SVGVisualizer:
    """Plot dual-axis and p-value diagnostics."""

    @staticmethod
    def plot_phase_transition(frame: Any, metric: str = "aupr") -> Any:
        import matplotlib.pyplot as plt
        import seaborn as sns

        fig, ax = plt.subplots(figsize=(8, 6))
        pivot = frame.pivot_table(
            index="pattern_complexity",
            columns="latent_confounding",
            values=metric,
            aggfunc="mean",
        )
        sns.heatmap(pivot, annot=True, cmap="RdYlGn", vmin=0, vmax=1, ax=ax)
        ax.set(
            xlabel="Latent confounding",
            ylabel="Pattern complexity",
            title=f"Finite-size sensitivity diagnostic: {metric.upper()}",
        )
        return fig

    @staticmethod
    def plot_qq(expected: np.ndarray, observed: np.ndarray) -> Any:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(expected, observed, alpha=0.6, s=12)
        limit = max(float(np.max(expected)), float(np.max(observed)))
        ax.plot([0, limit], [0, limit], "r--", label="Calibrated")
        ax.set(xlabel="Expected -log10(p)", ylabel="Observed -log10(p)")
        ax.legend()
        return fig
