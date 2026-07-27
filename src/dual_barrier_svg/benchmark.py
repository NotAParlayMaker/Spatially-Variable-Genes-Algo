"""Deterministic synthetic data for statistical sensitivity experiments."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any, Iterable
import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


@dataclass(frozen=True)
class SimulationConfig:
    pattern_complexity: float = 0.5
    latent_confounding: float = 0.0
    observed_confounding: float = 0.0
    dropout_rate: float = 0.0
    measurement_noise: float = 0.0
    batch_effect_strength: float = 0.0
    missingness_rate: float = 0.0


class DualBarrierSimulator:
    """Generate paired AnnData; these axes are not computational/causal proofs."""

    def __init__(
        self,
        n_spots: int = 400,
        n_genes: int = 100,
        n_svgs: int = 10,
        random_state: int = 0,
    ) -> None:
        if n_spots < 4 or not 0 < n_svgs <= n_genes:
            raise ValueError("require n_spots >= 4 and 0 < n_svgs <= n_genes")
        self.n_spots, self.n_genes, self.n_svgs = n_spots, n_genes, n_svgs
        self.random_state = random_state

    def generate(
        self,
        pattern_complexity: float = 0.5,
        latent_confounding: float = 0,
        *,
        observed_confounding: float = 0,
        dropout_rate: float = 0,
        measurement_noise: float = 0,
        batch_effect_strength: float = 0,
        missingness_rate: float = 0,
        replicate: int = 0,
        seed: int | None = None,
    ) -> ad.AnnData:
        config = SimulationConfig(
            pattern_complexity,
            latent_confounding,
            observed_confounding,
            dropout_rate,
            measurement_noise,
            batch_effect_strength,
            missingness_rate,
        )
        if any(not 0 <= value <= 1 for value in asdict(config).values()):
            raise ValueError("simulation controls must lie in [0, 1]")
        effective_seed = self.random_state if seed is None else seed
        sequence = np.random.SeedSequence([effective_seed, replicate])
        rng = np.random.default_rng(sequence)
        side = int(np.ceil(np.sqrt(self.n_spots)))
        grid = np.stack(
            np.meshgrid(np.linspace(0, 1, side), np.linspace(0, 1, side)), -1
        )
        coords = grid.reshape(-1, 2)[: self.n_spots] + rng.normal(
            0, 0.005, (self.n_spots, 2)
        )
        frequencies = rng.integers(1, 2 + int(7 * pattern_complexity), self.n_svgs)
        angles = rng.uniform(0, np.pi, self.n_svgs)
        projection = coords[:, 0, None] * np.cos(angles) + coords[:, 1, None] * np.sin(
            angles
        )
        factors = (np.sin(2 * np.pi * projection * frequencies) + 1) / 2
        means = np.repeat(
            rng.lognormal(1, 0.4, self.n_genes)[None, :], self.n_spots, axis=0
        )
        means[:, : self.n_svgs] *= 1 + 3 * factors
        batch = (coords[:, 0] > 0.5).astype(str)
        observed = (batch == "1").astype(float)
        latent = (coords[:, 1] > 0.5).astype(float)
        effects = rng.normal(0, 0.8, self.n_genes)
        means *= np.exp(
            (
                observed_confounding * observed[:, None]
                + latent_confounding * latent[:, None]
            )
            * effects
        )
        means *= np.exp(batch_effect_strength * observed[:, None] * effects)
        counts = rng.poisson(np.maximum(means, 0.01)).astype(float)
        counts += rng.normal(0, measurement_noise, counts.shape)
        counts[rng.random(counts.shape) < dropout_rate] = 0
        if missingness_rate:
            counts[rng.random(counts.shape) < missingness_rate] = np.nan
        result = ad.AnnData(counts)
        result.obsm["spatial"] = coords
        result.obs["batch"] = batch
        result.var_names = [f"gene_{i}" for i in range(self.n_genes)]
        result.var["is_svg"] = np.arange(self.n_genes) < self.n_svgs
        result.uns["simulation"] = {
            "configuration": asdict(config),
            "replicate": replicate,
            "seed": effective_seed,
            "seed_entropy": sequence.entropy,
            "ground_truth": {
                "svg_names": result.var_names[: self.n_svgs].tolist(),
                "latent_confounder_observed": False,
            },
        }
        return result


class PhaseTransitionAnalyzer:
    """Finite-size diagnostic summaries with paired uncertainty intervals."""

    def __init__(
        self,
        scorer: Any,
        simulator: DualBarrierSimulator,
        robust_threshold: float = 0.7,
    ) -> None:
        self.scorer, self.simulator, self.robust_threshold = (
            scorer,
            simulator,
            robust_threshold,
        )

    def scan(
        self,
        complexity_range: Iterable[float],
        confounding_range: Iterable[float],
        n_replicates: int = 5,
    ) -> pd.DataFrame:
        rows: list[dict[str, float | int]] = []
        for complexity in complexity_range:
            for confounding in confounding_range:
                for replicate in range(n_replicates):
                    data = self.simulator.generate(
                        complexity, confounding, replicate=replicate
                    )
                    scored = self.scorer.score(data)
                    rows.append(
                        {
                            "pattern_complexity": complexity,
                            "latent_confounding": confounding,
                            "replicate": replicate,
                            "aupr": average_precision_score(
                                scored.var["is_svg"], scored.var["spatial_association"]
                            ),
                        }
                    )
        return pd.DataFrame(rows)

    def summarize(self, frame: pd.DataFrame) -> pd.DataFrame:
        keys = ["pattern_complexity", "latent_confounding"]
        grouped = frame.groupby(keys)["aupr"]
        out = grouped.agg(["mean", "std", "count"]).reset_index()
        half = 1.96 * out["std"].fillna(0) / np.sqrt(out["count"])
        out["ci_low"], out["ci_high"] = out["mean"] - half, out["mean"] + half
        out["threshold"] = self.robust_threshold
        out["transition_uncertain"] = (out.ci_low <= self.robust_threshold) & (
            out.ci_high >= self.robust_threshold
        )
        return out

    def compute_phase_transition(self, frame: pd.DataFrame) -> dict[str, Any]:
        return {
            "label": "finite-size empirical diagnostic (not an asymptotic phase transition)",
            "summary": self.summarize(frame).to_dict("records"),
            "threshold": self.robust_threshold,
        }
