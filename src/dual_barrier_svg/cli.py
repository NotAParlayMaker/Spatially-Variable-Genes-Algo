"""Command-line entry points."""

from __future__ import annotations

import argparse

import anndata as ad
import numpy as np
import pandas as pd

from .benchmark import DualBarrierSimulator, PhaseTransitionAnalyzer
from .engine import MoranIScorer, SpatialSensitivityPipeline
from .evaluation import SVGVisualizer


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="dual-barrier-svg")
    commands = root.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="score an AnnData file")
    score.add_argument("input")
    score.add_argument("output")
    score.add_argument("--neighbors", type=int, default=6)
    score.add_argument("--permutations", type=int, default=100)
    bench = commands.add_parser("benchmark", help="run a paired simulation grid")
    bench.add_argument("output")
    bench.add_argument("--steps", type=int, default=5)
    bench.add_argument("--replicates", type=int, default=1)
    phase = commands.add_parser("phase", help="plot benchmark phase transition")
    phase.add_argument("input")
    phase.add_argument("output")
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.command == "score":
        data = ad.read_h5ad(args.input)
        scorer = SpatialSensitivityPipeline(
            MoranIScorer(args.neighbors, args.permutations)
        )
        scorer.score(data).write_h5ad(args.output)
    elif args.command == "benchmark":
        scorer = SpatialSensitivityPipeline(MoranIScorer(n_permutations=20))
        analyzer = PhaseTransitionAnalyzer(scorer, DualBarrierSimulator())
        grid = np.linspace(0, 1, args.steps)
        analyzer.scan(grid, grid, args.replicates).to_csv(args.output, index=False)
    else:
        frame = pd.read_csv(args.input)
        SVGVisualizer.plot_phase_transition(frame).savefig(
            args.output, bbox_inches="tight"
        )


if __name__ == "__main__":
    main()
