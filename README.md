# dual-barrier-svg

An AnnData-native toolkit for ranking spatially variable genes along two coupled
axes: spatial autocorrelation (the computational barrier) and robustness after
removing observed confounding (the causal barrier).

## Quick start

```bash
pip install -e ".[dev]"
dual-barrier-svg score input.h5ad output.h5ad --neighbors 8 --permutations 100
dual-barrier-svg benchmark results.csv --steps 5 --replicates 2
dual-barrier-svg phase results.csv phase.png
```

```python
from dual_barrier_svg import DualBarrierScorer, MoranIScorer, LinearCorrectionScorer

scorer = DualBarrierScorer(MoranIScorer(), LinearCorrectionScorer())
scorer.score(adata)  # writes scores, p-values, FDR, ranks, and metadata in-place
```

The simulator provides deterministic paired experiments over combinatorial
hardness (`H_c`) and causal ambiguity (`A_c`). See `docs/theory.md` for the score
interpretation and assumptions.
