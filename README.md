# dual-barrier-svg

Research software with two deliberately separated layers: conservative, AnnData-native
spatially variable gene (SVG) analysis and controlled computational/causal-information
benchmarks. Development status: **experimental**.

## Scientific contract — what this package does not establish

**Moran's I measures spatial association, not computational hardness.** Residualization
against measured covariates is a sensitivity analysis, not causal identification or
causal-effect estimation. Missing measured confounders produce `not_evaluated`/`NaN`;
they do not imply robustness, and unmeasured confounding remains unresolved. Dual-barrier
claims are evaluated only in formal benchmark modules. Synthetic phase diagrams are
finite-size empirical diagnostics, not asymptotic complexity phase transitions.

## Install and minimal example

```bash
pip install .                 # core only
pip install ".[plot,dev]"    # plots and development
```

```python
from dual_barrier_svg import MoranIScorer, SpatialSensitivityPipeline

pipeline = SpatialSensitivityPipeline(
    MoranIScorer(n_permutations=999, random_state=42,
                 alternative="two-sided", input_scale="log_normalized")
)
pipeline.score(adata)
```

Input is observations × genes in `adata.X` (or an explicit `layer`) and finite 2-D or
3-D coordinates in `adata.obsm["spatial"]`. Supply normalized or transformed continuous
expression; raw counts are rejected when declared as such because this permutation
analysis does not silently provide a count model. Sparse matrices are retained and only
bounded gene chunks are densified. Constant genes receive `NaN` statistics and p-values.

## Output interpretation

| `adata.var` field | Meaning |
|---|---|
| `spatial_association`, `moran_i` | signed Moran's I |
| `p_value`, `fdr` | selected permutation test and its BH adjustment |
| `confounder_adjusted_association` | Moran's I after measured-covariate residualization |
| `observed_confounder_retention` | adjusted/original association; descriptive sensitivity |
| `evaluation_status` | `evaluated` or `not_evaluated` |

No combined score is created by default. Test choices, seeds, graph construction,
preprocessing declaration, available/missing confounders, transformations, and version
are recorded as JSON-compatible provenance in `adata.uns["svg_audit"]`.

## Benchmarks and reproducibility

`computational.py` defines a finite cardinality-constrained feasible set, exhaustive small
instance solver, and node-bounded solver. It makes no complexity-class claim. `causal.py`
provides observationally equivalent finite models with different intervention rankings
and exact minimax identification regret. `oracle.py` runs dual, search, causal, and bounded
policies and reports a transparent additive interaction diagnostic. Simulator output is a
pure function of configuration, `replicate`, and `seed`; complete configuration and truth
are stored in `uns`. Export raw tables before plotting.

CLI: `dual-barrier-svg score INPUT OUTPUT`, `benchmark RESULTS.csv`, and
`phase RESULTS.csv FIGURE`. Runtime scales with genes × permutations × graph operations;
reduce `chunk_size` for memory and increase permutations for final inference.

## Roadmap, citation, contributing, and license

Planned work includes bootstrap sensitivity intervals, backed AnnData profiling, richer
formal spatial optimization families, intervention samples, and fitted response surfaces.
See [`docs/`](docs/index.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), and
[`CITATION.cff`](CITATION.cff). Released under the [MIT License](LICENSE).
