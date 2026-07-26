# Dual-barrier scoring model

The framework deliberately reports two values rather than treating a spatial
association as causal evidence.

1. **Spatial hardness** is the positive part of Moran's I on a symmetric,
   adaptive Gaussian k-nearest-neighbour graph. Permuting spot labels estimates a
   two-sided empirical p-value.
2. **Causal robustness** is the fraction of positive Moran signal retained after
   ordinary least-squares removal of available batch, cell-type, and density
   covariates. It is clipped to `[0, 1]`; missing covariates produce a neutral
   robustness of one.
3. The default combined score is their product. This is a ranking score, not a
   causal effect estimate. Unmeasured confounding remains non-identifiable.

The simulator varies spatial pattern frequency with `H_c`, while `A_c` controls
batch/cell-composition effects and dropout. Seeds make a run reproducible, and
successive calls use distinct deterministic replicates.
