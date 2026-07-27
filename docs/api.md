# API and migration
| Deprecated | Replacement |
|---|---|
| `SpatialHardnessScorer` | `SpatialAssociationScorer` |
| `CausalRobustnessScorer` | `ConfounderSensitivityScorer` |
| `LinearCorrectionScorer` | `LinearResidualSensitivityScorer` |
| `DualBarrierScorer` | `SpatialSensitivityPipeline` (emits warning) |
| `spatial_hardness` | `spatial_association` / `moran_i` |
| `causal_robustness` | `observed_confounder_retention` |
| `svg_score` | no default aggregate |
| `H_c`, `A_c` | explicit `pattern_complexity` and separate nuisance controls |
