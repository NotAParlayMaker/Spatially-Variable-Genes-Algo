import anndata as ad
import numpy as np
from scipy import sparse
import pytest
from dual_barrier_svg import (
    LinearResidualSensitivityScorer,
    MoranIScorer,
    SpatialSensitivityPipeline,
)
from dual_barrier_svg.engine import spatial_graph


def fixture_data(sparse_input=False):
    x = np.linspace(0, 1, 36)
    matrix = np.column_stack((x * 10, -x * 10, np.ones(36), x + 1e-10 * np.arange(36)))
    data = ad.AnnData(sparse.csr_matrix(matrix) if sparse_input else matrix)
    data.obsm["spatial"] = np.column_stack((x, np.zeros(36)))
    data.obs["batch"] = np.where(x > 0.5, "b", "a")
    return data


def test_signed_alternatives_constant_and_sparse_preserved():
    data = fixture_data(True)
    scorer = MoranIScorer(4, 39, 7, alternative="two-sided", chunk_size=1)
    result = SpatialSensitivityPipeline(
        scorer, LinearResidualSensitivityScorer(["batch"], chunk_size=1)
    ).score(data)
    assert sparse.issparse(result.X)
    assert result.var.moran_i.iloc[0] > 0
    assert np.isnan(result.var.moran_i.iloc[2]) and np.isnan(result.var.p_value.iloc[2])
    assert set(
        [
            "spatial_association",
            "confounder_adjusted_association",
            "observed_confounder_retention",
            "p_value",
            "fdr",
            "evaluation_status",
        ]
    ).issubset(result.var)
    assert result.uns["svg_audit"]["hypothesis_test"]["alternative"] == "two-sided"


def test_missing_confounders_are_unknown_not_robust():
    data = SpatialSensitivityPipeline(
        MoranIScorer(4, 3), LinearResidualSensitivityScorer(["unavailable"])
    ).score(fixture_data())
    assert data.var.evaluation_status.eq("not_evaluated").all()
    assert data.var.observed_confounder_retention.isna().all()
    assert data.uns["svg_audit"]["confounders_requested_but_unavailable"] == [
        "unavailable"
    ]


def test_graph_coordinates_and_raw_contract():
    coords = np.array([[0, 0, 0], [0, 0, 0], [1, 1, 1]], float)
    graph = spatial_graph(coords, 1)
    assert (graph != graph.T).nnz == 0
    with pytest.raises(ValueError, match="raw counts"):
        MoranIScorer(input_scale="raw_counts")
    bad = fixture_data()
    bad.obsm["spatial"][0, 0] = np.nan
    with pytest.raises(ValueError, match="coordinates"):
        MoranIScorer().compute(bad)
