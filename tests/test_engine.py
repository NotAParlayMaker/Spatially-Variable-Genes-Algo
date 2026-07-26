import anndata as ad
import numpy as np

from dual_barrier_svg import DualBarrierScorer, LinearCorrectionScorer, MoranIScorer
from dual_barrier_svg.engine import spatial_graph


def fixture_data():
    x = np.linspace(0, 1, 36)
    data = ad.AnnData(np.column_stack((x * 10, np.tile([0, 1], 18), np.ones(36))))
    data.obsm["spatial"] = np.column_stack((x, np.zeros(36)))
    data.obs["batch"] = np.where(x > .5, "b", "a")
    return data


def test_spatial_graph_is_symmetric_without_self_edges():
    graph = spatial_graph(fixture_data().obsm["spatial"], 4)
    assert graph.shape == (36, 36)
    assert graph.diagonal().sum() == 0
    assert (graph != graph.T).nnz == 0


def test_pipeline_stores_contract_and_ranks_spatial_gene_first():
    data = fixture_data()
    scorer = DualBarrierScorer(MoranIScorer(4, 19, 7), LinearCorrectionScorer(["missing"]))
    returned = scorer.score(data)
    assert returned is data
    assert {"svg_score", "spatial_hardness", "causal_robustness", "p_value",
            "fdr", "svg_rank"}.issubset(data.var)
    assert data.var["svg_rank"].min() == 1
    assert data.var.iloc[0].svg_rank == 1
    assert 0 <= data.var.fdr.min() <= data.var.fdr.max() <= 1
    assert "timestamp" in data.uns["svg_metadata"]


def test_missing_spatial_coordinates_are_explained():
    data = fixture_data()
    del data.obsm["spatial"]
    try:
        MoranIScorer().compute(data)
    except KeyError as error:
        assert "spatial" in str(error)
    else:
        raise AssertionError("missing coordinates must fail")
