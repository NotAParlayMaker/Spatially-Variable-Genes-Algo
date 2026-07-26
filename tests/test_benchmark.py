import numpy as np

from dual_barrier_svg import (DualBarrierScorer, DualBarrierSimulator,
                              MoranIScorer, PhaseTransitionAnalyzer,
                              SVGPerformanceEvaluator)


def test_simulation_contract_and_reproducibility():
    first = DualBarrierSimulator(64, 20, 4, random_state=3).generate(.4, .6)
    second = DualBarrierSimulator(64, 20, 4, random_state=3).generate(.4, .6)
    np.testing.assert_array_equal(first.X, second.X)
    assert first.obsm["spatial"].shape == (64, 2)
    assert first.var.is_svg.sum() == 4
    assert first.uns["svg_ground_truth"]["H_c"] == .4


def test_grid_analysis_and_evaluation():
    simulator = DualBarrierSimulator(49, 16, 4, random_state=2)
    scorer = DualBarrierScorer(MoranIScorer(4, 4))
    analyzer = PhaseTransitionAnalyzer(scorer, simulator, robust_threshold=.4)
    frame = analyzer.scan([0, 1], [0, 1], 1)
    assert len(frame) == 4
    assert set(analyzer.compute_phase_transition(frame)) == {
        "transition_boundary", "robustness_region", "failure_region", "threshold"
    }
    scored = scorer.score(simulator.generate(0, 0))
    assert 0 <= SVGPerformanceEvaluator().compute_aupr(scored) <= 1
