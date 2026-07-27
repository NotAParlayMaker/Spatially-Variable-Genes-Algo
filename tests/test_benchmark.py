import numpy as np
from dual_barrier_svg import (
    DualBarrierSimulator,
    SelectionInstance,
    exact_select,
    bounded_select,
    equivalent_pair,
    four_policy_experiment,
)


def test_generation_is_call_order_invariant_and_configured():
    simulator = DualBarrierSimulator(64, 20, 4, random_state=3)
    first = simulator.generate(0.4, 0.6, replicate=2, seed=9)
    simulator.generate(0.9, 0.1, replicate=8, seed=1)
    second = simulator.generate(0.4, 0.6, replicate=2, seed=9)
    np.testing.assert_array_equal(first.X, second.X)
    assert first.uns["simulation"]["configuration"]["pattern_complexity"] == 0.4


def test_exact_and_bounded_search_status():
    instance = SelectionInstance(
        np.array([1.0, 5.0, 3.0, 2.0]), 2, search_difficulty=0.5
    )
    exact = exact_select(instance)
    assert (
        exact.selected == (1, 2) and exact.objective == 8 and exact.optimality_gap == 0
    )
    assert bounded_select(instance, 1).status == "node_limit"


def test_observational_equivalence_regret_and_four_policies():
    instance = equivalent_pair(1)
    assert instance.observational_equivalence_gap == 0
    assert instance.compatible_model_count == 2
    assert instance.identification_regret()[1] == 1
    output = four_policy_experiment(instance, bounded_actions=1)
    assert set(output["policies"]) == {
        "dual_oracle",
        "search_oracle",
        "causal_oracle",
        "bounded_baseline",
    }
    assert set(output["decomposition"]) == {
        "search_limitation",
        "causal_information_limitation",
        "interaction",
    }
