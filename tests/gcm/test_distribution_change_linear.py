from itertools import permutations, product
from math import factorial

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from dowhy import gcm


def test_interacting_root_and_slope_changes_share_the_mean_shift():
    graph = nx.DiGraph([("X", "Y"), ("X", "other"), ("Y", "descendant")])
    x_old, x_new = np.array([-1.0, 1.0]), np.array([1.0, 2.0, 3.0])
    old = pd.DataFrame({"X": x_old, "Y": x_old})
    new = pd.DataFrame({"Y": 3 * x_new, "X": x_new})

    assert gcm.distribution_change_linear(graph, old, new, "Y") == pytest.approx({"X": 4, "Y": 2})


def test_three_mechanisms_split_a_pure_three_way_interaction_equally():
    # Orthogonal noise keeps the parent designs full rank even when their incoming slopes are zero.
    x, noise = np.array(list(product([-1, 1], repeat=2))).T
    old = pd.DataFrame({"X": x, "M": noise, "Y": np.zeros(len(x))})
    new = pd.DataFrame({"X": 1 + x, "M": 1 + x + noise, "Y": 1 + x + noise})
    graph = nx.DiGraph([("X", "M"), ("M", "Y")])

    assert gcm.distribution_change_linear(graph, old, new, "Y") == pytest.approx(dict.fromkeys(graph, 1 / 3))


def test_on_a_diamond_with_a_shared_ancestor_matches_every_replacement_order():
    graph = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3), (1, 4), (3, 4)])
    old_intercepts = [1, -2, 0.5, 3, -1]
    new_intercepts = [2, 3, -1, 1, 0.5]
    old_slopes = [[], [1], [0.5], [2, -1], [-3, 1]]
    new_slopes = [[], [-1], [2], [0.5, 3], [1, -0.5]]
    noise = np.array(list(product([-1, 1], repeat=5))).T

    def propagate(replaced, residuals):
        values = []
        for node in range(5):
            slopes = new_slopes[node] if node in replaced else old_slopes[node]
            intercept = new_intercepts[node] if node in replaced else old_intercepts[node]
            value = intercept + residuals[node]
            for slope, parent in zip(slopes, graph.predecessors(node)):
                value = value + slope * values[parent]
            values.append(value)
        return np.array(values)

    old = pd.DataFrame(propagate(set(), noise).T)
    new = pd.DataFrame(propagate(set(graph), noise).T)
    expected = np.zeros(5)
    for order in permutations(graph):
        replaced = set()
        previous = propagate(replaced, np.zeros(5))[-1]
        for node in order:
            replaced.add(node)
            current = propagate(replaced, np.zeros(5))[-1]
            expected[node] += current - previous
            previous = current
    expected /= factorial(len(graph))

    actual = gcm.distribution_change_linear(graph, old, new, 4)
    assert actual == pytest.approx(dict(enumerate(expected)), abs=1e-12)
    assert sum(actual.values()) == pytest.approx(new[4].mean() - old[4].mean())
    assert gcm.distribution_change_linear(graph, new, old, 4) == pytest.approx(dict(enumerate(-expected)))


def test_estimates_are_reproducible_for_fixed_samples_and_scale_with_target_units():
    rng = np.random.default_rng(489)
    graph = nx.DiGraph([("upstream", "latency")])
    old = pd.DataFrame(rng.normal(size=(35, 2)), columns=["upstream", "latency"])
    new = pd.DataFrame(rng.normal(size=(49, 2)), columns=old.columns)
    new["latency"] += 2 * new["upstream"] + 1

    expected = gcm.distribution_change_linear(graph, old, new, "latency")
    assert gcm.distribution_change_linear(graph, old, new, "latency") == expected
    assert sum(expected.values()) == pytest.approx(new["latency"].mean() - old["latency"].mean())
    units = pd.Series({"upstream": 1e-15, "latency": 1000})
    assert gcm.distribution_change_linear(graph, old * units, new * units, "latency") == pytest.approx(
        {node: value * 1000 for node, value in expected.items()}
    )


def test_small_shift_in_root_mean_is_invariant_to_a_large_shared_offset():
    graph = nx.DiGraph()
    graph.add_node("X")
    old = pd.DataFrame({"X": [1e16, 1e16 + 2]})
    new = pd.DataFrame({"X": [1e16 + 2, 1e16 + 4]})

    assert gcm.distribution_change_linear(graph, old, new, "X") == {"X": 2.0}


@pytest.mark.parametrize("residual", [1.0, 1e-20, 1e-310])
def test_extreme_cancellation_preserves_the_residual_in_both_directions(residual):
    graph = nx.DiGraph()
    graph.add_node("X")
    old = pd.DataFrame({"X": [0.0]})
    new = pd.DataFrame({"X": [1e308, -1e308, residual]})

    assert gcm.distribution_change_linear(graph, old, new, "X") == {"X": residual / 3}
    assert gcm.distribution_change_linear(graph, new, old, "X") == {"X": -residual / 3}


def test_row_order_does_not_matter_when_a_partial_sum_overflows():
    graph = nx.DiGraph()
    graph.add_node("X")
    old = pd.DataFrame({"X": [0.0]})
    new = pd.DataFrame({"X": [1e308, 1e308, -1e308, -1e308, 1.0]})

    for data in (new, new.iloc[[0, 2, 1, 3, 4]]):
        assert gcm.distribution_change_linear(graph, old, data, "X") == {"X": 0.2}


@pytest.mark.parametrize("residual", [1.0, 1e-20])
def test_extreme_cancellation_propagates_through_a_fitted_identity_mechanism(residual):
    graph = nx.DiGraph([("X", "Y")])
    old = pd.DataFrame({"X": [1e308, -1e308, 0.0]})
    new = pd.DataFrame({"X": [1e308, -1e308, residual]})

    values = gcm.distribution_change_linear(graph, old.assign(Y=old.X), new.assign(Y=new.X), "Y")
    assert values["X"] == pytest.approx(residual / 3, rel=1e-14, abs=0)
    assert values["Y"] == pytest.approx(0.0, abs=residual * 1e-14)


def test_small_regime_retains_full_rank_when_the_other_regime_has_extreme_values():
    graph = nx.DiGraph([("X", "Y")])
    old = pd.DataFrame({"X": [1e308, -1e308, 0.0]})
    new = pd.DataFrame({"X": [-1e-20, 0.0, 4e-20]})

    values = gcm.distribution_change_linear(graph, old.assign(Y=old.X), new.assign(Y=3 * new.X), "Y")
    assert values["X"] == pytest.approx(2e-20, rel=1e-14, abs=0)
    assert values["Y"] == pytest.approx(1e-20, rel=1e-14, abs=0)


@pytest.mark.parametrize("shift", [1.0, 1e-100])
def test_extreme_finite_observations_with_representable_attribution(shift):
    graph = nx.DiGraph()
    graph.add_node("X")
    old = pd.DataFrame({"X": [-1e308, 1e308]})
    new = pd.DataFrame({"X": [shift]})

    assert gcm.distribution_change_linear(graph, old, new, "X") == {"X": shift}
    with pytest.raises(ValueError, match="floating-point range"):
        gcm.distribution_change_linear(graph, old.iloc[:1], old.iloc[1:], "X")


def test_cancelling_observations_are_invariant_to_row_order():
    graph = nx.DiGraph()
    graph.add_node("Y")
    old = pd.DataFrame({"Y": [1e16, -1e16, 1.0]})
    new = old.iloc[[2, 0, 1]].copy()

    assert gcm.distribution_change_linear(graph, old, new, "Y") == {"Y": 0.0}
    assert gcm.distribution_change_linear(graph, old, pd.DataFrame({"Y": [0.0]}), "Y") == {"Y": -1 / 3}


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64"])
def test_integer_means_and_slopes_preserve_single_tick_changes_above_float_precision(dtype):
    graph = nx.DiGraph([("X", "Y")])
    ticks = np.arange(4, dtype=np.int64) + 1_700_000_000_000_000_000
    old = pd.DataFrame({"X": pd.array(ticks, dtype=dtype), "Y": [1.0, 2.0, 3.0, 4.0]})
    new = old.assign(X=pd.array(ticks + 1, dtype=dtype), Y=old.Y + 1)

    assert gcm.distribution_change_linear(graph, old, new, "X") == {"X": 1.0}
    assert gcm.distribution_change_linear(graph, old, new, "Y") == pytest.approx({"X": 1, "Y": 0})
    pd.testing.assert_series_equal(old.X, pd.Series(pd.array(ticks, dtype=dtype), name="X"))


def test_shift_in_variance_alone_has_zero_mean_attribution():
    graph = nx.DiGraph([("X", "Y")])
    old = pd.DataFrame({"X": [-2, 2], "Y": [-1, 1]})
    new = pd.DataFrame({"X": [-4, 4], "Y": [-2, 2]})

    assert gcm.distribution_change_linear(graph, old, new, "Y") == pytest.approx({"X": 0, "Y": 0}, abs=1e-12)


def test_root_target_needs_only_its_own_column_and_one_observation():
    graph = nx.DiGraph([("root", "other")])
    old = pd.DataFrame({"root": pd.array([1], dtype="Int64")})
    new = pd.DataFrame({"root": [4, 6], "extra": ["a", "b"]})

    assert gcm.distribution_change_linear(graph, old, new, "root") == {"root": 4.0}


@pytest.mark.parametrize(
    "invalid, message",
    [
        (pd.DataFrame({"X": [0, 1]}), "Missing columns"),
        (pd.DataFrame([[0, 1, 2]], columns=["X", "Y", "Y"]), "unique"),
        (pd.DataFrame({"X": pd.Categorical(["a", "b"]), "Y": [0, 1]}), "real-valued"),
        (pd.DataFrame({"X": [0j, 1j], "Y": [0, 1]}), "real-valued"),
        (pd.DataFrame({"X": [True, False], "Y": [0, 1]}), "real-valued"),
        (pd.DataFrame({"X": [0, np.inf], "Y": [0, 1]}), "finite"),
        (pd.DataFrame({"X": pd.array([1, None], dtype="Int64"), "Y": [0, 1]}), "finite"),
        (pd.DataFrame({"X": [], "Y": []}), "at least one"),
        (pd.DataFrame({"X": [1], "Y": [2]}), "full-rank"),
        (pd.DataFrame({"X": [0.1] * 11, "Y": range(11)}), "full-rank"),
    ],
)
def test_unidentified_or_invalid_data_has_an_informative_error(invalid, message):
    graph = nx.DiGraph([("X", "Y")])
    valid = pd.DataFrame({"X": [0, 1, 2], "Y": [1, 2, 3]})

    with pytest.raises(ValueError, match=message):
        gcm.distribution_change_linear(graph, valid, invalid, "Y")


def test_collinear_parents_cannot_identify_separate_counterfactual_mechanisms():
    graph = nx.DiGraph([("X", "Y"), ("Z", "Y")])
    old = pd.DataFrame({"X": [0, 1, 0, 1], "Z": [1, 0, 0, 1], "Y": [1, 1, 0, 2]})
    new = old.assign(Z=5 + 2 * old.X)

    with pytest.raises(ValueError, match="node 'Y'.*full-rank"):
        gcm.distribution_change_linear(graph, old, new, "Y")


def test_graph_and_target_are_validated():
    graph = nx.DiGraph([("X", "Y")])
    data = pd.DataFrame({"X": [0, 1], "Y": [2, 3]})

    with pytest.raises(ValueError, match="node|Node"):
        gcm.distribution_change_linear(graph, data, data, "Z")
    with pytest.raises(ValueError, match="directed"):
        gcm.distribution_change_linear(graph.to_undirected(), data, data, "Y")
    with pytest.raises(ValueError, match="one edge"):
        gcm.distribution_change_linear(nx.MultiDiGraph(graph), data, data, "Y")
    graph.add_edge("Y", "X")
    with pytest.raises(RuntimeError, match="cycle"):
        gcm.distribution_change_linear(graph, data, data, "Y")
