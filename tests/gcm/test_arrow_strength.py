import random
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from flaky import flaky
from pytest import approx
from scipy import stats
from sklearn.metrics import mutual_info_score
from sklearn.tree import DecisionTreeClassifier

from dowhy.gcm import (
    AdditiveNoiseModel,
    ClassifierFCM,
    EmpiricalDistribution,
    ProbabilisticCausalModel,
    ScipyDistribution,
    arrow_strength,
    fit,
)
from dowhy.gcm.auto import assign_causal_mechanisms
from dowhy.gcm.divergence import auto_estimate_kl_divergence, estimate_kl_divergence_continuous_knn
from dowhy.gcm.influence import arrow_strength_of_model
from dowhy.gcm.ml import (
    SklearnClassificationModel,
    create_linear_regressor,
    create_linear_regressor_with_given_parameters,
    create_logistic_regression_classifier,
)


@pytest.fixture
def preserve_random_generator_state():
    numpy_state = np.random.get_state()
    random_state = random.getstate()
    yield
    np.random.set_state(numpy_state)
    random.setstate(random_state)


@flaky(max_runs=5)
def test_given_kl_divergence_attribution_func_when_estimate_arrow_strength_then_returns_expected_results():
    causal_strengths = arrow_strength(
        _create_causal_model(), "X2", difference_estimation_func=estimate_kl_divergence_continuous_knn
    )

    assert causal_strengths[("X0", "X2")] == approx(1.2, abs=0.2)
    assert causal_strengths[("X1", "X2")] == approx(0.3, abs=0.1)


@flaky(max_runs=5)
def test_given_continuous_data_with_default_attribution_func_when_estimate_arrow_strength_then_returns_expected_results():
    causal_strengths = arrow_strength(_create_causal_model(), "X2")

    # By default, the strength is measure with respect to the variance.
    assert causal_strengths[("X0", "X2")] == approx(9, abs=0.5)
    assert causal_strengths[("X1", "X2")] == approx(1, abs=0.2)


@flaky(max_runs=3)
def test_given_gcm_with_misspecified_mechanism_when_evaluate_arrow_strength_with_observational_data_then_gives_expected_results():
    causal_model = ProbabilisticCausalModel(nx.DiGraph([("X1", "X2"), ("X0", "X2")]))
    # Here, we misspecified the mechanism on purpose by setting scale to 1 instead of 2.
    causal_model.set_causal_mechanism("X0", ScipyDistribution(stats.norm, loc=0, scale=1))
    causal_model.set_causal_mechanism("X1", ScipyDistribution(stats.norm, loc=0, scale=1))
    causal_model.set_causal_mechanism("X2", AdditiveNoiseModel(prediction_model=create_linear_regressor()))

    X0 = np.random.normal(0, 2, 2000)  # The standard deviation in the data is actually 2.
    X1 = np.random.normal(0, 1, 2000)

    test_data = pd.DataFrame({"X0": X0, "X1": X1, "X2": X0 + X1 + np.random.normal(0, 0.2, X0.shape[0])})
    fit(causal_model, test_data)

    # If we provide the observational data here, we can mitigate the misspecification of the causal mechanism.
    causal_strengths = arrow_strength(
        causal_model, "X2", parent_samples=test_data, difference_estimation_func=lambda x, y: np.var(y) - np.var(x)
    )
    assert causal_strengths[("X0", "X2")] == approx(4, abs=0.5)
    assert causal_strengths[("X1", "X2")] == approx(1, abs=0.1)


@flaky(max_runs=5)
def test_given_categorical_target_node_when_estimate_arrow_strength_of_model_classifier_then_returns_expected_result():
    X = np.random.random((1000, 5))
    Y = []

    for n in X:
        if (n[0] + n[1] + np.random.random(1)) > 1.5:
            Y.append(0)
        else:
            Y.append(1)

    classifier_sem = ClassifierFCM(create_logistic_regression_classifier())
    classifier_sem.fit(X, np.array(Y).astype(str))

    assert arrow_strength_of_model(classifier_sem, X) == approx(np.array([0.13, 0.13, 0, 0, 0]), abs=0.05)


@pytest.mark.parametrize("parent_probability", [0.5, 0.1, 0.01])
@pytest.mark.parametrize("flip_probability", [0.1, 0])
@pytest.mark.parametrize(
    "difference_estimation_func",
    [
        None,
        auto_estimate_kl_divergence,
        lambda old, new: stats.entropy(np.mean(old, axis=0), np.mean(new, axis=0)),
    ],
)
def test_given_single_categorical_parent_when_estimate_arrow_strength_then_returns_mutual_information(
    parent_probability, flip_probability, difference_estimation_func
):
    X = np.repeat(["a", "b"], [round(2000 * parent_probability), round(2000 * (1 - parent_probability))])
    Y = X.copy()
    for value, other in [("a", "b"), ("b", "a")]:
        Y[np.flatnonzero(X == value)[: round(np.sum(X == value) * flip_probability)]] = other
    data = pd.DataFrame({"X": X, "Y": Y}, dtype=object)

    causal_strengths = arrow_strength(
        _fit_categorical_model(data), "Y", parent_samples=data, difference_estimation_func=difference_estimation_func
    )

    # Removing the only edge makes X and Y independent. The KL divergence between the original and the resulting joint
    # distribution is therefore the mutual information of X and Y.
    assert causal_strengths[("X", "Y")] == approx(mutual_info_score(X, Y), abs=1e-6)


@pytest.mark.parametrize("parent_probability", [0.5, 0.1, 0.013])
@pytest.mark.parametrize("deterministic", [False, True])
def test_given_continuous_and_categorical_parent_when_estimate_arrow_strength_then_returns_exact_strength(
    parent_probability, deterministic
):
    rng = np.random.default_rng(0)
    X = np.repeat(["a", "b"], [round(2000 * parent_probability), round(2000 * (1 - parent_probability))])
    Z = rng.normal(size=2000)
    Y = X if deterministic else np.where(rng.random(2000) < 1 / (1 + np.exp(4 * (X == "b") - 2 - Z)), "a", "b")
    data = pd.DataFrame({"X": X.astype(object), "Z": Z, "Y": Y.astype(object)})
    causal_model = _fit_categorical_model(data)

    # The distribution after removing the edge is the average over the two values of X, while Z is kept.
    probabilities_a, probabilities_b = [
        causal_model.causal_mechanism("Y").estimate_probabilities(data[["X", "Z"]].assign(X=value).to_numpy())
        for value in ["a", "b"]
    ]
    expected_strength = np.mean(
        stats.entropy(
            np.where((X == "a")[:, np.newaxis], probabilities_a, probabilities_b),
            parent_probability * probabilities_a + (1 - parent_probability) * probabilities_b,
            axis=1,
        )
    )

    causal_strengths = arrow_strength(causal_model, "Y", parent_samples=data)
    assert causal_strengths[("X", "Y")] == approx(expected_strength, abs=1e-6)


def test_given_20_categories_and_minimal_settings_when_estimate_arrow_strength_then_uses_all_categories():
    X = np.array(list("abcdefghijklmnopqrst") * 50, dtype=object)
    data = pd.DataFrame({"X": X, "Z": [0] * 1000, "Y": np.where(X == "t", "a", "b").astype(object)})

    causal_strengths = arrow_strength(
        _fit_categorical_model(data), "Y", parent_samples=data, tolerance=1, max_num_runs=0
    )

    assert causal_strengths[("X", "Y")] == approx(stats.entropy([1, 19]))


def test_given_input_subsets_and_categorical_target_node_when_estimate_arrow_strength_of_model_then_removes_edges_jointly():
    X = np.array([["a", "a"], ["a", "b"], ["b", "a"], ["b", "b"]] * 250, dtype=object)
    data = pd.DataFrame({"X0": X[:, 0], "X1": X[:, 1], "Y": np.where(X[:, 0] == X[:, 1], "a", "b").astype(object)})
    target_model = _fit_categorical_model(data).causal_mechanism("Y")

    assert arrow_strength_of_model(target_model, X, input_subsets=[[], [0], [0, 1]]) == approx(
        np.array([0, np.log(2), np.log(2)])
    )


def test_given_missing_values_and_categorical_target_node_when_estimate_arrow_strength_then_treats_them_as_one_value():
    data = pd.DataFrame({"X": [0, 1, np.nan, np.nan] * 250, "Z": [0] * 1000, "Y": ["a", "a", "b", "b"] * 250})

    causal_strengths = arrow_strength(
        _fit_categorical_model(data.astype({"Y": object})), "Y", parent_samples=data, tolerance=0
    )

    assert causal_strengths[("X", "Y")] == approx(np.log(2))


@pytest.mark.parametrize("dtype", [int, bool])
def test_given_classifier_with_integer_probabilities_when_estimate_arrow_strength_then_returns_expected_strength(dtype):
    data = pd.DataFrame({"X": ["a", "b"] * 500, "Z": ["a"] * 1000, "Y": ["a", "b"] * 500}, dtype=object)
    target_model = _fit_categorical_model(data).causal_mechanism("Y")

    with patch.object(
        target_model,
        "estimate_probabilities",
        lambda X: np.column_stack([X[:, 0] == "a", X[:, 0] == "b"]).astype(dtype),
    ):
        causal_strengths = arrow_strength_of_model(target_model, data[["X", "Z"]].to_numpy(), n_jobs=1)

    assert causal_strengths == approx(np.array([np.log(2), 0]))


def test_given_parent_with_numbers_and_text_when_estimate_arrow_strength_then_returns_expected_strength():
    X = np.array([str(i) if i % 2 else i for i in range(200)] + [0] * 200, dtype=object)
    data = pd.DataFrame({"X": X, "Z": [0] * 400, "Y": np.where(X.astype(int) < 100, "a", "b").astype(object)})

    causal_strengths = arrow_strength(_fit_categorical_model(data), "Y", parent_samples=data)

    assert causal_strengths[("X", "Y")] == approx(stats.entropy([300, 100]), abs=0.05)


def test_given_parent_with_many_values_and_repeating_effect_when_estimate_arrow_strength_then_returns_expected_strength():
    X = np.array([f"{product}{size}" for product in range(100, 200) for size in "LS"] * 5, dtype=object)
    data = pd.DataFrame({"X": X, "Z": [0] * 1000, "Y": np.tile(["a", "b"], 500).astype(object)})

    causal_strengths = arrow_strength(_fit_categorical_model(data), "Y", parent_samples=data)

    assert causal_strengths[("X", "Y")] == approx(np.log(2), abs=0.1)


def test_given_parent_with_many_values_and_many_classes_when_estimate_arrow_strength_then_returns_expected_strength():
    X = np.column_stack([np.arange(1000), np.zeros(1000)])
    target_model = ClassifierFCM(create_logistic_regression_classifier())

    with patch.object(target_model, "estimate_probabilities", lambda X: np.eye(50)[X[:, 0].astype(int) % 50]):
        causal_strengths = arrow_strength_of_model(target_model, X, n_jobs=1)

    assert causal_strengths == approx(np.array([np.log(50), 0]), abs=0.25)


def test_given_few_samples_when_estimate_arrow_strength_then_uses_all_values_up_to_limit():
    X = np.append(np.arange(60), np.arange(50))
    data = pd.DataFrame({"X": X, "Z": [0] * 110, "Y": np.where(X == 59, "a", "b").astype(object)})

    causal_strengths = arrow_strength(_fit_categorical_model(data), "Y", parent_samples=data)

    assert causal_strengths[("X", "Y")] == approx(stats.entropy([1, 109]), abs=1e-6)


# With two parents, one of every 10 consecutive values of X is evaluated. This always includes 2 of 20 rare values, but
# only by chance one of 5.
@pytest.mark.parametrize(
    "parents, num_rare, max_error",
    [(["X"], 25, 1e-6), (["X", "Z"], 300, 1e-6), (["X", "Z"], 20, 1e-6), (["X", "Z"], 5, 0.3)],
)
def test_given_continuous_parent_with_rare_effect_when_estimate_arrow_strength_then_returns_expected_strength(
    parents, num_rare, max_error
):
    data = pd.DataFrame(np.random.default_rng(0).normal(size=(1000, 2)), columns=["X", "Z"])[parents]
    data["Y"] = np.where(data["X"].rank() > 1000 - num_rare, "a", "b").astype(object)

    causal_strengths = arrow_strength(_fit_categorical_model(data), "Y", parent_samples=data)

    assert causal_strengths[("X", "Y")] == approx(stats.entropy([num_rare, 1000 - num_rare]), rel=max_error)


@pytest.mark.parametrize("max_num_runs, num_values", [(5000, 100), (50, 50)])
def test_given_continuous_parents_and_categorical_target_node_when_estimate_arrow_strength_then_limits_evaluations(
    max_num_runs, num_values
):
    data = pd.DataFrame(np.random.default_rng(0).normal(size=(1000, 2)), columns=["X", "Z"])
    data["Y"] = np.where(data["X"] > 1, "a", "b").astype(object)
    causal_model = _fit_categorical_model(data)

    with patch.object(
        causal_model.causal_mechanism("Y"),
        "estimate_probabilities",
        side_effect=causal_model.causal_mechanism("Y").estimate_probabilities,
    ) as estimate_probabilities:
        arrow_strength(
            causal_model,
            "Y",
            parent_samples=data,
            num_samples_conditional=400,
            max_num_runs=max_num_runs,
            n_jobs=1,
        )

    # For each of the two parents, 800 samples are evaluated with their original values and with num_values other ones.
    assert [len(call.args[0]) for call in estimate_probabilities.call_args_list] == [800] * 2 * (num_values + 1)


def test_given_fixed_random_seed_when_estimate_arrow_strength_then_return_deterministic_result(
    preserve_random_generator_state,
):
    causal_model = ProbabilisticCausalModel(nx.DiGraph([("X1", "X2"), ("X0", "X2")]))
    causal_model.set_causal_mechanism("X1", ScipyDistribution(stats.norm, loc=0, scale=1))
    causal_model.set_causal_mechanism("X0", ScipyDistribution(stats.norm, loc=0, scale=1))
    causal_model.set_causal_mechanism("X2", AdditiveNoiseModel(prediction_model=create_linear_regressor()))

    X0 = np.random.normal(0, 1, 1000)
    X1 = np.random.normal(0, 1, 1000)

    test_data = pd.DataFrame({"X0": X0, "X1": X1, "X2": 3 * X0 + X1 + np.random.normal(0, 0.2, X0.shape[0])})
    fit(causal_model, test_data)

    causal_strengths_1 = arrow_strength(causal_model, "X2", max_num_runs=5, n_jobs=-1)
    causal_strengths_2 = arrow_strength(causal_model, "X2", max_num_runs=5, n_jobs=-1)

    assert causal_strengths_1[("X0", "X2")] != causal_strengths_2[("X0", "X2")]
    assert causal_strengths_1[("X1", "X2")] != causal_strengths_2[("X1", "X2")]

    np.random.seed(0)
    causal_strengths_1 = arrow_strength(causal_model, "X2", max_num_runs=5, n_jobs=-1)
    np.random.seed(0)
    causal_strengths_2 = arrow_strength(causal_model, "X2", max_num_runs=5, n_jobs=-1)

    assert causal_strengths_1[("X0", "X2")] == causal_strengths_2[("X0", "X2")]
    assert causal_strengths_1[("X1", "X2")] == causal_strengths_2[("X1", "X2")]


@flaky(max_runs=3)
def test_given_misspecified_graph_when_estimating_direct_arrow_strength_with_observed_data_then_returns_correct_result():
    Z = np.random.normal(0, 1, 1000)
    X0 = Z + np.random.normal(0, 1, 1000)
    X1 = Z + 2 * X0 + np.random.normal(0, 1, 1000)
    X2 = X0 + X1

    data = pd.DataFrame({"Z": Z, "X0": X0, "X1": X1, "X2": X2})

    # Missing connection between X0 and X1.
    # For X0 and X1, we set the ground truth noise to further emphasize the misspecification. The inferred noise of X1
    # would otherwise have a dependency with Z due to the missing connection with X0.
    causal_model_without = ProbabilisticCausalModel(nx.DiGraph([("Z", "X0"), ("Z", "X1"), ("X0", "X2"), ("X1", "X2")]))
    causal_model_without.set_causal_mechanism(
        "X0", AdditiveNoiseModel(create_linear_regressor(), ScipyDistribution(stats.norm, loc=0, scale=1))
    )
    causal_model_without.set_causal_mechanism(
        "X1", AdditiveNoiseModel(create_linear_regressor(), ScipyDistribution(stats.norm, loc=0, scale=1))
    )
    assign_causal_mechanisms(causal_model_without, data)
    fit(causal_model_without, data)

    # Modelling connection between X0 and X1 explicitly.
    causal_model_with = ProbabilisticCausalModel(
        nx.DiGraph([("Z", "X0"), ("Z", "X1"), ("X0", "X1"), ("X0", "X2"), ("X1", "X2")])
    )
    causal_model_with.set_causal_mechanism(
        "X0", AdditiveNoiseModel(create_linear_regressor(), ScipyDistribution(stats.norm, loc=0, scale=1))
    )
    causal_model_with.set_causal_mechanism(
        "X1", AdditiveNoiseModel(create_linear_regressor(), ScipyDistribution(stats.norm, loc=0, scale=1))
    )
    assign_causal_mechanisms(causal_model_with, data, override_models=False)
    fit(causal_model_with, data)

    strength_missing_edge = arrow_strength(causal_model_without, "X2", parent_samples=data)
    strength_with_edge = arrow_strength(causal_model_with, "X2")

    assert strength_missing_edge[("X0", "X2")] == approx(strength_with_edge[("X0", "X2")], abs=0.2)
    assert strength_missing_edge[("X1", "X2")] == approx(strength_with_edge[("X1", "X2")], abs=1)


@flaky(max_runs=3)
def test_given_gcm_with_misspecified_mechanism_when_evaluate_arrow_strength_with_observational_data_then_gives_expected_results():
    causal_model = ProbabilisticCausalModel(nx.DiGraph([("X1", "X2"), ("X0", "X2")]))
    # Here, we misspecify the mechanism on purpose by setting scale to 1 instead of 2.
    causal_model.set_causal_mechanism("X0", ScipyDistribution(stats.norm, loc=0, scale=1))
    causal_model.set_causal_mechanism("X1", ScipyDistribution(stats.norm, loc=0, scale=1))
    causal_model.set_causal_mechanism("X2", AdditiveNoiseModel(prediction_model=create_linear_regressor()))

    X0 = np.random.normal(0, 2, 2000)  # The standard deviation in the data is actually 2.
    X1 = np.random.normal(0, 1, 2000)

    test_data = pd.DataFrame({"X0": X0, "X1": X1, "X2": X0 + X1 + np.random.normal(0, 0.2, X0.shape[0])})
    fit(causal_model, test_data)

    # If we provide the observational data here, we can mitigate the misspecification of the causal mechanism.
    causal_strengths = arrow_strength(
        causal_model, "X2", parent_samples=test_data, difference_estimation_func=lambda x, y: np.var(y) - np.var(x)
    )
    assert causal_strengths[("X0", "X2")] == approx(4, abs=0.5)
    assert causal_strengths[("X1", "X2")] == approx(1, abs=0.1)


def test_given_less_samples_than_num_conditionals_specified_when_evaluate_arrow_strength_with_observational_data_then_does_not_throw_error():
    causal_model = ProbabilisticCausalModel(nx.DiGraph([("X0", "X1")]))
    causal_model.set_causal_mechanism("X0", ScipyDistribution(stats.norm, loc=0, scale=1))
    causal_model.set_causal_mechanism("X1", AdditiveNoiseModel(prediction_model=create_linear_regressor()))

    X0 = np.random.normal(0, 1, 10)
    X1 = np.random.normal(0, 1, 10)

    test_data = pd.DataFrame({"X0": X0, "X1": X1})
    fit(causal_model, test_data)

    arrow_strength(causal_model, "X1", parent_samples=test_data, num_samples_conditional=10000)


def _create_causal_model():
    causal_model = ProbabilisticCausalModel(nx.DiGraph([("X1", "X2"), ("X0", "X2")]))
    causal_model.set_causal_mechanism("X1", ScipyDistribution(stats.norm, loc=0, scale=1))
    causal_model.set_causal_mechanism("X0", ScipyDistribution(stats.norm, loc=0, scale=1))
    causal_model.set_causal_mechanism(
        "X2",
        AdditiveNoiseModel(
            prediction_model=create_linear_regressor_with_given_parameters([3, 1]),
            noise_model=ScipyDistribution(stats.norm, loc=0, scale=1),
        ),
    )

    X0 = np.random.normal(0, 1, 1000)
    X1 = np.random.normal(0, 1, 1000)

    test_data = pd.DataFrame({"X0": X0, "X1": X1, "X2": 3 * X0 + X1 + np.random.normal(0, 1, X0.shape[0])})
    fit(causal_model, test_data)

    return causal_model


def _fit_categorical_model(data):
    causal_model = ProbabilisticCausalModel(nx.DiGraph([(parent, "Y") for parent in data.columns.drop("Y")]))
    for parent in data.columns.drop("Y"):
        causal_model.set_causal_mechanism(parent, EmpiricalDistribution())
    causal_model.set_causal_mechanism(
        "Y", ClassifierFCM(SklearnClassificationModel(DecisionTreeClassifier(max_depth=4)))
    )
    fit(causal_model, data)

    return causal_model
