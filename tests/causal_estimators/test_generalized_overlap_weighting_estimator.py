import networkx as nx
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression

from dowhy import CausalModel
from dowhy.causal_estimators.generalized_overlap_weighting_estimator import GeneralizedOverlapWeightingEstimator


class StratumPropensity(BaseEstimator):
    """Known assignment probabilities for the two strata, in reverse class order."""

    def __init__(self, probabilities=((0.7, 0.2, 0.1), (0.2, 0.3, 0.5))):
        self.probabilities = probabilities

    def fit(self, X, y):
        self.classes_ = np.sort(y.unique())[::-1]
        return self

    def predict_proba(self, X):
        return np.asarray(self.probabilities)[np.asarray(X.iloc[:, 0], dtype=int), ::-1]


def make_data():
    # Equal-size strata with observed counts exactly equal to the assignment probabilities.
    treatment = np.concatenate([np.repeat([0, 1, 2], [70, 20, 10]), np.repeat([0, 1, 2], [20, 30, 50])])
    x = np.repeat([0, 1], 100)
    return pd.DataFrame({"X": x, "T": treatment, "Y": x + treatment * (1 + x)})


def identify(data, adjustment=True):
    graph = nx.DiGraph([("T", "Y")])
    if adjustment:
        graph.add_edges_from([("X", "T"), ("X", "Y")])
    model = CausalModel(data=data, graph=graph, treatment="T", outcome="Y")
    return model, model.identify_effect()


def test_all_arms_target_one_population_with_exact_heterogeneous_effects():
    data = make_data().sample(frac=1, random_state=13)
    original = data.copy()
    model, estimand = identify(data)

    def estimate(treatment, control, fit=False):
        return model.estimate_effect(
            estimand,
            method_name="backdoor.generalized_overlap_weighting",
            target_units="ato",
            treatment_value=treatment,
            control_value=control,
            fit_estimator=fit,
            method_params={"propensity_score_model": StratumPropensity()},
        )

    full = estimate(2, 0, fit=True)
    # h(0)=7/115 and h(1)=3/31, and tau_20(x)=2+2x. The full-population ATE is 3.
    assert full.value == pytest.approx(907 / 281)
    assert full.value == pytest.approx(estimate(2, 1).value + estimate(1, 0).value)
    assert estimate(0, 2).value == pytest.approx(-full.value)
    assert full.estimator._treatment_value == 2
    assert full.estimator._control_value == 0
    assert "ATO" in str(full)
    pd.testing.assert_frame_equal(data, original)


def test_binary_weights_and_duplicate_indices():
    data = make_data().query("T != 2").copy()
    data.index = np.zeros(len(data))
    _, estimand = identify(data)
    probabilities = ((0.8, 0.2), (0.3, 0.7))
    estimator = GeneralizedOverlapWeightingEstimator(estimand, StratumPropensity(probabilities)).fit(data)
    weights = np.asarray(probabilities)[data["X"], 1 - data["T"]]
    expected = np.average(data["Y"][data["T"] == 1], weights=weights[data["T"] == 1]) - np.average(
        data["Y"][data["T"] == 0], weights=weights[data["T"] == 0]
    )
    assert estimator.estimate_effect(data).value == pytest.approx(expected)


def test_extreme_positive_probabilities_keep_rare_arm_contrast_finite():
    data = make_data()
    _, estimand = identify(data)
    tiny = np.nextafter(0.0, 1.0)
    probabilities = ((1.0, tiny, tiny),) * 2
    estimator = GeneralizedOverlapWeightingEstimator(estimand, StratumPropensity(probabilities)).fit(data)
    result = estimator.estimate_effect(data, treatment_value=2)
    assert result.value == pytest.approx(data["Y"][data["T"] == 2].mean() - data["Y"][data["T"] == 0].mean())


def test_fit_and_bootstrap_with_string_labels_and_categorical_confounder():
    data = make_data().assign(T=lambda d: d["T"].map({0: "control", 1: "low", 2: "high"}))
    data["X"] = pd.Categorical(data["X"].map({0: "north", 1: "south"}))
    model, estimand = identify(data)

    def fit():
        return model.estimate_effect(
            estimand,
            method_name="backdoor.generalized_overlap_weighting",
            target_units="ato",
            treatment_value="high",
            control_value="control",
            test_significance=True,
            method_params={
                "random_state": 4,
                "num_simulations": 8,
                "num_null_simulations": 8,
                "propensity_score_model": LogisticRegression(C=1e6, tol=1e-9),
            },
        )

    first, second = fit(), fit()
    assert first.value == pytest.approx(907 / 281, abs=1e-5)
    np.testing.assert_equal(first.get_confidence_intervals(), second.get_confidence_intervals())
    assert np.isfinite(first.get_standard_error())
    assert first.test_stat_significance()["p_value"] == second.test_stat_significance()["p_value"]


def test_intercept_only_propensity_and_singleton_arm():
    data = pd.DataFrame({"T": [1, 2, 2, 4], "Y": [2.0, 3.0, 5.0, 6.0]})
    model, estimand = identify(data, adjustment=False)
    estimate = model.estimate_effect(
        estimand,
        method_name="backdoor.generalized_overlap_weighting",
        target_units="ato",
        treatment_value=4,
        control_value=2,
    )
    assert estimate.value == pytest.approx(2)


@pytest.mark.parametrize(
    "probabilities,message",
    [
        (((0.8, 0.2), (0.8, 0.2)), "one probability"),
        (((0, 0.5, 0.5),) * 2, "strictly positive"),
        (((np.nan, 0.5, 0.5),) * 2, "strictly positive"),
        (((0.2, 0.3, 0.4),) * 2, "sum to one"),
    ],
)
def test_rejects_invalid_propensities(probabilities, message):
    data = make_data()
    _, estimand = identify(data)
    estimator = GeneralizedOverlapWeightingEstimator(estimand, StratumPropensity(probabilities)).fit(data)
    with pytest.raises(ValueError, match=message):
        estimator.estimate_effect(data)


@pytest.mark.parametrize("levels", [(0, 1, 2), ("low", "medium", "high")])
def test_pairwise_contrast_rejects_the_same_level(levels):
    data = make_data()
    data["T"] = data["T"].map(dict(enumerate(levels)))
    model, estimand = identify(data)
    with pytest.raises(ValueError, match="two distinct fitted treatment levels"):
        model.estimate_effect(
            estimand,
            method_name="backdoor.generalized_overlap_weighting",
            target_units="ato",
            treatment_value=levels[1],
            control_value=levels[1],
        )


def test_validation_preserves_the_population_and_contrast():
    data = make_data()
    model, estimand = identify(data)
    with pytest.raises(ValueError, match="target_units='ato'"):
        model.estimate_effect(estimand, method_name="backdoor.generalized_overlap_weighting")
    estimator = GeneralizedOverlapWeightingEstimator(estimand)
    with pytest.raises(NotFittedError):
        estimator.estimate_effect(data)
    with pytest.raises(ValueError, match="two observed"):
        estimator.fit(data.query("T == 1"))
    with pytest.raises(ValueError, match="missing treatment"):
        estimator.fit(data.assign(T=lambda d: d["T"].replace(1, np.nan)))
    estimator.fit(data)
    for control in (0, 3):
        with pytest.raises(ValueError, match="contrast values"):
            estimator.estimate_effect(data, treatment_value=3, control_value=control)
    with pytest.raises(ValueError, match="contrast levels"):
        estimator.estimate_effect(data.query("T == 2"))
    with pytest.raises(ValueError, match="match fitted"):
        estimator.estimate_effect(data.assign(T=5))
    with pytest.raises(ValueError, match="finite outcomes"):
        estimator.estimate_effect(data.assign(Y=np.inf))
    resampled = estimator.get_new_estimator_object(estimand)
    with pytest.raises(ValueError, match="every treatment level"):
        resampled.fit(data.query("T != 2"))


def test_failed_refit_preserves_encoder_and_successful_refit_accepts_new_arms():
    data = make_data().assign(X=lambda d: pd.Categorical(d.X.map({0: "first", 1: "second"})))
    _, estimand = identify(data)
    estimator = GeneralizedOverlapWeightingEstimator(estimand).fit(data)
    original = estimator.estimate_effect(data)
    mixed = data.assign(X="new", T=np.linspace(0.01, 0.99, num=len(data)))
    with pytest.raises(ValueError, match="continuous"):
        estimator.fit(mixed)
    assert estimator.estimate_effect(data).value == pytest.approx(original.value)
    new_data = data.assign(T=data["T"] + 5, X=lambda d: d.X.cat.rename_categories(["left", "right"]))
    estimator.fit(new_data)
    assert estimator.estimate_effect(new_data, treatment_value=6, control_value=5).value == pytest.approx(
        original.value
    )
    assert original.estimator.estimate_effect(data).value == pytest.approx(original.value)


def test_collinear_adjustment_variables_and_general_adjustment():
    data = make_data().assign(Z=lambda d: d.X)
    graph = nx.DiGraph([("T", "Y"), ("X", "T"), ("X", "Y"), ("Z", "T"), ("Z", "Y")])
    model = CausalModel(data, treatment="T", outcome="Y", graph=graph)
    estimand = model.identify_effect()
    estimate = model.estimate_effect(
        estimand,
        method_name="general_adjustment.generalized_overlap_weighting",
        target_units="ato",
        treatment_value=2,
        control_value=0,
        method_params={"propensity_score_model": LogisticRegression(C=1e6, tol=1e-9)},
    )
    assert estimate.value == pytest.approx(907 / 281, abs=1e-5)


def test_extra_resampled_treatment_level_rejected():
    data = make_data().replace({"T": {0: 1, 1: 2, 2: 4}})
    _, estimand = identify(data)
    estimator = GeneralizedOverlapWeightingEstimator(estimand).fit(data)
    resampled = estimator.get_new_estimator_object(estimand)
    with pytest.raises(ValueError, match="placebo_type='permute'"):
        resampled.fit(pd.concat([data, data.iloc[[0]].assign(T=3)]))


def test_large_outcomes_only_fail_for_unrepresentable_contrasts():
    data = pd.DataFrame({"T": [0, 0, 1, 1], "Y": [1e308] * 4})
    model, estimand = identify(data, adjustment=False)
    estimate = model.estimate_effect(estimand, method_name="backdoor.generalized_overlap_weighting", target_units="ato")
    assert estimate.value == 0
    mixed = data.assign(Y=[-1e308, 1e308, 1e308, 1e308])
    assert estimate.estimator.estimate_effect(mixed).value == pytest.approx(1e308)
    with pytest.raises(ValueError, match="outside the floating-point range"):
        estimate.estimator.estimate_effect(data.assign(Y=[-1e308, -1e308, 1e308, 1e308]))


def test_earlier_contrast_preserves_the_fitted_adjustment_set():
    rng = np.random.default_rng(18)
    data = make_data().rename(columns={"X": "A"})
    data["B"] = data.A + rng.normal(size=len(data))
    graph = nx.DiGraph([("A", "T"), ("A", "B"), ("B", "Y"), ("T", "Y")])
    model = CausalModel(data, treatment="T", outcome="Y", graph=graph)
    estimand = model.identify_effect()
    # Both blocking sets are valid; use distinct choices to exercise the public identification methods.
    estimand.set_backdoor_variables(["A"], key="backdoor")
    estimand.set_general_adjustment_variables(["B"], key=estimand.default_adjustment_set_id)
    params = {"random_state": 7, "num_simulations": 8}
    first = model.estimate_effect(
        estimand, method_name="backdoor.generalized_overlap_weighting", target_units="ato", method_params=params
    )
    model.estimate_effect(
        estimand,
        method_name="general_adjustment.generalized_overlap_weighting",
        target_units="ato",
        method_params=params,
    )
    assert first.target_estimand.get_adjustment_set() == ["A"]
    assert first.estimator.estimate_effect(data).value == pytest.approx(first.value)
    assert np.isfinite(first.get_standard_error())
