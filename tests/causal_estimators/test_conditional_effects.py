"""
Regression tests for conditional effect estimation across effect modifiers.

`_estimate_conditional_effects` previously called
`groupby(...).apply(fn, include_groups=True)`, which raises
`ValueError: include_groups=True is no longer allowed` on pandas >= 3.0.
These tests confirm conditional effects are computed for single and multiple
effect modifiers, and that the estimators can still access the effect-modifier
(grouping) columns during feature construction.

Constant numeric effect modifiers are also covered. Quantile discretization
cannot create bins for a constant column, but it should still produce the one
observed conditional-effect group instead of crashing while constructing the
result index.

Categorical common causes (confounders) are also covered. When effect modifier
strata are formed by groupby, some strata may not contain all categorical levels
of a confounder. The `Encoders` class must reuse the encoder fitted on the full
dataset so that feature dimensions remain consistent across strata (regression
test for https://github.com/py-why/dowhy/issues/401).
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import dowhy.datasets
from dowhy import CausalModel
from dowhy.causal_estimator import CausalEstimator
from dowhy.causal_estimators.linear_regression_estimator import LinearRegressionEstimator
from dowhy.causal_identifier.identified_estimand import IdentifiedEstimand


def _conditional_estimates(num_effect_modifiers, constant_effect_modifiers=False):
    data = dowhy.datasets.linear_dataset(
        beta=10,
        num_common_causes=3,
        num_effect_modifiers=num_effect_modifiers,
        num_samples=2000,
        treatment_is_binary=True,
    )
    if constant_effect_modifiers:
        data["df"].loc[:, data["effect_modifier_names"]] = 0.0
    model = CausalModel(
        data=data["df"],
        treatment=data["treatment_name"],
        outcome=data["outcome_name"],
        graph=data["gml_graph"],
    )
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(identified_estimand, method_name="backdoor.linear_regression")
    return estimate.conditional_estimates


def test_conditional_effects_single_effect_modifier():
    conditional_estimates = _conditional_estimates(num_effect_modifiers=1)
    assert isinstance(conditional_estimates, pd.Series)
    assert len(conditional_estimates) > 0
    assert np.all(np.isfinite(conditional_estimates.values))


def test_conditional_effects_multiple_effect_modifiers():
    conditional_estimates = _conditional_estimates(num_effect_modifiers=2)
    assert isinstance(conditional_estimates, pd.Series)
    assert isinstance(conditional_estimates.index, pd.MultiIndex)
    assert len(conditional_estimates) > 0
    assert np.all(np.isfinite(conditional_estimates.values))


def test_conditional_effects_constant_multiple_effect_modifiers():
    conditional_estimates = _conditional_estimates(num_effect_modifiers=2, constant_effect_modifiers=True)
    assert isinstance(conditional_estimates, pd.Series)
    assert isinstance(conditional_estimates.index, pd.MultiIndex)
    assert conditional_estimates.index.nlevels == 2
    assert len(conditional_estimates) == 1
    assert np.all(np.isfinite(conditional_estimates.values))


def test_conditional_effects_all_missing_multiple_effect_modifiers_returns_empty_multiindex():
    estimator = CausalEstimator(IdentifiedEstimand(None, "treatment", "outcome"))
    estimator._effect_modifier_names = ["modifier_a", "modifier_b"]
    data = pd.DataFrame({"modifier_a": [np.nan], "modifier_b": [np.nan]})

    conditional_estimates = estimator._estimate_conditional_effects(data, lambda _: 0.0)

    assert conditional_estimates.empty
    assert isinstance(conditional_estimates.index, pd.MultiIndex)
    prefix = CausalEstimator.TEMP_CAT_COLUMN_PREFIX
    assert conditional_estimates.index.names == [f"{prefix}modifier_a", f"{prefix}modifier_b"]


def test_categorical_common_cause_consistent_encoding():
    """Regression test for https://github.com/py-why/dowhy/issues/401.

    When effect modifier strata are formed by groupby, some strata may not
    contain all categorical levels of a confounder. The encoder must be fitted
    on the full dataset and reused for each stratum so that feature dimensions
    are consistent with the fitted regression model, avoiding a shape mismatch.

    The categorical confounder has three levels (A, B, C), level C is rare
    (4 % of rows) so it will be absent from many effect-modifier strata. To make
    this deterministic, rows with level C are confined to the top quantile bin
    of the effect modifier, so at least one of the other quantile bins is
    guaranteed to lack level C.
    """
    rng = np.random.default_rng(0)
    n = 2000
    # C is deliberately rare so it will be absent from some strata
    cat_cause = rng.choice(["A", "B", "C"], size=n, p=[0.48, 0.48, 0.04])
    treatment = rng.integers(0, 2, size=n)
    effect_modifier = rng.standard_normal(n)
    # Confine C rows to the top of the effect-modifier range so that they fall
    # into a single quantile bin, guaranteeing at least one other bin has no C.
    is_c = cat_cause == "C"
    effect_modifier[is_c] = effect_modifier[is_c].max() + 10 + rng.standard_normal(is_c.sum()) * 0.01
    outcome = 2.0 * treatment + (cat_cause == "B").astype(float) + 0.5 * effect_modifier + rng.standard_normal(n) * 0.1

    df = pd.DataFrame({"W0": cat_cause, "v0": treatment, "y": outcome, "X0": effect_modifier})

    # Pre-check: with the default number of quantile bins, at least one
    # effect-modifier stratum must not contain level C.
    num_quantiles = CausalEstimator.NUM_QUANTILES_TO_DISCRETIZE_CONT_COLS
    bins = pd.qcut(df["X0"], num_quantiles, duplicates="drop")
    levels_per_bin = df.groupby(bins, observed=True)["W0"].apply(lambda s: set(s.unique()))
    assert any("C" not in levels for levels in levels_per_bin), "Test setup invalid: C present in every stratum"

    model = CausalModel(
        data=df,
        treatment=["v0"],
        outcome="y",
        common_causes=["W0"],
        effect_modifiers=["X0"],
    )
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(identified_estimand, method_name="backdoor.linear_regression")

    # The estimate must succeed without raising a shape-mismatch ValueError
    assert estimate.conditional_estimates is not None
    assert isinstance(estimate.conditional_estimates, pd.Series)
    assert len(estimate.conditional_estimates) > 0
    assert np.all(np.isfinite(estimate.conditional_estimates.values))
    # ATE should be near the true effect of 2.0 (with some tolerance)
    assert abs(estimate.value - 2.0) < 0.5

    # The caller's DataFrame must not be mutated: no temporary categorical
    # columns leaked in, and the original column set is unchanged.
    assert set(df.columns) == {"W0", "v0", "y", "X0"}
    assert not any(col.startswith(CausalEstimator.TEMP_CAT_COLUMN_PREFIX) for col in df.columns)


def _linear_effect_modifier_dataset(seed: int = 42, n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    x = rng.normal(size=n)
    t = rng.normal(size=n) + 0.5 * w
    y = 2.0 * t + 1.0 * t * x + 0.5 * w + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"W": w, "X": x, "T": t, "Y": y})


@pytest.mark.parametrize(
    "method_name,method_params",
    [
        ("backdoor.linear_regression", {}),
        ("backdoor.generalized_linear_model", {"glm_family": sm.families.Gaussian()}),
    ],
)
@pytest.mark.parametrize("control_value,treatment_value", [(0, 2), (1, 0)])
def test_regression_conditional_effects_respect_contrast(method_name, method_params, control_value, treatment_value):
    df = _linear_effect_modifier_dataset()
    model = CausalModel(data=df, treatment="T", outcome="Y", common_causes=["W"], effect_modifiers=["X"])
    estimand = model.identify_effect(proceed_when_unidentifiable=True)

    unit_est = model.estimate_effect(
        estimand,
        method_name=method_name,
        control_value=0,
        treatment_value=1,
        method_params=method_params,
    )
    custom_est = model.estimate_effect(
        estimand,
        method_name=method_name,
        control_value=control_value,
        treatment_value=treatment_value,
        method_params=method_params,
    )

    scale = treatment_value - control_value
    np.testing.assert_allclose(
        custom_est.conditional_estimates.values,
        scale * unit_est.conditional_estimates.values,
        rtol=1e-10,
        atol=1e-10,
    )
    recomputed = custom_est.estimate_conditional_effects()
    np.testing.assert_allclose(
        recomputed.values,
        custom_est.conditional_estimates.values,
        rtol=1e-10,
        atol=1e-10,
    )

    bins = pd.qcut(df["X"], CausalEstimator.NUM_QUANTILES_TO_DISCRETIZE_CONT_COLS, duplicates="drop")
    counts = bins.value_counts(sort=False).to_numpy()
    weighted_cate_mean = np.average(custom_est.conditional_estimates.values, weights=counts)
    assert np.isclose(weighted_cate_mean, custom_est.value, rtol=1e-10, atol=1e-10)


def test_regression_conditional_effects_preserve_state_bootstrap_ci_and_refutation():
    df = _linear_effect_modifier_dataset()
    model = CausalModel(data=df, treatment="T", outcome="Y", common_causes=["W"], effect_modifiers=["X"])
    estimand = model.identify_effect(proceed_when_unidentifiable=True)

    estimate = model.estimate_effect(
        estimand,
        method_name="backdoor.linear_regression",
        control_value=0,
        treatment_value=2,
        target_units="ate",
        confidence_intervals=True,
        method_params={"num_simulations": 40, "random_state": 0},
    )

    assert estimate.estimator._treatment_value == 2
    assert estimate.estimator._control_value == 0
    assert estimate.estimator._target_units == "ate"
    assert "Target units: ate" in str(estimate)

    ci_low, ci_high = estimate.get_confidence_intervals()
    assert ci_low < estimate.value < ci_high

    refutation = model.refute_estimate(
        estimand,
        estimate,
        method_name="data_subset_refuter",
        subset_fraction=0.8,
        num_simulations=5,
        random_state=0,
    )
    assert abs(refutation.new_effect - estimate.value) < 0.5


def test_regression_estimate_effect_fn_defaults_before_estimate_effect():
    df = _linear_effect_modifier_dataset(n=200)
    model = CausalModel(data=df, treatment="T", outcome="Y", common_causes=["W"], effect_modifiers=["X"])
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimand.set_identifier_method("backdoor")

    estimator = LinearRegressionEstimator(estimand)
    estimator.fit(df, effect_modifier_names=["X"])

    expected = estimator._do(1, df) - estimator._do(0, df)
    assert np.isclose(estimator._estimate_effect_fn(df), expected, rtol=1e-12, atol=1e-12)
