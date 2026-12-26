"""Tests for dowhy.utils.propensity_score."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from dowhy.utils.propensity_score import (
    binary_treatment_model,
    categorical_treatment_model,
    continuous_treatment_model,
    state_propensity_score,
)


def test_categorical_treatment_model_runs_with_multivalued_treatment():
    """Regression test: the multi-valued treatment propensity model must run on
    modern scikit-learn (the removed ``LogisticRegression(multi_class=...)``
    argument used to raise ``TypeError`` on scikit-learn >= 1.7)."""
    rng = np.random.RandomState(0)
    n = 300
    data = pd.DataFrame({"W": rng.normal(size=n), "T": rng.randint(0, 3, size=n)})
    scores = categorical_treatment_model(data.copy(), ["W"], "T", {"W": "c", "T": "d"})
    assert len(scores) == n
    assert np.all((scores >= 0) & (scores <= 1))


def test_binary_treatment_model_without_covariates_returns_marginal_probability():
    data = pd.DataFrame({"T": [1, 0, 0, 0]})
    scores = binary_treatment_model(data.copy(), [], "T", {"T": "b"})
    np.testing.assert_allclose(scores, [0.25, 0.75, 0.75, 0.75])


@pytest.mark.parametrize("dtype", ["object", "category"])
def test_categorical_treatment_model_without_covariates_returns_marginal_probability(dtype):
    data = pd.DataFrame({"T": pd.Series(["a", "b", "b", "c", "c"], dtype=dtype)})
    scores = categorical_treatment_model(data.copy(), [], "T", {"T": "d"})
    np.testing.assert_allclose(scores, [0.2, 0.4, 0.4, 0.4, 0.4])


def test_continuous_treatment_model_without_covariates_returns_marginal_density():
    treatment = np.random.default_rng(0).normal(size=2000)
    scores = continuous_treatment_model(pd.DataFrame({"T": treatment}), [], "T", {"T": "c"})
    np.testing.assert_allclose(scores, norm.pdf(treatment), atol=0.05)


def test_state_propensity_score_of_multiple_treatments_without_covariates():
    rng = np.random.default_rng(0)
    t1 = rng.binomial(1, 0.5, size=5000)
    t2 = rng.binomial(1, 0.2 + 0.6 * t1)
    data = pd.DataFrame({"T1": t1, "T2": t2})
    joint = data.groupby(["T1", "T2"])["T1"].transform("size") / len(data)

    scores = state_propensity_score(data, [], ["T1", "T2"], {"T1": "b", "T2": "b"})
    np.testing.assert_allclose(scores, joint, atol=0.01)
