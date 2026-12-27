"""Regression tests for seeded bootstrap resampling."""

import numpy as np
import pandas as pd
import pytest

from dowhy import CausalModel
from dowhy.causal_refuters import bootstrap_refuter


@pytest.fixture
def linear_problem():
    rng = np.random.RandomState(123)
    n = 80
    w = rng.normal(size=n)
    t = rng.binomial(1, 0.5, n)
    y = 2 * t + 0.7 * w + rng.normal(size=n)
    data = pd.DataFrame({"T": t, "W": w, "Y": y})
    model = CausalModel(data=data, treatment="T", outcome="Y", common_causes=["W"])
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(estimand, method_name="backdoor.linear_regression")
    return data, estimand, estimate


@pytest.mark.parametrize("seed_type", ["integer", "random_state"])
def test_bootstrap_fixed_seed_draws_distinct_reproducible_samples(linear_problem, monkeypatch, seed_type):
    data, estimand, estimate = linear_problem
    original_resample = bootstrap_refuter.resample
    sampled_indices = []

    def record_resample(*args, **kwargs):
        sample = original_resample(*args, **kwargs)
        sampled_indices.append(tuple(sample.index))
        return sample

    monkeypatch.setattr(bootstrap_refuter, "resample", record_resample)

    def run():
        sampled_indices.clear()
        seed = 42 if seed_type == "integer" else np.random.RandomState(42)
        bootstrap_refuter.refute_bootstrap(
            data, estimand, estimate, num_simulations=10, random_state=seed, noise=0, n_jobs=1
        )
        return sampled_indices.copy()

    first = run()
    second = run()
    assert len(first) == 10
    assert len(set(first)) == 10
    assert first == second


@pytest.mark.parametrize("seed_type", ["integer", "random_state"])
def test_bootstrap_fixed_seed_reproduces_noisy_results_across_jobs(linear_problem, seed_type):
    data, estimand, estimate = linear_problem

    def run(n_jobs, ambient_seed):
        np.random.seed(ambient_seed)
        seed = 42 if seed_type == "integer" else np.random.RandomState(42)
        return bootstrap_refuter.refute_bootstrap(
            data, estimand, estimate, num_simulations=20, random_state=seed, noise=0.1, n_jobs=n_jobs
        )

    original_random_state = np.random.get_state()
    try:
        sequential = run(1, 100)
        repeated = run(1, 200)
        parallel = run(2, 300)
    finally:
        np.random.set_state(original_random_state)

    original_effect = sequential.new_effect
    original_p_value = sequential.refutation_result["p_value"]
    assert repeated.new_effect == pytest.approx(original_effect)
    assert parallel.new_effect == pytest.approx(original_effect)
    assert repeated.refutation_result["p_value"] == pytest.approx(original_p_value)
    assert parallel.refutation_result["p_value"] == pytest.approx(original_p_value)
