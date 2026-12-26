import string

import numpy as np
import pytest
from flaky import flaky

from dowhy.gcm.independence_test import approx_kernel_based
from dowhy.gcm.independence_test.kernel_operation import apply_delta_kernel, approximate_delta_kernel_features


@pytest.mark.parametrize(
    "categories",
    [[0, 1, 2], [-1, 0, 1], [0, 0.5, 1], ["-1", "0", "1"], list(string.ascii_lowercase)],
)
def test_given_categories_when_approximate_delta_kernel_then_matches_exact_delta_kernel(categories):
    X = np.repeat(np.array(categories), 4).reshape(-1, 1)

    # Using all samples as components makes the Nystroem approximation exact.
    features = approximate_delta_kernel_features(X, X.shape[0])

    np.testing.assert_allclose(features @ features.T, apply_delta_kernel(X), atol=1e-6)


def test_given_multivariate_data_when_approximate_delta_kernel_then_compares_entire_rows():
    X = np.array([[-1, 0], [-1, 1], [0, 0], [-1, 0]])

    features = approximate_delta_kernel_features(X, X.shape[0])

    expected = np.array([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 1]])
    np.testing.assert_allclose(features @ features.T, expected, atol=1e-6)


def test_when_approximate_delta_kernel_then_does_not_modify_input():
    X = np.array([[-1], [0], [1]])
    X_copy = X.copy()

    approximate_delta_kernel_features(X, X.shape[0])

    np.testing.assert_array_equal(X, X_copy)


@flaky(max_runs=5)
def test_given_dependent_discrete_data_when_approx_kernel_based_with_delta_kernel_then_rejects_independence():
    X = np.random.choice([-1, 0, 1], 200)
    Y = np.where(np.random.random(200) < 0.5, X, np.random.choice([-1, 0, 1], 200))

    p_value = approx_kernel_based(
        X,
        Y,
        num_random_features_X=20,
        num_random_features_Y=20,
        num_permutations=50,
        bootstrap_num_runs=2,
        approx_kernel=approximate_delta_kernel_features,
    )

    assert p_value < 0.05


@pytest.mark.parametrize("dtype", [float, object])
def test_given_missing_values_when_approximate_delta_kernel_features_then_raises_error(dtype):
    X = np.array([[np.nan], [0.0], [1.0]], dtype=dtype)

    with pytest.raises(ValueError, match="contains NaN"):
        approximate_delta_kernel_features(X, 2)
