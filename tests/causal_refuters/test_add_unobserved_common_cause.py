import sys
from unittest.mock import patch, sentinel

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from pytest import mark
from scipy.special import expit
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import ParameterGrid

import dowhy.datasets
from dowhy import CausalModel
from dowhy.causal_refuters.evalue_sensitivity_analyzer import EValueSensitivityAnalyzer
from dowhy.utils.regression import create_polynomial_function

from .base import SimpleRefuter


def _sensitivity_dataset():
    beta = 10
    num_common_causes = 7
    num_samples = 500
    stddev_outcome_noise = 5
    random_seed = 100
    benchmark_common_cause = "W3"
    benchmark_treatment_coefficient = 2
    other_treatment_coefficient = 0.2
    benchmark_outcome_coefficient = 3
    min_treatment_probability = 0.2
    treatment_probability_range = 0.6

    rng = np.random.default_rng(random_seed)
    data = pd.DataFrame(
        rng.normal(size=(num_samples, num_common_causes)), columns=[f"W{i}" for i in range(num_common_causes)]
    )
    other_causes = data.drop(columns=benchmark_common_cause).sum(axis=1)
    # Keep overlap while making W3 a meaningful benchmark for treatment and outcome.
    propensity = min_treatment_probability + treatment_probability_range * expit(
        benchmark_treatment_coefficient * data[benchmark_common_cause] + other_treatment_coefficient * other_causes
    )
    data["v0"] = rng.binomial(1, propensity)
    data["y"] = (
        beta * data["v0"]
        + benchmark_outcome_coefficient * data[benchmark_common_cause]
        + other_causes
        + rng.normal(scale=stddev_outcome_noise, size=num_samples)
    )
    return {"df": data, "treatment_name": ["v0"], "outcome_name": "y", "ate": beta}


@pytest.mark.econml
def test_non_plugin_alpha_estimator_uses_default_grid():
    from dowhy.causal_refuters.reisz import GridSearchCVList, ReiszRepresenter, get_alpha_estimator, reisz_scoring

    X = np.array([[0, -1], [1, -0.5], [0, 0.5], [1, 1]])
    cv = [(np.array([0, 1]), np.array([2, 3]))]
    # Exercise real search construction without fitting the full forest grid.
    with patch.object(GridSearchCVList, "fit", autospec=True) as search_fit:
        search_fit.return_value.best_estimator_ = sentinel.best_estimator
        result = get_alpha_estimator(cv=cv, X=X, max_degree=2, estimator_param_list=None, plugin_reisz=False)

    search_fit.assert_called_once()
    search, fitted_X = search_fit.call_args.args
    assert fitted_X is X
    assert search.cv is cv
    assert search.scoring is reisz_scoring
    assert result is sentinel.best_estimator
    assert len(search.estimator_list) == len(search.param_grid_list) == 1
    estimator = search.estimator_list[0]
    assert isinstance(estimator, ReiszRepresenter)

    grid = search.param_grid_list[0]
    assert {name: values for name, values in grid.items() if name != "reisz_functions"} == {
        "min_samples_leaf": [10, 50],
        "min_var_fraction_leaf": [0.01, 0.1],
        "l2_regularizer": [1e-5, 1e-3],
        "max_depth": [5, None],
    }
    assert [len(basis) for basis in grid["reisz_functions"]] == [3, 2]
    polynomial_input = np.array([[-2], [0], [2]])
    for basis in grid["reisz_functions"]:
        for degree, function in enumerate(basis):
            np.testing.assert_array_equal(function(polynomial_input), polynomial_input**degree)

    for parameters in ParameterGrid(grid):
        clone(estimator).set_params(**parameters)


@mark.usefixtures("fixed_seed")
class TestAddUnobservedCommonCauseRefuter(object):
    @mark.parametrize(
        ["error_tolerance", "estimator_method", "effect_strength_on_t", "effect_strength_on_y"],
        [
            (0.01, "backdoor.propensity_score_matching", 0.01, 0.02),
        ],
    )
    def test_refutation_binary_treatment(
        self, error_tolerance, estimator_method, effect_strength_on_t, effect_strength_on_y
    ):
        refuter_tester = SimpleRefuter(
            error_tolerance,
            estimator_method,
            "add_unobserved_common_cause",
            confounders_effect_on_t="binary_flip",
            confounders_effect_on_y="linear",
            effect_strength_on_t=effect_strength_on_t,
            effect_strength_on_y=effect_strength_on_y,
        )
        refuter_tester.binary_treatment_testsuite(tests_to_run="atleast-one-common-cause")

    @mark.parametrize(
        ["error_tolerance", "estimator_method", "effect_strength_on_t", "effect_strength_on_y"],
        [
            (0.01, "iv.instrumental_variable", 0.01, 0.02),
        ],
    )
    def test_refutation_continuous_treatment(
        self, error_tolerance, estimator_method, effect_strength_on_t, effect_strength_on_y
    ):
        refuter_tester = SimpleRefuter(
            error_tolerance,
            estimator_method,
            "add_unobserved_common_cause",
            confounders_effect_on_t="linear",
            confounders_effect_on_y="linear",
            effect_strength_on_t=effect_strength_on_t,
            effect_strength_on_y=effect_strength_on_y,
        )
        refuter_tester.continuous_treatment_testsuite(tests_to_run="atleast-one-common-cause")

    @mark.parametrize(
        ["error_tolerance", "estimator_method", "effect_strength_on_t", "effect_strength_on_y"],
        [
            (0.01, "iv.instrumental_variable", np.arange(0.01, 0.02, 0.001), np.arange(0.02, 0.03, 0.001)),
        ],
    )
    @patch("matplotlib.pyplot.figure")
    def test_refutation_continuous_treatment_range_both_treatment_outcome(
        self, mock_fig, error_tolerance, estimator_method, effect_strength_on_t, effect_strength_on_y
    ):
        refuter_tester = SimpleRefuter(
            error_tolerance,
            estimator_method,
            "add_unobserved_common_cause",
            confounders_effect_on_t="linear",
            confounders_effect_on_y="linear",
            effect_strength_on_t=effect_strength_on_t,
            effect_strength_on_y=effect_strength_on_y,
        )
        refuter_tester.continuous_treatment_testsuite(tests_to_run="atleast-one-common-cause")
        assert mock_fig.call_count > 0  # we patched figure plotting call to avoid drawing plots during tests

    @mark.parametrize(
        ["error_tolerance", "estimator_method", "effect_strength_on_t", "effect_strength_on_y"],
        [
            (0.01, "iv.instrumental_variable", np.arange(0.01, 0.02, 0.001), 0.02),
        ],
    )
    @patch("matplotlib.pyplot.figure")
    def test_refutation_continuous_treatment_range_treatment(
        self, mock_fig, error_tolerance, estimator_method, effect_strength_on_t, effect_strength_on_y
    ):
        refuter_tester = SimpleRefuter(
            error_tolerance,
            estimator_method,
            "add_unobserved_common_cause",
            confounders_effect_on_t="linear",
            confounders_effect_on_y="linear",
            effect_strength_on_t=effect_strength_on_t,
            effect_strength_on_y=effect_strength_on_y,
        )
        refuter_tester.continuous_treatment_testsuite(tests_to_run="atleast-one-common-cause")
        assert mock_fig.call_count > 0  # we patched figure plotting call to avoid drawing plots during tests

    @mark.parametrize(
        ["error_tolerance", "estimator_method", "effect_strength_on_t", "effect_strength_on_y"],
        [
            (0.01, "iv.instrumental_variable", 0.01, np.arange(0.02, 0.03, 0.001)),
        ],
    )
    @patch("matplotlib.pyplot.figure")
    def test_refutation_continuous_treatment_range_outcome(
        self, mock_fig, error_tolerance, estimator_method, effect_strength_on_t, effect_strength_on_y
    ):
        refuter_tester = SimpleRefuter(
            error_tolerance,
            estimator_method,
            "add_unobserved_common_cause",
            confounders_effect_on_t="linear",
            confounders_effect_on_y="linear",
            effect_strength_on_t=effect_strength_on_t,
            effect_strength_on_y=effect_strength_on_y,
        )
        refuter_tester.continuous_treatment_testsuite(tests_to_run="atleast-one-common-cause")
        assert mock_fig.call_count > 0  # we patched figure plotting call to avoid drawing plots during tests

    @pytest.mark.parametrize(
        ["estimator_method", "effect_fraction_on_treatment", "benchmark_common_causes", "simulation_method"],
        [
            ("backdoor.linear_regression", [1, 2, 3], ["W3"], "linear-partial-R2"),
        ],
    )
    @patch("matplotlib.pyplot.figure")
    def test_linear_sensitivity_with_confounders(
        self, mock_fig, estimator_method, effect_fraction_on_treatment, benchmark_common_causes, simulation_method
    ):
        np.random.seed(100)
        data = dowhy.datasets.linear_dataset(
            beta=10,
            num_common_causes=7,
            num_samples=500,
            num_treatments=1,
            stddev_treatment_noise=10,
            stddev_outcome_noise=1,
        )
        data["df"] = data["df"].drop("W4", axis=1)
        graph_str = 'graph[directed 1node[ id "y" label "y"]node[ id "W0" label "W0"] node[ id "W1" label "W1"] node[ id "W2" label "W2"] node[ id "W3" label "W3"]  node[ id "W5" label "W5"] node[ id "W6" label "W6"]node[ id "v0" label "v0"]edge[source "v0" target "y"]edge[ source "W0" target "v0"] edge[ source "W1" target "v0"] edge[ source "W2" target "v0"] edge[ source "W3" target "v0"] edge[ source "W5" target "v0"] edge[ source "W6" target "v0"]edge[ source "W0" target "y"] edge[ source "W1" target "y"] edge[ source "W2" target "y"] edge[ source "W3" target "y"] edge[ source "W5" target "y"] edge[ source "W6" target "y"]]'
        model = CausalModel(
            data=data["df"],
            treatment=data["treatment_name"],
            outcome=data["outcome_name"],
            graph=graph_str,
            test_significance=None,
        )
        target_estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(target_estimand, method_name=estimator_method)
        ate_estimate = data["ate"]
        refute = model.refute_estimate(
            target_estimand,
            estimate,
            method_name="add_unobserved_common_cause",
            simulation_method=simulation_method,
            benchmark_common_causes=benchmark_common_causes,
            effect_fraction_on_treatment=effect_fraction_on_treatment,
        )
        if refute.confounder_increases_estimate == True:
            bias_adjusted_estimate = refute.benchmarking_results["bias_adjusted_estimate"]
            assert all(
                estimate <= refute.estimate for estimate in bias_adjusted_estimate
            )  # if confounder_increases_estimate is True, adjusted estimate should be lower than original estimate
        else:
            bias_adjusted_estimate = refute.benchmarking_results["bias_adjusted_estimate"]
            assert all(estimate >= refute.estimate for estimate in bias_adjusted_estimate)

        # check if all partial R^2 values are between 0 and 1
        assert all((val >= 0 and val <= 1) for val in refute.benchmarking_results["r2tu_w"])
        assert all((val >= 0 and val <= 1) for val in refute.benchmarking_results["r2yu_tw"])
        assert refute.stats["r2yt_w"] >= 0 and refute.stats["r2yt_w"] <= 1

        assert refute.stats["robustness_value"] >= 0 and refute.stats["robustness_value"] <= 1
        assert mock_fig.call_count > 0  # we patched figure plotting call to avoid drawing plots during tests

    @pytest.mark.parametrize(
        ["estimator_method", "effect_fraction_on_treatment", "benchmark_common_causes", "simulation_method"],
        [
            ("backdoor.linear_regression", [1, 2, 3], ["W3"], "linear-partial-R2"),
        ],
    )
    @patch("matplotlib.pyplot.figure")
    def test_linear_sensitivity_given_strength_of_confounding(
        self, mock_fig, estimator_method, effect_fraction_on_treatment, benchmark_common_causes, simulation_method
    ):
        np.random.seed(100)
        data = dowhy.datasets.linear_dataset(
            beta=10,
            num_common_causes=7,
            num_samples=500,
            num_treatments=1,
            stddev_treatment_noise=10,
            stddev_outcome_noise=1,
        )
        data["df"] = data["df"].drop("W4", axis=1)
        graph_str = 'graph[directed 1node[ id "y" label "y"]node[ id "W0" label "W0"] node[ id "W1" label "W1"] node[ id "W2" label "W2"] node[ id "W3" label "W3"]  node[ id "W5" label "W5"] node[ id "W6" label "W6"]node[ id "v0" label "v0"]edge[source "v0" target "y"]edge[ source "W0" target "v0"] edge[ source "W1" target "v0"] edge[ source "W2" target "v0"] edge[ source "W3" target "v0"] edge[ source "W5" target "v0"] edge[ source "W6" target "v0"]edge[ source "W0" target "y"] edge[ source "W1" target "y"] edge[ source "W2" target "y"] edge[ source "W3" target "y"] edge[ source "W5" target "y"] edge[ source "W6" target "y"]]'
        model = CausalModel(
            data=data["df"],
            treatment=data["treatment_name"],
            outcome=data["outcome_name"],
            graph=graph_str,
            test_significance=None,
        )
        target_estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(target_estimand, method_name=estimator_method)
        ate_estimate = data["ate"]
        refute = model.refute_estimate(
            target_estimand,
            estimate,
            method_name="add_unobserved_common_cause",
            simulation_method=simulation_method,
            benchmark_common_causes=benchmark_common_causes,
            effect_fraction_on_treatment=effect_fraction_on_treatment,
        )

        # We calculate adjusted estimates for two sets of partial R^2 values.
        bias_adjusted_terms = refute.compute_bias_adjusted(r2tu_w=np.array([0.7, 0.2]), r2yu_tw=np.array([0.9, 0.3]))
        estimate1 = bias_adjusted_terms["bias_adjusted_estimate"][
            0
        ]  # adjusted estimate for confounder u1 where r2tu_w = 0.7 and r2yu_tw = 0.9
        estimate2 = bias_adjusted_terms["bias_adjusted_estimate"][
            1
        ]  # adjusted estimate for confounder u2 where r2tu_w = 0.2 and r2yu_tw = 0.3
        print(estimate1, estimate2)
        original_estimate = refute.estimate
        # Test if hypothetical confounding by unobserved confounder u1 leads to an adjusted effect that is farther from the original estimate as compared to u2
        assert abs(original_estimate - estimate1) > abs(original_estimate - estimate2)
        assert mock_fig.call_count > 0  # we patched figure plotting call to avoid drawing plots during tests

    @mark.parametrize(
        [
            "estimator_method",
            "effect_fraction_on_treatment",
            "benchmark_common_causes",
            "simulation_method",
            "rvalue_threshold",
        ],
        [
            ("backdoor.linear_regression", [1, 2, 3], ["W3"], "linear-partial-R2", 0.95),
        ],
    )
    @patch("matplotlib.pyplot.figure")
    def test_linear_sensitivity_dataset_without_confounders(
        self,
        mock_fig,
        estimator_method,
        effect_fraction_on_treatment,
        benchmark_common_causes,
        simulation_method,
        rvalue_threshold,
    ):
        np.random.seed(100)
        data = dowhy.datasets.linear_dataset(
            beta=10,
            num_common_causes=7,
            num_samples=500,
            num_treatments=1,
            stddev_treatment_noise=10,
            stddev_outcome_noise=1,
        )
        # Creating a model with no unobserved confounders
        model2 = CausalModel(
            data=data["df"],
            treatment=data["treatment_name"],
            outcome=data["outcome_name"],
            graph=data["gml_graph"],
            test_significance=None,
        )
        target_estimand2 = model2.identify_effect(proceed_when_unidentifiable=True)
        estimate2 = model2.estimate_effect(target_estimand2, method_name=estimator_method)
        ate_estimate = data["ate"]
        refute2 = model2.refute_estimate(
            target_estimand2,
            estimate2,
            method_name="add_unobserved_common_cause",
            simulation_method=simulation_method,
            benchmark_common_causes=benchmark_common_causes,
            effect_fraction_on_treatment=effect_fraction_on_treatment,
        )

        if refute2.confounder_increases_estimate == True:
            bias_adjusted_estimate = refute2.benchmarking_results["bias_adjusted_estimate"]
            assert all(
                estimate <= refute2.estimate for estimate in bias_adjusted_estimate
            )  # if confounder_increases_estimate is True, adjusted estimate should be lower than original estimate
        else:
            bias_adjusted_estimate = refute2.benchmarking_results["bias_adjusted_estimate"]
            assert all(estimate >= refute2.estimate for estimate in bias_adjusted_estimate)

        # check if all partial R^2 values are between 0 and 1
        assert all((val >= 0 and val <= 1) for val in refute2.benchmarking_results["r2tu_w"])
        assert all((val >= 0 and val <= 1) for val in refute2.benchmarking_results["r2yu_tw"])
        assert refute2.stats["r2yt_w"] >= 0 and refute2.stats["r2yt_w"] <= 1

        print(refute2.stats["robustness_value"])
        # for a dataset with no confounders, the robustness value should be higher than a given threshold (0.95 in our case)
        assert refute2.stats["robustness_value"] >= rvalue_threshold and refute2.stats["robustness_value"] <= 1
        assert mock_fig.call_count > 0  # we patched figure plotting call to avoid drawing plots during tests

    @pytest.mark.econml
    @pytest.mark.parametrize(
        ["estimator_method", "effect_fraction_on_treatment", "benchmark_common_causes", "simulation_method"],
        [
            ("backdoor.econml.dml.KernelDML", 2, ["W3"], "non-parametric-partial-R2"),
        ],
    )
    @patch("matplotlib.pyplot.figure")
    def test_non_parametric_sensitivity_given_strength_of_confounding(
        self, mock_fig, estimator_method, effect_fraction_on_treatment, benchmark_common_causes, simulation_method
    ):
        np.random.seed(100)
        data = _sensitivity_dataset()
        data["df"] = data["df"].drop("W4", axis=1)
        graph_str = 'graph[directed 1node[ id "y" label "y"]node[ id "W0" label "W0"] node[ id "W1" label "W1"] node[ id "W2" label "W2"] node[ id "W3" label "W3"]  node[ id "W5" label "W5"] node[ id "W6" label "W6"]node[ id "v0" label "v0"]edge[source "v0" target "y"]edge[ source "W0" target "v0"] edge[ source "W1" target "v0"] edge[ source "W2" target "v0"] edge[ source "W3" target "v0"] edge[ source "W5" target "v0"] edge[ source "W6" target "v0"]edge[ source "W0" target "y"] edge[ source "W1" target "y"] edge[ source "W2" target "y"] edge[ source "W3" target "y"] edge[ source "W5" target "y"] edge[ source "W6" target "y"]]'
        model = CausalModel(
            data=data["df"],
            treatment=data["treatment_name"],
            outcome=data["outcome_name"],
            graph=graph_str,
            test_significance=None,
        )
        target_estimand = model.identify_effect(proceed_when_unidentifiable=True)
        # Non Parametric estimator
        estimate = model.estimate_effect(
            target_estimand,
            method_name=estimator_method,
            method_params={
                "init_params": {
                    "model_y": GradientBoostingRegressor(random_state=42),
                    "model_t": GradientBoostingRegressor(random_state=42),
                    "random_state": 42,
                },
                "fit_params": {
                    "cache_values": True,
                },
            },
        )
        ate_estimate = data["ate"]
        refute = model.refute_estimate(
            target_estimand,
            estimate,
            method_name="add_unobserved_common_cause",
            simulation_method=simulation_method,
            benchmark_common_causes=benchmark_common_causes,
            effect_fraction_on_treatment=effect_fraction_on_treatment,
            g_s_estimator_list=[GradientBoostingRegressor(random_state=42)],
            g_s_estimator_param_list=[{}],
            alpha_s_estimator_param_list=[
                {
                    "reisz_functions": [create_polynomial_function(2), create_polynomial_function(1)],
                    "min_samples_leaf": [10, 50],
                    "min_var_fraction_leaf": [0.01, 0.1],
                    "l2_regularizer": [1e-5, 1e-3],
                    "max_depth": [5, None],
                    "random_state": [42],
                }
            ],
        )

        assert refute.r2yu_tw >= 0 and refute.r2yu_tw <= 1
        assert refute.r2tu_w >= 0 and refute.r2tu_w <= 1

        # We calculate adjusted estimates for two sets of partial R^2 values.
        benchmarking_results_u1 = refute.perform_benchmarking(r2yu_tw=0.9, r2tu_w=0.7, significance_level=0.05)
        benchmarking_results_u2 = refute.perform_benchmarking(r2yu_tw=0.3, r2tu_w=0.2, significance_level=0.05)
        # adjusted lower ate bound for confounder u1 where r2tu_w = 0.7 and r2yu_tw = 0.9
        lower_ate_bound_u1 = benchmarking_results_u1["lower_ate_bound"]
        # adjusted lower ate bound for confounder u2 where r2tu_w = 0.2 and r2yu_tw = 0.3
        lower_ate_bound_u2 = benchmarking_results_u2["lower_ate_bound"]

        # adjusted upper ate bound for confounder u1 where r2tu_w = 0.7 and r2yu_tw = 0.9
        upper_ate_bound_u1 = benchmarking_results_u1["upper_ate_bound"]
        # adjusted upper ate bound for confounder u2 where r2tu_w = 0.2 and r2yu_tw = 0.3
        upper_ate_bound_u2 = benchmarking_results_u2["upper_ate_bound"]

        # adjusted lower confidence bound for confounder u1 where r2tu_w = 0.7 and r2yu_tw = 0.9
        lower_confidence_bound_u1 = benchmarking_results_u1["lower_confidence_bound"]
        # adjusted lower confidence bound for confounder u2 where r2tu_w = 0.2 and r2yu_tw = 0.3
        lower_confidence_bound_u2 = benchmarking_results_u2["lower_confidence_bound"]

        # adjusted upper confidence bound for confounder u1 where r2tu_w = 0.7 and r2yu_tw = 0.9
        upper_confidence_bound_u1 = benchmarking_results_u1["upper_confidence_bound"]
        # adjusted upper confidence bound for confounder u2 where r2tu_w = 0.2 and r2yu_tw = 0.3
        upper_confidence_bound_u2 = benchmarking_results_u2["upper_confidence_bound"]

        original_estimate = refute.theta_s
        # Test if hypothetical confounding by unobserved confounder u1 leads to an adjusted effect that is farther from the original estimate as compared to u2
        assert abs(original_estimate - lower_ate_bound_u1) > abs(original_estimate - lower_ate_bound_u2)
        assert abs(original_estimate - upper_ate_bound_u1) > abs(original_estimate - upper_ate_bound_u2)
        assert abs(original_estimate - lower_confidence_bound_u1) > abs(original_estimate - lower_confidence_bound_u2)
        assert abs(original_estimate - upper_confidence_bound_u1) > abs(original_estimate - upper_confidence_bound_u2)
        # we patched figure plotting call to avoid drawing plots during tests
        assert mock_fig.call_count > 0

    @pytest.mark.econml
    @pytest.mark.parametrize(
        ["estimator_method", "effect_fraction_on_outcome", "benchmark_common_causes", "simulation_method"],
        [
            ("backdoor.econml.dml.dml.LinearDML", 2, ["W3"], "non-parametric-partial-R2"),
        ],
    )
    @patch("matplotlib.pyplot.figure")
    def test_partially_linear_sensitivity_given_strength_of_confounding(
        self, mock_fig, estimator_method, effect_fraction_on_outcome, benchmark_common_causes, simulation_method
    ):
        np.random.seed(100)
        data = _sensitivity_dataset()
        data["df"] = data["df"].drop("W4", axis=1)
        graph_str = 'graph[directed 1node[ id "y" label "y"]node[ id "W0" label "W0"] node[ id "W1" label "W1"] node[ id "W2" label "W2"] node[ id "W3" label "W3"]  node[ id "W5" label "W5"] node[ id "W6" label "W6"]node[ id "v0" label "v0"]edge[source "v0" target "y"]edge[ source "W0" target "v0"] edge[ source "W1" target "v0"] edge[ source "W2" target "v0"] edge[ source "W3" target "v0"] edge[ source "W5" target "v0"] edge[ source "W6" target "v0"]edge[ source "W0" target "y"] edge[ source "W1" target "y"] edge[ source "W2" target "y"] edge[ source "W3" target "y"] edge[ source "W5" target "y"] edge[ source "W6" target "y"]]'
        model = CausalModel(
            data=data["df"],
            treatment=data["treatment_name"],
            outcome=data["outcome_name"],
            graph=graph_str,
            test_significance=None,
        )
        target_estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            target_estimand,
            method_name=estimator_method,
            method_params={
                "init_params": {
                    "model_y": GradientBoostingRegressor(random_state=42),
                    "model_t": GradientBoostingRegressor(random_state=42),
                    "random_state": 42,
                    "linear_first_stages": False,
                },
                "fit_params": {
                    "cache_values": True,
                },
            },
        )
        ate_estimate = data["ate"]
        refute = model.refute_estimate(
            target_estimand,
            estimate,
            method_name="add_unobserved_common_cause",
            simulation_method=simulation_method,
            benchmark_common_causes=benchmark_common_causes,
            effect_fraction_on_outcome=effect_fraction_on_outcome,
            g_s_estimator_list=[GradientBoostingRegressor(random_state=42)],
            g_s_estimator_param_list=[{}],
        )

        assert refute.r2yu_tw >= 0 and refute.r2yu_tw <= 1
        assert refute.r2tu_w >= 0 and refute.r2tu_w <= 1

        # We calculate adjusted estimates for two sets of partial R^2 values.
        benchmarking_results_u1 = refute.perform_benchmarking(r2yu_tw=0.9, r2tu_w=0.7, significance_level=0.05)
        benchmarking_results_u2 = refute.perform_benchmarking(r2yu_tw=0.3, r2tu_w=0.2, significance_level=0.05)
        # adjusted lower ate bound for confounder u1 where r2tu_w = 0.7 and r2yu_tw = 0.9
        lower_ate_bound_u1 = benchmarking_results_u1["lower_ate_bound"]
        # adjusted lower ate bound for confounder u2 where r2tu_w = 0.2 and r2yu_tw = 0.3
        lower_ate_bound_u2 = benchmarking_results_u2["lower_ate_bound"]

        # adjusted upper ate bound for confounder u1 where r2tu_w = 0.7 and r2yu_tw = 0.9
        upper_ate_bound_u1 = benchmarking_results_u1["upper_ate_bound"]
        # adjusted upper ate bound for confounder u2 where r2tu_w = 0.2 and r2yu_tw = 0.3
        upper_ate_bound_u2 = benchmarking_results_u2["upper_ate_bound"]

        # adjusted lower confidence bound for confounder u1 where r2tu_w = 0.7 and r2yu_tw = 0.9
        lower_confidence_bound_u1 = benchmarking_results_u1["lower_confidence_bound"]
        # adjusted lower confidence bound for confounder u2 where r2tu_w = 0.2 and r2yu_tw = 0.3
        lower_confidence_bound_u2 = benchmarking_results_u2["lower_confidence_bound"]

        # adjusted upper confidence bound for confounder u1 where r2tu_w = 0.7 and r2yu_tw = 0.9
        upper_confidence_bound_u1 = benchmarking_results_u1["upper_confidence_bound"]
        # adjusted upper confidence bound for confounder u2 where r2tu_w = 0.2 and r2yu_tw = 0.3
        upper_confidence_bound_u2 = benchmarking_results_u2["upper_confidence_bound"]

        original_estimate = refute.theta_s
        # Test if hypothetical confounding by unobserved confounder u1 leads to an adjusted effect that is farther from the original estimate as compared to u2
        assert abs(original_estimate - lower_ate_bound_u1) > abs(original_estimate - lower_ate_bound_u2)
        assert abs(original_estimate - upper_ate_bound_u1) > abs(original_estimate - upper_ate_bound_u2)
        assert abs(original_estimate - lower_confidence_bound_u1) > abs(original_estimate - lower_confidence_bound_u2)
        assert abs(original_estimate - upper_confidence_bound_u1) > abs(original_estimate - upper_confidence_bound_u2)
        # we patched figure plotting call to avoid drawing plots during tests
        assert mock_fig.call_count > 0

    def test_evalue(self):
        data = dowhy.datasets.linear_dataset(
            beta=10,
            num_common_causes=5,
            num_samples=1000,
            treatment_is_binary=True,
        )
        model = CausalModel(
            data=data["df"], treatment=data["treatment_name"], outcome=data["outcome_name"], graph=data["gml_graph"]
        )
        identified_estimand = model.identify_effect()
        estimate = model.estimate_effect(identified_estimand, method_name="backdoor.linear_regression")
        outcome_vals = data["df"][data["outcome_name"]]
        analyzer = EValueSensitivityAnalyzer(
            estimate, identified_estimand, data["df"], data["treatment_name"], data["outcome_name"]
        )

        # comparing test examples from R E-Value package
        stats = analyzer._evalue_OLS(0.293, 0.196, 17.405)
        assert stats["converted_estimate"].round(3) == 1.015
        assert stats["converted_lower_ci"].round(3) == 0.995
        assert stats["converted_upper_ci"].round(3) == 1.036
        assert stats["evalue_estimate"].round(3) == 1.141
        assert stats["evalue_lower_ci"].round(3) == 1.000
        assert stats["evalue_upper_ci"] is None

        stats = analyzer._evalue_MD(0.5, 0.25)
        assert stats["converted_estimate"].round(3) == 1.576
        assert stats["converted_lower_ci"].round(3) == 1.010
        assert stats["converted_upper_ci"].round(3) == 2.460
        assert stats["evalue_estimate"].round(3) == 2.529
        assert stats["evalue_lower_ci"].round(3) == 1.111
        assert stats["evalue_upper_ci"] is None

        stats = analyzer._evalue_OR(0.86, 0.75, 0.99, rare=False)
        assert stats["converted_estimate"].round(3) == 0.927
        assert stats["converted_lower_ci"].round(3) == 0.866
        assert stats["converted_upper_ci"].round(3) == 0.995
        assert stats["evalue_estimate"].round(3) == 1.369
        assert stats["evalue_lower_ci"] == None
        assert stats["evalue_upper_ci"].round(3) == 1.076

        stats = analyzer._evalue_RR(0.8, 0.71, 0.91)
        assert stats["converted_estimate"] == 0.8
        assert stats["converted_lower_ci"] == 0.71
        assert stats["converted_upper_ci"] == 0.91
        assert stats["evalue_estimate"].round(3) == 1.809
        assert stats["evalue_lower_ci"] == None
        assert stats["evalue_upper_ci"].round(3) == 1.429

        # check implementation of Observed Covariate E-value against R package
        assert analyzer._observed_covariate_e_value(2, 4).round(3) == 3.414
        assert analyzer._observed_covariate_e_value(4, 2).round(3) == 3.414
        assert analyzer._observed_covariate_e_value(0.8, 0.9).round(3) == 1.5
        assert analyzer._observed_covariate_e_value(0.9, 0.8).round(3) == 1.5

    @pytest.mark.parametrize(
        "estimator_method",
        [
            ("backdoor.linear_regression"),
            ("general_adjustment.linear_regression"),
        ],
    )
    @patch("matplotlib.pyplot.figure")
    def test_evalue_linear_regression(self, mock_fig, estimator_method):
        # generalized adjustment identification requires python >=3.10
        if estimator_method.startswith("general_adjustment") and sys.version_info < (3, 10):
            return
        data = dowhy.datasets.linear_dataset(
            beta=10, num_common_causes=5, num_samples=1000, treatment_is_binary=True, stddev_outcome_noise=5
        )
        model = CausalModel(
            data=data["df"], treatment=data["treatment_name"], outcome=data["outcome_name"], graph=data["gml_graph"]
        )
        identified_estimand = model.identify_effect()
        estimate = model.estimate_effect(identified_estimand, method_name=estimator_method)
        refute = model.refute_estimate(
            identified_estimand, estimate, method_name="add_unobserved_common_cause", simulation_method="e-value"
        )

        assert refute.stats["evalue_upper_ci"] is None
        assert refute.stats["evalue_lower_ci"] < refute.stats["evalue_estimate"]
        assert mock_fig.call_count > 0

    def test_evalue_linear_regression_treatment_contrast(self):
        # estimate.value is already the effect of moving from control_value to treatment_value,
        # so the standardized difference is estimate.value / sd(outcome) (R EValue: est * delta / sd)
        data = dowhy.datasets.linear_dataset(
            beta=1, num_common_causes=3, num_samples=1000, treatment_is_binary=False, stddev_outcome_noise=5
        )
        model = CausalModel(
            data=data["df"], treatment=data["treatment_name"], outcome=data["outcome_name"], graph=data["gml_graph"]
        )
        identified_estimand = model.identify_effect()
        estimate = model.estimate_effect(
            identified_estimand, method_name="backdoor.linear_regression", control_value=0, treatment_value=2
        )
        refute = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="add_unobserved_common_cause",
            simulation_method="e-value",
            plot_estimate=False,
        )

        sd_outcome = np.std(data["df"][data["outcome_name"]])
        expected_rr = np.exp(0.91 * estimate.value / sd_outcome)
        assert refute.stats["converted_estimate"] == pytest.approx(expected_rr)

    @pytest.mark.parametrize(
        "estimator_method",
        [
            ("backdoor.generalized_linear_model"),
            ("general_adjustment.generalized_linear_model"),
        ],
    )
    @patch("matplotlib.pyplot.figure")
    def test_evalue_logistic_regression(self, mock_fig, estimator_method):
        # generalized adjustment identification requires python >=3.10
        if estimator_method.startswith("general_adjustment") and sys.version_info < (3, 10):
            return
        data = dowhy.datasets.linear_dataset(
            beta=10,
            outcome_is_binary=True,
            num_common_causes=5,
            num_samples=1000,
            treatment_is_binary=True,
            stddev_outcome_noise=5,
        )
        model = CausalModel(
            data=data["df"], treatment=data["treatment_name"], outcome=data["outcome_name"], graph=data["gml_graph"]
        )
        identified_estimand = model.identify_effect()
        estimate = model.estimate_effect(
            identified_estimand, method_name=estimator_method, method_params={"glm_family": sm.families.Binomial()}
        )
        refute = model.refute_estimate(
            identified_estimand, estimate, method_name="add_unobserved_common_cause", simulation_method="e-value"
        )

        assert refute.stats["evalue_upper_ci"] is None
        assert refute.stats["evalue_lower_ci"] < refute.stats["evalue_estimate"]
        assert mock_fig.call_count > 0

    def test_infer_default_kappa_linear_does_not_crash(self):
        """Regression test: _infer_default_kappa_t/y crashed with IndexError when effect strengths
        were omitted and confounders_effect_on_treatment/outcome were 'linear' because np.std()
        returns a scalar that cannot be indexed with [0]."""
        data = dowhy.datasets.linear_dataset(
            beta=10,
            num_common_causes=2,
            num_samples=500,
            treatment_is_binary=False,
        )
        model = CausalModel(
            data=data["df"],
            treatment=data["treatment_name"],
            outcome=data["outcome_name"],
            graph=data["gml_graph"],
        )
        identified_estimand = model.identify_effect()
        estimate = model.estimate_effect(identified_estimand, method_name="backdoor.linear_regression")
        # No effect_strength_on_treatment / effect_strength_on_outcome supplied — forces
        # _infer_default_kappa_t and _infer_default_kappa_y to run the "linear" branch.
        refute = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="add_unobserved_common_cause",
            confounders_effect_on_treatment="linear",
            confounders_effect_on_outcome="linear",
            simulation_method="direct-simulation",
        )
        assert refute is not None


def _make_unobserved_refuter_model():
    import pandas as pd

    rng = np.random.RandomState(0)
    n = 500
    w = rng.normal(size=n)
    v = (rng.uniform(size=n) < 1 / (1 + np.exp(-w))).astype(int)
    y = 2 * v + w + rng.normal(size=n)
    df = pd.DataFrame({"v0": v, "W0": w, "y": y})
    model = CausalModel(data=df, treatment="v0", outcome="y", common_causes=["W0"])
    identified_estimand = model.identify_effect()
    estimate = model.estimate_effect(identified_estimand, method_name="backdoor.propensity_score_weighting")
    return model, identified_estimand, estimate


def _run_unobserved_refuter(random_state):
    model, identified_estimand, estimate = _make_unobserved_refuter_model()
    refute = model.refute_estimate(
        identified_estimand,
        estimate,
        method_name="add_unobserved_common_cause",
        confounders_effect_on_treatment="binary_flip",
        confounders_effect_on_outcome="linear",
        effect_strength_on_treatment=0.01,
        effect_strength_on_outcome=0.02,
        random_state=random_state,
    )
    return refute.new_effect


def test_add_unobserved_common_cause_is_reproducible_with_random_state():
    assert _run_unobserved_refuter(random_state=123) == _run_unobserved_refuter(random_state=123)


def test_add_unobserved_common_cause_differs_across_random_states():
    assert _run_unobserved_refuter(random_state=123) != _run_unobserved_refuter(random_state=456)


def test_add_unobserved_common_cause_binary_flip_with_bool_dtype():
    import pandas as pd

    rng = np.random.RandomState(0)
    n = 400
    w = rng.normal(size=n)
    treatment = rng.uniform(size=n) < 1 / (1 + np.exp(-w))
    outcome = rng.uniform(size=n) < 1 / (1 + np.exp(-(treatment.astype(int) + w)))
    df = pd.DataFrame({"v0": treatment, "W0": w, "y": outcome})
    assert df["v0"].dtype == bool and df["y"].dtype == bool

    model = CausalModel(data=df, treatment="v0", outcome="y", common_causes=["W0"])
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(identified_estimand, method_name="backdoor.linear_regression")
    refute = model.refute_estimate(
        identified_estimand,
        estimate,
        method_name="add_unobserved_common_cause",
        confounders_effect_on_treatment="binary_flip",
        confounders_effect_on_outcome="binary_flip",
        effect_strength_on_treatment=0.5,
        effect_strength_on_outcome=0.5,
    )
    assert np.isfinite(refute.new_effect)


def _make_confounded_data(n=2000):
    rng = np.random.default_rng(20260801)
    w = rng.normal(size=n)
    treatment = rng.binomial(1, expit(1.5 * w))
    outcome = treatment + 2 * w + rng.normal(size=n)
    return pd.DataFrame({"v0": treatment, "W0": w, "y": outcome})


def _estimate(data, method_name, common_causes=("W0",), method_params=None):
    model = CausalModel(data=data, treatment="v0", outcome="y", common_causes=list(common_causes))
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(identified_estimand, method_name=method_name, method_params=method_params)
    return model, identified_estimand, estimate


def _refute(model, identified_estimand, estimate, kappa_t=0.2, kappa_y=0.1, random_state=1):
    return model.refute_estimate(
        identified_estimand,
        estimate,
        method_name="add_unobserved_common_cause",
        confounders_effect_on_treatment="binary_flip",
        confounders_effect_on_outcome="linear",
        effect_strength_on_treatment=kappa_t,
        effect_strength_on_outcome=kappa_y,
        random_state=random_state,
        plotmethod=None,
    )


def test_add_unobserved_common_cause_does_not_reuse_stale_propensity_scores():
    """Scores cached by the original estimation describe the original treatment, not the perturbed one."""
    model, identified_estimand, estimate = _estimate(_make_confounded_data(), "backdoor.propensity_score_weighting")
    with_cached_scores = _refute(model, identified_estimand, estimate).new_effect
    model._data.drop(columns=["propensity_score"], inplace=True)

    assert with_cached_scores == pytest.approx(_refute(model, identified_estimand, estimate).new_effect, rel=1e-6)


def test_add_unobserved_common_cause_range_simulations_are_independent():
    """Each simulation in a range must perturb the original data, not the previous simulation's output."""
    model, identified_estimand, estimate = _estimate(_make_confounded_data(), "backdoor.linear_regression")
    kappa_t = [0.1, 0.2, 0.1]

    # Scalar calls that share a generator draw the same confounders as a single call with a range.
    random_state = np.random.RandomState(1)
    expected = [_refute(model, identified_estimand, estimate, k, 0.5, random_state).new_effect for k in kappa_t]
    refute = _refute(model, identified_estimand, estimate, np.array(kappa_t), 0.5, np.random.RandomState(1))

    np.testing.assert_allclose(refute.new_effect_array, expected)


def test_add_unobserved_common_cause_refits_doubly_robust_propensity_model():
    """Scores cached by another estimate on the same model must not leak into a doubly robust refutation."""

    def refute_doubly_robust(cache_scores_first):
        model, identified_estimand, estimate = _estimate(_make_confounded_data(), "backdoor.doubly_robust")
        if cache_scores_first:
            model.estimate_effect(identified_estimand, method_name="backdoor.propensity_score_weighting")
        return _refute(model, identified_estimand, estimate).new_effect

    assert refute_doubly_robust(True) == pytest.approx(refute_doubly_robust(False), rel=1e-6)


def test_add_unobserved_common_cause_keeps_score_column_that_is_a_common_cause():
    """A precomputed score can be both a common cause and the propensity score column."""
    data = _make_confounded_data()
    # Keep "e" within the weighting estimator's default score bounds, because the estimator clips its
    # score column in place, which would otherwise also change the common cause in one of the runs.
    data["e"] = np.clip(expit(1.5 * data["W0"]), 0.05, 0.95)

    def refute_with_score_column(column):
        params = {"init_params": {"propensity_score_column": column}}
        model, identified_estimand, estimate = _estimate(
            data.copy(), "backdoor.propensity_score_weighting", common_causes=["e"], method_params=params
        )
        data_before = model._data.copy()
        new_effect = _refute(model, identified_estimand, estimate).new_effect
        pd.testing.assert_frame_equal(model._data, data_before)
        return new_effect

    # With column "e", the scores must be refitted on "e", as when they are stored in a separate column.
    assert refute_with_score_column("e") == pytest.approx(refute_with_score_column("fitted_score"), rel=1e-6)


def test_add_unobserved_common_cause_keeps_supplied_propensity_scores_when_treatment_is_unchanged():
    """Without treatment flips, user-supplied scores are still valid and must be used."""
    data = _make_confounded_data()
    data["propensity_score"] = expit(1.5 * data["W0"] + 0.8)  # Differs from the default logistic model's fit
    model, identified_estimand, estimate = _estimate(data, "backdoor.propensity_score_weighting")

    refute = _refute(model, identified_estimand, estimate, kappa_t=0.0, kappa_y=0.0)

    assert refute.new_effect == pytest.approx(estimate.value, rel=1e-6)


@pytest.mark.econml
def test_non_parametric_sensitivity_phi_uses_outcome_score():
    """Influence functions for theta_+ and theta_- must include nu^2 * psi_{sigma^2}."""
    from dowhy.causal_refuters.non_parametric_sensitivity_analyzer import NonParametricSensitivityAnalyzer

    analyzer = NonParametricSensitivityAnalyzer(theta_s=1.5)
    analyzer.sigma_2 = 4.0
    analyzer.nu_2 = 9.0
    analyzer.S2 = analyzer.sigma_2 * analyzer.nu_2
    analyzer.S = np.sqrt(analyzer.S2)
    analyzer.neyman_orthogonal_score_theta = np.array([0.5, -0.5, 1.0, -1.0])
    analyzer.neyman_orthogonal_score_treatment = np.array([1.0, -1.0, 2.0, -2.0])
    analyzer.neyman_orthogonal_score_outcome = np.array([-3.0, 2.0, 4.0, -3.0])

    cg, calpha = 0.6, 0.8
    phi_lower, phi_upper = analyzer.get_phi_lower_upper(Cg=cg, Calpha=calpha)

    bound_score = ((cg * calpha) / (2 * analyzer.S)) * (
        analyzer.sigma_2 * analyzer.neyman_orthogonal_score_treatment
        + analyzer.nu_2 * analyzer.neyman_orthogonal_score_outcome
    )
    np.testing.assert_allclose(phi_upper, analyzer.neyman_orthogonal_score_theta + bound_score)
    np.testing.assert_allclose(phi_lower, analyzer.neyman_orthogonal_score_theta - bound_score)


@pytest.mark.econml
def test_non_parametric_sensitivity_phi_when_treatment_score_is_zero():
    """With constant propensity (psi_{nu^2} == 0), outcome residual variance still contributes to phi."""
    from dowhy.causal_refuters.non_parametric_sensitivity_analyzer import NonParametricSensitivityAnalyzer

    analyzer = NonParametricSensitivityAnalyzer(theta_s=2.0)
    analyzer.sigma_2 = 5.0
    analyzer.nu_2 = 4.0
    analyzer.S2 = analyzer.sigma_2 * analyzer.nu_2
    analyzer.S = np.sqrt(analyzer.S2)
    analyzer.neyman_orthogonal_score_theta = np.array([1.0, -1.0, 2.0, -2.0])
    analyzer.neyman_orthogonal_score_treatment = np.zeros(4)
    analyzer.neyman_orthogonal_score_outcome = np.array([3.0, -2.0, 5.0, -6.0])

    cg, calpha = 0.5, 0.5
    phi_lower, phi_upper = analyzer.get_phi_lower_upper(Cg=cg, Calpha=calpha)

    expected_delta = ((cg * calpha) / (2 * analyzer.S)) * analyzer.nu_2 * analyzer.neyman_orthogonal_score_outcome
    np.testing.assert_allclose(phi_upper - analyzer.neyman_orthogonal_score_theta, expected_delta)
    np.testing.assert_allclose(analyzer.neyman_orthogonal_score_theta - phi_lower, expected_delta)


@pytest.mark.econml
def test_non_parametric_sensitivity_confidence_bounds_scale_equivariant():
    """Rescaling outcome Y by c > 0 must scale sensitivity confidence bounds by c."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from dowhy.causal_refuters.non_parametric_sensitivity_analyzer import NonParametricSensitivityAnalyzer

    rng = np.random.default_rng(123)
    n = 300
    w = pd.DataFrame({"W0": rng.normal(size=n), "W1": rng.normal(size=n)})
    propensity = expit(0.8 * w["W0"].to_numpy() - 0.5 * w["W1"].to_numpy())
    t = pd.DataFrame({"v0": rng.binomial(1, propensity)})
    y_vals = 2.0 * t["v0"].to_numpy() + 1.5 * w["W0"].to_numpy() + rng.normal(scale=0.5, size=n)

    def run_for_scale(scale: float):
        analyzer = NonParametricSensitivityAnalyzer(
            theta_s=2.0 * scale,
            plugin_reisz=True,
            num_splits=3,
            effect_strength_treatment=0.25,
            effect_strength_outcome=0.25,
            observed_common_causes=w,
            treatment=t,
            outcome=pd.DataFrame({"y": y_vals * scale}),
            g_s_estimator_list=[LinearRegression()],
            g_s_estimator_param_list=[{}],
            alpha_s_estimator_list=[LogisticRegression(C=1.0)],
            alpha_s_estimator_param_list=[{}],
        )
        analyzer.check_sensitivity(plot=False)
        return analyzer

    a1 = run_for_scale(1.0)
    a10 = run_for_scale(10.0)

    r1 = a1.results.iloc[0]
    r10 = a10.results.iloc[0]
    assert r10["lower_confidence_bound"] == pytest.approx(10.0 * r1["lower_confidence_bound"], rel=1e-6)
    assert r10["upper_confidence_bound"] == pytest.approx(10.0 * r1["upper_confidence_bound"], rel=1e-6)


@pytest.mark.econml
def test_non_parametric_sensitivity_influence_function_matches_empirical_variance():
    """Asymptotic variance E[phi_upper^2] should match empirical sampling variance of theta_upper."""
    from dowhy.causal_refuters.non_parametric_sensitivity_analyzer import NonParametricSensitivityAnalyzer

    rng = np.random.default_rng(7)
    cg, calpha = 0.7, 0.7
    n_mc, n_draws = 400, 3000
    t_draws = rng.binomial(1, 0.5, size=(n_draws, n_mc))
    eps_draws = rng.standard_t(df=5, size=(n_draws, n_mc)) * 2.0
    alpha_draws = np.where(t_draws == 1, 2.0, -2.0)

    theta_hats = 2.0 + np.mean(alpha_draws * eps_draws, axis=1)
    sigma2_hats = np.mean(eps_draws**2, axis=1)
    nu2_const = 4.0
    theta_uppers = theta_hats + cg * calpha * np.sqrt(sigma2_hats * nu2_const)
    empirical_asymp_var = n_mc * np.var(theta_uppers, ddof=1)

    n_pop = 200000
    t_pop = rng.binomial(1, 0.5, size=n_pop)
    eps_pop = rng.standard_t(df=5, size=n_pop) * 2.0
    alpha_pop = np.where(t_pop == 1, 2.0, -2.0)

    analyzer = NonParametricSensitivityAnalyzer(theta_s=2.0)
    analyzer.nu_2 = nu2_const
    analyzer.sigma_2 = np.mean(eps_pop**2)
    analyzer.S2 = analyzer.nu_2 * analyzer.sigma_2
    analyzer.S = np.sqrt(analyzer.S2)
    analyzer.neyman_orthogonal_score_outcome = eps_pop**2 - analyzer.sigma_2
    analyzer.neyman_orthogonal_score_treatment = np.zeros(n_pop)
    analyzer.neyman_orthogonal_score_theta = alpha_pop * eps_pop

    _, phi_upper = analyzer.get_phi_lower_upper(Cg=cg, Calpha=calpha)
    theoretical_asymp_var = np.mean(phi_upper**2)

    assert theoretical_asymp_var == pytest.approx(empirical_asymp_var, rel=0.05)
