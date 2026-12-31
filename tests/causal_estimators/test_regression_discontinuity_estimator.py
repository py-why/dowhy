import numpy as np
import pandas as pd
from pytest import approx, mark

from dowhy import CausalModel
from dowhy.causal_estimators.regression_discontinuity_estimator import RegressionDiscontinuityEstimator

from .base import SimpleEstimator


@mark.usefixtures("fixed_seed")
class TestRegressionDiscontinuityEstimator(object):
    @mark.parametrize(
        [
            "error_tolerance",
            "Estimator",
            "num_common_causes",
            "num_instruments",
            "num_effect_modifiers",
            "num_treatments",
            "treatment_is_binary",
            "outcome_is_binary",
            "identifier_method",
        ],
        [
            (
                0.2,
                RegressionDiscontinuityEstimator,
                [1],
                [
                    1,
                ],
                [0],
                [
                    1,
                ],
                [
                    True,
                ],
                [
                    False,
                ],
                "iv",
            ),
        ],
    )
    def test_average_treatment_effect(
        self,
        error_tolerance,
        Estimator,
        num_common_causes,
        num_instruments,
        num_effect_modifiers,
        num_treatments,
        treatment_is_binary,
        outcome_is_binary,
        identifier_method,
    ):
        estimator_tester = SimpleEstimator(error_tolerance, Estimator, identifier_method=identifier_method)
        estimator_tester.average_treatment_effect_testsuite(
            num_common_causes=num_common_causes,
            num_instruments=num_instruments,
            num_effect_modifiers=num_effect_modifiers,
            num_treatments=num_treatments,
            treatment_is_binary=treatment_is_binary,
            outcome_is_binary=outcome_is_binary,
            dataset="simple-iv",
            method_params={"rd_variable_name": "Z0", "rd_threshold_value": 0.5, "rd_bandwidth": 0.2},
        )

    def test_linear_running_variable_slope(self):
        # The running variable also moves the outcome; the jump at the threshold
        # must still be recovered (issue #1932).
        rng = np.random.default_rng(0)
        r = rng.uniform(-1, 1, 5000)
        t = (r >= 0).astype(int)
        y = 2 * t + 3 * r + rng.normal(size=5000) * 0.5
        data = pd.DataFrame({"r": r, "t": t, "y": y})
        model = CausalModel(data, treatment="t", outcome="y", graph="digraph{r->t;t->y;}")
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        for bandwidth in (0.5, 0.1):
            estimate = model.estimate_effect(
                estimand,
                method_name="iv.regression_discontinuity",
                method_params={"rd_variable_name": "r", "rd_threshold_value": 0, "rd_bandwidth": bandwidth},
            )
            assert estimate.value == approx(2.0, abs=0.3)
