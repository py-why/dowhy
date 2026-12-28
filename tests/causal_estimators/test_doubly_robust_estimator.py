import copy

import numpy as np
import pandas as pd
import pytest
from pytest import mark

from dowhy import CausalModel
from dowhy.causal_estimators.doubly_robust_estimator import DoublyRobustEstimator

from .base import SimpleEstimator


@mark.usefixtures("fixed_seed")
class TestDoublyRobustEstimator(object):
    @mark.parametrize(
        [
            "error_tolerance",
            "Estimator",
            "num_common_causes",
            "num_instruments",
            "num_effect_modifiers",
            "num_treatments",
            "treatment_is_binary",
            "treatment_is_category",
            "outcome_is_binary",
            "identifier_method",
        ],
        [
            (
                0.1,
                DoublyRobustEstimator,
                [1, 2],
                [0, 1],
                [
                    0,
                ],
                [
                    1,
                ],
                [
                    True,
                ],
                [
                    False,
                ],
                [
                    False,
                ],
                "backdoor",
            ),
            (
                0.2,
                DoublyRobustEstimator,
                [1, 2],
                [
                    0,
                ],
                [
                    0,
                ],
                [
                    1,
                ],
                [
                    True,
                ],
                [
                    False,
                ],
                [
                    True,
                ],
                "general_adjustment",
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
        treatment_is_category,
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
            treatment_is_category=treatment_is_category,
            outcome_is_binary=outcome_is_binary,
            confidence_intervals=[
                True,
            ],
            test_significance=[
                True,
            ],
            method_params={"num_simulations": 10, "num_null_simulations": 10},
        )

    def test_multiple_treatments_raises_value_error(self):
        estimator_tester = SimpleEstimator(error_tolerance=0.5, Estimator=DoublyRobustEstimator)
        with pytest.raises(ValueError, match="cannot handle more than one treatment variable"):
            estimator_tester.average_treatment_effect_testsuite(
                num_common_causes=[1],
                num_instruments=[0],
                num_effect_modifiers=[0],
                num_treatments=[2],
                treatment_is_binary=[True],
                outcome_is_binary=[False],
                confidence_intervals=[False],
                test_significance=[False],
                method_params={"num_simulations": 10, "num_null_simulations": 10},
            )

    @mark.parametrize("changed", ["treatment", "outcome", "adjustment_set"])
    def test_get_new_estimator_object_uses_new_estimand_in_all_stages(self, changed):
        """The new estimator must match one that is built from scratch for the new estimand."""
        rng = np.random.default_rng(0)
        x, x2 = rng.normal(size=(2, 500))
        t, t2 = rng.binomial(1, 1 / (1 + np.exp(-x - x2)), size=(2, 500))
        y, y2 = t + 2 * x + x2 + rng.normal(size=(2, 500))
        data = pd.DataFrame({"x": x, "x2": x2, "t": t, "t2": t2, "y": y, "y2": y2})

        model = CausalModel(data, treatment="t", outcome="y", common_causes=["x"])
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimand.set_identifier_method("backdoor")
        estimator = DoublyRobustEstimator(estimand).fit(data)
        original_effect = estimator.estimate_effect(data).value

        new_estimand = copy.deepcopy(estimand)
        if changed == "treatment":
            new_estimand.treatment_variable = ["t2"]
        elif changed == "outcome":
            new_estimand.outcome_variable = ["y2"]
        else:
            new_estimand.set_adjustment_set(["x", "x2"])

        new_effect = estimator.get_new_estimator_object(new_estimand).fit(data).estimate_effect(data).value
        expected_effect = DoublyRobustEstimator(new_estimand).fit(data).estimate_effect(data).value

        assert new_effect == pytest.approx(expected_effect)
        assert new_effect != pytest.approx(original_effect)
        # The original estimator is left unchanged
        assert estimator.estimate_effect(data).value == pytest.approx(original_effect)
