import unittest
import warnings

import numpy as np
import pandas as pd
import pytest

from dowhy import CausalModel
from dowhy.causal_estimator import CausalEstimator


class MockEstimator(CausalEstimator):
    pass


def test_causal_estimator_placeholder_methods():
    estimator = MockEstimator(None)
    with pytest.raises(NotImplementedError):
        estimator._do(None)
    with pytest.raises(NotImplementedError):
        estimator.construct_symbolic_estimator(None)


class TestCausalEstimator(unittest.TestCase):
    def setUp(self):
        # self.df = pd.read_csv(os.path.join(DATA_PATH,'dgp_1/acic_1_1_data.csv'))
        # self.ate = np.mean(self.df['y1'] - self.df['y0'])
        # treated = self.df[self.df['z']==1]
        # self.att = np.mean(treated['y1'] - treated['y0'])
        self.df = None
        self.ate = 1

    # def test_average_treatment_effect(self):
    #     est_ate = 1
    #     bias = est_ate - self.ate
    #     print(bias)
    #     self.assertAlmostEqual(self.ate, est_ate)

    # def test_average_treatment_effect_on_treated(self):
    #    est_att = 1
    #    self.att=1
    #    bias = est_att - self.att
    #    print(bias)
    #    self.assertAlmostEqual(self.att, est_att)


if __name__ == "__main__":
    unittest.main()


def test_estimate_effect_warns_on_nan_in_treatment_or_outcome():
    """estimate_effect() must emit a UserWarning when treatment or outcome columns contain NaN.

    See issue #827 https://github.com/py-why/dowhy/issues/827
    """
    import numpy as np

    import dowhy.datasets
    from dowhy import CausalModel

    data = dowhy.datasets.linear_dataset(
        beta=10,
        num_common_causes=2,
        num_instruments=0,
        num_samples=500,
        treatment_is_binary=False,
    )
    df = data["df"].copy()
    # Introduce NaN into the outcome column (float, so NaN is valid)
    df.iloc[0, df.columns.get_loc(data["outcome_name"][0])] = np.nan

    model = CausalModel(
        data=df,
        treatment=data["treatment_name"],
        outcome=data["outcome_name"],
        graph=data["dot_graph"],
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    with pytest.warns(
        UserWarning, match="Missing data can introduce bias if not handled appropriately for the causal model"
    ):
        try:
            model.estimate_effect(
                identified_estimand=estimand,
                method_name="backdoor.linear_regression",
            )
        except Exception:
            pass  # We only care that the warning is emitted


def test_estimate_effect_no_warning_when_no_nan():
    """estimate_effect() must not emit a NaN warning when data is clean."""
    import dowhy.datasets
    from dowhy import CausalModel

    data = dowhy.datasets.linear_dataset(
        beta=10,
        num_common_causes=2,
        num_instruments=0,
        num_samples=500,
        treatment_is_binary=True,
    )
    model = CausalModel(
        data=data["df"],
        treatment=data["treatment_name"],
        outcome=data["outcome_name"],
        graph=data["dot_graph"],
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model.estimate_effect(
            identified_estimand=estimand,
            method_name="backdoor.linear_regression",
        )
    nan_warnings = [x for x in w if "NaN values" in str(x.message)]
    assert len(nan_warnings) == 0, "Unexpected NaN warning emitted for clean data"


def test_estimate_effect_raises_valueerror_for_missing_estimand():
    """estimate_effect() must raise ValueError when no valid estimand is identified.

    Previously, it silently returned None, giving users no indication of failure.
    See issue #1551 https://github.com/py-why/dowhy/issues/1551
    """
    import dowhy.datasets
    from dowhy import CausalModel

    data = dowhy.datasets.linear_dataset(
        beta=10,
        num_common_causes=3,
        num_instruments=0,
        num_samples=500,
        treatment_is_binary=True,
    )
    model = CausalModel(
        data=data["df"],
        treatment=data["treatment_name"],
        outcome=data["outcome_name"],
        graph=data["dot_graph"],
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    with pytest.raises(ValueError, match=r"No valid identified estimand for 'iv'"):
        model.estimate_effect(
            identified_estimand=estimand,
            method_name="iv.instrumental_variable",
        )


def test_bootstrap_significance_uses_treatment_and_control_values():
    """The null estimates of the bootstrap significance test must use the same treatment and
    control values as the estimate. For linear regression, scaling the contrast scales the
    estimate and the null estimates alike, so the p-value must not change."""
    rng = np.random.RandomState(0)
    w = rng.normal(size=500)
    t = w + rng.normal(size=500)
    y = 0.03 * t + w + rng.normal(size=500)
    model = CausalModel(data=pd.DataFrame({"w": w, "t": t, "y": y}), treatment="t", outcome="y", common_causes=["w"])
    estimand = model.identify_effect(proceed_when_unidentifiable=True)

    def p_value(treatment_value):
        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.linear_regression",
            treatment_value=treatment_value,
            control_value=0,
            method_params={"init_params": {"random_state": 0}, "num_null_simulations": 20},
        )
        return estimate.test_stat_significance(method="bootstrap")["p_value"]

    unit_p_value = p_value(1)
    scaled_p_value = p_value(10)
    assert not isinstance(unit_p_value, tuple)
    assert scaled_p_value == float(unit_p_value)
