import numpy as np
import pandas as pd
import pytest

from dowhy import CausalModel
from dowhy.causal_estimators.distance_matching_estimator import DistanceMatchingEstimator

from .base import SimpleEstimator


@pytest.fixture
def binary_treatment_dataset():
    """Small deterministic dataset for distance matching tests."""
    rng = np.random.default_rng(42)
    n = 500
    w = rng.standard_normal(n)
    treatment = (w + rng.standard_normal(n) > 0).astype(int)
    outcome = 10 * treatment + 2 * w + rng.standard_normal(n)
    return pd.DataFrame({"W": w, "v0": treatment, "y": outcome})


@pytest.fixture
def binary_treatment_dataset_with_exact_col():
    """Dataset with a discrete covariate for exact matching tests."""
    rng = np.random.default_rng(0)
    n = 1000
    w_cont = rng.standard_normal(n)
    w_cat = rng.integers(0, 2, size=n)  # binary exact-match column
    treatment = ((w_cont + w_cat + rng.standard_normal(n)) > 0).astype(int)
    outcome = 10 * treatment + 2 * w_cont + 3 * w_cat + rng.standard_normal(n)
    return pd.DataFrame({"W": w_cont, "W_cat": w_cat, "v0": treatment, "y": outcome})


GML_SINGLE_CAUSE = """graph [directed 1 node [id "W" label "W"] node [id "v0" label "v0"]
node [id "y" label "y"] edge [source "W" target "v0"] edge [source "W" target "y"]
edge [source "v0" target "y"]]"""

GML_TWO_CAUSES = """graph [directed 1 node [id "W" label "W"] node [id "W_cat" label "W_cat"]
node [id "v0" label "v0"] node [id "y" label "y"]
edge [source "W" target "v0"] edge [source "W" target "y"]
edge [source "W_cat" target "v0"] edge [source "W_cat" target "y"]
edge [source "v0" target "y"]]"""


class TestDistanceMatchingEstimator:
    @pytest.mark.parametrize("target_units", ["att", "atc", "ate"])
    def test_estimate_is_close_to_true_effect(self, binary_treatment_dataset, target_units):
        """ATT/ATC/ATE estimate should be within a reasonable range of the true beta=10."""
        data = binary_treatment_dataset
        model = CausalModel(data=data, treatment="v0", outcome="y", graph=GML_SINGLE_CAUSE)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.distance_matching",
            target_units=target_units,
        )
        assert abs(estimate.value - 10) < 3.0, f"Estimate {estimate.value:.2f} too far from true effect 10"

    def test_matched_indices_att_populated(self, binary_treatment_dataset):
        """matched_indices_att should be populated when target_units='att'."""
        data = binary_treatment_dataset
        model = CausalModel(data=data, treatment="v0", outcome="y", graph=GML_SINGLE_CAUSE)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(estimand, method_name="backdoor.distance_matching", target_units="att")
        estimator = estimate.estimator
        assert estimator.matched_indices_att is not None
        assert len(estimator.matched_indices_att) == data["v0"].sum()

    def test_matched_indices_atc_populated(self, binary_treatment_dataset):
        """matched_indices_atc should be populated when target_units='atc'."""
        data = binary_treatment_dataset
        model = CausalModel(data=data, treatment="v0", outcome="y", graph=GML_SINGLE_CAUSE)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(estimand, method_name="backdoor.distance_matching", target_units="atc")
        estimator = estimate.estimator
        assert estimator.matched_indices_atc is not None
        assert len(estimator.matched_indices_atc) == (data["v0"] == 0).sum()

    def test_exact_match_restricts_matches_to_same_group(self, binary_treatment_dataset_with_exact_col):
        """With exact_match_cols, every matched control unit must share the same W_cat value."""
        data = binary_treatment_dataset_with_exact_col
        model = CausalModel(data=data, treatment="v0", outcome="y", graph=GML_TWO_CAUSES)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.distance_matching",
            target_units="att",
            method_params={"fit_params": {"exact_match_cols": ["W_cat"]}},
        )
        estimator = estimate.estimator
        treated_indices = data.index[data["v0"] == 1]

        assert estimator.matched_indices_att is not None
        assert len(estimator.matched_indices_att) == len(treated_indices)

        for treated_idx, matched_control_indices in estimator.matched_indices_att.items():
            matched_control_indices = np.atleast_1d(matched_control_indices)
            assert len(matched_control_indices) > 0

            treated_group = data.loc[treated_idx, "W_cat"]
            matched_controls = data.loc[matched_control_indices]

            assert (matched_controls["v0"] == 0).all()
            assert (matched_controls["W_cat"] == treated_group).all()

    def test_exact_match_restricts_atc_matches_to_same_group(self, binary_treatment_dataset_with_exact_col):
        """With exact_match_cols, every treated unit matched to a control unit must share the same W_cat value."""
        data = binary_treatment_dataset_with_exact_col
        model = CausalModel(data=data, treatment="v0", outcome="y", graph=GML_TWO_CAUSES)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.distance_matching",
            target_units="atc",
            method_params={"fit_params": {"exact_match_cols": ["W_cat"]}},
        )
        estimator = estimate.estimator
        control_indices = data.index[data["v0"] == 0]

        assert estimator.matched_indices_atc is not None
        assert len(estimator.matched_indices_atc) == len(control_indices)

        for control_idx, matched_treated_indices in estimator.matched_indices_atc.items():
            matched_treated = data.loc[matched_treated_indices]

            assert len(matched_treated) > 0
            assert (matched_treated["v0"] == 1).all()
            assert (matched_treated["W_cat"] == data.loc[control_idx, "W_cat"]).all()

    @pytest.mark.parametrize("target_units", ["att", "atc", "ate"])
    def test_exact_match_removes_confounding_by_exact_col(self, target_units):
        """The exact-match column is the only confounder that differs between the candidate matches, so the estimate
        only equals the true effect of 10 if units are matched within the same group. Regression test for ATC/ATE
        ignoring exact_match_cols."""
        data = pd.DataFrame(
            {
                "W": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "W_cat": [0, 0, 0, 1, 1, 1],
                "v0": [1, 0, 0, 1, 1, 0],
                "y": [10.0, 0.0, 0.0, 110.0, 110.0, 100.0],
            }
        )
        model = CausalModel(data=data, treatment="v0", outcome="y", graph=GML_TWO_CAUSES)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.distance_matching",
            target_units=target_units,
            method_params={"fit_params": {"exact_match_cols": ["W_cat"]}},
        )
        assert estimate.value == pytest.approx(10.0)

    def test_exact_match_ate_ignores_unmatched_units(self):
        """Units in an exact-match group without the other treatment arm are skipped, so adding such a group must not
        change the ATE."""
        data = pd.DataFrame(
            {
                "W": [0.0] * 6,
                "W_cat": [0, 0, 0, 1, 1, 1],
                "v0": [1, 0, 0, 1, 1, 0],
                "y": [10.0, 0.0, 0.0, 120.0, 120.0, 100.0],
            }
        )
        control_only = pd.DataFrame({"W": [0.0], "W_cat": [2], "v0": [0], "y": [50.0]})
        estimates = []
        for df in [data, pd.concat([data, control_only], ignore_index=True)]:
            model = CausalModel(data=df, treatment="v0", outcome="y", graph=GML_TWO_CAUSES)
            estimand = model.identify_effect(proceed_when_unidentifiable=True)
            estimate = model.estimate_effect(
                estimand,
                method_name="backdoor.distance_matching",
                target_units="ate",
                method_params={"fit_params": {"exact_match_cols": ["W_cat"]}},
            )
            estimates.append(estimate.value)
        # ATT = (10 + 20 + 20) / 3, ATC = (10 + 10 + 20) / 3, over 3 matched treated and 3 matched control units
        assert estimates == pytest.approx([15.0, 15.0])

    @pytest.mark.parametrize("target_units", ["att", "atc", "ate"])
    def test_exact_match_without_comparable_units_raises(self, target_units):
        """No exact-match group contains both treated and control units, so there is nothing to compare."""
        data = pd.DataFrame({"W": [0.0] * 4, "W_cat": [0, 0, 1, 1], "v0": [1, 1, 0, 0], "y": [1.0, 2.0, 3.0, 4.0]})
        model = CausalModel(data=data, treatment="v0", outcome="y", graph=GML_TWO_CAUSES)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        with pytest.raises(ValueError, match="exact_match_cols"):
            model.estimate_effect(
                estimand,
                method_name="backdoor.distance_matching",
                target_units=target_units,
                method_params={"fit_params": {"exact_match_cols": ["W_cat"]}},
            )

    @pytest.mark.parametrize("target_units", ["att", "atc", "ate"])
    def test_exact_match_estimate_finite(self, binary_treatment_dataset_with_exact_col, target_units):
        """Estimates with exact_match_cols should be finite for all target_units."""
        data = binary_treatment_dataset_with_exact_col
        model = CausalModel(data=data, treatment="v0", outcome="y", graph=GML_TWO_CAUSES)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.distance_matching",
            target_units=target_units,
            method_params={"fit_params": {"exact_match_cols": ["W_cat"]}},
        )
        assert np.isfinite(estimate.value), f"Non-finite estimate for target_units={target_units}"

    def test_invalid_target_units_raises(self, binary_treatment_dataset):
        """Passing an unsupported target_units string must raise ValueError."""
        data = binary_treatment_dataset
        model = CausalModel(data=data, treatment="v0", outcome="y", graph=GML_SINGLE_CAUSE)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        with pytest.raises(ValueError, match="Target units string value not supported"):
            model.estimate_effect(estimand, method_name="backdoor.distance_matching", target_units="invalid")

    def test_non_binary_treatment_raises(self):
        """DistanceMatchingEstimator must raise when treatment is not binary."""
        rng = np.random.default_rng(7)
        n = 200
        data = pd.DataFrame({"W": rng.standard_normal(n), "v0": rng.integers(0, 4, n), "y": rng.standard_normal(n)})
        model = CausalModel(data=data, treatment="v0", outcome="y", graph=GML_SINGLE_CAUSE)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        with pytest.raises(Exception, match="binary"):
            model.estimate_effect(estimand, method_name="backdoor.distance_matching", target_units="att")

    def test_data_subset_refuter_with_categorical_columns(self):
        """Regression test for Issue #1372.

        DataSubsetRefuter samples a subset of the DataFrame, which changes the
        index. When common causes contain categorical columns, one_hot_encode
        must preserve the original index so that the encoded DataFrame aligns
        with the subsetted treatment/outcome columns. Additionally,
        estimate_effect() must re-encode the (subsetted) data rather than
        reusing the stale encoded cache from fit().

        Before the fix, this raised:
            ValueError: Unalignable boolean Series provided as indexer
        """
        rng = np.random.default_rng(1372)
        n = 400
        # Create a categorical common cause
        w_cat = pd.Categorical(rng.choice(["low", "mid", "high"], size=n))
        w_num = rng.standard_normal(n)
        treatment = ((w_num + (w_cat == "high").astype(int) + rng.standard_normal(n)) > 0).astype(int)
        outcome = 5 * treatment + 2 * w_num + 3 * (w_cat == "high").astype(int) + rng.standard_normal(n)

        df = pd.DataFrame(
            {
                "W_cat": w_cat,
                "W_num": w_num,
                "v0": treatment,
                "y": outcome,
            }
        )

        gml = (
            "graph [directed 1 "
            'node [id "W_cat" label "W_cat"] '
            'node [id "W_num" label "W_num"] '
            'node [id "v0" label "v0"] '
            'node [id "y" label "y"] '
            'edge [source "W_cat" target "v0"] edge [source "W_cat" target "y"] '
            'edge [source "W_num" target "v0"] edge [source "W_num" target "y"] '
            'edge [source "v0" target "y"]]'
        )

        model = CausalModel(data=df, treatment="v0", outcome="y", graph=gml)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.distance_matching",
            target_units="att",
        )

        # The refutation must complete without raising ValueError
        refutation = model.refute_estimate(
            estimand,
            estimate,
            method_name="data_subset_refuter",
            subset_fraction=0.8,
            num_simulations=3,
        )

        assert refutation is not None
        assert np.isfinite(refutation.new_effect), "Refuted effect should be finite"

    def test_average_treatment_effect_via_simple_estimator(self):
        """Smoke test using the shared SimpleEstimator harness."""
        tester = SimpleEstimator(error_tolerance=0.3, Estimator=DistanceMatchingEstimator)
        tester.average_treatment_effect_testsuite(
            num_common_causes=[1],
            num_instruments=[0],
            num_effect_modifiers=[0],
            num_treatments=[1],
            treatment_is_binary=[True],
            outcome_is_binary=[False],
            confidence_intervals=[False],
            test_significance=[False],
            method_params={"num_simulations": 5, "num_null_simulations": 5},
        )

    def test_distance_matching_with_mahalanobis_and_v_param(self, binary_treatment_dataset):
        """Regression test for issue #1390: ensure V param is correctly passed as metric_params to NearestNeighbors."""
        data = binary_treatment_dataset
        model = CausalModel(data=data, treatment="v0", outcome="y", graph=GML_SINGLE_CAUSE)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)

        # Calculate covariance matrix for W to use as V parameter
        X = data[["W"]].values
        V_matrix = np.cov(X.T)
        if V_matrix.ndim == 0:
            V_matrix = np.array([[V_matrix]])

        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.distance_matching",
            target_units="att",
            method_params={
                "distance_metric": "mahalanobis",
                "V": V_matrix,
            },
        )
        assert np.isfinite(estimate.value), "Estimate with Mahalanobis and V param should be finite."

    def test_distance_matching_with_custom_p_param(self):
        """Regression test: custom p must change neighbor selection for Minkowski distance."""
        data = pd.DataFrame(
            {
                "W1": [0.0, 1.5, 1.0],
                "W2": [0.0, 0.0, 1.0],
                "v0": [1, 0, 0],
                "y": [10.0, 0.0, 0.0],
            }
        )
        gml = """graph [directed 1 node [id "W1" label "W1"] node [id "W2" label "W2"] node [id "v0" label "v0"]
        node [id "y" label "y"] edge [source "W1" target "v0"] edge [source "W1" target "y"]
        edge [source "W2" target "v0"] edge [source "W2" target "y"] edge [source "v0" target "y"]]"""
        model = CausalModel(data=data, treatment="v0", outcome="y", graph=gml)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)

        estimate_p1 = model.estimate_effect(
            estimand,
            method_name="backdoor.distance_matching",
            target_units="att",
            method_params={"init_params": {"distance_metric": "minkowski", "p": 1}},
        )
        estimate_p2 = model.estimate_effect(
            estimand,
            method_name="backdoor.distance_matching",
            target_units="att",
            method_params={"init_params": {"distance_metric": "minkowski", "p": 2}},
        )

        assert estimate_p1.estimator.matched_indices_att[0] == [1]
        assert estimate_p2.estimator.matched_indices_att[0] == [2]

    def test_binary_treatment_int_dtype_issue772(self):
        """Regression test for Issue #772.

        DistanceMatchingEstimator should accept binary treatment encoded as int
        (0/1) without raising "binary treatments" ValueError.
        """
        rng = np.random.default_rng(772)
        n = 500
        w = rng.standard_normal(n)
        # Explicitly keep as int dtype (not bool, not float)
        treatment = ((w + rng.standard_normal(n) > 0)).astype(int)
        outcome = 10 * treatment + 2 * w + rng.standard_normal(n)
        data = pd.DataFrame({"W": w, "v0": treatment, "y": outcome})

        # Verify dtype is int
        assert data["v0"].dtype in [np.int64, np.int32, int], f"Treatment dtype is {data['v0'].dtype}, expected int"

        model = CausalModel(data=data, treatment="v0", outcome="y", graph=GML_SINGLE_CAUSE)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        # This should NOT raise
        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.distance_matching",
            target_units="ate",
        )
        assert np.isfinite(estimate.value), "Estimate should be finite"
