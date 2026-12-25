from copy import copy, deepcopy
from typing import Any, List, Optional

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression

from dowhy.causal_estimator import CausalEstimate, CausalEstimator
from dowhy.causal_identifier import IdentifiedEstimand
from dowhy.utils.encoding import Encoders


class GeneralizedOverlapWeightingEstimator(CausalEstimator):
    """Estimate a pairwise average treatment effect in the overlap population (ATO).

    Fits a single propensity model for all levels of a categorical treatment.
    Each observed arm is weighted toward the same covariate distribution,
    including when the requested contrast involves only two of several arms.

    Parameters
    ----------
    identified_estimand : IdentifiedEstimand
        An estimand identified by covariate adjustment.
    propensity_score_model : classifier, optional
        Classifier providing fit, classes_ and predict_proba. Defaults to
        logistic regression. Probability columns must follow classes_ order.
    **kwargs
        Additional options for CausalEstimator, including bootstrap inference.

    References
    ----------
    Li, F. and Li, F. (2019). Propensity score weighting for causal inference
    with multiple treatments. Annals of Applied Statistics, 13(4), 2389–2415.
    https://doi.org/10.1214/19-AOAS1282
    """

    def __init__(self, identified_estimand: IdentifiedEstimand, propensity_score_model: Optional[Any] = None, **kwargs):
        super().__init__(identified_estimand, **kwargs)
        self.propensity_score_model = LogisticRegression() if propensity_score_model is None else propensity_score_model
        self._adjustment_columns: List[str] = []
        self._required_levels = None

    def _features(self, data: pd.DataFrame) -> pd.DataFrame:
        features = self._encode(data[self._adjustment_columns], "observed_common_causes")
        if features.shape[1] == 0:
            # An intercept-only propensity is constant within each arm and cancels during normalization.
            return pd.DataFrame({"intercept": np.ones(len(data))}, index=data.index)
        return features

    def fit(
        self, data: pd.DataFrame, effect_modifier_names: Optional[List[str]] = None
    ) -> "GeneralizedOverlapWeightingEstimator":
        """Fit the assignment probabilities for all treatment levels in data."""
        estimand = self._target_estimand
        if estimand.identifier_method not in (None, "backdoor", "general_adjustment"):
            raise ValueError("Generalized overlap weighting requires identification by covariate adjustment.")
        if len(estimand.treatment_variable) != 1 or len(estimand.outcome_variable) != 1:
            raise ValueError("Generalized overlap weighting requires one categorical treatment and one outcome.")
        treatment = data[estimand.treatment_variable[0]]
        if treatment.isna().any() or treatment.nunique() < 2:
            raise ValueError("Provide at least two observed treatment levels and no missing treatment labels.")
        observed = pd.Index(treatment.unique())
        if self._required_levels is not None and (
            len(observed) != len(self._required_levels) or not self._required_levels.isin(observed).all()
        ):
            raise ValueError(
                "A resample must contain every treatment level defining the overlap population and no extra levels. "
                "Use placebo_type='permute' for placebo treatments."
            )

        # Prepare the new fit independently so a failed refit or a saved contrast retains its encoder.
        fitted = copy(self)
        fitted._encoders = Encoders()
        fitted._adjustment_columns = list(estimand.get_adjustment_set())
        fitted._set_effect_modifiers(data, effect_modifier_names)
        model = clone(self.propensity_score_model, safe=False)
        model.fit(fitted._features(data), treatment)
        classes = pd.Index(model.classes_)
        if not classes.is_unique or len(classes) != len(observed) or not observed.isin(classes).all():
            raise ValueError("The fitted classifier's classes_ must match the observed treatment levels.")
        # CausalModel can reuse the identified estimand for another identification method.
        self._target_estimand = deepcopy(estimand)
        self._adjustment_columns = fitted._adjustment_columns
        self._encoders = fitted._encoders
        self._effect_modifier_names = fitted._effect_modifier_names
        self._effect_modifiers = fitted._effect_modifiers
        self.need_conditional_estimates = fitted.need_conditional_estimates
        self.propensity_score_model = model
        self._classes = classes
        return self

    def get_new_estimator_object(self, *args, **kwargs):
        """Keep the original set of treatment levels during resampling."""
        estimator = super().get_new_estimator_object(*args, **kwargs)
        estimator._required_levels = self._classes
        return estimator

    def _log_observed_weights(self, data: pd.DataFrame, arm_indices: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(self.propensity_score_model.predict_proba(self._features(data)), dtype=float)
        if probabilities.shape != (len(data), len(self._classes)):
            raise ValueError("predict_proba must return one probability per row and fitted treatment level.")
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities <= 0) or np.any(probabilities > 1):
            raise ValueError(
                "Generalized overlap weighting requires finite, strictly positive probabilities at most one."
            )
        if not np.allclose(probabilities.sum(axis=1), 1):
            raise ValueError("Treatment probabilities must sum to one in each row.")

        # Inverse propensities can overflow even when all the probabilities are strictly positive.
        log_inverse = -np.log(probabilities)
        return log_inverse[np.arange(len(data)), arm_indices] - logsumexp(log_inverse, axis=1)

    @staticmethod
    def _contrast(outcome: np.ndarray, log_weights: np.ndarray, treated: np.ndarray, control: np.ndarray) -> float:
        relevant = outcome[treated | control]
        # A shared origin removes offsets without increasing the magnitude of any outcome.
        origin = np.clip(0.0, relevant.min(), relevant.max())

        def weighted_mean(mask):
            group_weights = log_weights[mask]
            weights = np.exp(group_weights - group_weights.max())
            centered = outcome[mask] - origin
            scale = np.max(np.abs(centered))
            if scale == 0:
                return 0.0
            # Scale before summing so a finite weighted mean never requires an overflowing numerator.
            mean = np.average(centered / scale, weights=weights)
            return float(np.clip(mean, -1.0, 1.0) * scale)

        difference = weighted_mean(treated) - weighted_mean(control)
        if not np.isfinite(difference):
            raise ValueError("The overlap contrast is outside the floating-point range.")
        return difference

    def estimate_effect(
        self,
        data: pd.DataFrame,
        treatment_value: Any = 1,
        control_value: Any = 0,
        target_units: str = "ato",
        **_,
    ) -> CausalEstimate:
        """Compare the weighted outcome means for two levels of the fitted treatment.

        Parameters
        ----------
        data : pandas.DataFrame
            Observations containing the adjustment variables, treatment and outcome.
        treatment_value, control_value : scalar
            The two distinct levels to compare. All fitted levels enter the weights.
        target_units : str
            Use "ato" for the common overlap population.
        """
        if not hasattr(self, "_classes"):
            raise NotFittedError("Fit the propensity score model before estimating an overlap effect.")
        if not isinstance(target_units, str) or target_units != "ato":
            raise ValueError("Specify target_units='ato' to estimate the effect in the overlap population.")
        estimand = self._target_estimand
        treatment = data[estimand.treatment_variable[0]]
        arm_indices = self._classes.get_indexer(treatment)
        if np.any(arm_indices < 0):
            raise ValueError("Treatment labels in the estimation data must match fitted treatment levels.")
        outcome = data[estimand.outcome_variable[0]].to_numpy(dtype=float)
        if not np.isfinite(outcome).all():
            raise ValueError("Generalized overlap weighting requires finite outcomes.")
        if not all(
            pd.api.types.is_scalar(value) and value in self._classes for value in (treatment_value, control_value)
        ):
            raise ValueError("Both contrast values must be fitted treatment levels.")
        treated = (treatment == treatment_value).to_numpy(dtype=bool)
        control = (treatment == control_value).to_numpy(dtype=bool)
        if not treated.any() or not control.any():
            raise ValueError("Both contrast levels must have observations in the estimation data.")
        if treatment_value == control_value:
            raise ValueError("The contrast requires two distinct fitted treatment levels.")
        log_weights = self._log_observed_weights(data, arm_indices)

        effect = self._contrast(outcome, log_weights, treated, control)
        self.update_input(treatment_value, control_value, target_units)
        self._bootstrap_estimates = self._bootstrap_null_estimates = None
        estimate = CausalEstimate(
            data,
            estimand.treatment_variable,
            estimand.outcome_variable,
            effect,
            estimand,
            f"ATO({treatment_value!r}, {control_value!r}) in the common overlap population",
            control_value=control_value,
            treatment_value=treatment_value,
        )
        # Reusing this fit for another contrast must preserve the original estimate's inference parameters.
        estimate.add_estimator(copy(self))
        return estimate
