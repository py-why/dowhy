import copy
import logging
import warnings
from collections import namedtuple
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import sympy as sp
from sklearn.utils import resample

import dowhy.interpreters as interpreters
from dowhy.causal_identifier.identified_estimand import IdentifiedEstimand
from dowhy.utils.api import parse_state
from dowhy.utils.encoding import Encoders

logger = logging.getLogger(__name__)


def _discretize_numeric_effect_modifier(values: pd.Series, num_quantiles: int) -> pd.Series:
    """Discretize numeric effect-modifier values without losing a constant observed group."""
    # qcut produces an all-NA categorical for a constant column, which drops its only observed group.
    if values.nunique(dropna=True) <= 1:
        return values.astype("category")
    return pd.qcut(values, num_quantiles, duplicates="drop")


def _create_conditional_estimates(group_keys, group_estimates, effect_modifier_names) -> pd.Series:
    """Create a correctly shaped result index, including when there are no observed groups."""
    if len(effect_modifier_names) == 1:
        group_index = pd.Index(group_keys, name=effect_modifier_names[0])
    else:
        group_index = pd.MultiIndex.from_tuples(group_keys, names=effect_modifier_names)
    return pd.Series(group_estimates, index=group_index)


class CausalEstimator:
    """Base class for an estimator of causal effect.

    Subclasses implement different estimation methods. All estimation methods are in the package "dowhy.causal_estimators"

    """

    # The default number of simulations for statistical testing
    DEFAULT_NUMBER_OF_SIMULATIONS_STAT_TEST = 1000
    # The default number of simulations to obtain confidence intervals
    # This should be at least 399 for a 5% error rate:
    # https://www.econstor.eu/bitstream/10419/67820/1/587473266.pdf
    DEFAULT_NUMBER_OF_SIMULATIONS_CI = 399
    # The portion of the total size that should be taken each time to find the confidence intervals
    # 1 is the recommended value
    # https://ocw.mit.edu/courses/mathematics/18-05-introduction-to-probability-and-statistics-spring-2014/readings/MIT18_05S14_Reading24.pdf
    # https://projecteuclid.org/download/pdf_1/euclid.ss/1032280214
    DEFAULT_SAMPLE_SIZE_FRACTION = 1
    # The default Confidence Level
    DEFAULT_CONFIDENCE_LEVEL = 0.95
    # The default significance level (alpha) for the statistical significance test
    DEFAULT_SIGNIFICANCE_LEVEL = 0.05
    # Number of quantiles to discretize continuous columns, for applying groupby
    NUM_QUANTILES_TO_DISCRETIZE_CONT_COLS = 5
    # Prefix to add to temporary categorical variables created after discretization
    TEMP_CAT_COLUMN_PREFIX = "__categorical__"

    DEFAULT_NOTIMPLEMENTEDERROR_MSG = "not yet implemented for {0}. If you would this to be implemented in the next version, please raise an issue at https://github.com/microsoft/dowhy/issues"

    BootstrapEstimates = namedtuple("BootstrapEstimates", ["estimates", "params"])

    DEFAULT_INTERPRET_METHOD = ["textual_effect_interpreter"]

    # std args to be removed from locals() before being passed to args_dict
    _STD_INIT_ARGS = ("self", "__class__", "args", "kwargs")

    def __init__(
        self,
        identified_estimand: IdentifiedEstimand,
        test_significance: Union[bool, str] = False,
        evaluate_effect_strength: bool = False,
        confidence_intervals: bool = False,
        num_null_simulations: int = DEFAULT_NUMBER_OF_SIMULATIONS_STAT_TEST,
        num_simulations: int = DEFAULT_NUMBER_OF_SIMULATIONS_CI,
        sample_size_fraction: int = DEFAULT_SAMPLE_SIZE_FRACTION,
        confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
        significance_level: float = DEFAULT_SIGNIFICANCE_LEVEL,
        need_conditional_estimates: Union[bool, str] = "auto",
        num_quantiles_to_discretize_cont_cols: int = NUM_QUANTILES_TO_DISCRETIZE_CONT_COLS,
        random_state: Optional[Union[int, np.random.RandomState]] = None,
        **_,
    ):
        """Initializes an estimator with data and names of relevant variables.

        This method is called from the constructors of its child classes.

        :param identified_estimand: probability expression
            representing the target identified estimand to estimate.
        :param test_significance: Binary flag or a string indicating whether to test significance and by which method. All estimators support test_significance="bootstrap" that estimates a p-value for the obtained estimate using the bootstrap method. Individual estimators can override this to support custom testing methods. The bootstrap method supports an optional parameter, num_null_simulations. If False, no testing is done. If True, significance of the estimate is tested using the custom method if available, otherwise by bootstrap.
        :param evaluate_effect_strength: (Experimental) whether to evaluate the strength of effect
        :param confidence_intervals: Binary flag or a string indicating whether the confidence intervals should be computed and which method should be used. All methods support estimation of confidence intervals using the bootstrap method by using the parameter confidence_intervals="bootstrap". The bootstrap method takes in two arguments (num_simulations and sample_size_fraction) that can be optionally specified in the params dictionary. Estimators may also override this to implement their own confidence interval method. If this parameter is False, no confidence intervals are computed. If True, confidence intervals are computed by the estimator's specific method if available, otherwise through bootstrap
        :param num_null_simulations: The number of simulations for testing the
            statistical significance of the estimator
        :param num_simulations: The number of simulations for finding the
            confidence interval (and/or standard error) for a estimate
        :param sample_size_fraction: The size of the sample for the bootstrap
            estimator
        :param confidence_level: The confidence level of the confidence
            interval estimate
        :param significance_level: The significance level (alpha) used to decide
            whether the estimate is statistically significant when test_significance
            is enabled. Defaults to 0.05. This is independent of confidence_level,
            which controls the width of confidence intervals.
        :param need_conditional_estimates: Boolean flag indicating whether
            conditional estimates should be computed. Defaults to True if
            there are effect modifiers in the graph
        :param num_quantiles_to_discretize_cont_cols: The number of quantiles
            into which a numeric effect modifier is split, to enable
            estimation of conditional treatment effect over it.
        :param random_state: Seed or numpy RandomState used to make the
            bootstrap confidence intervals and significance tests reproducible.
            If None (default), results vary between runs.
        :param kwargs: (optional) Additional estimator-specific parameters
        :returns: an instance of the estimator class.
        """
        self._target_estimand = identified_estimand

        self._significance_test = test_significance
        self._effect_strength_eval = evaluate_effect_strength
        self._confidence_intervals = confidence_intervals

        # Setting the default interpret method
        self.interpret_method = CausalEstimator.DEFAULT_INTERPRET_METHOD

        self.logger = logging.getLogger(__name__)

        # Check if some parameters were set, otherwise set to default values
        self.num_null_simulations = num_null_simulations
        self.num_simulations = num_simulations
        self.sample_size_fraction = sample_size_fraction
        self.confidence_level = confidence_level
        self.significance_level = significance_level
        self.num_quantiles_to_discretize_cont_cols = num_quantiles_to_discretize_cont_cols
        # Estimate conditional estimates by default
        self.need_conditional_estimates = need_conditional_estimates

        self._bootstrap_estimates = None
        self._bootstrap_null_estimates = None

        self._random_state = random_state

        self._encoders = Encoders()

    def _get_random_state(self):
        """Return a numpy RandomState built from the estimator's random_state.

        A RandomState instance is returned as-is; an int (or None) is used to
        seed a new RandomState. None preserves the previous non-deterministic
        behavior.
        """
        if isinstance(self._random_state, np.random.RandomState):
            return self._random_state
        return np.random.RandomState(self._random_state)

    def __getstate__(self):
        """Return picklable state, excluding the non-picklable logger (Python < 3.12)."""
        state = self.__dict__.copy()
        logger_obj = state.get("logger")
        if logger_obj is not None:
            state["_logger_name"] = logger_obj.name
            state["_logger_level"] = logger_obj.level
        state.pop("logger", None)
        return state

    def __setstate__(self, state):
        """Restore state and recreate the logger after unpickling."""
        logger_name = state.pop("_logger_name", __name__)
        logger_level = state.pop("_logger_level", None)
        self.__dict__.update(state)
        self.logger = logging.getLogger(logger_name)
        if logger_level is not None:
            self.logger.setLevel(logger_level)

    def reset_encoders(self):
        """
        Removes any reference to data encoders, causing them to be re-created on next `fit()`.

        It's important that data is consistently encoded otherwise models will produce inconsistent output.
        In particular, categorical variables are one-hot encoded; the mapping of original data values
        must be identical between model training/fitting and inference time.

        Encoders are reset when `fit()` is called again, as the data is assumed to have changed.

        A separate encoder is used for each subset of variables (treatment, common causes and effect modifiers).
        """
        self._encoders.reset()

    def _encode(self, data: pd.DataFrame, encoder_name: str):
        """
        Encodes categorical columns in the given data, returning a new dataframe containing
        all original data and the encoded columns. Numerical data is unchanged, categorical
        types are one-hot encoded. `encoder_name` identifies a specific encoder to be used
        if available, or created if not. The encoder can be reused in subsequent calls.

        :param data: Data to encode.
        :param encoder_name: The name for the encoder to be used.
        :returns: The encoded data.
        """
        return self._encoders.encode(data, encoder_name)

    def _set_effect_modifiers(self, data: pd.DataFrame, effect_modifier_names: Optional[List[str]] = None):
        """Sets the effect modifiers for the estimator
        Modifies need_conditional_estimates accordingly to effect modifiers value
        :param effect_modifier_names: Variables on which to compute separate
            effects, or return a heterogeneous effect function. Not all
            methods support this currently.
        """
        self._effect_modifiers = effect_modifier_names
        if effect_modifier_names is not None:
            self._effect_modifier_names = [cname for cname in effect_modifier_names if cname in data.columns]
            if len(self._effect_modifier_names) > 0:
                self._effect_modifiers = data[self._effect_modifier_names]
                self._effect_modifiers = self._encode(self._effect_modifiers, "effect_modifiers")
                self.logger.debug("Effect modifiers: " + ",".join(self._effect_modifier_names))
            else:
                self._effect_modifier_names = []
        else:
            self._effect_modifier_names = []

        self.need_conditional_estimates = (
            self.need_conditional_estimates
            if self.need_conditional_estimates != "auto"
            else (self._effect_modifier_names and len(self._effect_modifier_names) > 0)
        )

    def _set_identified_estimand(self, new_identified_estimand):
        """Method used internally to change the target estimand (required by some refuters)

        :param new_identified_estimand: The new target_estimand to use
        """
        self._target_estimand = new_identified_estimand

    def get_new_estimator_object(
        self,
        identified_estimand,
        test_significance=False,
        evaluate_effect_strength=False,
        confidence_intervals=None,
    ):
        """Create a new estimator of the same type as the one passed in the estimate argument.

        Creates a new object with the identified_estimand

        :param identified_estimand: IdentifiedEstimand
            An instance of the identified estimand class that provides the information with
            respect to which causal pathways are employed when the treatment effects the outcome

        :returns: A new instance of the same estimator class that had generated the given estimate.
        """
        new_estimator = copy.deepcopy(self)

        new_estimator._target_estimand = identified_estimand
        new_estimator._test_significance = test_significance
        new_estimator._effect_strength_eval = evaluate_effect_strength
        new_estimator._confidence_intervals = (
            self._confidence_intervals if confidence_intervals is None else confidence_intervals
        )

        return new_estimator

    def estimate_effect_naive(self, data: pd.DataFrame):
        """Compute a naive (unadjusted) observational difference as a baseline for effect strength.

        Estimates E[Y | T = treatment_value] - E[Y | T = control_value] from the raw data without
        any causal adjustment. This is used internally by :meth:`evaluate_effect_strength` as the
        denominator when computing the ``fraction-effect`` statistic.

        :param data: Pandas dataframe to estimate effect
        :returns: CausalEstimate with the naive observational difference
        """
        treatment_var = self._target_estimand.treatment_variable
        outcome_var = self._target_estimand.outcome_variable

        if len(treatment_var) == 1:
            # Single treatment: index as a Series to get a 1-D boolean mask
            treatment_col = data[treatment_var[0]]
            mask_with = treatment_col == self._treatment_value
            mask_without = treatment_col == self._control_value
        else:
            # Multiple treatments: broadcast scalar or per-treatment values and combine row-wise
            t_val = self._treatment_value
            c_val = self._control_value
            if not isinstance(t_val, (list, tuple)):
                t_val = [t_val] * len(treatment_var)
            if not isinstance(c_val, (list, tuple)):
                c_val = [c_val] * len(treatment_var)
            mask_with = (data[treatment_var] == t_val).all(axis=1)
            mask_without = (data[treatment_var] == c_val).all(axis=1)

        df_withtreatment = data.loc[mask_with]
        df_notreatment = data.loc[mask_without]
        est = np.mean(df_withtreatment[outcome_var]) - np.mean(df_notreatment[outcome_var])
        return CausalEstimate(
            data,
            None,
            None,
            est,
            None,
            None,
            control_value=self._control_value,
            treatment_value=self._treatment_value,
        )

    def _estimate_effect_fn(self, data_df):
        """Function used in conditional effect estimation. This function is to be overridden by each child estimator.

        The overridden function should take in a dataframe as input and return the estimate for that data.
        """
        raise NotImplementedError(
            ("Conditional treatment effects are " + CausalEstimator.DEFAULT_NOTIMPLEMENTEDERROR_MSG).format(
                self.__class__
            )
        )

    def _estimate_conditional_effects(
        self, data: pd.DataFrame, estimate_effect_fn, effect_modifier_names=None, num_quantiles=None
    ):
        """Estimate conditional treatment effects. Common method for all estimators that utilizes a specific estimate_effect_fn implemented by each child estimator.

        If a numeric effect modifier is provided, it is discretized into quantile bins. If you would like a custom discretization, you can do so yourself: create a new column containing the discretized effect modifier and then include that column's name in the effect_modifier_names argument.

        :param data: Pandas dataframe to calculate the conditional effects
        :param estimate_effect_fn: Function that has a single parameter (a data frame) and returns the treatment effect estimate on that data.
        :param effect_modifier_names: Names of effect modifier variables over which the conditional effects will be estimated. If not provided, defaults to the effect modifiers specified during creation of the CausalEstimator object.
        :param num_quantiles: The number of quantiles into which a numeric effect modifier variable is discretized. Does not affect any categorical effect modifiers.

        :returns: A (multi-index) dataframe that provides separate effects for each value of the (discretized) effect modifiers.
        """
        # Defaulting to class default values if parameters are not provided
        if effect_modifier_names is None:
            effect_modifier_names = self._effect_modifier_names
        if num_quantiles is None:
            num_quantiles = self.num_quantiles_to_discretize_cont_cols
        # Checking that there is at least one effect modifier
        if not effect_modifier_names:
            raise ValueError("At least one effect modifier should be specified to compute conditional effects.")
        # Making sure that effect_modifier_names is a list
        effect_modifier_names = parse_state(effect_modifier_names)
        if not all(em in self._effect_modifier_names for em in effect_modifier_names):
            self.logger.warning(
                "At least one of the provided effect modifiers was not included while fitting the estimator. You may get incorrect results. To resolve, fit the estimator again by providing the updated effect modifiers in estimate_effect()."
            )
        # Making a copy since we are going to be changing effect modifier names
        effect_modifier_names = effect_modifier_names.copy()
        prefix = CausalEstimator.TEMP_CAT_COLUMN_PREFIX
        # For every numeric effect modifier, adding a temp categorical column
        for i in range(len(effect_modifier_names)):
            em = effect_modifier_names[i]
            if pd.api.types.is_numeric_dtype(data[em].dtypes):
                categorical_em = prefix + str(em)
                data[categorical_em] = _discretize_numeric_effect_modifier(data[em], num_quantiles)
                effect_modifier_names[i] = categorical_em
        # Grouping by effect modifiers and computing effect separately
        # Adding observed=True to avoid a FutureWarning in pandas (see #1316)
        groupby_columns = effect_modifier_names[0] if len(effect_modifier_names) == 1 else effect_modifier_names
        by_effect_mods = data.groupby(groupby_columns, observed=True)

        # Some estimators access the effect-modifier (grouping) columns inside
        # estimate_effect_fn for feature construction, so those columns must remain
        # available. pandas >=3.0 no longer lets GroupBy.apply include the grouping
        # columns (include_groups=True was removed). Iterating the groups keeps the
        # grouping columns in each sub-frame across all pandas versions.
        group_keys = []
        group_estimates = []
        for group_key, group_df in by_effect_mods:
            group_keys.append(group_key)
            group_estimates.append(estimate_effect_fn(group_df))

        conditional_estimates = _create_conditional_estimates(group_keys, group_estimates, effect_modifier_names)
        # Deleting the temporary categorical columns
        for em in effect_modifier_names:
            if em.startswith(prefix):
                data.pop(em)
        return conditional_estimates

    def _do(self, x, data_df=None):
        raise NotImplementedError(
            ("Do-operator is " + CausalEstimator.DEFAULT_NOTIMPLEMENTEDERROR_MSG).format(self.__class__)
        )

    def do(self, x, data_df=None):
        """Method that implements the do-operator.

        Given a value x for the treatment, returns the expected value of the outcome when the treatment is intervened to a value x.

        :param x: Value of the treatment
        :param data_df: Data on which the do-operator is to be applied.

        :returns: Value of the outcome when treatment is intervened/set to x.

        """
        est = self._do(x, data_df)
        return est

    def construct_symbolic_estimator(self, estimand):
        raise NotImplementedError("Symbolic estimator string is not implemented for {0}.".format(self.__class__))

    def _get_refit_params(self, data: pd.DataFrame, rows=None):
        """Get the estimator-specific arguments of the last fit(), to refit the same estimator in the bootstrap methods.

        :param data: The data that the bootstrap method works on.
        :param rows: Positions of the resampled rows in data. If None, all rows are used in their order.
        :returns: Dictionary of keyword arguments for fit().
        """
        return getattr(self, "_fit_params", {})

    def _generate_bootstrap_estimates(self, data: pd.DataFrame, num_bootstrap_simulations, sample_size_fraction):
        """Helper function to generate causal estimates over bootstrapped samples.

        :param num_bootstrap_simulations: Number of simulations for the bootstrap method.
        :param sample_size_fraction: Fraction of the dataset to be resampled.
        :returns: A collections.namedtuple containing a list of bootstrapped estimates and a dictionary containing parameters used for the bootstrap.
        """
        # The array that stores the results of all estimations
        simulation_results = np.zeros(num_bootstrap_simulations)

        # Find the sample size the proportion with the population size
        sample_size = int(sample_size_fraction * len(data))

        if sample_size > len(data):
            self.logger.warning("WARN: The sample size is greater than the data being sampled")

        self.logger.info("INFO: The sample size: {}".format(sample_size))
        self.logger.info("INFO: The number of simulations: {}".format(num_bootstrap_simulations))

        random_state = self._get_random_state()

        # Perform the set number of simulations
        for index in range(num_bootstrap_simulations):
            rows = resample(np.arange(len(data)), n_samples=sample_size, random_state=random_state)
            new_data = data.iloc[rows]
            new_estimator = self.get_new_estimator_object(
                self._target_estimand,
                # names of treatment and outcome
                test_significance=False,
                evaluate_effect_strength=False,
                confidence_intervals=False,
            )
            new_estimator.fit(
                new_data,
                effect_modifier_names=self._effect_modifier_names,
                **self._get_refit_params(data, rows),
            )
            new_effect = new_estimator.estimate_effect(
                new_data,
                treatment_value=self._treatment_value,
                control_value=self._control_value,
                target_units=self._target_units,
            )
            simulation_results[index] = new_effect.value

        estimates = CausalEstimator.BootstrapEstimates(
            simulation_results,
            {"num_simulations": num_bootstrap_simulations, "sample_size_fraction": sample_size_fraction},
        )
        return estimates

    def _estimate_confidence_intervals_with_bootstrap(
        self,
        data: pd.DataFrame,
        estimate_value,
        confidence_level=None,
        num_simulations=None,
        sample_size_fraction=None,
    ):
        """
        Method to compute confidence interval using bootstrapped sampling.

        :param estimate_value: obtained estimate's value
        :param confidence_level: The level for which to compute CI (e.g., 95% confidence level translates to confidence_level=0.95)
        :param num_simulations: The number of simulations to be performed to get the bootstrap confidence intervals.
        :param sample_size_fraction: The fraction of the dataset to be resampled.
        :returns: confidence interval at the specified level.

        For more details on bootstrap or resampling statistics, refer to the following links:
        https://ocw.mit.edu/courses/mathematics/18-05-introduction-to-probability-and-statistics-spring-2014/readings/MIT18_05S14_Reading24.pdf
        https://projecteuclid.org/download/pdf_1/euclid.ss/1032280214
        """
        # Using class default parameters if not specified
        if num_simulations is None:
            num_simulations = self.num_simulations
        if sample_size_fraction is None:
            sample_size_fraction = self.sample_size_fraction

        # Checking if bootstrap_estimates are already computed
        if self._bootstrap_estimates is None:
            self._bootstrap_estimates = self._generate_bootstrap_estimates(data, num_simulations, sample_size_fraction)
        elif CausalEstimator.is_bootstrap_parameter_changed(self._bootstrap_estimates.params, locals()):
            # Checked if any parameter is changed from the previous std error estimate
            self._bootstrap_estimates = self._generate_bootstrap_estimates(data, num_simulations, sample_size_fraction)
        # Now use the data obtained from the simulations to get the value of the confidence estimates
        bootstrap_estimates = self._bootstrap_estimates.estimates
        # Get the variations of each bootstrap estimate and sort
        bootstrap_variations = [bootstrap_estimate - estimate_value for bootstrap_estimate in bootstrap_estimates]
        sorted_bootstrap_variations = np.sort(bootstrap_variations)

        # Now we take the (1-p)/2 th and the 1-(1-p)/2 th variations, where p is the chosen confidence level
        left_fraction = (1 - confidence_level) / 2
        right_fraction = 1 - left_fraction
        upper_bound_index = int(left_fraction * len(sorted_bootstrap_variations))
        lower_bound_index = int(right_fraction * len(sorted_bootstrap_variations))

        # Get the lower and upper bounds by subtracting the variations from the estimate
        lower_bound = estimate_value - sorted_bootstrap_variations[lower_bound_index]
        upper_bound = estimate_value - sorted_bootstrap_variations[upper_bound_index]
        return lower_bound, upper_bound

    def _estimate_confidence_intervals(self, confidence_level=None, method=None, **kwargs):
        """
        This method is to be overriden by the child classes, so that they
        can run a confidence interval estimation method suited to the specific
        causal estimator.
        """
        raise NotImplementedError(
            (
                "This method for estimating confidence intervals is "
                + CausalEstimator.DEFAULT_NOTIMPLEMENTEDERROR_MSG
                + " Meanwhile, you can try the bootstrap method (method='bootstrap') to estimate confidence intervals."
            ).format(self.__class__)
        )

    def estimate_confidence_intervals(
        self, data: pd.DataFrame, estimate_value, confidence_level=None, method=None, **kwargs
    ):
        """Find the confidence intervals corresponding to any estimator
        By default, this is done with the help of bootstrapped confidence intervals
        but can be overridden if the specific estimator implements other methods of estimating confidence intervals.

        If the method provided is not bootstrap, this function calls the implementation of the specific estimator.

        :param estimate_value: obtained estimate's value
        :param method: Method for estimating confidence intervals.
        :param confidence_level: The confidence level of the confidence intervals of the estimate.
        :param kwargs: Other optional args to be passed to the CI method.
        :returns: The obtained confidence interval.
        """
        if method is None:
            if self._confidence_intervals:
                method = self._confidence_intervals  # this is either True or methodname
            else:
                method = "default"
        confidence_intervals = None
        if confidence_level is None:
            confidence_level = self.confidence_level
        if method == "default" or method is True:  # user has not provided any method
            try:
                confidence_intervals = self._estimate_confidence_intervals(confidence_level, method=method, **kwargs)
            except NotImplementedError:
                confidence_intervals = self._estimate_confidence_intervals_with_bootstrap(
                    data, estimate_value, confidence_level, **kwargs
                )
        else:
            if method == "bootstrap":
                confidence_intervals = self._estimate_confidence_intervals_with_bootstrap(
                    data, estimate_value, confidence_level, **kwargs
                )
            else:
                confidence_intervals = self._estimate_confidence_intervals(confidence_level, method=method, **kwargs)
        return confidence_intervals

    def _estimate_std_error_with_bootstrap(self, data: pd.DataFrame, num_simulations=None, sample_size_fraction=None):
        """Compute standard error using the bootstrap method. Standard error
        and confidence intervals use the same parameter num_simulations for
        the number of bootstrap simulations.

        :param num_simulations: Number of bootstrapped samples.
        :param sample_size_fraction: Fraction of data to be resampled.
        :returns: Standard error of the obtained estimate.
        """
        # Use existing params, if new user defined params are not present
        if num_simulations is None:
            num_simulations = self.num_simulations
        if sample_size_fraction is None:
            sample_size_fraction = self.sample_size_fraction
        # Checking if bootstrap_estimates are already computed
        if self._bootstrap_estimates is None:
            self._bootstrap_estimates = self._generate_bootstrap_estimates(data, num_simulations, sample_size_fraction)
        elif CausalEstimator.is_bootstrap_parameter_changed(self._bootstrap_estimates.params, locals()):
            # Check if any parameter is changed from the previous std error estimate
            self._bootstrap_estimates = self._generate_bootstrap_estimates(data, num_simulations, sample_size_fraction)

        std_error = np.std(self._bootstrap_estimates.estimates)
        return std_error

    def _estimate_std_error(self, method=None, **kwargs):
        """
        This method is to be overriden by the child classes, so that they
        can run a standard error estimation method suited to the specific
        causal estimator.
        """
        raise NotImplementedError(
            (
                "This method for estimating standard errors is "
                + CausalEstimator.DEFAULT_NOTIMPLEMENTEDERROR_MSG
                + " Meanwhile, you can try the bootstrap method (method='bootstrap') to estimate standard errors."
            ).format(self.__class__)
        )

    def estimate_std_error(self, data: pd.DataFrame, method=None, **kwargs):
        """Compute standard error of an obtained causal estimate.

        :param method: Method for computing the standard error.
        :param kwargs: Other optional parameters to be passed to the estimating method.
        :returns: Standard error of the causal estimate.
        """
        if method is None:
            if self._confidence_intervals:
                method = self._confidence_intervals
            else:
                method = "default"
        std_error = None
        if method == "default" or method is True:  # user has not provided any method
            try:
                std_error = self._estimate_std_error(method, **kwargs)
            except NotImplementedError:
                std_error = self._estimate_std_error_with_bootstrap(data, **kwargs)
        else:
            if method == "bootstrap":
                std_error = self._estimate_std_error_with_bootstrap(data, **kwargs)
            else:
                std_error = self._estimate_std_error(method, **kwargs)
        return std_error

    def _test_significance_with_bootstrap(self, data: pd.DataFrame, estimate_value, num_null_simulations=None):
        """Test statistical significance of an estimate using the bootstrap method.

        :param estimate_value: Obtained estimate's value
        :param num_null_simulations: Number of simulations for the null hypothesis
        :returns: p-value of the statistical significance test.
        """
        # Use existing params, if new user defined params are not present
        if num_null_simulations is None:
            num_null_simulations = self.num_null_simulations
        do_retest = self._bootstrap_null_estimates is None or CausalEstimator.is_bootstrap_parameter_changed(
            self._bootstrap_null_estimates.params, locals()
        )
        if do_retest:
            null_estimates = np.zeros(num_null_simulations)
            new_estimand = copy.deepcopy(self._target_estimand)
            new_estimand.outcome_variable = ["dummy_outcome"]
            random_state = self._get_random_state()
            for i in range(num_null_simulations):
                new_outcome = random_state.permutation(data[self._target_estimand.outcome_variable])
                new_data = data.assign(dummy_outcome=new_outcome)
                new_estimator = self.get_new_estimator_object(
                    new_estimand,
                    test_significance=False,
                    evaluate_effect_strength=False,
                    confidence_intervals=False,
                )
                new_estimator.fit(
                    data=new_data,
                    effect_modifier_names=self._effect_modifier_names,
                    **self._get_refit_params(data),
                )

                new_effect = new_estimator.estimate_effect(
                    new_data,
                    treatment_value=self._treatment_value,
                    control_value=self._control_value,
                    target_units=self._target_units,
                )
                null_estimates[i] = new_effect.value
            self._bootstrap_null_estimates = CausalEstimator.BootstrapEstimates(
                null_estimates, {"num_null_simulations": num_null_simulations, "sample_size_fraction": 1}
            )

        # Processing the null hypothesis estimates
        sorted_null_estimates = np.sort(self._bootstrap_null_estimates.estimates)
        self.logger.debug("Null estimates: {0}".format(sorted_null_estimates))
        median_estimate = sorted_null_estimates[int(num_null_simulations / 2)]
        # Doing a two-sided test
        if estimate_value > median_estimate:
            # Being conservative with the p-value reported
            estimate_index = np.searchsorted(sorted_null_estimates, estimate_value, side="left")
            p_value = 1 - (estimate_index / num_null_simulations)
        if estimate_value <= median_estimate:
            # Being conservative with the p-value reported
            estimate_index = np.searchsorted(sorted_null_estimates, estimate_value, side="right")
            p_value = estimate_index / num_null_simulations
        # If the estimate_index is 0, it depends on the number of simulations
        if p_value == 0:
            p_value = (0, 1 / len(sorted_null_estimates))  # a tuple determining the range.
        elif p_value == 1:
            p_value = (1 - 1 / len(sorted_null_estimates), 1)
        signif_dict = {"p_value": p_value}
        return signif_dict

    def _test_significance(self, estimate_value, method=None, **kwargs):
        """
        This method is to be overriden by the child classes, so that they
        can run a significance test suited to the specific
        causal estimator.
        """
        raise NotImplementedError(
            (
                "This method for testing statistical significance is "
                + CausalEstimator.DEFAULT_NOTIMPLEMENTEDERROR_MSG
                + " Meanwhile, you can try the bootstrap method (method='bootstrap') to test statistical significance."
            ).format(self.__class__)
        )

    def test_significance(self, data: pd.DataFrame, estimate_value, method=None, **kwargs):
        """Test statistical significance of obtained estimate.

        By default, uses resampling to create a non-parametric significance test.
        A general procedure. Individual child estimators can implement different methods.
        If the method name is different from "bootstrap", this function calls the
        implementation of the child estimator.

        :param self: object instance of class Estimator
        :param estimate_value: obtained estimate's value
        :param method: Method for checking statistical significance

        :returns: p-value from the significance test

        """
        if method is None:
            if self._significance_test:
                method = self._significance_test  # this is either True or methodname
            else:
                method = "default"
        signif_dict = None
        if method == "default" or method is True:  # user has not provided any method
            try:
                signif_dict = self._test_significance(estimate_value, method, **kwargs)
            except NotImplementedError:
                signif_dict = self._test_significance_with_bootstrap(data, estimate_value, **kwargs)
        else:
            if method == "bootstrap":
                signif_dict = self._test_significance_with_bootstrap(data, estimate_value, **kwargs)
            else:
                signif_dict = self._test_significance(estimate_value, method, **kwargs)
        return signif_dict

    def evaluate_effect_strength(self, data: pd.DataFrame, estimate):
        fraction_effect_explained = self._evaluate_effect_strength(data, estimate, method="fraction-effect")
        # Need to test r-squared before supporting
        # effect_r_squared = self._evaluate_effect_strength(estimate, method="r-squared")
        strength_dict = {
            "fraction-effect": fraction_effect_explained
            #       'r-squared': effect_r_squared
        }
        return strength_dict

    def _evaluate_effect_strength(self, data: pd.DataFrame, estimate, method="fraction-effect"):
        supported_methods = ["fraction-effect"]
        if method not in supported_methods:
            raise NotImplementedError("This method is not supported for evaluating effect strength")
        if method == "fraction-effect":
            naive_obs_estimate = self.estimate_effect_naive(data)
            self.logger.debug(estimate.value, naive_obs_estimate.value)
            fraction_effect_explained = estimate.value / naive_obs_estimate.value
            return fraction_effect_explained
        # elif method == "r-squared":
        #    outcome_mean = np.mean(self._outcome)
        #    total_variance = np.sum(np.square(self._outcome - outcome_mean))
        # Assuming a linear model with one variable: the treatment
        # Currently only works for continuous y
        #    causal_model = outcome_mean + estimate.value*self._treatment
        #    squared_residual = np.sum(np.square(self._outcome - causal_model))
        #    r_squared = 1 - (squared_residual/total_variance)
        #    return r_squared
        else:
            return None

    def update_input(self, treatment_value, control_value, target_units):
        self._control_value = control_value
        self._treatment_value = treatment_value
        self._target_units = target_units

    @staticmethod
    def is_bootstrap_parameter_changed(bootstrap_estimates_params, given_params):
        """Check whether parameters of the bootstrap have changed.

        This is an efficiency method that checks if fresh resampling of the bootstrap samples is required.
        Returns True if parameters have changed and resampling should be done again.

        :param bootstrap_estimates_params: A dictionary of parameters for the current bootstrap samples
        :param given_params: A dictionary of parameters passed by the user
        :returns: A binary flag denoting whether the parameters are different.
        """
        is_any_parameter_changed = False
        for prm, val in bootstrap_estimates_params.items():
            given_val = given_params.get(prm, None)
            if given_val is not None and given_val != val:
                is_any_parameter_changed = True
                break
        return is_any_parameter_changed

    def target_units_tostr(self):
        s = ""
        if type(self._target_units) is str:
            s += self._target_units
        elif callable(self._target_units):
            s += "Data subset defined by a function"
        elif isinstance(self._target_units, pd.DataFrame):
            s += "Data subset provided as a data frame"
        return s

    def signif_results_tostr(self, signif_results):
        """Format the significance test result as a human-readable string.

        The p-value is reported as a single number, except when the estimate is
        more extreme than every bootstrap null sample, in which case the exact
        value cannot be determined from a finite number of simulations and a
        bound is reported instead (``p < x`` or ``p > x``). A conclusion is added
        based on ``significance_level`` (alpha): "significant", "not significant",
        or "inconclusive" when the bound straddles alpha.

        :param signif_results: dict with key ``p_value`` (float, 2-tuple bound, or
            numpy array for multiple treatments).
        :returns: formatted string with the p-value and the significance conclusion.
        """
        alpha = self.significance_level
        pval = signif_results["p_value"]

        def _conclusion(is_significant):
            return "significant" if is_significant else "not significant"

        if isinstance(pval, tuple):
            low, high = pval
            if low == 0:
                pval_str = "p < {:.3g}".format(high)
            elif high == 1:
                pval_str = "p > {:.3g}".format(low)
            else:
                pval_str = "{:.3g} < p < {:.3g}".format(low, high)
            if high <= alpha:
                conclusion = _conclusion(True)
            elif low >= alpha:
                conclusion = _conclusion(False)
            else:
                conclusion = "inconclusive (limited by the number of simulations)"
        elif isinstance(pval, np.ndarray):
            pval_str = "[{}]".format(", ".join("{:.3g}".format(p) for p in pval))
            conclusion = "[{}]".format(", ".join(_conclusion(p <= alpha) for p in pval))
        else:
            pval_str = "{:.3g}".format(pval)
            conclusion = _conclusion(pval <= alpha)

        return "{} ({} at alpha={:.3g}; H0: treatment has no causal effect on outcome)".format(
            pval_str, conclusion, alpha
        )


def _warn_if_nan_in_data(data: pd.DataFrame, treatment: List[str], outcome: List[str]) -> None:
    """Emits a warning if any treatment or outcome columns contain NaN values.

    NaN values are propagated silently by most estimators, producing a NaN estimate
    with no diagnostic information. This helper surfaces the issue early so users can
    resolve it before fitting.

    :param data: DataFrame passed to estimate_effect.
    :param treatment: List of treatment column names.
    :param outcome: List of outcome column names.
    """
    columns_to_check = list(treatment) + list(outcome)
    columns_with_nan = [col for col in columns_to_check if col in data.columns and data[col].isna().any()]
    if columns_with_nan:
        warnings.warn(
            f"Data contains NaN values in column(s): {columns_with_nan}. "
            "Missing data can introduce bias if not handled appropriately for the causal model. "
            "Consult the missing-data literature (e.g., Mohan & Pearl 2021) before deciding how to proceed.",
            UserWarning,
            stacklevel=4,
        )


def estimate_effect(
    data: pd.DataFrame,
    treatment: Union[str, List[str]],
    outcome: Union[str, List[str]],
    identifier_name: str,
    estimator: CausalEstimator,
    control_value: int = 0,
    treatment_value: int = 1,
    target_units: str = "ate",
    effect_modifiers: List[str] = None,
    fit_estimator: bool = True,
    method_params: Optional[Dict] = None,
):
    """Estimate the identified causal effect.

    In addition, you can directly call any of the EconML estimation methods. The convention is "backdoor.econml.path-to-estimator-class". For example, for the double machine learning estimator ("DML" class) that is located inside "dml" module of EconML, you can use the method name, "backdoor.econml.dml.DML". CausalML estimators can also be called. See `this demo notebook <https://py-why.github.io/dowhy/example_notebooks/dowhy-conditional-treatment-effects.html>`_.

    :param treatment: Name of the treatment
    :param outcome: Name of the outcome
    :param estimator: Instance of a CausalEstimator to use
    :param control_value: Value of the treatment in the control group, for effect estimation.  If treatment is multi-variate, this can be a list.
    :param treatment_value: Value of the treatment in the treated group, for effect estimation. If treatment is multi-variate, this can be a list.
    :param target_units: (Experimental) The units for which the treatment effect should be estimated. This can be of three types. (1) a string for common specifications of target units (namely, "ate", "att" and "atc"), (2) a lambda function that can be used as an index for the data (pandas DataFrame), or (3) a new DataFrame that contains values of the effect_modifiers and effect will be estimated only for this new data.
    :param effect_modifiers: Names of effect modifier variables can be (optionally) specified here too, since they do not affect identification. If None, the effect_modifiers from the CausalModel are used.
    :param fit_estimator: Boolean flag on whether to fit the estimator.
        Setting it to False is useful to estimate the effect on new data using a previously fitted estimator.
    :returns: An instance of the CausalEstimate class, containing the causal effect estimate
        and other method-dependent information
    """

    if effect_modifiers is None:
        effect_modifiers = []

    treatment = parse_state(treatment)
    outcome = parse_state(outcome)
    causal_estimator_class = estimator.__class__

    identified_estimand = estimator._target_estimand
    identified_estimand.set_identifier_method(identifier_name)

    if identified_estimand.no_directed_path:
        logger.warning("No directed path from {0} to {1}.".format(treatment, outcome))
        return CausalEstimate(
            None, None, None, 0, identified_estimand, None, control_value=control_value, treatment_value=treatment_value
        )
    # Check if estimator's target estimand is identified
    elif identified_estimand.estimands[identifier_name] is None:
        error_msg = f"No valid identified estimand for '{identifier_name}'. Ensure that the identification step succeeded for this estimator method (e.g. the graph must contain valid instruments for 'iv.instrumental_variable')."
        logger.error(error_msg)
        raise ValueError(error_msg)

    _warn_if_nan_in_data(data, treatment, outcome)

    if fit_estimator:
        estimator.fit(
            data=data,
            effect_modifier_names=effect_modifiers,
            **method_params["fit_params"] if "fit_params" in method_params else {},
        )

    estimate = estimator.estimate_effect(
        data,
        treatment_value=treatment_value,
        control_value=control_value,
        target_units=target_units,
        confidence_intervals=estimator._confidence_intervals,
    )

    if estimator._significance_test:
        estimator.test_significance(data, estimate.value, method=estimator._significance_test)
    if estimator._confidence_intervals:
        estimator.estimate_confidence_intervals(
            data,
            estimate.value,
            confidence_level=estimator.confidence_level,
            method=estimator._confidence_intervals,
        )
    if estimator._effect_strength_eval:
        effect_strength_dict = estimator.evaluate_effect_strength(data, estimate)
        estimate.add_effect_strength(effect_strength_dict)

    # Store parameters inside estimate object for refutation methods
    # TODO: This add_params needs to move to the estimator class
    # inside estimate_effect and estimate_conditional_effect
    estimate.add_params(
        estimand_type=identified_estimand.estimand_type,
        estimator_class=causal_estimator_class,
        test_significance=estimator._significance_test,
        evaluate_effect_strength=estimator._effect_strength_eval,
        confidence_intervals=estimator._confidence_intervals,
        target_units=target_units,
        effect_modifiers=effect_modifiers,
    )

    return estimate


class CausalEstimate:
    """Class for the estimate object that every causal estimator returns"""

    def __init__(
        self,
        data,
        treatment_name,
        outcome_name,
        estimate,
        target_estimand,
        realized_estimand_expr,
        control_value,
        treatment_value,
        conditional_estimates=None,
        **kwargs,
    ):
        # TODO: Remove _data, _treatment_name and _outcome_name from this object
        # we save them here to enable the methods that required these properties saved in the estimator
        # eventually we should call those methods and just save the results in this object
        # instead of having this object invoke the estimator methods with the data.
        self._data = data
        self._treatment_name = treatment_name
        self._outcome_name = outcome_name
        self.value = estimate
        self.target_estimand = target_estimand
        self.realized_estimand_expr = realized_estimand_expr
        self.control_value = control_value
        self.treatment_value = treatment_value
        self.conditional_estimates = conditional_estimates
        self.params = kwargs
        if self.params is not None:
            for key, value in self.params.items():
                setattr(self, key, value)

        self.effect_strength = None

    def add_estimator(self, estimator_instance):
        self.estimator = estimator_instance

    def add_effect_strength(self, strength_dict):
        self.effect_strength = strength_dict

    def add_params(self, **kwargs):
        self.params.update(kwargs)

    def get_confidence_intervals(self, confidence_level=None, method=None, **kwargs):
        """Get confidence intervals of the obtained estimate.

        By default, this is done with the help of bootstrapped confidence intervals
        but can be overridden if the specific estimator implements other methods of estimating confidence intervals.

        If the method provided is not bootstrap, this function calls the implementation of the specific estimator.

        :param method: Method for estimating confidence intervals.
        :param confidence_level: The confidence level of the confidence intervals of the estimate.
        :param kwargs: Other optional args to be passed to the CI method.
        :returns: The obtained confidence interval.
        """
        confidence_intervals = self.estimator.estimate_confidence_intervals(
            data=self._data,
            estimate_value=self.value,
            confidence_level=confidence_level,
            method=method,
            **kwargs,
        )
        return confidence_intervals

    def get_standard_error(self, method=None, **kwargs):
        """Get standard error of the obtained estimate.

        By default, this is done with the help of bootstrapped standard errors
        but can be overridden if the specific estimator implements other methods of estimating standard error.

        If the method provided is not bootstrap, this function calls the implementation of the specific estimator.

        :param method: Method for computing the standard error.
        :param kwargs: Other optional parameters to be passed to the estimating method.
        :returns: Standard error of the causal estimate.

        """
        std_error = self.estimator.estimate_std_error(self._data, method=method, **kwargs)
        return std_error

    def test_stat_significance(self, method=None, **kwargs):
        """Test statistical significance of the estimate obtained.

        By default, uses resampling to create a non-parametric significance test.
        Individual child estimators can implement different methods.
        If the method name is different from "bootstrap", this function calls the
        implementation of the child estimator.

        :param method: Method for checking statistical significance
        :param kwargs: Other optional parameters to be passed to the estimating method.

        :returns: p-value from the significance test
        """
        signif_results = self.estimator.test_significance(self._data, self.value, method=method, **kwargs)
        return {"p_value": signif_results["p_value"]}

    def estimate_conditional_effects(
        self, effect_modifiers=None, num_quantiles=CausalEstimator.NUM_QUANTILES_TO_DISCRETIZE_CONT_COLS
    ):
        """Estimate treatment effect conditioned on given variables.

        If a numeric effect modifier is provided, it is discretized into quantile bins. If you would like a custom discretization, you can do so yourself: create a new column containing the discretized effect modifier and then include that column's name in the effect_modifier_names argument.

        :param effect_modifiers: Names of effect modifier variables over which the conditional effects will be estimated. If not provided, defaults to the effect modifiers specified during creation of the CausalEstimator object.
        :param num_quantiles: The number of quantiles into which a numeric effect modifier variable is discretized. Does not affect any categorical effect modifiers.

        :returns: A (multi-index) dataframe that provides separate effects for each value of the (discretized) effect modifiers.
        """
        return self.estimator._estimate_conditional_effects(
            data=self._data,
            estimate_effect_fn=self.estimator._estimate_effect_fn,
            effect_modifier_names=effect_modifiers,
            num_quantiles=num_quantiles,
        )

    def interpret(self, method_name=None, **kwargs):
        """Interpret the causal estimate.

        :param method_name: Method used (string) or a list of methods. If None, then the default for the specific estimator is used.
        :param kwargs:: Optional parameters that are directly passed to the interpreter method.

        :returns: Interpretation result (type depends on interpreter) for a single method, or a list of results for multiple methods.

        """
        if method_name is None:
            method_name = self.estimator.interpret_method
        method_name_arr = parse_state(method_name)

        results = []
        for method in method_name_arr:
            interpreter = interpreters.get_class_object(method)
            results.append(interpreter(self, **kwargs).interpret(self._data))
        if len(results) == 1:
            return results[0]
        return results

    def __str__(self):
        s = "*** Causal Estimate ***\n"
        # No estimand was identified (identification failed)
        if self.target_estimand is None:
            return "Estimation failed! No relevant identified estimand available for this estimation method."
        s += "\n## Identified estimand\n{0}".format(self.target_estimand.__str__(only_target_estimand=True))
        s += "\n## Realized estimand\n{0}".format(self.realized_estimand_expr)
        if hasattr(self, "estimator"):
            s += "\nTarget units: {0}\n".format(self.estimator.target_units_tostr())
        s += "\n## Estimate\n"
        s += "Mean value: {0}\n".format(self.value)
        s += ""
        if hasattr(self, "cate_estimates"):
            s += "Effect estimates: {0}\n".format(self.cate_estimates)
        if hasattr(self, "estimator"):
            if self.estimator._significance_test:
                s += "p-value: {0}\n".format(self.estimator.signif_results_tostr(self.test_stat_significance()))
            if self.estimator._confidence_intervals:
                s += "{0}% confidence interval: {1}\n".format(
                    100 * self.estimator.confidence_level, self.get_confidence_intervals()
                )
        if self.conditional_estimates is not None:
            s += "### Conditional Estimates\n"
            s += str(self.conditional_estimates)
        if self.effect_strength is not None:
            s += "\n## Effect Strength\n"
            s += "Change in outcome attributable to treatment: {}\n".format(self.effect_strength["fraction-effect"])
            # s += "Variance in outcome explained by treatment: {}\n".format(self.effect_strength["r-squared"])
        return s

    __repr__ = __str__


class RealizedEstimand(object):
    def __init__(self, identified_estimand, estimator_name):
        self.treatment_variable = identified_estimand.treatment_variable
        self.outcome_variable = identified_estimand.outcome_variable
        self.backdoor_variables = identified_estimand.get_backdoor_variables()
        self.general_adjustment_variables = identified_estimand.get_general_adjustment_variables()
        self.instrumental_variables = identified_estimand.instrumental_variables
        self.estimand_type = identified_estimand.estimand_type
        self.estimand_expression = None
        self.assumptions = None
        self.estimator_name = estimator_name

    def update_assumptions(self, estimator_assumptions):
        self.assumptions = estimator_assumptions

    def update_estimand_expression(self, estimand_expression):
        self.estimand_expression = estimand_expression

    def __str__(self):
        s = "Realized estimand: {0}\n".format(self.estimator_name)
        s += "Realized estimand type: {0}\n".format(self.estimand_type)
        s += "Estimand expression:\n{0}\n".format(sp.pretty(self.estimand_expression))
        j = 1
        for ass_name, ass_str in self.assumptions.items():
            s += "Estimand assumption {0}, {1}: {2}\n".format(j, ass_name, ass_str)
            j += 1
        return s

    __repr__ = __str__
