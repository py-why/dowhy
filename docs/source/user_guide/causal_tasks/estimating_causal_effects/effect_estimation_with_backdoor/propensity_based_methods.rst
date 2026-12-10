Propensity-based methods
========================

Propensity-based methods are backdoor estimation methods that involve estimating the action as a function of the backdoor variables, :math:`P(A|W)`. This fitted function is then used to derive matching, stratification or weighting methods. 

Propensity-Based Matching
-------------------------

>>> causal_estimate_match = model.estimate_effect(identified_estimand,
>>>                                              method_name="backdoor.propensity_score_matching",
>>>                                              target_units="atc")
>>> print(causal_estimate_match)
>>> print("Causal Estimate is " + str(causal_estimate_match.value))

Propensity-based Stratification
--------------------------------

>>> causal_estimate_strat = model.estimate_effect(identified_estimand,
>>>                                              method_name="backdoor.propensity_score_stratification",
>>>                                              target_units="att")
>>> print(causal_estimate_strat)
>>> print("Causal Estimate is " + str(causal_estimate_strat.value))

Inverse Propensity Weighting
----------------------------

>>> causal_estimate_ipw = model.estimate_effect(identified_estimand,
>>>                                            method_name="backdoor.propensity_score_weighting",
>>>                                            target_units = "ate",
>>>                                            method_params={"weighting_scheme":"ips_weight"})
>>> print(causal_estimate_ipw)
>>> print("Causal Estimate is " + str(causal_estimate_ipw.value))


Generalized overlap weighting
-----------------------------

When a treatment has several mutually exclusive levels, differences between
separate pairwise comparisons can reflect different target populations.
Generalized overlap weighting compares any two levels in a single population
where all fitted levels are plausible. Request the average treatment effect
in this overlap population (ATO) explicitly.

.. code-block:: python

   effect = model.estimate_effect(
       identified_estimand,
       method_name="backdoor.generalized_overlap_weighting",
       treatment_value="high",
       control_value="low",
       target_units="ato",
   )

Let :math:`e_j(x) = P(T=j \mid X=x)` denote the assignment probability for
level :math:`j` given the adjustment variables. The tilting function is
:math:`h(x) = (\sum_j 1/e_j(x))^{-1}`. For a unit observed in group
:math:`j`, the weight is :math:`h(x)/e_j(x)`. The estimator subtracts the
weighted control mean from the weighted treatment mean, normalizing within
each group. For binary treatment this weights each unit by its probability of
receiving the other treatment. With heterogeneous effects, the ATO can differ
from the full-population ATE.

Causal interpretation assumes consistency, conditional exchangeability and
common support. The estimator requires strictly positive fitted probabilities
for every level. Supply a classifier through
``method_params={"propensity_score_model": classifier}`` to replace logistic
regression. Bootstrap inference refits the classifier and requires every
resample to retain all fitted treatment levels.

See `Li and Li (2019) <https://doi.org/10.1214/19-AOAS1282>`_.
