"""Shapley attribution of a target mean change in an affine causal DAG."""

from fractions import Fraction
from itertools import chain
from math import fsum, ldexp
from typing import Any, Dict, List

import networkx as nx
import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype
from scipy.special import roots_legendre

from dowhy.graph import validate_acyclic, validate_node_in_graph


def distribution_change_linear(
    graph: nx.DiGraph, old_data: pd.DataFrame, new_data: pd.DataFrame, target_node: Any
) -> Dict[Any, float]:
    """Attribute a change in the target mean to changes in affine causal mechanisms.

    Fit each node's conditional mean by ordinary least squares separately in each regime. A player replaces a
    node's entire conditional mean (intercept and slopes together). The Shapley values sum to the observed
    target mean in the new regime minus its mean in the old regime, up to floating-point error.

    Parameters
    ----------
    graph : networkx.DiGraph
        Known causal DAG shared by both regimes. The causal interpretation assumes no unmeasured common
        causes of the modeled nodes and affine conditional means in each regime.
    old_data, new_data : pandas.DataFrame
        Observations from the two regimes. The target and its ancestors must have finite real-valued numeric
        columns. Each local regression with an intercept must have full column rank in each regime.
        The datasets may have different numbers of rows.
    target_node : Hashable
        Node whose mean change is attributed.

    Returns
    -------
    dict
        Signed contribution of each ancestor and the target itself, in units of the target. Values are exact
        for the fitted affine models up to roundoff. The fits themselves are subject to sampling error.
    """
    if not graph.is_directed() or graph.is_multigraph():
        raise ValueError("Expected a directed graph with at most one edge per pair of nodes.")
    validate_node_in_graph(graph, target_node)
    validate_acyclic(graph)
    ancestors = graph.subgraph(nx.ancestors(graph, target_node) | {target_node})
    generations = list(nx.topological_generations(ancestors))
    nodes = [node for generation in generations for node in generation]
    indices = {node: i for i, node in enumerate(nodes)}
    parents = [np.array([indices[p] for p in ancestors.predecessors(node)], dtype=int) for node in nodes]

    old, old_means, old_centers = _numeric_samples(old_data, nodes)
    new, new_means, new_centers = _numeric_samples(new_data, nodes)
    # Express both sets of fitted slopes in common units for each node.
    magnitudes = np.maximum(np.abs(old).max(axis=0), np.abs(new).max(axis=0))
    exponents = np.frexp(magnitudes)[1]
    try:
        with np.errstate(all="raise"):
            old_slopes = _fit_conditional_means(old, old_centers, exponents, nodes, parents)
            new_slopes = _fit_conditional_means(new, new_centers, exponents, nodes, parents)
            mean_changes, shift = _scaled_mean_changes(old_means, new_means, exponents)
            values = _integrate_marginal_changes(mean_changes, old_slopes, new_slopes, parents, len(generations))
        # Scalar ldexp rounds subnormal results and still raises on overflow.
        target_exponent = int(exponents[indices[target_node]]) + shift
        return {node: ldexp(float(values[i]), target_exponent) for i, node in enumerate(nodes)}
    except (FloatingPointError, OverflowError) as error:
        raise ValueError(
            "The fit or its contributions cannot be represented within the floating-point range."
        ) from error


def _scaled_mean_changes(
    old_means: List[Fraction], new_means: List[Fraction], exponents: np.ndarray
) -> tuple[np.ndarray, int]:
    # First difference in the original units, then convert to the units of the fitted slopes.
    changes = [
        (new - old) / (Fraction(2) ** int(exponent)) for old, new, exponent in zip(old_means, new_means, exponents)
    ]
    # The integral is linear in the mean changes. Center their binary exponents around zero
    # with one common factor so cancellation residuals survive conversion to float.
    powers = [x.numerator.bit_length() - x.denominator.bit_length() for x in changes if x]
    shift = (min(powers) + max(powers)) // 2 if powers else 0
    unit = Fraction(2) ** shift
    return np.array([float(x / unit) for x in changes]), shift


def _integrate_marginal_changes(
    mean_changes: np.ndarray,
    old_slopes: List[np.ndarray],
    new_slopes: List[np.ndarray],
    parents: List[np.ndarray],
    depth: int,
) -> np.ndarray:
    # Express both equations relative to the old marginal means. All old intercepts are then zero.
    intercept_changes = np.array([mean_changes[i] - new_slopes[i] @ mean_changes[p] for i, p in enumerate(parents)])
    slope_changes = [new - old for old, new in zip(old_slopes, new_slopes)]

    # A path visits each node at most once, so the hybrid target mean is multilinear in the switches.
    # Its diagonal gradient has degree at most the longest path length in nodes minus one.
    points, weights = roots_legendre((depth + 1) // 2)
    contributions = np.zeros(len(parents))
    for t, weight in zip((points + 1) / 2, weights / 2):
        slopes = [old + t * delta for old, delta in zip(old_slopes, slope_changes)]
        means = np.empty(len(parents))
        local_changes = np.empty(len(parents))
        for i, p in enumerate(parents):
            means[i] = t * intercept_changes[i] + slopes[i] @ means[p]
            local_changes[i] = intercept_changes[i] + slope_changes[i] @ means[p]

        # Differentiate the target mean with respect to each node mean in reverse topological order.
        sensitivities = np.zeros(len(parents))
        sensitivities[-1] = 1  # The target is the only sink of its ancestral subgraph.
        for i in reversed(range(len(parents))):
            sensitivities[parents[i]] += sensitivities[i] * slopes[i]
        contributions += weight * sensitivities * local_changes

    return contributions


def _sample_mean(column: np.ndarray) -> Fraction:
    # Retain the rounding residual so that nearby regime means can be differenced accurately.
    try:
        total = fsum(column)
        residual = fsum(chain(column, (-total,)))
        return (Fraction(total) + Fraction(residual)) / len(column)
    except OverflowError:
        # A finite mean can have an overflowing partial sum, even when the final sum is small.
        return sum((Fraction(float(x)) for x in column), Fraction()) / len(column)


def _numeric_samples(data: pd.DataFrame, nodes: List[Any]) -> tuple[np.ndarray, List[Fraction], List[Fraction]]:
    missing = [node for node in nodes if node not in data.columns]
    if missing:
        raise ValueError(f"Missing columns for nodes: {missing}.")
    selected = data[nodes]
    if not selected.columns.is_unique:
        raise ValueError("Each node must have a unique data column.")
    if not all(is_float_dtype(dtype) or is_integer_dtype(dtype) for dtype in selected.dtypes):
        raise ValueError("The target and its ancestors must have real-valued numeric columns.")
    samples = selected.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Each regime must have at least one observation and all values must be finite.")

    # Preserve adjacent integer timestamps or counters above 2**53, including unsigned inputs.
    means = []
    centers = []
    for i, dtype in enumerate(selected.dtypes):
        if is_integer_dtype(dtype):
            integers = selected.iloc[:, i].to_numpy(dtype=object)
            mean = Fraction(int(sum(integers)), len(integers))
            origin = mean // 1
            samples[:, i] = integers - origin
            centers.append(mean - origin)
        else:
            mean = _sample_mean(samples[:, i])
            centers.append(mean)
        means.append(mean)
    return samples, means, centers


def _fit_conditional_means(
    samples: np.ndarray, centers: List[Fraction], exponents: np.ndarray, nodes: List[Any], parents: List[np.ndarray]
) -> List[np.ndarray]:
    # Scale each regime independently so a large observation in one cannot erase the
    # variation needed for a full-rank fit in the other.
    fit_exponents = np.frexp(np.abs(samples).max(axis=0))[1]
    unit_shifts = exponents - fit_exponents
    scaled = [x / (Fraction(2) ** int(e)) for x, e in zip(centers, fit_exponents)]
    rounded = np.array([float(x) for x in scaled])
    errors = np.array([float(x - Fraction(y)) for x, y in zip(scaled, rounded)])
    # Only the least-squares fit needs normalized observations. Entries below its precision
    # can round to zero here without losing their contribution to the marginal means.
    with np.errstate(under="ignore"):
        centered = (np.ldexp(samples, -fit_exponents) - rounded) - errors
    slopes = []
    for i, p in enumerate(parents):
        if not p.size:
            slopes.append(np.empty(0))
            continue
        design = centered[:, p]
        # Scale the design so the numerical rank does not depend on the parents' units.
        scale = np.max(np.abs(design), axis=0)
        scale[scale == 0] = 1
        with np.errstate(under="ignore"):
            normalized = design / scale
        coefficients, _, rank, _ = np.linalg.lstsq(normalized, centered[:, i], rcond=None)
        if len(samples) <= len(p) or rank != len(p):
            raise ValueError(
                f"The regression for node {nodes[i]!r} requires a full-rank design including an intercept."
            )
        # A slope has units of the response divided by the parent's units.
        slopes.append(np.ldexp(coefficients / scale, unit_shifts[p] - unit_shifts[i]))
    return slopes
