"""Shapley attribution of a target mean change in an affine causal DAG."""

from itertools import chain, repeat
from math import fsum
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

    old, old_origins, old_known_means = _numeric_samples(old_data, nodes)
    new, new_origins, new_known_means = _numeric_samples(new_data, nodes)
    # Difference integer origins before converting them to floating point.
    origins = [new_origin - old_origin for old_origin, new_origin in zip(old_origins, new_origins)]
    offsets = np.asarray(origins, dtype=float)
    tails = np.array([origin - int(offset) for origin, offset in zip(origins, offsets)], dtype=float)
    # Common power-of-two units preserve the model and avoid overflow when centering finite observations.
    magnitudes = np.maximum.reduce([np.abs(old).max(axis=0), np.abs(new).max(axis=0), np.abs(offsets)])
    exponents = np.frexp(magnitudes)[1]
    try:
        with np.errstate(all="raise"):
            old_means, old_errors, old_slopes = _fit_conditional_means(
                np.ldexp(old, -exponents), np.ldexp(old_known_means, -exponents), nodes, parents
            )
            new_means, new_errors, new_slopes = _fit_conditional_means(
                np.ldexp(new, -exponents), np.ldexp(new_known_means, -exponents), nodes, parents
            )
            terms = zip(
                np.ldexp(offsets, -exponents),
                np.ldexp(tails, -exponents),
                new_means,
                -old_means,
                new_errors,
                -old_errors,
            )
            mean_changes = np.array([fsum(column) for column in terms])
            values = _integrate_marginal_changes(mean_changes, old_slopes, new_slopes, parents, len(generations))
            values = np.ldexp(values, exponents[indices[target_node]])
    except (FloatingPointError, OverflowError) as error:
        raise ValueError(
            "The fit or its contributions cannot be represented within the floating-point range."
        ) from error
    return {node: float(values[i]) for i, node in enumerate(nodes)}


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


def _numeric_samples(data: pd.DataFrame, nodes: List[Any]) -> tuple[np.ndarray, List[int], np.ndarray]:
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
    origins = [0] * len(nodes)
    known_means = np.full(len(nodes), np.nan)
    for i, dtype in enumerate(selected.dtypes):
        if is_integer_dtype(dtype):
            integers = selected.iloc[:, i].to_numpy(dtype=object)
            origins[i], remainder = divmod(sum(integers), len(integers))
            samples[:, i] = integers - origins[i]
            known_means[i] = remainder / len(integers)
    return samples, origins, known_means


def _fit_conditional_means(
    samples: np.ndarray, known_means: np.ndarray, nodes: List[Any], parents: List[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    means = known_means.copy()
    errors = np.zeros(len(nodes))
    for i in np.flatnonzero(np.isnan(means)):
        column = samples[:, i]
        means[i] = fsum(column) / len(column)
        # Keep rounding residuals without subtracting a large reference from every small observation.
        errors[i] = fsum(chain(column, repeat(-means[i], len(column)))) / len(column)
    centered = (samples - means) - errors
    slopes = []
    for i, p in enumerate(parents):
        if not p.size:
            slopes.append(np.empty(0))
            continue
        design = centered[:, p]
        # Scale the design so the numerical rank does not depend on the parents' units.
        scale = np.max(np.abs(design), axis=0)
        scale[scale == 0] = 1
        coefficients, _, rank, _ = np.linalg.lstsq(design / scale, centered[:, i], rcond=None)
        if len(samples) <= len(p) or rank != len(p):
            raise ValueError(
                f"The regression for node {nodes[i]!r} requires a full-rank design including an intercept."
            )
        slopes.append(coefficients / scale)
    return means, errors, slopes
