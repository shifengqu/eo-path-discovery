from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment


def has_perfect_matching(
    equations: Iterable[str],
    variables: Iterable[str],
    edges: Iterable[tuple[str, str]],
) -> bool:
    return find_perfect_matching(equations, variables, edges) is not None


def find_perfect_matching(
    equations: Iterable[str],
    variables: Iterable[str],
    edges: Iterable[tuple[str, str]],
    weights: dict[tuple[str, str], float] | None = None,
) -> dict[str, str] | None:
    eq_list = list(equations)
    var_list = list(variables)
    if len(eq_list) != len(var_list):
        return None
    edge_set = set(edges)
    if len(eq_list) == 0:
        return {}
    large = 1e9
    costs = np.full((len(eq_list), len(var_list)), large, dtype=float)
    for i, equation in enumerate(eq_list):
        for j, variable in enumerate(var_list):
            if (equation, variable) in edge_set:
                costs[i, j] = 1.0 if weights is None else float(weights.get((equation, variable), 1.0))
    rows, cols = linear_sum_assignment(costs)
    if len(rows) != len(eq_list):
        return None
    if np.any(costs[rows, cols] >= large * 0.5):
        return None
    return {eq_list[int(row)]: var_list[int(col)] for row, col in zip(rows, cols)}

