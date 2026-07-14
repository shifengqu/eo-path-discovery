from __future__ import annotations

from collections import Counter
from typing import Any

from src.core import EquationSystem, SolutionPath
from src.discovery.role_inference import (
    NORMALIZATION_CLOSURE,
    PROFILE_COORDINATE_CANDIDATE,
    PROFILE_RESIDUAL,
    PROPERTY_STATE_DRIVER,
    RoleInferenceResult,
    infer_roles,
)


def _inner_equations(system: EquationSystem, path: SolutionPath) -> list[str]:
    removed = set(path.R)
    return [name for name in system.get_equation_names() if name not in removed]


def _inner_variables(system: EquationSystem, path: SolutionPath) -> list[str]:
    removed = set(path.T)
    return [name for name in system.get_variable_names() if name not in removed]


def _inner_incidence_is_banded(system: EquationSystem, path: SolutionPath) -> bool:
    """Structural banded test on the inner subsystem, independent of declaration order.

    A reverse Cuthill-McKee permutation of the bipartite incidence graph exposes
    stagewise banded structure if it exists; bandedness is then measured on the
    permuted incidence pattern. Pure graph structure; no kinds or metadata tags.
    """
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    equation_names = _inner_equations(system, path)
    variable_names = _inner_variables(system, path)
    n_eq, n_var = len(equation_names), len(variable_names)
    if n_eq < 3 or n_var < 3:
        return False
    variable_index = {name: i for i, name in enumerate(variable_names)}
    entries: list[tuple[int, int]] = []
    for row, equation_name in enumerate(equation_names):
        for variable_name in system.equation(equation_name).variables:
            column = variable_index.get(variable_name)
            if column is not None:
                entries.append((row, column))
    if not entries:
        return False
    density = len(entries) / float(n_eq * n_var)
    if density > 0.65:
        return False

    # symmetrized bipartite adjacency: nodes 0..n_eq-1 equations, n_eq.. variables
    size = n_eq + n_var
    rows = [row for row, _ in entries] + [n_eq + col for _, col in entries]
    cols = [n_eq + col for _, col in entries] + [row for row, _ in entries]
    adjacency = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(size, size)).tocsr()
    permutation = reverse_cuthill_mckee(adjacency, symmetric_mode=True)
    order = {int(node): position for position, node in enumerate(permutation)}
    equation_positions = sorted(range(n_eq), key=lambda row: order[row])
    variable_positions = sorted(range(n_var), key=lambda col: order[n_eq + col])
    equation_rank = {row: rank for rank, row in enumerate(equation_positions)}
    variable_rank = {col: rank for rank, col in enumerate(variable_positions)}

    row_scale = max(n_eq - 1, 1)
    col_scale = max(n_var - 1, 1)
    band_width = 0.30
    distances = [
        abs((equation_rank[row] / row_scale) - (variable_rank[col] / col_scale))
        for row, col in entries
    ]
    banded_ratio = sum(distance <= band_width for distance in distances) / len(distances)
    has_neighbor_coupling = any(0.02 < distance <= band_width for distance in distances)
    return banded_ratio >= 0.78 and has_neighbor_coupling


def classify_internal_blocks(
    system: EquationSystem,
    path: SolutionPath,
    block_metrics: dict[str, Any],
    roles: RoleInferenceResult | None = None,
) -> dict[str, Any]:
    inferred = roles or infer_roles(system)
    inner_equations = _inner_equations(system, path)
    max_block = int(block_metrics.get("max_inner_block_size", path.max_inner_block_size()))
    block_sizes = list(block_metrics.get("block_sizes", []))

    profile_residual_count = sum(
        1 for name in inner_equations if inferred.has_equation_role(name, PROFILE_RESIDUAL)
    )
    has_stagewise_repetition = bool(inner_equations) and (
        profile_residual_count >= max(2, int(0.5 * len(inner_equations)))
    )
    has_banded_inner_incidence = _inner_incidence_is_banded(system, path)
    has_state_profile_coordinates = bool(path.T) and all(
        inferred.has_variable_role(name, PROPERTY_STATE_DRIVER)
        or inferred.has_variable_role(name, PROFILE_COORDINATE_CANDIDATE)
        for name in path.T
    )
    has_normalization_closure_profile = bool(path.R) and all(
        inferred.has_equation_role(name, NORMALIZATION_CLOSURE) for name in path.R
    )

    if not bool(path.diagnostics.get("matching_success", False)):
        inner_block_class = "failed_or_unmatched_block"
    elif has_state_profile_coordinates and has_normalization_closure_profile and has_banded_inner_incidence:
        inner_block_class = "structured_banded_linear_block"
    elif (has_stagewise_repetition or has_banded_inner_incidence) and max_block <= 8:
        inner_block_class = "stagewise_repeated_block"
    elif max_block <= 1:
        inner_block_class = "singleton_explicit"
    elif max_block <= 5:
        inner_block_class = "small_local_block"
    else:
        inner_block_class = "dense_nonlinear_block"

    # post-selection explainability record only; kinds never feed selection
    kinds = Counter(system.equation(name).kind for name in inner_equations)

    return {
        "inner_block_class": inner_block_class,
        "num_structured_banded_blocks": 1 if inner_block_class == "structured_banded_linear_block" else 0,
        "num_stagewise_blocks": 1 if has_stagewise_repetition else 0,
        "num_singleton_blocks": sum(1 for size in block_sizes if size == 1),
        "num_small_local_blocks": sum(1 for size in block_sizes if 1 < size <= 5),
        "inner_equation_kind_counts": dict(kinds),
    }
