from __future__ import annotations

import numpy as np

from src.core import EquationSystem, SolutionPath
from src.discovery.numerical_probing import default_probe_values


def closure_residual_sensitivity(
    system: EquationSystem,
    path: SolutionPath,
    values: dict[str, float] | None = None,
) -> dict[str, object]:
    """Finite-difference sensitivity of selected closure residuals to selected T.

    This is a lightweight probing signal. It does not solve the inner system;
    it checks whether the closure residuals are locally responsive to the
    proposed coordination variables at a representative point.
    """

    probe_values = default_probe_values(system) if values is None else dict(values)
    if not path.T or not path.R:
        return {
            "sensitivity_matrix": [],
            "rank": 0,
            "min_singular_value": 0.0,
            "well_conditioned": False,
        }
    matrix = np.zeros((len(path.R), len(path.T)), dtype=float)
    for col, variable_name in enumerate(path.T):
        variable = system.variable(variable_name)
        base = float(probe_values[variable_name])
        step = max(1e-7, abs(base) * 1e-6, abs(variable.scale) * 1e-6)
        lo, hi = variable.bounds
        can_backward = lo is None or base - step >= float(lo) - 1e-12
        can_forward = hi is None or base + step <= float(hi) + 1e-12
        plus_values = dict(probe_values)
        minus_values = dict(probe_values)
        if can_forward and can_backward:
            plus_values[variable_name] = base + step
            minus_values[variable_name] = base - step
            for row, equation_name in enumerate(path.R):
                equation = system.equation(equation_name)
                matrix[row, col] = (equation.residual(plus_values) - equation.residual(minus_values)) / (2.0 * step)
        elif can_forward:
            plus_values[variable_name] = base + step
            for row, equation_name in enumerate(path.R):
                equation = system.equation(equation_name)
                matrix[row, col] = (equation.residual(plus_values) - equation.residual(probe_values)) / step
        elif can_backward:
            minus_values[variable_name] = base - step
            for row, equation_name in enumerate(path.R):
                equation = system.equation(equation_name)
                matrix[row, col] = (equation.residual(probe_values) - equation.residual(minus_values)) / step

    singular_values = np.linalg.svd(matrix, compute_uv=False) if matrix.size else np.array([], dtype=float)
    rank = int(np.linalg.matrix_rank(matrix, tol=1e-9)) if matrix.size else 0
    min_sv = float(np.min(singular_values)) if singular_values.size else 0.0
    return {
        "sensitivity_matrix": matrix.tolist(),
        "rank": rank,
        "min_singular_value": min_sv,
        "well_conditioned": bool(rank == min(matrix.shape) and min_sv > 1e-8),
    }


def block_jacobian(
    system: EquationSystem,
    values: dict[str, float] | None = None,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Finite-difference Jacobian of all residuals w.r.t. all variables.

    Computed once per block at the reset probe point and reused across candidate
    paths when forming implicit-function-theorem sensitivities.
    """
    probe_values = default_probe_values(system) if values is None else dict(values)
    equation_names = system.get_equation_names()
    variable_names = system.get_variable_names()
    base = system.evaluate_residual_vector(probe_values, equation_names)
    jacobian = np.zeros((len(equation_names), len(variable_names)), dtype=float)
    for col, variable_name in enumerate(variable_names):
        variable = system.variable(variable_name)
        center = float(probe_values[variable_name])
        step = max(1e-7, abs(center) * 1e-6, abs(variable.scale) * 1e-6)
        lo, hi = variable.bounds
        can_backward = lo is None or center - step >= float(lo) - 1e-12
        can_forward = hi is None or center + step <= float(hi) + 1e-12
        plus_values = dict(probe_values)
        minus_values = dict(probe_values)
        if can_forward and can_backward:
            plus_values[variable_name] = center + step
            minus_values[variable_name] = center - step
            jacobian[:, col] = (
                system.evaluate_residual_vector(plus_values, equation_names)
                - system.evaluate_residual_vector(minus_values, equation_names)
            ) / (2.0 * step)
        elif can_forward:
            plus_values[variable_name] = center + step
            jacobian[:, col] = (system.evaluate_residual_vector(plus_values, equation_names) - base) / step
        elif can_backward:
            minus_values[variable_name] = center - step
            jacobian[:, col] = (base - system.evaluate_residual_vector(minus_values, equation_names)) / step
    return jacobian, equation_names, variable_names


def schur_outer_sensitivity(
    system: EquationSystem,
    path: SolutionPath,
    values: dict[str, float] | None = None,
    jacobian: tuple[np.ndarray, list[str], list[str]] | None = None,
    singular_threshold: float = 1e-8,
) -> dict[str, object]:
    """Implicit-function-theorem outer sensitivity S = R_T - R_Y G_Y^{-1} G_T.

    This is the probing certificate for a candidate path: with the inner system
    linearized at the probe point, S approximates dr/dT of the reduced outer
    residual. A well-posed path needs a nonsingular inner Jacobian G_Y and an S
    with full rank |T|.
    """
    if jacobian is None:
        jacobian = block_jacobian(system, values)
    matrix, equation_names, variable_names = jacobian
    # two-sided max-abs equilibration: conditioning certificates are meaningless
    # on raw industrial-scale Jacobians (entry spreads of 1e10+); this mirrors
    # applying model scaling before judging well-posedness
    matrix = np.asarray(matrix, dtype=float).copy()
    row_scale = np.maximum(np.max(np.abs(matrix), axis=1), 1e-30)
    matrix = matrix / row_scale[:, None]
    col_scale = np.maximum(np.max(np.abs(matrix), axis=0), 1e-30)
    matrix = matrix / col_scale[None, :]
    equation_index = {name: i for i, name in enumerate(equation_names)}
    variable_index = {name: i for i, name in enumerate(variable_names)}
    tear_set = set(path.T)
    closure_set = set(path.R)
    inner_equations = [name for name in equation_names if name not in closure_set]
    inner_variables = [name for name in variable_names if name not in tear_set]
    if not path.T or not path.R or len(inner_equations) != len(inner_variables):
        return {"schur_matrix": [], "rank": 0, "min_singular_value": 0.0, "gy_min_singular_value": 0.0, "well_conditioned": False}

    rows_inner = [equation_index[name] for name in inner_equations]
    rows_closure = [equation_index[name] for name in path.R]
    cols_inner = [variable_index[name] for name in inner_variables]
    cols_tear = [variable_index[name] for name in path.T]
    G_Y = matrix[np.ix_(rows_inner, cols_inner)]
    G_T = matrix[np.ix_(rows_inner, cols_tear)]
    R_Y = matrix[np.ix_(rows_closure, cols_inner)]
    R_T = matrix[np.ix_(rows_closure, cols_tear)]

    if not np.all(np.isfinite(G_Y)) or not np.all(np.isfinite(G_T)):
        return {"schur_matrix": [], "rank": 0, "min_singular_value": 0.0, "gy_min_singular_value": 0.0, "well_conditioned": False}
    gy_singulars = np.linalg.svd(G_Y, compute_uv=False) if G_Y.size else np.array([0.0])
    gy_max = float(gy_singulars[0]) if gy_singulars.size else 0.0
    gy_min = float(gy_singulars[-1]) if gy_singulars.size else 0.0
    gy_rank = int(np.sum(gy_singulars > singular_threshold * max(1.0, gy_max)))
    gy_rank_deficiency = int(G_Y.shape[0] - gy_rank) if G_Y.size else 0
    gy_nonsingular = gy_rank_deficiency == 0

    if gy_nonsingular:
        X = np.linalg.solve(G_Y, G_T)
    else:
        # inner execution uses bounded least squares, so the reduced outer map is
        # still defined through the pseudo-inverse; certify at that weaker level
        # and report the inner rank deficiency explicitly
        X = np.linalg.lstsq(G_Y, G_T, rcond=None)[0]
    S = R_T - R_Y @ X
    singulars = np.linalg.svd(S, compute_uv=False) if S.size else np.array([0.0])
    min_singular = float(singulars[-1]) if singulars.size else 0.0
    rank = int(np.sum(singulars > singular_threshold * max(1.0, float(singulars[0]) if singulars.size else 1.0)))
    full_outer_rank = rank == len(path.T)
    return {
        "schur_matrix": S.tolist(),
        "rank": rank,
        "min_singular_value": min_singular,
        "gy_min_singular_value": gy_min,
        "gy_rank_deficiency": gy_rank_deficiency,
        "well_conditioned": bool(full_outer_rank and gy_nonsingular),
        "well_posed_least_squares": bool(full_outer_rank),
    }
