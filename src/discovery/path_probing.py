from __future__ import annotations

import numpy as np

from src.core import EquationSystem, SolutionPath
from src.solvers.inner_solver import solve_inner


def probe_path(
    system: EquationSystem,
    path: SolutionPath,
    n_grid: int = 7,
    max_nfev: int = 40,
) -> dict:
    """Cheap numerical probe of a selected one-dimensional path.

    The joint MILP is a structural surrogate: candidates that are structurally
    tied (for example the two sides of a recycle equality, or vapor versus
    liquid normalization closures) can differ strongly in execution behavior.
    This probe evaluates the path at a fixed deterministic grid of coordination
    values and records (a) the fraction of grid points where the inner system is
    locally solvable and (b) whether the outer closure residual changes sign
    across the grid (a root bracket exists). Lower probe_score is better.

    One-dimensional paths use a fixed grid over the coordination range and test
    for an outer sign change. Multi-dimensional tear sets use a center point
    plus deterministic per-axis sweeps (2k+1 points) and test per-axis sign
    changes of the closure residual vector norm components. Structured profile
    paths (grouped T) are still returned unprobed with a neutral score.
    """
    if not path.T or len(path.T) != len(path.R):
        return {"probed": False, "probe_score": 0.0}
    if path.diagnostics.get("is_structured_profile"):
        # grouped profile coordination is executed with profile-aware seeding;
        # a per-axis probe is not meaningful there yet (future work)
        return {"probed": False, "probe_score": 0.0}
    ranges: dict[str, tuple[float, float]] = {}
    for name in path.T:
        variable = system.variable(name)
        lower, upper = variable.bounds
        scale = abs(float(variable.scale)) if variable.scale else 1.0
        lo = float(lower) if lower is not None and np.isfinite(lower) else -2.0 * scale
        hi = float(upper) if upper is not None and np.isfinite(upper) else 2.0 * scale
        if hi <= lo:
            hi = lo + max(1.0, abs(lo))
        margin = 1e-6 * (hi - lo)
        ranges[name] = (lo + margin, hi - margin)

    def _closure_at(outer_values: dict[str, float]) -> np.ndarray | None:
        inner = solve_inner(
            system,
            path,
            outer_values,
            initial_values=None,
            max_nfev=max_nfev,
            relax_composition_upper=True,
        )
        if not inner["success"]:
            return None
        residual = system.evaluate_residual_vector(inner["values"], path.R)
        return np.asarray(residual, dtype=float)

    if len(path.T) == 1:
        name = path.T[0]
        lo, hi = ranges[name]
        grid = np.linspace(lo, hi, n_grid)
        closure_values: list[float] = []
        inner_success = 0
        for value in grid:
            residual = _closure_at({name: float(value)})
            if residual is not None and np.all(np.isfinite(residual)):
                inner_success += 1
                closure_values.append(float(residual[0]))
            else:
                closure_values.append(np.nan)
        finite = [value for value in closure_values if np.isfinite(value)]
        signs = {np.sign(value) for value in finite if abs(value) > 1e-12}
        has_bracket = len(signs) >= 2 or any(abs(value) <= 1e-9 for value in finite)
        inner_fraction = inner_success / float(n_grid)
        probe_score = 2.0 * (1.0 - inner_fraction) + (0.0 if has_bracket else 1.5)
        return {
            "probed": True,
            "probe_score": float(probe_score),
            "probe_inner_success_fraction": float(inner_fraction),
            "probe_outer_sign_change": bool(has_bracket),
            "probe_grid_size": int(n_grid),
            "probe_inner_max_nfev": int(max_nfev),
        }

    # multi-dimensional tear set: center + per-axis low/high sweeps (2k+1 points)
    center = {name: 0.5 * (lo + hi) for name, (lo, hi) in ranges.items()}
    points: list[dict[str, float]] = [dict(center)]
    axis_points: dict[str, list[int]] = {}
    for name in path.T:
        lo, hi = ranges[name]
        low_point = dict(center)
        low_point[name] = lo + 0.2 * (hi - lo)
        high_point = dict(center)
        high_point[name] = hi - 0.2 * (hi - lo)
        axis_points[name] = [len(points), len(points) + 1]
        points.append(low_point)
        points.append(high_point)

    residual_vectors: list[np.ndarray | None] = []
    inner_success = 0
    for outer_values in points:
        residual = _closure_at(outer_values)
        if residual is not None and np.all(np.isfinite(residual)):
            inner_success += 1
            residual_vectors.append(residual)
        else:
            residual_vectors.append(None)

    axes_with_sign_change = 0
    axes_evaluated = 0
    for axis_index, name in enumerate(path.T):
        low_index, high_index = axis_points[name]
        pair = [residual_vectors[low_index], residual_vectors[high_index]]
        if pair[0] is None or pair[1] is None:
            continue
        axes_evaluated += 1
        component = min(axis_index, len(pair[0]) - 1)
        low_value, high_value = float(pair[0][component]), float(pair[1][component])
        if low_value * high_value < 0.0 or min(abs(low_value), abs(high_value)) <= 1e-9:
            axes_with_sign_change += 1
    axis_bracket_fraction = axes_with_sign_change / float(len(path.T))
    inner_fraction = inner_success / float(len(points))
    probe_score = 2.0 * (1.0 - inner_fraction) + 1.5 * (1.0 - axis_bracket_fraction)
    return {
        "probed": True,
        "probe_score": float(probe_score),
        "probe_inner_success_fraction": float(inner_fraction),
        "probe_outer_sign_change": bool(axis_bracket_fraction > 0.0 and inner_fraction > 0.0),
        "probe_axis_bracket_fraction": float(axis_bracket_fraction),
        "probe_axes_evaluated": int(axes_evaluated),
        "probe_grid_size": int(len(points)),
        "probe_inner_max_nfev": int(max_nfev),
    }


def probe_rerank_paths(
    system: EquationSystem,
    paths: list[SolutionPath],
    n_grid: int = 7,
    max_nfev: int = 40,
) -> list[SolutionPath]:
    """Stable re-ranking of MILP-selected candidates by probe score.

    Structural objective order is preserved among candidates with equal probe
    scores, so probing only reorders candidates the structural surrogate could
    not separate or ranked against execution evidence. Probe metrics are
    attached to each path's diagnostics as post-selection records.
    """
    scored: list[tuple[float, int, SolutionPath]] = []
    for original_rank, path in enumerate(paths, start=1):
        metrics = probe_path(system, path, n_grid=n_grid, max_nfev=max_nfev)
        path.diagnostics.update(metrics)
        path.diagnostics["probe_original_rank"] = original_rank
        scored.append((float(metrics.get("probe_score", 0.0)), original_rank, path))
    scored.sort(key=lambda item: (item[0], item[1]))
    reranked = [path for _, _, path in scored]
    for probe_rank, path in enumerate(reranked, start=1):
        path.diagnostics["probe_rank"] = probe_rank
    return reranked


def full_jacobian(system: EquationSystem) -> "np.ndarray":
    """Dense finite-difference Jacobian at the deterministic reset point.

    One residual-vector evaluation per variable column; adapter-backed systems
    memoize same-point sweeps so each column costs one NLP evaluation.
    """
    base = system.default_initial_values()
    equation_names = system.get_equation_names()
    variable_names = system.get_variable_names()
    r0 = np.asarray(system.evaluate_residual_vector(base, equation_names), dtype=float)
    jacobian = np.zeros((len(equation_names), len(variable_names)))
    for column, name in enumerate(variable_names):
        variable = system.variable(name)
        value = float(base[name])
        step = max(1e-7, abs(value) * 1e-6, abs(float(variable.scale or 1.0)) * 1e-6)
        lo, hi = variable.bounds
        if hi is not None and value + step > float(hi) and (lo is None or value - step >= float(lo)):
            step = -step
        probe = dict(base)
        probe[name] = value + step
        r1 = np.asarray(system.evaluate_residual_vector(probe, equation_names), dtype=float)
        jacobian[:, column] = (r1 - r0) / step
    return jacobian


def _equilibrate(matrix: "np.ndarray") -> "np.ndarray":
    scaled = matrix.copy()
    row_scale = np.max(np.abs(scaled), axis=1, keepdims=True)
    row_scale[row_scale == 0.0] = 1.0
    scaled /= row_scale
    col_scale = np.max(np.abs(scaled), axis=0, keepdims=True)
    col_scale[col_scale == 0.0] = 1.0
    scaled /= col_scale
    return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)


def jacobian_certificate(
    system: EquationSystem,
    path,
    jacobian: "np.ndarray | None" = None,
) -> dict:
    """IFT certificate at the reset point (paper: S = R_T - R_Y G_Y^+ G_T).

    well_conditioned: equilibrated inner Jacobian G_Y has full rank and the
    Schur complement S has rank |T|. well_posed_ls: the same ranks hold under
    the least-squares pseudo-inverse semantics of the inner executor.
    """
    if jacobian is None:
        jacobian = full_jacobian(system)
    equation_index = {name: i for i, name in enumerate(system.get_equation_names())}
    variable_index = {name: i for i, name in enumerate(system.get_variable_names())}
    scaled = _equilibrate(jacobian)
    tear_columns = [variable_index[name] for name in path.T]
    closure_rows = [equation_index[name] for name in path.R]
    inner_columns = [i for name, i in variable_index.items() if name not in set(path.T)]
    inner_rows = [i for name, i in equation_index.items() if name not in set(path.R)]
    G_Y = scaled[np.ix_(inner_rows, inner_columns)]
    G_T = scaled[np.ix_(inner_rows, tear_columns)]
    R_Y = scaled[np.ix_(closure_rows, inner_columns)]
    R_T = scaled[np.ix_(closure_rows, tear_columns)]
    # rank at the explicit 1e-8 singular-value threshold used by the
    # well-posedness certificate (path_sensitivity.schur_outer_sensitivity)
    inner_singular_values = np.linalg.svd(G_Y, compute_uv=False) if G_Y.size else np.array([])
    inner_rank = int(np.sum(inner_singular_values > 1e-8))
    inner_full = inner_rank == G_Y.shape[0]
    X, *_ = np.linalg.lstsq(G_Y, G_T, rcond=None)
    schur = R_T - R_Y @ X
    schur_rank = int(np.linalg.matrix_rank(schur))
    return {
        "cert_inner_rank": inner_rank,
        "cert_inner_size": int(G_Y.shape[0]),
        "cert_inner_full_rank": bool(inner_full),
        "cert_schur_rank": schur_rank,
        "cert_outer_dim": len(path.T),
        "cert_well_conditioned": bool(inner_full and schur_rank == len(path.T)),
        "cert_well_posed_ls": bool(schur_rank == len(path.T)),
    }
