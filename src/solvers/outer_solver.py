from __future__ import annotations

import time

import numpy as np
from scipy.optimize import brentq, least_squares

from src.core import EquationSystem, SolutionPath
from src.solvers.inner_solver import solve_inner


def _default_outer_guess(system: EquationSystem, path: SolutionPath) -> np.ndarray:
    defaults = system.default_initial_values()
    defaults.update({name: float(value) for name, value in path.execution.get("outer_initial_values", {}).items()})
    return np.array([defaults[name] for name in path.T], dtype=float)


def solve_path(
    system: EquationSystem,
    path: SolutionPath,
    initial_values: dict[str, float] | None = None,
    max_nfev: int = 200,
    enable_grid_search: bool = True,
    use_initial_outer_values: bool = False,
) -> dict:
    start = time.perf_counter()
    if len(path.T) != len(path.R):
        return {
            "success": False,
            "outer_values": {},
            "values": {},
            "outer_iterations": 0,
            "inner_solves": 0,
            "wall_time": 0.0,
            "final_residual_norm": float("inf"),
            "failure_reason": "outer_dimension_mismatch",
        }
    lower, upper = system.variable_bounds_vector(path.T)
    inner_solves = 0
    last_inner: dict | None = None
    inexact_inner_tol = float(path.execution.get("outer_residual_inexact_inner_tol", 1e-2))
    outer_residual_tol = float(path.execution.get("outer_residual_tol", 1e-7))

    def evaluate(outer_vector: np.ndarray) -> tuple[np.ndarray, dict]:
        nonlocal inner_solves, last_inner
        outer_values = {name: float(value) for name, value in zip(path.T, outer_vector)}
        inner = solve_inner(
            system,
            path,
            outer_values,
            initial_values=initial_values,
            max_nfev=max_nfev,
            relax_composition_upper=True,
        )
        inner_solves += 1
        last_inner = inner
        residual_norm = float(inner.get("residual_norm", float("inf")))
        if not inner["success"] and (not np.isfinite(residual_norm) or residual_norm > inexact_inner_tol):
            return np.full(len(path.R), np.nan), inner
        residual = system.evaluate_residual_vector(inner["values"], path.R)
        return residual, inner

    x0 = _default_outer_guess(system, path)
    if initial_values and use_initial_outer_values:
        for i, name in enumerate(path.T):
            if name in initial_values:
                x0[i] = float(initial_values[name])
    x0 = np.maximum(x0, np.where(np.isfinite(lower), lower + 1e-9, x0))
    x0 = np.minimum(x0, np.where(np.isfinite(upper), upper - 1e-9, x0))

    def residual_for_ls(vector: np.ndarray) -> np.ndarray:
        residual, _ = evaluate(vector)
        if not np.all(np.isfinite(residual)):
            return np.full_like(residual, 1e6, dtype=float)
        return residual

    def solve_with_least_squares() -> dict:
        try:
            result = least_squares(
                residual_for_ls,
                x0,
                bounds=(lower, upper),
                xtol=1e-10,
                ftol=1e-10,
                gtol=1e-10,
                max_nfev=max_nfev,
            )
            final_residual, inner = evaluate(result.x)
            final_norm = float(np.linalg.norm(final_residual, ord=2))
            success = bool(result.success and inner["success"] and final_norm < outer_residual_tol)
            return {
                "success": success,
                "outer_values": {name: float(value) for name, value in zip(path.T, result.x)},
                "values": inner["values"],
                "outer_iterations": int(result.nfev),
                "inner_solves": inner_solves,
                "wall_time": time.perf_counter() - start,
                "final_residual_norm": final_norm,
                "failure_reason": "" if success else "outer_solver_failed",
            }
        except Exception as exc:
            return {
                "success": False,
                "outer_values": {},
                "values": (last_inner or {}).get("values", {}),
                "outer_iterations": inner_solves,
                "inner_solves": inner_solves,
                "wall_time": time.perf_counter() - start,
                "final_residual_norm": float("inf"),
                "failure_reason": f"outer_solver_failed: {exc}",
            }

    if len(path.T) == 1:
        lo = lower[0] if np.isfinite(lower[0]) else -10.0
        hi = upper[0] if np.isfinite(upper[0]) else 10.0
        if np.isfinite(lo) and np.isfinite(hi):
            span = hi - lo
            lo_eval = lo + max(1e-9, 1e-8 * span)
            hi_eval = hi - max(1e-9, 1e-8 * span)
        else:
            lo_eval, hi_eval = lo, hi

        def scalar(value: float) -> float:
            residual, _ = evaluate(np.array([value], dtype=float))
            return float(residual[0])

        def finish_with_root(root: float) -> dict:
            final_residual, inner = evaluate(np.array([root], dtype=float))
            final_norm = float(np.linalg.norm(final_residual, ord=2))
            success = bool(inner["success"] and final_norm < outer_residual_tol)
            return {
                "success": success,
                "outer_values": {path.T[0]: root},
                "values": inner["values"],
                "outer_iterations": inner_solves,
                "inner_solves": inner_solves,
                "wall_time": time.perf_counter() - start,
                "final_residual_norm": final_norm,
                "failure_reason": "" if success else "outer_solver_failed",
            }

        try:
            f_lo = scalar(lo_eval)
            f_hi = scalar(hi_eval)
            if np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo * f_hi <= 0.0 and abs(f_lo - f_hi) > 1e-14:
                root = float(brentq(scalar, lo_eval, hi_eval, xtol=1e-10, rtol=1e-10, maxiter=100))
                return finish_with_root(root)
        except Exception:
            pass

        local_result = solve_with_least_squares()
        if local_result["success"]:
            return local_result

        if enable_grid_search:
            grid = np.linspace(lo_eval, hi_eval, 201)
            finite_points: list[tuple[float, float]] = []
            for point in grid:
                try:
                    value = scalar(float(point))
                except Exception:
                    continue
                if not np.isfinite(value):
                    continue
                if abs(value) < 1e-9:
                    return finish_with_root(float(point))
                finite_points.append((float(point), float(value)))
            for (left, f_left), (right, f_right) in zip(finite_points, finite_points[1:]):
                if f_left * f_right <= 0.0:
                    try:
                        root = float(brentq(scalar, left, right, xtol=1e-10, rtol=1e-10, maxiter=100))
                        return finish_with_root(root)
                    except Exception:
                        continue
            if finite_points:
                best_point, _ = min(finite_points, key=lambda point_value: abs(point_value[1]))
                radius = max((hi_eval - lo_eval) / 100.0, 1e-4)
                local_lo = max(lo_eval, best_point - radius)
                local_hi = min(hi_eval, best_point + radius)
                local_points: list[tuple[float, float]] = []
                for point in np.linspace(local_lo, local_hi, 201):
                    try:
                        value = scalar(float(point))
                    except Exception:
                        continue
                    if not np.isfinite(value):
                        continue
                    if abs(value) < 1e-9:
                        return finish_with_root(float(point))
                    local_points.append((float(point), float(value)))
                for (left, f_left), (right, f_right) in zip(local_points, local_points[1:]):
                    if f_left * f_right <= 0.0:
                        try:
                            root = float(brentq(scalar, left, right, xtol=1e-10, rtol=1e-10, maxiter=100))
                            return finish_with_root(root)
                        except Exception:
                            continue
        return local_result

    return solve_with_least_squares()
