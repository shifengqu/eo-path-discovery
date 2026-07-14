from __future__ import annotations

import time

import numpy as np
from scipy.optimize import least_squares

from src.core import EquationSystem


def _count_violations(system: EquationSystem, values: dict[str, float]) -> tuple[int, int]:
    negative_compositions = 0
    bound_violations = 0
    for variable in system.variables:
        value = float(values[variable.name])
        if "composition" in variable.kind and value < -1e-8:
            negative_compositions += 1
        lo, hi = variable.bounds
        if lo is not None and value < float(lo) - 1e-8:
            bound_violations += 1
        if hi is not None and value > float(hi) + 1e-8:
            bound_violations += 1
    return negative_compositions, bound_violations


def solve_full_eo(
    system: EquationSystem,
    initial_values: dict[str, float] | None = None,
    max_nfev: int = 200,
) -> dict:
    variable_names = system.get_variable_names()
    base_values = system.default_initial_values()
    if initial_values:
        base_values.update({k: float(v) for k, v in initial_values.items() if v is not None})
    lower, upper = system.variable_bounds_vector(variable_names)
    x0 = system.values_to_vector(base_values, variable_names)
    finite_lower = np.isfinite(lower)
    finite_upper = np.isfinite(upper)
    x0[finite_lower] = np.maximum(x0[finite_lower], lower[finite_lower] + 1e-12)
    x0[finite_upper] = np.minimum(x0[finite_upper], upper[finite_upper] - 1e-12)
    start = time.perf_counter()

    def residual(vector: np.ndarray) -> np.ndarray:
        values = system.vector_to_values(vector, variable_names)
        return system.evaluate_residual_vector(values)

    try:
        result = least_squares(
            residual,
            x0,
            bounds=(lower, upper),
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-10,
            max_nfev=max_nfev,
        )
    except Exception as exc:
        return {
            "success": False,
            "iterations": 0,
            "nfev": 0,
            "wall_time": time.perf_counter() - start,
            "final_residual_norm": float("inf"),
            "final_values": dict(base_values),
            "negative_composition_count": 0,
            "bound_violation_count": 0,
            "failure_reason": f"full_eo_solver_failed: {exc}",
        }

    values = system.vector_to_values(result.x, variable_names)
    residual_norm = float(np.linalg.norm(system.evaluate_residual_vector(values), ord=2))
    negative_count, violation_count = _count_violations(system, values)
    residual_tol = float(system.metadata.get("full_eo_residual_tol", 1e-7))
    success = bool(result.success and residual_norm < residual_tol and negative_count == 0 and violation_count == 0)
    return {
        "success": success,
        "iterations": int(result.nfev),
        "nfev": int(result.nfev),
        "wall_time": time.perf_counter() - start,
        "final_residual_norm": residual_norm,
        "final_values": values,
        "negative_composition_count": negative_count,
        "bound_violation_count": violation_count,
        "failure_reason": "" if success else "full_eo_solver_failed",
    }
