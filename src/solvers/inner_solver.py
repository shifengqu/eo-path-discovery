from __future__ import annotations

import time
from collections.abc import Iterable

import numpy as np
from scipy.optimize import least_squares

from src.core import EquationSystem, SolutionPath


def _clip_to_bounds(values: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    clipped = np.array(values, dtype=float)
    finite_lower = np.isfinite(lower)
    finite_upper = np.isfinite(upper)
    clipped[finite_lower] = np.maximum(clipped[finite_lower], lower[finite_lower] + 1e-12)
    clipped[finite_upper] = np.minimum(clipped[finite_upper], upper[finite_upper] - 1e-12)
    return clipped


def _flash_seed_values(system: EquationSystem, outer_values: dict[str, float]) -> dict[str, float]:
    if "z" not in system.parameters or "K" not in system.parameters:
        return {}
    z = np.array(system.parameters["z"], dtype=float)
    K = np.array(system.parameters["K"], dtype=float)
    F = float(system.parameters.get("F", 1.0))
    variable_map = system.metadata.get("variable_name_map", {})
    variable_names = set(system.get_variable_names())

    def mapped(name: str) -> str:
        return variable_map.get(name, name)

    t_name = mapped("T")
    if t_name in outer_values and "k_ref" in system.parameters and "k_slopes" in system.parameters:
        k_ref = np.array(system.parameters["k_ref"], dtype=float)
        slopes = np.array(system.parameters["k_slopes"], dtype=float)
        reference_temperature = float(system.parameters.get("reference_temperature", outer_values[t_name]))
        K = k_ref * np.exp(slopes * (float(outer_values[t_name]) - reference_temperature))

    beta: float | None = None
    for name, value in outer_values.items():
        if name == mapped("beta") or system.variable(name).kind == "derived_phase_fraction":
            beta = float(value)
            break
    if beta is None and mapped("V") in outer_values:
        beta = float(outer_values[mapped("V")]) / F
    if beta is None and mapped("L") in outer_values:
        beta = 1.0 - float(outer_values[mapped("L")]) / F
    if beta is None:
        return {}
    beta = float(np.clip(beta, 1e-10, 1.0 - 1e-10))
    denom = 1.0 + beta * (K - 1.0)
    if np.any(denom <= 0.0):
        return {}
    x = z / denom
    y = K * x
    seeds: dict[str, float] = {}
    if mapped("beta") in variable_names:
        seeds[mapped("beta")] = beta
    if mapped("V") in variable_names:
        seeds[mapped("V")] = beta * F
    if mapped("L") in variable_names:
        seeds[mapped("L")] = (1.0 - beta) * F
    if mapped("beta_VF") in variable_names:
        seeds[mapped("beta_VF")] = beta
    if mapped("beta_V_over_VplusL") in variable_names:
        seeds[mapped("beta_V_over_VplusL")] = beta
    for i, value in enumerate(x):
        name = mapped(f"x_{i}")
        if name in variable_names:
            seeds[name] = float(np.clip(value, 1e-12, 1.0 - 1e-12))
    for i, value in enumerate(y):
        name = mapped(f"y_{i}")
        if name in variable_names:
            seeds[name] = float(np.clip(value, 1e-12, 1.0 - 1e-12))
    return seeds


def solve_inner(
    system: EquationSystem,
    path: SolutionPath,
    outer_values: dict[str, float],
    initial_values: dict[str, float] | None = None,
    max_nfev: int = 200,
    equation_names: Iterable[str] | None = None,
    variable_names: Iterable[str] | None = None,
    relax_composition_upper: bool = False,
) -> dict:
    all_variables = system.get_variable_names()
    all_equations = system.get_equation_names()
    inner_variables = list(variable_names) if variable_names is not None else [v for v in all_variables if v not in set(path.T)]
    inner_equations = list(equation_names) if equation_names is not None else [e for e in all_equations if e not in set(path.R)]
    base_values = system.default_initial_values()
    base_values.update(_flash_seed_values(system, outer_values))
    if initial_values:
        base_values.update({k: float(v) for k, v in initial_values.items() if v is not None})
    base_values.update({k: float(v) for k, v in outer_values.items()})
    lower, upper = system.variable_bounds_vector(inner_variables)
    if relax_composition_upper:
        for index, variable_name in enumerate(inner_variables):
            if "composition" in system.variable(variable_name).kind:
                lower[index] = -np.inf
                upper[index] = np.inf
    x0 = system.values_to_vector(base_values, inner_variables)
    x0 = _clip_to_bounds(x0, lower, upper)

    start = time.perf_counter()
    residual_tol = float(path.execution.get("inner_residual_tol", 1e-7))

    def residual(vector: np.ndarray) -> np.ndarray:
        values = system.vector_to_values(vector, inner_variables, base_values=base_values)
        return system.evaluate_residual_vector(values, inner_equations)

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
            "values": dict(base_values),
            "residual_norm": float("inf"),
            "nfev": 0,
            "wall_time": time.perf_counter() - start,
            "failure_reason": f"inner_solver_failed: {exc}",
        }

    values = system.vector_to_values(result.x, inner_variables, base_values=base_values)
    residual_norm = float(np.linalg.norm(system.evaluate_residual_vector(values, inner_equations), ord=2))
    success = bool(result.success and residual_norm < residual_tol)
    return {
        "success": success,
        "values": values,
        "residual_norm": residual_norm,
        "nfev": int(result.nfev),
        "wall_time": time.perf_counter() - start,
        "failure_reason": "" if success else "inner_solver_failed",
    }
