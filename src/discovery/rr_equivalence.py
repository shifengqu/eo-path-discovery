from __future__ import annotations

import numpy as np

from src.core import EquationSystem, SolutionPath
from src.solvers.manual_rr import solve_rachford_rice
from src.solvers.outer_solver import solve_path


def is_phase_split_variable(system: EquationSystem, variable_name: str) -> bool:
    variable = system.variable(variable_name)
    return variable.kind in {"phase_fraction", "derived_phase_fraction"} or bool(variable.metadata.get("maps_to_beta"))


def is_normalization_residual(system: EquationSystem, equation_name: str) -> bool:
    return system.equation(equation_name).kind in {"normalization_liq", "normalization_vap"}


def _beta_from_values(system: EquationSystem, values: dict[str, float], path: SolutionPath) -> float | None:
    for name in path.T:
        if name == "beta" or is_phase_split_variable(system, name):
            return float(values.get(name, np.nan))
    if "beta" in values:
        return float(values["beta"])
    if "V" in values:
        F = float(system.parameters.get("F", 1.0))
        return float(values["V"] / F)
    return None


def _physical_residual_norm(system: EquationSystem, values: dict[str, float]) -> float:
    z = np.array(system.parameters["z"], dtype=float)
    K = np.array(system.parameters["K"], dtype=float)
    residuals: list[float] = []
    if "beta" in values:
        beta = float(values["beta"])
        x = np.array([values[f"x_{i}"] for i in range(len(z))], dtype=float)
        y = np.array([values[f"y_{i}"] for i in range(len(z))], dtype=float)
        residuals.extend(z - (1.0 - beta) * x - beta * y)
        residuals.extend(y - K * x)
        residuals.append(float(np.sum(x) - 1.0))
        residuals.append(float(np.sum(y) - 1.0))
    elif "V" in values and "L" in values:
        F = float(system.parameters.get("F", 1.0))
        x = np.array([values[f"x_{i}"] for i in range(len(z))], dtype=float)
        y = np.array([values[f"y_{i}"] for i in range(len(z))], dtype=float)
        residuals.append(F - values["V"] - values["L"])
        residuals.extend(F * z - values["L"] * x - values["V"] * y)
        residuals.extend(y - K * x)
        residuals.append(float(np.sum(x) - 1.0))
        residuals.append(float(np.sum(y) - 1.0))
    else:
        residuals.extend(system.evaluate_residual_vector(values))
    return float(np.linalg.norm(np.array(residuals, dtype=float), ord=2))


def check_rr_equivalence(
    system: EquationSystem,
    path: SolutionPath,
    rr_solution: dict | None = None,
    tol: float = 1e-6,
    solve: bool = True,
) -> dict:
    has_phase_split = any(is_phase_split_variable(system, name) for name in path.T)
    has_norm_closure = any(is_normalization_residual(system, name) for name in path.R)
    if not has_phase_split or not has_norm_closure:
        return {
            "rr_equivalent": False,
            "beta_path": None,
            "abs_error": None,
            "failure_reason": "not_phase_split_normalization_path",
        }
    if rr_solution is None:
        rr_solution = solve_rachford_rice(system.parameters["z"], system.parameters["K"])
    if not rr_solution["success"]:
        return {
            "rr_equivalent": False,
            "beta_path": None,
            "abs_error": None,
            "failure_reason": rr_solution["failure_reason"],
        }
    if not solve:
        return {
            "rr_equivalent": False,
            "beta_path": None,
            "abs_error": None,
            "failure_reason": "not_solved",
        }
    path_result = solve_path(system, path)
    if not path_result["success"]:
        return {
            "rr_equivalent": False,
            "beta_path": None,
            "abs_error": None,
            "failure_reason": path_result["failure_reason"] or "outer_solver_failed",
        }
    beta_path = _beta_from_values(system, path_result["values"], path)
    if beta_path is None or not np.isfinite(beta_path):
        return {
            "rr_equivalent": False,
            "beta_path": None,
            "abs_error": None,
            "failure_reason": "beta_path_not_available",
        }
    abs_error = abs(float(beta_path) - float(rr_solution["beta"]))
    physical_norm = _physical_residual_norm(system, path_result["values"])
    equivalent = bool(abs_error < tol and physical_norm < 1e-6)
    return {
        "rr_equivalent": equivalent,
        "beta_path": float(beta_path),
        "abs_error": float(abs_error),
        "physical_residual_norm": physical_norm,
        "failure_reason": "" if equivalent else "root_or_physical_residual_mismatch",
        "path_result": path_result,
    }

