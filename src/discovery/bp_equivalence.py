from __future__ import annotations

from typing import Any

import numpy as np

from src.core import EquationSystem, SolutionPath
from src.discovery.profile_candidate_generation import is_structured_profile
from src.models.distillation_bp_synthetic import liquid_name, temperature_name, vapor_name
from src.solvers.outer_solver import solve_path


def is_temperature_profile_path(system: EquationSystem, path: SolutionPath) -> bool:
    return bool(path.T) and is_structured_profile(path.T, system, "variable") and all(system.variable(name).kind == "temperature" for name in path.T)


def is_bubble_closure_profile(system: EquationSystem, path: SolutionPath) -> bool:
    return bool(path.R) and is_structured_profile(path.R, system, "equation") and all(
        system.equation(name).kind == "normalization_vap" or bool(system.equation(name).metadata.get("bubble_point_like"))
        for name in path.R
    )


def values_to_profiles(system: EquationSystem, values: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_stages = int(system.parameters["N_stages"])
    n_components = int(system.parameters["N_components"])
    T = np.array([values[temperature_name(j)] for j in range(n_stages)], dtype=float)
    x = np.zeros((n_components, n_stages), dtype=float)
    y = np.zeros((n_components, n_stages), dtype=float)
    for i in range(n_components):
        for j in range(n_stages):
            x[i, j] = float(values[liquid_name(i, j)])
            y[i, j] = float(values[vapor_name(i, j)])
    return T, x, y


def check_bp_equivalence(
    system: EquationSystem,
    path: SolutionPath,
    oracle_solution: dict[str, Any] | None = None,
    tol_T: float = 1e-5,
    tol_residual: float = 1e-6,
    solve: bool = True,
) -> dict[str, Any]:
    has_temperature_profile = is_temperature_profile_path(system, path)
    has_bubble_closure = is_bubble_closure_profile(system, path)
    if not has_temperature_profile or not has_bubble_closure:
        return {
            "bp_equivalent": False,
            "T_error_vs_oracle": None,
            "x_error_vs_oracle": None,
            "y_error_vs_oracle": None,
            "residual_norm": None,
            "failure_reason": "not_temperature_bubble_profile_path",
        }
    if not solve:
        return {
            "bp_equivalent": False,
            "T_error_vs_oracle": None,
            "x_error_vs_oracle": None,
            "y_error_vs_oracle": None,
            "residual_norm": None,
            "failure_reason": "not_solved",
        }
    path_result = solve_path(system, path, max_nfev=250)
    if not path_result["success"]:
        return {
            "bp_equivalent": False,
            "T_error_vs_oracle": None,
            "x_error_vs_oracle": None,
            "y_error_vs_oracle": None,
            "residual_norm": path_result.get("final_residual_norm"),
            "failure_reason": path_result["failure_reason"] or "path_solver_failed",
            "path_result": path_result,
        }
    T_path, x_path, y_path = values_to_profiles(system, path_result["values"])
    residual_norm = float(np.linalg.norm(system.evaluate_residual_vector(path_result["values"]), ord=2))
    if oracle_solution is None:
        equivalent = residual_norm < tol_residual
        return {
            "bp_equivalent": equivalent,
            "T_path": T_path,
            "x_path": x_path,
            "y_path": y_path,
            "T_error_vs_oracle": None,
            "x_error_vs_oracle": None,
            "y_error_vs_oracle": None,
            "residual_norm": residual_norm,
            "failure_reason": "" if equivalent else "residual_mismatch",
            "path_result": path_result,
        }
    T_error = float(np.max(np.abs(T_path - np.asarray(oracle_solution["T_bp"], dtype=float))))
    x_error = float(np.max(np.abs(x_path - np.asarray(oracle_solution["x_bp"], dtype=float))))
    y_error = float(np.max(np.abs(y_path - np.asarray(oracle_solution["y_bp"], dtype=float))))
    equivalent = bool(T_error < tol_T and residual_norm < tol_residual)
    return {
        "bp_equivalent": equivalent,
        "T_path": T_path,
        "x_path": x_path,
        "y_path": y_path,
        "T_error_vs_oracle": T_error,
        "x_error_vs_oracle": x_error,
        "y_error_vs_oracle": y_error,
        "residual_norm": residual_norm,
        "failure_reason": "" if equivalent else "temperature_or_residual_mismatch",
        "path_result": path_result,
    }
