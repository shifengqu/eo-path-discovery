from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from src.core import EquationSystem
from src.models.distillation_bp_synthetic import liquid_name, synthetic_k_values, temperature_name, vapor_name


def _params(system: EquationSystem):
    p = system.parameters
    return (
        int(p["N_stages"]),
        int(p["N_components"]),
        np.asarray(p["k_a"], dtype=float),
        np.asarray(p["k_b"], dtype=float),
        float(p["T_ref"]),
        np.asarray(p["L"], dtype=float),
        np.asarray(p["V"], dtype=float),
        np.asarray(p["F"], dtype=float),
        np.asarray(p["z"], dtype=float),
        np.asarray(p["W_liq"], dtype=float),
        np.asarray(p["W_vap"], dtype=float),
    )


def _index_x(component: int, stage: int, n_stages: int) -> int:
    return component * n_stages + stage


def _index_y(component: int, stage: int, n_components: int, n_stages: int) -> int:
    return n_components * n_stages + component * n_stages + stage


def solve_r1_bp_inner_linear(system: EquationSystem, T_profile: np.ndarray) -> dict[str, Any]:
    n_stages, n_components, k_a, k_b, T_ref, L, V, F, z, W_liq, W_vap = _params(system)
    n_vars = 2 * n_components * n_stages
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    K = np.column_stack([synthetic_k_values(T_profile[j], k_a, k_b, T_ref) for j in range(n_stages)])

    for i in range(n_components):
        for j in range(n_stages):
            row = np.zeros(n_vars, dtype=float)
            row[_index_y(i, j, n_components, n_stages)] = 1.0
            row[_index_x(i, j, n_stages)] = -K[i, j]
            rows.append(row)
            rhs.append(0.0)

    for i in range(n_components):
        for j in range(n_stages):
            row = np.zeros(n_vars, dtype=float)
            if j > 0:
                row[_index_x(i, j - 1, n_stages)] = L[j - 1]
            if j < n_stages - 1:
                row[_index_y(i, j + 1, n_components, n_stages)] = V[j + 1]
            row[_index_x(i, j, n_stages)] -= L[j] + W_liq[j]
            row[_index_y(i, j, n_components, n_stages)] -= V[j] + W_vap[j]
            rows.append(row)
            rhs.append(-float(F[j] * z[i, j]))

    A = np.vstack(rows)
    b = np.asarray(rhs, dtype=float)
    solution = np.linalg.solve(A, b)
    residual = A @ solution - b
    x = solution[: n_components * n_stages].reshape((n_components, n_stages))
    y = solution[n_components * n_stages :].reshape((n_components, n_stages))
    residual_norm = float(np.linalg.norm(residual, ord=2))
    return {
        "success": bool(residual_norm < 1e-8),
        "x": x,
        "y": y,
        "K": K,
        "residual_norm": residual_norm,
        "failure_reason": "" if residual_norm < 1e-8 else "r1_inner_linear_solve_failed",
    }


def r1_bp_outer_residual(system: EquationSystem, T_profile: np.ndarray) -> np.ndarray:
    try:
        inner = solve_r1_bp_inner_linear(system, np.asarray(T_profile, dtype=float))
    except np.linalg.LinAlgError:
        return np.full(int(system.parameters["N_stages"]), 1e6, dtype=float)
    if not inner["success"]:
        return np.full(int(system.parameters["N_stages"]), 1e6, dtype=float)
    return np.sum(inner["y"], axis=0) - 1.0


def _values_from_solution(system: EquationSystem, T: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    n_stages = int(system.parameters["N_stages"])
    n_components = int(system.parameters["N_components"])
    values: dict[str, float] = {}
    for j in range(n_stages):
        values[temperature_name(j)] = float(T[j])
    for i in range(n_components):
        for j in range(n_stages):
            values[liquid_name(i, j)] = float(x[i, j])
            values[vapor_name(i, j)] = float(y[i, j])
    return values


def solve_manual_r1_bp(system: EquationSystem, initial_T: np.ndarray | None = None, max_nfev: int = 200) -> dict[str, Any]:
    start = time.perf_counter()
    n_stages = int(system.parameters["N_stages"])
    T_min = float(system.parameters["T_min"])
    T_max = float(system.parameters["T_max"])
    if initial_T is None:
        initial_T = np.array([system.variable(temperature_name(j)).initial_value for j in range(n_stages)], dtype=float)
    x0 = np.clip(np.asarray(initial_T, dtype=float), T_min + 1e-8, T_max - 1e-8)
    result = least_squares(
        lambda vector: r1_bp_outer_residual(system, vector),
        x0,
        bounds=(np.full(n_stages, T_min), np.full(n_stages, T_max)),
        xtol=1e-10,
        ftol=1e-10,
        gtol=1e-10,
        max_nfev=max_nfev,
    )
    inner = solve_r1_bp_inner_linear(system, result.x)
    values = _values_from_solution(system, result.x, inner["x"], inner["y"])
    full_residual_norm = float(np.linalg.norm(system.evaluate_residual_vector(values), ord=2))
    success = bool(result.success and inner["success"] and full_residual_norm < 1e-7)
    return {
        "success": success,
        "T_bp": np.asarray(result.x, dtype=float),
        "x_bp": np.asarray(inner["x"], dtype=float),
        "y_bp": np.asarray(inner["y"], dtype=float),
        "K_bp": np.asarray(inner["K"], dtype=float),
        "values": values,
        "residual_norm": full_residual_norm,
        "outer_residual": r1_bp_outer_residual(system, result.x),
        "iterations": int(result.nfev),
        "wall_time": time.perf_counter() - start,
        "failure_reason": "" if success else "manual_r1_bp_failed",
    }
