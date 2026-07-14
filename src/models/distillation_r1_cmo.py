from __future__ import annotations

from typing import Any

import numpy as np

from src.core import Equation, EquationSystem, Variable
from src.models.distillation_bp_synthetic import liquid_name, synthetic_k_values, temperature_name, vapor_name


def build_r1_cmo_distillation_column(case: dict[str, Any]) -> EquationSystem:
    n_stages = int(case["N_stages"])
    n_components = int(case["N_components"])
    T_min = float(case.get("T_min", 320.0))
    T_max = float(case.get("T_max", 430.0))
    T_ref = float(case.get("T_ref", 370.0))
    k_a = np.asarray(case["k_a"], dtype=float)
    k_b = np.asarray(case["k_b"], dtype=float)
    L = np.asarray(case["L"], dtype=float)
    V = np.asarray(case["V"], dtype=float)
    F = np.asarray(case["F"], dtype=float)
    z = np.asarray(case["z"], dtype=float)
    W_liq = np.asarray(case["W_liq"], dtype=float)
    W_vap = np.asarray(case["W_vap"], dtype=float)
    if z.shape != (n_components, n_stages):
        raise ValueError("z must have shape (N_components, N_stages).")

    variables: list[Variable] = []
    for j in range(n_stages):
        variables.append(
            Variable(
                temperature_name(j),
                "temperature",
                index=(j,),
                bounds=(T_min, T_max),
                scale=max(T_ref, 1.0),
                initial_value=float(case.get("T_initial", T_ref)),
                metadata={"family": "temperature_profile", "stage": j, "profile_role": "outer_coordinate"},
            )
        )
    for i in range(n_components):
        for j in range(n_stages):
            variables.append(
                Variable(
                    liquid_name(i, j),
                    "liquid_composition",
                    index=(i, j),
                    bounds=(0.0, 1.0),
                    scale=1.0 / n_components,
                    initial_value=1.0 / n_components,
                    metadata={"family": f"liquid_composition_component_{i}", "component": i, "stage": j, "profile_axis": "stage"},
                )
            )
    for i in range(n_components):
        for j in range(n_stages):
            variables.append(
                Variable(
                    vapor_name(i, j),
                    "vapor_composition",
                    index=(i, j),
                    bounds=(0.0, 1.0),
                    scale=1.0 / n_components,
                    initial_value=1.0 / n_components,
                    metadata={"family": f"vapor_composition_component_{i}", "component": i, "stage": j, "profile_axis": "stage"},
                )
            )

    equations: list[Equation] = []
    for i in range(n_components):
        for j in range(n_stages):
            t_name = temperature_name(j)
            x_name = liquid_name(i, j)
            y_name = vapor_name(i, j)

            def residual(vals, i=i, t_name=t_name, x_name=x_name, y_name=y_name):
                K = synthetic_k_values(vals[t_name], k_a, k_b, T_ref)
                return vals[y_name] - K[i] * vals[x_name]

            equations.append(
                Equation(
                    f"equilibrium_{i + 1}_{j + 1}",
                    "equilibrium",
                    [t_name, x_name, y_name],
                    residual,
                    metadata={"family": "equilibrium_profile", "component": i, "stage": j},
                )
            )

    for i in range(n_components):
        for j in range(n_stages):
            equation_variables = [liquid_name(i, j), vapor_name(i, j)]
            if j > 0:
                equation_variables.append(liquid_name(i, j - 1))
            if j < n_stages - 1:
                equation_variables.append(vapor_name(i, j + 1))

            def residual(vals, i=i, j=j):
                inflow_liq = L[j - 1] * vals[liquid_name(i, j - 1)] if j > 0 else 0.0
                inflow_vap = V[j + 1] * vals[vapor_name(i, j + 1)] if j < n_stages - 1 else 0.0
                feed = F[j] * z[i, j]
                out_liq = (L[j] + W_liq[j]) * vals[liquid_name(i, j)]
                out_vap = (V[j] + W_vap[j]) * vals[vapor_name(i, j)]
                return inflow_liq + inflow_vap + feed - out_liq - out_vap

            equations.append(
                Equation(
                    f"component_balance_{i + 1}_{j + 1}",
                    "component_balance",
                    equation_variables,
                    residual,
                    metadata={"family": f"component_balance_component_{i}", "component": i, "stage": j, "linear": True, "banded_stage_coupling": True},
                )
            )

    for j in range(n_stages):
        y_names = [vapor_name(i, j) for i in range(n_components)]
        equations.append(
            Equation(
                f"vapor_normalization_{j + 1}",
                "normalization_vap",
                y_names,
                lambda vals, y_names=y_names: sum(vals[name] for name in y_names) - 1.0,
                metadata={"family": "vapor_normalization_profile", "stage": j, "profile_role": "bubble_closure", "bubble_point_like": True},
            )
        )

    parameters = {
        **{key: value for key, value in case.items() if key not in {"case_id"}},
        "N_stages": n_stages,
        "N_components": n_components,
        "T_min": T_min,
        "T_max": T_max,
        "T_ref": T_ref,
        "k_a": k_a,
        "k_b": k_b,
        "L": L,
        "V": V,
        "F": F,
        "z": z,
        "W_liq": W_liq,
        "W_vap": W_vap,
    }
    metadata = {
        "model": "r1_cmo_distillation",
        "manufactured_solution": False,
        "N_stages": n_stages,
        "N_components": n_components,
        "temperature_variables": [temperature_name(j) for j in range(n_stages)],
        "vapor_normalization_equations": [f"vapor_normalization_{j + 1}" for j in range(n_stages)],
    }
    return EquationSystem(variables=variables, equations=equations, parameters=parameters, metadata=metadata)


def generate_r1_cmo_case(
    *,
    n_stages: int = 4,
    n_components: int = 3,
    case_id: str = "r1_cmo_000",
    temperature: float = 370.0,
) -> dict[str, Any]:
    base = np.linspace(1.6, 0.7, n_components)
    x = base / np.sum(base)
    y_raw = x * np.linspace(1.7, 0.6, n_components)
    y = y_raw / np.sum(y_raw)
    k_ref = y / x
    k_b = np.linspace(0.004, 0.008, n_components)
    k_a = np.log(k_ref)
    L_internal = 120.0
    V_internal = 110.0
    L = np.full(n_stages, L_internal, dtype=float)
    V = np.full(n_stages, V_internal, dtype=float)
    V[0] = 0.0
    L[-1] = 0.0
    F = np.zeros(n_stages, dtype=float)
    W_liq = np.zeros(n_stages, dtype=float)
    W_vap = np.zeros(n_stages, dtype=float)
    F[0] = L_internal
    F[-1] = V_internal
    W_vap[0] = V_internal
    W_liq[-1] = L_internal
    z = np.zeros((n_components, n_stages), dtype=float)
    z[:, 0] = x
    z[:, -1] = y
    for j in range(1, n_stages - 1):
        z[:, j] = x
    return {
        "case_id": case_id,
        "N_stages": n_stages,
        "N_components": n_components,
        "T_min": temperature - 60.0,
        "T_max": temperature + 60.0,
        "T_ref": temperature,
        "T_initial": temperature + 5.0,
        "k_a": k_a,
        "k_b": k_b,
        "L": L,
        "V": V,
        "F": F,
        "z": z,
        "W_liq": W_liq,
        "W_vap": W_vap,
        "T_true": np.full(n_stages, temperature, dtype=float),
        "x_true": np.tile(x.reshape(-1, 1), (1, n_stages)),
        "y_true": np.tile(y.reshape(-1, 1), (1, n_stages)),
    }


def _bubble_liquid_composition(K: np.ndarray, tail_pattern: np.ndarray) -> np.ndarray:
    n_components = len(K)
    if n_components < 2:
        raise ValueError("At least two components are required.")
    if n_components == 2:
        x0 = (1.0 - K[1]) / (K[0] - K[1])
        x = np.array([x0, 1.0 - x0], dtype=float)
        if np.any(x <= 0.0):
            raise ValueError("K-values do not admit a positive binary bubble composition.")
        return x / np.sum(x)

    tail = np.asarray(tail_pattern, dtype=float)
    if len(tail) != n_components - 2:
        raise ValueError("tail_pattern length must equal n_components - 2.")
    tail_total = min(0.34, max(0.12, float(np.sum(tail))))
    tail = tail / np.sum(tail) * tail_total
    remaining = 1.0 - tail_total
    tail_contribution = float(np.dot(K[2:], tail))
    x0 = (1.0 - tail_contribution - K[1] * remaining) / (K[0] - K[1])
    x1 = remaining - x0
    x = np.concatenate([[x0, x1], tail])
    if np.any(x <= 1e-8):
        tail_total = 0.08
        tail = tail / np.sum(tail) * tail_total
        remaining = 1.0 - tail_total
        tail_contribution = float(np.dot(K[2:], tail))
        x0 = (1.0 - tail_contribution - K[1] * remaining) / (K[0] - K[1])
        x1 = remaining - x0
        x = np.concatenate([[x0, x1], tail])
    if np.any(x <= 1e-8):
        raise ValueError("K-values do not admit a positive multicomponent bubble composition.")
    return x / np.sum(x)


def generate_r1_cmo_realistic_case(
    *,
    n_stages: int = 8,
    n_components: int = 3,
    case_id: str = "r1_cmo_realistic_000",
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate a less regular R1 CMO column case with explicit feeds/withdrawals.

    The case is still controlled because it is generated from a known reference
    solution, but external terms are represented as feed and withdrawal streams,
    not as generic manufactured stage source terms.
    """

    if n_stages < 4:
        raise ValueError("Enhanced R1 cases require at least four stages.")
    if n_components < 2:
        raise ValueError("At least two components are required.")
    rng = np.random.default_rng(seed)
    stage_axis = np.linspace(0.0, 1.0, n_stages)
    T_ref = float(365.0 + 8.0 * rng.random())
    T_true = T_ref + 28.0 * (stage_axis - 0.5) + 4.0 * np.sin(np.pi * stage_axis)
    k_ref = np.linspace(1.75, 0.45, n_components)
    if n_components >= 2:
        k_ref[0] = 1.85
        k_ref[1] = 0.72
    if n_components > 3:
        k_ref[2:] = np.linspace(0.62, 0.36, n_components - 2)
    k_b = np.linspace(0.0035, 0.0085, n_components)
    k_a = np.log(k_ref)

    x_true = np.zeros((n_components, n_stages), dtype=float)
    y_true = np.zeros((n_components, n_stages), dtype=float)
    for j, temperature in enumerate(T_true):
        K = synthetic_k_values(float(temperature), k_a, k_b, T_ref)
        tail_base = np.linspace(0.04, 0.10, max(n_components - 2, 1))
        if n_components > 2:
            tail_pattern = tail_base * (1.0 + 0.25 * np.sin((j + 1) * np.arange(1, n_components - 1)))
            x = _bubble_liquid_composition(K, tail_pattern)
        else:
            x = _bubble_liquid_composition(K, np.array([], dtype=float))
        y = K * x
        x_true[:, j] = x / np.sum(x)
        y_true[:, j] = y / np.sum(y)

    L = np.zeros(n_stages, dtype=float)
    V = np.zeros(n_stages, dtype=float)
    for j in range(n_stages - 1):
        L[j] = 92.0 + 8.0 * j + 4.0 * np.sin(0.7 * j)
    for j in range(1, n_stages):
        V[j] = 82.0 + 5.0 * (n_stages - j) + 3.0 * np.cos(0.5 * j)

    base_W_liq = np.zeros(n_stages, dtype=float)
    base_W_vap = np.zeros(n_stages, dtype=float)
    base_W_vap[0] = 30.0 + 2.0 * n_components
    base_W_liq[-1] = 42.0 + 3.0 * n_components
    if n_stages >= 6:
        base_W_liq[n_stages // 2] = 8.0
        base_W_vap[max(1, n_stages // 3)] = 6.0

    F = np.zeros(n_stages, dtype=float)
    z = np.zeros((n_components, n_stages), dtype=float)
    W_liq = np.array(base_W_liq, dtype=float)
    W_vap = np.array(base_W_vap, dtype=float)
    for j in range(n_stages):
        inflow = np.zeros(n_components, dtype=float)
        if j > 0:
            inflow += L[j - 1] * x_true[:, j - 1]
        if j < n_stages - 1:
            inflow += V[j + 1] * y_true[:, j + 1]
        out_internal = L[j] * x_true[:, j] + V[j] * y_true[:, j]
        feed_vector = out_internal + W_liq[j] * x_true[:, j] + W_vap[j] * y_true[:, j] - inflow
        while np.any(feed_vector < 1e-8):
            if j < n_stages / 2:
                phase = np.maximum(y_true[:, j], 1e-12)
                required = float(np.max((-feed_vector[feed_vector < 1e-8]) / phase[feed_vector < 1e-8]))
                W_vap[j] += 1.2 * required
            else:
                phase = np.maximum(x_true[:, j], 1e-12)
                required = float(np.max((-feed_vector[feed_vector < 1e-8]) / phase[feed_vector < 1e-8]))
                W_liq[j] += 1.2 * required
            feed_vector = out_internal + W_liq[j] * x_true[:, j] + W_vap[j] * y_true[:, j] - inflow
        F[j] = float(np.sum(feed_vector))
        z[:, j] = feed_vector / F[j]

    return {
        "case_id": case_id,
        "N_stages": n_stages,
        "N_components": n_components,
        "T_min": float(np.min(T_true) - 35.0),
        "T_max": float(np.max(T_true) + 35.0),
        "T_ref": T_ref,
        "T_initial": float(np.mean(T_true)),
        "k_a": k_a,
        "k_b": k_b,
        "L": L,
        "V": V,
        "F": F,
        "z": z,
        "W_liq": W_liq,
        "W_vap": W_vap,
        "T_true": T_true,
        "x_true": x_true,
        "y_true": y_true,
        "realism_features": {
            "nonflat_temperature_profile": True,
            "varying_LV_profiles": True,
            "multiple_feed_locations": int(np.sum(F > 1e-8)),
            "liquid_withdrawal_locations": int(np.sum(W_liq > 1e-8)),
            "vapor_withdrawal_locations": int(np.sum(W_vap > 1e-8)),
        },
    }


def r1_true_solution_values(case: dict[str, Any]) -> dict[str, float]:
    n_stages = int(case["N_stages"])
    n_components = int(case["N_components"])
    values: dict[str, float] = {}
    for j in range(n_stages):
        values[temperature_name(j)] = float(case["T_true"][j])
    for i in range(n_components):
        for j in range(n_stages):
            values[liquid_name(i, j)] = float(case["x_true"][i, j])
            values[vapor_name(i, j)] = float(case["y_true"][i, j])
    return values
