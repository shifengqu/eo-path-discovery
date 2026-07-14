from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from src.core import Equation, EquationSystem, Variable


def temperature_name(stage: int) -> str:
    return f"T_{stage + 1}"


def liquid_name(component: int, stage: int) -> str:
    return f"x_{component + 1}_{stage + 1}"


def vapor_name(component: int, stage: int) -> str:
    return f"y_{component + 1}_{stage + 1}"


def synthetic_k_values(T: float | np.ndarray, a: Sequence[float], b: Sequence[float], T_ref: float) -> np.ndarray:
    return np.exp(np.asarray(a, dtype=float) + np.asarray(b, dtype=float) * (np.asarray(T, dtype=float) - float(T_ref)))


def bubble_residual(T: float, x: Sequence[float], a: Sequence[float], b: Sequence[float], T_ref: float) -> float:
    return float(np.dot(synthetic_k_values(T, a, b, T_ref), np.asarray(x, dtype=float)) - 1.0)


def _array_param(case: dict[str, Any], name: str) -> np.ndarray:
    return np.asarray(case[name], dtype=float)


def build_synthetic_distillation_column(case: dict[str, Any]) -> EquationSystem:
    """Build a square manufactured-solution MESH-like distillation system.

    The model uses variables T_j, x_i_j, and y_i_j. L/V flows and source terms are
    fixed parameters. The final component balance is replaced by liquid and vapor
    normalization equations, mirroring the flash formulation used in the MVP.
    """

    n_stages = int(case["N_stages"])
    n_components = int(case["N_components"])
    T_min = float(case.get("T_min", 320.0))
    T_max = float(case.get("T_max", 420.0))
    T_ref = float(case.get("T_ref", 370.0))
    a = _array_param(case, "k_a")
    b = _array_param(case, "k_b")
    L = _array_param(case, "L")
    V = _array_param(case, "V")
    s = _array_param(case, "s")

    variables: list[Variable] = []
    for j in range(n_stages):
        linear_guess = T_min + (j + 0.5) * (T_max - T_min) / n_stages
        variables.append(
            Variable(
                temperature_name(j),
                "temperature",
                index=(j,),
                bounds=(T_min, T_max),
                scale=max(T_ref, 1.0),
                initial_value=float(linear_guess),
                metadata={
                    "family": "temperature_profile",
                    "stage": j,
                    "profile_role": "outer_coordinate",
                },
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
                    metadata={
                        "family": f"liquid_composition_component_{i}",
                        "component": i,
                        "stage": j,
                        "profile_axis": "stage",
                    },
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
                    metadata={
                        "family": f"vapor_composition_component_{i}",
                        "component": i,
                        "stage": j,
                        "profile_axis": "stage",
                    },
                )
            )

    equations: list[Equation] = []

    for i in range(n_components):
        for j in range(n_stages):
            t_name = temperature_name(j)
            x_name = liquid_name(i, j)
            y_name = vapor_name(i, j)

            def residual(vals, i=i, t_name=t_name, x_name=x_name, y_name=y_name):
                K = synthetic_k_values(vals[t_name], a, b, T_ref)
                return vals[y_name] - K[i] * vals[x_name]

            equations.append(
                Equation(
                    name=f"equilibrium_{i + 1}_{j + 1}",
                    kind="equilibrium",
                    variables=[t_name, x_name, y_name],
                    residual_func=residual,
                    metadata={
                        "family": "equilibrium_profile",
                        "component": i,
                        "stage": j,
                        "linearity_if_fixed": ["temperature"],
                    },
                )
            )

    for i in range(n_components - 1):
        for j in range(n_stages):
            variables_in_equation = [liquid_name(i, j), vapor_name(i, j)]
            if j > 0:
                variables_in_equation.append(liquid_name(i, j - 1))
            if j < n_stages - 1:
                variables_in_equation.append(vapor_name(i, j + 1))

            def residual(vals, i=i, j=j):
                inflow_liq = L[j - 1] * vals[liquid_name(i, j - 1)] if j > 0 else 0.0
                inflow_vap = V[j + 1] * vals[vapor_name(i, j + 1)] if j < n_stages - 1 else 0.0
                outflow = L[j] * vals[liquid_name(i, j)] + V[j] * vals[vapor_name(i, j)]
                return inflow_liq + inflow_vap + s[i, j] - outflow

            equations.append(
                Equation(
                    name=f"component_balance_{i + 1}_{j + 1}",
                    kind="component_balance",
                    variables=variables_in_equation,
                    residual_func=residual,
                    metadata={
                        "family": f"component_balance_component_{i}",
                        "component": i,
                        "stage": j,
                        "linear": True,
                        "banded_stage_coupling": True,
                    },
                )
            )

    for j in range(n_stages):
        x_names = [liquid_name(i, j) for i in range(n_components)]
        equations.append(
            Equation(
                name=f"liquid_normalization_{j + 1}",
                kind="normalization_liq",
                variables=x_names,
                residual_func=lambda vals, x_names=x_names: sum(vals[name] for name in x_names) - 1.0,
                metadata={
                    "family": "liquid_normalization_profile",
                    "stage": j,
                    "profile_role": "normalization_closure",
                    "linear": True,
                },
            )
        )
    for j in range(n_stages):
        y_names = [vapor_name(i, j) for i in range(n_components)]
        equations.append(
            Equation(
                name=f"vapor_normalization_{j + 1}",
                kind="normalization_vap",
                variables=y_names,
                residual_func=lambda vals, y_names=y_names: sum(vals[name] for name in y_names) - 1.0,
                metadata={
                    "family": "vapor_normalization_profile",
                    "stage": j,
                    "profile_role": "bubble_closure",
                    "linear": True,
                    "bubble_point_like": True,
                },
            )
        )

    metadata = {
        "model": "synthetic_distillation_bp",
        "manufactured_solution": True,
        "N_stages": n_stages,
        "N_components": n_components,
        "temperature_variables": [temperature_name(j) for j in range(n_stages)],
        "vapor_normalization_equations": [f"vapor_normalization_{j + 1}" for j in range(n_stages)],
        "liquid_normalization_equations": [f"liquid_normalization_{j + 1}" for j in range(n_stages)],
    }
    parameters = {
        **{key: value for key, value in case.items() if key not in {"case_id"}},
        "N_stages": n_stages,
        "N_components": n_components,
        "T_min": T_min,
        "T_max": T_max,
        "T_ref": T_ref,
        "k_a": a,
        "k_b": b,
        "L": L,
        "V": V,
        "s": s,
    }
    return EquationSystem(variables=variables, equations=equations, parameters=parameters, metadata=metadata)


def true_solution_values(case: dict[str, Any]) -> dict[str, float]:
    n_stages = int(case["N_stages"])
    n_components = int(case["N_components"])
    T = _array_param(case, "T_true")
    x = _array_param(case, "x_true")
    y = _array_param(case, "y_true")
    values: dict[str, float] = {}
    for j in range(n_stages):
        values[temperature_name(j)] = float(T[j])
    for i in range(n_components):
        for j in range(n_stages):
            values[liquid_name(i, j)] = float(x[i, j])
            values[vapor_name(i, j)] = float(y[i, j])
    return values
