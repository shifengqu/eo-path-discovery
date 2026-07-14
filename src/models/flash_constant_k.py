from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.core import Equation, EquationSystem, Variable


def _as_arrays(z: Sequence[float], K: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    z_arr = np.array(z, dtype=float)
    k_arr = np.array(K, dtype=float)
    if z_arr.ndim != 1 or k_arr.ndim != 1 or len(z_arr) != len(k_arr):
        raise ValueError("z and K must be one-dimensional arrays with the same length.")
    if len(z_arr) < 2:
        raise ValueError("At least two components are required.")
    if np.any(z_arr < 0.0):
        raise ValueError("Feed composition must be nonnegative.")
    if np.any(k_arr <= 0.0):
        raise ValueError("Equilibrium constants must be positive.")
    total = float(np.sum(z_arr))
    if total <= 0.0:
        raise ValueError("Feed composition sum must be positive.")
    z_arr = z_arr / total
    return z_arr, k_arr


def build_constant_k_flash(
    z: Sequence[float],
    K: Sequence[float],
    F: float = 1.0,
    formulation: str = "both_norm_drop_last_balance",
) -> EquationSystem:
    z_arr, k_arr = _as_arrays(z, K)
    nc = len(z_arr)
    variables: list[Variable] = [
        Variable("beta", "phase_fraction", bounds=(0.0, 1.0), scale=1.0, initial_value=0.5)
    ]
    for i, zi in enumerate(z_arr):
        variables.append(
            Variable(
                f"x_{i}",
                "liquid_composition",
                index=i,
                bounds=(0.0, 1.0),
                scale=max(float(zi), 1e-3),
                initial_value=float(zi),
            )
        )
    for i, zi in enumerate(z_arr):
        variables.append(
            Variable(
                f"y_{i}",
                "vapor_composition",
                index=i,
                bounds=(0.0, 1.0),
                scale=max(float(zi), 1e-3),
                initial_value=float(zi),
            )
        )

    equations: list[Equation] = []

    def component_balance(i: int):
        return lambda vals: z_arr[i] - (1.0 - vals["beta"]) * vals[f"x_{i}"] - vals["beta"] * vals[f"y_{i}"]

    def equilibrium(i: int):
        return lambda vals: vals[f"y_{i}"] - k_arr[i] * vals[f"x_{i}"]

    balance_indices = range(nc)
    if formulation == "both_norm_drop_last_balance":
        balance_indices = range(nc - 1)
    elif formulation not in {"vapor_norm", "liquid_norm"}:
        raise ValueError(f"Unknown flash formulation: {formulation}")

    for i in balance_indices:
        equations.append(
            Equation(
                name=f"component_balance_{i}",
                kind="component_balance",
                variables=["beta", f"x_{i}", f"y_{i}"],
                residual_func=component_balance(i),
                metadata={"component": i},
            )
        )
    for i in range(nc):
        equations.append(
            Equation(
                name=f"equilibrium_{i}",
                kind="equilibrium",
                variables=[f"x_{i}", f"y_{i}"],
                residual_func=equilibrium(i),
                metadata={"component": i},
            )
        )

    if formulation in {"liquid_norm", "both_norm_drop_last_balance"}:
        equations.append(
            Equation(
                name="liquid_normalization",
                kind="normalization_liq",
                variables=[f"x_{i}" for i in range(nc)],
                residual_func=lambda vals: sum(vals[f"x_{i}"] for i in range(nc)) - 1.0,
            )
        )
    if formulation in {"vapor_norm", "both_norm_drop_last_balance"}:
        equations.append(
            Equation(
                name="vapor_normalization",
                kind="normalization_vap",
                variables=[f"y_{i}" for i in range(nc)],
                residual_func=lambda vals: sum(vals[f"y_{i}"] for i in range(nc)) - 1.0,
            )
        )

    return EquationSystem(
        variables=variables,
        equations=equations,
        parameters={"Nc": nc, "z": z_arr, "K": k_arr, "F": float(F), "formulation": formulation},
        metadata={"model": "constant_k_flash", "explicit_beta": True, "beta_variable": "beta"},
    )


def build_no_explicit_beta_flash(
    z: Sequence[float],
    K: Sequence[float],
    F: float = 1.0,
    include_derived: bool = True,
) -> EquationSystem:
    z_arr, k_arr = _as_arrays(z, K)
    nc = len(z_arr)
    variables: list[Variable] = [
        Variable("V", "flow", bounds=(0.0, float(F)), scale=max(float(F), 1e-6), initial_value=0.5 * F),
        Variable("L", "flow", bounds=(0.0, float(F)), scale=max(float(F), 1e-6), initial_value=0.5 * F),
    ]
    for i, zi in enumerate(z_arr):
        variables.append(
            Variable(
                f"x_{i}",
                "liquid_composition",
                index=i,
                bounds=(0.0, 1.0),
                scale=max(float(zi), 1e-3),
                initial_value=float(zi),
            )
        )
    for i, zi in enumerate(z_arr):
        variables.append(
            Variable(
                f"y_{i}",
                "vapor_composition",
                index=i,
                bounds=(0.0, 1.0),
                scale=max(float(zi), 1e-3),
                initial_value=float(zi),
            )
        )
    if include_derived:
        variables.extend(
            [
                Variable(
                    "beta_VF",
                    "derived_phase_fraction",
                    bounds=(0.0, 1.0),
                    scale=1.0,
                    initial_value=0.5,
                    metadata={"definition": "V/F", "maps_to_beta": True},
                ),
                Variable(
                    "beta_V_over_VplusL",
                    "derived_phase_fraction",
                    bounds=(0.0, 1.0),
                    scale=1.0,
                    initial_value=0.5,
                    metadata={"definition": "V/(V+L)", "maps_to_beta": True},
                ),
            ]
        )

    equations: list[Equation] = [
        Equation(
            "flow_balance",
            "flow_relation",
            ["V", "L"],
            lambda vals: float(F) - vals["V"] - vals["L"],
        )
    ]

    def component_balance(i: int):
        return lambda vals: float(F) * z_arr[i] - vals["L"] * vals[f"x_{i}"] - vals["V"] * vals[f"y_{i}"]

    def equilibrium(i: int):
        return lambda vals: vals[f"y_{i}"] - k_arr[i] * vals[f"x_{i}"]

    for i in range(nc - 1):
        equations.append(
            Equation(
                f"component_balance_{i}",
                "component_balance",
                ["V", "L", f"x_{i}", f"y_{i}"],
                component_balance(i),
                metadata={"component": i},
            )
        )
    for i in range(nc):
        equations.append(
            Equation(
                f"equilibrium_{i}",
                "equilibrium",
                [f"x_{i}", f"y_{i}"],
                equilibrium(i),
                metadata={"component": i},
            )
        )
    equations.append(
        Equation(
            "liquid_normalization",
            "normalization_liq",
            [f"x_{i}" for i in range(nc)],
            lambda vals: sum(vals[f"x_{i}"] for i in range(nc)) - 1.0,
        )
    )
    equations.append(
        Equation(
            "vapor_normalization",
            "normalization_vap",
            [f"y_{i}" for i in range(nc)],
            lambda vals: sum(vals[f"y_{i}"] for i in range(nc)) - 1.0,
        )
    )
    if include_derived:
        equations.extend(
            [
                Equation(
                    "beta_VF_relation",
                    "derived_variable_relation",
                    ["V", "beta_VF"],
                    lambda vals: vals["V"] - vals["beta_VF"] * float(F),
                    metadata={"derived_variable": "beta_VF"},
                ),
                Equation(
                    "beta_V_over_VplusL_relation",
                    "derived_variable_relation",
                    ["V", "L", "beta_V_over_VplusL"],
                    lambda vals: vals["V"] - vals["beta_V_over_VplusL"] * (vals["V"] + vals["L"]),
                    metadata={"derived_variable": "beta_V_over_VplusL"},
                ),
            ]
        )

    return EquationSystem(
        variables=variables,
        equations=equations,
        parameters={"Nc": nc, "z": z_arr, "K": k_arr, "F": float(F), "formulation": "no_explicit_beta"},
        metadata={
            "model": "constant_k_flash_no_explicit_beta",
            "explicit_beta": False,
            "derived_beta_variables": ["beta_VF", "beta_V_over_VplusL"] if include_derived else [],
        },
    )

