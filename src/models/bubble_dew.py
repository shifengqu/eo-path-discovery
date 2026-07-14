from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.core import Equation, EquationSystem, Variable
from src.models.nonisothermal_flash import k_values
from src.models.role_motif_generator import obfuscate_system


def _normalise(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if np.any(arr < 0.0):
        raise ValueError("Composition entries must be nonnegative.")
    total = float(np.sum(arr))
    if total <= 0.0:
        raise ValueError("Composition sum must be positive.")
    return arr / total


def _obfuscate_with_reference(system: EquationSystem) -> EquationSystem:
    obfuscated = obfuscate_system(system, prefix="w", residual_prefix="g")
    variable_map = obfuscated.metadata["variable_name_map"]
    reference_values = system.metadata.get("reference_values", {})
    if reference_values:
        obfuscated.metadata["reference_values"] = {
            variable_map[name]: float(value) for name, value in reference_values.items() if name in variable_map
        }
    obfuscated.parameters.update(dict(system.parameters))
    obfuscated.metadata["source_model"] = system.metadata.get("model", "bubble_dew")
    return obfuscated


def build_bubble_point_block(
    *,
    x: Sequence[float],
    k_ref: Sequence[float],
    k_slopes: Sequence[float],
    reference_temperature: float,
    temperature_bounds: tuple[float, float] | None = None,
    obfuscate: bool = False,
    case_id: str = "bubble_point",
) -> EquationSystem:
    x_arr = _normalise(x)
    k_arr = np.asarray(k_ref, dtype=float)
    slopes = np.asarray(k_slopes, dtype=float)
    if len(x_arr) != len(k_arr) or len(x_arr) != len(slopes):
        raise ValueError("x, k_ref, and k_slopes must have equal length.")
    if np.any(k_arr <= 0.0):
        raise ValueError("K-values must be positive.")
    nc = len(x_arr)
    t_ref = float(reference_temperature)
    t_bounds = temperature_bounds or (t_ref - 70.0, t_ref + 70.0)
    y_ref = k_values(t_ref, k_arr, slopes, t_ref) * x_arr
    reference_values = {
        "T": t_ref,
        **{f"y_{i}": float(y_ref[i]) for i in range(nc)},
    }
    variables = [
        Variable("T", "temperature", bounds=t_bounds, scale=max(abs(t_ref), 1.0), initial_value=t_ref + 6.0),
    ]
    variables.extend(
        Variable(
            f"y_{i}",
            "vapor_composition",
            index=i,
            bounds=(0.0, 1.0),
            scale=max(float(x_arr[i]), 1e-3),
            initial_value=float(x_arr[i]),
            metadata={"family": "vapor_composition", "component": i},
        )
        for i in range(nc)
    )

    def equilibrium(i: int):
        return lambda vals: vals[f"y_{i}"] - k_values(vals["T"], k_arr, slopes, t_ref)[i] * x_arr[i]

    equations = [
        Equation(
            f"equilibrium_{i}",
            "equilibrium",
            ["T", f"y_{i}"],
            equilibrium(i),
            metadata={"component": i, "bubble_point_like": True},
        )
        for i in range(nc)
    ]
    equations.append(
        Equation(
            "vapor_normalization",
            "normalization_vap",
            [f"y_{i}" for i in range(nc)],
            lambda vals: sum(vals[f"y_{i}"] for i in range(nc)) - 1.0,
            metadata={"bubble_point_like": True},
        )
    )
    system = EquationSystem(
        variables=variables,
        equations=equations,
        parameters={
            "Nc": nc,
            "x": x_arr,
            "k_ref": k_arr,
            "k_slopes": slopes,
            "reference_temperature": t_ref,
        },
        metadata={
            "model": "bubble_point_block",
            "case_id": case_id,
            "calculation_type": "bubble",
            "reference_temperature": t_ref,
            "reference_values": reference_values,
        },
    )
    return _obfuscate_with_reference(system) if obfuscate else system


def build_dew_point_block(
    *,
    y: Sequence[float],
    k_ref: Sequence[float],
    k_slopes: Sequence[float],
    reference_temperature: float,
    temperature_bounds: tuple[float, float] | None = None,
    obfuscate: bool = False,
    case_id: str = "dew_point",
) -> EquationSystem:
    y_arr = _normalise(y)
    k_arr = np.asarray(k_ref, dtype=float)
    slopes = np.asarray(k_slopes, dtype=float)
    if len(y_arr) != len(k_arr) or len(y_arr) != len(slopes):
        raise ValueError("y, k_ref, and k_slopes must have equal length.")
    if np.any(k_arr <= 0.0):
        raise ValueError("K-values must be positive.")
    nc = len(y_arr)
    t_ref = float(reference_temperature)
    t_bounds = temperature_bounds or (t_ref - 70.0, t_ref + 70.0)
    x_ref = y_arr / k_values(t_ref, k_arr, slopes, t_ref)
    reference_values = {
        "T": t_ref,
        **{f"x_{i}": float(x_ref[i]) for i in range(nc)},
    }
    variables = [
        Variable("T", "temperature", bounds=t_bounds, scale=max(abs(t_ref), 1.0), initial_value=t_ref + 6.0),
    ]
    variables.extend(
        Variable(
            f"x_{i}",
            "liquid_composition",
            index=i,
            bounds=(0.0, 1.0),
            scale=max(float(y_arr[i]), 1e-3),
            initial_value=float(y_arr[i]),
            metadata={"family": "liquid_composition", "component": i},
        )
        for i in range(nc)
    )

    def equilibrium(i: int):
        return lambda vals: y_arr[i] - k_values(vals["T"], k_arr, slopes, t_ref)[i] * vals[f"x_{i}"]

    equations = [
        Equation(
            f"equilibrium_{i}",
            "equilibrium",
            ["T", f"x_{i}"],
            equilibrium(i),
            metadata={"component": i, "dew_point_like": True},
        )
        for i in range(nc)
    ]
    equations.append(
        Equation(
            "liquid_normalization",
            "normalization_liq",
            [f"x_{i}" for i in range(nc)],
            lambda vals: sum(vals[f"x_{i}"] for i in range(nc)) - 1.0,
            metadata={"dew_point_like": True},
        )
    )
    system = EquationSystem(
        variables=variables,
        equations=equations,
        parameters={
            "Nc": nc,
            "y": y_arr,
            "k_ref": k_arr,
            "k_slopes": slopes,
            "reference_temperature": t_ref,
        },
        metadata={
            "model": "dew_point_block",
            "case_id": case_id,
            "calculation_type": "dew",
            "reference_temperature": t_ref,
            "reference_values": reference_values,
        },
    )
    return _obfuscate_with_reference(system) if obfuscate else system


def generate_bubble_dew_cases(
    *,
    n_cases: int = 8,
    components: Sequence[int] = (3, 4),
    seed: int = 2027,
    obfuscate: bool = False,
) -> list[EquationSystem]:
    rng = np.random.default_rng(seed)
    systems: list[EquationSystem] = []
    for case_index in range(n_cases):
        nc = int(components[case_index % len(components)])
        base = rng.dirichlet(np.linspace(1.3, 2.1, nc))
        tilt = np.linspace(1.85, 0.55, nc)
        x_ref = base / np.sum(base)
        y_ref = base * tilt
        y_ref = y_ref / np.sum(y_ref)
        k_ref = y_ref / x_ref
        slopes = np.linspace(0.004, 0.009, nc) * rng.uniform(0.85, 1.15)
        temperature = float(rng.uniform(335.0, 390.0))
        if case_index % 2 == 0:
            systems.append(
                build_bubble_point_block(
                    x=x_ref,
                    k_ref=k_ref,
                    k_slopes=slopes,
                    reference_temperature=temperature,
                    obfuscate=obfuscate,
                    case_id=f"bubble_{case_index:03d}",
                )
            )
        else:
            systems.append(
                build_dew_point_block(
                    y=y_ref,
                    k_ref=k_ref,
                    k_slopes=slopes,
                    reference_temperature=temperature,
                    obfuscate=obfuscate,
                    case_id=f"dew_{case_index:03d}",
                )
            )
    return systems


def bubble_dew_reference_values(system: EquationSystem) -> dict[str, float]:
    reference = system.metadata.get("reference_values")
    if not reference:
        raise ValueError("System does not carry reference values.")
    return {name: float(value) for name, value in reference.items()}
