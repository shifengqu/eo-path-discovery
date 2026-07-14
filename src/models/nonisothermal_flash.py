from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from src.core import Equation, EquationSystem, Variable
from src.models.role_motif_generator import obfuscate_system


def k_values(temperature: float, k_ref: Sequence[float], slopes: Sequence[float], reference_temperature: float) -> np.ndarray:
    k_arr = np.asarray(k_ref, dtype=float)
    slope_arr = np.asarray(slopes, dtype=float)
    return k_arr * np.exp(slope_arr * (float(temperature) - float(reference_temperature)))


def liquid_enthalpy(
    temperature: float,
    composition: Sequence[float],
    cp_liquid: Sequence[float],
    reference_temperature: float,
) -> float:
    x = np.asarray(composition, dtype=float)
    cp = np.asarray(cp_liquid, dtype=float)
    return float(np.dot(x, cp) * (float(temperature) - float(reference_temperature)))


def vapor_enthalpy(
    temperature: float,
    composition: Sequence[float],
    cp_vapor: Sequence[float],
    latent_heat: Sequence[float],
    reference_temperature: float,
) -> float:
    y = np.asarray(composition, dtype=float)
    cp = np.asarray(cp_vapor, dtype=float)
    latent = np.asarray(latent_heat, dtype=float)
    return float(np.dot(y, latent + cp * (float(temperature) - float(reference_temperature))))


def phase_enthalpy_mixture(
    beta: float,
    temperature: float,
    x: Sequence[float],
    y: Sequence[float],
    cp_liquid: Sequence[float],
    cp_vapor: Sequence[float],
    latent_heat: Sequence[float],
    reference_temperature: float,
) -> float:
    h_liq = liquid_enthalpy(temperature, x, cp_liquid, reference_temperature)
    h_vap = vapor_enthalpy(temperature, y, cp_vapor, latent_heat, reference_temperature)
    return float((1.0 - float(beta)) * h_liq + float(beta) * h_vap)


def _validate_arrays(arrays: dict[str, Sequence[float]]) -> int:
    lengths = {name: len(values) for name, values in arrays.items()}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        raise ValueError(f"All component arrays must have equal length: {lengths}")
    nc = unique_lengths.pop()
    if nc < 2:
        raise ValueError("At least two components are required.")
    return nc


def _normalise(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if np.any(arr < 0.0):
        raise ValueError("Composition entries must be nonnegative.")
    total = float(np.sum(arr))
    if total <= 0.0:
        raise ValueError("Composition sum must be positive.")
    return arr / total


def build_nonisothermal_flash(
    *,
    z: Sequence[float],
    k_ref: Sequence[float],
    k_slopes: Sequence[float],
    cp_liquid: Sequence[float],
    cp_vapor: Sequence[float],
    latent_heat: Sequence[float],
    feed_enthalpy: float,
    reference_temperature: float,
    temperature_bounds: tuple[float, float] = (300.0, 450.0),
    F: float = 1.0,
    initial_temperature: float | None = None,
    initial_beta: float = 0.5,
    metadata: dict[str, Any] | None = None,
    obfuscate: bool = False,
) -> EquationSystem:
    """Build a square non-isothermal flash EO block with temperature-dependent K-values.

    Variables are `beta`, `T`, liquid compositions, and vapor compositions. Equations are
    `Nc - 1` component balances, `Nc` equilibrium relations, both phase normalizations, and
    one scaled energy balance.
    """

    nc = _validate_arrays(
        {
            "z": z,
            "k_ref": k_ref,
            "k_slopes": k_slopes,
            "cp_liquid": cp_liquid,
            "cp_vapor": cp_vapor,
            "latent_heat": latent_heat,
        }
    )
    z_arr = _normalise(z)
    k_ref_arr = np.asarray(k_ref, dtype=float)
    slope_arr = np.asarray(k_slopes, dtype=float)
    cp_liq_arr = np.asarray(cp_liquid, dtype=float)
    cp_vap_arr = np.asarray(cp_vapor, dtype=float)
    latent_arr = np.asarray(latent_heat, dtype=float)
    if np.any(k_ref_arr <= 0.0):
        raise ValueError("Reference K-values must be positive.")
    if np.any(cp_liq_arr <= 0.0) or np.any(cp_vap_arr <= 0.0) or np.any(latent_arr <= 0.0):
        raise ValueError("Heat capacity and latent heat arrays must be positive.")

    t_lo, t_hi = float(temperature_bounds[0]), float(temperature_bounds[1])
    if t_lo >= t_hi:
        raise ValueError("temperature_bounds must be increasing.")
    t_initial = float(initial_temperature) if initial_temperature is not None else float(reference_temperature)
    energy_scale = max(1.0, abs(float(feed_enthalpy)), float(np.max(latent_arr)))

    variables: list[Variable] = [
        Variable(
            "beta",
            "phase_fraction",
            bounds=(0.0, 1.0),
            scale=1.0,
            initial_value=float(initial_beta),
            metadata={"maps_to_beta": True, "physical_role": "phase_split"},
        ),
        Variable(
            "T",
            "temperature",
            bounds=(t_lo, t_hi),
            scale=max(abs(float(reference_temperature)), 1.0),
            initial_value=t_initial,
            metadata={"physical_role": "temperature_state"},
        ),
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
                metadata={"family": "liquid_composition", "component": i},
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
                metadata={"family": "vapor_composition", "component": i},
            )
        )

    def component_balance(i: int):
        return lambda vals: z_arr[i] - (1.0 - vals["beta"]) * vals[f"x_{i}"] - vals["beta"] * vals[f"y_{i}"]

    def equilibrium(i: int):
        return lambda vals: vals[f"y_{i}"] - k_values(vals["T"], k_ref_arr, slope_arr, reference_temperature)[i] * vals[f"x_{i}"]

    def energy_balance(vals: dict[str, float]) -> float:
        x = [vals[f"x_{i}"] for i in range(nc)]
        y = [vals[f"y_{i}"] for i in range(nc)]
        mixture = phase_enthalpy_mixture(
            vals["beta"],
            vals["T"],
            x,
            y,
            cp_liq_arr,
            cp_vap_arr,
            latent_arr,
            reference_temperature,
        )
        return (mixture - float(feed_enthalpy)) / energy_scale

    equations: list[Equation] = []
    for i in range(nc - 1):
        equations.append(
            Equation(
                f"component_balance_{i}",
                "component_balance",
                ["beta", f"x_{i}", f"y_{i}"],
                component_balance(i),
                metadata={"component": i},
            )
        )
    for i in range(nc):
        equations.append(
            Equation(
                f"equilibrium_{i}",
                "equilibrium",
                ["T", f"x_{i}", f"y_{i}"],
                equilibrium(i),
                metadata={"component": i, "temperature_dependent": True},
            )
        )
    equations.extend(
        [
            Equation(
                "liquid_normalization",
                "normalization_liq",
                [f"x_{i}" for i in range(nc)],
                lambda vals: sum(vals[f"x_{i}"] for i in range(nc)) - 1.0,
            ),
            Equation(
                "vapor_normalization",
                "normalization_vap",
                [f"y_{i}" for i in range(nc)],
                lambda vals: sum(vals[f"y_{i}"] for i in range(nc)) - 1.0,
            ),
            Equation(
                "energy_balance",
                "energy_balance",
                ["beta", "T"] + [f"x_{i}" for i in range(nc)] + [f"y_{i}" for i in range(nc)],
                energy_balance,
                metadata={"energy_scale": energy_scale},
            ),
        ]
    )

    system = EquationSystem(
        variables=variables,
        equations=equations,
        parameters={
            "Nc": nc,
            "z": z_arr,
            "K": k_values(t_initial, k_ref_arr, slope_arr, reference_temperature),
            "k_ref": k_ref_arr,
            "k_slopes": slope_arr,
            "cp_liquid": cp_liq_arr,
            "cp_vapor": cp_vap_arr,
            "latent_heat": latent_arr,
            "feed_enthalpy": float(feed_enthalpy),
            "reference_temperature": float(reference_temperature),
            "F": float(F),
        },
        metadata={"model": "nonisothermal_flash", **(metadata or {})},
    )
    if not obfuscate:
        return system

    obfuscated = obfuscate_system(system, prefix="w", residual_prefix="g")
    variable_map = obfuscated.metadata["variable_name_map"]
    equation_map = obfuscated.metadata["equation_name_map"]
    reference_values = system.metadata.get("reference_values", {})
    if reference_values:
        obfuscated.metadata["reference_values"] = {
            variable_map[name]: float(value) for name, value in reference_values.items() if name in variable_map
        }
    obfuscated.parameters.update(dict(system.parameters))
    obfuscated.metadata["source_model"] = "nonisothermal_flash"
    obfuscated.metadata["source_variable_name_map"] = variable_map
    obfuscated.metadata["source_equation_name_map"] = equation_map
    return obfuscated


def build_nonisothermal_flash_from_reference(
    *,
    x_ref: Sequence[float],
    y_ref: Sequence[float],
    beta_ref: float,
    temperature_ref: float,
    k_slopes: Sequence[float] | None = None,
    cp_liquid: Sequence[float] | None = None,
    cp_vapor: Sequence[float] | None = None,
    latent_heat: Sequence[float] | None = None,
    temperature_span: float = 70.0,
    obfuscate: bool = False,
    case_id: str = "noniso_flash_reference",
) -> EquationSystem:
    x = _normalise(x_ref)
    y = _normalise(y_ref)
    nc = _validate_arrays({"x_ref": x, "y_ref": y})
    beta = float(beta_ref)
    if not 0.0 < beta < 1.0:
        raise ValueError("beta_ref must be inside (0, 1).")
    k_ref = y / x
    z = (1.0 - beta) * x + beta * y
    slopes = np.asarray(k_slopes if k_slopes is not None else np.linspace(0.004, 0.009, nc), dtype=float)
    cp_liq = np.asarray(cp_liquid if cp_liquid is not None else 75.0 + 8.0 * np.arange(nc), dtype=float)
    cp_vap = np.asarray(cp_vapor if cp_vapor is not None else 105.0 + 9.0 * np.arange(nc), dtype=float)
    latent = np.asarray(latent_heat if latent_heat is not None else 26000.0 + 3500.0 * np.arange(nc), dtype=float)
    feed_enthalpy = phase_enthalpy_mixture(beta, temperature_ref, x, y, cp_liq, cp_vap, latent, temperature_ref)
    reference_values = {
        "beta": beta,
        "T": float(temperature_ref),
        **{f"x_{i}": float(x[i]) for i in range(nc)},
        **{f"y_{i}": float(y[i]) for i in range(nc)},
    }
    return build_nonisothermal_flash(
        z=z,
        k_ref=k_ref,
        k_slopes=slopes,
        cp_liquid=cp_liq,
        cp_vapor=cp_vap,
        latent_heat=latent,
        feed_enthalpy=feed_enthalpy,
        reference_temperature=float(temperature_ref),
        temperature_bounds=(float(temperature_ref) - temperature_span, float(temperature_ref) + temperature_span),
        initial_temperature=float(temperature_ref) + 8.0,
        initial_beta=0.5,
        metadata={
            "case_id": case_id,
            "reference_values": reference_values,
            "reference_beta": beta,
            "reference_temperature": float(temperature_ref),
            "reference_x": x,
            "reference_y": y,
        },
        obfuscate=obfuscate,
    )


def generate_nonisothermal_flash_cases(
    *,
    n_cases: int = 8,
    components: Sequence[int] = (3, 4),
    seed: int = 2026,
    obfuscate: bool = False,
) -> list[EquationSystem]:
    rng = np.random.default_rng(seed)
    systems: list[EquationSystem] = []
    for case_index in range(n_cases):
        nc = int(components[case_index % len(components)])
        base = rng.dirichlet(np.linspace(1.4, 2.2, nc))
        volatility_tilt = np.linspace(1.9, 0.55, nc)
        x_ref = base / np.sum(base)
        y_raw = base * volatility_tilt
        y_ref = y_raw / np.sum(y_raw)
        beta_ref = float(rng.uniform(0.28, 0.72))
        temperature_ref = float(rng.uniform(340.0, 390.0))
        slopes = np.linspace(0.004, 0.009, nc) * rng.uniform(0.85, 1.15)
        systems.append(
            build_nonisothermal_flash_from_reference(
                x_ref=x_ref,
                y_ref=y_ref,
                beta_ref=beta_ref,
                temperature_ref=temperature_ref,
                k_slopes=slopes,
                case_id=f"noniso_flash_{case_index:03d}",
                obfuscate=obfuscate,
            )
        )
    return systems


def nonisothermal_flash_reference_values(system: EquationSystem) -> dict[str, float]:
    reference = system.metadata.get("reference_values")
    if not reference:
        raise ValueError("System does not carry reference values.")
    return {name: float(value) for name, value in reference.items()}
