from __future__ import annotations

import numpy as np

from src.core import Equation, EquationSystem, Variable
from src.models.role_motif_generator import obfuscate_system


def build_mixer_splitter_recycle_block(
    *,
    feed_flow: float = 100.0,
    split_fraction: float = 0.35,
    obfuscate: bool = False,
) -> EquationSystem:
    if feed_flow <= 0.0:
        raise ValueError("feed_flow must be positive.")
    if not 0.0 < split_fraction < 1.0:
        raise ValueError("split_fraction must be inside (0, 1).")
    recycle_flow = split_fraction * feed_flow / (1.0 - split_fraction)
    mixed_flow = feed_flow + recycle_flow
    product_flow = (1.0 - split_fraction) * mixed_flow
    variables = [
        Variable("recycle_in", "flow", bounds=(0.0, 1000.0), scale=100.0, initial_value=recycle_flow * 0.8),
        Variable("mixed_flow", "flow", bounds=(0.0, 1500.0), scale=100.0, initial_value=mixed_flow),
        Variable("product_flow", "flow", bounds=(0.0, 1000.0), scale=100.0, initial_value=product_flow),
        Variable("recycle_out", "flow", bounds=(0.0, 1000.0), scale=100.0, initial_value=recycle_flow),
    ]
    equations = [
        Equation(
            "mixer_total_balance",
            "component_balance",
            ["mixed_flow", "recycle_in"],
            lambda values, feed_flow=feed_flow: values["mixed_flow"] - feed_flow - values["recycle_in"],
        ),
        Equation(
            "product_split_relation",
            "flow_relation",
            ["product_flow", "mixed_flow"],
            lambda values, split_fraction=split_fraction: values["product_flow"] - (1.0 - split_fraction) * values["mixed_flow"],
        ),
        Equation(
            "recycle_split_relation",
            "flow_relation",
            ["recycle_out", "mixed_flow"],
            lambda values, split_fraction=split_fraction: values["recycle_out"] - split_fraction * values["mixed_flow"],
        ),
        Equation(
            "recycle_equality",
            "stream_equality",
            ["recycle_in", "recycle_out"],
            lambda values: values["recycle_in"] - values["recycle_out"],
        ),
    ]
    reference_values = {
        "recycle_in": recycle_flow,
        "mixed_flow": mixed_flow,
        "product_flow": product_flow,
        "recycle_out": recycle_flow,
    }
    system = EquationSystem(
        variables=variables,
        equations=equations,
        parameters={"feed_flow": feed_flow, "split_fraction": split_fraction},
        metadata={
            "model": "mixer_splitter_recycle_block",
            "reference_values": reference_values,
            "expected_recycle_variables": ["recycle_in", "recycle_out"],
            "expected_recycle_closure": "recycle_equality",
        },
    )
    if not obfuscate:
        return system
    obfuscated = obfuscate_system(system, prefix="w", residual_prefix="g")
    variable_map = obfuscated.metadata["variable_name_map"]
    equation_map = obfuscated.metadata["equation_name_map"]
    obfuscated.metadata["reference_values"] = {
        variable_map[name]: float(value) for name, value in reference_values.items()
    }
    obfuscated.metadata["expected_recycle_variables"] = [variable_map[name] for name in ["recycle_in", "recycle_out"]]
    obfuscated.metadata["expected_recycle_closure"] = equation_map["recycle_equality"]
    obfuscated.metadata["source_model"] = "mixer_splitter_recycle_block"
    obfuscated.parameters.update(dict(system.parameters))
    return obfuscated


def mixer_splitter_recycle_reference_values(system: EquationSystem) -> dict[str, float]:
    reference = system.metadata.get("reference_values")
    if not reference:
        raise ValueError("System does not carry reference values.")
    return {name: float(value) for name, value in reference.items()}


def build_reactor_separator_recycle_block(
    *,
    feed_A: float = 100.0,
    feed_B: float = 130.0,
    conversion: float = 0.45,
    recycle_fraction: float = 0.50,
    liquid_composition: tuple[float, float, float] = (0.45, 0.45, 0.10),
    obfuscate: bool = False,
) -> EquationSystem:
    """Build a square reactor-separator-recycle EO block.

    The block represents a selected subsystem rather than a full flowsheet:
    fresh feed and recycle are mixed, A reacts with B to C, the reactor effluent
    is split by a flash-like separator, and part of the liquid phase recycles.
    """

    if feed_A <= 0.0 or feed_B <= 0.0:
        raise ValueError("feed flows must be positive.")
    if not 0.0 < conversion < 0.95:
        raise ValueError("conversion must be inside (0, 0.95).")
    if not 0.0 < recycle_fraction < 1.0:
        raise ValueError("recycle_fraction must be inside (0, 1).")
    x = np.asarray(liquid_composition, dtype=float)
    if x.shape != (3,) or np.any(x <= 0.0):
        raise ValueError("liquid_composition must contain three positive entries.")
    x = x / np.sum(x)

    recycle_in = 60.0
    recycle_out = recycle_in
    L_sep = recycle_out / recycle_fraction
    mixed_A = feed_A + recycle_in * x[0]
    mixed_B = feed_B + recycle_in * x[1]
    mixed_C = recycle_in * x[2]
    reaction_rate = conversion * mixed_A
    out_A = mixed_A - reaction_rate
    out_B = mixed_B - reaction_rate
    out_C = mixed_C + reaction_rate
    out = np.array([out_A, out_B, out_C], dtype=float)
    V_sep = float(np.sum(out) - L_sep)
    if V_sep <= 0.0:
        raise ValueError("selected reference gives non-positive vapor flow.")
    y = (out - L_sep * x) / V_sep
    if np.any(y <= 0.0):
        raise ValueError("selected reference gives non-positive vapor composition.")
    y = y / np.sum(y)
    beta = V_sep / (L_sep + V_sep)
    k_eq = y / x
    k_rate = conversion

    reference_values = {
        "recycle_in": recycle_in,
        "recycle_out": recycle_out,
        "mixed_A": mixed_A,
        "mixed_B": mixed_B,
        "mixed_C": mixed_C,
        "X": conversion,
        "r_A": reaction_rate,
        "out_A": out_A,
        "out_B": out_B,
        "out_C": out_C,
        "L_sep": L_sep,
        "V_sep": V_sep,
        "beta": beta,
        "x_A": float(x[0]),
        "x_B": float(x[1]),
        "x_C": float(x[2]),
        "y_A": float(y[0]),
        "y_B": float(y[1]),
        "y_C": float(y[2]),
    }

    def initial(name: str, factor: float = 1.0) -> float:
        return float(reference_values[name] * factor)

    variables = [
        Variable("recycle_in", "flow", bounds=(0.0, 500.0), scale=100.0, initial_value=initial("recycle_in", 0.85)),
        Variable("recycle_out", "flow", bounds=(0.0, 500.0), scale=100.0, initial_value=initial("recycle_out", 1.05)),
        Variable("mixed_A", "flow", bounds=(0.0, 500.0), scale=100.0, initial_value=initial("mixed_A")),
        Variable("mixed_B", "flow", bounds=(0.0, 500.0), scale=100.0, initial_value=initial("mixed_B")),
        Variable("mixed_C", "flow", bounds=(0.0, 500.0), scale=100.0, initial_value=initial("mixed_C", 1.1)),
        Variable("X", "conversion", bounds=(0.0, 1.0), scale=1.0, initial_value=float(conversion * 0.9)),
        Variable("r_A", "reaction_rate", bounds=(0.0, 300.0), scale=50.0, initial_value=initial("r_A", 0.9)),
        Variable("out_A", "flow", bounds=(0.0, 500.0), scale=100.0, initial_value=initial("out_A")),
        Variable("out_B", "flow", bounds=(0.0, 500.0), scale=100.0, initial_value=initial("out_B")),
        Variable("out_C", "flow", bounds=(0.0, 500.0), scale=100.0, initial_value=initial("out_C")),
        Variable("L_sep", "flow", bounds=(0.0, 500.0), scale=100.0, initial_value=initial("L_sep")),
        Variable("V_sep", "flow", bounds=(0.0, 500.0), scale=100.0, initial_value=initial("V_sep")),
        Variable("beta", "phase_fraction", bounds=(0.0, 1.0), scale=1.0, initial_value=float(beta * 1.05)),
        Variable("x_A", "liquid_composition", bounds=(0.0, 1.0), scale=1.0, initial_value=float(x[0])),
        Variable("x_B", "liquid_composition", bounds=(0.0, 1.0), scale=1.0, initial_value=float(x[1])),
        Variable("x_C", "liquid_composition", bounds=(0.0, 1.0), scale=1.0, initial_value=float(x[2])),
        Variable("y_A", "vapor_composition", bounds=(0.0, 1.0), scale=1.0, initial_value=float(y[0])),
        Variable("y_B", "vapor_composition", bounds=(0.0, 1.0), scale=1.0, initial_value=float(y[1])),
        Variable("y_C", "vapor_composition", bounds=(0.0, 1.0), scale=1.0, initial_value=float(y[2])),
    ]
    equations = [
        Equation("mixer_A_balance", "component_balance", ["mixed_A", "recycle_in", "x_A"], lambda values: (values["mixed_A"] - feed_A - values["recycle_in"] * values["x_A"]) / 100.0),
        Equation("mixer_B_balance", "component_balance", ["mixed_B", "recycle_in", "x_B"], lambda values: (values["mixed_B"] - feed_B - values["recycle_in"] * values["x_B"]) / 100.0),
        Equation("mixer_C_balance", "component_balance", ["mixed_C", "recycle_in", "x_C"], lambda values: (values["mixed_C"] - values["recycle_in"] * values["x_C"]) / 100.0),
        Equation("arrhenius_surrogate", "kinetic", ["r_A", "mixed_A"], lambda values: (values["r_A"] - k_rate * values["mixed_A"]) / 100.0),
        Equation("conversion_definition", "component_balance", ["X", "r_A", "mixed_A"], lambda values: values["X"] - values["r_A"] / values["mixed_A"]),
        Equation("reactor_A_balance", "component_balance", ["out_A", "mixed_A", "r_A"], lambda values: (values["out_A"] - values["mixed_A"] + values["r_A"]) / 100.0),
        Equation("reactor_B_balance", "component_balance", ["out_B", "mixed_B", "r_A"], lambda values: (values["out_B"] - values["mixed_B"] + values["r_A"]) / 100.0),
        Equation("reactor_C_balance", "component_balance", ["out_C", "mixed_C", "r_A"], lambda values: (values["out_C"] - values["mixed_C"] - values["r_A"]) / 100.0),
        Equation("equilibrium_A", "equilibrium", ["y_A", "x_A"], lambda values: values["y_A"] - k_eq[0] * values["x_A"]),
        Equation("equilibrium_B", "equilibrium", ["y_B", "x_B"], lambda values: values["y_B"] - k_eq[1] * values["x_B"]),
        Equation("equilibrium_C", "equilibrium", ["y_C", "x_C"], lambda values: values["y_C"] - k_eq[2] * values["x_C"]),
        Equation(
            "separator_A_balance",
            "component_balance",
            ["out_A", "L_sep", "V_sep", "beta", "x_A", "y_A"],
            lambda values: (values["out_A"] - (values["L_sep"] + values["V_sep"]) * ((1.0 - values["beta"]) * values["x_A"] + values["beta"] * values["y_A"])) / 100.0,
        ),
        Equation(
            "separator_B_balance",
            "component_balance",
            ["out_B", "L_sep", "V_sep", "beta", "x_B", "y_B"],
            lambda values: (values["out_B"] - (values["L_sep"] + values["V_sep"]) * ((1.0 - values["beta"]) * values["x_B"] + values["beta"] * values["y_B"])) / 100.0,
        ),
        Equation(
            "separator_C_balance",
            "component_balance",
            ["out_C", "L_sep", "V_sep", "beta", "x_C", "y_C"],
            lambda values: (values["out_C"] - (values["L_sep"] + values["V_sep"]) * ((1.0 - values["beta"]) * values["x_C"] + values["beta"] * values["y_C"])) / 100.0,
        ),
        Equation("liquid_normalization", "normalization_liq", ["x_A", "x_B", "x_C"], lambda values: values["x_A"] + values["x_B"] + values["x_C"] - 1.0),
        Equation("vapor_normalization", "normalization_vap", ["y_A", "y_B", "y_C"], lambda values: values["y_A"] + values["y_B"] + values["y_C"] - 1.0),
        Equation("phase_fraction_relation", "derived_variable_relation", ["beta", "L_sep", "V_sep"], lambda values: (values["V_sep"] - values["beta"] * (values["L_sep"] + values["V_sep"])) / 100.0),
        Equation("recycle_split_relation", "flow_relation", ["recycle_out", "L_sep"], lambda values: (values["recycle_out"] - recycle_fraction * values["L_sep"]) / 100.0),
        Equation("recycle_equality", "stream_equality", ["recycle_in", "recycle_out"], lambda values: (values["recycle_in"] - values["recycle_out"]) / 100.0),
    ]
    system = EquationSystem(
        variables=variables,
        equations=equations,
        parameters={
            "feed_A": feed_A,
            "feed_B": feed_B,
            "conversion": conversion,
            "recycle_fraction": recycle_fraction,
            "K_separator": k_eq,
            "k_rate": k_rate,
        },
        metadata={
            "model": "reactor_separator_recycle_block",
            "reference_values": reference_values,
            "expected_recycle_variables": ["recycle_in", "recycle_out"],
            "expected_recycle_closure": "recycle_equality",
            "expected_conversion_variable": "X",
            "expected_kinetic_closure": "arrhenius_surrogate",
            "expected_phase_split_variable": "beta",
            "expected_phase_closures": ["liquid_normalization", "vapor_normalization"],
        },
    )
    if not obfuscate:
        return system

    obfuscated = obfuscate_system(system, prefix="w", residual_prefix="g")
    variable_map = obfuscated.metadata["variable_name_map"]
    equation_map = obfuscated.metadata["equation_name_map"]
    obfuscated.metadata["reference_values"] = {
        variable_map[name]: float(value) for name, value in reference_values.items()
    }
    obfuscated.metadata["expected_recycle_variables"] = [variable_map[name] for name in ["recycle_in", "recycle_out"]]
    obfuscated.metadata["expected_recycle_closure"] = equation_map["recycle_equality"]
    obfuscated.metadata["expected_conversion_variable"] = variable_map["X"]
    obfuscated.metadata["expected_kinetic_closure"] = equation_map["arrhenius_surrogate"]
    obfuscated.metadata["expected_phase_split_variable"] = variable_map["beta"]
    obfuscated.metadata["expected_phase_closures"] = [equation_map[name] for name in ["liquid_normalization", "vapor_normalization"]]
    obfuscated.metadata["source_model"] = "reactor_separator_recycle_block"
    obfuscated.parameters.update(dict(system.parameters))
    return obfuscated


def reactor_separator_recycle_reference_values(system: EquationSystem) -> dict[str, float]:
    reference = system.metadata.get("reference_values")
    if not reference:
        raise ValueError("System does not carry reference values.")
    return {name: float(value) for name, value in reference.items()}
