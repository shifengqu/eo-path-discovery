from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.core import Equation, EquationSystem, Variable
from src.models.role_motif_generator import obfuscate_system


def _maybe_obfuscate(system: EquationSystem, obfuscate: bool) -> EquationSystem:
    return obfuscate_system(system, prefix="w", residual_prefix="g") if obfuscate else system


def build_executable_heat_exchanger_block(*, obfuscate: bool = False) -> EquationSystem:
    variables = [
        Variable("T_hot_out", "temperature", bounds=(300.0, 600.0), scale=400.0, initial_value=430.0),
        Variable("T_cold_out", "temperature", bounds=(280.0, 520.0), scale=400.0, initial_value=380.0),
        Variable("h_hot_out", "enthalpy", bounds=(0.0, 150000.0), scale=50000.0, initial_value=60000.0),
        Variable("h_cold_out", "enthalpy", bounds=(0.0, 150000.0), scale=50000.0, initial_value=70000.0),
        Variable("Q", "heat_duty", bounds=(-1000000.0, 1000000.0), scale=100000.0, initial_value=50000.0),
    ]
    cp_hot = 60000.0 / 430.0
    cp_cold = 70000.0 / 380.0
    ua = 1000.0
    equations = [
        Equation("hot_enthalpy", "property_relation", ["h_hot_out", "T_hot_out"], lambda values: values["h_hot_out"] - cp_hot * values["T_hot_out"]),
        Equation("cold_enthalpy", "property_relation", ["h_cold_out", "T_cold_out"], lambda values: values["h_cold_out"] - cp_cold * values["T_cold_out"]),
        Equation("hot_energy_balance", "energy_balance", ["Q", "h_hot_out"], lambda values: values["Q"] + values["h_hot_out"] - 110000.0),
        Equation("cold_energy_balance", "energy_balance", ["Q", "h_cold_out"], lambda values: values["Q"] - values["h_cold_out"] + 20000.0),
        Equation(
            "heat_transfer_closure",
            "heat_transfer",
            ["Q", "T_hot_out", "T_cold_out"],
            lambda values, ua=ua: values["Q"] - ua * (values["T_hot_out"] - values["T_cold_out"]),
        ),
    ]
    system = EquationSystem(variables=variables, equations=equations, metadata={"model": "executable_heat_exchanger_block"})
    return _maybe_obfuscate(system, obfuscate)


def build_executable_cstr_block(*, obfuscate: bool = False) -> EquationSystem:
    feed_concentration = 2.0 / 0.6
    variables = [
        Variable("C_A", "concentration", bounds=(0.0, 10.0), scale=1.0, initial_value=2.0),
        Variable("T", "temperature", bounds=(300.0, 700.0), scale=500.0, initial_value=350.0),
        Variable("r_A", "reaction_rate", bounds=(0.0, 5.0), scale=1.0, initial_value=0.4),
        Variable("X", "conversion", bounds=(0.0, 1.0), scale=1.0, initial_value=0.4),
    ]
    equations = [
        Equation(
            "arrhenius_rate_law",
            "kinetic",
            ["r_A", "C_A", "T"],
            lambda values: values["r_A"] - 0.2 * values["C_A"] * np.exp(0.002 * (values["T"] - 350.0)),
        ),
        Equation("conversion_rate_balance", "component_balance", ["X", "r_A"], lambda values: values["X"] - values["r_A"]),
        Equation(
            "reactant_balance",
            "component_balance",
            ["C_A", "X"],
            lambda values, feed_concentration=feed_concentration: values["C_A"] - feed_concentration * (1.0 - values["X"]),
        ),
        Equation("adiabatic_energy_balance", "energy_balance", ["T", "X"], lambda values: values["T"] - 350.0 - 80.0 * (values["X"] - 0.4)),
    ]
    system = EquationSystem(variables=variables, equations=equations, metadata={"model": "executable_cstr_block"})
    return _maybe_obfuscate(system, obfuscate)


def build_executable_pressure_flow_block(*, obfuscate: bool = False) -> EquationSystem:
    pressure_drop = 200000.0
    inlet_pressure = 500000.0
    flow = 100.0
    coefficient = flow / np.sqrt(pressure_drop)
    variables = [
        Variable("P_in", "pressure", bounds=(100000.0, 800000.0), scale=100000.0, initial_value=inlet_pressure),
        Variable("P_out", "pressure", bounds=(100000.0, 800000.0), scale=100000.0, initial_value=300000.0),
        Variable("F", "flow", bounds=(0.0, 1000.0), scale=100.0, initial_value=flow),
    ]
    equations = [
        Equation(
            "valve_pressure_flow",
            "pressure_flow",
            ["F", "P_in", "P_out"],
            lambda values, coefficient=coefficient: values["F"] - coefficient * np.sqrt(max(values["P_in"] - values["P_out"], 1e-9)),
        ),
        Equation("pressure_drop", "pressure_drop", ["P_in", "P_out"], lambda values, pressure_drop=pressure_drop: values["P_in"] - values["P_out"] - pressure_drop),
        Equation("supply_pressure_response", "pressure_relation", ["P_in", "F"], lambda values, inlet_pressure=inlet_pressure: values["P_in"] - inlet_pressure - 1e-9 * (values["F"] - flow)),
    ]
    system = EquationSystem(variables=variables, equations=equations, metadata={"model": "executable_pressure_flow_block"})
    return _maybe_obfuscate(system, obfuscate)


def build_executable_specification_block(*, obfuscate: bool = False) -> EquationSystem:
    reflux_ratio = 3.0
    purity_gain = (0.95 - 0.85) / np.log1p(reflux_ratio)
    recovery_gain = (0.90 - 0.80) / np.sqrt(reflux_ratio)
    variables = [
        Variable("reflux_ratio", "design_variable", bounds=(0.5, 10.0), scale=3.0, initial_value=reflux_ratio),
        Variable("distillate_purity", "purity", bounds=(0.0, 1.0), scale=1.0, initial_value=0.95),
        Variable("component_recovery", "recovery", bounds=(0.0, 1.0), scale=1.0, initial_value=0.90),
        Variable("condenser_duty", "heat_duty", bounds=(0.0, 500000.0), scale=100000.0, initial_value=120000.0),
    ]
    equations = [
        Equation(
            "purity_response",
            "separation_response",
            ["distillate_purity", "reflux_ratio"],
            lambda values, purity_gain=purity_gain: values["distillate_purity"] - (0.85 + purity_gain * np.log1p(values["reflux_ratio"])),
        ),
        Equation(
            "recovery_response",
            "separation_response",
            ["component_recovery", "reflux_ratio"],
            lambda values, recovery_gain=recovery_gain: values["component_recovery"] - (0.80 + recovery_gain * np.sqrt(values["reflux_ratio"])),
        ),
        Equation("duty_response", "energy_balance", ["condenser_duty", "reflux_ratio"], lambda values: values["condenser_duty"] - 40000.0 * values["reflux_ratio"]),
        Equation("purity_specification", "specification", ["distillate_purity"], lambda values: values["distillate_purity"] - 0.95),
    ]
    system = EquationSystem(variables=variables, equations=equations, metadata={"model": "executable_specification_block"})
    return _maybe_obfuscate(system, obfuscate)


def level1_executable_block_builders() -> dict[str, Callable[..., EquationSystem]]:
    return {
        "heat_exchanger": build_executable_heat_exchanger_block,
        "cstr": build_executable_cstr_block,
        "pressure_flow": build_executable_pressure_flow_block,
        "specification": build_executable_specification_block,
    }
