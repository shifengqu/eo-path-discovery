from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.core import Equation, EquationSystem, Variable
from src.models.role_motif_generator import obfuscate_system


def _maybe_obfuscate(system: EquationSystem, obfuscate: bool) -> EquationSystem:
    return obfuscate_system(system, prefix="z", residual_prefix="q") if obfuscate else system


def build_energy_heat_transfer_motif(*, obfuscate: bool = False) -> EquationSystem:
    variables = [
        Variable("T_hot_out", "temperature", bounds=(300.0, 600.0), scale=400.0, initial_value=430.0),
        Variable("T_cold_out", "temperature", bounds=(280.0, 520.0), scale=400.0, initial_value=380.0),
        Variable("h_hot_out", "enthalpy", bounds=(0.0, 150000.0), scale=50000.0, initial_value=60000.0),
        Variable("h_cold_out", "enthalpy", bounds=(0.0, 150000.0), scale=50000.0, initial_value=70000.0),
        Variable("Q", "heat_duty", bounds=(-1000000.0, 1000000.0), scale=100000.0, initial_value=50000.0),
        Variable("UA", "heat_transfer_coefficient", bounds=(0.0, 20000.0), scale=5000.0, initial_value=1000.0),
    ]
    cp_hot = 60000.0 / 430.0
    cp_cold = 70000.0 / 380.0
    equations = [
        Equation(
            "hot_enthalpy_relation",
            "property_relation",
            ["h_hot_out", "T_hot_out"],
            lambda values, cp_hot=cp_hot: values["h_hot_out"] - cp_hot * values["T_hot_out"],
            metadata={"family": "enthalpy_relation"},
        ),
        Equation(
            "cold_enthalpy_relation",
            "property_relation",
            ["h_cold_out", "T_cold_out"],
            lambda values, cp_cold=cp_cold: values["h_cold_out"] - cp_cold * values["T_cold_out"],
            metadata={"family": "enthalpy_relation"},
        ),
        Equation(
            "hot_energy_balance",
            "energy_balance",
            ["Q", "h_hot_out"],
            lambda values: values["Q"] + (values["h_hot_out"] - 110000.0),
            metadata={"family": "energy_balance"},
        ),
        Equation(
            "cold_energy_balance",
            "energy_balance",
            ["Q", "h_cold_out"],
            lambda values: values["Q"] - (values["h_cold_out"] - 20000.0),
            metadata={"family": "energy_balance"},
        ),
        Equation(
            "countercurrent_heat_transfer",
            "heat_transfer",
            ["Q", "UA", "T_hot_out", "T_cold_out"],
            lambda values: values["Q"] - values["UA"] * (values["T_hot_out"] - values["T_cold_out"]),
            metadata={"family": "heat_transfer"},
        ),
    ]
    system = EquationSystem(
        variables=variables,
        equations=equations,
        metadata={"model": "energy_heat_transfer_motif"},
    )
    return _maybe_obfuscate(system, obfuscate)


def build_reaction_kinetics_motif(*, obfuscate: bool = False) -> EquationSystem:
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
            metadata={"family": "kinetic"},
        ),
        Equation(
            "conversion_balance",
            "component_balance",
            ["X", "r_A"],
            lambda values: values["X"] - values["r_A"],
            metadata={"family": "conversion_balance"},
        ),
        Equation(
            "adiabatic_temperature_rise",
            "energy_balance",
            ["T", "X"],
            lambda values: values["T"] - (350.0 + 80.0 * (values["X"] - 0.4)),
            metadata={"family": "reaction_energy_balance"},
        ),
    ]
    system = EquationSystem(
        variables=variables,
        equations=equations,
        metadata={"model": "reaction_kinetics_motif"},
    )
    return _maybe_obfuscate(system, obfuscate)


def build_pressure_flow_motif(*, obfuscate: bool = False) -> EquationSystem:
    pressure_drop = 200000.0
    flow = 100.0
    coefficient = flow / np.sqrt(pressure_drop)
    variables = [
        Variable("P_in", "pressure", bounds=(100000.0, 800000.0), scale=100000.0, initial_value=500000.0),
        Variable("P_out", "pressure", bounds=(100000.0, 800000.0), scale=100000.0, initial_value=300000.0),
        Variable("F", "flow", bounds=(0.0, 1000.0), scale=100.0, initial_value=flow),
        Variable("Cv", "valve_coefficient", bounds=(0.0, 1000.0), scale=100.0, initial_value=coefficient),
    ]
    equations = [
        Equation(
            "valve_pressure_flow",
            "pressure_flow",
            ["F", "Cv", "P_in", "P_out"],
            lambda values: values["F"] - values["Cv"] * np.sqrt(max(values["P_in"] - values["P_out"], 1e-9)),
            metadata={"family": "pressure_flow"},
        ),
        Equation(
            "pressure_drop_spec",
            "pressure_drop",
            ["P_in", "P_out"],
            lambda values, pressure_drop=pressure_drop: values["P_in"] - values["P_out"] - pressure_drop,
            metadata={"family": "pressure_drop"},
        ),
    ]
    system = EquationSystem(
        variables=variables,
        equations=equations,
        metadata={"model": "pressure_flow_motif"},
    )
    return _maybe_obfuscate(system, obfuscate)


def build_specification_closure_motif(*, obfuscate: bool = False) -> EquationSystem:
    # A structurally faithful specification motif: the specified quantities also
    # participate in process response relations driven by a design variable, so a
    # true specification is distinguishable from an isolated parameter definition
    # (single-variable residual on a variable that appears nowhere else).
    variables = [
        Variable("distillate_purity", "purity", bounds=(0.0, 1.0), scale=1.0, initial_value=0.95),
        Variable("component_recovery", "recovery", bounds=(0.0, 1.0), scale=1.0, initial_value=0.9),
        Variable("reflux_knob", "design", bounds=(0.5, 5.0), scale=1.0, initial_value=1.5),
    ]
    equations = [
        Equation(
            "purity_spec",
            "specification",
            ["distillate_purity"],
            lambda values: values["distillate_purity"] - 0.95,
            metadata={"family": "specification"},
        ),
        Equation(
            "recovery_spec",
            "setpoint",
            ["component_recovery"],
            lambda values: values["component_recovery"] - 0.9,
            metadata={"family": "specification"},
        ),
        Equation(
            "purity_response",
            "process_relation",
            ["distillate_purity", "reflux_knob"],
            lambda values: values["distillate_purity"] - (1.0 - 0.25 / (1.0 + values["reflux_knob"])),
            metadata={"family": "process_response"},
        ),
        Equation(
            "recovery_response",
            "process_relation",
            ["component_recovery", "reflux_knob"],
            lambda values: values["component_recovery"] - (1.0 - 0.4 / (1.0 + values["reflux_knob"])),
            metadata={"family": "process_response"},
        ),
    ]
    system = EquationSystem(
        variables=variables,
        equations=equations,
        metadata={"model": "specification_closure_motif"},
    )
    return _maybe_obfuscate(system, obfuscate)


def build_soec_electrochemical_motif(*, obfuscate: bool = False) -> EquationSystem:
    variables = [
        Variable("current_density", "current_density", bounds=(0.0, 2.0), scale=1.0, initial_value=1.0),
        Variable("cell_voltage", "cell_voltage", bounds=(0.8, 2.0), scale=1.2, initial_value=1.35),
        Variable("nernst_voltage", "nernst_potential", bounds=(0.8, 1.5), scale=1.1, initial_value=1.2),
        Variable("activation_overpotential", "overpotential", bounds=(0.0, 0.5), scale=0.1, initial_value=0.1),
        Variable("ohmic_loss", "overpotential", bounds=(0.0, 0.5), scale=0.1, initial_value=0.05),
        Variable("water_utilization", "water_utilization", bounds=(0.0, 1.0), scale=1.0, initial_value=0.7),
        Variable("hydrogen_production_rate", "production_rate", bounds=(0.0, 100.0), scale=10.0, initial_value=10.0),
        Variable("cell_temperature", "temperature", bounds=(700.0, 1000.0), scale=850.0, initial_value=850.0),
        Variable("heat_duty", "heat_duty", bounds=(-1000000.0, 1000000.0), scale=100000.0, initial_value=0.0),
    ]
    equations = [
        Equation(
            "current_voltage_relation",
            "current_voltage_relation",
            ["cell_voltage", "nernst_voltage", "activation_overpotential", "ohmic_loss"],
            lambda values: values["cell_voltage"]
            - values["nernst_voltage"]
            - values["activation_overpotential"]
            - values["ohmic_loss"],
            metadata={"family": "current_voltage_relation", "functional_hint": "iv_relation"},
        ),
        Equation(
            "activation_overpotential_law",
            "electrochemical_constitutive",
            ["activation_overpotential", "current_density"],
            lambda values: values["activation_overpotential"] - 0.1 * values["current_density"],
            metadata={"family": "activation_overpotential"},
        ),
        Equation(
            "ohmic_loss_law",
            "electrochemical_constitutive",
            ["ohmic_loss", "current_density"],
            lambda values: values["ohmic_loss"] - 0.05 * values["current_density"],
            metadata={"family": "ohmic_loss"},
        ),
        Equation(
            "hydrogen_generation",
            "source_generation",
            ["hydrogen_production_rate", "current_density"],
            lambda values: values["hydrogen_production_rate"] - 10.0 * values["current_density"],
            metadata={"family": "hydrogen_generation"},
        ),
        Equation(
            "water_utilization_closure",
            "utilization_closure",
            ["water_utilization", "current_density"],
            lambda values: values["water_utilization"] - 0.7 * values["current_density"],
            metadata={"family": "water_utilization_closure"},
        ),
        Equation(
            "water_to_hydrogen_closure",
            "utilization_closure",
            ["water_utilization", "hydrogen_production_rate"],
            lambda values: 10.0 * values["water_utilization"] - 0.7 * values["hydrogen_production_rate"],
            metadata={"family": "water_utilization_closure"},
        ),
        Equation(
            "cell_energy_balance",
            "energy_balance",
            ["heat_duty", "cell_temperature", "current_density"],
            lambda values: values["heat_duty"] - 1000.0 * (values["cell_temperature"] - 800.0) + 50000.0 * values["current_density"],
            metadata={"family": "cell_energy_balance"},
        ),
        Equation(
            "heat_removal_closure",
            "heat_transfer",
            ["heat_duty", "cell_voltage", "current_density"],
            lambda values: values["heat_duty"] - 50000.0 * ((values["current_density"] * values["cell_voltage"] / 1.35) - 1.0),
            metadata={"family": "heat_transfer"},
        ),
    ]
    system = EquationSystem(
        variables=variables,
        equations=equations,
        metadata={"model": "soec_electrochemical_motif"},
    )
    return _maybe_obfuscate(system, obfuscate)


def level1_role_coverage_builders() -> dict[str, Callable[..., EquationSystem]]:
    return {
        "energy_heat_transfer": build_energy_heat_transfer_motif,
        "reaction_kinetics": build_reaction_kinetics_motif,
        "pressure_flow": build_pressure_flow_motif,
        "specification_closure": build_specification_closure_motif,
        "soec_electrochemical": build_soec_electrochemical_motif,
    }
