from __future__ import annotations

from src.core import Equation, EquationSystem, Variable
from src.models.role_motif_generator import obfuscate_system


def build_heat_integrated_two_block(
    *,
    source_temperature: float = 420.0,
    sink_temperature: float = 360.0,
    ua: float = 1000.0,
    obfuscate: bool = False,
) -> EquationSystem:
    if source_temperature <= sink_temperature:
        raise ValueError("source_temperature must exceed sink_temperature.")
    if ua <= 0.0:
        raise ValueError("ua must be positive.")
    cp_source = 145.0
    cp_sink = 185.0
    q_link = ua * (source_temperature - sink_temperature)
    h_source = cp_source * source_temperature
    h_sink = cp_sink * sink_temperature
    source_in_enthalpy = h_source + q_link
    sink_in_enthalpy = h_sink - q_link
    variables = [
        Variable("T_source_out", "temperature", bounds=(300.0, 650.0), scale=450.0, initial_value=source_temperature - 10.0),
        Variable("T_sink_out", "temperature", bounds=(280.0, 550.0), scale=400.0, initial_value=sink_temperature + 10.0),
        Variable("h_source_out", "enthalpy", bounds=(0.0, 200000.0), scale=60000.0, initial_value=h_source),
        Variable("h_sink_out", "enthalpy", bounds=(0.0, 200000.0), scale=70000.0, initial_value=h_sink),
        Variable("Q_link", "heat_duty", bounds=(-1000000.0, 1000000.0), scale=100000.0, initial_value=q_link * 0.85),
    ]
    equations = [
        Equation(
            "source_enthalpy_relation",
            "property_relation",
            ["h_source_out", "T_source_out"],
            lambda values, cp_source=cp_source: values["h_source_out"] - cp_source * values["T_source_out"],
        ),
        Equation(
            "sink_enthalpy_relation",
            "property_relation",
            ["h_sink_out", "T_sink_out"],
            lambda values, cp_sink=cp_sink: values["h_sink_out"] - cp_sink * values["T_sink_out"],
        ),
        Equation(
            "source_block_energy",
            "energy_balance",
            ["Q_link", "h_source_out"],
            lambda values, source_in_enthalpy=source_in_enthalpy: values["Q_link"] + values["h_source_out"] - source_in_enthalpy,
        ),
        Equation(
            "sink_block_energy",
            "energy_balance",
            ["Q_link", "h_sink_out"],
            lambda values, sink_in_enthalpy=sink_in_enthalpy: values["h_sink_out"] - sink_in_enthalpy - values["Q_link"],
        ),
        Equation(
            "heat_integration_closure",
            "heat_transfer",
            ["Q_link", "T_source_out", "T_sink_out"],
            lambda values, ua=ua: values["Q_link"] - ua * (values["T_source_out"] - values["T_sink_out"]),
        ),
    ]
    reference_values = {
        "T_source_out": source_temperature,
        "T_sink_out": sink_temperature,
        "h_source_out": h_source,
        "h_sink_out": h_sink,
        "Q_link": q_link,
    }
    system = EquationSystem(
        variables=variables,
        equations=equations,
        parameters={"ua": ua, "source_temperature": source_temperature, "sink_temperature": sink_temperature},
        metadata={
            "model": "heat_integrated_two_block",
            "reference_values": reference_values,
            "expected_coordination_variable": "Q_link",
            "expected_closure_residual": "heat_integration_closure",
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
    obfuscated.metadata["expected_coordination_variable"] = variable_map["Q_link"]
    obfuscated.metadata["expected_closure_residual"] = equation_map["heat_integration_closure"]
    obfuscated.metadata["source_model"] = "heat_integrated_two_block"
    obfuscated.parameters.update(dict(system.parameters))
    return obfuscated


def heat_integrated_reference_values(system: EquationSystem) -> dict[str, float]:
    reference = system.metadata.get("reference_values")
    if not reference:
        raise ValueError("System does not carry reference values.")
    return {name: float(value) for name, value in reference.items()}
