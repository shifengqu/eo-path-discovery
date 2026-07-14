from __future__ import annotations

from src.discovery.role_inference import (
    ENERGY_BALANCE_EQUATION,
    ENTHALPY_OR_ENERGY_STATE,
    FLOW_VARIABLE,
    HEAT_DUTY_VARIABLE,
    HEAT_TRANSFER_EQUATION,
    KINETIC_EQUATION,
    PRESSURE_FLOW_RELATION,
    PRESSURE_VARIABLE,
    REACTION_EXTENT_VARIABLE,
    REACTION_RATE_VARIABLE,
    SPECIFICATION_CLOSURE,
    infer_roles,
)
from src.discovery.functional_roles import (
    ALLOCATION_OR_SPLIT_LIKE,
    DRIVING_FORCE_LIKE,
    EXTENT_OR_CONVERSION_LIKE,
    INTERFACE_COUPLING_LIKE,
    SPECIFICATION_OR_CONTROL_LIKE,
    STATE_LIKE,
    THROUGHPUT_OR_FLUX_LIKE,
)
from src.models.role_coverage_generator import build_soec_electrochemical_motif
from src.models.role_coverage_generator import level1_role_coverage_builders


EXPECTED_ROLES = {
    "energy_heat_transfer": [
        ("variable", HEAT_DUTY_VARIABLE),
        ("variable", ENTHALPY_OR_ENERGY_STATE),
        ("equation", ENERGY_BALANCE_EQUATION),
        ("equation", HEAT_TRANSFER_EQUATION),
    ],
    "reaction_kinetics": [
        ("variable", REACTION_RATE_VARIABLE),
        ("variable", REACTION_EXTENT_VARIABLE),
        ("equation", KINETIC_EQUATION),
    ],
    "pressure_flow": [
        ("variable", PRESSURE_VARIABLE),
        ("variable", FLOW_VARIABLE),
        ("equation", PRESSURE_FLOW_RELATION),
    ],
    "specification_closure": [
        ("equation", SPECIFICATION_CLOSURE),
    ],
    "soec_electrochemical": [
        ("variable", HEAT_DUTY_VARIABLE),
        ("equation", ENERGY_BALANCE_EQUATION),
    ],
}


def _hits(result, object_type: str, role: str) -> list[str]:
    if object_type == "variable":
        return result.variables_with_role(role)
    return result.equations_with_role(role)


def test_level1_role_coverage_detects_semantic_motifs():
    for motif_name, builder in level1_role_coverage_builders().items():
        result = infer_roles(builder(obfuscate=False))
        for object_type, role in EXPECTED_ROLES[motif_name]:
            assert _hits(result, object_type, role), (motif_name, object_type, role)


def test_level1_role_coverage_detects_neutral_name_motifs():
    for motif_name, builder in level1_role_coverage_builders().items():
        result = infer_roles(builder(obfuscate=True))
        for object_type, role in EXPECTED_ROLES[motif_name]:
            assert _hits(result, object_type, role), (motif_name, object_type, role)


def test_soec_motif_infers_physical_functional_roles():
    result = infer_roles(build_soec_electrochemical_motif(obfuscate=False))
    assert result.has_variable_functional_role("current_density", THROUGHPUT_OR_FLUX_LIKE)
    assert result.has_variable_functional_role("current_density", SPECIFICATION_OR_CONTROL_LIKE)
    assert result.has_variable_functional_role("cell_voltage", DRIVING_FORCE_LIKE)
    assert result.has_variable_functional_role("water_utilization", ALLOCATION_OR_SPLIT_LIKE)
    assert result.has_variable_functional_role("water_utilization", EXTENT_OR_CONVERSION_LIKE)
    assert result.has_variable_functional_role("cell_temperature", STATE_LIKE)
    assert result.has_variable_functional_role("heat_duty", INTERFACE_COUPLING_LIKE)


def test_functional_role_records_include_objects_without_legacy_roles():
    result = infer_roles(build_soec_electrochemical_motif(obfuscate=False))
    records = {(record["object_type"], record["name"]): record for record in result.to_records()}
    current_record = records[("variable", "current_density")]
    voltage_record = records[("variable", "cell_voltage")]
    assert THROUGHPUT_OR_FLUX_LIKE in current_record["functional_roles"]
    assert SPECIFICATION_OR_CONTROL_LIKE in current_record["functional_roles"]
    assert DRIVING_FORCE_LIKE in voltage_record["functional_roles"]
    assert "optional_domain_label" not in current_record


def test_soec_obfuscated_motif_keeps_functional_role_signal():
    result = infer_roles(build_soec_electrochemical_motif(obfuscate=True))
    assert result.variables_with_functional_role(THROUGHPUT_OR_FLUX_LIKE, min_score=0.7)
    assert result.variables_with_functional_role(ALLOCATION_OR_SPLIT_LIKE, min_score=0.8)
    assert result.variables_with_functional_role(INTERFACE_COUPLING_LIKE, min_score=0.8)
