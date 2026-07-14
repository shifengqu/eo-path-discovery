from __future__ import annotations

from src.discovery.constrained_path_optimization import optimize_paths_joint_binary
from src.models.level1_executable_blocks import level1_executable_block_builders


EXPECTED_PATHS = {
    "heat_exchanger": ("Q", "heat_transfer_closure"),
    "cstr": ("X", "arrhenius_rate_law"),
    "pressure_flow": ("F", "valve_pressure_flow"),
    "specification": ("reflux_ratio", "purity_specification"),
}


def _expected_names(system, variable_name: str, equation_name: str) -> tuple[str, str]:
    variable_map = system.metadata.get("variable_name_map", {})
    equation_map = system.metadata.get("equation_name_map", {})
    return variable_map.get(variable_name, variable_name), equation_map.get(equation_name, equation_name)


def test_joint_binary_selector_recovers_semantic_level1_paths():
    for block_name, builder in level1_executable_block_builders().items():
        system = builder(obfuscate=False)
        paths = optimize_paths_joint_binary(system, top_k=3, max_outer_dim=1)
        expected_T, expected_R = EXPECTED_PATHS[block_name]
        assert paths, block_name
        assert paths[0].T == [expected_T]
        assert paths[0].R == [expected_R]
        assert paths[0].diagnostics["selection_method"] == "joint_binary_tr_milp"
        assert paths[0].diagnostics["matching_success"]
        assert paths[0].diagnostics["square_inner_system"]


def test_joint_binary_selector_recovers_neutral_level1_paths():
    for block_name, builder in level1_executable_block_builders().items():
        system = builder(obfuscate=True)
        paths = optimize_paths_joint_binary(system, top_k=3, max_outer_dim=1)
        expected_T, expected_R = _expected_names(system, *EXPECTED_PATHS[block_name])
        assert paths, block_name
        assert paths[0].T == [expected_T]
        assert paths[0].R == [expected_R]
        assert paths[0].diagnostics["selection_method"] == "joint_binary_tr_milp"
        assert paths[0].diagnostics["matching_success"]
        assert paths[0].diagnostics["square_inner_system"]
