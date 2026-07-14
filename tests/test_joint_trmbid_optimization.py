from __future__ import annotations

import pytest

from src.discovery.constrained_path_optimization import PairCostSchedule, optimize_paths_joint_trmbid
from src.models.heat_integrated_blocks import build_heat_integrated_two_block
from src.models.level1_executable_blocks import level1_executable_block_builders
from src.models.recycle_blocks import build_mixer_splitter_recycle_block
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


EXPECTED_LEVEL1_PATHS = {
    "heat_exchanger": ("Q", "heat_transfer_closure"),
    "cstr": ("X", "arrhenius_rate_law"),
    "pressure_flow": ("F", "valve_pressure_flow"),
    "specification": ("reflux_ratio", "purity_specification"),
}


def _expected_names(system, variable_name: str, equation_name: str) -> tuple[str, str]:
    variable_map = system.metadata.get("variable_name_map", {})
    equation_map = system.metadata.get("equation_name_map", {})
    return variable_map.get(variable_name, variable_name), equation_map.get(equation_name, equation_name)


def _assert_assignment_is_joint_inner_matching(system, path) -> None:
    inner_equations = set(system.get_equation_names()).difference(path.R)
    inner_variables = set(system.get_variable_names()).difference(path.T)
    assert set(path.M) == inner_equations
    assert set(path.M.values()) == inner_variables
    assert path.diagnostics["selection_method"] == "joint_trm_milp_with_posthoc_analysis"
    assert path.diagnostics["matching_success"]
    assert path.diagnostics["square_inner_system"]
    assert path.diagnostics["joint_assignment_edge_count"] == len(inner_equations)
    assert "joint_objective_terms" in path.diagnostics
    assert "closure_role_cost" in path.diagnostics["joint_objective_terms"]
    assert "coordination_role_cost" in path.diagnostics["joint_objective_terms"]
    assert all("diagnostic" not in key for key in path.diagnostics["joint_objective_terms"])
    assert all("initialization" not in key for key in path.diagnostics["joint_objective_terms"])
    assert "diagnostic_summary" in path.diagnostics


def test_joint_trmbid_recovers_level1_semantic_paths():
    for block_name, builder in level1_executable_block_builders().items():
        system = builder(obfuscate=False)
        paths = optimize_paths_joint_trmbid(system, top_k=3, max_outer_dim=1, time_limit=5)
        expected_T, expected_R = EXPECTED_LEVEL1_PATHS[block_name]
        assert paths, block_name
        assert paths[0].T == [expected_T]
        assert paths[0].R == [expected_R]
        _assert_assignment_is_joint_inner_matching(system, paths[0])


def test_joint_trmbid_recovers_level1_neutral_paths():
    for block_name, builder in level1_executable_block_builders().items():
        system = builder(obfuscate=True)
        paths = optimize_paths_joint_trmbid(system, top_k=3, max_outer_dim=1, time_limit=5)
        expected_T, expected_R = _expected_names(system, *EXPECTED_LEVEL1_PATHS[block_name])
        assert paths, block_name
        assert paths[0].T == [expected_T]
        assert paths[0].R == [expected_R]
        _assert_assignment_is_joint_inner_matching(system, paths[0])


def test_joint_trmbid_recovers_coupled_process_closures():
    recycle_system = build_mixer_splitter_recycle_block(obfuscate=True)
    recycle_path = optimize_paths_joint_trmbid(recycle_system, top_k=2, max_outer_dim=1, time_limit=5)[0]
    assert recycle_path.R == [recycle_system.metadata["expected_recycle_closure"]]
    assert recycle_path.T[0] in recycle_system.metadata["expected_recycle_variables"]
    _assert_assignment_is_joint_inner_matching(recycle_system, recycle_path)

    heat_system = build_heat_integrated_two_block(obfuscate=True)
    heat_path = optimize_paths_joint_trmbid(heat_system, top_k=2, max_outer_dim=1, time_limit=5)[0]
    assert heat_path.T == [heat_system.metadata["expected_coordination_variable"]]
    assert heat_path.R == [heat_system.metadata["expected_closure_residual"]]
    _assert_assignment_is_joint_inner_matching(heat_system, heat_path)


def test_joint_trmbid_selected_paths_execute_on_representative_coupled_blocks():
    for system in [build_mixer_splitter_recycle_block(), build_heat_integrated_two_block()]:
        path = optimize_paths_joint_trmbid(system, top_k=1, max_outer_dim=1, time_limit=5)[0]
        result = solve_path(system, path, max_nfev=100, enable_grid_search=True)
        assert result["success"], (path.T, path.R, result["failure_reason"])
        full = solve_full_eo(system, result["values"], max_nfev=100)
        assert full["success"], (path.T, path.R, full["failure_reason"])
        assert full["iterations"] <= 3


def test_joint_trmbid_accepts_order_preserving_pair_cost_schedule():
    schedule = PairCostSchedule(
        recycle_equality=-0.75,
        allocation_normalization=0.25,
        state_profile_normalization=0.8,
        other=3.0,
        local_constitutive=3.5,
        specification_controlled=5.5,
    )
    system = build_mixer_splitter_recycle_block(obfuscate=True)
    path = optimize_paths_joint_trmbid(
        system,
        top_k=1,
        max_outer_dim=1,
        time_limit=5,
        pair_costs=schedule,
    )[0]
    assert path.R == [system.metadata["expected_recycle_closure"]]
    assert path.T[0] in system.metadata["expected_recycle_variables"]
    assert path.diagnostics["pair_cost_schedule"] == schedule.as_dict()


def test_pair_cost_schedule_rejects_reordered_categories():
    with pytest.raises(ValueError, match="compatibility ordering"):
        PairCostSchedule(other=5.0, local_constitutive=4.0)
