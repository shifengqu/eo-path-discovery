from __future__ import annotations

import numpy as np

from src.discovery.constrained_path_optimization import optimize_paths_joint_binary
from src.discovery.role_inference import HEAT_DUTY_VARIABLE, HEAT_TRANSFER_EQUATION, infer_roles
from src.models.heat_integrated_blocks import build_heat_integrated_two_block, heat_integrated_reference_values
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


def test_heat_integrated_two_block_reference_solution_is_square_and_residual_free():
    system = build_heat_integrated_two_block()
    assert len(system.variables) == len(system.equations)
    reference = heat_integrated_reference_values(system)
    assert np.linalg.norm(system.evaluate_residual_vector(reference)) < 1e-10


def test_heat_integrated_two_block_roles_are_inferred_under_neutral_names():
    system = build_heat_integrated_two_block(obfuscate=True)
    roles = infer_roles(system)
    assert roles.has_variable_role(system.metadata["expected_coordination_variable"], HEAT_DUTY_VARIABLE)
    assert roles.has_equation_role(system.metadata["expected_closure_residual"], HEAT_TRANSFER_EQUATION)


def test_heat_integrated_two_block_joint_binary_selector_recovers_heat_integration_path():
    for obfuscate in [False, True]:
        system = build_heat_integrated_two_block(obfuscate=obfuscate)
        paths = optimize_paths_joint_binary(system, top_k=3, max_outer_dim=1)
        assert paths
        assert paths[0].T == [system.metadata["expected_coordination_variable"]]
        assert paths[0].R == [system.metadata["expected_closure_residual"]]


def test_heat_integrated_two_block_selected_path_executes():
    for obfuscate in [False, True]:
        system = build_heat_integrated_two_block(obfuscate=obfuscate)
        path = optimize_paths_joint_binary(system, top_k=1, max_outer_dim=1)[0]
        result = solve_path(system, path, max_nfev=100, enable_grid_search=True)
        assert result["success"], (obfuscate, path.T, path.R, result["failure_reason"])
        full = solve_full_eo(system, result["values"], max_nfev=80)
        assert full["success"], (obfuscate, path.T, path.R, full["failure_reason"])
        assert full["iterations"] <= 3
