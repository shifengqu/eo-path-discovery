from __future__ import annotations

import numpy as np

from src.discovery.constrained_path_optimization import optimize_paths_joint_binary
from src.discovery.role_inference import (
    NORMALIZATION_CLOSURE,
    NORMALIZED_DISTRIBUTION_MEMBER,
    PROPERTY_STATE_DRIVER,
    infer_roles,
)
from src.models.bubble_dew import bubble_dew_reference_values, generate_bubble_dew_cases
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


def _mapped_variable(system, name: str) -> str:
    return system.metadata.get("variable_name_map", {}).get(name, name)


def _mapped_equation(system, name: str) -> str:
    return system.metadata.get("equation_name_map", {}).get(name, name)


def test_bubble_dew_cases_are_square_and_reference_residual_free():
    systems = generate_bubble_dew_cases(n_cases=4, seed=31)
    for system in systems:
        assert len(system.variables) == len(system.equations)
        assert len(system.variables) == system.parameters["Nc"] + 1
        reference = bubble_dew_reference_values(system)
        assert np.linalg.norm(system.evaluate_residual_vector(reference)) < 1e-10


def test_bubble_dew_roles_are_inferred_under_neutral_names():
    systems = generate_bubble_dew_cases(n_cases=2, seed=32, obfuscate=True)
    for system in systems:
        roles = infer_roles(system)
        assert roles.has_variable_role(_mapped_variable(system, "T"), PROPERTY_STATE_DRIVER)
        calculation_type = system.metadata["source_model"].replace("_point_block", "")
        if calculation_type == "bubble":
            assert roles.has_equation_role(_mapped_equation(system, "vapor_normalization"), NORMALIZATION_CLOSURE)
            assert roles.has_variable_role(_mapped_variable(system, "y_0"), NORMALIZED_DISTRIBUTION_MEMBER)
        else:
            assert roles.has_equation_role(_mapped_equation(system, "liquid_normalization"), NORMALIZATION_CLOSURE)
            assert roles.has_variable_role(_mapped_variable(system, "x_0"), NORMALIZED_DISTRIBUTION_MEMBER)


def test_bubble_dew_joint_binary_selector_recovers_temperature_normalization_path():
    for obfuscate in [False, True]:
        systems = generate_bubble_dew_cases(n_cases=4, seed=33, obfuscate=obfuscate)
        for system in systems:
            paths = optimize_paths_joint_binary(system, top_k=3, max_outer_dim=1)
            assert paths
            assert paths[0].T == [_mapped_variable(system, "T")]
            expected_residual = "vapor_normalization" if system.metadata.get("calculation_type") == "bubble" or system.metadata.get("source_model") == "bubble_point_block" else "liquid_normalization"
            assert paths[0].R == [_mapped_equation(system, expected_residual)]


def test_bubble_dew_selected_paths_execute_for_semantic_and_neutral_cases():
    for obfuscate in [False, True]:
        systems = generate_bubble_dew_cases(n_cases=4, seed=34, obfuscate=obfuscate)
        for system in systems:
            path = optimize_paths_joint_binary(system, top_k=1, max_outer_dim=1)[0]
            result = solve_path(system, path, max_nfev=120, enable_grid_search=True)
            assert result["success"], (obfuscate, path.T, path.R, result["failure_reason"])
            full = solve_full_eo(system, result["values"], max_nfev=80)
            assert full["success"], (obfuscate, path.T, path.R, full["failure_reason"])
            assert full["iterations"] <= 3
