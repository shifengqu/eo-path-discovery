from __future__ import annotations

import numpy as np

from src.discovery.constrained_path_optimization import optimize_paths_joint_binary
from src.discovery.role_inference import (
    BOUNDED_ALLOCATION_SCALAR,
    ENERGY_BALANCE_EQUATION,
    NORMALIZATION_CLOSURE,
    NORMALIZED_DISTRIBUTION_MEMBER,
    PROPERTY_STATE_DRIVER,
    infer_roles,
)
from src.models.nonisothermal_flash import generate_nonisothermal_flash_cases, nonisothermal_flash_reference_values
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


def _source_name(system, name: str) -> str:
    return system.metadata.get("variable_name_map", {}).get(name, name)


def _source_equation(system, name: str) -> str:
    return system.metadata.get("equation_name_map", {}).get(name, name)


def test_nonisothermal_flash_reference_solution_is_square_and_residual_free():
    system = generate_nonisothermal_flash_cases(n_cases=1, seed=11)[0]
    assert len(system.variables) == len(system.equations)
    assert len(system.variables) == 2 * system.parameters["Nc"] + 2
    reference = nonisothermal_flash_reference_values(system)
    assert np.linalg.norm(system.evaluate_residual_vector(reference)) < 1e-10


def test_nonisothermal_flash_roles_are_inferred_under_neutral_names():
    system = generate_nonisothermal_flash_cases(n_cases=1, seed=12, obfuscate=True)[0]
    roles = infer_roles(system)
    assert roles.has_variable_role(_source_name(system, "beta"), BOUNDED_ALLOCATION_SCALAR)
    assert roles.has_variable_role(_source_name(system, "T"), PROPERTY_STATE_DRIVER)
    assert roles.has_equation_role(_source_equation(system, "energy_balance"), ENERGY_BALANCE_EQUATION)
    assert roles.has_equation_role(_source_equation(system, "vapor_normalization"), NORMALIZATION_CLOSURE)
    assert roles.has_variable_role(_source_name(system, "x_0"), NORMALIZED_DISTRIBUTION_MEMBER)


def test_nonisothermal_flash_joint_binary_path_family_includes_phase_and_energy_paths():
    system = generate_nonisothermal_flash_cases(n_cases=1, seed=13)[0]
    paths = optimize_paths_joint_binary(system, top_k=8, max_outer_dim=2)
    assert paths
    path_pairs = {(tuple(path.T), tuple(path.R)) for path in paths}
    assert (("beta",), ("vapor_normalization",)) in path_pairs or (("beta",), ("liquid_normalization",)) in path_pairs
    assert (("T",), ("energy_balance",)) in path_pairs


def test_nonisothermal_flash_selected_paths_execute_for_semantic_and_neutral_cases():
    for obfuscate in [False, True]:
        system = generate_nonisothermal_flash_cases(n_cases=1, seed=14, obfuscate=obfuscate)[0]
        paths = optimize_paths_joint_binary(system, top_k=4, max_outer_dim=2)
        assert paths
        for path in paths[:3]:
            result = solve_path(system, path, max_nfev=180, enable_grid_search=True)
            assert result["success"], (obfuscate, path.T, path.R, result["failure_reason"])
            full = solve_full_eo(system, result["values"], max_nfev=100)
            assert full["success"], (obfuscate, path.T, path.R, full["failure_reason"])
            assert full["iterations"] <= 3
