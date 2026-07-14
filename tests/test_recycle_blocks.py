from __future__ import annotations

import numpy as np

from src.discovery.constrained_path_optimization import optimize_paths_joint_binary
from src.discovery.role_inference import (
    BOUNDED_ALLOCATION_SCALAR,
    EQUALITY_CLOSURE,
    KINETIC_EQUATION,
    NORMALIZATION_CLOSURE,
    REACTION_EXTENT_VARIABLE,
    REACTION_RATE_VARIABLE,
    RECYCLE_EQUALITY_MEMBER,
    infer_roles,
)
from src.models.recycle_blocks import (
    build_mixer_splitter_recycle_block,
    build_reactor_separator_recycle_block,
    mixer_splitter_recycle_reference_values,
    reactor_separator_recycle_reference_values,
)
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


def test_mixer_splitter_recycle_reference_solution_is_square_and_residual_free():
    system = build_mixer_splitter_recycle_block()
    assert len(system.variables) == len(system.equations)
    reference = mixer_splitter_recycle_reference_values(system)
    assert np.linalg.norm(system.evaluate_residual_vector(reference)) < 1e-10


def test_mixer_splitter_recycle_roles_are_inferred_under_neutral_names():
    system = build_mixer_splitter_recycle_block(obfuscate=True)
    roles = infer_roles(system)
    recycle_variables = system.metadata["expected_recycle_variables"]
    recycle_closure = system.metadata["expected_recycle_closure"]
    assert roles.has_equation_role(recycle_closure, EQUALITY_CLOSURE)
    assert all(roles.has_variable_role(name, RECYCLE_EQUALITY_MEMBER) for name in recycle_variables)


def test_mixer_splitter_recycle_joint_binary_selector_recovers_recycle_closure():
    for obfuscate in [False, True]:
        system = build_mixer_splitter_recycle_block(obfuscate=obfuscate)
        paths = optimize_paths_joint_binary(system, top_k=3, max_outer_dim=1)
        assert paths
        top = paths[0]
        assert top.R == [system.metadata["expected_recycle_closure"]]
        assert top.T[0] in system.metadata["expected_recycle_variables"]


def test_mixer_splitter_recycle_selected_path_executes():
    for obfuscate in [False, True]:
        system = build_mixer_splitter_recycle_block(obfuscate=obfuscate)
        path = optimize_paths_joint_binary(system, top_k=1, max_outer_dim=1)[0]
        result = solve_path(system, path, max_nfev=80, enable_grid_search=True)
        assert result["success"], (obfuscate, path.T, path.R, result["failure_reason"])
        full = solve_full_eo(system, result["values"], max_nfev=80)
        assert full["success"], (obfuscate, path.T, path.R, full["failure_reason"])
        assert full["iterations"] <= 3


def test_reactor_separator_recycle_reference_solution_is_square_and_residual_free():
    system = build_reactor_separator_recycle_block()
    assert len(system.variables) == len(system.equations)
    assert len(system.variables) == 19
    reference = reactor_separator_recycle_reference_values(system)
    assert np.linalg.norm(system.evaluate_residual_vector(reference)) < 1e-10


def test_reactor_separator_recycle_roles_cover_reaction_phase_and_recycle():
    system = build_reactor_separator_recycle_block()
    roles = infer_roles(system)
    assert roles.has_equation_role(system.metadata["expected_recycle_closure"], EQUALITY_CLOSURE)
    assert all(roles.has_variable_role(name, RECYCLE_EQUALITY_MEMBER) for name in system.metadata["expected_recycle_variables"])
    assert roles.has_variable_role(system.metadata["expected_conversion_variable"], REACTION_EXTENT_VARIABLE)
    assert roles.has_variable_role("r_A", REACTION_RATE_VARIABLE)
    assert roles.has_equation_role(system.metadata["expected_kinetic_closure"], KINETIC_EQUATION)
    assert roles.has_variable_role(system.metadata["expected_phase_split_variable"], BOUNDED_ALLOCATION_SCALAR)
    assert all(roles.has_equation_role(name, NORMALIZATION_CLOSURE) for name in system.metadata["expected_phase_closures"])


def test_reactor_separator_recycle_neutral_roles_recover_recycle_and_phase_split():
    system = build_reactor_separator_recycle_block(obfuscate=True)
    roles = infer_roles(system)
    assert roles.has_equation_role(system.metadata["expected_recycle_closure"], EQUALITY_CLOSURE)
    assert all(roles.has_variable_role(name, RECYCLE_EQUALITY_MEMBER) for name in system.metadata["expected_recycle_variables"])
    assert roles.has_variable_role(system.metadata["expected_phase_split_variable"], BOUNDED_ALLOCATION_SCALAR)
    assert all(roles.has_equation_role(name, NORMALIZATION_CLOSURE) for name in system.metadata["expected_phase_closures"])


def test_reactor_separator_recycle_joint_binary_finds_representative_path_family():
    system = build_reactor_separator_recycle_block()
    paths = optimize_paths_joint_binary(system, top_k=8, max_outer_dim=1, max_iterations=100)
    assert paths
    has_phase = any(system.metadata["expected_phase_split_variable"] in path.T and bool(set(system.metadata["expected_phase_closures"]).intersection(path.R)) for path in paths[:3])
    has_recycle = any(system.metadata["expected_recycle_closure"] in path.R and bool(set(system.metadata["expected_recycle_variables"]).intersection(path.T)) for path in paths[:5])
    has_reaction = any(path.T == [system.metadata["expected_conversion_variable"]] and path.R == [system.metadata["expected_kinetic_closure"]] for path in paths[:8])
    assert has_phase
    assert has_recycle
    assert has_reaction


def test_reactor_separator_recycle_representative_paths_execute():
    system = build_reactor_separator_recycle_block()
    paths = optimize_paths_joint_binary(system, top_k=8, max_outer_dim=1, max_iterations=100)
    representative_paths = [
        next(path for path in paths if system.metadata["expected_phase_split_variable"] in path.T and bool(set(system.metadata["expected_phase_closures"]).intersection(path.R))),
        next(path for path in paths if system.metadata["expected_recycle_closure"] in path.R and bool(set(system.metadata["expected_recycle_variables"]).intersection(path.T))),
        next(path for path in paths if path.T == [system.metadata["expected_conversion_variable"]] and path.R == [system.metadata["expected_kinetic_closure"]]),
    ]
    for path in representative_paths:
        result = solve_path(system, path, max_nfev=120, enable_grid_search=True)
        assert result["success"], (path.T, path.R, result["failure_reason"])
        full = solve_full_eo(system, result["values"], max_nfev=120)
        assert full["success"], (path.T, path.R, full["failure_reason"])
        assert full["iterations"] <= 3
