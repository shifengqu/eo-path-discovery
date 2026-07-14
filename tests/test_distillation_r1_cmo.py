from __future__ import annotations

import numpy as np

from src.discovery.bp_equivalence import check_bp_equivalence
from src.discovery.constrained_path_optimization import optimize_profile_paths_constrained
from src.models.distillation_r1_cmo import (
    build_r1_cmo_distillation_column,
    generate_r1_cmo_case,
    generate_r1_cmo_realistic_case,
    r1_true_solution_values,
)
from src.solvers.manual_r1_bp import solve_manual_r1_bp


def test_r1_cmo_distillation_is_square_and_reference_residual_free():
    case = generate_r1_cmo_case(n_stages=4, n_components=3)
    system = build_r1_cmo_distillation_column(case)
    assert len(system.variables) == len(system.equations)
    assert len(system.variables) == case["N_stages"] * (2 * case["N_components"] + 1)
    values = r1_true_solution_values(case)
    assert np.linalg.norm(system.evaluate_residual_vector(values)) < 1e-10


def test_manual_r1_bp_oracle_solves_r1_case():
    case = generate_r1_cmo_case(n_stages=4, n_components=3)
    system = build_r1_cmo_distillation_column(case)
    result = solve_manual_r1_bp(system)
    assert result["success"], result["failure_reason"]
    assert result["residual_norm"] < 1e-8
    assert np.max(np.abs(result["T_bp"] - case["T_true"])) < 1e-6


def test_r1_profile_optimizer_recovers_bp_equivalent_path():
    case = generate_r1_cmo_case(n_stages=4, n_components=3)
    system = build_r1_cmo_distillation_column(case)
    oracle = solve_manual_r1_bp(system)
    paths = optimize_profile_paths_constrained(system, top_k=5)
    assert paths
    top = paths[0]
    assert top.T == system.metadata["temperature_variables"]
    assert top.R == system.metadata["vapor_normalization_equations"]
    check = check_bp_equivalence(system, top, oracle, solve=True)
    assert check["bp_equivalent"], check.get("failure_reason")


def test_enhanced_r1_case_has_nonflat_profiles_and_multiple_external_streams():
    case = generate_r1_cmo_realistic_case(n_stages=6, n_components=3, seed=41)
    system = build_r1_cmo_distillation_column(case)
    values = r1_true_solution_values(case)
    assert len(system.variables) == len(system.equations)
    assert np.linalg.norm(system.evaluate_residual_vector(values)) < 1e-10
    assert np.ptp(case["T_true"]) > 10.0
    assert np.std(case["L"]) > 1.0
    assert np.std(case["V"]) > 1.0
    assert int(np.sum(case["F"] > 1e-8)) >= 2
    assert int(np.sum(case["W_liq"] > 1e-8) + np.sum(case["W_vap"] > 1e-8)) >= 3


def test_enhanced_r1_profile_optimizer_recovers_bp_equivalent_path():
    case = generate_r1_cmo_realistic_case(n_stages=6, n_components=3, seed=42)
    system = build_r1_cmo_distillation_column(case)
    oracle = solve_manual_r1_bp(system)
    paths = optimize_profile_paths_constrained(system, top_k=3)
    assert paths
    assert paths[0].T == system.metadata["temperature_variables"]
    assert paths[0].R == system.metadata["vapor_normalization_equations"]
    check = check_bp_equivalence(system, paths[0], oracle, solve=True)
    assert check["bp_equivalent"], check.get("failure_reason")
    assert check["T_error_vs_oracle"] < 1e-6
