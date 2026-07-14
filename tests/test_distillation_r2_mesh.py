from __future__ import annotations

import numpy as np

from src.discovery.bp_equivalence import check_bp_equivalence
from src.discovery.constrained_path_optimization import optimize_profile_paths_constrained
from src.discovery.role_inference import ENERGY_BALANCE_EQUATION, ENTHALPY_OR_ENERGY_STATE, HEAT_DUTY_VARIABLE, HEAT_TRANSFER_EQUATION, infer_roles
from src.models.distillation_r2_mesh import (
    build_r2_mesh_distillation_column,
    condenser_duty_name,
    generate_r2_mesh_case,
    liquid_enthalpy_name,
    r2_reference_oracle_solution,
    r2_reference_solution_values,
    reboiler_duty_name,
    vapor_enthalpy_name,
)
from src.solvers.full_eo_solver import solve_full_eo


def test_r2_mesh_distillation_is_square_and_reference_residual_free():
    case = generate_r2_mesh_case(n_stages=4, n_components=3, seed=6201)
    system = build_r2_mesh_distillation_column(case)
    expected_size = case["N_stages"] * (2 * case["N_components"] + 5) + 2
    assert len(system.variables) == len(system.equations)
    assert len(system.variables) == expected_size
    values = r2_reference_solution_values(case)
    assert np.linalg.norm(system.evaluate_residual_vector(values)) < 1e-10
    assert np.ptp(case["T_true"]) > 10.0
    assert case["realism_features"]["energy_balances"]
    assert case["realism_features"]["variable_internal_flows"]
    assert case["realism_features"]["condenser_reboiler_duties"]


def test_r2_mesh_role_inference_covers_energy_enthalpy_and_duties():
    case = generate_r2_mesh_case(n_stages=4, n_components=3, seed=6202)
    system = build_r2_mesh_distillation_column(case)
    roles = infer_roles(system)
    assert roles.has_variable_role(condenser_duty_name(), HEAT_DUTY_VARIABLE)
    assert roles.has_variable_role(reboiler_duty_name(), HEAT_DUTY_VARIABLE)
    assert roles.has_equation_role("condenser_duty_relation", HEAT_TRANSFER_EQUATION)
    assert roles.has_equation_role("reboiler_duty_relation", HEAT_TRANSFER_EQUATION)
    for j in range(case["N_stages"]):
        assert roles.has_variable_role(liquid_enthalpy_name(j), ENTHALPY_OR_ENERGY_STATE)
        assert roles.has_variable_role(vapor_enthalpy_name(j), ENTHALPY_OR_ENERGY_STATE)
        assert roles.has_equation_role(f"energy_balance_{j + 1}", ENERGY_BALANCE_EQUATION)


def test_r2_mesh_profile_optimizer_recovers_bp_like_path():
    case = generate_r2_mesh_case(n_stages=4, n_components=3, seed=6203)
    system = build_r2_mesh_distillation_column(case)
    paths = optimize_profile_paths_constrained(system, top_k=3, max_pairs=80)
    assert paths
    top = paths[0]
    assert top.T == system.metadata["temperature_variables"]
    # Accepted R2 temperature-profile closure family: BP-like vapor normalization,
    # dew-like liquid normalization (structurally indistinguishable from vapor in
    # the metadata-free framing; ordering between the two is an execution/probing
    # question, not a discrete-structure one), or thermal energy-balance closure.
    accepted_closures = (
        system.metadata["vapor_normalization_equations"],
        system.metadata["liquid_normalization_equations"],
    )
    assert top.R in accepted_closures or all(system.equation(name).kind == "energy_balance" for name in top.R)
    bp_like = next((path for path in paths if path.R == system.metadata["vapor_normalization_equations"]), None)
    assert bp_like is not None
    check = check_bp_equivalence(
        system,
        bp_like,
        r2_reference_oracle_solution(case),
        solve=True,
        tol_T=5e-3,
        tol_residual=1e-5,
    )
    assert check["bp_equivalent"], check.get("failure_reason")


def test_r2_mesh_default_full_eo_solve_reaches_model_tolerance():
    case = generate_r2_mesh_case(n_stages=4, n_components=3, seed=6204)
    system = build_r2_mesh_distillation_column(case)
    result = solve_full_eo(system, system.default_initial_values(), max_nfev=300)
    assert result["success"], result["failure_reason"]
    assert result["final_residual_norm"] < system.metadata["full_eo_residual_tol"]
