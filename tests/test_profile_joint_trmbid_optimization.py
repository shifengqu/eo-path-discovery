from __future__ import annotations

from src.discovery.bp_equivalence import check_bp_equivalence, is_bubble_closure_profile, is_temperature_profile_path
from src.discovery.constrained_path_optimization import optimize_profile_paths_joint_trmbid
from src.models.distillation_r1_cmo import build_r1_cmo_distillation_column, generate_r1_cmo_realistic_case
from src.models.distillation_r2_mesh import build_r2_mesh_distillation_column, generate_r2_mesh_case, r2_reference_oracle_solution
from src.solvers.manual_r1_bp import solve_manual_r1_bp


def _assert_profile_joint_assignment(system, path) -> None:
    inner_equations = set(system.get_equation_names()).difference(path.R)
    inner_variables = set(system.get_variable_names()).difference(path.T)
    assert set(path.M) == inner_equations
    assert set(path.M.values()) == inner_variables
    assert path.diagnostics["selection_method"] == "profile_joint_trm_milp_with_posthoc_analysis"
    assert path.diagnostics["matching_success"]
    assert path.diagnostics["square_inner_system"]
    assert path.diagnostics["profile_joint_assignment_edge_count"] == len(inner_equations)
    assert all("diagnostic" not in key for key in path.diagnostics["profile_joint_objective_terms"])
    assert all("initialization" not in key for key in path.diagnostics["profile_joint_objective_terms"])


def _is_thermal_profile_path(system, path) -> bool:
    return is_temperature_profile_path(system, path) and all(system.equation(name).kind == "energy_balance" for name in path.R)


def test_profile_joint_trmbid_recovers_enhanced_r1_bp_path():
    case = generate_r1_cmo_realistic_case(n_stages=6, n_components=3, seed=4101)
    system = build_r1_cmo_distillation_column(case)
    paths = optimize_profile_paths_joint_trmbid(system, top_k=3, max_pairs=80, time_limit=10)
    assert paths
    top = paths[0]
    assert top.T == system.metadata["temperature_variables"]
    assert top.R == system.metadata["vapor_normalization_equations"]
    _assert_profile_joint_assignment(system, top)
    check = check_bp_equivalence(system, top, solve_manual_r1_bp(system), solve=True)
    assert check["bp_equivalent"], check.get("failure_reason")


def test_profile_joint_trmbid_recovers_r2_bp_and_thermal_path_family():
    case = generate_r2_mesh_case(n_stages=4, n_components=3, seed=6201)
    system = build_r2_mesh_distillation_column(case)
    paths = optimize_profile_paths_joint_trmbid(system, top_k=5, max_pairs=80, time_limit=10)
    assert paths
    assert any(_is_thermal_profile_path(system, path) for path in paths[:3])
    bp_like = next((path for path in paths if is_temperature_profile_path(system, path) and is_bubble_closure_profile(system, path)), None)
    assert bp_like is not None
    _assert_profile_joint_assignment(system, bp_like)
    check = check_bp_equivalence(
        system,
        bp_like,
        r2_reference_oracle_solution(case),
        solve=True,
        tol_T=5e-3,
        tol_residual=1e-5,
    )
    assert check["bp_equivalent"], check.get("failure_reason")
