from __future__ import annotations

from pathlib import Path

from src.discovery.bp_equivalence import check_bp_equivalence
from src.discovery.constrained_path_optimization import optimize_paths_constrained, optimize_profile_paths_constrained
from src.discovery.rr_equivalence import check_rr_equivalence
from src.models.distillation_bp_synthetic import build_synthetic_distillation_column
from src.models.distillation_case_generator import generate_distillation_cases
from src.models.flash_constant_k import build_constant_k_flash
from src.solvers.manual_bp import solve_manual_bp
from src.solvers.manual_rr import solve_rachford_rice


def test_constrained_optimization_selects_rr_equivalent_flash_path():
    system = build_constant_k_flash([0.4, 0.6], [2.0, 0.5], formulation="both_norm_drop_last_balance")
    paths = optimize_paths_constrained(system, top_k=5, candidate_pool_size=20)
    assert paths
    assert paths[0].T == ["beta"]
    assert paths[0].R == ["vapor_normalization"]
    assert paths[0].diagnostics["selection_method"] == "physics_constrained_one_hot_milp"
    assert paths[0].diagnostics["milp_selected_by_solver"]

    oracle = solve_rachford_rice(system.parameters["z"], system.parameters["K"])
    check = check_rr_equivalence(system, paths[0], oracle)
    assert check["rr_equivalent"]
    assert check["abs_error"] < 1e-8


def test_constrained_optimization_selects_bp_equivalent_profile_path_without_oracle_import():
    case = generate_distillation_cases([3], [2], n_cases=1, seed=17)[0]
    system = build_synthetic_distillation_column(case)
    paths = optimize_profile_paths_constrained(system, top_k=5)
    assert paths
    assert paths[0].diagnostics["T_group_role"] == "temperature_profile"
    assert paths[0].diagnostics["R_group_role"] == "normalization_profile"
    assert paths[0].diagnostics["selection_method"] == "physics_constrained_one_hot_milp"
    assert paths[0].diagnostics["milp_selected_by_solver"]

    oracle = solve_manual_bp(system)
    check = check_bp_equivalence(system, paths[0], oracle)
    assert check["bp_equivalent"]
    assert check["T_error_vs_oracle"] < 1e-5

    discovery_sources = list((Path(__file__).resolve().parents[1] / "src" / "discovery").glob("*.py"))
    offenders = []
    for path in discovery_sources:
        if path.name == "__init__.py":
            continue
        text = path.read_text()
        if "manual_bp" in text:
            offenders.append(path.name)
    assert offenders == []
