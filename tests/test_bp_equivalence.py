from __future__ import annotations

from pathlib import Path

from src.discovery.bp_equivalence import check_bp_equivalence
from src.discovery.profile_path_discovery import discover_profile_paths
from src.models.distillation_bp_synthetic import build_synthetic_distillation_column
from src.models.distillation_case_generator import generate_distillation_cases
from src.solvers.manual_bp import solve_manual_bp


def test_profile_discovery_finds_bp_equivalent_path_without_importing_manual_bp():
    case = generate_distillation_cases([3], [2], n_cases=1, seed=17)[0]
    system = build_synthetic_distillation_column(case)
    oracle = solve_manual_bp(system)
    paths = discover_profile_paths(system, top_k=5)
    assert paths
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
