from __future__ import annotations

from src.discovery.profile_path_discovery import discover_profile_paths
from src.models.distillation_bp_synthetic import build_synthetic_distillation_column
from src.models.distillation_case_generator import generate_distillation_cases


def test_bp_profile_path_gets_structured_banded_block_classification():
    case = generate_distillation_cases([5], [2], n_cases=1, seed=19)[0]
    system = build_synthetic_distillation_column(case)
    path = discover_profile_paths(system, top_k=1)[0]
    assert path.diagnostics["T_group_role"] == "temperature_profile"
    assert path.diagnostics["R_group_role"] == "normalization_profile"
    assert path.diagnostics["inner_block_class"] == "structured_banded_linear_block"
    assert path.scores["profile_score"] > 0.0
