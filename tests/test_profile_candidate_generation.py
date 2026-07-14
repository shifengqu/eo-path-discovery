from __future__ import annotations

from src.discovery.profile_candidate_generation import (
    generate_profile_candidate_pairs,
    identify_residual_profile_groups,
    identify_variable_profile_groups,
    is_structured_profile,
)
from src.discovery.constrained_path_optimization import optimize_profile_paths_joint_trmbid
from src.models.distillation_bp_synthetic import build_synthetic_distillation_column
from src.models.distillation_case_generator import generate_distillation_cases
from src.models.role_motif_generator import obfuscate_system


def test_profile_candidate_generation_infers_temperature_and_normalization_groups():
    case = generate_distillation_cases([4], [2], n_cases=1, seed=13)[0]
    system = build_synthetic_distillation_column(case)
    variable_groups = identify_variable_profile_groups(system)
    residual_groups = identify_residual_profile_groups(system)
    assert any(group.role == "temperature_profile" and len(group.members) == 4 for group in variable_groups)
    assert sum(group.role == "normalization_profile" and len(group.members) == 4 for group in residual_groups) == 2
    pairs = generate_profile_candidate_pairs(system)
    assert pairs[0][0].role == "temperature_profile"
    assert pairs[0][1].role == "normalization_profile"
    assert pairs[0][0].metadata["source"] == "structural_numerical_inference"
    assert is_structured_profile(list(pairs[0][0].members), system, "variable")
    assert not is_structured_profile([pairs[0][0].members[0]], system, "variable")


def test_profile_selection_survives_full_anonymization_without_structure_annotations():
    case = generate_distillation_cases([4], [2], n_cases=1, seed=31)[0]
    semantic = build_synthetic_distillation_column(case)
    neutral = obfuscate_system(semantic, keep_structure_annotations=False)
    assert all(not variable.metadata for variable in neutral.variables)
    assert all(not equation.metadata for equation in neutral.equations)

    paths = optimize_profile_paths_joint_trmbid(neutral, top_k=1, max_pairs=24, time_limit=10)
    assert paths
    reverse_variables = {new: old for old, new in neutral.metadata["variable_name_map"].items()}
    reverse_equations = {new: old for old, new in neutral.metadata["equation_name_map"].items()}
    mapped_T = {reverse_variables[name] for name in paths[0].T}
    mapped_R = {reverse_equations[name] for name in paths[0].R}
    assert mapped_T == set(semantic.metadata["temperature_variables"])
    assert mapped_R == set(semantic.metadata["vapor_normalization_equations"])
