from __future__ import annotations

from src.core import EquationSystem, SolutionPath
from src.discovery.functional_roles import (
    ALLOCATION_OR_SPLIT_LIKE,
    CONSERVATION_OR_BALANCE_LIKE,
    EQUATION_FUNCTIONAL_ROLE_BONUS,
    NORMALIZATION_OR_CLOSURE_LIKE,
    PROFILE_LIKE,
    STATE_LIKE,
    VARIABLE_FUNCTIONAL_ROLE_BONUS,
)
from src.discovery.profile_candidate_generation import is_structured_profile
from src.discovery.role_inference import (
    NORMALIZED_DISTRIBUTION_MEMBER,
    RoleInferenceResult,
    infer_roles,
)


def _structure_score(path: SolutionPath) -> float:
    max_block = float(path.diagnostics.get("max_inner_block_size", path.max_inner_block_size()))
    num_blocks = float(path.diagnostics.get("num_blocks", len(path.B)))
    singleton_ratio = float(path.diagnostics.get("singleton_ratio", 0.0))
    block_sizes = path.diagnostics.get("block_sizes", [block.size for block in path.B])
    sum_sq = float(sum(size * size for size in block_sizes))
    class_bonus = {"A": 16.0, "B": 10.0, "C": 2.0, "D": -15.0}.get(path.path_class(), 0.0)
    assignment_cost = float(path.diagnostics.get("assignment_cost") or 0.0)
    return 45.0 + class_bonus + 15.0 * singleton_ratio + 0.3 * num_blocks - 2.0 * max_block - 0.04 * sum_sq - 0.08 * assignment_cost


def _physics_score(system: EquationSystem, path: SolutionPath, roles: RoleInferenceResult) -> float:
    variable_score = 0.0
    for name in path.T:
        scores = roles.variable_role_scores(name)
        variable_score += sum(
            VARIABLE_FUNCTIONAL_ROLE_BONUS.get(role, 0.0) * float(score)
            for role, score in scores.items()
        )
        if roles.has_variable_role(name, NORMALIZED_DISTRIBUTION_MEMBER):
            variable_score -= 35.0
    equation_score = 0.0
    for name in path.R:
        scores = roles.equation_role_scores(name)
        equation_score += sum(
            EQUATION_FUNCTIONAL_ROLE_BONUS.get(role, 0.0) * float(score)
            for role, score in scores.items()
        )
    return variable_score + equation_score


def _init_score(system: EquationSystem, path: SolutionPath, roles: RoleInferenceResult) -> float:
    score = 0.0
    for name in path.T:
        variable = system.variable(name)
        lo, hi = variable.bounds
        if lo is not None and hi is not None:
            score += 10.0
            if float(lo) >= 0.0 and float(hi) <= 1.0:
                score += 8.0
        functional_scores = roles.variable_role_scores(name)
        if functional_scores.get(ALLOCATION_OR_SPLIT_LIKE, 0.0) >= 0.7:
            score += 12.0
        elif functional_scores.get(PROFILE_LIKE, 0.0) >= 0.7:
            score += 8.0
        elif functional_scores.get(STATE_LIKE, 0.0) >= 0.7:
            score += 4.0
        if variable.initial_value is not None:
            score += 2.0
    return score


def _numerical_score(system: EquationSystem, path: SolutionPath, roles: RoleInferenceResult) -> float:
    score = 0.0
    for name in path.T:
        variable = system.variable(name)
        lo, hi = variable.bounds
        if lo is not None or hi is not None:
            score += 5.0
        if 1e-6 <= abs(variable.scale) <= 1e6:
            score += 3.0
    if any(roles.equation_role_scores(name).get(NORMALIZATION_OR_CLOSURE_LIKE, 0.0) >= 0.7 for name in path.R):
        score += 12.0
    max_block = path.max_inner_block_size()
    if max_block <= 1:
        score += 10.0
    elif max_block <= 5:
        score += 6.0
    else:
        score -= float(max_block)
    return score


def _profile_score(system: EquationSystem, path: SolutionPath, roles: RoleInferenceResult) -> float:
    score = 0.0
    outer_is_profile = is_structured_profile(path.T, system, "variable")
    residual_is_profile = is_structured_profile(path.R, system, "equation")
    if outer_is_profile:
        score += 20.0
        if all(roles.variable_role_scores(name).get(STATE_LIKE, 0.0) >= 0.7 for name in path.T):
            score += 40.0
        elif all(roles.variable_role_scores(name).get(PROFILE_LIKE, 0.0) >= 0.7 for name in path.T):
            score += 24.0
    elif len(path.T) > 1:
        score -= 8.0 * len(path.T)

    if residual_is_profile:
        score += 18.0
        closure_scores = [roles.equation_role_scores(name).get(NORMALIZATION_OR_CLOSURE_LIKE, 0.0) for name in path.R]
        balance_scores = [roles.equation_role_scores(name).get(CONSERVATION_OR_BALANCE_LIKE, 0.0) for name in path.R]
        if closure_scores and min(closure_scores) >= 0.7:
            score += 36.0
        elif balance_scores and min(balance_scores) >= 0.5:
            score += 8.0
    elif len(path.R) > 1:
        score -= 6.0 * len(path.R)

    if outer_is_profile and residual_is_profile and len(path.T) == len(path.R):
        score += 12.0

    inner_block_class = path.diagnostics.get("inner_block_class", "")
    if inner_block_class == "structured_banded_linear_block":
        score += 30.0
    elif inner_block_class == "stagewise_repeated_block":
        score += 16.0
    elif inner_block_class == "dense_nonlinear_block":
        score -= 25.0
    return score


def score_path(
    system: EquationSystem,
    path: SolutionPath,
    scoring_mode: str = "full",
    roles: RoleInferenceResult | None = None,
) -> dict[str, float]:
    inferred = roles or infer_roles(system)
    structure = _structure_score(path)
    physics = _physics_score(system, path, inferred)
    init = _init_score(system, path, inferred)
    numerical = _numerical_score(system, path, inferred)
    profile = _profile_score(system, path, inferred)
    assignment_cost = float(path.diagnostics.get("assignment_cost") or 0.0)
    assignment_score = max(0.0, 20.0 - 0.2 * assignment_cost)
    if scoring_mode == "structure_only":
        total = structure
    elif scoring_mode == "structure_assignment":
        total = structure + assignment_score
    elif scoring_mode == "structure_physics":
        total = structure + physics
    elif scoring_mode == "structure_physics_init":
        total = structure + physics + init
    elif scoring_mode == "full":
        total = structure + physics + init + numerical + profile
    elif scoring_mode == "profile_only":
        total = structure + profile
    elif scoring_mode == "profile_physics":
        total = structure + physics + profile
    else:
        raise ValueError(f"Unknown scoring mode: {scoring_mode}")
    return {
        "structure_score": float(structure),
        "physics_score": float(physics),
        "init_score": float(init),
        "numerical_score": float(numerical),
        "profile_score": float(profile),
        "assignment_score": float(assignment_score),
        "total_score": float(total),
    }
