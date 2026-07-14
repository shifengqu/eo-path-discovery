from __future__ import annotations

from itertools import combinations

from src.core import EquationSystem
from src.discovery.functional_roles import (
    equation_role_cost as functional_equation_role_cost,
    variable_role_cost as functional_variable_role_cost,
)
from src.discovery.role_inference import RoleInferenceResult, infer_roles


def generate_coordination_candidates(
    system: EquationSystem,
    candidate_pool_size: int = 50,
    physics_aware: bool = True,
    roles: RoleInferenceResult | None = None,
) -> list[str]:
    """Order coordination-variable candidates by inferred functional-role cost.

    Metadata-free: the physics-aware ordering uses functional role scores from
    structural/numerical inference, never variable kinds. ``physics_aware=False``
    is the structure-only ablation baseline (pure name ordering).
    """
    variables = system.variables
    if physics_aware:
        inferred = roles or infer_roles(system)
        ordered = sorted(
            variables,
            key=lambda variable: (
                functional_variable_role_cost(inferred.variable_role_scores(variable.name), default=5.0),
                variable.name,
            ),
        )
    else:
        ordered = sorted(variables, key=lambda variable: variable.name)
    return [variable.name for variable in ordered[:candidate_pool_size]]


def generate_closure_candidates(
    system: EquationSystem,
    candidate_pool_size: int = 50,
    physics_aware: bool = True,
    roles: RoleInferenceResult | None = None,
) -> list[str]:
    equations = system.equations
    if physics_aware:
        inferred = roles or infer_roles(system)
        ordered = sorted(
            equations,
            key=lambda equation: (
                functional_equation_role_cost(inferred.equation_role_scores(equation.name), default=5.0),
                equation.name,
            ),
        )
    else:
        ordered = sorted(equations, key=lambda equation: equation.name)
    return [equation.name for equation in ordered[:candidate_pool_size]]


def enumerate_candidate_sets(
    candidates: list[str],
    max_dim: int,
) -> list[tuple[str, ...]]:
    sets: list[tuple[str, ...]] = []
    for dim in range(1, max_dim + 1):
        sets.extend(combinations(candidates, dim))
    return sets
