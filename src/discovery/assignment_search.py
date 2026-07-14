from __future__ import annotations

from src.core import EquationSystem
from src.discovery.functional_roles import (
    ALLOCATION_OR_SPLIT_LIKE,
    BOUNDARY_CONDITION_EQUATION_LIKE,
    COMPATIBILITY_LIKE,
    CONSERVATION_OR_BALANCE_LIKE,
    CONSTITUTIVE_AUXILIARY_LIKE,
    CONSTITUTIVE_LAW_LIKE,
    INTERFACE_COUPLING_LIKE,
    NORMALIZATION_OR_CLOSURE_LIKE,
    SPECIFICATION_EQUATION_LIKE,
    SPECIFICATION_OR_CONTROL_LIKE,
    STATE_LIKE,
    THROUGHPUT_OR_FLUX_LIKE,
    TRANSFER_LAW_LIKE,
)
from src.discovery.role_inference import RoleInferenceResult, infer_roles
from src.graph.incidence import get_incidence_edges
from src.graph.matching import find_perfect_matching


# Base cost of letting an equation with functional role `row` act as the local
# defining relation for a variable with functional role `column`. Lower means a
# physically more natural assignment. Pairs not listed fall back to the default.
_ASSIGNMENT_PAIR_COST: dict[tuple[str, str], float] = {
    (CONSTITUTIVE_LAW_LIKE, CONSTITUTIVE_AUXILIARY_LIKE): 0.6,
    (CONSTITUTIVE_LAW_LIKE, STATE_LIKE): 0.9,
    (CONSTITUTIVE_LAW_LIKE, THROUGHPUT_OR_FLUX_LIKE): 1.0,
    (TRANSFER_LAW_LIKE, INTERFACE_COUPLING_LIKE): 0.7,
    (TRANSFER_LAW_LIKE, THROUGHPUT_OR_FLUX_LIKE): 0.9,
    (CONSERVATION_OR_BALANCE_LIKE, THROUGHPUT_OR_FLUX_LIKE): 1.0,
    (CONSERVATION_OR_BALANCE_LIKE, STATE_LIKE): 1.2,
    (CONSERVATION_OR_BALANCE_LIKE, INTERFACE_COUPLING_LIKE): 1.2,
    (NORMALIZATION_OR_CLOSURE_LIKE, STATE_LIKE): 1.4,
    (NORMALIZATION_OR_CLOSURE_LIKE, ALLOCATION_OR_SPLIT_LIKE): 2.5,
    (SPECIFICATION_EQUATION_LIKE, SPECIFICATION_OR_CONTROL_LIKE): 0.6,
    (BOUNDARY_CONDITION_EQUATION_LIKE, SPECIFICATION_OR_CONTROL_LIKE): 0.7,
    (COMPATIBILITY_LIKE, INTERFACE_COUPLING_LIKE): 0.8,
    (COMPATIBILITY_LIKE, THROUGHPUT_OR_FLUX_LIKE): 0.9,
}
_DEFAULT_PAIR_COST = 2.5
_ROLE_SCORE_THRESHOLD = 0.3


def edge_cost(
    system: EquationSystem,
    equation_name: str,
    variable_name: str,
    roles: RoleInferenceResult | None = None,
) -> float:
    """Metadata-free assignment cost from functional roles and numerical probes.

    Combines: (a) the best role-pair compatibility between the equation's and the
    variable's inferred functional roles, (b) numerical dominance of the variable
    in the equation's finite-difference gradient at the default probe point, and
    (c) a structural coupling-degree term. No variable/equation kinds, metadata
    tags, or name-derived quantities are consulted.
    """
    if roles is None:
        roles = infer_roles(system)
    equation = system.equation(equation_name)

    equation_scores = {
        role: score
        for role, score in roles.equation_role_scores(equation_name).items()
        if score >= _ROLE_SCORE_THRESHOLD
    }
    variable_scores = {
        role: score
        for role, score in roles.variable_role_scores(variable_name).items()
        if score >= _ROLE_SCORE_THRESHOLD
    }
    cost = _DEFAULT_PAIR_COST
    for equation_role, equation_score in equation_scores.items():
        for variable_role, variable_score in variable_scores.items():
            base = _ASSIGNMENT_PAIR_COST.get((equation_role, variable_role))
            if base is None:
                continue
            confidence = equation_score * variable_score
            cost = min(cost, base + 0.5 * (1.0 - confidence))

    gradient = roles.gradient(equation_name)
    if gradient:
        magnitudes = [abs(value) for value in gradient.values() if abs(value) > 1e-12]
        own = abs(gradient.get(variable_name, 0.0))
        if not magnitudes or own <= 1e-9:
            # equation is locally insensitive to this variable at the probe point:
            # a poor defining relation even if structurally incident
            cost += 1.5
        else:
            cost -= 0.6 * (own / max(magnitudes))

    known = set(system.get_variable_names())
    coupling = sum(1 for name in equation.variables if name in known)
    cost += 0.05 * max(0, coupling - 2)

    # Ties are resolved by declaration order downstream, never by names, so the
    # descriptive and neutral variants of a block rank identically.
    return max(0.05, float(cost))


def search_assignment(
    system: EquationSystem,
    T: list[str],
    R: list[str],
    mode: str = "weighted",
    roles: RoleInferenceResult | None = None,
) -> dict:
    all_variables = system.get_variable_names()
    all_equations = system.get_equation_names()
    inner_variables = [name for name in all_variables if name not in set(T)]
    inner_equations = [name for name in all_equations if name not in set(R)]
    diagnostics = {
        "inner_variable_count": len(inner_variables),
        "inner_equation_count": len(inner_equations),
        "square_inner_system": len(inner_variables) == len(inner_equations),
        "matching_success": False,
        "assignment_cost": None,
    }
    if len(inner_variables) != len(inner_equations):
        diagnostics["failure_reason"] = "inner_system_not_square"
        return {"success": False, "assignment": {}, "diagnostics": diagnostics}
    edges = get_incidence_edges(system, inner_equations, inner_variables)
    weights = None
    if mode == "weighted":
        if roles is None:
            roles = infer_roles(system)
        weights = {(equation, variable): edge_cost(system, equation, variable, roles) for equation, variable in edges}
    assignment = find_perfect_matching(inner_equations, inner_variables, edges, weights=weights)
    if assignment is None:
        diagnostics["failure_reason"] = "matching_failed"
        return {"success": False, "assignment": {}, "diagnostics": diagnostics}
    if mode == "weighted" and weights is not None:
        assignment_cost = sum(weights[(equation, variable)] for equation, variable in assignment.items())
    else:
        assignment_cost = 0.0
    diagnostics.update(
        {
            "matching_success": True,
            "assignment_cost": float(assignment_cost),
            "failure_reason": "",
        }
    )
    return {"success": True, "assignment": assignment, "diagnostics": diagnostics}
