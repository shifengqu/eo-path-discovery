from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from src.core import EquationSystem, SolutionPath
from src.discovery.assignment_search import edge_cost, search_assignment
from src.discovery.candidate_generation import (
    enumerate_candidate_sets,
    generate_closure_candidates,
    generate_coordination_candidates,
)
from src.discovery.path_scoring import score_path
from src.discovery.profile_candidate_generation import (
    CandidateGroup,
    generate_profile_candidate_pairs,
    is_structured_profile,
)
from src.discovery.functional_roles import (
    ALLOCATION_OR_SPLIT_LIKE,
    BOUNDARY_CONDITION_EQUATION_LIKE,
    COMPATIBILITY_LIKE,
    CONSERVATION_OR_BALANCE_LIKE,
    CONSTITUTIVE_LAW_LIKE,
    DRIVING_FORCE_LIKE,
    EXTENT_OR_CONVERSION_LIKE,
    INTERFACE_COUPLING_LIKE,
    NORMALIZATION_OR_CLOSURE_LIKE,
    SPECIFICATION_EQUATION_LIKE,
    SPECIFICATION_OR_CONTROL_LIKE,
    THROUGHPUT_OR_FLUX_LIKE,
    TRANSFER_LAW_LIKE,
    equation_role_cost as functional_equation_role_cost,
    variable_role_cost as functional_variable_role_cost,
)
from src.discovery.role_inference import (
    BOUNDED_ALLOCATION_SCALAR,
    DESIGN_DRIVER_VARIABLE,
    EQUALITY_CLOSURE,
    ENERGY_BALANCE_EQUATION,
    FLOW_VARIABLE,
    HEAT_DUTY_VARIABLE,
    HEAT_TRANSFER_EQUATION,
    KINETIC_EQUATION,
    LOCAL_CONSTITUTIVE_EQUATION,
    NORMALIZATION_CLOSURE,
    NORMALIZED_DISTRIBUTION_MEMBER,
    PRESSURE_FLOW_RELATION,
    PRESSURE_VARIABLE,
    PROFILE_COORDINATE_CANDIDATE,
    PROPERTY_STATE_DRIVER,
    REACTION_EXTENT_VARIABLE,
    RECYCLE_EQUALITY_MEMBER,
    RoleInferenceResult,
    SPECIFICATION_CLOSURE,
    SPECIFICATION_CONTROLLED_VARIABLE,
    infer_roles,
)
from src.discovery.structured_block_analysis import classify_internal_blocks
from src.graph.block_analysis import analyze_blocks
from src.graph.dependency_graph import build_dependency_graph
from src.graph.incidence import get_incidence_edges


@dataclass(frozen=True)
class CandidateEvaluation:
    path: SolutionPath
    objective: float
    objective_terms: dict[str, float]
    hard_feasible: bool
    hard_failures: tuple[str, ...]


@dataclass(frozen=True)
class PairCostSchedule:
    """Ordinal tear--closure compatibility levels used by the joint MILP.

    The levels encode an ordering of role-pair preferences.  Exposing them as an
    immutable value object makes the fixed default reproducible and permits
    held-out robustness tests without mutating module-level state.
    """

    recycle_equality: float = -1.5
    allocation_normalization: float = 0.0
    state_profile_normalization: float = 0.4
    local_constitutive: float = 4.0
    specification_controlled: float = 7.0
    other: float = 2.0

    def __post_init__(self) -> None:
        ordered = (
            self.recycle_equality,
            self.allocation_normalization,
            self.state_profile_normalization,
            self.other,
            self.local_constitutive,
            self.specification_controlled,
        )
        if not all(left < right for left, right in zip(ordered, ordered[1:])):
            raise ValueError("Pair costs must preserve the declared compatibility ordering.")

    def as_dict(self) -> dict[str, float]:
        return {
            "recycle_equality": float(self.recycle_equality),
            "allocation_normalization": float(self.allocation_normalization),
            "state_profile_normalization": float(self.state_profile_normalization),
            "local_constitutive": float(self.local_constitutive),
            "specification_controlled": float(self.specification_controlled),
            "other": float(self.other),
        }


DEFAULT_PAIR_COSTS = PairCostSchedule()


def _execution_metadata(system: EquationSystem, T: list[str], roles: RoleInferenceResult | None = None) -> dict[str, Any]:
    defaults = system.default_initial_values()
    profile_seed = "system_default_values"
    if T and roles is not None and all(
        roles.has_variable_role(name, PROPERTY_STATE_DRIVER)
        or roles.has_variable_role(name, PROFILE_COORDINATE_CANDIDATE)
        for name in T
    ):
        profile_seed = "linear_profile"
    return {
        "outer_initial_values": {name: defaults[name] for name in T},
        "inner_seed": "system_default_values",
        "outer_solver": "bounded_least_squares" if len(T) > 1 else "brentq_then_bounded_least_squares",
        "profile_seed": profile_seed,
        "inner_residual_tol": float(system.metadata.get("path_inner_residual_tol", 1e-7)),
        "outer_residual_tol": float(system.metadata.get("path_outer_residual_tol", 1e-7)),
        "outer_residual_inexact_inner_tol": float(system.metadata.get("path_inexact_inner_tol", 1e-2)),
    }


def _assignment_block_proxy_cost(
    system: EquationSystem,
    equation_name: str,
    variable_name: str,
    roles: RoleInferenceResult,
) -> float:
    equation = system.equation(equation_name)
    variable_names = set(system.get_variable_names())
    coupling_degree = max(0, sum(1 for name in equation.variables if name in variable_names and name != variable_name))
    scores = roles.equation_role_scores(equation_name)
    if scores.get(CONSTITUTIVE_LAW_LIKE, 0.0) >= 0.6 or roles.has_equation_role(equation_name, LOCAL_CONSTITUTIVE_EQUATION):
        local_multiplier = 0.25
    elif roles.has_equation_role(equation_name, NORMALIZATION_CLOSURE):
        local_multiplier = 0.75
    elif roles.has_equation_role(equation_name, ENERGY_BALANCE_EQUATION) or roles.has_equation_role(equation_name, HEAT_TRANSFER_EQUATION):
        local_multiplier = 1.2
    else:
        local_multiplier = 1.0
    return float(local_multiplier * coupling_degree)


def _make_path_from_assignment(
    system: EquationSystem,
    T: list[str],
    R: list[str],
    assignment: dict[str, str],
    *,
    assignment_cost: float,
    scoring_mode: str = "full",
    variable_group: CandidateGroup | None = None,
    residual_group: CandidateGroup | None = None,
    small_block_threshold: int = 5,
    roles: RoleInferenceResult | None = None,
) -> SolutionPath:
    all_variables = system.get_variable_names()
    internal_variables = [name for name in all_variables if name not in set(T)]
    dependency_graph = build_dependency_graph(system, assignment, outer_variables=T, internal_variables=internal_variables)
    block_metrics = analyze_blocks(dependency_graph, assignment, small_block_threshold=small_block_threshold)
    diagnostics: dict[str, Any] = {
        "inner_variable_count": len(internal_variables),
        "inner_equation_count": len([name for name in system.get_equation_names() if name not in set(R)]),
        "square_inner_system": len(internal_variables) == len([name for name in system.get_equation_names() if name not in set(R)]),
        "matching_success": True,
        "assignment_cost": float(assignment_cost),
        "failure_reason": "",
        "max_inner_block_size": block_metrics["max_inner_block_size"],
        "num_blocks": block_metrics["num_blocks"],
        "singleton_ratio": block_metrics["singleton_ratio"],
        "num_small_blocks": block_metrics["num_small_blocks"],
        "block_sizes": block_metrics["block_sizes"],
        "path_class": block_metrics["path_class"],
    }
    if variable_group is not None and residual_group is not None:
        diagnostics.update(
            {
                "T_group": variable_group.name,
                "R_group": residual_group.name,
                "T_group_role": variable_group.role,
                "R_group_role": residual_group.role,
                "is_structured_profile": True,
            }
        )
    path = SolutionPath(
        T=T,
        R=R,
        M=assignment,
        B=block_metrics["blocks"],
        execution=_execution_metadata(system, T, roles),
        diagnostics=diagnostics,
    )
    if variable_group is not None and residual_group is not None:
        path.diagnostics.update(classify_internal_blocks(system, path, block_metrics, roles=roles))
    path.scores = score_path(system, path, scoring_mode=scoring_mode, roles=roles)
    return path


def _build_path(
    system: EquationSystem,
    T: list[str],
    R: list[str],
    *,
    scoring_mode: str = "full",
    variable_group: CandidateGroup | None = None,
    residual_group: CandidateGroup | None = None,
    small_block_threshold: int = 5,
    roles: RoleInferenceResult | None = None,
) -> SolutionPath | None:
    if len(T) != len(R):
        return None
    assignment_result = search_assignment(
        system,
        T,
        R,
        mode="weighted" if scoring_mode != "structure_only" else "structure_only",
        roles=roles,
    )
    if not assignment_result["success"]:
        return None

    assignment = assignment_result["assignment"]
    return _make_path_from_assignment(
        system,
        T,
        R,
        assignment,
        assignment_cost=float(assignment_result["diagnostics"].get("assignment_cost") or 0.0),
        scoring_mode=scoring_mode,
        variable_group=variable_group,
        residual_group=residual_group,
        small_block_threshold=small_block_threshold,
        roles=roles,
    )


def _is_recycle_tear_candidate(system: EquationSystem, name: str, roles: RoleInferenceResult) -> bool:
    variable = system.variable(name)
    return roles.has_variable_role(name, RECYCLE_EQUALITY_MEMBER) and (
        roles.has_variable_role(name, FLOW_VARIABLE)
        or roles.variable_role_scores(name).get(THROUGHPUT_OR_FLUX_LIKE, 0.0) >= 0.5
        or abs(float(variable.scale)) >= 10.0
    )


def _is_normalization_closure_profile(names: list[str], roles: RoleInferenceResult) -> bool:
    return bool(names) and all(roles.has_equation_role(name, NORMALIZATION_CLOSURE) for name in names)


def _hard_constraint_failures(
    system: EquationSystem,
    path: SolutionPath,
    roles: RoleInferenceResult,
    *,
    require_profile: bool,
) -> tuple[str, ...]:
    failures: list[str] = []
    if len(path.T) != len(path.R):
        failures.append("outer_residual_dimension_mismatch")
    if not bool(path.diagnostics.get("matching_success", False)):
        failures.append("inner_matching_failed")
    if any(roles.has_variable_role(name, NORMALIZED_DISTRIBUTION_MEMBER) for name in path.T):
        failures.append("normalized_distribution_outer_coordinate")
    if require_profile:
        if not is_structured_profile(path.T, system, "variable"):
            failures.append("outer_coordinate_not_structured_profile")
        if not is_structured_profile(path.R, system, "equation"):
            failures.append("closure_residual_not_structured_profile")
    return tuple(failures)


def _variable_role_cost(system: EquationSystem, name: str, roles: RoleInferenceResult) -> float:
    functional_cost = functional_variable_role_cost(roles.variable_role_scores(name), default=5.0)
    if roles.has_variable_role(name, NORMALIZED_DISTRIBUTION_MEMBER):
        return 9.0
    if roles.has_variable_role(name, SPECIFICATION_CONTROLLED_VARIABLE):
        return max(8.0, functional_cost)
    if _is_recycle_tear_candidate(system, name, roles):
        return 0.0
    return functional_cost


def _mean_variable_role_cost(system: EquationSystem, names: list[str], roles: RoleInferenceResult) -> float:
    return float(np.mean([_variable_role_cost(system, name, roles) for name in names])) if names else 20.0


def _equation_role_cost(system: EquationSystem, name: str, roles: RoleInferenceResult) -> float:
    functional_cost = functional_equation_role_cost(roles.equation_role_scores(name), default=5.0)
    if roles.has_equation_role(name, SPECIFICATION_CLOSURE):
        return 0.0
    if roles.has_equation_role(name, NORMALIZATION_CLOSURE):
        return 0.0
    if roles.has_equation_role(name, KINETIC_EQUATION):
        return min(functional_cost, 0.15)
    return functional_cost


def _mean_equation_role_cost(system: EquationSystem, names: list[str], roles: RoleInferenceResult) -> float:
    return float(np.mean([_equation_role_cost(system, name, roles) for name in names])) if names else 20.0


def _pair_compatibility_cost(system: EquationSystem, path: SolutionPath, roles: RoleInferenceResult) -> float:
    def all_var_function(role: str, threshold: float = 0.5) -> bool:
        return bool(path.T) and all(roles.variable_role_scores(name).get(role, 0.0) >= threshold for name in path.T)

    def all_eq_function(role: str, threshold: float = 0.5) -> bool:
        return bool(path.R) and all(roles.equation_role_scores(name).get(role, 0.0) >= threshold for name in path.R)

    if all_var_function(INTERFACE_COUPLING_LIKE) and (
        all_eq_function(TRANSFER_LAW_LIKE) or all_eq_function(COMPATIBILITY_LIKE) or all_eq_function(CONSERVATION_OR_BALANCE_LIKE)
    ):
        return 0.0
    if all_var_function(EXTENT_OR_CONVERSION_LIKE) and all_eq_function(CONSTITUTIVE_LAW_LIKE):
        return 0.0
    if all_var_function(THROUGHPUT_OR_FLUX_LIKE) and all_eq_function(CONSERVATION_OR_BALANCE_LIKE):
        if len(path.T) > 1 and is_structured_profile(path.T, system, "variable") and is_structured_profile(path.R, system, "equation"):
            return 1.6
        return 0.4
    if all_var_function(THROUGHPUT_OR_FLUX_LIKE) and all_eq_function(TRANSFER_LAW_LIKE):
        return 0.4
    if all_var_function(SPECIFICATION_OR_CONTROL_LIKE) and (
        all_eq_function(SPECIFICATION_EQUATION_LIKE)
        or all_eq_function(BOUNDARY_CONDITION_EQUATION_LIKE)
    ):
        return 0.0
    if all_var_function(ALLOCATION_OR_SPLIT_LIKE) and all_eq_function(NORMALIZATION_OR_CLOSURE_LIKE):
        return 0.0
    if all_var_function(DRIVING_FORCE_LIKE) and (
        all_eq_function(CONSERVATION_OR_BALANCE_LIKE) or all_eq_function(TRANSFER_LAW_LIKE)
    ):
        return 0.5

    all_heat_duty = bool(path.T) and all(roles.has_variable_role(name, HEAT_DUTY_VARIABLE) for name in path.T)
    all_heat_transfer = bool(path.R) and all(roles.has_equation_role(name, HEAT_TRANSFER_EQUATION) for name in path.R)
    if all_heat_duty and all_heat_transfer:
        return 0.0

    all_reaction_extent = bool(path.T) and all(roles.has_variable_role(name, REACTION_EXTENT_VARIABLE) for name in path.T)
    all_kinetic = bool(path.R) and all(roles.has_equation_role(name, KINETIC_EQUATION) for name in path.R)
    if all_reaction_extent and all_kinetic:
        return 0.0

    all_flow_or_pressure = bool(path.T) and all(
        roles.has_variable_role(name, FLOW_VARIABLE) or roles.has_variable_role(name, PRESSURE_VARIABLE) for name in path.T
    )
    all_pressure_flow = bool(path.R) and all(roles.has_equation_role(name, PRESSURE_FLOW_RELATION) for name in path.R)
    if all_flow_or_pressure and all_pressure_flow:
        return 0.0

    all_design_driver = bool(path.T) and all(roles.has_variable_role(name, DESIGN_DRIVER_VARIABLE) for name in path.T)
    all_specification = bool(path.R) and all(roles.has_equation_role(name, SPECIFICATION_CLOSURE) for name in path.R)
    if all_design_driver and all_specification:
        return 0.0
    if any(roles.has_variable_role(name, SPECIFICATION_CONTROLLED_VARIABLE) for name in path.T):
        return 7.0

    all_recycle_members = bool(path.T) and all(_is_recycle_tear_candidate(system, name, roles) for name in path.T)
    all_equality_closures = bool(path.R) and all(roles.has_equation_role(name, EQUALITY_CLOSURE) for name in path.R)
    if all_recycle_members and all_equality_closures:
        return -1.5

    all_allocation = bool(path.T) and all(
        roles.has_variable_role(name, BOUNDED_ALLOCATION_SCALAR) for name in path.T
    )
    all_normalization = _is_normalization_closure_profile(path.R, roles)
    if all_allocation and all_normalization:
        return 0.0
    all_property_profile = bool(path.T) and all(
        roles.has_variable_role(name, PROPERTY_STATE_DRIVER) for name in path.T
    ) and (is_structured_profile(path.T, system, "variable") or all(roles.has_variable_role(name, PROFILE_COORDINATE_CANDIDATE) for name in path.T))
    if all_property_profile and all_normalization:
        return 0.0
    all_energy_residuals = bool(path.R) and all(roles.has_equation_role(name, ENERGY_BALANCE_EQUATION) for name in path.R)
    all_flow_coordinates = bool(path.T) and all(roles.has_variable_role(name, FLOW_VARIABLE) for name in path.T)
    if all_energy_residuals and all_flow_coordinates:
        return 3.0
    if any(roles.has_variable_role(name, NORMALIZED_DISTRIBUTION_MEMBER) for name in path.T):
        return 7.0
    if any(
        roles.has_equation_role(name, LOCAL_CONSTITUTIVE_EQUATION)
        and not roles.has_equation_role(name, NORMALIZATION_CLOSURE)
        and not roles.has_equation_role(name, EQUALITY_CLOSURE)
        and not roles.has_equation_role(name, HEAT_TRANSFER_EQUATION)
        and not roles.has_equation_role(name, KINETIC_EQUATION)
        and not roles.has_equation_role(name, PRESSURE_FLOW_RELATION)
        for name in path.R
    ):
        return 3.5
    return 2.0


def _structure_cost(path: SolutionPath) -> float:
    max_block = float(path.diagnostics.get("max_inner_block_size", path.max_inner_block_size()))
    block_sizes = [float(size) for size in path.diagnostics.get("block_sizes", [block.size for block in path.B])]
    singleton_ratio = float(path.diagnostics.get("singleton_ratio", 0.0))
    assignment_cost = float(path.diagnostics.get("assignment_cost") or 0.0)
    path_class_penalty = {"A": 0.0, "B": 0.35, "C": 0.9, "D": 4.0}.get(path.path_class(), 1.0)
    block_cost = 0.18 * max_block + 0.003 * sum(size * size for size in block_sizes) - 0.25 * singleton_ratio
    if path.diagnostics.get("inner_block_class") == "structured_banded_linear_block":
        block_cost -= 2.25
    elif path.diagnostics.get("inner_block_class") == "stagewise_repeated_block":
        block_cost -= 0.6
    return float(path_class_penalty + block_cost + 0.01 * assignment_cost)


def _profile_cost(system: EquationSystem, path: SolutionPath) -> float:
    if len(path.T) <= 1 and len(path.R) <= 1:
        return 0.0
    outer_profile = is_structured_profile(path.T, system, "variable")
    residual_profile = is_structured_profile(path.R, system, "equation")
    if outer_profile and residual_profile:
        return -0.6
    return 4.0


def optimization_objective_terms(
    system: EquationSystem,
    path: SolutionPath,
    roles: RoleInferenceResult | None = None,
) -> dict[str, float]:
    inferred_roles = roles or infer_roles(system)
    terms = {
        "coordination_role_cost": _mean_variable_role_cost(system, path.T, inferred_roles),
        "closure_role_cost": _mean_equation_role_cost(system, path.R, inferred_roles),
        "pair_compatibility_cost": _pair_compatibility_cost(system, path, inferred_roles),
        "structure_cost": _structure_cost(path),
        "profile_cost": _profile_cost(system, path),
        "dimension_cost": 0.02 * float(len(path.T)),
    }
    terms["total_objective"] = float(sum(terms.values()))
    return terms


def _evaluate_candidate(
    system: EquationSystem,
    path: SolutionPath,
    roles: RoleInferenceResult,
    *,
    require_profile: bool,
) -> CandidateEvaluation:
    failures = _hard_constraint_failures(system, path, roles, require_profile=require_profile)
    terms = optimization_objective_terms(system, path, roles)
    return CandidateEvaluation(
        path=path,
        objective=float(terms["total_objective"]),
        objective_terms=terms,
        hard_feasible=not failures,
        hard_failures=failures,
    )


def _solve_one_hot_milp(costs: list[float]) -> dict[str, Any]:
    if not costs:
        return {"success": False, "selected_index": None, "message": "no_candidates"}
    c = np.asarray(costs, dtype=float)
    constraints = LinearConstraint(np.ones((1, len(costs)), dtype=float), lb=[1.0], ub=[1.0])
    bounds = Bounds(np.zeros(len(costs), dtype=float), np.ones(len(costs), dtype=float))
    result = milp(
        c=c,
        integrality=np.ones(len(costs), dtype=int),
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": 10.0},
    )
    if not result.success or result.x is None:
        return {
            "success": False,
            "selected_index": int(np.argmin(c)),
            "message": str(result.message),
            "fun": None,
        }
    return {
        "success": True,
        "selected_index": int(np.argmax(result.x)),
        "message": str(result.message),
        "fun": float(result.fun),
    }


def _rank_by_constrained_objective(
    evaluations: list[CandidateEvaluation],
    *,
    top_k: int,
    selection_problem: str,
    system: EquationSystem,
) -> list[SolutionPath]:
    feasible = [evaluation for evaluation in evaluations if evaluation.hard_feasible]
    if not feasible:
        return []
    costs = [evaluation.objective for evaluation in feasible]
    milp_result = _solve_one_hot_milp(costs)
    selected_index = milp_result["selected_index"]
    variable_position = {name: i for i, name in enumerate(system.get_variable_names())}
    equation_position = {name: i for i, name in enumerate(system.get_equation_names())}
    ranked = sorted(
        enumerate(feasible),
        key=lambda item: (
            item[1].objective,
            item[1].path.max_inner_block_size(),
            tuple(sorted(variable_position[name] for name in item[1].path.T)),
            tuple(sorted(equation_position[name] for name in item[1].path.R)),
        ),
    )
    paths: list[SolutionPath] = []
    for rank, (original_feasible_index, evaluation) in enumerate(ranked[:top_k], start=1):
        path = evaluation.path
        path.diagnostics.update(
            {
                "selection_problem": selection_problem,
                "selection_method": "physics_constrained_one_hot_milp",
                "optimization_rank": rank,
                "optimization_objective": evaluation.objective,
                "optimization_objective_terms": dict(evaluation.objective_terms),
                "optimization_hard_feasible": evaluation.hard_feasible,
                "optimization_hard_failures": list(evaluation.hard_failures),
                "optimization_candidate_count": len(evaluations),
                "optimization_feasible_count": len(feasible),
                "milp_success": bool(milp_result["success"]),
                "milp_message": milp_result["message"],
                "milp_selected_by_solver": bool(original_feasible_index == selected_index),
                "milp_objective": milp_result.get("fun"),
            }
        )
        path.scores = dict(path.scores)
        path.scores["optimization_objective"] = evaluation.objective
        path.scores["optimization_score"] = -evaluation.objective
        paths.append(path)
    return paths


def optimize_paths_constrained(
    system: EquationSystem,
    *,
    max_outer_dim: int = 1,
    top_k: int = 20,
    candidate_pool_size: int = 50,
    small_block_threshold: int = 5,
) -> list[SolutionPath]:
    variable_candidates = generate_coordination_candidates(system, candidate_pool_size, physics_aware=False)
    residual_candidates = generate_closure_candidates(system, candidate_pool_size, physics_aware=False)
    roles = infer_roles(system)
    evaluations: list[CandidateEvaluation] = []
    for T_tuple, R_tuple in product(
        enumerate_candidate_sets(variable_candidates, max_outer_dim),
        enumerate_candidate_sets(residual_candidates, max_outer_dim),
    ):
        if len(T_tuple) != len(R_tuple):
            continue
        path = _build_path(
            system,
            list(T_tuple),
            list(R_tuple),
            small_block_threshold=small_block_threshold,
        )
        if path is None:
            continue
        evaluations.append(_evaluate_candidate(system, path, roles, require_profile=False))
    return _rank_by_constrained_objective(evaluations, top_k=top_k, selection_problem="single_or_low_dimensional_path", system=system)


def optimize_profile_paths_constrained(
    system: EquationSystem,
    *,
    top_k: int = 20,
    max_pairs: int = 24,
    include_composition_controls: bool = True,
    small_block_threshold: int = 5,
) -> list[SolutionPath]:
    roles = infer_roles(system)
    evaluations: list[CandidateEvaluation] = []
    for variable_group, residual_group in generate_profile_candidate_pairs(
        system,
        max_pairs=max_pairs,
        include_composition_controls=include_composition_controls,
    ):
        path = _build_path(
            system,
            list(variable_group.members),
            list(residual_group.members),
            variable_group=variable_group,
            residual_group=residual_group,
            small_block_threshold=small_block_threshold,
        )
        if path is None:
            continue
        evaluations.append(_evaluate_candidate(system, path, roles, require_profile=True))
    return _rank_by_constrained_objective(evaluations, top_k=top_k, selection_problem="profile_path", system=system)


def _binary_pair_selection_cost(
    system: EquationSystem,
    variable_name: str,
    equation_name: str,
    roles: RoleInferenceResult,
    pair_costs: PairCostSchedule = DEFAULT_PAIR_COSTS,
) -> float:
    if roles.has_variable_role(variable_name, SPECIFICATION_CONTROLLED_VARIABLE):
        return pair_costs.specification_controlled
    if roles.has_variable_role(variable_name, HEAT_DUTY_VARIABLE):
        if roles.has_equation_role(equation_name, HEAT_TRANSFER_EQUATION):
            return 0.0
        if roles.has_equation_role(equation_name, ENERGY_BALANCE_EQUATION):
            return 0.3
    if roles.has_variable_role(variable_name, PROPERTY_STATE_DRIVER) and roles.has_equation_role(equation_name, ENERGY_BALANCE_EQUATION):
        return 0.0
    if roles.has_variable_role(variable_name, BOUNDED_ALLOCATION_SCALAR) and roles.has_equation_role(equation_name, ENERGY_BALANCE_EQUATION):
        return 0.3
    if roles.has_variable_role(variable_name, REACTION_EXTENT_VARIABLE) and roles.has_equation_role(equation_name, KINETIC_EQUATION):
        return 0.0
    if (
        roles.has_variable_role(variable_name, FLOW_VARIABLE) or roles.has_variable_role(variable_name, PRESSURE_VARIABLE)
    ) and roles.has_equation_role(equation_name, PRESSURE_FLOW_RELATION):
        return 0.0
    if roles.has_variable_role(variable_name, DESIGN_DRIVER_VARIABLE) and roles.has_equation_role(equation_name, SPECIFICATION_CLOSURE):
        return 0.0
    if _is_recycle_tear_candidate(system, variable_name, roles) and roles.has_equation_role(equation_name, EQUALITY_CLOSURE):
        return pair_costs.recycle_equality
    if roles.has_variable_role(variable_name, BOUNDED_ALLOCATION_SCALAR) and roles.has_equation_role(equation_name, NORMALIZATION_CLOSURE):
        return pair_costs.allocation_normalization
    if (
        roles.has_variable_role(variable_name, PROPERTY_STATE_DRIVER)
        or roles.has_variable_role(variable_name, PROFILE_COORDINATE_CANDIDATE)
    ) and roles.has_equation_role(equation_name, NORMALIZATION_CLOSURE):
        return pair_costs.state_profile_normalization
    if roles.has_equation_role(equation_name, LOCAL_CONSTITUTIVE_EQUATION):
        return pair_costs.local_constitutive
    return pair_costs.other


def _joint_binary_objective_terms(
    system: EquationSystem,
    T: list[str],
    R: list[str],
    roles: RoleInferenceResult,
    pair_costs: PairCostSchedule = DEFAULT_PAIR_COSTS,
) -> dict[str, float]:
    terms = {
        "coordination_role_cost": float(sum(_variable_role_cost(system, name, roles) for name in T)),
        "closure_role_cost": float(sum(_equation_role_cost(system, name, roles) for name in R)),
        "pair_compatibility_cost": float(
            sum(
                _binary_pair_selection_cost(system, variable_name, equation_name, roles, pair_costs)
                for variable_name in T
                for equation_name in R
            )
        ),
        "dimension_cost": 0.02 * float(len(T)),
    }
    terms["binary_total_objective"] = float(sum(terms.values()))
    return terms


def _solve_joint_binary_milp(
    system: EquationSystem,
    variables: list[str],
    equations: list[str],
    roles: RoleInferenceResult,
    *,
    max_outer_dim: int,
    no_good_cuts: list[tuple[tuple[str, ...], tuple[str, ...]]],
    min_outer_dim: int = 1,
    time_limit: float = 10.0,
    require_tear_in: list[set[str]] | None = None,
    pair_costs: PairCostSchedule = DEFAULT_PAIR_COSTS,
) -> dict[str, Any]:
    n_var = len(variables)
    n_eq = len(equations)
    n_pair = n_var * n_eq
    total = n_var + n_eq + n_pair
    if n_var == 0 or n_eq == 0:
        return {"success": False, "message": "empty_candidate_set", "T": [], "R": []}

    variable_index = {name: i for i, name in enumerate(variables)}
    equation_index = {name: n_var + i for i, name in enumerate(equations)}

    def pair_index(variable_position: int, equation_position: int) -> int:
        return n_var + n_eq + variable_position * n_eq + equation_position

    c = np.zeros(total, dtype=float)
    for name, index in variable_index.items():
        c[index] = _variable_role_cost(system, name, roles) + 0.02
    for name, index in equation_index.items():
        c[index] = _equation_role_cost(system, name, roles)
    for variable_position, variable_name in enumerate(variables):
        for equation_position, equation_name in enumerate(equations):
            c[pair_index(variable_position, equation_position)] = _binary_pair_selection_cost(
                system, variable_name, equation_name, roles, pair_costs
            )

    lb_bounds = np.zeros(total, dtype=float)
    ub_bounds = np.ones(total, dtype=float)
    for name, index in variable_index.items():
        if roles.has_variable_role(name, NORMALIZED_DISTRIBUTION_MEMBER):
            ub_bounds[index] = 0.0

    rows: list[np.ndarray] = []
    lower: list[float] = []
    upper: list[float] = []

    row = np.zeros(total, dtype=float)
    row[:n_var] = 1.0
    rows.append(row)
    lower.append(float(max(1, min_outer_dim)))
    upper.append(float(max_outer_dim))

    row = np.zeros(total, dtype=float)
    row[:n_var] = 1.0
    row[n_var : n_var + n_eq] = -1.0
    rows.append(row)
    square_offset = float(len(system.variables) - len(system.equations))
    lower.append(square_offset)
    upper.append(square_offset)

    for variable_position in range(n_var):
        for equation_position in range(n_eq):
            z = pair_index(variable_position, equation_position)
            x = variable_position
            y = n_var + equation_position

            row = np.zeros(total, dtype=float)
            row[z] = 1.0
            row[x] = -1.0
            rows.append(row)
            lower.append(-np.inf)
            upper.append(0.0)

            row = np.zeros(total, dtype=float)
            row[z] = 1.0
            row[y] = -1.0
            rows.append(row)
            lower.append(-np.inf)
            upper.append(0.0)

            row = np.zeros(total, dtype=float)
            row[x] = 1.0
            row[y] = 1.0
            row[z] = -1.0
            rows.append(row)
            lower.append(-np.inf)
            upper.append(1.0)

    for selected_T, selected_R in no_good_cuts:
        row = np.zeros(total, dtype=float)
        for name in selected_T:
            if name in variable_index:
                row[variable_index[name]] = 1.0
        for name in selected_R:
            if name in equation_index:
                row[equation_index[name]] = 1.0
        rows.append(row)
        lower.append(-np.inf)
        upper.append(float(len(selected_T) + len(selected_R) - 1))

    # Block-feedback cuts are supported only by this binary T/R selector, whose
    # public wrapper exposes ``require_tear_in``. Joint T/R/M and profile-pair
    # selectors do not have compatible cut variables.
    for var_set in require_tear_in or []:
        row = np.zeros(total, dtype=float)
        hit = False
        for name in var_set:
            if name in variable_index:
                row[variable_index[name]] = 1.0
                hit = True
        if hit:
            rows.append(row)
            lower.append(1.0)
            upper.append(np.inf)

    constraints = LinearConstraint(np.vstack(rows), lb=np.asarray(lower, dtype=float), ub=np.asarray(upper, dtype=float))
    result = milp(
        c=c,
        integrality=np.ones(total, dtype=int),
        bounds=Bounds(lb_bounds, ub_bounds),
        constraints=constraints,
        options={"time_limit": float(time_limit)},
    )
    # on time limit HiGHS still returns the best incumbent; a feasible incumbent
    # is a usable candidate for the downstream matching/probing filters
    if result.x is None:
        return {"success": False, "message": str(result.message), "T": [], "R": [], "fun": None}
    x = np.rint(result.x).astype(int)
    selected_T = [name for name, index in variable_index.items() if x[index] == 1]
    selected_R = [name for name, index in equation_index.items() if x[index] == 1]
    if len(selected_T) != len(selected_R) or not (max(1, min_outer_dim) <= len(selected_T) <= max_outer_dim):
        return {"success": False, "message": f"no_feasible_incumbent: {result.message}", "T": [], "R": [], "fun": None}
    return {
        "success": True,
        "message": str(result.message),
        "T": selected_T,
        "R": selected_R,
        "fun": float(result.fun) if result.fun is not None else float(c[x == 1].sum()),
    }


def _solve_joint_trm_milp(
    system: EquationSystem,
    roles: RoleInferenceResult,
    *,
    max_outer_dim: int,
    no_good_cuts: list[tuple[tuple[str, ...], tuple[str, ...]]],
    time_limit: float = 20.0,
    pair_costs: PairCostSchedule = DEFAULT_PAIR_COSTS,
) -> dict[str, Any]:
    variables = system.get_variable_names()
    equations = system.get_equation_names()
    incidence_edges = get_incidence_edges(system, equations, variables)
    if not variables or not equations:
        return {"success": False, "message": "empty_system", "T": [], "R": [], "M": {}, "fun": None}

    n_var = len(variables)
    n_eq = len(equations)
    n_pair = n_var * n_eq
    n_edge = len(incidence_edges)
    variable_index = {name: i for i, name in enumerate(variables)}
    equation_index = {name: n_var + i for i, name in enumerate(equations)}
    pair_offset = n_var + n_eq
    assignment_offset = pair_offset + n_pair
    total = assignment_offset + n_edge
    assignment_index = {edge: assignment_offset + i for i, edge in enumerate(incidence_edges)}

    def pair_index(variable_position: int, equation_position: int) -> int:
        return pair_offset + variable_position * n_eq + equation_position

    c = np.zeros(total, dtype=float)
    variable_terms: dict[str, float] = {}
    equation_terms: dict[str, float] = {}
    assignment_terms: dict[str, float] = {}
    for variable_name, index in variable_index.items():
        role_cost = _variable_role_cost(system, variable_name, roles)
        variable_terms[variable_name] = float(role_cost + 0.02)
        c[index] = variable_terms[variable_name]
    for equation_name, index in equation_index.items():
        role_cost = _equation_role_cost(system, equation_name, roles)
        equation_terms[equation_name] = float(role_cost)
        c[index] = equation_terms[equation_name]
    for variable_position, variable_name in enumerate(variables):
        for equation_position, equation_name in enumerate(equations):
            c[pair_index(variable_position, equation_position)] = _binary_pair_selection_cost(
                system, variable_name, equation_name, roles, pair_costs
            )
    for edge, index in assignment_index.items():
        equation_name, variable_name = edge
        assignment_cost = edge_cost(system, equation_name, variable_name, roles)
        block_proxy = _assignment_block_proxy_cost(system, equation_name, variable_name, roles)
        assignment_terms[f"{equation_name}->{variable_name}"] = float(0.03 * assignment_cost + 0.08 * block_proxy)
        c[index] = assignment_terms[f"{equation_name}->{variable_name}"]

    lb_bounds = np.zeros(total, dtype=float)
    ub_bounds = np.ones(total, dtype=float)
    for name, index in variable_index.items():
        variable = system.variable(name)
        if roles.has_variable_role(name, NORMALIZED_DISTRIBUTION_MEMBER):
            ub_bounds[index] = 0.0

    rows: list[np.ndarray] = []
    lower: list[float] = []
    upper: list[float] = []

    row = np.zeros(total, dtype=float)
    row[:n_var] = 1.0
    rows.append(row)
    lower.append(1.0)
    upper.append(float(max_outer_dim))

    row = np.zeros(total, dtype=float)
    row[:n_var] = 1.0
    row[n_var : n_var + n_eq] = -1.0
    rows.append(row)
    square_offset = float(len(variables) - len(equations))
    lower.append(square_offset)
    upper.append(square_offset)

    outgoing_by_equation: dict[str, list[int]] = {name: [] for name in equations}
    incoming_by_variable: dict[str, list[int]] = {name: [] for name in variables}
    for (equation_name, variable_name), index in assignment_index.items():
        outgoing_by_equation[equation_name].append(index)
        incoming_by_variable[variable_name].append(index)

    for equation_name in equations:
        row = np.zeros(total, dtype=float)
        for index in outgoing_by_equation[equation_name]:
            row[index] = 1.0
        row[equation_index[equation_name]] = 1.0
        rows.append(row)
        lower.append(1.0)
        upper.append(1.0)

    for variable_name in variables:
        row = np.zeros(total, dtype=float)
        for index in incoming_by_variable[variable_name]:
            row[index] = 1.0
        row[variable_index[variable_name]] = 1.0
        rows.append(row)
        lower.append(1.0)
        upper.append(1.0)

    for variable_position in range(n_var):
        for equation_position in range(n_eq):
            z = pair_index(variable_position, equation_position)
            x = variable_position
            y = n_var + equation_position

            row = np.zeros(total, dtype=float)
            row[z] = 1.0
            row[x] = -1.0
            rows.append(row)
            lower.append(-np.inf)
            upper.append(0.0)

            row = np.zeros(total, dtype=float)
            row[z] = 1.0
            row[y] = -1.0
            rows.append(row)
            lower.append(-np.inf)
            upper.append(0.0)

            row = np.zeros(total, dtype=float)
            row[x] = 1.0
            row[y] = 1.0
            row[z] = -1.0
            rows.append(row)
            lower.append(-np.inf)
            upper.append(1.0)

    for selected_T, selected_R in no_good_cuts:
        row = np.zeros(total, dtype=float)
        for name in selected_T:
            if name in variable_index:
                row[variable_index[name]] = 1.0
        for name in selected_R:
            if name in equation_index:
                row[equation_index[name]] = 1.0
        rows.append(row)
        lower.append(-np.inf)
        upper.append(float(len(selected_T) + len(selected_R) - 1))

    constraints = LinearConstraint(np.vstack(rows), lb=np.asarray(lower, dtype=float), ub=np.asarray(upper, dtype=float))
    result = milp(
        c=c,
        integrality=np.ones(total, dtype=int),
        bounds=Bounds(lb_bounds, ub_bounds),
        constraints=constraints,
        options={"time_limit": float(time_limit)},
    )
    if not result.success or result.x is None:
        return {"success": False, "message": str(result.message), "T": [], "R": [], "M": {}, "fun": None}

    solution = np.rint(result.x).astype(int)
    selected_T = [name for name, index in variable_index.items() if solution[index] == 1]
    selected_R = [name for name, index in equation_index.items() if solution[index] == 1]
    selected_assignment = {
        equation_name: variable_name
        for (equation_name, variable_name), index in assignment_index.items()
        if solution[index] == 1
    }
    assignment_cost = sum(edge_cost(system, equation_name, variable_name, roles) for equation_name, variable_name in selected_assignment.items())
    block_proxy_cost = sum(_assignment_block_proxy_cost(system, equation_name, variable_name, roles) for equation_name, variable_name in selected_assignment.items())
    pair_cost = sum(
        _binary_pair_selection_cost(system, variable_name, equation_name, roles, pair_costs)
        for variable_name in selected_T
        for equation_name in selected_R
    )
    objective_terms = {
        "coordination_role_cost": float(sum(variable_terms[name] for name in selected_T)),
        "closure_role_cost": float(sum(equation_terms[name] for name in selected_R)),
        "pair_compatibility_cost": float(pair_cost),
        "assignment_edge_cost": float(assignment_cost),
        "assignment_edge_objective_cost": float(sum(assignment_terms[f"{equation_name}->{variable_name}"] for equation_name, variable_name in selected_assignment.items())),
        "block_proxy_cost": float(block_proxy_cost),
        "dimension_cost": 0.02 * float(len(selected_T)),
        "joint_trm_objective": float(result.fun),
    }
    return {
        "success": True,
        "message": str(result.message),
        "T": selected_T,
        "R": selected_R,
        "M": selected_assignment,
        "fun": float(result.fun),
        "objective_terms": objective_terms,
        "selected_edge_count": len(selected_assignment),
        "candidate_edge_count": len(incidence_edges),
        "binary_variable_count": total,
    }


def _profile_group_pair_terms(
    system: EquationSystem,
    variable_group: CandidateGroup,
    residual_group: CandidateGroup,
    roles: RoleInferenceResult,
) -> dict[str, float]:
    T = list(variable_group.members)
    R = list(residual_group.members)
    variable_cost = float(np.mean([_variable_role_cost(system, name, roles) for name in T]))
    residual_cost = float(np.mean([_equation_role_cost(system, name, roles) for name in R]))
    if variable_group.role == "temperature_profile" and residual_group.role == "normalization_profile":
        compatibility = -0.35
    elif variable_group.role == "temperature_profile" and residual_group.role == "energy_balance_profile":
        compatibility = -0.45
    elif variable_group.role == "flow_profile" and residual_group.role == "normalization_profile":
        compatibility = -0.15
    elif variable_group.role == "flow_profile" and residual_group.role == "energy_balance_profile":
        compatibility = 2.5
    elif variable_group.role == "composition_profile":
        compatibility = 6.0
    else:
        compatibility = 1.5
    dimension_cost = 0.02 * float(len(T))
    terms = {
        "profile_variable_role_cost": variable_cost,
        "profile_residual_role_cost": residual_cost,
        "profile_pair_compatibility_cost": float(compatibility),
        "profile_dimension_cost": dimension_cost,
    }
    terms["profile_group_selection_cost"] = float(sum(terms.values()))
    return terms


def _solve_profile_joint_trm_milp(
    system: EquationSystem,
    candidate_pairs: list[tuple[CandidateGroup, CandidateGroup]],
    roles: RoleInferenceResult,
    *,
    no_good_pair_indexes: set[int],
    time_limit: float = 20.0,
) -> dict[str, Any]:
    variables = system.get_variable_names()
    equations = system.get_equation_names()
    incidence_edges = get_incidence_edges(system, equations, variables)
    active_pairs = [(index, pair) for index, pair in enumerate(candidate_pairs) if index not in no_good_pair_indexes]
    if not active_pairs:
        return {"success": False, "message": "no_profile_pairs", "pair_index": None, "T": [], "R": [], "M": {}, "fun": None}

    n_group = len(active_pairs)
    n_edge = len(incidence_edges)
    total = n_group + n_edge
    group_index = {original_index: position for position, (original_index, _) in enumerate(active_pairs)}
    assignment_index = {edge: n_group + i for i, edge in enumerate(incidence_edges)}
    pair_terms_by_original: dict[int, dict[str, float]] = {}

    c = np.zeros(total, dtype=float)
    for original_index, (variable_group, residual_group) in active_pairs:
        terms = _profile_group_pair_terms(system, variable_group, residual_group, roles)
        pair_terms_by_original[original_index] = terms
        c[group_index[original_index]] = terms["profile_group_selection_cost"]
    for edge, index in assignment_index.items():
        equation_name, variable_name = edge
        c[index] = 0.03 * edge_cost(system, equation_name, variable_name, roles) + 0.08 * _assignment_block_proxy_cost(system, equation_name, variable_name, roles)

    rows: list[np.ndarray] = []
    lower: list[float] = []
    upper: list[float] = []

    row = np.zeros(total, dtype=float)
    row[:n_group] = 1.0
    rows.append(row)
    lower.append(1.0)
    upper.append(1.0)

    outgoing_by_equation: dict[str, list[int]] = {name: [] for name in equations}
    incoming_by_variable: dict[str, list[int]] = {name: [] for name in variables}
    for (equation_name, variable_name), index in assignment_index.items():
        outgoing_by_equation[equation_name].append(index)
        incoming_by_variable[variable_name].append(index)

    for equation_name in equations:
        row = np.zeros(total, dtype=float)
        for index in outgoing_by_equation[equation_name]:
            row[index] = 1.0
        for original_index, (_, residual_group) in active_pairs:
            if equation_name in residual_group.members:
                row[group_index[original_index]] = 1.0
        rows.append(row)
        lower.append(1.0)
        upper.append(1.0)

    for variable_name in variables:
        row = np.zeros(total, dtype=float)
        for index in incoming_by_variable[variable_name]:
            row[index] = 1.0
        for original_index, (variable_group, _) in active_pairs:
            if variable_name in variable_group.members:
                row[group_index[original_index]] = 1.0
        rows.append(row)
        lower.append(1.0)
        upper.append(1.0)

    constraints = LinearConstraint(np.vstack(rows), lb=np.asarray(lower, dtype=float), ub=np.asarray(upper, dtype=float))
    result = milp(
        c=c,
        integrality=np.ones(total, dtype=int),
        bounds=Bounds(np.zeros(total, dtype=float), np.ones(total, dtype=float)),
        constraints=constraints,
        options={"time_limit": float(time_limit)},
    )
    if not result.success or result.x is None:
        return {"success": False, "message": str(result.message), "pair_index": None, "T": [], "R": [], "M": {}, "fun": None}

    solution = np.rint(result.x).astype(int)
    selected_original_indexes = [original_index for original_index, position in group_index.items() if solution[position] == 1]
    if len(selected_original_indexes) != 1:
        return {"success": False, "message": "nonunique_profile_pair_selection", "pair_index": None, "T": [], "R": [], "M": {}, "fun": None}
    selected_pair_index = selected_original_indexes[0]
    variable_group, residual_group = candidate_pairs[selected_pair_index]
    selected_assignment = {
        equation_name: variable_name
        for (equation_name, variable_name), index in assignment_index.items()
        if solution[index] == 1
    }
    assignment_edge_cost = sum(edge_cost(system, equation_name, variable_name, roles) for equation_name, variable_name in selected_assignment.items())
    assignment_objective_cost = sum(
        0.03 * edge_cost(system, equation_name, variable_name, roles) + 0.08 * _assignment_block_proxy_cost(system, equation_name, variable_name, roles)
        for equation_name, variable_name in selected_assignment.items()
    )
    objective_terms = dict(pair_terms_by_original[selected_pair_index])
    objective_terms.update(
        {
            "profile_assignment_edge_cost": float(assignment_edge_cost),
            "profile_assignment_objective_cost": float(assignment_objective_cost),
            "profile_joint_trm_objective": float(result.fun),
        }
    )
    return {
        "success": True,
        "message": str(result.message),
        "pair_index": selected_pair_index,
        "variable_group": variable_group,
        "residual_group": residual_group,
        "T": list(variable_group.members),
        "R": list(residual_group.members),
        "M": selected_assignment,
        "fun": float(result.fun),
        "objective_terms": objective_terms,
        "selected_edge_count": len(selected_assignment),
        "candidate_edge_count": len(incidence_edges),
        "binary_variable_count": total,
    }


def optimize_paths_joint_binary(
    system: EquationSystem,
    *,
    max_outer_dim: int = 1,
    top_k: int = 5,
    candidate_pool_size: int | None = None,
    small_block_threshold: int = 5,
    max_iterations: int | None = None,
    roles: RoleInferenceResult | None = None,
    physics_aware: bool = True,
    min_outer_dim: int = 1,
    distinct_coordinates: bool = False,
    time_limit: float = 10.0,
    require_tear_in: list[set[str]] | None = None,
    pair_costs: PairCostSchedule = DEFAULT_PAIR_COSTS,
) -> list[SolutionPath]:
    """Select T/R directly with binary variables, then validate assignment/block feasibility.

    ``roles``/``physics_aware`` expose the structure-only ablation: an empty
    ``RoleInferenceResult`` with ``physics_aware=False`` yields uniform role
    costs and declaration-order candidate pools. ``min_outer_dim`` lets callers
    scan tear-set dimensions explicitly; ``distinct_coordinates`` makes the
    no-good cuts act on the coordination set only, so the top-K list explores K
    distinct tear-variable sets instead of K closures for one tear set.
    """

    if roles is None:
        roles = infer_roles(system)
    variables = system.get_variable_names()
    equations = system.get_equation_names()
    if candidate_pool_size is not None:
        # pool selection by functional-role cost, not declaration order, so large
        # imported blocks keep physically plausible candidates inside the pool
        variables = generate_coordination_candidates(system, candidate_pool_size, physics_aware=physics_aware, roles=roles)
        equations = generate_closure_candidates(system, candidate_pool_size, physics_aware=physics_aware, roles=roles)
    paths: list[SolutionPath] = []
    no_good_cuts: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    attempts = max_iterations or max(10, top_k * 20)
    infeasible_selections = 0

    for iteration in range(1, attempts + 1):
        result = _solve_joint_binary_milp(
            system,
            variables,
            equations,
            roles,
            max_outer_dim=max_outer_dim,
            no_good_cuts=no_good_cuts,
            min_outer_dim=min_outer_dim,
            time_limit=time_limit,
            require_tear_in=require_tear_in,
            pair_costs=pair_costs,
        )
        if not result["success"]:
            break
        T = sorted(result["T"])
        R = sorted(result["R"])
        no_good_cuts.append((tuple(T), ()) if distinct_coordinates else (tuple(T), tuple(R)))
        path = _build_path(
            system,
            T,
            R,
            small_block_threshold=small_block_threshold,
        )
        if path is None:
            infeasible_selections += 1
            continue

        binary_terms = _joint_binary_objective_terms(system, T, R, roles, pair_costs)
        posthoc_terms = optimization_objective_terms(system, path, roles)
        path.diagnostics.update(
            {
                "selection_problem": "joint_binary_tr_selection",
                "selection_method": "joint_binary_tr_milp",
                "binary_iteration": iteration,
                "binary_infeasible_selection_count_before": infeasible_selections,
                "binary_variable_count": len(variables),
                "binary_equation_count": len(equations),
                "binary_max_outer_dim": max_outer_dim,
                "binary_milp_success": True,
                "binary_milp_message": result["message"],
                "binary_selection_objective": float(result["fun"]),
                "binary_objective_terms": binary_terms,
                "pair_cost_schedule": pair_costs.as_dict(),
                "optimization_objective": float(posthoc_terms["total_objective"]),
                "optimization_objective_terms": posthoc_terms,
            }
        )
        path.scores = dict(path.scores)
        path.scores["binary_selection_objective"] = float(result["fun"])
        path.scores["optimization_objective"] = float(posthoc_terms["total_objective"])
        path.scores["optimization_score"] = -float(posthoc_terms["total_objective"])
        paths.append(path)
        if len(paths) >= top_k:
            break

    for rank, path in enumerate(paths, start=1):
        path.diagnostics["optimization_rank"] = rank
    return paths


def optimize_paths_joint_trmbid(
    system: EquationSystem,
    *,
    max_outer_dim: int = 1,
    top_k: int = 5,
    small_block_threshold: int = 5,
    max_iterations: int | None = None,
    time_limit: float = 20.0,
    pair_costs: PairCostSchedule = DEFAULT_PAIR_COSTS,
) -> list[SolutionPath]:
    """Jointly select T/R/M, then attach post-selection block analysis.

    The MILP contains binary variables for coordination variables ``T``, closure
    residuals ``R``, and equation-variable assignment edges ``M``. Block
    structure is computed after a path is selected and recorded on the returned
    path. Execution metadata is generated downstream; it is not optimized inside
    this MILP. The MILP objective
    includes assignment and local block-proxy costs so that structural
    consequences influence selection before post-selection validation.
    """

    roles = infer_roles(system)
    paths: list[SolutionPath] = []
    no_good_cuts: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    attempts = max_iterations or max(10, top_k * 20)

    for iteration in range(1, attempts + 1):
        result = _solve_joint_trm_milp(
            system,
            roles,
            max_outer_dim=max_outer_dim,
            no_good_cuts=no_good_cuts,
            time_limit=time_limit,
            pair_costs=pair_costs,
        )
        if not result["success"]:
            break
        T = sorted(result["T"])
        R = sorted(result["R"])
        no_good_cuts.append((tuple(T), tuple(R)))
        assignment = dict(result["M"])
        inner_equations = [name for name in system.get_equation_names() if name not in set(R)]
        inner_variables = [name for name in system.get_variable_names() if name not in set(T)]
        if set(assignment) != set(inner_equations) or set(assignment.values()) != set(inner_variables):
            continue
        path = _make_path_from_assignment(
            system,
            T,
            R,
            assignment,
            assignment_cost=float(result["objective_terms"]["assignment_edge_cost"]),
            small_block_threshold=small_block_threshold,
        )
        posthoc_terms = optimization_objective_terms(system, path, roles)
        exact_block_cost = _structure_cost(path)
        objective_terms = dict(result["objective_terms"])
        objective_terms.update(
            {
                "exact_block_structure_cost": float(exact_block_cost),
                "posthoc_total_objective": float(posthoc_terms["total_objective"]),
            }
        )
        path.diagnostics.update(
            {
                "selection_problem": "joint_trm_path_selection",
                "selection_method": "joint_trm_milp_with_posthoc_analysis",
                "joint_iteration": iteration,
                "joint_max_outer_dim": max_outer_dim,
                "joint_milp_success": True,
                "joint_milp_message": result["message"],
                "joint_selection_objective": float(result["fun"]),
                "joint_objective_terms": objective_terms,
                "pair_cost_schedule": pair_costs.as_dict(),
                "joint_binary_variable_count": int(result["binary_variable_count"]),
                "joint_assignment_edge_count": int(result["selected_edge_count"]),
                "joint_candidate_edge_count": int(result["candidate_edge_count"]),
                "optimization_objective": float(posthoc_terms["total_objective"]),
                "optimization_objective_terms": posthoc_terms,
                "diagnostic_summary": {
                    "large_inner_block": bool(path.diagnostics.get("max_inner_block_size", 0) > small_block_threshold),
                    "path_class": path.path_class(),
                    "outer_dim": len(T),
                    "closure_dim": len(R),
                    "execution_strategy": path.execution.get("inner_seed", ""),
                },
            }
        )
        path.scores = dict(path.scores)
        path.scores["joint_selection_objective"] = float(result["fun"])
        path.scores["optimization_objective"] = float(posthoc_terms["total_objective"])
        path.scores["optimization_score"] = -float(posthoc_terms["total_objective"])
        paths.append(path)
        if len(paths) >= top_k:
            break

    for rank, path in enumerate(paths, start=1):
        path.diagnostics["optimization_rank"] = rank
    return paths


def optimize_profile_paths_joint_trmbid(
    system: EquationSystem,
    *,
    top_k: int = 5,
    max_pairs: int = 80,
    include_composition_controls: bool = True,
    small_block_threshold: int = 5,
    max_iterations: int | None = None,
    time_limit: float = 20.0,
) -> list[SolutionPath]:
    """Select a structured profile T/R pair and its assignment in one MILP."""

    candidate_pairs = generate_profile_candidate_pairs(
        system,
        max_pairs=max_pairs,
        include_composition_controls=include_composition_controls,
    )
    roles = infer_roles(system)
    paths: list[SolutionPath] = []
    no_good_pair_indexes: set[int] = set()
    attempts = max_iterations or max(10, top_k * 4)

    for iteration in range(1, attempts + 1):
        result = _solve_profile_joint_trm_milp(
            system,
            candidate_pairs,
            roles,
            no_good_pair_indexes=no_good_pair_indexes,
            time_limit=time_limit,
        )
        if not result["success"]:
            break
        pair_index = int(result["pair_index"])
        no_good_pair_indexes.add(pair_index)
        variable_group = result["variable_group"]
        residual_group = result["residual_group"]
        assignment = dict(result["M"])
        T = list(result["T"])
        R = list(result["R"])
        inner_equations = [name for name in system.get_equation_names() if name not in set(R)]
        inner_variables = [name for name in system.get_variable_names() if name not in set(T)]
        if set(assignment) != set(inner_equations) or set(assignment.values()) != set(inner_variables):
            continue
        path = _make_path_from_assignment(
            system,
            T,
            R,
            assignment,
            assignment_cost=float(result["objective_terms"]["profile_assignment_edge_cost"]),
            variable_group=variable_group,
            residual_group=residual_group,
            small_block_threshold=small_block_threshold,
        )
        posthoc_terms = optimization_objective_terms(system, path, roles)
        objective_terms = dict(result["objective_terms"])
        objective_terms.update(
            {
                "exact_block_structure_cost": float(_structure_cost(path)),
                "posthoc_total_objective": float(posthoc_terms["total_objective"]),
            }
        )
        path.diagnostics.update(
            {
                "selection_problem": "profile_joint_trm_path_selection",
                "selection_method": "profile_joint_trm_milp_with_posthoc_analysis",
                "profile_joint_iteration": iteration,
                "profile_pair_index": pair_index,
                "profile_candidate_pair_count": len(candidate_pairs),
                "profile_joint_milp_success": True,
                "profile_joint_milp_message": result["message"],
                "profile_joint_selection_objective": float(result["fun"]),
                "profile_joint_objective_terms": objective_terms,
                "profile_joint_binary_variable_count": int(result["binary_variable_count"]),
                "profile_joint_assignment_edge_count": int(result["selected_edge_count"]),
                "profile_joint_candidate_edge_count": int(result["candidate_edge_count"]),
                "optimization_objective": float(posthoc_terms["total_objective"]),
                "optimization_objective_terms": posthoc_terms,
                "diagnostic_summary": {
                    "large_inner_block": bool(path.diagnostics.get("max_inner_block_size", 0) > small_block_threshold),
                    "path_class": path.path_class(),
                    "outer_dim": len(T),
                    "closure_dim": len(R),
                    "execution_strategy": path.execution.get("inner_seed", ""),
                },
            }
        )
        path.scores = dict(path.scores)
        path.scores["profile_joint_selection_objective"] = float(result["fun"])
        path.scores["optimization_objective"] = float(posthoc_terms["total_objective"])
        path.scores["optimization_score"] = -float(posthoc_terms["total_objective"])
        paths.append(path)
        if len(paths) >= top_k:
            break

    for rank, path in enumerate(paths, start=1):
        path.diagnostics["optimization_rank"] = rank
    return paths
