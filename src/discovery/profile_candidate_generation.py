from __future__ import annotations

from dataclasses import dataclass, field
from functools import reduce
from itertools import product
from math import gcd, isfinite, log10
from typing import Any

from src.core import EquationSystem
from src.discovery.functional_roles import (
    CONSERVATION_OR_BALANCE_LIKE,
    CONSTITUTIVE_LAW_LIKE,
    NORMALIZATION_OR_CLOSURE_LIKE,
    STATE_LIKE,
    THROUGHPUT_OR_FLUX_LIKE,
    TRANSFER_LAW_LIKE,
)
from src.discovery.role_inference import (
    NORMALIZED_DISTRIBUTION_MEMBER,
    RoleInferenceResult,
    infer_roles,
)


@dataclass(frozen=True)
class CandidateGroup:
    name: str
    members: tuple[str, ...]
    kind: str
    role: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "members": list(self.members),
            "kind": self.kind,
            "role": self.role,
            "metadata": dict(self.metadata),
        }


def _is_unit_bounded(bounds: tuple[float | None, float | None]) -> bool:
    lo, hi = bounds
    return lo is not None and hi is not None and float(lo) >= -1e-12 and float(hi) <= 1.0 + 1e-12


def _scale_bucket(scale: float | None) -> float:
    value = 1.0 if scale is None else abs(float(scale))
    if not isfinite(value) or value <= 0.0:
        value = 1.0
    return round(log10(max(value, 1e-12)), 1)


def _bounds_class(bounds: tuple[float | None, float | None]) -> str:
    lo, hi = bounds
    if _is_unit_bounded(bounds):
        return "unit"
    if lo is not None and hi is not None and float(lo) < 0.0 < float(hi):
        return "signed"
    if lo is not None and float(lo) >= 0.0:
        return "nonnegative"
    return "general"


def _prominent_roles(scores: dict[str, float], threshold: float = 0.6) -> tuple[str, ...]:
    return tuple(sorted(role for role, score in scores.items() if float(score) >= threshold))


def _variable_signature(variable, roles: RoleInferenceResult) -> tuple[Any, ...]:
    return (
        _bounds_class(variable.bounds),
        _scale_bucket(variable.scale),
        _prominent_roles(roles.variable_role_scores(variable.name)),
    )


def _equation_signature(equation, roles: RoleInferenceResult) -> tuple[Any, ...]:
    return (_prominent_roles(roles.equation_role_scores(equation.name)),)


def _contiguous_runs(objects: list, signature) -> list[list]:
    runs: list[list] = []
    current: list = []
    previous = None
    for obj in objects:
        value = signature(obj)
        if current and value != previous:
            runs.append(current)
            current = []
        current.append(obj)
        previous = value
    if current:
        runs.append(current)
    return runs


def _inferred_profile_dimension(system: EquationSystem, roles: RoleInferenceResult) -> int | None:
    runs = _contiguous_runs(system.variables, lambda variable: _variable_signature(variable, roles))
    repeated_lengths = [
        len(run)
        for run in runs
        if len(run) >= 3
        and all(not _is_unit_bounded(variable.bounds) for variable in run)
        and all(not roles.has_variable_role(variable.name, NORMALIZED_DISTRIBUTION_MEMBER) for variable in run)
    ]
    if repeated_lengths:
        dimension = reduce(gcd, repeated_lengths)
        if dimension >= 2:
            return int(dimension)
        return int(min(repeated_lengths))

    equation_runs = _contiguous_runs(system.equations, lambda equation: _equation_signature(equation, roles))
    closure_lengths = [
        len(run)
        for run in equation_runs
        if len(run) >= 2
        and all(
            roles.equation_role_scores(equation.name).get(NORMALIZATION_OR_CLOSURE_LIKE, 0.0) >= 0.7
            for equation in run
        )
    ]
    return int(min(closure_lengths)) if closure_lengths else None


def _split_run(run: list, dimension: int) -> list[list]:
    if dimension < 2 or len(run) < dimension or len(run) % dimension != 0:
        return []
    return [run[start : start + dimension] for start in range(0, len(run), dimension)]


def _temperature_like(variables: list, roles: RoleInferenceResult) -> bool:
    bounds = [variable.bounds for variable in variables]
    return all(
        lo is not None
        and hi is not None
        and 150.0 <= float(lo) < float(hi) <= 2000.0
        and roles.variable_role_scores(variable.name).get(STATE_LIKE, 0.0) >= 0.6
        for variable, (lo, hi) in zip(variables, bounds)
    )


def _variable_group_role(variables: list, roles: RoleInferenceResult) -> str:
    if all(_is_unit_bounded(variable.bounds) for variable in variables):
        return "composition_profile"
    if _temperature_like(variables, roles):
        return "temperature_profile"
    if all(
        roles.variable_role_scores(variable.name).get(THROUGHPUT_OR_FLUX_LIKE, 0.0) >= 0.6
        for variable in variables
    ):
        return "flow_profile"
    if all(
        variable.bounds[0] is not None
        and float(variable.bounds[0]) >= 0.0
        and _scale_bucket(variable.scale) <= 4.0
        for variable in variables
    ):
        return "flow_profile"
    return "state_profile"


def _residual_group_role(system: EquationSystem, equations: list, roles: RoleInferenceResult) -> str:
    role_scores = [roles.equation_role_scores(equation.name) for equation in equations]
    if all(scores.get(NORMALIZATION_OR_CLOSURE_LIKE, 0.0) >= 0.7 for scores in role_scores):
        return "normalization_profile"
    if all(scores.get(TRANSFER_LAW_LIKE, 0.0) >= 0.6 for scores in role_scores):
        return "transfer_profile"
    if all(scores.get(CONSTITUTIVE_LAW_LIKE, 0.0) >= 0.6 for scores in role_scores):
        return "constitutive_profile"
    if all(scores.get(CONSERVATION_OR_BALANCE_LIKE, 0.0) >= 0.5 for scores in role_scores):
        incident_scales = [
            _scale_bucket(system.variable(name).scale)
            for equation in equations
            for name in equation.variables
            if name in system.get_variable_names()
        ]
        if incident_scales and max(incident_scales) >= 4.0:
            return "energy_balance_profile"
        return "balance_profile"
    return "residual_profile"


def _group_variables_from_signatures(system: EquationSystem, roles: RoleInferenceResult) -> list[CandidateGroup]:
    dimension = _inferred_profile_dimension(system, roles)
    if dimension is None:
        return []
    runs = _contiguous_runs(system.variables, lambda variable: _variable_signature(variable, roles))
    groups: list[CandidateGroup] = []
    for run in runs:
        for members in _split_run(run, dimension):
            role = _variable_group_role(members, roles)
            index = len(groups)
            groups.append(
                CandidateGroup(
                    name=f"{role}_{index}",
                    members=tuple(variable.name for variable in members),
                    kind="inferred",
                    role=role,
                    metadata={
                        "source": "structural_numerical_inference",
                        "profile_dimension": dimension,
                        "is_structured_profile": True,
                    },
                )
            )
    return sorted(groups, key=lambda group: (_variable_group_priority(group), group.name))


def _group_equations_from_signatures(system: EquationSystem, roles: RoleInferenceResult) -> list[CandidateGroup]:
    dimension = _inferred_profile_dimension(system, roles)
    if dimension is None:
        return []
    runs = _contiguous_runs(system.equations, lambda equation: _equation_signature(equation, roles))
    groups: list[CandidateGroup] = []
    for run in runs:
        for members in _split_run(run, dimension):
            role = _residual_group_role(system, members, roles)
            index = len(groups)
            groups.append(
                CandidateGroup(
                    name=f"{role}_{index}",
                    members=tuple(equation.name for equation in members),
                    kind="inferred",
                    role=role,
                    metadata={
                        "source": "structural_numerical_inference",
                        "profile_dimension": dimension,
                        "is_structured_profile": True,
                    },
                )
            )
    return sorted(groups, key=lambda group: (_residual_group_priority(group), group.name))


def _variable_group_priority(group: CandidateGroup) -> int:
    if group.role == "temperature_profile":
        return 0
    if group.role == "flow_profile":
        return 1
    if group.role == "state_profile":
        return 2
    if group.role == "composition_profile":
        return 5
    return 5


def _residual_group_priority(group: CandidateGroup) -> int:
    if group.role == "normalization_profile":
        return 0
    if group.role == "energy_balance_profile":
        return 1
    if group.role == "balance_profile":
        return 2
    if group.role == "constitutive_profile":
        return 3
    return 5


def identify_variable_profile_groups(
    system: EquationSystem,
    roles: RoleInferenceResult | None = None,
) -> list[CandidateGroup]:
    return _group_variables_from_signatures(system, roles or infer_roles(system))


def identify_residual_profile_groups(
    system: EquationSystem,
    roles: RoleInferenceResult | None = None,
) -> list[CandidateGroup]:
    return _group_equations_from_signatures(system, roles or infer_roles(system))


def generate_profile_candidate_pairs(
    system: EquationSystem,
    max_pairs: int = 24,
    include_composition_controls: bool = True,
) -> list[tuple[CandidateGroup, CandidateGroup]]:
    roles = infer_roles(system)
    variable_groups = identify_variable_profile_groups(system, roles)
    residual_groups = identify_residual_profile_groups(system, roles)
    pairs = [
        (variable_group, residual_group)
        for variable_group, residual_group in product(variable_groups, residual_groups)
        if len(variable_group.members) == len(residual_group.members)
    ]
    if not include_composition_controls:
        pairs = [pair for pair in pairs if pair[0].role != "composition_profile"]
    return sorted(pairs, key=lambda pair: (_variable_group_priority(pair[0]) + _residual_group_priority(pair[1]), pair[0].name, pair[1].name))[:max_pairs]


def is_structured_profile(names: list[str], system: EquationSystem, object_type: str = "variable") -> bool:
    if len(names) <= 1:
        return False
    roles = infer_roles(system)
    groups = (
        identify_variable_profile_groups(system, roles)
        if object_type == "variable"
        else identify_residual_profile_groups(system, roles)
    )
    target = tuple(names)
    return any(group.members == target or set(group.members) == set(target) for group in groups)
