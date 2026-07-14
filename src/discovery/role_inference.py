from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from src.core import EquationSystem
from src.discovery.functional_roles import (
    ALLOCATION_OR_SPLIT_LIKE,
    CONSERVATION_OR_BALANCE_LIKE,
    CONSTITUTIVE_AUXILIARY_LIKE,
    CONSTITUTIVE_LAW_LIKE,
    DRIVING_FORCE_LIKE,
    EXTENT_OR_CONVERSION_LIKE,
    INTERFACE_COUPLING_LIKE,
    LEGACY_EQUATION_ROLE_MAP,
    LEGACY_VARIABLE_ROLE_MAP,
    NORMALIZATION_OR_CLOSURE_LIKE,
    PROFILE_LIKE,
    SPECIFICATION_OR_CONTROL_LIKE,
    STATE_LIKE,
    THROUGHPUT_OR_FLUX_LIKE,
    merge_role_scores,
)


NORMALIZED_DISTRIBUTION_MEMBER = "normalized_distribution_member"
NORMALIZATION_CLOSURE = "normalization_closure"
BOUNDED_ALLOCATION_SCALAR = "bounded_allocation_scalar"
PROPERTY_STATE_DRIVER = "property_state_driver"
PROFILE_COORDINATE_CANDIDATE = "profile_coordinate_candidate"
PROFILE_RESIDUAL = "profile_residual"
EQUALITY_CLOSURE = "equality_closure"
RECYCLE_EQUALITY_MEMBER = "recycle_equality_member"
LOCAL_CONSTITUTIVE_EQUATION = "local_constitutive_equation"
ENERGY_BALANCE_EQUATION = "energy_balance_equation"
HEAT_DUTY_VARIABLE = "heat_duty_variable"
ENTHALPY_OR_ENERGY_STATE = "enthalpy_or_energy_state"
HEAT_TRANSFER_EQUATION = "heat_transfer_equation"
REACTION_EXTENT_VARIABLE = "reaction_extent_variable"
REACTION_RATE_VARIABLE = "reaction_rate_variable"
KINETIC_EQUATION = "kinetic_equation"
PRESSURE_VARIABLE = "pressure_variable"
FLOW_VARIABLE = "flow_variable"
PRESSURE_FLOW_RELATION = "pressure_flow_relation"
SPECIFICATION_CLOSURE = "specification_closure"
SPECIFICATION_CONTROLLED_VARIABLE = "specification_controlled_variable"
DESIGN_DRIVER_VARIABLE = "design_driver_variable"


@dataclass
class RoleInferenceResult:
    variable_roles: dict[str, set[str]] = field(default_factory=dict)
    equation_roles: dict[str, set[str]] = field(default_factory=dict)
    variable_evidence: dict[str, list[str]] = field(default_factory=dict)
    equation_evidence: dict[str, list[str]] = field(default_factory=dict)
    variable_structural_roles: dict[str, dict[str, float]] = field(default_factory=dict)
    equation_structural_roles: dict[str, dict[str, float]] = field(default_factory=dict)
    variable_functional_roles: dict[str, dict[str, float]] = field(default_factory=dict)
    equation_functional_roles: dict[str, dict[str, float]] = field(default_factory=dict)
    # finite-difference gradients at the default probe point, captured once during
    # inference so downstream cost models can reuse numerical signatures
    equation_gradients: dict[str, dict[str, float]] = field(default_factory=dict)

    def gradient(self, equation_name: str) -> dict[str, float]:
        return self.equation_gradients.get(equation_name, {})

    def add_variable_role(self, name: str, role: str, evidence: str) -> None:
        self.variable_roles.setdefault(name, set()).add(role)
        self.variable_evidence.setdefault(name, []).append(evidence)
        mapping = LEGACY_VARIABLE_ROLE_MAP.get(role)
        if mapping:
            merge_role_scores(self.variable_structural_roles.setdefault(name, {}), mapping.get("structural", {}))
            merge_role_scores(self.variable_functional_roles.setdefault(name, {}), mapping.get("functional", {}))

    def add_equation_role(self, name: str, role: str, evidence: str) -> None:
        self.equation_roles.setdefault(name, set()).add(role)
        self.equation_evidence.setdefault(name, []).append(evidence)
        mapping = LEGACY_EQUATION_ROLE_MAP.get(role)
        if mapping:
            merge_role_scores(self.equation_structural_roles.setdefault(name, {}), mapping.get("structural", {}))
            merge_role_scores(self.equation_functional_roles.setdefault(name, {}), mapping.get("functional", {}))

    def add_variable_functional_role(self, name: str, role: str, score: float, evidence: str) -> None:
        merge_role_scores(self.variable_functional_roles.setdefault(name, {}), {role: score})
        self.variable_evidence.setdefault(name, []).append(evidence)

    def add_equation_functional_role(self, name: str, role: str, score: float, evidence: str) -> None:
        merge_role_scores(self.equation_functional_roles.setdefault(name, {}), {role: score})
        self.equation_evidence.setdefault(name, []).append(evidence)

    def has_variable_role(self, name: str, role: str) -> bool:
        return role in self.variable_roles.get(name, set())

    def has_equation_role(self, name: str, role: str) -> bool:
        return role in self.equation_roles.get(name, set())

    def variables_with_role(self, role: str) -> list[str]:
        return sorted(name for name, roles in self.variable_roles.items() if role in roles)

    def equations_with_role(self, role: str) -> list[str]:
        return sorted(name for name, roles in self.equation_roles.items() if role in roles)

    def has_variable_functional_role(self, name: str, role: str) -> bool:
        return role in self.variable_functional_roles.get(name, {})

    def has_equation_functional_role(self, name: str, role: str) -> bool:
        return role in self.equation_functional_roles.get(name, {})

    def variables_with_functional_role(self, role: str, *, min_score: float = 0.0) -> list[str]:
        return sorted(
            name
            for name, scores in self.variable_functional_roles.items()
            if float(scores.get(role, 0.0)) >= min_score
        )

    def equations_with_functional_role(self, role: str, *, min_score: float = 0.0) -> list[str]:
        return sorted(
            name
            for name, scores in self.equation_functional_roles.items()
            if float(scores.get(role, 0.0)) >= min_score
        )

    def variable_role_scores(self, name: str) -> dict[str, float]:
        return dict(self.variable_functional_roles.get(name, {}))

    def equation_role_scores(self, name: str) -> dict[str, float]:
        return dict(self.equation_functional_roles.get(name, {}))

    def to_records(self) -> list[dict[str, str]]:
        records: list[dict[str, str]] = []
        variable_names = sorted(
            set(self.variable_roles)
            | set(self.variable_structural_roles)
            | set(self.variable_functional_roles)
            | set(self.variable_evidence)
        )
        for name in variable_names:
            roles = self.variable_roles.get(name, set())
            functional = self.variable_functional_roles.get(name, {})
            structural = self.variable_structural_roles.get(name, {})
            records.append(
                {
                    "object_type": "variable",
                    "name": name,
                    "roles": ";".join(sorted(roles)),
                    "structural_roles": ";".join(f"{role}:{score:.2f}" for role, score in sorted(structural.items())),
                    "functional_roles": ";".join(f"{role}:{score:.2f}" for role, score in sorted(functional.items())),
                    "role_scores": ";".join(f"{role}:{score:.2f}" for role, score in sorted(functional.items())),
                    "confidence": f"{max(functional.values(), default=0.0):.2f}",
                    "evidence": "; ".join(self.variable_evidence.get(name, [])),
                }
            )
        equation_names = sorted(
            set(self.equation_roles)
            | set(self.equation_structural_roles)
            | set(self.equation_functional_roles)
            | set(self.equation_evidence)
        )
        for name in equation_names:
            roles = self.equation_roles.get(name, set())
            functional = self.equation_functional_roles.get(name, {})
            structural = self.equation_structural_roles.get(name, {})
            records.append(
                {
                    "object_type": "equation",
                    "name": name,
                    "roles": ";".join(sorted(roles)),
                    "structural_roles": ";".join(f"{role}:{score:.2f}" for role, score in sorted(structural.items())),
                    "functional_roles": ";".join(f"{role}:{score:.2f}" for role, score in sorted(functional.items())),
                    "role_scores": ";".join(f"{role}:{score:.2f}" for role, score in sorted(functional.items())),
                    "confidence": f"{max(functional.values(), default=0.0):.2f}",
                    "evidence": "; ".join(self.equation_evidence.get(name, [])),
                }
            )
        return records


def _is_bounded_unit_interval(bounds: tuple[float | None, float | None]) -> bool:
    lo, hi = bounds
    if lo is None or hi is None:
        return False
    return float(lo) >= -1e-12 and float(hi) <= 1.0 + 1e-12


def _variable_degree(system: EquationSystem) -> dict[str, int]:
    degree = {name: 0 for name in system.get_variable_names()}
    for equation in system.equations:
        for variable_name in equation.variables:
            if variable_name in degree:
                degree[variable_name] += 1
    return degree


def _finite_number(value: float | None) -> bool:
    return value is not None and np.isfinite(value)


def _has_signed_wide_bounds(variable) -> bool:
    lo, hi = variable.bounds
    if not (_finite_number(lo) and _finite_number(hi)):
        return False
    if float(lo) >= 0.0 or float(hi) <= 0.0:
        return False
    return max(abs(float(lo)), abs(float(hi)), abs(variable.scale)) >= 1.0e4


def _has_positive_moderate_bounds(variable) -> bool:
    lo, hi = variable.bounds
    if lo is None or float(lo) < -1e-12:
        return False
    if float(lo) > 1e-12:
        return False
    if hi is None:
        return variable.scale <= 1.0e4
    return float(hi) <= 1.0e4 and variable.scale <= 1.0e4


def _has_high_positive_scale(variable) -> bool:
    lo, hi = variable.bounds
    if _has_signed_wide_bounds(variable):
        return False
    if variable.scale >= 1.0e4:
        return True
    if _finite_number(lo) and _finite_number(hi):
        return min(abs(float(lo)), abs(float(hi))) >= 1.0e4
    return False


def _has_enthalpy_like_scale(variable) -> bool:
    lo, hi = variable.bounds
    if lo is None or float(lo) < -1e-12:
        return False
    if hi is None:
        return False
    upper = float(hi)
    return 1.0e4 <= max(abs(variable.scale), abs(upper)) <= 2.0e5


def _active_gradient(
    system: EquationSystem,
    equation_name: str,
    values: dict[str, float],
    *,
    threshold: float = 1e-9,
) -> dict[str, float]:
    gradient = _finite_difference_gradient(system, equation_name, values)
    return {name: value for name, value in gradient.items() if abs(value) > threshold}


def _default_values(system: EquationSystem) -> dict[str, float]:
    values = system.default_initial_values()
    for variable in system.variables:
        if variable.name in values and np.isfinite(values[variable.name]):
            continue
        lo, hi = variable.bounds
        if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
            values[variable.name] = 0.5 * (float(lo) + float(hi))
        else:
            values[variable.name] = 1.0
    return values


def _finite_difference_gradient(system: EquationSystem, equation_name: str, values: dict[str, float]) -> dict[str, float]:
    equation = system.equation(equation_name)
    gradient: dict[str, float] = {}
    for variable_name in equation.variables:
        if variable_name not in values:
            continue
        variable = system.variable(variable_name)
        base = float(values[variable_name])
        step = max(1e-7, abs(base) * 1e-6, abs(variable.scale) * 1e-6)
        lo, hi = variable.bounds
        can_backward = lo is None or base - step >= float(lo) - 1e-12
        can_forward = hi is None or base + step <= float(hi) + 1e-12
        plus_values = dict(values)
        minus_values = dict(values)
        if can_forward and can_backward:
            plus_values[variable_name] = base + step
            minus_values[variable_name] = base - step
            gradient[variable_name] = (equation.residual(plus_values) - equation.residual(minus_values)) / (2.0 * step)
        elif can_forward:
            plus_values[variable_name] = base + step
            gradient[variable_name] = (equation.residual(plus_values) - equation.residual(values)) / step
        elif can_backward:
            minus_values[variable_name] = base - step
            gradient[variable_name] = (equation.residual(values) - equation.residual(minus_values)) / step
        else:
            gradient[variable_name] = 0.0
    return gradient


def _same_sign_similar_magnitude(values: Iterable[float], relative_tol: float = 0.25) -> bool:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.abs(arr) > 1e-9]
    if len(arr) == 0:
        return False
    if not (np.all(arr > 0.0) or np.all(arr < 0.0)):
        return False
    mags = np.abs(arr)
    return bool(np.max(mags) <= (1.0 + relative_tol) * max(np.min(mags), 1e-12))


def _opposite_sign_similar_magnitude(values: Iterable[float], relative_tol: float = 0.25) -> bool:
    arr = np.asarray(list(values), dtype=float)
    if len(arr) != 2 or np.any(np.abs(arr) <= 1e-9):
        return False
    if arr[0] * arr[1] >= 0.0:
        return False
    mags = np.abs(arr)
    return bool(np.max(mags) <= (1.0 + relative_tol) * max(np.min(mags), 1e-12))


def _has_mixed_sign_active_derivatives(values: Iterable[float]) -> bool:
    arr = np.asarray([value for value in values if abs(value) > 1e-9], dtype=float)
    if len(arr) < 2:
        return False
    return bool(np.any(arr > 0.0) and np.any(arr < 0.0))


def _has_unbalanced_active_derivative_magnitudes(values: Iterable[float], ratio: float = 1.5) -> bool:
    mags = np.asarray([abs(value) for value in values if abs(value) > 1e-9], dtype=float)
    if len(mags) < 2:
        return False
    return bool(float(np.max(mags)) >= ratio * max(float(np.min(mags)), 1e-12))


def _has_finite_bounds(variable) -> bool:
    lo, hi = variable.bounds
    return _finite_number(lo) and _finite_number(hi)


def _has_near_zero_intercept(system: EquationSystem, equation_name: str, values: dict[str, float], active_names: Iterable[str]) -> bool:
    probe_values = dict(values)
    for name in active_names:
        probe_values[name] = 0.0
    scale = max(1.0, abs(system.equation(equation_name).residual(values)))
    return abs(system.equation(equation_name).residual(probe_values)) <= 1e-8 * scale


def _infer_gradient_roles(system: EquationSystem, result: RoleInferenceResult) -> None:
    values = _default_values(system)
    degree = _variable_degree(system)
    for equation in system.equations:
        variables = [name for name in equation.variables if name in system.get_variable_names()]
        if not variables:
            continue
        gradient = _finite_difference_gradient(system, equation.name, values)
        result.equation_gradients[equation.name] = dict(gradient)
        active = {name: value for name, value in gradient.items() if abs(value) > 1e-9}
        bounded_unit = [name for name in variables if _is_bounded_unit_interval(system.variable(name).bounds)]
        if len(variables) >= 2 and len(bounded_unit) == len(variables) and len(active) == len(variables):
            if _same_sign_similar_magnitude(active.values()):
                result.add_equation_role(
                    equation.name,
                    NORMALIZATION_CLOSURE,
                    "finite-difference motif: bounded variables with same-sign equal-gradient residual",
                )
            for variable_name in variables:
                result.add_variable_role(
                    variable_name,
                    NORMALIZED_DISTRIBUTION_MEMBER,
                    f"participates in inferred normalization closure {equation.name}",
                    )
                continue

        if (
            len(variables) == 2
            and len(active) == 2
            and _opposite_sign_similar_magnitude(active.values())
            and _has_near_zero_intercept(system, equation.name, values, active)
            # stream/recycle equalities connect extensive quantities; a bounded
            # unit-interval participant marks a fraction/extent relation instead
            and not any(_is_bounded_unit_interval(system.variable(name).bounds) for name in variables)
        ):
            result.add_equation_role(
                equation.name,
                EQUALITY_CLOSURE,
                "finite-difference motif: two-variable equality residual",
            )
            for variable_name in variables:
                result.add_variable_role(
                    variable_name,
                    RECYCLE_EQUALITY_MEMBER,
                    f"participates in inferred equality residual {equation.name}",
                )
            continue

        if len(active) >= 3 and _has_mixed_sign_active_derivatives(active.values()):
            result.add_equation_functional_role(
                equation.name,
                CONSERVATION_OR_BALANCE_LIKE,
                0.62,
                "finite-difference motif: mixed-sign multi-variable residual compatible with balance/conservation",
            )
            if len(active) <= 5:
                result.add_equation_role(
                    equation.name,
                    LOCAL_CONSTITUTIVE_EQUATION,
                    "finite-difference motif: compact mixed-sign algebraic relation",
                )
                for variable_name in active:
                    variable = system.variable(variable_name)
                    result.add_variable_functional_role(
                        variable_name,
                        CONSTITUTIVE_AUXILIARY_LIKE,
                        0.42,
                        f"participates in compact algebraic relation {equation.name}",
                    )
                    if _has_finite_bounds(variable):
                        result.add_variable_functional_role(
                            variable_name,
                            STATE_LIKE,
                            0.55,
                            f"bounded variable participates in compact conservation/constitutive relation {equation.name}",
                        )
                    if _has_finite_bounds(variable) and degree[variable_name] >= 2:
                        result.add_variable_functional_role(
                            variable_name,
                            DRIVING_FORCE_LIKE,
                            0.52,
                            f"bounded repeated variable perturbs compact relation {equation.name}",
                        )
            continue

        if 1 <= len(variables) <= 3 and len(active) >= 1:
            result.add_equation_role(
                equation.name,
                LOCAL_CONSTITUTIVE_EQUATION,
                "finite-difference motif: small local residual not classified as closure/equality",
            )


def _infer_bounded_allocation_roles(system: EquationSystem, result: RoleInferenceResult) -> None:
    degree = _variable_degree(system)
    for variable in system.variables:
        if not _is_bounded_unit_interval(variable.bounds):
            continue
        if result.has_variable_role(variable.name, NORMALIZED_DISTRIBUTION_MEMBER):
            continue
        if degree[variable.name] >= 2:
            result.add_variable_role(
                variable.name,
                BOUNDED_ALLOCATION_SCALAR,
                f"structural motif: bounded scalar appears in {degree[variable.name]} residuals",
            )


def _infer_property_state_roles(system: EquationSystem, result: RoleInferenceResult) -> None:
    degree = _variable_degree(system)
    for variable in system.variables:
        if result.has_variable_role(variable.name, NORMALIZED_DISTRIBUTION_MEMBER):
            continue
        if result.has_variable_role(variable.name, BOUNDED_ALLOCATION_SCALAR):
            continue
        if _is_bounded_unit_interval(variable.bounds):
            continue
        if degree[variable.name] >= 2:
            result.add_variable_role(
                variable.name,
                PROPERTY_STATE_DRIVER,
                f"structural motif: non-simplex variable drives {degree[variable.name]} local residuals",
            )
        if degree[variable.name] >= 4 and _has_finite_bounds(variable):
            result.add_variable_functional_role(
                variable.name,
                SPECIFICATION_OR_CONTROL_LIKE,
                0.65,
                f"structural motif: bounded high-leverage variable appears in {degree[variable.name]} residuals",
            )


def _infer_banded_profile_roles(system: EquationSystem, result: RoleInferenceResult) -> None:
    matrix = system.incidence_matrix()
    if matrix.size == 0:
        return
    equality_count = sum(1 for equation in system.equations if result.has_equation_role(equation.name, EQUALITY_CLOSURE))
    if equality_count >= max(1, int(0.5 * len(system.equations))):
        return
    n_rows, n_cols = matrix.shape
    if n_rows < 3 or n_cols < 3:
        return
    row_scale = max(n_rows - 1, 1)
    col_scale = max(n_cols - 1, 1)
    nonzero = np.argwhere(matrix > 0)
    if len(nonzero) == 0:
        return
    band_width = 0.30
    normalized_distances = [abs((row / row_scale) - (col / col_scale)) for row, col in nonzero]
    banded_ratio = sum(distance <= band_width for distance in normalized_distances) / len(normalized_distances)
    has_neighbor_coupling = any(0.02 < distance <= band_width for distance in normalized_distances)
    density = len(nonzero) / float(n_rows * n_cols)
    if banded_ratio < 0.78 or not has_neighbor_coupling or density > 0.65:
        return
    for variable in system.variables:
        if result.has_variable_role(variable.name, NORMALIZED_DISTRIBUTION_MEMBER):
            continue
        result.add_variable_role(
            variable.name,
            PROFILE_COORDINATE_CANDIDATE,
            "incidence motif: ordered banded variable-equation profile",
        )
    for equation in system.equations:
        result.add_equation_role(
            equation.name,
            PROFILE_RESIDUAL,
            "incidence motif: ordered banded variable-equation profile",
        )


def _infer_energy_heat_roles(system: EquationSystem, result: RoleInferenceResult) -> None:
    degree = _variable_degree(system)
    values = _default_values(system)

    for variable in system.variables:
        if result.has_variable_role(variable.name, NORMALIZED_DISTRIBUTION_MEMBER):
            continue
        if _has_signed_wide_bounds(variable) and degree[variable.name] >= 2:
            result.add_variable_role(
                variable.name,
                HEAT_DUTY_VARIABLE,
                f"structural motif: signed wide-range variable appears in {degree[variable.name]} residuals",
            )
            continue
        if _has_enthalpy_like_scale(variable) and degree[variable.name] >= 2:
            if not result.has_variable_role(variable.name, PRESSURE_VARIABLE):
                result.add_variable_role(
                    variable.name,
                    ENTHALPY_OR_ENERGY_STATE,
                    "scale/bounds motif: positive high-magnitude state compatible with enthalpy or energy",
                )

    for variable in system.variables:
        if result.has_variable_role(variable.name, NORMALIZED_DISTRIBUTION_MEMBER):
            continue
        if result.has_variable_role(variable.name, HEAT_DUTY_VARIABLE):
            continue
        if degree[variable.name] < 2:
            continue
        if not _has_enthalpy_like_scale(variable):
            continue
        incident_equations = [equation for equation in system.equations if variable.name in equation.variables]
        has_dense_balance = False
        has_compact_boundary_relation = False
        for equation in incident_equations:
            active = _active_gradient(system, equation.name, values)
            if variable.name not in active:
                continue
            if len(active) >= 4 and _has_mixed_sign_active_derivatives(active.values()):
                has_dense_balance = True
            if len(active) <= 3:
                other_names = [name for name in active if name != variable.name and name in system.get_variable_names()]
                if any(not _has_enthalpy_like_scale(system.variable(name)) for name in other_names):
                    has_compact_boundary_relation = True
        if has_dense_balance and has_compact_boundary_relation:
            result.add_variable_role(
                variable.name,
                HEAT_DUTY_VARIABLE,
                "structural motif: high-magnitude boundary variable couples dense balance with compact transfer relation",
            )

    heat_duty_names = set(result.variables_with_role(HEAT_DUTY_VARIABLE))
    enthalpy_names = set(result.variables_with_role(ENTHALPY_OR_ENERGY_STATE)).difference(heat_duty_names)
    for equation in system.equations:
        variables = set(equation.variables)
        active = _active_gradient(system, equation.name, values)
        if (
            not result.has_equation_role(equation.name, ENERGY_BALANCE_EQUATION)
            and len(variables.intersection(enthalpy_names)) >= 2
            and len(active) >= 4
            and _has_mixed_sign_active_derivatives(active.values())
        ):
            result.add_equation_role(
                equation.name,
                ENERGY_BALANCE_EQUATION,
                "structural motif: multiple enthalpy/energy states in dense conservation residual",
            )
        if not variables.intersection(heat_duty_names):
            continue
        high_scale_state_names = [
            name
            for name in variables
            if name in system.get_variable_names()
            and name not in heat_duty_names
            and system.variable(name).scale >= 100.0
            and _has_finite_bounds(system.variable(name))
        ]
        if variables.intersection(enthalpy_names):
            result.add_equation_role(
                equation.name,
                ENERGY_BALANCE_EQUATION,
                "structural motif: heat-duty variable coupled to enthalpy/energy state",
            )
        elif len(active) >= 4 and len(high_scale_state_names) >= 2:
            result.add_equation_role(
                equation.name,
                HEAT_TRANSFER_EQUATION,
                "structural motif: heat-duty variable coupled to high-scale driving-force states",
            )
        elif len(active) >= 4:
            result.add_equation_role(
                equation.name,
                ENERGY_BALANCE_EQUATION,
                "structural motif: interface/heat variable in dense conservation residual",
            )
        if not result.has_equation_role(equation.name, ENERGY_BALANCE_EQUATION) and len(active) >= 3 and len(high_scale_state_names) == 1:
            result.add_equation_role(
                equation.name,
                ENERGY_BALANCE_EQUATION,
                "structural motif: heat-duty variable coupled to high-scale state in compact balance",
            )
        elif not result.has_equation_role(equation.name, ENERGY_BALANCE_EQUATION) and len(active) <= 3:
            result.add_equation_role(
                equation.name,
                HEAT_TRANSFER_EQUATION,
                "structural motif: heat-duty variable in compact transfer relation",
            )

    property_state_names = set(result.variables_with_role(PROPERTY_STATE_DRIVER))
    allocation_names = set(result.variables_with_role(BOUNDED_ALLOCATION_SCALAR))
    distribution_names = set(result.variables_with_role(NORMALIZED_DISTRIBUTION_MEMBER))
    if not property_state_names or not allocation_names or not distribution_names:
        return

    for equation in system.equations:
        if result.has_equation_role(equation.name, NORMALIZATION_CLOSURE):
            continue
        if result.has_equation_role(equation.name, EQUALITY_CLOSURE):
            continue
        variables = set(equation.variables)
        if not variables.intersection(property_state_names):
            continue
        if not variables.intersection(allocation_names):
            continue
        if len(variables.intersection(distribution_names)) < 2:
            continue
        active = _active_gradient(system, equation.name, values)
        if len(active) >= 4:
            result.add_equation_role(
                equation.name,
                ENERGY_BALANCE_EQUATION,
                "structural motif: property state, allocation scalar, and distributions coupled in dense residual",
            )


def _infer_reaction_roles(system: EquationSystem, result: RoleInferenceResult) -> None:
    degree = _variable_degree(system)
    values = _default_values(system)

    candidate_rate_names: set[str] = set()
    for variable in system.variables:
        if result.has_variable_role(variable.name, NORMALIZED_DISTRIBUTION_MEMBER):
            continue
        if result.has_variable_role(variable.name, HEAT_DUTY_VARIABLE):
            continue
        if result.has_variable_role(variable.name, PRESSURE_VARIABLE):
            continue
        if result.has_variable_role(variable.name, PROPERTY_STATE_DRIVER) and not _has_positive_moderate_bounds(variable):
            continue
        if result.has_variable_role(variable.name, FLOW_VARIABLE):
            continue
        if _is_bounded_unit_interval(variable.bounds):
            continue
        if degree[variable.name] >= 2 and _has_positive_moderate_bounds(variable):
            candidate_rate_names.add(variable.name)

    for equation in system.equations:
        variables = set(equation.variables)
        if not variables.intersection(candidate_rate_names):
            continue
        active = _active_gradient(system, equation.name, values)
        if len(active) > 3:
            continue
        if any(result.has_variable_role(name, NORMALIZED_DISTRIBUTION_MEMBER) for name in variables):
            continue
        if any(result.has_variable_role(name, HEAT_DUTY_VARIABLE) for name in variables):
            continue
        if len(active) <= 2 and any(result.has_variable_role(name, RECYCLE_EQUALITY_MEMBER) for name in variables):
            continue
        if any(result.has_variable_role(name, BOUNDED_ALLOCATION_SCALAR) for name in variables):
            continue
        if any(name in system.get_variable_names() and _is_bounded_unit_interval(system.variable(name).bounds) for name in variables):
            continue
        if not _has_unbalanced_active_derivative_magnitudes(active.values()):
            continue
        active_rate_candidates = [name for name in active if name in candidate_rate_names]
        if not active_rate_candidates:
            continue
        rate_name = max(active_rate_candidates, key=lambda name: abs(active[name]))
        result.add_variable_role(
            rate_name,
            REACTION_RATE_VARIABLE,
            f"structural motif: positive moderate-scale variable is dominant in compact kinetic relation {equation.name}",
        )
        result.add_equation_role(
            equation.name,
            KINETIC_EQUATION,
            "structural motif: compact unbalanced relation defining inferred reaction-rate variable",
        )

    rate_names = set(result.variables_with_role(REACTION_RATE_VARIABLE))
    if not rate_names:
        return

    for variable in system.variables:
        if not _is_bounded_unit_interval(variable.bounds):
            continue
        if result.has_variable_role(variable.name, NORMALIZED_DISTRIBUTION_MEMBER):
            continue
        shares_rate_equation = any(
            variable.name in equation.variables
            and bool(rate_names.intersection(equation.variables))
            and len(_active_gradient(system, equation.name, values)) <= 3
            for equation in system.equations
        )
        if shares_rate_equation:
            result.add_variable_role(
                variable.name,
                REACTION_EXTENT_VARIABLE,
                "structural motif: bounded scalar coupled to inferred reaction-rate variable",
            )

    extent_names = set(result.variables_with_role(REACTION_EXTENT_VARIABLE))
    for equation in system.equations:
        variables = set(equation.variables)
        if not variables.intersection(rate_names):
            continue
        active = _active_gradient(system, equation.name, values)
        if (
            len(active) <= 3
            and not variables.intersection(extent_names)
            and not any(result.has_variable_role(name, NORMALIZED_DISTRIBUTION_MEMBER) for name in variables)
            and not any(result.has_variable_role(name, HEAT_DUTY_VARIABLE) for name in variables)
            and not (len(active) <= 2 and any(result.has_variable_role(name, RECYCLE_EQUALITY_MEMBER) for name in variables))
            and _has_unbalanced_active_derivative_magnitudes(active.values())
        ):
            result.add_equation_role(
                equation.name,
                KINETIC_EQUATION,
                "structural motif: compact relation defining inferred reaction-rate variable",
            )


def _infer_pressure_flow_roles(system: EquationSystem, result: RoleInferenceResult) -> None:
    values = _default_values(system)

    for variable in system.variables:
        if result.has_variable_role(variable.name, HEAT_DUTY_VARIABLE):
            continue
        if result.has_variable_role(variable.name, ENTHALPY_OR_ENERGY_STATE):
            continue
        if _has_high_positive_scale(variable):
            result.add_variable_role(
                variable.name,
                PRESSURE_VARIABLE,
                "scale/bounds motif: high-magnitude positive state compatible with pressure",
            )

    pressure_names = set(result.variables_with_role(PRESSURE_VARIABLE))
    if not pressure_names:
        return

    for equation in system.equations:
        variables = set(equation.variables)
        local_pressures = variables.intersection(pressure_names)
        if len(local_pressures) < 2:
            continue
        active = _active_gradient(system, equation.name, values)
        if len(set(active).intersection(local_pressures)) < 2:
            continue
        candidate_flows = [
            name
            for name in variables.difference(pressure_names)
            if name in system.get_variable_names()
            and not result.has_variable_role(name, NORMALIZED_DISTRIBUTION_MEMBER)
            and _has_positive_moderate_bounds(system.variable(name))
        ]
        for variable_name in candidate_flows:
            result.add_variable_role(
                variable_name,
                FLOW_VARIABLE,
                f"structural motif: positive variable coupled to pressure variables in {equation.name}",
            )
        if candidate_flows:
            result.add_equation_role(
                equation.name,
                PRESSURE_FLOW_RELATION,
                "structural motif: residual couples two pressure-like variables and flow-like variable",
            )


def _infer_specification_roles(system: EquationSystem, result: RoleInferenceResult) -> None:
    values = _default_values(system)
    degree = _variable_degree(system)
    controlled_variables: set[str] = set()
    for equation in system.equations:
        active = _active_gradient(system, equation.name, values)
        if len(active) != 1:
            continue
        variable_name = next(iter(active))
        # structural parameter-definition motif: the single active variable appears
        # only in its defining residual, so it is a fixed quantity rather than a
        # process specification that closes an interior degree of freedom
        if degree.get(variable_name, 0) <= 1:
            continue
        variable = system.variable(variable_name)
        if result.has_equation_role(equation.name, NORMALIZATION_CLOSURE):
            continue
        if result.has_equation_role(equation.name, EQUALITY_CLOSURE):
            continue
        if result.has_variable_role(variable_name, PROFILE_COORDINATE_CANDIDATE):
            continue
        if _is_bounded_unit_interval(variable.bounds) or variable.initial_value is not None:
            result.add_equation_role(
                equation.name,
                SPECIFICATION_CLOSURE,
                "finite-difference motif: single-active-variable setpoint/specification residual",
            )
            result.add_variable_role(
                variable_name,
                SPECIFICATION_CONTROLLED_VARIABLE,
                f"participates in inferred specification closure {equation.name}",
            )
            controlled_variables.add(variable_name)

    if not controlled_variables:
        return

    for equation in system.equations:
        variables = set(equation.variables)
        if not variables.intersection(controlled_variables):
            continue
        active = _active_gradient(system, equation.name, values)
        if len(active) < 2:
            continue
        for variable_name in sorted(variables.difference(controlled_variables)):
            if variable_name not in system.get_variable_names():
                continue
            if result.has_variable_role(variable_name, NORMALIZED_DISTRIBUTION_MEMBER):
                continue
            result.add_variable_role(
                variable_name,
                DESIGN_DRIVER_VARIABLE,
                f"structural motif: non-spec variable influences controlled variable through {equation.name}",
            )


def infer_roles(system: EquationSystem) -> RoleInferenceResult:
    """Infer roles from structure, algebraic signatures, bounds, and numerical probes."""

    result = RoleInferenceResult()
    _infer_gradient_roles(system, result)
    _infer_bounded_allocation_roles(system, result)
    _infer_property_state_roles(system, result)
    _infer_banded_profile_roles(system, result)
    _infer_energy_heat_roles(system, result)
    _infer_pressure_flow_roles(system, result)
    _infer_reaction_roles(system, result)
    _infer_specification_roles(system, result)
    return result
