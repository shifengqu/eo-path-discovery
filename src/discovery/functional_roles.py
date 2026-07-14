from __future__ import annotations

from collections.abc import Mapping


LOCAL_STATE_LIKE = "local_state_like"
BOUNDARY_VARIABLE_LIKE = "boundary_variable_like"
INTERFACE_VARIABLE_LIKE = "interface_variable_like"
PROFILE_VARIABLE_LIKE = "profile_variable_like"
GLOBAL_COUPLING_VARIABLE_LIKE = "global_coupling_variable_like"
ALGEBRAIC_AUXILIARY_LIKE = "algebraic_auxiliary_like"

LOCAL_RELATION_LIKE = "local_relation_like"
BALANCE_LIKE = "balance_like"
CLOSURE_LIKE = "closure_like"
COMPATIBILITY_STRUCTURAL_LIKE = "compatibility_like"
CONSTITUTIVE_RELATION_LIKE = "constitutive_relation_like"
SPECIFICATION_LIKE = "specification_like"
BOUNDARY_CONDITION_LIKE = "boundary_condition_like"

STATE_LIKE = "state_like"
THROUGHPUT_OR_FLUX_LIKE = "throughput_or_flux_like"
DRIVING_FORCE_LIKE = "driving_force_like"
ALLOCATION_OR_SPLIT_LIKE = "allocation_or_split_like"
EXTENT_OR_CONVERSION_LIKE = "extent_or_conversion_like"
INTERFACE_COUPLING_LIKE = "interface_coupling_like"
SPECIFICATION_OR_CONTROL_LIKE = "specification_or_control_like"
CONSTITUTIVE_AUXILIARY_LIKE = "constitutive_auxiliary_like"
PROFILE_LIKE = "profile_like"

CONSERVATION_OR_BALANCE_LIKE = "conservation_or_balance_like"
NORMALIZATION_OR_CLOSURE_LIKE = "normalization_or_closure_like"
CONSTITUTIVE_LAW_LIKE = "constitutive_law_like"
TRANSFER_LAW_LIKE = "transfer_law_like"
COMPATIBILITY_LIKE = "compatibility_like"
SPECIFICATION_EQUATION_LIKE = "specification_like"
BOUNDARY_CONDITION_EQUATION_LIKE = "boundary_condition_like"


VARIABLE_FUNCTIONAL_ROLE_COST = {
    ALLOCATION_OR_SPLIT_LIKE: 0.0,
    EXTENT_OR_CONVERSION_LIKE: 0.05,
    INTERFACE_COUPLING_LIKE: 0.05,
    SPECIFICATION_OR_CONTROL_LIKE: 0.08,
    DRIVING_FORCE_LIKE: 0.18,
    THROUGHPUT_OR_FLUX_LIKE: 0.25,
    PROFILE_LIKE: 0.25,
    STATE_LIKE: 0.7,
    CONSTITUTIVE_AUXILIARY_LIKE: 5.0,
}

EQUATION_FUNCTIONAL_ROLE_COST = {
    NORMALIZATION_OR_CLOSURE_LIKE: 0.0,
    SPECIFICATION_EQUATION_LIKE: 0.0,
    BOUNDARY_CONDITION_EQUATION_LIKE: 0.05,
    COMPATIBILITY_LIKE: 0.2,
    CONSERVATION_OR_BALANCE_LIKE: 0.65,
    TRANSFER_LAW_LIKE: 0.75,
    CONSTITUTIVE_LAW_LIKE: 5.0,
}

VARIABLE_FUNCTIONAL_ROLE_BONUS = {
    ALLOCATION_OR_SPLIT_LIKE: 30.0,
    EXTENT_OR_CONVERSION_LIKE: 28.0,
    INTERFACE_COUPLING_LIKE: 27.0,
    SPECIFICATION_OR_CONTROL_LIKE: 24.0,
    DRIVING_FORCE_LIKE: 23.0,
    THROUGHPUT_OR_FLUX_LIKE: 21.0,
    PROFILE_LIKE: 20.0,
    STATE_LIKE: 14.0,
    CONSTITUTIVE_AUXILIARY_LIKE: 4.0,
}

EQUATION_FUNCTIONAL_ROLE_BONUS = {
    NORMALIZATION_OR_CLOSURE_LIKE: 26.0,
    SPECIFICATION_EQUATION_LIKE: 23.0,
    BOUNDARY_CONDITION_EQUATION_LIKE: 20.0,
    COMPATIBILITY_LIKE: 21.0,
    CONSERVATION_OR_BALANCE_LIKE: 15.0,
    TRANSFER_LAW_LIKE: 12.0,
    CONSTITUTIVE_LAW_LIKE: 6.0,
}


LEGACY_VARIABLE_ROLE_MAP: dict[str, dict[str, object]] = {
    "normalized_distribution_member": {
        "structural": {LOCAL_STATE_LIKE: 0.75},
        "functional": {STATE_LIKE: 0.75},
    },
    "bounded_allocation_scalar": {
        "structural": {GLOBAL_COUPLING_VARIABLE_LIKE: 0.78},
        "functional": {ALLOCATION_OR_SPLIT_LIKE: 0.9},
    },
    "property_state_driver": {
        "structural": {GLOBAL_COUPLING_VARIABLE_LIKE: 0.68, LOCAL_STATE_LIKE: 0.78},
        "functional": {STATE_LIKE: 0.86, DRIVING_FORCE_LIKE: 0.35},
    },
    "profile_coordinate_candidate": {
        "structural": {PROFILE_VARIABLE_LIKE: 0.9},
        "functional": {PROFILE_LIKE: 0.92, STATE_LIKE: 0.35},
    },
    "recycle_equality_member": {
        "structural": {INTERFACE_VARIABLE_LIKE: 0.82, GLOBAL_COUPLING_VARIABLE_LIKE: 0.65},
        "functional": {INTERFACE_COUPLING_LIKE: 0.82, THROUGHPUT_OR_FLUX_LIKE: 0.55},
    },
    "heat_duty_variable": {
        "structural": {INTERFACE_VARIABLE_LIKE: 0.85},
        "functional": {INTERFACE_COUPLING_LIKE: 0.92, THROUGHPUT_OR_FLUX_LIKE: 0.55},
    },
    "enthalpy_or_energy_state": {
        "structural": {LOCAL_STATE_LIKE: 0.8},
        "functional": {STATE_LIKE: 0.84, CONSTITUTIVE_AUXILIARY_LIKE: 0.25},
    },
    "reaction_extent_variable": {
        "structural": {GLOBAL_COUPLING_VARIABLE_LIKE: 0.72},
        "functional": {EXTENT_OR_CONVERSION_LIKE: 0.9, ALLOCATION_OR_SPLIT_LIKE: 0.35},
    },
    "reaction_rate_variable": {
        "structural": {LOCAL_STATE_LIKE: 0.55},
        "functional": {THROUGHPUT_OR_FLUX_LIKE: 0.7},
    },
    "pressure_variable": {
        "structural": {LOCAL_STATE_LIKE: 0.72, GLOBAL_COUPLING_VARIABLE_LIKE: 0.45},
        "functional": {STATE_LIKE: 0.76, DRIVING_FORCE_LIKE: 0.55},
    },
    "flow_variable": {
        "structural": {INTERFACE_VARIABLE_LIKE: 0.55},
        "functional": {THROUGHPUT_OR_FLUX_LIKE: 0.82, INTERFACE_COUPLING_LIKE: 0.35},
    },
    "specification_controlled_variable": {
        "structural": {BOUNDARY_VARIABLE_LIKE: 0.72},
        "functional": {SPECIFICATION_OR_CONTROL_LIKE: 0.72},
    },
    "design_driver_variable": {
        "structural": {BOUNDARY_VARIABLE_LIKE: 0.82, GLOBAL_COUPLING_VARIABLE_LIKE: 0.55},
        "functional": {SPECIFICATION_OR_CONTROL_LIKE: 0.88, DRIVING_FORCE_LIKE: 0.35},
    },
}

LEGACY_EQUATION_ROLE_MAP: dict[str, dict[str, object]] = {
    "normalization_closure": {
        "structural": {CLOSURE_LIKE: 0.9},
        "functional": {NORMALIZATION_OR_CLOSURE_LIKE: 0.92},
    },
    "equality_closure": {
        "structural": {COMPATIBILITY_STRUCTURAL_LIKE: 0.82},
        "functional": {COMPATIBILITY_LIKE: 0.86},
    },
    "local_constitutive_equation": {
        "structural": {LOCAL_RELATION_LIKE: 0.72, CONSTITUTIVE_RELATION_LIKE: 0.62},
        "functional": {CONSTITUTIVE_LAW_LIKE: 0.72},
    },
    "energy_balance_equation": {
        "structural": {BALANCE_LIKE: 0.84},
        "functional": {CONSERVATION_OR_BALANCE_LIKE: 0.88},
    },
    "heat_transfer_equation": {
        "structural": {LOCAL_RELATION_LIKE: 0.65},
        "functional": {TRANSFER_LAW_LIKE: 0.86, CONSTITUTIVE_LAW_LIKE: 0.35},
    },
    "kinetic_equation": {
        "structural": {CONSTITUTIVE_RELATION_LIKE: 0.78},
        "functional": {CONSTITUTIVE_LAW_LIKE: 0.78, CONSERVATION_OR_BALANCE_LIKE: 0.35},
    },
    "pressure_flow_relation": {
        "structural": {CONSTITUTIVE_RELATION_LIKE: 0.68, LOCAL_RELATION_LIKE: 0.62},
        "functional": {TRANSFER_LAW_LIKE: 0.75, CONSTITUTIVE_LAW_LIKE: 0.45},
    },
    "specification_closure": {
        "structural": {SPECIFICATION_LIKE: 0.84, BOUNDARY_CONDITION_LIKE: 0.55},
        "functional": {
            SPECIFICATION_EQUATION_LIKE: 0.9,
            BOUNDARY_CONDITION_EQUATION_LIKE: 0.55,
            NORMALIZATION_OR_CLOSURE_LIKE: 0.35,
        },
    },
    "profile_residual": {
        "structural": {LOCAL_RELATION_LIKE: 0.55, BALANCE_LIKE: 0.4},
        "functional": {CONSERVATION_OR_BALANCE_LIKE: 0.4},
    },
}


def merge_role_scores(existing: dict[str, float], updates: Mapping[str, float]) -> None:
    for role, score in updates.items():
        existing[role] = max(float(existing.get(role, 0.0)), float(score))


def variable_role_cost(functional_scores: Mapping[str, float], *, default: float = 5.0) -> float:
    if not functional_scores:
        return default
    return min(
        VARIABLE_FUNCTIONAL_ROLE_COST.get(role, default) / max(float(score), 1e-6)
        for role, score in functional_scores.items()
    )


def equation_role_cost(functional_scores: Mapping[str, float], *, default: float = 5.0) -> float:
    if not functional_scores:
        return default
    return min(
        EQUATION_FUNCTIONAL_ROLE_COST.get(role, default) / max(float(score), 1e-6)
        for role, score in functional_scores.items()
    )
