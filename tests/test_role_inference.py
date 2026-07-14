from __future__ import annotations

import numpy as np

from src.discovery.role_inference import (
    BOUNDED_ALLOCATION_SCALAR,
    EQUALITY_CLOSURE,
    NORMALIZATION_CLOSURE,
    NORMALIZED_DISTRIBUTION_MEMBER,
    PROFILE_COORDINATE_CANDIDATE,
    PROPERTY_STATE_DRIVER,
    infer_roles,
)
from src.models.role_motif_generator import (
    build_bounded_split_motif,
    build_normalized_simplex_motif,
    build_property_state_motif,
    build_recycle_equality_motif,
    build_stage_profile_motif,
    obfuscate_system,
    role_motif_builders,
)


def test_obfuscation_preserves_residual_values():
    system = build_bounded_split_motif()
    obfuscated = obfuscate_system(system)
    old_values = system.default_initial_values()
    new_values = {new: old_values[old] for old, new in obfuscated.metadata["variable_name_map"].items()}
    assert np.allclose(
        system.evaluate_residual_vector(old_values),
        obfuscated.evaluate_residual_vector(new_values),
    )


def test_role_inference_detects_semantic_motifs():
    checks = [
        (build_normalized_simplex_motif(), "variable", NORMALIZED_DISTRIBUTION_MEMBER),
        (build_bounded_split_motif(), "variable", BOUNDED_ALLOCATION_SCALAR),
        (build_property_state_motif(), "variable", PROPERTY_STATE_DRIVER),
        (build_recycle_equality_motif(), "equation", EQUALITY_CLOSURE),
        (build_stage_profile_motif(), "variable", PROFILE_COORDINATE_CANDIDATE),
    ]
    for system, object_type, role in checks:
        result = infer_roles(system)
        if object_type == "variable":
            assert result.variables_with_role(role)
        else:
            assert result.equations_with_role(role)


def test_role_inference_detects_neutral_name_motifs():
    expected = {
        "normalized_simplex": ("variable", NORMALIZED_DISTRIBUTION_MEMBER),
        "bounded_split": ("variable", BOUNDED_ALLOCATION_SCALAR),
        "property_state": ("variable", PROPERTY_STATE_DRIVER),
        "recycle_equality": ("equation", EQUALITY_CLOSURE),
        "stage_profile": ("variable", PROFILE_COORDINATE_CANDIDATE),
    }
    passed = 0
    for name, builder in role_motif_builders().items():
        object_type, role = expected[name]
        result = infer_roles(builder(obfuscate=True))
        hits = result.variables_with_role(role) if object_type == "variable" else result.equations_with_role(role)
        passed += bool(hits)
    assert passed == len(expected)


def test_normalization_closure_role_is_structural_not_name_based():
    result = infer_roles(build_normalized_simplex_motif(obfuscate=True))
    assert result.equations_with_role(NORMALIZATION_CLOSURE)
    assert result.variables_with_role(NORMALIZED_DISTRIBUTION_MEMBER)
