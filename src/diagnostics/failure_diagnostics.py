from __future__ import annotations

from typing import Any


SUGGESTED_ACTIONS = {
    "matching_failed": "Check the selected tear variables and closure residuals; the remaining incidence graph has no perfect assignment.",
    "large_inner_block": "Try a different closure residual or recursively decompose the remaining block.",
    "outer_variable_out_of_bounds": "Check the physical bounds and initial interval for the coordination variable.",
    "no_two_phase_root": "The condition may correspond to a single-phase region. Try an alternative solution path or check phase specification.",
    "outer_solver_failed": "Inspect closure residual signs and inner solve residuals; try a safer bracket or alternate coordination variable.",
    "inner_solver_failed": "Inspect the inner equations after fixing the coordination variables and use better inner start values.",
    "negative_composition": "Check outer variable bounds, phase specification, or composition start values.",
    "normalization_violation": "Check composition normalization equations and closure residual selection.",
    "full_eo_solver_failed": "Use a path-based warm start or increase full-space solve budget.",
}


def build_diagnostic(
    failure_type: str,
    evidence: dict[str, Any],
    case_id: int | str | None = None,
    path_id: int | str | None = None,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "path_id": path_id,
        "failure_type": failure_type,
        "evidence": evidence,
        "suggested_action": SUGGESTED_ACTIONS.get(failure_type, "Inspect the structured evidence and revise the path."),
    }


def diagnostic_examples() -> list[dict[str, Any]]:
    return [
        build_diagnostic(
            "matching_failed",
            {"inner_equations": 7, "inner_variables": 7, "perfect_matching": False},
            case_id="example",
            path_id="candidate_0",
        ),
        build_diagnostic(
            "large_inner_block",
            {"max_inner_block_size": 12, "small_block_threshold": 5},
            case_id="example",
            path_id="candidate_1",
        ),
        build_diagnostic(
            "outer_variable_out_of_bounds",
            {"variable": "beta", "attempted_value": 1.2, "bounds": [0.0, 1.0]},
            case_id="example",
            path_id="candidate_2",
        ),
        build_diagnostic(
            "no_two_phase_root",
            {"RR(0)": -0.2, "RR(1)": -0.5},
            case_id="example",
            path_id="manual_rr",
        ),
        build_diagnostic(
            "outer_solver_failed",
            {"closure_residual_lower": 0.1, "closure_residual_upper": 0.2},
            case_id="example",
            path_id="candidate_3",
        ),
        build_diagnostic(
            "inner_solver_failed",
            {"inner_residual_norm": 1e-2, "max_nfev": 200},
            case_id="example",
            path_id="candidate_4",
        ),
        build_diagnostic(
            "negative_composition",
            {"min_x": -0.01, "min_y": 0.02},
            case_id="example",
            path_id="full_eo",
        ),
        build_diagnostic(
            "normalization_violation",
            {"sum_x_minus_1": 0.03, "sum_y_minus_1": -0.02},
            case_id="example",
            path_id="full_eo",
        ),
        build_diagnostic(
            "full_eo_solver_failed",
            {"final_residual_norm": 1e-3, "nfev": 40},
            case_id="example",
            path_id="random_full_eo",
        ),
    ]
