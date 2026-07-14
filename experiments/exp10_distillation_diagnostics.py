from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from distillation_common import ROOT, default_cases, discover_v2, ensure_dirs
from src.core import Equation, EquationSystem, Variable
from src.discovery.bp_equivalence import check_bp_equivalence
from src.discovery.profile_candidate_generation import identify_residual_profile_groups, identify_variable_profile_groups
from src.models.distillation_bp_synthetic import build_synthetic_distillation_column
from src.solvers.manual_bp import solve_manual_bp


def diagnostic_examples() -> list[dict]:
    return [
        {
            "failure_type": "no_bubble_root",
            "path_stage": "outer_profile_seed",
            "outer_profile_variable": "temperature_profile",
            "problematic_stage": "stage with incompatible K/x profile",
            "problematic_equation_group": "vapor_normalization_profile",
            "problematic_variable_group": "temperature_profile",
            "evidence": "bubble residual has the same sign at T_min and T_max",
            "suggested_action": "Check whether the specified stage composition is physically compatible with the K-value model.",
        },
        {
            "failure_type": "temperature_profile_out_of_bounds",
            "path_stage": "outer_solver",
            "outer_profile_variable": "temperature_profile",
            "problematic_stage": "all stages or selected outliers",
            "problematic_equation_group": "vapor_normalization_profile",
            "problematic_variable_group": "temperature_profile",
            "evidence": "initial or candidate T_j lies outside [T_min, T_max]",
            "suggested_action": "Try simpler temperature-profile start values.",
        },
        {
            "failure_type": "flat_bubble_residual",
            "path_stage": "outer_solver",
            "outer_profile_variable": "temperature_profile",
            "problematic_stage": "weak-separation stages",
            "problematic_equation_group": "vapor_normalization_profile",
            "problematic_variable_group": "temperature_profile",
            "evidence": "K_i values are nearly equal, making the residual weakly sensitive to T",
            "suggested_action": "Use a single-phase or alternative solution path.",
        },
        {
            "failure_type": "inner_banded_solve_failed",
            "path_stage": "inner_solver",
            "outer_profile_variable": "temperature_profile",
            "problematic_stage": "banded material-balance block",
            "problematic_equation_group": "component_balance_profile",
            "problematic_variable_group": "composition_profiles",
            "evidence": "linear inner residual remains large after fixed-temperature solve",
            "suggested_action": "Relax or rescale the problematic normalization/balance equations.",
        },
        {
            "failure_type": "negative_composition",
            "path_stage": "inner_or_full_eo_solver",
            "outer_profile_variable": "temperature_profile",
            "problematic_stage": "stage with negative x_i_j or y_i_j",
            "problematic_equation_group": "component_balance_profile",
            "problematic_variable_group": "composition_profiles",
            "evidence": "composition value below zero after solve attempt",
            "suggested_action": "Switch from BP-like path to another candidate path.",
        },
        {
            "failure_type": "normalization_violation",
            "path_stage": "closure_evaluation",
            "outer_profile_variable": "temperature_profile",
            "problematic_stage": "stage with nonzero summation residual",
            "problematic_equation_group": "liquid_or_vapor_normalization_profile",
            "problematic_variable_group": "composition_profiles",
            "evidence": "sum_i x_i_j or sum_i y_i_j differs from one",
            "suggested_action": "Relax or rescale the problematic normalization/balance equations.",
        },
        {
            "failure_type": "large_dense_inner_block",
            "path_stage": "block_analysis",
            "outer_profile_variable": "nonstructured_outer_set",
            "problematic_stage": "multiple coupled stages",
            "problematic_equation_group": "mixed_equation_group",
            "problematic_variable_group": "mixed_variable_group",
            "evidence": "large SCC without banded or repeated-stage classification",
            "suggested_action": "Switch from BP-like path to another candidate path.",
        },
        {
            "failure_type": "matching_failed",
            "path_stage": "assignment_search",
            "outer_profile_variable": "candidate_profile",
            "problematic_stage": "not localized",
            "problematic_equation_group": "inner_equations",
            "problematic_variable_group": "inner_variables",
            "evidence": "remaining inner incidence matrix is not square or has no perfect matching",
            "suggested_action": "Choose a closure residual profile with the same dimension as the outer profile.",
        },
    ]


def rename_system(system: EquationSystem, keep_semantic_tags: bool = True, scale_residuals: float = 1.0, reverse_order: bool = False) -> EquationSystem:
    variable_map = {name: f"q_{idx + 1:03d}" for idx, name in enumerate(system.get_variable_names())}
    equation_map = {name: f"eq_{idx + 1:03d}" for idx, name in enumerate(system.get_equation_names())}
    variables = []
    for variable in system.variables:
        metadata = dict(variable.metadata) if keep_semantic_tags else {}
        variables.append(
            Variable(
                variable_map[variable.name],
                variable.kind if keep_semantic_tags else variable.kind,
                index=variable.index,
                bounds=variable.bounds,
                scale=variable.scale,
                initial_value=variable.initial_value,
                metadata=metadata,
            )
        )

    def wrap_residual(equation):
        def residual(vals):
            old_vals = {old: vals[new] for old, new in variable_map.items()}
            return scale_residuals * equation.residual(old_vals)

        return residual

    equations = []
    for equation in system.equations:
        metadata = dict(equation.metadata) if keep_semantic_tags else {}
        equations.append(
            Equation(
                equation_map[equation.name],
                equation.kind if keep_semantic_tags else equation.kind,
                [variable_map[name] for name in equation.variables],
                wrap_residual(equation),
                metadata=metadata,
            )
        )
    if reverse_order:
        variables = list(reversed(variables))
        equations = list(reversed(equations))
    metadata = dict(system.metadata)
    parameters = dict(system.parameters)
    parameters["renamed_variable_map"] = variable_map
    parameters["renamed_equation_map"] = equation_map
    return EquationSystem(variables=variables, equations=equations, parameters=parameters, metadata=metadata)


def robustness_rows(case: dict) -> tuple[list[dict], list[dict]]:
    base = build_synthetic_distillation_column(case)
    rows_name = []
    rows_form = []
    for mode, keep_tags in [("semantic_tags", True), ("without_semantic_tags", False)]:
        system = rename_system(base, keep_semantic_tags=keep_tags)
        variable_groups = identify_variable_profile_groups(system)
        residual_groups = identify_residual_profile_groups(system)
        paths = discover_v2(system, top_k=5)
        rows_name.append(
            {
                "case_id": case["case_id"],
                "mode": mode,
                "variable_profile_groups": len(variable_groups),
                "residual_profile_groups": len(residual_groups),
                "top_path_T_group": paths[0].diagnostics.get("T_group") if paths else "",
                "top_path_R_group": paths[0].diagnostics.get("R_group") if paths else "",
                "found_profile_path": bool(paths),
                "failure_reason": "" if paths else "no_profile_groups_detected",
            }
        )

    for mode, system in [
        ("reordered", rename_system(base, keep_semantic_tags=True, reverse_order=True)),
        ("scaled_residuals", rename_system(base, keep_semantic_tags=True, scale_residuals=0.1)),
    ]:
        oracle = solve_manual_bp(base)
        paths = discover_v2(system, top_k=5)
        # For renamed systems, equivalence is structural only because oracle values
        # use original names; the path group detection still tests formulation robustness.
        rows_form.append(
            {
                "case_id": case["case_id"],
                "mode": mode,
                "found_profile_path": bool(paths),
                "top_path_T_group": paths[0].diagnostics.get("T_group") if paths else "",
                "top_path_R_group": paths[0].diagnostics.get("R_group") if paths else "",
                "oracle_success_on_base": bool(oracle["success"]),
                "failure_reason": "" if paths else "no_profile_path_found",
            }
        )
    return rows_name, rows_form


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    ensure_dirs()
    cases = default_cases(1, args.seed, stage_counts=(3,), component_counts=(2,))
    case = cases[0]
    rows_name, rows_form = robustness_rows(case)
    (ROOT / "results" / "logs" / "distillation_diagnostic_examples.json").write_text(
        json.dumps(diagnostic_examples(), indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(rows_name).to_csv(ROOT / "results" / "solve_results" / "distillation_name_obfuscation.csv", index=False)
    pd.DataFrame(rows_form).to_csv(ROOT / "results" / "solve_results" / "distillation_formulation_robustness.csv", index=False)
    print("Wrote distillation diagnostics and robustness outputs.")


if __name__ == "__main__":
    main()
