from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs, json_dumps
from src.core import EquationSystem, SolutionPath
from src.discovery.bp_equivalence import check_bp_equivalence, is_bubble_closure_profile, is_temperature_profile_path
from src.discovery.constrained_path_optimization import optimize_profile_paths_constrained
from src.models.distillation_r2_mesh import (
    build_r2_mesh_distillation_column,
    generate_r2_mesh_case,
    r2_reference_oracle_solution,
    r2_reference_solution_values,
)
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=80)
    parser.add_argument("--max-nfev", type=int, default=300)
    return parser.parse_args()


def _case_suite() -> list[dict]:
    specs = [(4, 3, 6201), (5, 3, 6202), (4, 4, 6203)]
    return [
        generate_r2_mesh_case(
            n_stages=n_stages,
            n_components=n_components,
            seed=seed,
            case_id=f"r2_mesh_{index:03d}",
        )
        for index, (n_stages, n_components, seed) in enumerate(specs)
    ]


def _is_thermal_profile_path(system: EquationSystem, path: SolutionPath) -> bool:
    return bool(path.T) and is_temperature_profile_path(system, path) and all(system.equation(name).kind == "energy_balance" for name in path.R)


def _path_label(system: EquationSystem, path: SolutionPath) -> str:
    if is_temperature_profile_path(system, path) and is_bubble_closure_profile(system, path):
        return "bp_like_temperature_vapor_normalization"
    if _is_thermal_profile_path(system, path):
        return "thermal_profile_temperature_energy_balance"
    if is_temperature_profile_path(system, path):
        return "temperature_profile_other_closure"
    return "other_profile_path"


def _case_feature_record(case: dict, reference_residual: float) -> dict:
    return {
        "case_id": case["case_id"],
        "N_stages": int(case["N_stages"]),
        "N_components": int(case["N_components"]),
        "N_variables": int(case["N_stages"]) * (2 * int(case["N_components"]) + 5) + 2,
        "temperature_span": float(np.ptp(case["T_true"])),
        "feed_locations": int(np.sum(np.asarray(case["F"]) > 1e-8)),
        "liquid_withdrawal_locations": int(np.sum(np.asarray(case["W_liq"]) > 1e-8)),
        "vapor_withdrawal_locations": int(np.sum(np.asarray(case["W_vap"]) > 1e-8)),
        "Q_cond_true": float(case["Q_cond_true"]),
        "Q_reb_true": float(case["Q_reb_true"]),
        "reference_residual_norm": reference_residual,
    }


def _solve_and_record(system: EquationSystem, case: dict, solver: str, result: dict) -> dict:
    return {
        "case_id": case["case_id"],
        "solver": solver,
        "success": bool(result["success"]),
        "iterations": result.get("iterations", result.get("outer_iterations")),
        "inner_solves": result.get("inner_solves"),
        "residual_norm": result.get("final_residual_norm", result.get("residual_norm")),
        "failure_reason": result.get("failure_reason", ""),
    }


def main() -> None:
    args = parse_args()
    ensure_result_dirs()
    path_rows: list[dict] = []
    solve_rows: list[dict] = []
    feature_rows: list[dict] = []

    for case in _case_suite():
        system = build_r2_mesh_distillation_column(case)
        reference_values = r2_reference_solution_values(case)
        reference_residual = float(np.linalg.norm(system.evaluate_residual_vector(reference_values)))
        feature_rows.append(_case_feature_record(case, reference_residual))
        oracle = r2_reference_oracle_solution(case)
        paths = optimize_profile_paths_constrained(system, top_k=args.top_k, max_pairs=args.max_pairs)

        full_default = solve_full_eo(system, system.default_initial_values(), max_nfev=args.max_nfev)
        full_reference = solve_full_eo(system, reference_values, max_nfev=args.max_nfev)
        solve_rows.append(_solve_and_record(system, case, "full_eo_default", full_default))
        solve_rows.append(_solve_and_record(system, case, "full_eo_reference_warm_start", full_reference))

        top1_path_result: dict | None = None
        best_bp_path_result: dict | None = None
        for rank, path in enumerate(paths, start=1):
            label = _path_label(system, path)
            should_solve = rank == 1 or label == "bp_like_temperature_vapor_normalization"
            check = check_bp_equivalence(
                system,
                path,
                oracle,
                solve=should_solve,
                tol_T=5e-3,
                tol_residual=1e-5,
            )
            path_result = check.get("path_result") if should_solve else None
            if rank == 1:
                top1_path_result = path_result if path_result is not None else solve_path(system, path, max_nfev=args.max_nfev)
            if label == "bp_like_temperature_vapor_normalization" and best_bp_path_result is None:
                best_bp_path_result = path_result
            path_rows.append(
                {
                    "case_id": case["case_id"],
                    "N_stages": int(case["N_stages"]),
                    "N_components": int(case["N_components"]),
                    "rank": rank,
                    "path_label": label,
                    "T": json_dumps(path.T),
                    "R": json_dumps(path.R),
                    "bp_equivalent": bool(check["bp_equivalent"]),
                    "T_error_vs_reference": check.get("T_error_vs_oracle"),
                    "path_residual_norm": check.get("residual_norm"),
                    "failure_reason": check.get("failure_reason", ""),
                    "max_inner_block_size": path.diagnostics.get("max_inner_block_size", path.max_inner_block_size()),
                    "inner_block_class": path.diagnostics.get("inner_block_class"),
                    "path_class": path.path_class(),
                    "optimization_objective": path.diagnostics.get("optimization_objective"),
                    "objective_terms": json_dumps(path.diagnostics.get("optimization_objective_terms", {})),
                }
            )

        if top1_path_result is not None:
            solve_rows.append(_solve_and_record(system, case, "top1_discovered_path", top1_path_result))
            if top1_path_result.get("values"):
                solve_rows.append(_solve_and_record(system, case, "top1_path_warm_full_eo", solve_full_eo(system, top1_path_result["values"], max_nfev=args.max_nfev)))
        if best_bp_path_result is not None:
            solve_rows.append(_solve_and_record(system, case, "best_bp_like_path", best_bp_path_result))
            if best_bp_path_result.get("values"):
                solve_rows.append(_solve_and_record(system, case, "best_bp_like_path_warm_full_eo", solve_full_eo(system, best_bp_path_result["values"], max_nfev=args.max_nfev)))

    path_df = pd.DataFrame(path_rows)
    solve_df = pd.DataFrame(solve_rows)
    feature_df = pd.DataFrame(feature_rows)
    path_output = ROOT / "results" / "paths" / "distillation_r2_mesh_paths.csv"
    solve_output = ROOT / "results" / "solve_results" / "distillation_r2_mesh_solve_summary.csv"
    feature_output = ROOT / "results" / "solve_results" / "distillation_r2_mesh_case_features.csv"
    recovery_output = ROOT / "results" / "solve_results" / "distillation_r2_mesh_recovery_summary.csv"
    path_df.to_csv(path_output, index=False)
    solve_df.to_csv(solve_output, index=False)
    feature_df.to_csv(feature_output, index=False)

    summary_rows = []
    for label in ["bp_like_temperature_vapor_normalization", "thermal_profile_temperature_energy_balance"]:
        label_df = path_df[path_df["path_label"] == label]
        summary_rows.append(
            {
                "path_label": label,
                "cases_with_label": int(label_df["case_id"].nunique()),
                "top1_rate": float(np.mean(label_df.groupby("case_id")["rank"].min() == 1)) if not label_df.empty else 0.0,
                "top3_rate": float(np.mean(label_df.groupby("case_id")["rank"].min() <= 3)) if not label_df.empty else 0.0,
                "best_rank_mean": float(label_df.groupby("case_id")["rank"].min().mean()) if not label_df.empty else np.nan,
            }
        )
    pd.DataFrame(summary_rows).to_csv(recovery_output, index=False)

    print(f"Wrote {path_output}")
    print(f"Wrote {solve_output}")
    print(f"Wrote {feature_output}")
    print(f"Wrote {recovery_output}")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(solve_df.to_string(index=False))


if __name__ == "__main__":
    main()
