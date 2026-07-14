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
from src.discovery.constrained_path_optimization import optimize_profile_paths_joint_trmbid
from src.models.distillation_r1_cmo import (
    build_r1_cmo_distillation_column,
    generate_r1_cmo_case,
    generate_r1_cmo_realistic_case,
    r1_true_solution_values,
)
from src.models.distillation_r2_mesh import (
    build_r2_mesh_distillation_column,
    generate_r2_mesh_case,
    r2_reference_oracle_solution,
    r2_reference_solution_values,
)
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.manual_r1_bp import solve_manual_r1_bp
from src.solvers.outer_solver import solve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-pairs", type=int, default=80)
    parser.add_argument("--max-nfev", type=int, default=300)
    return parser.parse_args()


def _r1_cases() -> list[tuple[str, str, EquationSystem, dict[str, float], dict]]:
    cases: list[tuple[str, str, EquationSystem, dict[str, float], dict]] = []
    for index, (n_stages, n_components, temperature) in enumerate([(4, 3, 370.0), (6, 2, 365.0)]):
        case = generate_r1_cmo_case(
            n_stages=n_stages,
            n_components=n_components,
            temperature=temperature,
            case_id=f"profile_joint_r1_regular_{index:03d}",
        )
        system = build_r1_cmo_distillation_column(case)
        cases.append(("R1_CMO_regular", case["case_id"], system, r1_true_solution_values(case), solve_manual_r1_bp(system)))
    for index, (n_stages, n_components, seed) in enumerate([(6, 3, 4101), (8, 4, 4102), (7, 2, 4103)]):
        case = generate_r1_cmo_realistic_case(
            n_stages=n_stages,
            n_components=n_components,
            seed=seed,
            case_id=f"profile_joint_r1_enhanced_{index:03d}",
        )
        system = build_r1_cmo_distillation_column(case)
        cases.append(("R1_CMO_enhanced", case["case_id"], system, r1_true_solution_values(case), solve_manual_r1_bp(system, max_nfev=300)))
    return cases


def _r2_cases() -> list[tuple[str, str, EquationSystem, dict[str, float], dict]]:
    cases: list[tuple[str, str, EquationSystem, dict[str, float], dict]] = []
    for index, (n_stages, n_components, seed) in enumerate([(4, 3, 6201), (5, 3, 6202), (4, 4, 6203)]):
        case = generate_r2_mesh_case(
            n_stages=n_stages,
            n_components=n_components,
            seed=seed,
            case_id=f"profile_joint_r2_mesh_{index:03d}",
        )
        system = build_r2_mesh_distillation_column(case)
        cases.append(("R2_MESH_distillation", case["case_id"], system, r2_reference_solution_values(case), r2_reference_oracle_solution(case)))
    return cases


def _path_label(system: EquationSystem, path: SolutionPath) -> str:
    if is_temperature_profile_path(system, path) and is_bubble_closure_profile(system, path):
        return "bp_like_temperature_vapor_normalization"
    if is_temperature_profile_path(system, path) and all(system.equation(name).kind == "energy_balance" for name in path.R):
        return "thermal_profile_temperature_energy_balance"
    if is_temperature_profile_path(system, path):
        return "temperature_profile_other_closure"
    return "other_profile_path"


def _solve_record(benchmark: str, case_id: str, solver: str, result: dict, path_label: str = "") -> dict:
    return {
        "benchmark": benchmark,
        "case_id": case_id,
        "solver": solver,
        "path_label": path_label,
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
    for benchmark, case_id, system, reference_values, oracle in [*_r1_cases(), *_r2_cases()]:
        reference_residual = float(np.linalg.norm(system.evaluate_residual_vector(reference_values)))
        paths = optimize_profile_paths_joint_trmbid(
            system,
            top_k=args.top_k,
            max_pairs=args.max_pairs,
            time_limit=15.0,
        )
        full_default = solve_full_eo(system, system.default_initial_values(), max_nfev=args.max_nfev)
        full_reference = solve_full_eo(system, reference_values, max_nfev=args.max_nfev)
        solve_rows.append(_solve_record(benchmark, case_id, "full_eo_default", full_default))
        solve_rows.append(_solve_record(benchmark, case_id, "reference_warm_full_eo", full_reference))

        top1_result: dict | None = None
        best_bp_result: dict | None = None
        best_thermal_result: dict | None = None
        for rank, path in enumerate(paths, start=1):
            label = _path_label(system, path)
            should_solve = rank == 1 or label in {"bp_like_temperature_vapor_normalization", "thermal_profile_temperature_energy_balance"}
            if label == "bp_like_temperature_vapor_normalization":
                check = check_bp_equivalence(system, path, oracle, solve=should_solve, tol_T=5e-3, tol_residual=1e-5)
            else:
                check = {"bp_equivalent": False, "T_error_vs_oracle": None, "residual_norm": None, "failure_reason": "not_bp_like"}
            path_result = check.get("path_result") if should_solve and label == "bp_like_temperature_vapor_normalization" else None
            if should_solve and path_result is None:
                path_result = solve_path(system, path, max_nfev=args.max_nfev, enable_grid_search=True)
            if rank == 1:
                top1_result = path_result
            if label == "bp_like_temperature_vapor_normalization" and best_bp_result is None:
                best_bp_result = path_result
            if label == "thermal_profile_temperature_energy_balance" and best_thermal_result is None:
                best_thermal_result = path_result
            path_rows.append(
                {
                    "benchmark": benchmark,
                    "case_id": case_id,
                    "rank": rank,
                    "path_label": label,
                    "T": json_dumps(path.T),
                    "R": json_dumps(path.R),
                    "M_size": len(path.M),
                    "bp_equivalent": bool(check["bp_equivalent"]),
                    "T_error_vs_oracle": check.get("T_error_vs_oracle"),
                    "path_residual_norm": check.get("residual_norm", path_result.get("final_residual_norm") if path_result else None),
                    "failure_reason": check.get("failure_reason", ""),
                    "selection_method": path.diagnostics.get("selection_method"),
                    "profile_joint_selection_objective": path.diagnostics.get("profile_joint_selection_objective"),
                    "max_inner_block_size": path.diagnostics.get("max_inner_block_size", path.max_inner_block_size()),
                    "inner_block_class": path.diagnostics.get("inner_block_class"),
                    "path_class": path.path_class(),
                    "reference_residual_norm": reference_residual,
                }
            )

        for solver, result in [
            ("top1_profile_joint_path", top1_result),
            ("best_bp_like_profile_joint_path", best_bp_result),
            ("best_thermal_profile_joint_path", best_thermal_result),
        ]:
            if result is None:
                continue
            path_label = solver.replace("best_", "").replace("_profile_joint_path", "")
            solve_rows.append(_solve_record(benchmark, case_id, solver, result, path_label=path_label))
            if result.get("values"):
                warm_full = solve_full_eo(system, result["values"], max_nfev=args.max_nfev)
                solve_rows.append(_solve_record(benchmark, case_id, f"{solver}_warm_full_eo", warm_full, path_label=path_label))

    path_df = pd.DataFrame(path_rows)
    solve_df = pd.DataFrame(solve_rows)
    summary_rows: list[dict] = []
    for (benchmark, path_label), group in path_df.groupby(["benchmark", "path_label"]):
        best_rank = group.groupby("case_id")["rank"].min()
        summary_rows.append(
            {
                "benchmark": benchmark,
                "path_label": path_label,
                "n_cases_with_path": int(best_rank.shape[0]),
                "top1_rate": float((best_rank == 1).mean()) if not best_rank.empty else 0.0,
                "top3_rate": float((best_rank <= 3).mean()) if not best_rank.empty else 0.0,
                "top5_rate": float((best_rank <= 5).mean()) if not best_rank.empty else 0.0,
                "best_rank_mean": float(best_rank.mean()) if not best_rank.empty else np.nan,
            }
        )
    solve_summary_rows: list[dict] = []
    for (benchmark, solver), group in solve_df.groupby(["benchmark", "solver"], dropna=False):
        successes = group[group["success"]]
        solve_summary_rows.append(
            {
                "benchmark": benchmark,
                "solver": solver,
                "success_rate": float(group["success"].mean()),
                "mean_iterations_success_only": float(successes["iterations"].mean()) if not successes.empty else np.nan,
                "n_records": int(group.shape[0]),
                "n_success": int(successes.shape[0]),
            }
        )

    path_output = ROOT / "results" / "paths" / "profile_joint_trmbid_paths.csv"
    solve_output = ROOT / "results" / "solve_results" / "profile_joint_trmbid_solve_summary.csv"
    recovery_output = ROOT / "results" / "solve_results" / "profile_joint_trmbid_recovery_summary.csv"
    solve_summary_output = ROOT / "results" / "solve_results" / "profile_joint_trmbid_solver_summary.csv"
    path_df.to_csv(path_output, index=False)
    solve_df.to_csv(solve_output, index=False)
    pd.DataFrame(summary_rows).to_csv(recovery_output, index=False)
    pd.DataFrame(solve_summary_rows).to_csv(solve_summary_output, index=False)
    print(f"Wrote {path_output}")
    print(f"Wrote {solve_output}")
    print(f"Wrote {recovery_output}")
    print(f"Wrote {solve_summary_output}")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(pd.DataFrame(solve_summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
