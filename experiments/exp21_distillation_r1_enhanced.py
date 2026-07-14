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
from src.discovery.bp_equivalence import check_bp_equivalence
from src.discovery.constrained_path_optimization import optimize_profile_paths_constrained
from src.models.distillation_r1_cmo import (
    build_r1_cmo_distillation_column,
    generate_r1_cmo_case,
    generate_r1_cmo_realistic_case,
    r1_true_solution_values,
)
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.manual_r1_bp import solve_manual_r1_bp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-nfev", type=int, default=220)
    return parser.parse_args()


def _case_suite() -> list[tuple[str, dict]]:
    regular_specs = [(4, 3, 370.0), (6, 2, 365.0)]
    enhanced_specs = [(6, 3, 4101), (8, 4, 4102), (7, 2, 4103)]
    cases: list[tuple[str, dict]] = []
    for index, (n_stages, n_components, temperature) in enumerate(regular_specs):
        cases.append(
            (
                "regular",
                generate_r1_cmo_case(
                    n_stages=n_stages,
                    n_components=n_components,
                    temperature=temperature,
                    case_id=f"r1_regular_{index:03d}",
                ),
            )
        )
    for index, (n_stages, n_components, seed) in enumerate(enhanced_specs):
        cases.append(
            (
                "enhanced",
                generate_r1_cmo_realistic_case(
                    n_stages=n_stages,
                    n_components=n_components,
                    seed=seed,
                    case_id=f"r1_enhanced_{index:03d}",
                ),
            )
        )
    return cases


def _case_feature_record(case_family: str, case: dict, residual_norm: float) -> dict:
    return {
        "case_family": case_family,
        "case_id": case["case_id"],
        "N_stages": int(case["N_stages"]),
        "N_components": int(case["N_components"]),
        "temperature_span": float(np.ptp(case["T_true"])),
        "feed_locations": int(np.sum(np.asarray(case["F"]) > 1e-8)),
        "liquid_withdrawal_locations": int(np.sum(np.asarray(case["W_liq"]) > 1e-8)),
        "vapor_withdrawal_locations": int(np.sum(np.asarray(case["W_vap"]) > 1e-8)),
        "L_std": float(np.std(case["L"])),
        "V_std": float(np.std(case["V"])),
        "reference_residual_norm": residual_norm,
    }


def main() -> None:
    args = parse_args()
    ensure_result_dirs()
    path_rows: list[dict] = []
    solve_rows: list[dict] = []
    feature_rows: list[dict] = []

    for case_family, case in _case_suite():
        system = build_r1_cmo_distillation_column(case)
        reference_values = r1_true_solution_values(case)
        reference_residual = float(np.linalg.norm(system.evaluate_residual_vector(reference_values)))
        feature_rows.append(_case_feature_record(case_family, case, reference_residual))
        oracle = solve_manual_r1_bp(system, max_nfev=args.max_nfev)
        paths = optimize_profile_paths_constrained(system, top_k=args.top_k)
        for rank, path in enumerate(paths, start=1):
            check = check_bp_equivalence(system, path, oracle, solve=(rank == 1))
            path_rows.append(
                {
                    "case_family": case_family,
                    "case_id": case["case_id"],
                    "N_stages": int(case["N_stages"]),
                    "N_components": int(case["N_components"]),
                    "rank": rank,
                    "T": json_dumps(path.T),
                    "R": json_dumps(path.R),
                    "bp_equivalent": bool(check["bp_equivalent"]),
                    "T_error_vs_oracle": check.get("T_error_vs_oracle"),
                    "path_residual_norm": check.get("residual_norm"),
                    "failure_reason": check.get("failure_reason", ""),
                    "max_inner_block_size": path.diagnostics.get("max_inner_block_size", path.max_inner_block_size()),
                    "inner_block_class": path.diagnostics.get("inner_block_class"),
                    "path_class": path.path_class(),
                    "total_score": path.scores.get("total_score"),
                }
            )
        full_default = solve_full_eo(system, system.default_initial_values(), max_nfev=args.max_nfev)
        full_oracle = solve_full_eo(system, oracle["values"], max_nfev=args.max_nfev)
        solve_rows.extend(
            [
                {
                    "case_family": case_family,
                    "case_id": case["case_id"],
                    "solver": "manual_r1_bp_oracle",
                    "success": oracle["success"],
                    "iterations": oracle["iterations"],
                    "residual_norm": oracle["residual_norm"],
                    "failure_reason": oracle["failure_reason"],
                },
                {
                    "case_family": case_family,
                    "case_id": case["case_id"],
                    "solver": "full_eo_default",
                    "success": full_default["success"],
                    "iterations": full_default["iterations"],
                    "residual_norm": full_default["final_residual_norm"],
                    "failure_reason": full_default["failure_reason"],
                },
                {
                    "case_family": case_family,
                    "case_id": case["case_id"],
                    "solver": "full_eo_oracle_warm_start",
                    "success": full_oracle["success"],
                    "iterations": full_oracle["iterations"],
                    "residual_norm": full_oracle["final_residual_norm"],
                    "failure_reason": full_oracle["failure_reason"],
                },
            ]
        )

    path_df = pd.DataFrame(path_rows)
    solve_df = pd.DataFrame(solve_rows)
    feature_df = pd.DataFrame(feature_rows)
    path_output = ROOT / "results" / "paths" / "distillation_r1_enhanced_paths.csv"
    solve_output = ROOT / "results" / "solve_results" / "distillation_r1_enhanced_solve_summary.csv"
    feature_output = ROOT / "results" / "solve_results" / "distillation_r1_enhanced_case_features.csv"
    recovery_output = ROOT / "results" / "solve_results" / "distillation_r1_enhanced_recovery_summary.csv"
    path_df.to_csv(path_output, index=False)
    solve_df.to_csv(solve_output, index=False)
    feature_df.to_csv(feature_output, index=False)
    recovery = (
        path_df[path_df["bp_equivalent"]]
        .groupby(["case_family"])["rank"]
        .agg(["count", "min", "mean"])
        .reset_index()
        .rename(columns={"count": "bp_equivalent_cases", "min": "best_rank", "mean": "mean_best_rank"})
    )
    recovery.to_csv(recovery_output, index=False)

    print(f"Wrote {path_output}")
    print(f"Wrote {solve_output}")
    print(f"Wrote {feature_output}")
    print(f"Wrote {recovery_output}")
    print(recovery.to_string(index=False))
    print(feature_df.to_string(index=False))
    print(solve_df.to_string(index=False))


if __name__ == "__main__":
    main()
