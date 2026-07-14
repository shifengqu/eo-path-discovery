from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs, json_dumps, rr_solution_for_case
from experiments.distillation_common import default_cases
from src.discovery.bp_equivalence import check_bp_equivalence
from src.discovery.constrained_path_optimization import optimize_paths_constrained, optimize_profile_paths_constrained
from src.discovery.rr_equivalence import check_rr_equivalence
from src.models.distillation_bp_synthetic import build_synthetic_distillation_column
from src.models.flash_case_generator import generate_flash_cases
from src.models.flash_constant_k import build_constant_k_flash
from src.solvers.manual_bp import solve_manual_bp


def _objective_terms(path) -> dict:
    return dict(path.diagnostics.get("optimization_objective_terms", {}))


def _flash_record(case: dict, rank: int, path, check: dict) -> dict:
    terms = _objective_terms(path)
    return {
        "domain": "flash",
        "case_id": case["case_id"],
        "rank": rank,
        "N_stages": np.nan,
        "N_components": case["Nc"],
        "T": json_dumps(path.T),
        "R": json_dumps(path.R),
        "T_group": "",
        "R_group": "",
        "selection_method": path.diagnostics.get("selection_method"),
        "milp_success": bool(path.diagnostics.get("milp_success", False)),
        "milp_selected_by_solver": bool(path.diagnostics.get("milp_selected_by_solver", False)),
        "optimization_objective": path.diagnostics.get("optimization_objective"),
        "coordination_role_cost": terms.get("coordination_role_cost"),
        "closure_role_cost": terms.get("closure_role_cost"),
        "pair_compatibility_cost": terms.get("pair_compatibility_cost"),
        "structure_cost": terms.get("structure_cost"),
        "profile_cost": terms.get("profile_cost"),
        "max_inner_block_size": path.diagnostics.get("max_inner_block_size"),
        "inner_block_class": path.diagnostics.get("inner_block_class", path.path_class()),
        "rr_equivalent": bool(check.get("rr_equivalent", False)),
        "bp_equivalent": False,
        "beta_abs_error": check.get("abs_error"),
        "T_error_vs_oracle": np.nan,
        "failure_reason": check.get("failure_reason", ""),
    }


def _distillation_record(case: dict, rank: int, path, check: dict) -> dict:
    terms = _objective_terms(path)
    return {
        "domain": "distillation",
        "case_id": case["case_id"],
        "rank": rank,
        "N_stages": case["N_stages"],
        "N_components": case["N_components"],
        "T": json_dumps(path.T),
        "R": json_dumps(path.R),
        "T_group": path.diagnostics.get("T_group", ""),
        "R_group": path.diagnostics.get("R_group", ""),
        "selection_method": path.diagnostics.get("selection_method"),
        "milp_success": bool(path.diagnostics.get("milp_success", False)),
        "milp_selected_by_solver": bool(path.diagnostics.get("milp_selected_by_solver", False)),
        "optimization_objective": path.diagnostics.get("optimization_objective"),
        "coordination_role_cost": terms.get("coordination_role_cost"),
        "closure_role_cost": terms.get("closure_role_cost"),
        "pair_compatibility_cost": terms.get("pair_compatibility_cost"),
        "structure_cost": terms.get("structure_cost"),
        "profile_cost": terms.get("profile_cost"),
        "max_inner_block_size": path.diagnostics.get("max_inner_block_size"),
        "inner_block_class": path.diagnostics.get("inner_block_class", path.path_class()),
        "rr_equivalent": False,
        "bp_equivalent": bool(check.get("bp_equivalent", False)),
        "beta_abs_error": np.nan,
        "T_error_vs_oracle": check.get("T_error_vs_oracle"),
        "failure_reason": check.get("failure_reason", ""),
    }


def _top1_rate(df: pd.DataFrame, domain: str, column: str) -> float:
    subset = df[(df["domain"] == domain) & (df["rank"] == 1)]
    if subset.empty:
        return 0.0
    return float(subset[column].mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flash-cases", type=int, default=40)
    parser.add_argument("--distillation-cases", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    ensure_result_dirs()
    rows: list[dict] = []

    flash_cases = generate_flash_cases([2, 3, 5], n_cases=args.flash_cases, seed=args.seed)
    for case in flash_cases:
        system = build_constant_k_flash(case["z"], case["K"], F=case.get("F", 1.0), formulation="both_norm_drop_last_balance")
        rr = rr_solution_for_case(case)
        paths = optimize_paths_constrained(system, top_k=args.top_k, candidate_pool_size=32)
        for rank, path in enumerate(paths, start=1):
            check = check_rr_equivalence(system, path, rr)
            rows.append(_flash_record(case, rank, path, check))

    distillation_cases = default_cases(args.distillation_cases, args.seed)
    for case in distillation_cases:
        system = build_synthetic_distillation_column(case)
        oracle = solve_manual_bp(system)
        paths = optimize_profile_paths_constrained(system, top_k=args.top_k, max_pairs=24)
        for rank, path in enumerate(paths, start=1):
            check = check_bp_equivalence(system, path, oracle)
            rows.append(_distillation_record(case, rank, path, check))

    path_df = pd.DataFrame(rows)
    path_path = ROOT / "results" / "paths" / "physics_constrained_optimization_paths.csv"
    path_df.to_csv(path_path, index=False)

    summary_rows = [
        {
            "domain": "flash",
            "n_cases": len(flash_cases),
            "top1_equivalent_rate": _top1_rate(path_df, "flash", "rr_equivalent"),
            "mean_top1_objective": float(path_df[(path_df["domain"] == "flash") & (path_df["rank"] == 1)]["optimization_objective"].mean()),
        },
        {
            "domain": "distillation",
            "n_cases": len(distillation_cases),
            "top1_equivalent_rate": _top1_rate(path_df, "distillation", "bp_equivalent"),
            "mean_top1_objective": float(path_df[(path_df["domain"] == "distillation") & (path_df["rank"] == 1)]["optimization_objective"].mean()),
        },
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_path = ROOT / "results" / "solve_results" / "physics_constrained_optimization_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"Wrote {path_path}")
    print(f"Wrote {summary_path}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
