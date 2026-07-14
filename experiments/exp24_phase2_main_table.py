from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs


def _rate(series: pd.Series, predicate) -> float:
    if series.empty:
        return float("nan")
    return float(np.mean([predicate(value) for value in series]))


def _solver_mean(solve_df: pd.DataFrame, solver: str) -> float:
    subset = solve_df[(solve_df["solver"] == solver) & (solve_df["success"])]
    return float(subset["iterations"].mean()) if not subset.empty else float("nan")


def _solver_success(solve_df: pd.DataFrame, solver: str) -> float:
    subset = solve_df[solve_df["solver"] == solver]
    return float(subset["success"].mean()) if not subset.empty else float("nan")


def _r1_rows() -> list[dict]:
    path_df = pd.read_csv(ROOT / "results" / "paths" / "distillation_r1_enhanced_paths.csv")
    solve_df = pd.read_csv(ROOT / "results" / "solve_results" / "distillation_r1_enhanced_solve_summary.csv")
    rows: list[dict] = []
    for case_family, group in path_df.groupby("case_family"):
        best = group[group["bp_equivalent"]].groupby("case_id")["rank"].min()
        cases = sorted(group["case_id"].unique())
        solve_subset = solve_df[solve_df["case_id"].isin(cases)]
        rows.append(
            {
                "benchmark": f"R1_CMO_{case_family}",
                "block_family": "distillation",
                "realism_level": "enhanced_R1" if case_family == "enhanced" else "controlled_R1",
                "variant": "semantic",
                "path_archetype": "BP-like temperature/vapor-normalization",
                "n_cases": len(cases),
                "top1_rate": _rate(best, lambda rank: rank == 1),
                "top3_rate": _rate(best, lambda rank: rank <= 3),
                "top5_rate": _rate(best, lambda rank: rank <= 5),
                "best_rank_mean": float(best.mean()),
                "path_execution_success_rate": float(group[group["rank"] == 1]["bp_equivalent"].mean()),
                "full_eo_default_success_rate": _solver_success(solve_subset, "full_eo_default"),
                "full_eo_default_mean_iterations": _solver_mean(solve_subset, "full_eo_default"),
                "path_warm_full_eo_success_rate": float("nan"),
                "path_warm_full_eo_mean_iterations": float("nan"),
                "reference_warm_full_eo_success_rate": _solver_success(solve_subset, "full_eo_oracle_warm_start"),
                "reference_warm_full_eo_mean_iterations": _solver_mean(solve_subset, "full_eo_oracle_warm_start"),
                "note": "R1 uses manual BP oracle only as validation/reference warm start.",
            }
        )
    return rows


def _r2_rows() -> list[dict]:
    recovery_df = pd.read_csv(ROOT / "results" / "solve_results" / "distillation_r2_mesh_recovery_summary.csv")
    solve_df = pd.read_csv(ROOT / "results" / "solve_results" / "distillation_r2_mesh_solve_summary.csv")
    label_map = {
        "bp_like_temperature_vapor_normalization": "BP-like temperature/vapor-normalization",
        "thermal_profile_temperature_energy_balance": "thermal/inside-out-like temperature/energy-balance",
    }
    rows = []
    for _, record in recovery_df.iterrows():
        label = str(record["path_label"])
        path_solver = "best_bp_like_path" if label.startswith("bp_like") else "top1_discovered_path"
        warm_solver = "best_bp_like_path_warm_full_eo" if label.startswith("bp_like") else "top1_path_warm_full_eo"
        rows.append(
            {
                "benchmark": "R2_MESH_distillation",
                "block_family": "distillation",
                "realism_level": "R2_MESH_energy_variable_flow",
                "variant": "semantic",
                "path_archetype": label_map.get(label, label),
                "n_cases": int(record["cases_with_label"]),
                "top1_rate": float(record["top1_rate"]),
                "top3_rate": float(record["top3_rate"]),
                "top5_rate": float(record["top3_rate"]),
                "best_rank_mean": float(record["best_rank_mean"]),
                "path_execution_success_rate": _solver_success(solve_df, path_solver),
                "full_eo_default_success_rate": _solver_success(solve_df, "full_eo_default"),
                "full_eo_default_mean_iterations": _solver_mean(solve_df, "full_eo_default"),
                "path_warm_full_eo_success_rate": _solver_success(solve_df, warm_solver),
                "path_warm_full_eo_mean_iterations": _solver_mean(solve_df, warm_solver),
                "reference_warm_full_eo_success_rate": _solver_success(solve_df, "full_eo_reference_warm_start"),
                "reference_warm_full_eo_mean_iterations": _solver_mean(solve_df, "full_eo_reference_warm_start"),
                "note": "R2 uses controlled reference profiles and simplified K/enthalpy surrogates.",
            }
        )
    return rows


def _reactor_rows() -> list[dict]:
    recovery_df = pd.read_csv(ROOT / "results" / "solve_results" / "reactor_separator_recycle_recovery_summary.csv")
    solve_df = pd.read_csv(ROOT / "results" / "solve_results" / "reactor_separator_recycle_solve_summary.csv")
    rows = []
    for _, record in recovery_df.iterrows():
        variant = str(record["variant"])
        label = str(record["path_label"])
        solve_subset = solve_df[solve_df["variant"] == variant]
        path_subset = solve_subset[(solve_subset["solver"] == "representative_path") & (solve_subset["path_label"] == label)]
        warm_subset = solve_subset[(solve_subset["solver"] == "representative_path_warm_full_eo") & (solve_subset["path_label"] == label)]
        rows.append(
            {
                "benchmark": "reactor_separator_recycle",
                "block_family": "reaction_separation_recycle",
                "realism_level": "controlled_complex_subsystem",
                "variant": variant,
                "path_archetype": label,
                "n_cases": int(record["cases_with_label"]),
                "top1_rate": float(record["top1_rate"]),
                "top3_rate": float(record["top3_rate"]),
                "top5_rate": float(record["top5_rate"]),
                "best_rank_mean": float(record["best_rank_mean"]),
                "path_execution_success_rate": float(path_subset["success"].mean()) if not path_subset.empty else float("nan"),
                "full_eo_default_success_rate": _solver_success(solve_subset, "full_eo_default"),
                "full_eo_default_mean_iterations": _solver_mean(solve_subset, "full_eo_default"),
                "path_warm_full_eo_success_rate": float(warm_subset["success"].mean()) if not warm_subset.empty else float("nan"),
                "path_warm_full_eo_mean_iterations": float(warm_subset[warm_subset["success"]]["iterations"].mean()) if not warm_subset.empty else float("nan"),
                "reference_warm_full_eo_success_rate": _solver_success(solve_subset, "full_eo_reference_warm_start"),
                "reference_warm_full_eo_mean_iterations": _solver_mean(solve_subset, "full_eo_reference_warm_start"),
                "note": "Neutral-name variant recovers conversion/kinetic lower in the ranked family; descriptive-name variant reaches top-5.",
            }
        )
    return rows


def main() -> None:
    ensure_result_dirs()
    rows = _r1_rows() + _r2_rows() + _reactor_rows()
    df = pd.DataFrame(rows)
    output = ROOT / "results" / "solve_results" / "phase2_realistic_validation_main_table.csv"
    df.to_csv(output, index=False)
    print(f"Wrote {output}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
