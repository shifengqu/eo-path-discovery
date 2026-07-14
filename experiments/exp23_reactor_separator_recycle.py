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
from src.discovery.constrained_path_optimization import optimize_paths_joint_binary
from src.discovery.role_inference import infer_roles
from src.models.recycle_blocks import build_reactor_separator_recycle_block, reactor_separator_recycle_reference_values
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--max-nfev", type=int, default=140)
    return parser.parse_args()


def _case_specs() -> list[dict]:
    return [
        {
            "case_id": "reactor_separator_recycle_000",
            "feed_A": 100.0,
            "feed_B": 130.0,
            "conversion": 0.45,
            "recycle_fraction": 0.50,
            "liquid_composition": (0.45, 0.45, 0.10),
        },
        {
            "case_id": "reactor_separator_recycle_001",
            "feed_A": 120.0,
            "feed_B": 150.0,
            "conversion": 0.38,
            "recycle_fraction": 0.45,
            "liquid_composition": (0.50, 0.40, 0.10),
        },
        {
            "case_id": "reactor_separator_recycle_002",
            "feed_A": 90.0,
            "feed_B": 140.0,
            "conversion": 0.52,
            "recycle_fraction": 0.55,
            "liquid_composition": (0.40, 0.48, 0.12),
        },
    ]


def _path_labels(system, path) -> list[str]:
    labels: list[str] = []
    if system.metadata["expected_phase_split_variable"] in path.T and bool(set(system.metadata["expected_phase_closures"]).intersection(path.R)):
        labels.append("phase_split_normalization")
    if system.metadata["expected_recycle_closure"] in path.R and bool(set(system.metadata["expected_recycle_variables"]).intersection(path.T)):
        labels.append("recycle_tear_equality")
    if path.T == [system.metadata["expected_conversion_variable"]] and path.R == [system.metadata["expected_kinetic_closure"]]:
        labels.append("conversion_kinetic")
    return labels or ["other"]


def _role_records(case_id: str, variant: str, system) -> list[dict]:
    rows = []
    reverse_variables = {new: old for old, new in system.metadata.get("variable_name_map", {}).items()}
    reverse_equations = {new: old for old, new in system.metadata.get("equation_name_map", {}).items()}
    for record in infer_roles(system).to_records():
        row = dict(record)
        row["case_id"] = case_id
        row["variant"] = variant
        row["source_name"] = reverse_variables.get(record["name"], record["name"]) if record["object_type"] == "variable" else reverse_equations.get(record["name"], record["name"])
        rows.append(row)
    return rows


def _solve_record(case_id: str, variant: str, solver: str, result: dict, path_label: str | None = None) -> dict:
    return {
        "case_id": case_id,
        "variant": variant,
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
    role_rows: list[dict] = []
    solve_rows: list[dict] = []
    feature_rows: list[dict] = []

    for variant, obfuscate in [("semantic", False), ("neutral", True)]:
        for spec in _case_specs():
            system = build_reactor_separator_recycle_block(
                feed_A=spec["feed_A"],
                feed_B=spec["feed_B"],
                conversion=spec["conversion"],
                recycle_fraction=spec["recycle_fraction"],
                liquid_composition=spec["liquid_composition"],
                obfuscate=obfuscate,
            )
            case_id = spec["case_id"]
            reference = reactor_separator_recycle_reference_values(system)
            reference_residual = float(np.linalg.norm(system.evaluate_residual_vector(reference)))
            role_rows.extend(_role_records(case_id, variant, system))
            feature_rows.append(
                {
                    "case_id": case_id,
                    "variant": variant,
                    "N_variables": len(system.variables),
                    "N_equations": len(system.equations),
                    "feed_A": spec["feed_A"],
                    "feed_B": spec["feed_B"],
                    "conversion": spec["conversion"],
                    "recycle_fraction": spec["recycle_fraction"],
                    "reference_residual_norm": reference_residual,
                }
            )
            paths = optimize_paths_joint_binary(system, top_k=args.top_k, max_outer_dim=1, max_iterations=120)
            for rank, path in enumerate(paths, start=1):
                labels = _path_labels(system, path)
                path_rows.append(
                    {
                        "case_id": case_id,
                        "variant": variant,
                        "rank": rank,
                        "path_labels": ";".join(labels),
                        "T": json_dumps(path.T),
                        "R": json_dumps(path.R),
                        "max_inner_block_size": path.diagnostics.get("max_inner_block_size", path.max_inner_block_size()),
                        "path_class": path.path_class(),
                        "binary_selection_objective": path.diagnostics.get("binary_selection_objective"),
                        "optimization_objective": path.diagnostics.get("optimization_objective"),
                    }
                )

            full_default = solve_full_eo(system, system.default_initial_values(), max_nfev=args.max_nfev)
            full_reference = solve_full_eo(system, reference, max_nfev=args.max_nfev)
            solve_rows.append(_solve_record(case_id, variant, "full_eo_default", full_default))
            solve_rows.append(_solve_record(case_id, variant, "full_eo_reference_warm_start", full_reference))

            for target_label in ["phase_split_normalization", "recycle_tear_equality", "conversion_kinetic"]:
                selected = next((path for path in paths if target_label in _path_labels(system, path)), None)
                if selected is None:
                    continue
                result = solve_path(system, selected, max_nfev=args.max_nfev, enable_grid_search=True)
                solve_rows.append(_solve_record(case_id, variant, "representative_path", result, target_label))
                if result.get("values"):
                    warm = solve_full_eo(system, result["values"], max_nfev=args.max_nfev)
                    solve_rows.append(_solve_record(case_id, variant, "representative_path_warm_full_eo", warm, target_label))

    path_df = pd.DataFrame(path_rows)
    role_df = pd.DataFrame(role_rows)
    solve_df = pd.DataFrame(solve_rows)
    feature_df = pd.DataFrame(feature_rows)
    path_output = ROOT / "results" / "paths" / "reactor_separator_recycle_paths.csv"
    role_output = ROOT / "results" / "logs" / "reactor_separator_recycle_roles.csv"
    solve_output = ROOT / "results" / "solve_results" / "reactor_separator_recycle_solve_summary.csv"
    feature_output = ROOT / "results" / "solve_results" / "reactor_separator_recycle_case_features.csv"
    recovery_output = ROOT / "results" / "solve_results" / "reactor_separator_recycle_recovery_summary.csv"
    path_df.to_csv(path_output, index=False)
    role_df.to_csv(role_output, index=False)
    solve_df.to_csv(solve_output, index=False)
    feature_df.to_csv(feature_output, index=False)

    summary_rows: list[dict] = []
    for label in ["phase_split_normalization", "recycle_tear_equality", "conversion_kinetic"]:
        label_df = path_df[path_df["path_labels"].str.contains(label, regex=False)]
        for variant, group in label_df.groupby("variant"):
            best = group.groupby("case_id")["rank"].min()
            summary_rows.append(
                {
                    "variant": variant,
                    "path_label": label,
                    "cases_with_label": int(best.shape[0]),
                    "top1_rate": float(np.mean(best == 1)),
                    "top3_rate": float(np.mean(best <= 3)),
                    "top5_rate": float(np.mean(best <= 5)),
                    "best_rank_mean": float(best.mean()),
                }
            )
    recovery_df = pd.DataFrame(summary_rows)
    recovery_df.to_csv(recovery_output, index=False)

    print(f"Wrote {path_output}")
    print(f"Wrote {role_output}")
    print(f"Wrote {solve_output}")
    print(f"Wrote {feature_output}")
    print(f"Wrote {recovery_output}")
    print(recovery_df.to_string(index=False))
    print(solve_df.to_string(index=False))


if __name__ == "__main__":
    main()
