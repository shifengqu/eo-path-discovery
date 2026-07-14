from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs, json_dumps
from src.discovery.constrained_path_optimization import optimize_paths_joint_binary
from src.discovery.role_inference import infer_roles
from src.models.bubble_dew import bubble_dew_reference_values, generate_bubble_dew_cases
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-nfev", type=int, default=120)
    return parser.parse_args()


def _source_variable(system, name: str) -> str:
    reverse = {new: old for old, new in system.metadata.get("variable_name_map", {}).items()}
    return reverse.get(name, name)


def _source_equation(system, name: str) -> str:
    reverse = {new: old for old, new in system.metadata.get("equation_name_map", {}).items()}
    return reverse.get(name, name)


def _calculation_type(system) -> str:
    if "calculation_type" in system.metadata:
        return str(system.metadata["calculation_type"])
    source_model = str(system.metadata.get("source_model", ""))
    if source_model.startswith("bubble"):
        return "bubble"
    if source_model.startswith("dew"):
        return "dew"
    return "unknown"


def _is_expected_path(system, path) -> bool:
    source_T = [_source_variable(system, name) for name in path.T]
    source_R = [_source_equation(system, name) for name in path.R]
    expected_residual = "vapor_normalization" if _calculation_type(system) == "bubble" else "liquid_normalization"
    return source_T == ["T"] and source_R == [expected_residual]


def _perturbed_initial_values(system, rng: np.random.Generator) -> dict[str, float]:
    values: dict[str, float] = {}
    for variable in system.variables:
        lo, hi = variable.bounds
        if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
            lower = float(lo)
            upper = float(hi)
            span = upper - lower
            margin = max(1e-10, 1e-6 * span)
            values[variable.name] = float(rng.uniform(lower + margin, upper - margin))
        else:
            center = variable.initial_value if variable.initial_value is not None else 1.0
            values[variable.name] = float(center)
    return values


def _role_records(case_id: str, variant: str, system) -> list[dict]:
    rows = []
    for record in infer_roles(system).to_records():
        row = dict(record)
        row["case_id"] = case_id
        row["variant"] = variant
        row["source_name"] = _source_variable(system, record["name"]) if record["object_type"] == "variable" else _source_equation(system, record["name"])
        rows.append(row)
    return rows


def _plot_summary(summary: pd.DataFrame) -> Path:
    plot_df = summary[summary["metric"] == "mean_warm_full_eo_iterations"].copy()
    order = ["random_full_eo", "top1_path"]
    labels = {"random_full_eo": "Random\nfull EO", "top1_path": "Top-1\npath"}
    colors = {"random_full_eo": "#9AA6B2", "top1_path": "#4C78A8"}
    plot_df["selector"] = pd.Categorical(plot_df["selector"], categories=order, ordered=True)
    variants = ["semantic", "neutral"]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.55), sharey=True)
    for ax, variant in zip(axes, variants):
        subset = plot_df[plot_df["variant"] == variant].sort_values("selector")
        x_positions = np.arange(len(subset))
        ax.bar(x_positions, subset["value"], color=[colors[str(name)] for name in subset["selector"]], width=0.6)
        for x, value in zip(x_positions, subset["value"]):
            ax.text(x, float(value) + 0.2, f"{float(value):.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_title(variant, fontsize=9, fontweight="bold")
        ax.set_xticks(x_positions)
        ax.set_xticklabels([labels[str(name)] for name in subset["selector"]], fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color="#E5E8EB", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Mean full EO evaluations", fontsize=8)
    max_value = float(plot_df["value"].max()) if not plot_df.empty else 1.0
    axes[0].set_ylim(0.0, max(1.0, max_value * 1.22))
    fig.suptitle("Bubble/dew blocks: full EO effort after path-derived starts", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    output = ROOT / "results" / "figures" / "bubble_dew_full_eo_iterations.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    args = parse_args()
    ensure_result_dirs()
    rng = np.random.default_rng(args.seed)
    path_rows: list[dict] = []
    role_rows: list[dict] = []
    execution_rows: list[dict] = []

    for variant, obfuscate in [("semantic", False), ("neutral", True)]:
        systems = generate_bubble_dew_cases(n_cases=args.cases, seed=args.seed, obfuscate=obfuscate)
        for index, system in enumerate(systems):
            case_id = system.metadata.get("case_id", f"{_calculation_type(system)}_{index:03d}")
            reference = bubble_dew_reference_values(system)
            reference_norm = float(np.linalg.norm(system.evaluate_residual_vector(reference)))
            role_rows.extend(_role_records(case_id, variant, system))
            paths = optimize_paths_joint_binary(system, top_k=args.top_k, max_outer_dim=1)
            for rank, path in enumerate(paths, start=1):
                path_rows.append(
                    {
                        "case_id": case_id,
                        "variant": variant,
                        "calculation_type": _calculation_type(system),
                        "rank": rank,
                        "expected_temperature_normalization_path": _is_expected_path(system, path),
                        "T": json_dumps(path.T),
                        "R": json_dumps(path.R),
                        "max_inner_block_size": path.diagnostics.get("max_inner_block_size", path.max_inner_block_size()),
                        "path_class": path.path_class(),
                        "selection_method": path.diagnostics.get("selection_method"),
                        "binary_selection_objective": path.diagnostics.get("binary_selection_objective"),
                        "reference_residual_norm": reference_norm,
                    }
                )
            if not paths:
                continue
            top1 = paths[0]
            for trial in range(args.trials):
                initial_values = _perturbed_initial_values(system, rng)
                random_full = solve_full_eo(system, initial_values, max_nfev=args.max_nfev)
                execution_rows.append(
                    {
                        "case_id": case_id,
                        "variant": variant,
                        "trial": trial,
                        "selector": "random_full_eo",
                        "path_success": np.nan,
                        "path_outer_iterations": np.nan,
                        "path_inner_solves": np.nan,
                        "path_residual_norm": np.nan,
                        "warm_full_eo_success": random_full["success"],
                        "warm_full_eo_iterations": random_full["iterations"],
                        "warm_full_eo_residual_norm": random_full["final_residual_norm"],
                        "failure_reason": random_full["failure_reason"],
                    }
                )
                path_result = solve_path(system, top1, initial_values=initial_values, max_nfev=args.max_nfev, enable_grid_search=True)
                warm_full = (
                    solve_full_eo(system, path_result["values"], max_nfev=args.max_nfev)
                    if path_result["success"]
                    else {
                        "success": False,
                        "iterations": np.nan,
                        "final_residual_norm": np.inf,
                        "failure_reason": "path_execution_failed",
                    }
                )
                execution_rows.append(
                    {
                        "case_id": case_id,
                        "variant": variant,
                        "trial": trial,
                        "selector": "top1_path",
                        "path_success": path_result["success"],
                        "path_outer_iterations": path_result["outer_iterations"],
                        "path_inner_solves": path_result["inner_solves"],
                        "path_residual_norm": path_result["final_residual_norm"],
                        "warm_full_eo_success": warm_full["success"],
                        "warm_full_eo_iterations": warm_full["iterations"],
                        "warm_full_eo_residual_norm": warm_full["final_residual_norm"],
                        "failure_reason": path_result["failure_reason"] or warm_full["failure_reason"],
                    }
                )

    path_df = pd.DataFrame(path_rows)
    role_df = pd.DataFrame(role_rows)
    execution_df = pd.DataFrame(execution_rows)
    path_output = ROOT / "results" / "paths" / "bubble_dew_paths.csv"
    role_output = ROOT / "results" / "logs" / "bubble_dew_roles.csv"
    execution_output = ROOT / "results" / "solve_results" / "bubble_dew_execution.csv"
    path_df.to_csv(path_output, index=False)
    role_df.to_csv(role_output, index=False)
    execution_df.to_csv(execution_output, index=False)

    summary_rows: list[dict] = []
    for (variant, selector), group in execution_df.groupby(["variant", "selector"]):
        summary_rows.extend(
            [
                {
                    "variant": variant,
                    "selector": selector,
                    "metric": "path_success_rate",
                    "value": float(group["path_success"].dropna().mean()) if group["path_success"].notna().any() else np.nan,
                },
                {
                    "variant": variant,
                    "selector": selector,
                    "metric": "warm_full_eo_success_rate",
                    "value": float(group["warm_full_eo_success"].mean()),
                },
                {
                    "variant": variant,
                    "selector": selector,
                    "metric": "mean_path_outer_iterations",
                    "value": float(group["path_outer_iterations"].dropna().mean()) if group["path_outer_iterations"].notna().any() else np.nan,
                },
                {
                    "variant": variant,
                    "selector": selector,
                    "metric": "mean_warm_full_eo_iterations",
                    "value": float(group["warm_full_eo_iterations"].mean()),
                },
            ]
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_output = ROOT / "results" / "solve_results" / "bubble_dew_summary.csv"
    summary_df.to_csv(summary_output, index=False)
    recovery = (
        path_df[path_df["expected_temperature_normalization_path"]]
        .groupby(["variant", "calculation_type"])["rank"]
        .min()
        .reset_index(name="best_expected_rank")
    )
    recovery_output = ROOT / "results" / "solve_results" / "bubble_dew_recovery_summary.csv"
    recovery.to_csv(recovery_output, index=False)
    figure_output = _plot_summary(summary_df)

    print(f"Wrote {path_output}")
    print(f"Wrote {role_output}")
    print(f"Wrote {execution_output}")
    print(f"Wrote {summary_output}")
    print(f"Wrote {recovery_output}")
    print(f"Wrote {figure_output}")
    print(recovery.to_string(index=False))
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
