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
from src.discovery.constrained_path_optimization import optimize_paths_constrained, optimize_paths_joint_binary
from src.models.level1_executable_blocks import level1_executable_block_builders
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-nfev", type=int, default=80)
    return parser.parse_args()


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
            continue
        center = variable.initial_value if variable.initial_value is not None else 1.0
        scale = abs(variable.scale) if np.isfinite(variable.scale) and variable.scale > 0 else max(abs(center), 1.0)
        values[variable.name] = float(center + rng.normal(0.0, 0.35 * scale))
    return values


def _path_to_record(block: str, variant: str, selector: str, path) -> dict:
    return {
        "block": block,
        "variant": variant,
        "selector": selector,
        "T": json_dumps(path.T),
        "R": json_dumps(path.R),
        "max_inner_block_size": path.diagnostics.get("max_inner_block_size"),
        "path_class": path.path_class(),
        "selection_method": path.diagnostics.get("selection_method"),
        "selection_objective": path.diagnostics.get("binary_selection_objective", path.diagnostics.get("optimization_objective")),
    }


def _run_selector_path(system, path, initial_values: dict[str, float], max_nfev: int) -> tuple[dict, dict]:
    path_result = solve_path(
        system,
        path,
        initial_values=initial_values,
        max_nfev=max_nfev,
        enable_grid_search=True,
    )
    if not path_result["success"]:
        return path_result, {
            "success": False,
            "iterations": np.nan,
            "final_residual_norm": np.inf,
            "failure_reason": "path_execution_failed",
        }
    return path_result, solve_full_eo(system, path_result["values"], max_nfev=max_nfev)


def _plot_mean_iterations(summary: pd.DataFrame) -> Path:
    plot_df = summary[summary["metric"] == "mean_warm_full_eo_iterations"].copy()
    order = ["random_full_eo", "candidate_one_hot", "joint_binary"]
    labels = {
        "random_full_eo": "Random\nfull EO",
        "candidate_one_hot": "One-hot\npath",
        "joint_binary": "Binary\nT/R path",
    }
    plot_df["selector"] = pd.Categorical(plot_df["selector"], categories=order, ordered=True)
    plot_df = plot_df.sort_values(["variant", "selector"])
    variants = ["semantic", "neutral"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.65), sharey=True)
    colors = {
        "random_full_eo": "#9AA6B2",
        "candidate_one_hot": "#6A8CAF",
        "joint_binary": "#C44E52",
    }
    for ax, variant in zip(axes, variants):
        subset = plot_df[plot_df["variant"] == variant]
        x_positions = np.arange(len(subset))
        ax.bar(
            x_positions,
            subset["value"],
            color=[colors[name] for name in subset["selector"].astype(str)],
            width=0.62,
        )
        for x, value in zip(x_positions, subset["value"]):
            ax.text(x, float(value) + 0.45, f"{float(value):.1f}", ha="center", va="bottom", fontsize=7, color="#20242A")
        ax.set_title(variant, fontsize=9, fontweight="bold")
        ax.set_xlabel("")
        ax.set_xticks(x_positions)
        ax.set_xticklabels([labels[name] for name in subset["selector"].astype(str)], fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color="#E5E8EB", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Mean full EO evaluations", fontsize=8)
    max_value = float(plot_df["value"].max())
    axes[0].set_ylim(0.0, max_value * 1.18)
    fig.suptitle("Level 1 executable blocks: full EO effort after path-derived starts", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    output = ROOT / "results" / "figures" / "level1_path_execution_full_eo_iterations.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    args = parse_args()
    ensure_result_dirs()
    rng = np.random.default_rng(args.seed)
    execution_rows: list[dict] = []
    path_rows: list[dict] = []

    for block_name, builder in level1_executable_block_builders().items():
        for variant, obfuscate in [("semantic", False), ("neutral", True)]:
            system = builder(obfuscate=obfuscate)
            binary_paths = optimize_paths_joint_binary(system, top_k=1, max_outer_dim=1)
            candidate_paths = optimize_paths_constrained(system, top_k=1, candidate_pool_size=32)
            if not binary_paths or not candidate_paths:
                continue
            binary_path = binary_paths[0]
            candidate_path = candidate_paths[0]
            path_rows.append(_path_to_record(block_name, variant, "joint_binary", binary_path))
            path_rows.append(_path_to_record(block_name, variant, "candidate_one_hot", candidate_path))

            for trial in range(args.trials):
                initial_values = _perturbed_initial_values(system, rng)
                random_full = solve_full_eo(system, initial_values, max_nfev=args.max_nfev)
                execution_rows.append(
                    {
                        "block": block_name,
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

                for selector, path in [("joint_binary", binary_path), ("candidate_one_hot", candidate_path)]:
                    path_result, warm_full = _run_selector_path(system, path, initial_values, args.max_nfev)
                    execution_rows.append(
                        {
                            "block": block_name,
                            "variant": variant,
                            "trial": trial,
                            "selector": selector,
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

    execution_df = pd.DataFrame(execution_rows)
    path_df = pd.DataFrame(path_rows)
    execution_output = ROOT / "results" / "solve_results" / "level1_path_execution.csv"
    path_output = ROOT / "results" / "paths" / "level1_path_execution_selected_paths.csv"
    execution_df.to_csv(execution_output, index=False)
    path_df.to_csv(path_output, index=False)

    grouped = execution_df.groupby(["variant", "selector"], as_index=False)
    summary_rows: list[dict] = []
    for (variant, selector), group in grouped:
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
    summary_output = ROOT / "results" / "solve_results" / "level1_path_execution_summary.csv"
    summary_df.to_csv(summary_output, index=False)
    figure_output = _plot_mean_iterations(summary_df)

    print(f"Wrote {execution_output}")
    print(f"Wrote {path_output}")
    print(f"Wrote {summary_output}")
    print(f"Wrote {figure_output}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
