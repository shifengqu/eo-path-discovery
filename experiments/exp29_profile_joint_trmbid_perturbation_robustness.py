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
from src.core import EquationSystem, SolutionPath
from src.discovery.bp_equivalence import is_bubble_closure_profile, is_temperature_profile_path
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
    r2_reference_solution_values,
)
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7401)
    parser.add_argument("--max-nfev", type=int, default=300)
    parser.add_argument("--path-max-nfev", type=int, default=180)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-pairs", type=int, default=80)
    parser.add_argument("--perturbation-levels", type=float, nargs="+", default=[0.03, 0.10, 0.20])
    return parser.parse_args()


def _case_suite() -> list[tuple[str, str, EquationSystem, dict[str, float]]]:
    cases: list[tuple[str, str, EquationSystem, dict[str, float]]] = []
    for index, (n_stages, n_components, temperature) in enumerate([(4, 3, 370.0), (6, 2, 365.0)]):
        case = generate_r1_cmo_case(
            n_stages=n_stages,
            n_components=n_components,
            temperature=temperature,
            case_id=f"profile_perturb_r1_regular_{index:03d}",
        )
        system = build_r1_cmo_distillation_column(case)
        cases.append(("R1_CMO_regular", case["case_id"], system, r1_true_solution_values(case)))
    for index, (n_stages, n_components, seed) in enumerate([(6, 3, 4101), (8, 4, 4102), (7, 2, 4103)]):
        case = generate_r1_cmo_realistic_case(
            n_stages=n_stages,
            n_components=n_components,
            seed=seed,
            case_id=f"profile_perturb_r1_enhanced_{index:03d}",
        )
        system = build_r1_cmo_distillation_column(case)
        cases.append(("R1_CMO_enhanced", case["case_id"], system, r1_true_solution_values(case)))
    for index, (n_stages, n_components, seed) in enumerate([(4, 3, 6201), (5, 3, 6202), (4, 4, 6203)]):
        case = generate_r2_mesh_case(
            n_stages=n_stages,
            n_components=n_components,
            seed=seed,
            case_id=f"profile_perturb_r2_mesh_{index:03d}",
        )
        system = build_r2_mesh_distillation_column(case)
        cases.append(("R2_MESH_distillation", case["case_id"], system, r2_reference_solution_values(case)))
    return cases


def _path_label(system: EquationSystem, path: SolutionPath) -> str:
    if is_temperature_profile_path(system, path) and is_bubble_closure_profile(system, path):
        return "bp_like_temperature_vapor_normalization"
    if is_temperature_profile_path(system, path) and all(system.equation(name).kind == "energy_balance" for name in path.R):
        return "thermal_profile_temperature_energy_balance"
    if is_temperature_profile_path(system, path):
        return "temperature_profile_other_closure"
    return "other_profile_path"


def _clip_to_bounds(system: EquationSystem, name: str, value: float) -> float:
    variable = system.variable(name)
    lo, hi = variable.bounds
    clipped = float(value)
    if lo is not None:
        clipped = max(clipped, float(lo) + 1e-10)
    if hi is not None:
        clipped = min(clipped, float(hi) - 1e-10)
    return clipped


def _perturb_reference(
    system: EquationSystem,
    reference: dict[str, float],
    rng: np.random.Generator,
    level: float,
) -> dict[str, float]:
    values: dict[str, float] = {}
    for variable in system.variables:
        base = float(reference.get(variable.name, variable.initial_value if variable.initial_value is not None else 1.0))
        lo, hi = variable.bounds
        if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
            span_scale = 0.08 * abs(float(hi) - float(lo))
            scale = max(abs(base), span_scale, abs(variable.scale), 1.0)
        else:
            scale = max(abs(base), abs(variable.scale), 1.0)
        values[variable.name] = _clip_to_bounds(system, variable.name, base + rng.normal(0.0, level * scale))
    return values


def _selected_paths(paths: list[SolutionPath], system: EquationSystem) -> list[tuple[str, SolutionPath]]:
    selected: list[tuple[str, SolutionPath]] = []
    if paths:
        selected.append(("top1_profile_joint_path", paths[0]))
    best_bp = next((path for path in paths if _path_label(system, path) == "bp_like_temperature_vapor_normalization"), None)
    if best_bp is not None:
        selected.append(("best_bp_like_profile_joint_path", best_bp))
    best_thermal = next((path for path in paths if _path_label(system, path) == "thermal_profile_temperature_energy_balance"), None)
    if best_thermal is not None:
        selected.append(("best_thermal_profile_joint_path", best_thermal))

    unique: list[tuple[str, SolutionPath]] = []
    seen: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
    for method, path in selected:
        key = (method, tuple(path.T), tuple(path.R))
        if key not in seen:
            unique.append((method, path))
            seen.add(key)
    return unique


def _path_key(path: SolutionPath) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return tuple(path.T), tuple(path.R)


def _path_record(system: EquationSystem, benchmark: str, case_id: str, rank: int, path: SolutionPath) -> dict:
    return {
        "benchmark": benchmark,
        "case_id": case_id,
        "rank": rank,
        "path_label": _path_label(system, path),
        "T": json_dumps(path.T),
        "R": json_dumps(path.R),
        "M_size": len(path.M),
        "outer_dim": path.outer_dim(),
        "max_inner_block_size": path.diagnostics.get("max_inner_block_size", path.max_inner_block_size()),
        "path_class": path.path_class(),
        "selection_method": path.diagnostics.get("selection_method"),
        "profile_joint_selection_objective": path.diagnostics.get("profile_joint_selection_objective"),
        "optimization_objective": path.diagnostics.get("optimization_objective"),
    }


def _solve_record(
    system: EquationSystem,
    benchmark: str,
    case_id: str,
    perturbation_level: float,
    trial: int,
    method: str,
    result: dict,
    *,
    path: SolutionPath | None = None,
) -> dict:
    return {
        "benchmark": benchmark,
        "case_id": case_id,
        "perturbation_level": perturbation_level,
        "trial": trial,
        "method": method,
        "path_label": _path_label(system, path) if path is not None else "",
        "success": bool(result["success"]),
        "iterations": result.get("iterations", result.get("outer_iterations")),
        "inner_solves": result.get("inner_solves"),
        "residual_norm": result.get("final_residual_norm", result.get("residual_norm")),
        "failure_reason": result.get("failure_reason", ""),
    }


def _summarize(solve_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (benchmark, perturbation_level, method, path_label), group in solve_df.groupby(
        ["benchmark", "perturbation_level", "method", "path_label"], dropna=False
    ):
        successes = group[group["success"]]
        rows.append(
            {
                "benchmark": benchmark,
                "perturbation_level": perturbation_level,
                "method": method,
                "path_label": path_label,
                "success_rate": float(group["success"].mean()),
                "mean_iterations_success_only": float(successes["iterations"].mean()) if not successes.empty else np.nan,
                "median_iterations_success_only": float(successes["iterations"].median()) if not successes.empty else np.nan,
                "mean_residual_norm_success_only": float(successes["residual_norm"].mean()) if not successes.empty else np.nan,
                "n_records": int(group.shape[0]),
                "n_success": int(successes.shape[0]),
            }
        )
    return pd.DataFrame(rows)


def _compare_warm_starts(summary_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    direct_df = summary_df[summary_df["method"] == "perturbed_full_eo"]
    warm_df = summary_df[summary_df["method"].str.endswith("_warm_full_eo")]
    for _, warm in warm_df.iterrows():
        direct = direct_df[
            (direct_df["benchmark"] == warm["benchmark"])
            & (direct_df["perturbation_level"] == warm["perturbation_level"])
        ]
        if direct.empty:
            continue
        direct_iter = float(direct["mean_iterations_success_only"].iloc[0])
        warm_iter = float(warm["mean_iterations_success_only"])
        rows.append(
            {
                "benchmark": warm["benchmark"],
                "perturbation_level": warm["perturbation_level"],
                "warm_method": warm["method"],
                "path_label": warm["path_label"],
                "direct_full_eo_mean_iterations": direct_iter,
                "warm_full_eo_mean_iterations": warm_iter,
                "iteration_reduction_factor": direct_iter / warm_iter if warm_iter > 0 else np.nan,
                "direct_success_rate": float(direct["success_rate"].iloc[0]),
                "warm_success_rate": float(warm["success_rate"]),
            }
        )
    return pd.DataFrame(rows)


def _plot_comparison(comparison_df: pd.DataFrame) -> Path:
    max_level = float(comparison_df["perturbation_level"].max())
    plot_df = comparison_df[comparison_df["perturbation_level"] == max_level].copy()
    plot_df["display_method"] = plot_df["warm_method"].str.replace("_profile_joint_path_warm_full_eo", "", regex=False)
    pivot = plot_df.pivot_table(
        index="benchmark",
        columns="display_method",
        values="iteration_reduction_factor",
        aggfunc="mean",
    ).sort_index()
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    colors = {
        "top1": "#4C78A8",
        "best_bp_like": "#59A14F",
        "best_thermal": "#F28E2B",
    }
    x = np.arange(len(pivot.index))
    columns = list(pivot.columns)
    width = 0.72 / max(len(columns), 1)
    for offset, column in enumerate(columns):
        values = pivot[column].to_numpy(dtype=float)
        ax.bar(x - 0.36 + width / 2 + offset * width, values, width=width, label=column, color=colors.get(column, "#9AA6B2"))
    ax.axhline(1.0, color="#333333", linewidth=0.8)
    ax.set_ylabel("Reduction factor", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=20, ha="right", fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", color="#E5E8EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7, ncol=max(1, len(columns)))
    ax.set_title(f"Profile-path warm-start benefit at perturbation level {max_level:g}", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    output = ROOT / "results" / "figures" / "profile_joint_trmbid_perturbation_robustness.png"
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
    solve_rows: list[dict] = []

    for benchmark, case_id, system, reference in _case_suite():
        paths = optimize_profile_paths_joint_trmbid(
            system,
            top_k=args.top_k,
            max_pairs=args.max_pairs,
            time_limit=15.0,
        )
        if not paths:
            continue
        for rank, path in enumerate(paths, start=1):
            path_rows.append(_path_record(system, benchmark, case_id, rank, path))
        selected_paths = _selected_paths(paths, system)
        for level in args.perturbation_levels:
            for trial in range(args.trials):
                initial = _perturb_reference(system, reference, rng, float(level))
                direct = solve_full_eo(system, initial, max_nfev=args.max_nfev)
                solve_rows.append(_solve_record(system, benchmark, case_id, float(level), trial, "perturbed_full_eo", direct))
                path_result_cache: dict[tuple[tuple[str, ...], tuple[str, ...]], dict] = {}
                warm_full_cache: dict[tuple[tuple[str, ...], tuple[str, ...]], dict] = {}
                for method, path in selected_paths:
                    key = _path_key(path)
                    if key not in path_result_cache:
                        path_result_cache[key] = solve_path(
                            system,
                            path,
                            initial_values=initial,
                            max_nfev=args.path_max_nfev,
                            enable_grid_search=True,
                        )
                    path_result = path_result_cache[key]
                    solve_rows.append(_solve_record(system, benchmark, case_id, float(level), trial, method, path_result, path=path))
                    if key not in warm_full_cache:
                        # Even an inexact profile-path solve may provide a useful physically structured warm start.
                        if path_result.get("values"):
                            warm_full_cache[key] = solve_full_eo(system, path_result["values"], max_nfev=args.max_nfev)
                        else:
                            warm_full_cache[key] = {
                                "success": False,
                                "iterations": np.nan,
                                "final_residual_norm": np.inf,
                                "failure_reason": "path_execution_failed",
                            }
                    warm_full = warm_full_cache[key]
                    solve_rows.append(
                        _solve_record(
                            system,
                            benchmark,
                            case_id,
                            float(level),
                            trial,
                            f"{method}_warm_full_eo",
                            warm_full,
                            path=path,
                        )
                    )

    path_df = pd.DataFrame(path_rows)
    solve_df = pd.DataFrame(solve_rows)
    summary_df = _summarize(solve_df)
    comparison_df = _compare_warm_starts(summary_df)

    path_output = ROOT / "results" / "paths" / "profile_joint_trmbid_perturbation_paths.csv"
    detail_output = ROOT / "results" / "solve_results" / "profile_joint_trmbid_perturbation_robustness.csv"
    summary_output = ROOT / "results" / "solve_results" / "profile_joint_trmbid_perturbation_robustness_summary.csv"
    comparison_output = ROOT / "results" / "solve_results" / "profile_joint_trmbid_perturbation_improvement.csv"
    path_df.to_csv(path_output, index=False)
    solve_df.to_csv(detail_output, index=False)
    summary_df.to_csv(summary_output, index=False)
    comparison_df.to_csv(comparison_output, index=False)
    figure_output = _plot_comparison(comparison_df)
    print(f"Wrote {path_output}")
    print(f"Wrote {detail_output}")
    print(f"Wrote {summary_output}")
    print(f"Wrote {comparison_output}")
    print(f"Wrote {figure_output}")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()
