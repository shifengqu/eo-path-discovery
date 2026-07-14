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
from src.discovery.constrained_path_optimization import optimize_paths_joint_trmbid
from src.models.heat_integrated_blocks import build_heat_integrated_two_block, heat_integrated_reference_values
from src.models.level1_executable_blocks import build_executable_cstr_block
from src.models.nonisothermal_flash import generate_nonisothermal_flash_cases, nonisothermal_flash_reference_values
from src.models.recycle_blocks import (
    build_mixer_splitter_recycle_block,
    build_reactor_separator_recycle_block,
    mixer_splitter_recycle_reference_values,
    reactor_separator_recycle_reference_values,
)
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7301)
    parser.add_argument("--max-nfev", type=int, default=180)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--perturbation-levels", type=float, nargs="+", default=[0.05, 0.15, 0.30])
    return parser.parse_args()


def _solve_reference(system: EquationSystem, max_nfev: int) -> dict[str, float]:
    result = solve_full_eo(system, system.default_initial_values(), max_nfev=max_nfev)
    if not result["success"]:
        raise RuntimeError(f"Could not generate reference solution for {system.metadata.get('model')}: {result['failure_reason']}")
    return {name: float(value) for name, value in result["final_values"].items()}


def _case_suite() -> list[tuple[str, str, EquationSystem, dict[str, float], int]]:
    cases: list[tuple[str, str, EquationSystem, dict[str, float], int]] = []

    for index, system in enumerate(generate_nonisothermal_flash_cases(n_cases=2, seed=7311, obfuscate=False)):
        cases.append(("nonisothermal_flash", f"noniso_{index:03d}", system, nonisothermal_flash_reference_values(system), 2))

    for index, (feed_flow, split_fraction) in enumerate([(90.0, 0.30), (130.0, 0.48)]):
        system = build_mixer_splitter_recycle_block(feed_flow=feed_flow, split_fraction=split_fraction)
        cases.append(("mixer_splitter_recycle", f"mixer_recycle_{index:03d}", system, mixer_splitter_recycle_reference_values(system), 1))

    for index, (source_temperature, sink_temperature, ua) in enumerate([(430.0, 360.0, 950.0), (465.0, 385.0, 1100.0)]):
        system = build_heat_integrated_two_block(source_temperature=source_temperature, sink_temperature=sink_temperature, ua=ua)
        cases.append(("heat_integrated_two_block", f"heat_integrated_{index:03d}", system, heat_integrated_reference_values(system), 1))

    rss_specs = [
        ("rss_000", 100.0, 130.0, 0.45, 0.50, (0.45, 0.45, 0.10)),
        ("rss_001", 120.0, 150.0, 0.38, 0.45, (0.50, 0.40, 0.10)),
    ]
    for case_id, feed_A, feed_B, conversion, recycle_fraction, liquid_composition in rss_specs:
        system = build_reactor_separator_recycle_block(
            feed_A=feed_A,
            feed_B=feed_B,
            conversion=conversion,
            recycle_fraction=recycle_fraction,
            liquid_composition=liquid_composition,
        )
        cases.append(("reactor_separator_recycle", case_id, system, reactor_separator_recycle_reference_values(system), 1))

    cstr = build_executable_cstr_block()
    cases.append(("cstr_reaction_block", "cstr_000", cstr, _solve_reference(cstr, max_nfev=120), 1))
    return cases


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
            scale = max(abs(base), 0.15 * abs(float(hi) - float(lo)), abs(variable.scale), 1.0)
        else:
            scale = max(abs(base), abs(variable.scale), 1.0)
        values[variable.name] = _clip_to_bounds(system, variable.name, base + rng.normal(0.0, level * scale))
    return values


def _path_label(system: EquationSystem, path: SolutionPath) -> str:
    metadata = system.metadata
    if metadata.get("expected_recycle_closure") in path.R and bool(set(metadata.get("expected_recycle_variables", [])).intersection(path.T)):
        return "recycle_tear_equality"
    if metadata.get("expected_closure_residual") in path.R and metadata.get("expected_coordination_variable") in path.T:
        return "heat_integration"
    if metadata.get("expected_phase_split_variable") in path.T and bool(set(metadata.get("expected_phase_closures", [])).intersection(path.R)):
        return "phase_split_normalization"
    if "beta" in path.T and any(system.equation(name).kind in {"normalization_liq", "normalization_vap"} for name in path.R):
        return "phase_split_normalization"
    if "T" in path.T and any(system.equation(name).kind == "energy_balance" for name in path.R):
        return "temperature_energy"
    if path.T == ["X"] and path.R == ["arrhenius_rate_law"]:
        return "conversion_kinetic"
    return "other"


def _path_record(system: EquationSystem, family: str, case_id: str, rank: int, path: SolutionPath, reference_norm: float) -> dict:
    return {
        "family": family,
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
        "joint_selection_objective": path.diagnostics.get("joint_selection_objective"),
        "optimization_objective": path.diagnostics.get("optimization_objective"),
        "reference_residual_norm": reference_norm,
    }


def _solve_record(
    system: EquationSystem,
    family: str,
    case_id: str,
    perturbation_level: float,
    trial: int,
    method: str,
    result: dict,
    *,
    path: SolutionPath | None = None,
) -> dict:
    return {
        "family": family,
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


def _plot_comparison(summary: pd.DataFrame) -> Path:
    full = summary[summary["method"].isin(["perturbed_full_eo", "joint_trmbid_path_warm_full_eo"])].copy()
    full = full[full["perturbation_level"] == full["perturbation_level"].max()]
    pivot = full.pivot(index="family", columns="method", values="mean_iterations_success_only").sort_index()
    labels = list(pivot.index)
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.bar(x - width / 2, pivot["perturbed_full_eo"], width=width, label="Perturbed full EO", color="#9AA6B2")
    ax.bar(x + width / 2, pivot["joint_trmbid_path_warm_full_eo"], width=width, label="Joint path warm full EO", color="#4C78A8")
    ax.set_ylabel("Mean full EO evaluations", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", color="#E5E8EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.set_title("Perturbation robustness at the largest tested disturbance", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    output = ROOT / "results" / "figures" / "joint_trmbid_perturbation_robustness.png"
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
    for family, case_id, system, reference, max_outer_dim in _case_suite():
        reference_norm = float(np.linalg.norm(system.evaluate_residual_vector(reference)))
        paths = optimize_paths_joint_trmbid(
            system,
            top_k=args.top_k,
            max_outer_dim=max_outer_dim,
            max_iterations=max(20, args.top_k * 8),
            time_limit=10.0,
        )
        if not paths:
            continue
        for rank, path in enumerate(paths, start=1):
            path_rows.append(_path_record(system, family, case_id, rank, path, reference_norm))
        top_path = paths[0]
        for level in args.perturbation_levels:
            for trial in range(args.trials):
                initial = _perturb_reference(system, reference, rng, float(level))
                direct = solve_full_eo(system, initial, max_nfev=args.max_nfev)
                solve_rows.append(_solve_record(system, family, case_id, float(level), trial, "perturbed_full_eo", direct))
                path_result = solve_path(system, top_path, initial_values=initial, max_nfev=args.max_nfev, enable_grid_search=True)
                solve_rows.append(_solve_record(system, family, case_id, float(level), trial, "joint_trmbid_path", path_result, path=top_path))
                if path_result["success"] and path_result.get("values"):
                    warm_full = solve_full_eo(system, path_result["values"], max_nfev=args.max_nfev)
                else:
                    warm_full = {
                        "success": False,
                        "iterations": np.nan,
                        "final_residual_norm": np.inf,
                        "failure_reason": "path_execution_failed",
                    }
                solve_rows.append(_solve_record(system, family, case_id, float(level), trial, "joint_trmbid_path_warm_full_eo", warm_full, path=top_path))

    path_df = pd.DataFrame(path_rows)
    solve_df = pd.DataFrame(solve_rows)
    summary_rows: list[dict] = []
    for (family, perturbation_level, method), group in solve_df.groupby(["family", "perturbation_level", "method"], dropna=False):
        successes = group[group["success"]]
        summary_rows.append(
            {
                "family": family,
                "perturbation_level": perturbation_level,
                "method": method,
                "success_rate": float(group["success"].mean()),
                "mean_iterations_success_only": float(successes["iterations"].mean()) if not successes.empty else np.nan,
                "median_iterations_success_only": float(successes["iterations"].median()) if not successes.empty else np.nan,
                "mean_residual_norm_success_only": float(successes["residual_norm"].mean()) if not successes.empty else np.nan,
                "n_records": int(group.shape[0]),
                "n_success": int(successes.shape[0]),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    comparison_rows: list[dict] = []
    for (family, perturbation_level), group in summary_df.groupby(["family", "perturbation_level"]):
        direct = group[group["method"] == "perturbed_full_eo"]
        warm = group[group["method"] == "joint_trmbid_path_warm_full_eo"]
        if direct.empty or warm.empty:
            continue
        direct_iter = float(direct["mean_iterations_success_only"].iloc[0])
        warm_iter = float(warm["mean_iterations_success_only"].iloc[0])
        comparison_rows.append(
            {
                "family": family,
                "perturbation_level": perturbation_level,
                "direct_full_eo_mean_iterations": direct_iter,
                "joint_path_warm_mean_iterations": warm_iter,
                "iteration_reduction_factor": direct_iter / warm_iter if warm_iter > 0 else np.nan,
                "direct_success_rate": float(direct["success_rate"].iloc[0]),
                "joint_path_warm_success_rate": float(warm["success_rate"].iloc[0]),
            }
        )
    comparison_df = pd.DataFrame(comparison_rows)

    path_output = ROOT / "results" / "paths" / "joint_trmbid_perturbation_paths.csv"
    detail_output = ROOT / "results" / "solve_results" / "joint_trmbid_perturbation_robustness.csv"
    summary_output = ROOT / "results" / "solve_results" / "joint_trmbid_perturbation_robustness_summary.csv"
    comparison_output = ROOT / "results" / "solve_results" / "joint_trmbid_perturbation_improvement.csv"
    path_df.to_csv(path_output, index=False)
    solve_df.to_csv(detail_output, index=False)
    summary_df.to_csv(summary_output, index=False)
    comparison_df.to_csv(comparison_output, index=False)
    figure_output = _plot_comparison(summary_df)
    print(f"Wrote {path_output}")
    print(f"Wrote {detail_output}")
    print(f"Wrote {summary_output}")
    print(f"Wrote {comparison_output}")
    print(f"Wrote {figure_output}")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()
