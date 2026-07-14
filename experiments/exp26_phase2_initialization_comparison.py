from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs
from src.core import EquationSystem, SolutionPath
from src.discovery.bp_equivalence import is_bubble_closure_profile, is_temperature_profile_path
from src.discovery.constrained_path_optimization import optimize_paths_joint_binary, optimize_profile_paths_constrained
from src.discovery.path_probing import probe_rerank_paths
from src.models.distillation_r1_cmo import build_r1_cmo_distillation_column, generate_r1_cmo_realistic_case
from src.models.distillation_r2_mesh import build_r2_mesh_distillation_column, generate_r2_mesh_case, r2_reference_solution_values
from src.models.recycle_blocks import build_reactor_separator_recycle_block, reactor_separator_recycle_reference_values
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.manual_r1_bp import solve_manual_r1_bp
from src.solvers.outer_solver import solve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7201)
    parser.add_argument("--max-nfev", type=int, default=300)
    return parser.parse_args()


def _random_initial_values(system: EquationSystem, rng: np.random.Generator) -> dict[str, float]:
    values: dict[str, float] = {}
    for variable in system.variables:
        lo, hi = variable.bounds
        if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
            lower = float(lo)
            upper = float(hi)
            span = upper - lower
            margin = max(1e-10, 1e-6 * span)
            values[variable.name] = float(rng.uniform(lower + margin, upper - margin))
        elif variable.initial_value is not None:
            jitter = rng.uniform(0.5, 1.5)
            values[variable.name] = float(variable.initial_value * jitter)
        else:
            values[variable.name] = float(rng.uniform(0.5, 1.5))
    return values


def _solve_record(benchmark: str, case_id: str, method: str, result: dict, trial: int | None = None, path_label: str | None = None) -> dict:
    return {
        "benchmark": benchmark,
        "case_id": case_id,
        "trial": trial,
        "method": method,
        "path_label": path_label,
        "success": bool(result["success"]),
        "iterations": result.get("iterations", result.get("outer_iterations")),
        "inner_solves": result.get("inner_solves"),
        "residual_norm": result.get("final_residual_norm", result.get("residual_norm")),
        "failure_reason": result.get("failure_reason", ""),
    }


def _profile_path_label(system: EquationSystem, path: SolutionPath) -> str:
    if is_temperature_profile_path(system, path) and is_bubble_closure_profile(system, path):
        return "bp_like_temperature_vapor_normalization"
    if is_temperature_profile_path(system, path) and all(system.equation(name).kind == "energy_balance" for name in path.R):
        return "thermal_profile_temperature_energy_balance"
    return "other"


def _rss_path_label(system: EquationSystem, path: SolutionPath) -> str:
    if system.metadata["expected_phase_split_variable"] in path.T and bool(set(system.metadata["expected_phase_closures"]).intersection(path.R)):
        return "phase_split_normalization"
    if system.metadata["expected_recycle_closure"] in path.R and bool(set(system.metadata["expected_recycle_variables"]).intersection(path.T)):
        return "recycle_tear_equality"
    if path.T == [system.metadata["expected_conversion_variable"]] and path.R == [system.metadata["expected_kinetic_closure"]]:
        return "conversion_kinetic"
    return "other"


def _r1_cases() -> list[tuple[str, EquationSystem, dict[str, float], SolutionPath]]:
    cases: list[tuple[str, EquationSystem, dict[str, float], SolutionPath]] = []
    for index, (n_stages, n_components, seed) in enumerate([(6, 3, 4101), (8, 4, 4102), (7, 2, 4103)]):
        case = generate_r1_cmo_realistic_case(n_stages=n_stages, n_components=n_components, seed=seed, case_id=f"r1_init_{index:03d}")
        system = build_r1_cmo_distillation_column(case)
        reference = solve_manual_r1_bp(system, max_nfev=300)["values"]
        path = optimize_profile_paths_constrained(system, top_k=1, max_pairs=80)[0]
        cases.append((case["case_id"], system, reference, path))
    return cases


def _r2_cases() -> list[tuple[str, EquationSystem, dict[str, float], SolutionPath]]:
    cases: list[tuple[str, EquationSystem, dict[str, float], SolutionPath]] = []
    for index, (n_stages, n_components, seed) in enumerate([(4, 3, 6201), (5, 3, 6202), (4, 4, 6203)]):
        case = generate_r2_mesh_case(n_stages=n_stages, n_components=n_components, seed=seed, case_id=f"r2_init_{index:03d}")
        system = build_r2_mesh_distillation_column(case)
        reference = r2_reference_solution_values(case)
        path = optimize_profile_paths_constrained(system, top_k=1, max_pairs=80)[0]
        cases.append((case["case_id"], system, reference, path))
    return cases


def _rss_cases() -> list[tuple[str, EquationSystem, dict[str, float], SolutionPath]]:
    specs = [
        ("rss_init_000", 100.0, 130.0, 0.45, 0.50, (0.45, 0.45, 0.10)),
        ("rss_init_001", 120.0, 150.0, 0.38, 0.45, (0.50, 0.40, 0.10)),
        ("rss_init_002", 90.0, 140.0, 0.52, 0.55, (0.40, 0.48, 0.12)),
    ]
    cases: list[tuple[str, EquationSystem, dict[str, float], SolutionPath]] = []
    for case_id, feed_A, feed_B, conversion, recycle_fraction, liquid_composition in specs:
        system = build_reactor_separator_recycle_block(
            feed_A=feed_A,
            feed_B=feed_B,
            conversion=conversion,
            recycle_fraction=recycle_fraction,
            liquid_composition=liquid_composition,
            obfuscate=False,
        )
        reference = reactor_separator_recycle_reference_values(system)
        # The joint MILP is a structural surrogate; structurally near-tied
        # candidates (e.g. the two sides of a recycle equality) are reordered by
        # the cheap numerical probe before execution (U2).
        candidates = optimize_paths_joint_binary(system, top_k=3, max_outer_dim=1, max_iterations=120)
        path = probe_rerank_paths(system, candidates)[0]
        cases.append((case_id, system, reference, path))
    return cases


def _run_case_family(benchmark: str, cases: list[tuple[str, EquationSystem, dict[str, float], SolutionPath]], rng: np.random.Generator, trials: int, max_nfev: int) -> list[dict]:
    rows: list[dict] = []
    for case_id, system, reference, path in cases:
        path_label = _profile_path_label(system, path) if benchmark.startswith("R") else _rss_path_label(system, path)
        default_full = solve_full_eo(system, system.default_initial_values(), max_nfev=max_nfev)
        reference_full = solve_full_eo(system, reference, max_nfev=max_nfev)
        rows.append(_solve_record(benchmark, case_id, "default_full_eo", default_full, path_label=path_label))
        rows.append(_solve_record(benchmark, case_id, "manual_or_reference_warm_full_eo", reference_full, path_label=path_label))
        for trial in range(trials):
            random_initial = _random_initial_values(system, rng)
            random_full = solve_full_eo(system, random_initial, max_nfev=max_nfev)
            rows.append(_solve_record(benchmark, case_id, "random_full_eo", random_full, trial=trial, path_label=path_label))
            path_result = solve_path(system, path, initial_values=random_initial, max_nfev=max_nfev, enable_grid_search=True)
            rows.append(_solve_record(benchmark, case_id, "discovered_path", path_result, trial=trial, path_label=path_label))
            if path_result["success"] and path_result.get("values"):
                warm_full = solve_full_eo(system, path_result["values"], max_nfev=max_nfev)
            else:
                warm_full = {"success": False, "iterations": np.nan, "final_residual_norm": np.inf, "failure_reason": "path_execution_failed"}
            rows.append(_solve_record(benchmark, case_id, "discovered_path_warm_full_eo", warm_full, trial=trial, path_label=path_label))
    return rows


def main() -> None:
    args = parse_args()
    ensure_result_dirs()
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    rows.extend(_run_case_family("R1_CMO_enhanced", _r1_cases(), rng, args.trials, args.max_nfev))
    rows.extend(_run_case_family("R2_MESH_distillation", _r2_cases(), rng, args.trials, args.max_nfev))
    rows.extend(_run_case_family("reactor_separator_recycle", _rss_cases(), rng, args.trials, args.max_nfev))
    detail_df = pd.DataFrame(rows)
    summary_rows: list[dict] = []
    for (benchmark, method), group in detail_df.groupby(["benchmark", "method"], dropna=False):
        successful = group[group["success"]]
        summary_rows.append(
            {
                "benchmark": benchmark,
                "method": method,
                "success_rate": float(group["success"].mean()),
                "mean_iterations_success_only": float(successful["iterations"].mean()) if not successful.empty else np.nan,
                "median_iterations_success_only": float(successful["iterations"].median()) if not successful.empty else np.nan,
                "mean_residual_norm_success_only": float(successful["residual_norm"].mean()) if not successful.empty else np.nan,
                "n_records": int(group.shape[0]),
                "n_success": int(successful.shape[0]),
            }
        )
    summary = pd.DataFrame(summary_rows)
    detail_output = ROOT / "results" / "solve_results" / "phase2_initialization_comparison.csv"
    summary_output = ROOT / "results" / "solve_results" / "phase2_initialization_comparison_summary.csv"
    detail_df.to_csv(detail_output, index=False)
    summary.to_csv(summary_output, index=False)
    print(f"Wrote {detail_output}")
    print(f"Wrote {summary_output}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
