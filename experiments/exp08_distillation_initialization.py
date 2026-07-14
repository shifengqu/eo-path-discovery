from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from distillation_common import (
    ROOT,
    default_cases,
    discover_v1,
    discover_v2,
    ensure_dirs,
    full_eo_from_values,
    normalization_violations,
    run_path_warm_start,
    save_bar,
    temperature_bound_violations,
)
from src.models.distillation_bp_synthetic import build_synthetic_distillation_column, liquid_name, temperature_name, vapor_name
from src.solvers.manual_bp import solve_manual_bp


def random_initial_values(system, rng: np.random.Generator) -> dict[str, float]:
    values = {}
    for variable in system.variables:
        lo, hi = variable.bounds
        if variable.kind == "temperature":
            values[variable.name] = float(rng.uniform(float(lo), float(hi)))
        elif "composition" in variable.kind:
            values[variable.name] = float(rng.uniform(0.0, 1.0))
        else:
            values[variable.name] = float(variable.initial_value or 1.0)
    return values


def flat_profile_values(system) -> dict[str, float]:
    n_stages = int(system.parameters["N_stages"])
    n_components = int(system.parameters["N_components"])
    T_min = float(system.parameters["T_min"])
    T_max = float(system.parameters["T_max"])
    values = {}
    for j in range(n_stages):
        values[temperature_name(j)] = 0.5 * (T_min + T_max)
    for i in range(n_components):
        for j in range(n_stages):
            values[liquid_name(i, j)] = 1.0 / n_components
            values[vapor_name(i, j)] = 1.0 / n_components
    return values


def method_row(case: dict, method: str, system, initial_values: dict[str, float]) -> dict:
    start = time.perf_counter()
    result = full_eo_from_values(system, initial_values)
    values = result["final_values"]
    return {
        "case_id": case["case_id"],
        "N_stages": case["N_stages"],
        "N_components": case["N_components"],
        "method": method,
        "success": result["success"],
        "full_eo_iterations": result["iterations"],
        "wall_time": time.perf_counter() - start,
        "final_residual_norm": result["final_residual_norm"],
        "temperature_bound_violation_count": temperature_bound_violations(system, values),
        "negative_composition_count": result["negative_composition_count"],
        "normalization_violation_count": normalization_violations(system, values),
        "failure_reason": result["failure_reason"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_cases", type=int, default=3)
    parser.add_argument("--stages", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--components", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    rng = np.random.default_rng(args.seed + 991)
    rows: list[dict] = []
    for case in default_cases(args.n_cases, args.seed, args.stages, args.components):
        system = build_synthetic_distillation_column(case)
        oracle = solve_manual_bp(system)
        v1_paths = discover_v1(system, top_k=1)
        v2_paths = discover_v2(system, top_k=1)
        warm_starts = {
            "random_full_eo": random_initial_values(system, rng),
            "flat_profile_full_eo": flat_profile_values(system),
            "manual_bp_warm_start": oracle["values"] if oracle["success"] else flat_profile_values(system),
            "v1_structure_path_warm_start": run_path_warm_start(system, v1_paths[0]) if v1_paths else flat_profile_values(system),
            "v2_bp_path_warm_start": run_path_warm_start(system, v2_paths[0]) if v2_paths else flat_profile_values(system),
        }
        for method, values in warm_starts.items():
            rows.append(method_row(case, method, system, values))

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "solve_results" / "distillation_initialization.csv", index=False)

    success = df.groupby("method")["success"].mean().sort_values(ascending=False)
    save_bar(
        list(success.index),
        [float(v) for v in success.values],
        "success rate",
        "Distillation full EO success by start type",
        ROOT / "results" / "figures" / "distillation_initialization_success_rate.png",
    )

    fig = df.boxplot(column="full_eo_iterations", by="method", rot=25, figsize=(8, 4), grid=False).get_figure()
    plt.title("Full EO function evaluations by start type")
    plt.suptitle("")
    plt.ylabel("function evaluations")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "distillation_full_eo_iterations_boxplot.png", dpi=220)
    plt.close(fig)

    violations = df.groupby("method")["temperature_bound_violation_count"].mean().sort_values()
    save_bar(
        list(violations.index),
        [float(v) for v in violations.values],
        "mean violations",
        "Temperature bound violations",
        ROOT / "results" / "figures" / "distillation_bound_violation_comparison.png",
        ylim=None,
    )
    print(success.to_string())
    print(df.groupby("method")["full_eo_iterations"].mean().round(2).to_string())


if __name__ == "__main__":
    main()
