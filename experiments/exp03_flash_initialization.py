from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import ROOT, build_explicit_system, discover_case_paths, ensure_result_dirs, simple_bar, write_diagnostic_examples
from src.discovery.rr_equivalence import check_rr_equivalence
from src.models.flash_case_generator import generate_flash_cases
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_cases", type=int, default=20)
    parser.add_argument("--components", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def rr_initial_values(case: dict) -> dict[str, float]:
    values = {"beta": float(case["beta_rr"])}
    for i, value in enumerate(case["x_rr"]):
        values[f"x_{i}"] = float(value)
    for i, value in enumerate(case["y_rr"]):
        values[f"y_{i}"] = float(value)
    return values


def random_initial_values(system, rng: np.random.Generator) -> dict[str, float]:
    values = {}
    for variable in system.variables:
        lo, hi = variable.bounds
        if lo is not None and hi is not None:
            values[variable.name] = float(rng.uniform(float(lo), float(hi)))
        else:
            values[variable.name] = float(rng.uniform(0.0, 1.0))
    return values


def uniform_initial_values(case: dict) -> dict[str, float]:
    nc = case["Nc"]
    values = {"beta": 0.5}
    for i in range(nc):
        values[f"x_{i}"] = 1.0 / nc
        values[f"y_{i}"] = 1.0 / nc
    return values


def path_initial_values(system, scoring_mode: str) -> tuple[dict[str, float], dict]:
    paths = discover_case_paths(system, top_k=10, scoring_mode=scoring_mode, candidate_pool_size=12)
    if not paths:
        return system.default_initial_values(), {"success": False, "failure_reason": "no_paths"}
    # Prefer the first numerically RR-equivalent path if available; otherwise use the top-ranked path.
    for path in paths:
        check = check_rr_equivalence(system, path)
        if check["rr_equivalent"]:
            return check["path_result"]["values"], {"success": True, "failure_reason": "", "path": path}
    result = solve_path(system, paths[0], max_nfev=40, enable_grid_search=False)
    return (result["values"] if result["success"] else system.default_initial_values()), result


def main() -> None:
    args = parse_args()
    ensure_result_dirs()
    write_diagnostic_examples()
    rng = np.random.default_rng(args.seed + 1000)
    rows = []
    cases = generate_flash_cases(args.components, args.n_cases, args.seed)
    for case in cases:
        system = build_explicit_system(case)
        initializers = {
            "random_full_eo": random_initial_values(system, rng),
            "uniform_composition_full_eo": uniform_initial_values(case),
            "manual_rr_warm_start": rr_initial_values(case),
            "proposed_path_warm_start": path_initial_values(system, "full")[0],
            "structure_only_path_warm_start": path_initial_values(system, "structure_only")[0],
        }
        for method, initial in initializers.items():
            result = solve_full_eo(system, initial, max_nfev=40)
            rows.append(
                {
                    "case_id": case["case_id"],
                    "Nc": case["Nc"],
                    "method": method,
                    "success": result["success"],
                    "full_eo_iterations": result["iterations"],
                    "wall_time": result["wall_time"],
                    "final_residual_norm": result["final_residual_norm"],
                    "negative_composition_count": result["negative_composition_count"],
                    "bound_violation_count": result["bound_violation_count"],
                    "beta_initial": initial.get("beta"),
                    "beta_final": result["final_values"].get("beta"),
                    "failure_reason": result["failure_reason"],
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "solve_results" / "flash_initialization.csv", index=False)

    success = df.groupby("method")["success"].mean().sort_index()
    simple_bar(success.index.tolist(), success.values.tolist(), "Success rate", "Warm-start success rate", ROOT / "results" / "figures" / "initialization_success_rate.png")

    fig = df.boxplot(column="full_eo_iterations", by="method", rot=30, figsize=(8, 4), grid=False).get_figure()
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "full_eo_iterations_boxplot.png", dpi=160)

    violations = df.groupby("method")["bound_violation_count"].mean().sort_index()
    simple_bar(violations.index.tolist(), violations.values.tolist(), "Mean violations", "Bound violation comparison", ROOT / "results" / "figures" / "bound_violation_comparison.png")


if __name__ == "__main__":
    main()
