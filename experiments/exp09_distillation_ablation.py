from __future__ import annotations

import argparse
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import discover_case_paths
from distillation_common import (
    ROOT,
    bp_rank,
    default_cases,
    discover_v1,
    discover_v2,
    ensure_dirs,
    full_eo_from_values,
    run_path_warm_start,
    save_bar,
)
from src.discovery.bp_equivalence import check_bp_equivalence
from src.discovery.path_scoring import score_path
from src.discovery.profile_path_discovery import discover_profile_paths
from src.models.distillation_bp_synthetic import build_synthetic_distillation_column
from src.solvers.manual_bp import solve_manual_bp


def discover_profile_without_block_reward(system, top_k: int):
    paths = discover_profile_paths(system, top_k=max(top_k, 20), scoring_mode="full", max_pairs=24)
    adjusted = []
    for path in paths:
        new_path = deepcopy(path)
        new_path.diagnostics["inner_block_class"] = "dense_nonlinear_block"
        new_path.diagnostics["num_structured_banded_blocks"] = 0
        new_path.scores = score_path(system, new_path, scoring_mode="full")
        adjusted.append(new_path)
    adjusted.sort(key=lambda path: -path.scores["total_score"])
    return adjusted[:top_k]


def evaluate_method(case, system, oracle, method: str, paths, top_k: int) -> dict:
    rows = []
    for rank, path in enumerate(paths[:top_k], start=1):
        check = check_bp_equivalence(system, path, oracle)
        rows.append({"rank": rank, "bp_equivalent": bool(check["bp_equivalent"])})
    rank_value = bp_rank(rows)
    top_path = paths[0] if paths else None
    if top_path is not None:
        warm = run_path_warm_start(system, top_path)
        full = full_eo_from_values(system, warm)
        warm_success = bool(full["success"])
        iterations = int(full["iterations"])
        failure_reason = full["failure_reason"]
    else:
        warm_success = False
        iterations = 0
        failure_reason = "no_path"
    return {
        "case_id": case["case_id"],
        "N_stages": case["N_stages"],
        "N_components": case["N_components"],
        "scoring_mode": method,
        "bp_equivalent_rank": rank_value,
        "top1_hit": bool(rank_value <= 1),
        "top3_hit": bool(rank_value <= 3),
        "top5_hit": bool(rank_value <= 5),
        "top10_hit": bool(rank_value <= 10),
        "warm_start_success": warm_success,
        "full_eo_success": warm_success,
        "average_iterations": iterations,
        "failure_reason": failure_reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_cases", type=int, default=3)
    parser.add_argument("--stages", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--components", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    ensure_dirs()
    rows = []
    for case in default_cases(args.n_cases, args.seed, args.stages, args.components):
        system = build_synthetic_distillation_column(case)
        oracle = solve_manual_bp(system)
        methods = {
            "v1_structure_only": discover_v1(system, top_k=args.top_k),
            "v2_without_profile_grouping": discover_case_paths(system, top_k=args.top_k, scoring_mode="full", candidate_pool_size=18),
            "v2_profile_without_physics": discover_profile_paths(system, top_k=args.top_k, scoring_mode="profile_only", max_pairs=24),
            "v2_profile_physics_no_structured_block": discover_profile_without_block_reward(system, args.top_k),
            "full_v2": discover_v2(system, top_k=args.top_k, scoring_mode="full"),
        }
        for method, paths in methods.items():
            rows.append(evaluate_method(case, system, oracle, method, paths, args.top_k))

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "solve_results" / "distillation_ablation.csv", index=False)
    rank_plot = df.copy()
    rank_plot["rank_plot"] = rank_plot["bp_equivalent_rank"].fillna(args.top_k + 1)
    fig = rank_plot.boxplot(column="rank_plot", by="scoring_mode", rot=35, figsize=(8.5, 4.4), grid=False).get_figure()
    plt.title("BP-equivalent path rank by ablation")
    plt.suptitle("")
    plt.ylabel(f"rank (missing = {args.top_k + 1})")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "distillation_ablation_bp_rank.png", dpi=220)
    plt.close(fig)

    success = df.groupby("scoring_mode")["warm_start_success"].mean().sort_values(ascending=False)
    save_bar(
        list(success.index),
        [float(v) for v in success.values],
        "warm-start success rate",
        "Distillation ablation warm-start success",
        ROOT / "results" / "figures" / "distillation_ablation_success_rate.png",
    )
    print(df.groupby("scoring_mode")[["top1_hit", "top3_hit", "top5_hit", "top10_hit", "warm_start_success"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
