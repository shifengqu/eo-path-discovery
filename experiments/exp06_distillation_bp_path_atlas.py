from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from distillation_common import (
    ROOT,
    bp_rank,
    default_cases,
    discover_v1,
    discover_v2,
    ensure_dirs,
    path_record,
    save_bar,
    topk_hit_rates,
)
from src.discovery.bp_equivalence import check_bp_equivalence
from src.models.distillation_bp_synthetic import build_synthetic_distillation_column
from src.solvers.manual_bp import solve_manual_bp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_cases", type=int, default=3)
    parser.add_argument("--stages", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--components", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    ensure_dirs()
    rows: list[dict] = []
    rank_rows: list[dict] = []
    for case in default_cases(args.n_cases, args.seed, args.stages, args.components):
        system = build_synthetic_distillation_column(case)
        oracle = solve_manual_bp(system)
        for method, paths in [
            ("v1_structure", discover_v1(system, top_k=args.top_k)),
            ("v2_profile_full", discover_v2(system, top_k=args.top_k, scoring_mode="full")),
        ]:
            method_rows: list[dict] = []
            for rank, path in enumerate(paths, start=1):
                check = check_bp_equivalence(system, path, oracle)
                record = path_record(case, method, rank, path, check)
                rows.append(record)
                method_rows.append(record)
            rank_rows.append(
                {
                    "case_id": case["case_id"],
                    "N_stages": case["N_stages"],
                    "N_components": case["N_components"],
                    "method": method,
                    "bp_rank": bp_rank(method_rows),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "paths" / "distillation_bp_path_atlas.csv", index=False)
    ranks = pd.DataFrame(rank_rows)

    hit = topk_hit_rates(df, "v2_profile_full")
    save_bar(
        [key.replace("top_", "top-") for key in hit],
        list(hit.values()),
        "BP-equivalent hit rate",
        "V2 BP path top-K hit rate",
        ROOT / "results" / "figures" / "distillation_bp_topk_hit_rate.png",
    )

    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    plot_df = ranks.copy()
    plot_df["bp_rank_plot"] = plot_df["bp_rank"].fillna(args.top_k + 1)
    plot_df.boxplot(column="bp_rank_plot", by="method", ax=ax, grid=False)
    ax.set_title("V1 vs V2 BP-equivalent path rank")
    ax.figure.suptitle("")
    ax.set_ylabel(f"rank (missing = {args.top_k + 1})")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "distillation_v1_vs_v2_bp_rank.png", dpi=220)
    plt.close(fig)

    class_counts = df[df["method"] == "v2_profile_full"]["inner_block_class"].value_counts()
    save_bar(
        list(class_counts.index),
        [float(v) for v in class_counts.values],
        "path count",
        "Distillation path class distribution",
        ROOT / "results" / "figures" / "distillation_path_class_distribution.png",
        ylim=None,
    )

    print(df.groupby("method")["bp_equivalent"].mean().to_string())
    print(hit)


if __name__ == "__main__":
    main()
