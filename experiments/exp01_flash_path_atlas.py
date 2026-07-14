from __future__ import annotations

import argparse

import pandas as pd

from common import (
    ROOT,
    build_explicit_system,
    discover_case_paths,
    ensure_result_dirs,
    path_record,
    rr_checks_for_paths,
    save_cases_csv,
    simple_bar,
    topk_hit_rates,
    write_diagnostic_examples,
)
from src.models.flash_case_generator import generate_flash_cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_cases", type=int, default=20)
    parser.add_argument("--components", type=int, nargs="+", default=[2, 3, 5, 10])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_result_dirs()
    write_diagnostic_examples()
    cases = generate_flash_cases(args.components, args.n_cases, args.seed)
    save_cases_csv(cases)
    rows = []
    for case in cases:
        system = build_explicit_system(case)
        paths = discover_case_paths(system, top_k=20, scoring_mode="full", candidate_pool_size=12)
        checks = rr_checks_for_paths(system, paths, {"success": True, "beta": case["beta_rr"]})
        for rank, (path, check) in enumerate(zip(paths, checks), start=1):
            rows.append(path_record(case, rank, path, check))
    df = pd.DataFrame(rows)
    output = ROOT / "results" / "paths" / "flash_path_atlas.csv"
    df.to_csv(output, index=False)

    ranks = df[df["rr_equivalent"]].groupby("case_id")["rank"].min().reindex(df["case_id"].unique())
    fig_dir = ROOT / "results" / "figures"
    ax = ranks.dropna().plot.hist(bins=range(1, 22), title="RR-equivalent rank distribution", color="#3c78a8")
    ax.set_xlabel("Best RR-equivalent rank")
    ax.figure.tight_layout()
    ax.figure.savefig(fig_dir / "rr_equivalent_rank_distribution.png", dpi=160)
    ax.figure.clf()

    hit_rates = topk_hit_rates(df)
    simple_bar(
        list(hit_rates.keys()),
        list(hit_rates.values()),
        "Hit rate",
        "Top-K RR-equivalent hit rate",
        fig_dir / "topk_rr_hit_rate.png",
    )

    class_counts = df["path_class"].value_counts().sort_index()
    simple_bar(
        class_counts.index.tolist(),
        class_counts.values.tolist(),
        "Path count",
        "Path class distribution",
        fig_dir / "path_class_distribution.png",
    )


if __name__ == "__main__":
    main()
