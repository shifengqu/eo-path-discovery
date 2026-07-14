from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import ROOT, build_explicit_system, discover_case_paths, ensure_result_dirs, simple_bar, write_diagnostic_examples
from src.discovery.rr_equivalence import check_rr_equivalence
from src.models.flash_case_generator import generate_flash_cases
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


SCORING_MODES = ["structure_only", "structure_assignment", "structure_physics", "structure_physics_init", "full"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_cases", type=int, default=20)
    parser.add_argument("--components", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_result_dirs()
    write_diagnostic_examples()
    cases = generate_flash_cases(args.components, args.n_cases, args.seed)
    rows = []
    for case in cases:
        system = build_explicit_system(case)
        for mode in SCORING_MODES:
            paths = discover_case_paths(system, top_k=10, scoring_mode=mode, candidate_pool_size=12)
            rr_rank = np.nan
            top_check = None
            for rank, path in enumerate(paths, start=1):
                check = check_rr_equivalence(system, path, {"success": True, "beta": case["beta_rr"]})
                if check["rr_equivalent"] and np.isnan(rr_rank):
                    rr_rank = rank
                if rank == 1:
                    top_check = check
            top_path = paths[0] if paths else None
            path_result = top_check.get("path_result") if top_check and top_check.get("rr_equivalent") else None
            if path_result is None and top_path is not None:
                path_result = solve_path(system, top_path, max_nfev=40, enable_grid_search=False)
            initial = path_result["values"] if path_result and path_result["success"] else system.default_initial_values()
            full = solve_full_eo(system, initial, max_nfev=40)
            rows.append(
                {
                    "case_id": case["case_id"],
                    "Nc": case["Nc"],
                    "scoring_mode": mode,
                    "rr_equivalent_rank": rr_rank,
                    "top1_hit": bool(rr_rank == 1),
                    "top3_hit": bool(rr_rank <= 3),
                    "top5_hit": bool(rr_rank <= 5),
                    "top10_hit": bool(rr_rank <= 10),
                    "path_execution_success": bool(path_result and path_result["success"]),
                    "full_eo_success": full["success"],
                    "outer_iterations": path_result.get("outer_iterations") if path_result else np.nan,
                    "full_eo_iterations": full["iterations"],
                    "bound_violation_count": full["bound_violation_count"],
                    "failure_reason": full["failure_reason"],
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "solve_results" / "ablation.csv", index=False)

    avg_rank = df.groupby("scoring_mode")["rr_equivalent_rank"].mean().reindex(SCORING_MODES)
    simple_bar(avg_rank.index.tolist(), avg_rank.fillna(0.0).values.tolist(), "Average rank", "Ablation RR-equivalent rank", ROOT / "results" / "figures" / "ablation_rr_rank.png")

    topk = df.groupby("scoring_mode")[["top1_hit", "top3_hit", "top5_hit", "top10_hit"]].mean().reindex(SCORING_MODES)
    ax = topk.plot(kind="bar", figsize=(8, 4), ylim=(0, 1), title="Ablation top-K hit rate")
    ax.set_ylabel("Hit rate")
    ax.figure.tight_layout()
    ax.figure.savefig(ROOT / "results" / "figures" / "ablation_topk_hit_rate.png", dpi=160)

    success = df.groupby("scoring_mode")["full_eo_success"].mean().reindex(SCORING_MODES)
    simple_bar(success.index.tolist(), success.values.tolist(), "Success rate", "Ablation full EO success rate", ROOT / "results" / "figures" / "ablation_success_rate.png")


if __name__ == "__main__":
    main()
