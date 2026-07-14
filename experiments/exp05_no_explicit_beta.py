from __future__ import annotations

import argparse

import pandas as pd

from common import (
    ROOT,
    build_no_beta_system,
    discover_case_paths,
    ensure_result_dirs,
    path_record,
    rr_checks_for_paths,
    write_diagnostic_examples,
)
from src.models.flash_case_generator import generate_flash_cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_cases", type=int, default=10)
    parser.add_argument("--components", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_result_dirs()
    write_diagnostic_examples()
    cases = generate_flash_cases(args.components, args.n_cases, args.seed)
    path_rows = []
    solve_rows = []
    for case in cases:
        system = build_no_beta_system(case)
        paths = discover_case_paths(system, top_k=20, scoring_mode="full", candidate_pool_size=12)
        checks = rr_checks_for_paths(system, paths, {"success": True, "beta": case["beta_rr"]})
        best = None
        for rank, (path, check) in enumerate(zip(paths, checks), start=1):
            path_rows.append(path_record(case, rank, path, check))
            is_derived = any(name in {"beta_VF", "beta_V_over_VplusL"} for name in path.T)
            if best is None and is_derived and check["rr_equivalent"]:
                best = (rank, path, check)
        solve_rows.append(
            {
                "case_id": case["case_id"],
                "Nc": case["Nc"],
                "derived_path_found": best is not None,
                "derived_path_rank": best[0] if best else None,
                "T": str(best[1].T) if best else "",
                "R": str(best[1].R) if best else "",
                "beta_rr": case["beta_rr"],
                "beta_path": best[2]["beta_path"] if best else None,
                "abs_error": best[2]["abs_error"] if best else None,
                "rr_equivalent": bool(best and best[2]["rr_equivalent"]),
                "failure_reason": "" if best else "no_derived_rr_equivalent_path",
            }
        )
    pd.DataFrame(path_rows).to_csv(ROOT / "results" / "paths" / "no_explicit_beta_paths.csv", index=False)
    pd.DataFrame(solve_rows).to_csv(ROOT / "results" / "solve_results" / "no_explicit_beta.csv", index=False)


if __name__ == "__main__":
    main()

