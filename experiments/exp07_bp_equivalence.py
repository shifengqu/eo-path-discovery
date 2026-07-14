from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from distillation_common import ROOT, default_cases, discover_v2, ensure_dirs
from src.discovery.bp_equivalence import check_bp_equivalence
from src.models.distillation_bp_synthetic import build_synthetic_distillation_column
from src.solvers.manual_bp import bp_outer_residual, solve_manual_bp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_cases", type=int, default=3)
    parser.add_argument("--stages", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--components", type=int, nargs="+", default=[2])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    ensure_dirs()
    rows: list[dict] = []
    for case in default_cases(args.n_cases, args.seed, args.stages, args.components):
        system = build_synthetic_distillation_column(case)
        oracle = solve_manual_bp(system)
        paths = discover_v2(system, top_k=args.top_k)
        best = None
        best_check = None
        for rank, path in enumerate(paths, start=1):
            check = check_bp_equivalence(system, path, oracle)
            if check["bp_equivalent"]:
                best = (rank, path)
                best_check = check
                break
        if best is None or best_check is None:
            rows.append(
                {
                    "case_id": case["case_id"],
                    "N_stages": case["N_stages"],
                    "N_components": case["N_components"],
                    "path_rank": np.nan,
                    "success": False,
                    "T_error_vs_oracle": np.nan,
                    "x_error_vs_oracle": np.nan,
                    "y_error_vs_oracle": np.nan,
                    "residual_norm": np.inf,
                    "failure_reason": "no_bp_equivalent_path",
                }
            )
            continue
        rank, path = best
        rows.append(
            {
                "case_id": case["case_id"],
                "N_stages": case["N_stages"],
                "N_components": case["N_components"],
                "path_rank": rank,
                "T_group": path.diagnostics.get("T_group"),
                "R_group": path.diagnostics.get("R_group"),
                "success": True,
                "T_error_vs_oracle": best_check["T_error_vs_oracle"],
                "x_error_vs_oracle": best_check["x_error_vs_oracle"],
                "y_error_vs_oracle": best_check["y_error_vs_oracle"],
                "residual_norm": best_check["residual_norm"],
                "failure_reason": "",
            }
        )

        stages = np.arange(1, case["N_stages"] + 1)
        fig, ax = plt.subplots(figsize=(5.6, 3.5))
        ax.plot(stages, case["T_true"], marker="o", label="manufactured true")
        ax.plot(stages, oracle["T_bp"], marker="s", label="manual BP")
        ax.plot(stages, best_check["T_path"], marker="^", label="discovered path")
        ax.set_xlabel("stage")
        ax.set_ylabel("temperature (K)")
        ax.set_title(f"BP temperature profile, case {case['case_id']}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(ROOT / "results" / "figures" / f"bp_temperature_profile_case_{case['case_id']}.png", dpi=220)
        plt.close(fig)

        residual = bp_outer_residual(system, best_check["T_path"])
        fig, ax = plt.subplots(figsize=(5.6, 3.5))
        ax.bar(stages, residual, color="#3775BA", edgecolor="#272727", linewidth=0.6)
        ax.axhline(0.0, color="#767676", linewidth=0.8)
        ax.set_xlabel("stage")
        ax.set_ylabel("bubble residual")
        ax.set_title(f"Outer residual at discovered BP path, case {case['case_id']}")
        fig.tight_layout()
        fig.savefig(ROOT / "results" / "figures" / f"bp_outer_residual_case_{case['case_id']}.png", dpi=220)
        plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "solve_results" / "bp_equivalence.csv", index=False)
    print(df[["case_id", "success", "path_rank", "T_error_vs_oracle", "residual_norm"]].to_string(index=False))


if __name__ == "__main__":
    main()
