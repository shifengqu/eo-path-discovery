from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT, build_explicit_system, discover_case_paths, ensure_result_dirs, write_diagnostic_examples
from src.discovery.rr_equivalence import check_rr_equivalence
from src.models.flash_case_generator import generate_flash_cases
from src.solvers.inner_solver import solve_inner
from src.solvers.manual_rr import rachford_rice_residual


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_cases", type=int, default=5)
    parser.add_argument("--components", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def path_closure_curve(system, path, beta_grid: np.ndarray) -> np.ndarray:
    residuals = []
    for beta in beta_grid:
        inner = solve_inner(system, path, {path.T[0]: float(beta)}, max_nfev=200, relax_composition_upper=True)
        if not inner["success"]:
            residuals.append(np.nan)
        else:
            residuals.append(float(system.evaluate_residual_vector(inner["values"], path.R)[0]))
    return np.array(residuals, dtype=float)


def main() -> None:
    args = parse_args()
    ensure_result_dirs()
    write_diagnostic_examples()
    rows = []
    cases = generate_flash_cases(args.components, args.n_cases, args.seed)
    beta_grid = np.linspace(1e-5, 1.0 - 1e-5, 120)
    for case in cases:
        system = build_explicit_system(case)
        paths = discover_case_paths(system, top_k=10, scoring_mode="full", candidate_pool_size=12)
        selected = None
        selected_check = None
        for rank, path in enumerate(paths, start=1):
            check = check_rr_equivalence(system, path, {"success": True, "beta": case["beta_rr"]})
            if check["rr_equivalent"]:
                selected = (rank, path)
                selected_check = check
                break
        if selected is None:
            continue
        rank, path = selected
        rows.append(
            {
                "case_id": case["case_id"],
                "Nc": case["Nc"],
                "path_rank": rank,
                "T": str(path.T),
                "R": str(path.R),
                "beta_rr": case["beta_rr"],
                "beta_path": selected_check["beta_path"],
                "abs_error": selected_check["abs_error"],
                "rr_equivalent": selected_check["rr_equivalent"],
            }
        )
        rr_curve = np.array([rachford_rice_residual(beta, case["z"], case["K"]) for beta in beta_grid])
        closure_curve = path_closure_curve(system, path, beta_grid)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.plot(beta_grid, rr_curve, label="Manual RR residual", color="#3c78a8")
        ax.plot(beta_grid, closure_curve, label="Discovered closure residual", color="#c44e52")
        ax.axvline(case["beta_rr"], color="#55a868", linestyle="--", label="RR root")
        ax.set_xlabel("beta")
        ax.set_ylabel("Residual")
        ax.set_title(f"RR equivalence case {case['case_id']}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(ROOT / "results" / "figures" / f"rr_equivalence_case_{case['case_id']}.png", dpi=160)
        plt.close(fig)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "solve_results" / "rr_equivalence.csv", index=False)


if __name__ == "__main__":
    main()
