"""exp35: U3 rank predictive power (mission section 8).

For each controlled block family, take the joint-binary top-K with distinct
coordination sets, record the structural MILP rank and the probe score, then
execute every candidate from deterministic perturbed starts. The question U3
answers: do the surrogate rank and the probe score predict execution outcome?

Artifacts:
  results/logs/u3_rank_predictive_power.csv   (one row per candidate path)
  results/logs/u3_rank_predictive_power.json  (correlations + summary)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core import EquationSystem  # noqa: E402
from src.discovery.constrained_path_optimization import optimize_paths_joint_binary  # noqa: E402
from src.discovery.path_probing import probe_rerank_paths  # noqa: E402
from src.discovery.role_inference import infer_roles  # noqa: E402
from src.models.bubble_dew import build_bubble_point_block, build_dew_point_block  # noqa: E402
from src.models.flash_constant_k import build_constant_k_flash  # noqa: E402
from src.models.heat_integrated_blocks import build_heat_integrated_two_block  # noqa: E402
from src.models.level1_executable_blocks import level1_executable_block_builders  # noqa: E402
from src.models.nonisothermal_flash import build_nonisothermal_flash  # noqa: E402
from src.models.recycle_blocks import build_mixer_splitter_recycle_block, build_reactor_separator_recycle_block  # noqa: E402
from src.solvers.outer_solver import solve_path  # noqa: E402

OUT_DIR = ROOT / "results" / "logs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7501)
    parser.add_argument("--max-nfev", type=int, default=300)
    return parser.parse_args()


def _systems() -> list[tuple[str, EquationSystem]]:
    builders = level1_executable_block_builders()
    return [
        ("flash_constant_k", build_constant_k_flash(z=[0.35, 0.35, 0.3], K=[2.3, 1.05, 0.45])),
        ("nonisothermal_flash_b5", build_nonisothermal_flash(
            z=[0.4, 0.35, 0.25], k_ref=[2.4, 1.1, 0.5], k_slopes=[0.015, 0.012, 0.009],
            cp_liquid=[90.0, 110.0, 130.0], cp_vapor=[60.0, 75.0, 90.0],
            latent_heat=[3.0e4, 3.4e4, 3.8e4], feed_enthalpy=1.2e4, reference_temperature=350.0)),
        ("bubble_point_b6", build_bubble_point_block(
            x=[0.5, 0.3, 0.2], k_ref=[2.4, 1.1, 0.5], k_slopes=[0.014, 0.011, 0.008],
            reference_temperature=350.0)),
        ("dew_point_b6", build_dew_point_block(
            y=[0.45, 0.35, 0.2], k_ref=[2.4, 1.1, 0.5], k_slopes=[0.014, 0.011, 0.008],
            reference_temperature=350.0)),
        ("heat_exchanger_l1", builders["heat_exchanger"](obfuscate=False)),
        ("cstr_l1", builders["cstr"](obfuscate=False)),
        ("mixer_splitter_recycle_c1", build_mixer_splitter_recycle_block()),
        ("heat_integrated_two_block_c2", build_heat_integrated_two_block()),
        ("reactor_separator_recycle", build_reactor_separator_recycle_block(
            feed_A=100.0, feed_B=130.0, conversion=0.45, recycle_fraction=0.50,
            liquid_composition=(0.45, 0.45, 0.10))),
    ]


def _random_start(system: EquationSystem, rng: np.random.Generator) -> dict[str, float]:
    values: dict[str, float] = {}
    for variable in system.variables:
        lo, hi = variable.bounds
        if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
            span = float(hi) - float(lo)
            values[variable.name] = float(rng.uniform(float(lo) + 1e-6 * span, float(hi) - 1e-6 * span))
        else:
            scale = abs(float(variable.scale)) if variable.scale else 1.0
            values[variable.name] = float(rng.uniform(0.2 * scale, 1.8 * scale))
    return values


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []

    for family, system in _systems():
        roles = infer_roles(system)
        paths = optimize_paths_joint_binary(
            system,
            top_k=args.top_k,
            max_outer_dim=1,
            max_iterations=args.top_k * 6,
            roles=roles,
            distinct_coordinates=True,
        )
        paths_by_milp = list(paths)
        probe_rerank_paths(system, paths)
        starts = [_random_start(system, rng) for _ in range(args.trials)]
        for milp_rank, path in enumerate(paths_by_milp, start=1):
            # primary U3 outcome: local path execution without the grid-search
            # rescue -- this is the well-posedness property probing claims to
            # predict; the rescued run is kept as a secondary column
            local_successes = 0
            rescued_successes = 0
            inner_solves: list[float] = []
            for start in starts:
                local = solve_path(system, path, initial_values=start, max_nfev=args.max_nfev, enable_grid_search=False)
                if local["success"]:
                    local_successes += 1
                    count = local.get("inner_solves")
                    if count is not None and np.isfinite(count):
                        inner_solves.append(float(count))
                    rescued_successes += 1
                else:
                    rescued = solve_path(system, path, initial_values=start, max_nfev=args.max_nfev, enable_grid_search=True)
                    if rescued["success"]:
                        rescued_successes += 1
            rows.append(
                {
                    "family": family,
                    "T": ";".join(path.T),
                    "R": ";".join(path.R),
                    "milp_rank": milp_rank,
                    "probe_rank": path.diagnostics.get("probe_rank"),
                    "probe_score": path.diagnostics.get("probe_score"),
                    "probe_inner_success_fraction": path.diagnostics.get("probe_inner_success_fraction"),
                    "probe_outer_sign_change": path.diagnostics.get("probe_outer_sign_change"),
                    "execution_success_rate": local_successes / float(args.trials),
                    "rescued_success_rate": rescued_successes / float(args.trials),
                    "execution_mean_inner_solves": float(np.mean(inner_solves)) if inner_solves else None,
                    "n_trials": args.trials,
                }
            )

    # IDAES stratum: candidate paths on the imported methanol block, with probe
    # metrics and reset-start execution outcomes from the L2/L3 runner artifact.
    idaes_topk = ROOT / "results" / "idaes" / "methanol_l2_topk.csv"
    if idaes_topk.exists():
        with open(idaes_topk) as fh:
            for row in csv.DictReader(fh):
                if row.get("variant") != "roles_plus_probing" or row.get("exec_attempted") not in {"True", "true", "1"}:
                    continue
                rows.append(
                    {
                        "family": "idaes_methanol_block",
                        "T": row.get("T", "")[:120],
                        "R": row.get("R", "")[:120],
                        "milp_rank": int(row.get("probe_original_rank") or 0),
                        "probe_rank": int(row.get("probe_rank") or 0),
                        "probe_score": float(row.get("probe_score") or 0.0),
                        "probe_inner_success_fraction": float(row.get("probe_inner_success_fraction") or 0.0),
                        "probe_outer_sign_change": row.get("probe_outer_sign_change") in {"True", "true", "1"},
                        "execution_success_rate": 1.0 if row.get("exec_local_success") in {"True", "true", "1"} else 0.0,
                        "rescued_success_rate": 1.0 if row.get("exec_rescued_success") in {"True", "true", "1"} else 0.0,
                        "execution_mean_inner_solves": float(row["exec_inner_solves"]) if row.get("exec_inner_solves") else None,
                        "n_trials": 1,
                    }
                )

    with open(OUT_DIR / "u3_rank_predictive_power.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    probe_scores = np.array([row["probe_score"] for row in rows], dtype=float)
    milp_ranks = np.array([row["milp_rank"] for row in rows], dtype=float)
    success = np.array([row["execution_success_rate"] for row in rows], dtype=float)

    rho_probe, p_probe = spearmanr(probe_scores, success)
    rho_milp, p_milp = spearmanr(milp_ranks, success)
    certified = np.array([
        bool(row["probe_outer_sign_change"]) and float(row["probe_inner_success_fraction"] or 0.0) >= 0.6
        for row in rows
    ])
    summary = {
        "n_paths": len(rows),
        "n_families": len({row["family"] for row in rows}),
        "trials_per_path": args.trials,
        "spearman_probe_score_vs_success": round(float(rho_probe), 4),
        "spearman_probe_score_vs_success_p": float(p_probe),
        "spearman_milp_rank_vs_success": round(float(rho_milp), 4),
        "spearman_milp_rank_vs_success_p": float(p_milp),
        "mean_success_probe_certified": round(float(success[certified].mean()), 4) if certified.any() else None,
        "mean_success_probe_uncertified": round(float(success[~certified].mean()), 4) if (~certified).any() else None,
        "n_certified": int(certified.sum()),
    }
    with open(OUT_DIR / "u3_rank_predictive_power.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
