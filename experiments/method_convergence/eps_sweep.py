"""Unified perturbation protocol: convergence rate versus start perturbation.

For each controlled block, the reference solution is computed once (default
start, generous budget). Trial starts perturb every variable around the
reference, x = x*(1 + eps*U(-1,1)) with a scale-based absolute jitter for
near-zero values, clipped into bounds. Three strategies solve from the SAME
starts under the SAME fixed tight iteration budget:

  pure_eo   bounded least squares on the whole block (no tear)
  struct    top-1 tear of the structure-only (minimum-border) objective
  ours      top-1 tear of the physics-role objective

The main-paper protocol fixes the residual-evaluation budget before comparison.
Success = solver success at tolerance; rates are computed over N fixed paired
starts per level.

Output: results/method_convergence/eps_sweep.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.discovery.path_discovery import discover_paths  # noqa: E402
from src.solvers.outer_solver import solve_path  # noqa: E402
from src.solvers.full_eo_solver import solve_full_eo  # noqa: E402
from src.models.bubble_dew import build_bubble_point_block, build_dew_point_block  # noqa: E402
from src.models.nonisothermal_flash import build_nonisothermal_flash  # noqa: E402
from src.models.recycle_blocks import (  # noqa: E402
    build_mixer_splitter_recycle_block, build_reactor_separator_recycle_block)
from src.models.heat_integrated_blocks import build_heat_integrated_two_block  # noqa: E402

OUT = ROOT / "results" / "method_convergence"


def systems():
    return [
        ("reactor_separator_recycle", build_reactor_separator_recycle_block(
            feed_A=100.0, feed_B=130.0, conversion=0.45, recycle_fraction=0.50,
            liquid_composition=(0.45, 0.45, 0.10))),
        ("reactor_separator_recycle_1", build_reactor_separator_recycle_block(
            feed_A=120.0, feed_B=150.0, conversion=0.38, recycle_fraction=0.45,
            liquid_composition=(0.50, 0.40, 0.10))),
        ("reactor_separator_recycle_2", build_reactor_separator_recycle_block(
            feed_A=90.0, feed_B=140.0, conversion=0.52, recycle_fraction=0.55,
            liquid_composition=(0.40, 0.48, 0.12))),
        ("reactor_separator_recycle_heldout", build_reactor_separator_recycle_block(
            feed_A=115.0, feed_B=145.0, conversion=0.41, recycle_fraction=0.47,
            liquid_composition=(0.48, 0.40, 0.12), obfuscate=True)),
        ("mixer_splitter_recycle", build_mixer_splitter_recycle_block()),
        ("heat_integrated_high_dt_0", build_heat_integrated_two_block(
            source_temperature=455.0, sink_temperature=375.0, ua=850.0)),
        ("heat_integrated_high_dt_1", build_heat_integrated_two_block(
            source_temperature=470.0, sink_temperature=390.0, ua=1100.0)),
        ("bubble_point_b6", build_bubble_point_block(
            x=[0.5, 0.3, 0.2], k_ref=[2.4, 1.1, 0.5], k_slopes=[0.014, 0.011, 0.008],
            reference_temperature=350.0)),
        ("dew_point_b6", build_dew_point_block(
            y=[0.45, 0.35, 0.2], k_ref=[2.4, 1.1, 0.5], k_slopes=[0.014, 0.011, 0.008],
            reference_temperature=350.0)),
        ("nonisothermal_flash_b5", build_nonisothermal_flash(
            z=[0.4, 0.35, 0.25], k_ref=[2.4, 1.1, 0.5], k_slopes=[0.015, 0.012, 0.009],
            cp_liquid=[90.0, 110.0, 130.0], cp_vapor=[60.0, 75.0, 90.0],
            latent_heat=[3.0e4, 3.4e4, 3.8e4], feed_enthalpy=1.2e4, reference_temperature=350.0)),
    ]


def reference_solution(system):
    res = solve_full_eo(system, None, max_nfev=400)
    if not res.get("success"):
        raise RuntimeError(f"reference solve failed for {system}")
    return res["final_values"]


def perturbed(system, ref, eps, rng):
    values = {}
    for v in system.variables:
        base = float(ref[v.name])
        scale = abs(float(v.scale)) if v.scale else 1.0
        mag = abs(base) if abs(base) > 1e-8 else scale
        x = base + mag * eps * float(rng.uniform(-1.0, 1.0))
        lo, hi = v.bounds
        if lo is not None and np.isfinite(lo):
            x = max(x, float(lo) + 1e-9)
        if hi is not None and np.isfinite(hi):
            x = min(x, float(hi) - 1e-9)
        values[v.name] = x
    return values


def top_tear(system, mode):
    paths = discover_paths(system, top_k=8, scoring_mode=mode, candidate_pool_size=14)
    return paths[0] if paths else None


def claims_summary(results, args):
    """Flat, dot-free keys for the machine-checked claims ledger."""
    out = {"n_blocks": len(results)}
    wins = ties = losses = 0
    ours_tot = struct_tot = eo_tot = 0.0
    n = 0
    for r in results:
        per = r["by_budget"][str(r["display_budget"])]
        for row in per.values():
            n += 1
            ours_tot += row["ours"]; struct_tot += row["struct"]; eo_tot += row["pure_eo"]
            if row["ours"] > row["struct"] + 1e-9:
                wins += 1
            elif row["ours"] < row["struct"] - 1e-9:
                losses += 1
            else:
                ties += 1
    out.update({"conditions": n, "wins": wins, "ties": ties, "losses": losses,
                "match_or_exceed": wins + ties, "total_starts": n * args.trials,
                "aggregate_ours_pct": round(ours_tot / n * 100, 1),
                "aggregate_struct_pct": round(struct_tot / n * 100, 1),
                "aggregate_eo_pct": round(eo_tot / n * 100, 1)})
    for r in results:
        key = r["system"].replace(".", "_")
        d = r["by_budget"][str(r["display_budget"])]
        for arm in ("pure_eo", "struct", "ours"):
            rates = [row[arm] for row in d.values()]
            out[f"{key}_{arm}_min"] = min(rates)
        out[f"{key}_display_budget"] = r["display_budget"]
        eps40 = d.get("0.4")
        eps60 = d.get("0.6")
        eps80 = d.get("0.8")
        if eps40:
            for arm in ("pure_eo", "struct", "ours"):
                out[f"{key}_{arm}_eps40"] = eps40[arm]
        if eps60:
            for arm in ("pure_eo", "struct", "ours"):
                out[f"{key}_{arm}_eps60"] = eps60[arm]
        if eps80:
            for arm in ("pure_eo", "struct", "ours"):
                out[f"{key}_{arm}_eps80"] = eps80[arm]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--levels", type=float, nargs="+",
                    default=[0.05, 0.1, 0.2, 0.4, 0.6, 0.8])
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--budgets", type=int, nargs="+", default=[8])
    ap.add_argument("--seed", type=int, default=7601)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    results = []
    for name, system in systems():
        ref = reference_solution(system)
        ours = top_tear(system, "full")
        bah = top_tear(system, "structure_only")
        same = bool(ours and bah and set(ours.T) == set(bah.T))
        rec = {"system": name, "ours_T": list(ours.T), "ours_R": list(ours.R),
               "struct_T": list(bah.T), "struct_R": list(bah.R),
               "same_tear": same, "by_budget": {}}
        for nfev in args.budgets:
            per_level = {}
            for eps in args.levels:
                ok = {"pure_eo": 0, "struct": 0, "ours": 0}
                for k in range(args.trials):
                    rng = np.random.default_rng(args.seed + 7919 * int(eps * 100) + k)
                    start = perturbed(system, ref, eps, rng)
                    ok["pure_eo"] += bool(solve_full_eo(system, dict(start),
                                                        max_nfev=nfev).get("success"))
                    ok["struct"] += bool(solve_path(system, bah, initial_values=dict(start),
                                                    max_nfev=nfev, enable_grid_search=False)["success"])
                    ok["ours"] += bool(solve_path(system, ours, initial_values=dict(start),
                                                  max_nfev=nfev, enable_grid_search=False)["success"])
                per_level[f"{eps:g}"] = {a: round(v / args.trials, 3) for a, v in ok.items()}
            rec["by_budget"][str(nfev)] = per_level
        # The first declared budget is the pre-specified paper budget. Any
        # additional budgets are diagnostic only and cannot change the display.
        rec["display_budget"] = int(args.budgets[0])
        results.append(rec)
        d = rec["by_budget"][str(rec["display_budget"])]
        print(f"{name:28s} same_tear={same} display_nfev={rec['display_budget']}")
        for eps, row in d.items():
            print(f"   eps={eps:>4s}: eo={row['pure_eo']:.2f} struct={row['struct']:.2f} ours={row['ours']:.2f}")

    out = {"levels": args.levels, "trials": args.trials, "budgets": args.budgets,
           "seed": args.seed,
           "display_rule": "first declared budget, fixed before method comparison",
           "results": results,
           "by_system": {r["system"]: r for r in results},
           "claims": claims_summary(results, args)}
    (OUT / "eps_sweep.json").write_text(json.dumps(out, indent=2))
    print("\nwrote results/method_convergence/eps_sweep.json")


if __name__ == "__main__":
    sys.exit(main())
