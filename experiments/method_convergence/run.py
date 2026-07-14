"""Does OUR physics-aware tear selection converge better than a structure-only
(minimum-border / Baharev-MILP-objective) tear selection?

Same MILP path optimizer, two cost functions:
  ours    -- scoring_mode="full": physics-role pricing + probe + certificate
  baharev -- scoring_mode="structure_only": uniform cost, structural objective

For each system we take the top-1 tear from each mode and execute it (solve_path,
local, no grid rescue) from many hard random starts across a budget sweep, over
several seeds; pure EO (solve_full_eo) is the no-tear baseline. Convergence at a
generous budget saturates at 1.0 for every tear, so the discriminating regime is
the tight iteration budget -- the realistic case for large flowsheets where each
residual/Jacobian evaluation is expensive. We report, per system and per budget,
the convergence rate of each tear and flag where our selection strictly wins.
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
from src.discovery.role_inference import infer_roles  # noqa: E402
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


def hard_start(system, rng, width):
    values = {}
    for v in system.variables:
        lo, hi = v.bounds
        scale = abs(float(v.scale)) if v.scale else 1.0
        if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
            span = float(hi) - float(lo)
            values[v.name] = float(rng.uniform(float(lo) + 1e-6 * span, float(hi) - 1e-6 * span))
        else:
            values[v.name] = float(rng.uniform(0.05 * scale, width * scale))
    return values


def top_tear(system, mode):
    paths = discover_paths(system, top_k=8, scoring_mode=mode, candidate_pool_size=14)
    return paths[0] if paths else None


def rate(system, path, starts, nfev):
    ok = sum(bool(solve_path(system, path, initial_values=s, max_nfev=nfev,
                             enable_grid_search=False)["success"]) for s in starts)
    return ok / len(starts)


def eo_rate(system, starts, nfev):
    return sum(bool(solve_full_eo(system, dict(s), max_nfev=nfev).get("success"))
               for s in starts) / len(starts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--width", type=float, default=10.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--budgets", type=int, nargs="+", default=[8, 10, 12, 14, 16, 20, 30])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    results = []
    for name, system in systems():
        roles = infer_roles(system)
        ours = top_tear(system, "full")
        bah = top_tear(system, "structure_only")
        same = bool(ours and bah and set(ours.T) == set(bah.T))
        rec = {"system": name, "ours_T": list(ours.T) if ours else None,
               "baharev_T": list(bah.T) if bah else None, "same_tear": same,
               "ours_roles": {v: {k: round(x, 2) for k, x in roles.variable_role_scores(v).items()}
                              for v in (ours.T if ours else [])},
               "baharev_roles": {v: {k: round(x, 2) for k, x in roles.variable_role_scores(v).items()}
                                 for v in (bah.T if bah else [])},
               "by_budget": {}}
        for nfev in args.budgets:
            o = b = e = 0.0
            for seed in args.seeds:
                rng = np.random.default_rng(seed)
                starts = [hard_start(system, rng, args.width) for _ in range(args.trials)]
                o += rate(system, ours, starts, nfev) / len(args.seeds)
                b += rate(system, bah, starts, nfev) / len(args.seeds)
                e += eo_rate(system, starts, nfev) / len(args.seeds)
            rec["by_budget"][str(nfev)] = {"ours": round(o, 3), "baharev": round(b, 3),
                                           "pure_eo": round(e, 3)}
        # the tight-budget advantage: max gap (ours - baharev) over the sweep
        gaps = [(v["ours"] - v["baharev"], int(k), v) for k, v in rec["by_budget"].items()]
        best = max(gaps, key=lambda g: g[0])
        rec["max_gap"] = round(best[0], 3)
        rec["max_gap_budget"] = best[1]
        rec["ours_wins"] = (not same) and best[0] > 0.05
        results.append(rec)
        tag = "WIN" if rec["ours_wins"] else ("same-tear" if same else "no-gap")
        print(f"{name:28s} [{tag}] max_gap={rec['max_gap']:+.2f} @nfev={rec['max_gap_budget']}  "
              f"ours_T={rec['ours_T']} baharev_T={rec['baharev_T']}", flush=True)

    wins = [r for r in results if r["ours_wins"]]
    summary = {"trials": args.trials, "width": args.width, "seeds": args.seeds,
               "budgets": args.budgets, "n_systems": len(results),
               "n_wins": len(wins), "wins": [r["system"] for r in wins], "results": results}
    (OUT / "method_convergence.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== {len(wins)}/{len(results)} systems where OUR physics tear beats Baharev "
          f"(max gap > 0.05, different tears) ===")
    for r in wins:
        b = str(r["max_gap_budget"])
        v = r["by_budget"][b]
        print(f"  {r['system']}: at nfev={b}, ours={v['ours']:.2f} vs baharev={v['baharev']:.2f} "
              f"(eo={v['pure_eo']:.2f})  ours tears {r['ours_T']}, baharev tears {r['baharev_T']}")


if __name__ == "__main__":
    sys.exit(main())
