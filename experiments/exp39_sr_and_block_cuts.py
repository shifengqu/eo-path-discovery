"""exp39: SR/BP archetype coexistence and block-feedback cuts (single-level).

Part A (--part sr): on the three R2 MESH cases, the enumerated top-K family is
labeled for the two classical column archetypes: BP-like (temperature-profile
tear closed by a normalization profile) and SR-like (flow-profile tear closed
by a normalization/summation profile, the Burningham-Otto sum-rates shape).
Evidence target: both archetypes present in the same family for 3/3 cases.

Part B (--part cuts): block-feedback on the imported methanol block (177
equations). Rounds: solve the joint-binary MILP, compute the exact induced
block structure of the incumbent, and if the largest inner block exceeds the
threshold add a cut requiring at least one tear inside that block, then
re-solve. Records the (round, tear dim, largest block) trajectory, which is
how B participates in selection without nonlinear encoding.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs, json_dumps
from src.discovery.constrained_path_optimization import (
    optimize_paths_joint_binary,
    optimize_profile_paths_constrained,
)
from src.discovery.role_inference import infer_roles
from src.models.distillation_r2_mesh import build_r2_mesh_distillation_column, generate_r2_mesh_case

BLOCK_CUT_THRESHOLD = 60
MAX_CUT_ROUNDS = 5


def _profile_kind(names: list[str]) -> str:
    prefixes = {name.split("_")[0] for name in names}
    return "+".join(sorted(prefixes))


def _closure_kind(names: list[str]) -> str:
    families = {name.rsplit("_", 1)[0] for name in names}
    return "+".join(sorted(families))


def label_archetype(T: list[str], R: list[str]) -> str:
    t_kind = _profile_kind(T)
    all_norm = all("normalization" in name for name in R)
    if t_kind == "T" and all_norm:
        return "BP-like"
    if t_kind in ("L", "V") and all_norm:
        return "SR-like"
    if t_kind == "T" and all("energy" in name for name in R):
        return "thermal"
    return "other"


def run_sr() -> dict:
    rows: list[dict] = []
    for idx in range(3):
        case = generate_r2_mesh_case(n_stages=4 + idx % 2, n_components=3, case_id=f"r2_mesh_{idx:03d}", seed=6201 + idx)
        system = build_r2_mesh_distillation_column(case)
        paths = optimize_profile_paths_constrained(system, top_k=12, max_pairs=80)
        for rank, path in enumerate(paths, start=1):
            rows.append({
                "case_id": case["case_id"],
                "rank": rank,
                "T": json_dumps(sorted(path.T)),
                "R": json_dumps(sorted(path.R)),
                "archetype": label_archetype(sorted(path.T), sorted(path.R)),
                "max_inner_block_size": path.max_inner_block_size(),
            })
    summary: dict = {"cases": {}}
    for case_id in sorted({r["case_id"] for r in rows}):
        case_rows = [r for r in rows if r["case_id"] == case_id]
        bp = [r["rank"] for r in case_rows if r["archetype"] == "BP-like"]
        sr = [r["rank"] for r in case_rows if r["archetype"] == "SR-like"]
        summary["cases"][case_id] = {
            "family_size": len(case_rows),
            "bp_best_rank": min(bp) if bp else None,
            "sr_best_rank": min(sr) if sr else None,
            "both_present": bool(bp and sr),
        }
    values = summary["cases"].values()
    summary["cases_with_both"] = sum(1 for v in values if v["both_present"])
    summary["n_cases"] = len(summary["cases"])
    summary["bp_best_rank_max"] = max(v["bp_best_rank"] for v in values if v["bp_best_rank"])
    summary["sr_best_rank_max"] = max(v["sr_best_rank"] for v in values if v["sr_best_rank"])
    out_csv = ROOT / "results" / "paths" / "r2_bp_sr_family.csv"
    import csv as _csv
    with open(out_csv, "w", newline="") as fh:
        writer = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "results" / "solve_results" / "r2_bp_sr_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def _build_methanol():
    spec = importlib.util.spec_from_file_location("idaes_l1_inventory", ROOT / "scripts" / "idaes_l1_inventory.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_methanol()


def run_cuts(dim: int = 6, rounds: int = 8) -> dict:
    """Block feedback at a FIXED tear dimension, so the reported reduction is the
    effect of the cuts alone, not of adding tears. Round 0 solves with no cuts
    (baseline). Each later round flags the current largest inner block and adds
    a cut requiring at least one tear inside it, then re-solves at the same
    dimension. The best incumbent (smallest largest-block) is kept, as in any
    cut loop; over-constraining accumulations are simply not adopted."""
    from src.adapters.pyomo_block import block_inventory, build_equation_block, subsystem_from_names

    model = _build_methanol()
    full_system, _context = build_equation_block(model, name="idaes_methanol")
    inventory = block_inventory(model)
    largest = inventory["blocks"][0]
    subsystem = subsystem_from_names(full_system, largest["variables"], largest["constraints"],
                                     name="idaes_methanol_largest_block")
    roles = infer_roles(subsystem)
    trajectory: list[dict] = []
    cuts: list[set[str]] = []
    baseline = None
    best = None
    for round_id in range(rounds):
        candidates = optimize_paths_joint_binary(
            subsystem, top_k=1, max_outer_dim=dim, min_outer_dim=dim,
            candidate_pool_size=40, max_iterations=24, roles=roles,
            distinct_coordinates=True, time_limit=10.0,
            require_tear_in=cuts or None)
        if not candidates:
            trajectory.append({"round": round_id, "status": "no_incumbent"})
            break
        path = candidates[0]
        big = max(path.B, key=lambda b: b.size)
        size = int(big.size)
        entry = {"round": round_id, "tear_dim": len(path.T), "largest_inner_block": size,
                 "n_cuts_active": len(cuts), "T": sorted(path.T)}
        trajectory.append(entry)
        print(entry["round"], "dim", entry["tear_dim"], "cuts", entry["n_cuts_active"], "largest block", size)
        if baseline is None:
            baseline = size
        best = size if best is None else min(best, size)
        if size <= BLOCK_CUT_THRESHOLD:
            entry["status"] = "threshold_reached"
            break
        cuts.append(set(big.variables))
    payload = {
        "block_size": int(largest["size"]),
        "tear_dim": dim,
        "threshold": BLOCK_CUT_THRESHOLD,
        "largest_block_no_cuts": baseline,
        "best_largest_block_with_cuts": best,
        "reduction": (baseline - best) if (baseline is not None and best is not None) else None,
        "n_cut_rounds": max(0, len([t for t in trajectory if "largest_inner_block" in t]) - 1),
        "trajectory": trajectory,
    }
    out = ROOT / "results" / "idaes" / "methanol_block_cuts.json"
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: payload[k] for k in ("largest_block_no_cuts", "best_largest_block_with_cuts", "reduction", "n_cut_rounds")}, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["sr", "cuts"], default="sr")
    args = parser.parse_args()
    ensure_result_dirs()
    if args.part == "sr":
        run_sr()
    else:
        run_cuts()


if __name__ == "__main__":
    main()
