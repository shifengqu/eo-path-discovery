"""exp38: nested path discovery and execution (protocol pre-registered in PROGRESS).

Nested path = a tree of paths: the parent path P1 = (T1, R1, M1, B1) leaves one
large induced inner block, and the same discovery pipeline is re-run on that
block's subsystem (upstream variables frozen as parameters, which is exactly
how the joint-binary incidence treats out-of-subsystem names) to give a child
path P2. Execution is loops within loops: every evaluation of the parent
closure solves the small blocks directly and drives the child block to
convergence through P2's own outer iteration.

Part 1 (--rss, executable level): reactor-separator-recycle, 3 cases x
{semantic, neutral}. Oracle labels: parent = recycle_tear_equality, child =
phase-split tear against a normalization closure inside the separator (the
sequential-modular pattern: flowsheet tear outside, unit scheme inside).
Execution arms from the metadata-free default start and 5 reference-
neighborhood perturbations (eps=0.2): full EO / single-level path (published
monolithic-inner semantics) / nested executor. Success = solver success and
full-system residual 2-norm <= 1e-6, budget-symmetric max_nfev=600.

Part 2 (--methanol, structure level): recurse the L2 pipeline on the selected
path's largest induced block (144) of the imported methanol flowsheet block.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs, json_dumps
from experiments.exp23_reactor_separator_recycle import _case_specs, _path_labels
from src.discovery.constrained_path_optimization import optimize_paths_joint_binary
from src.models.recycle_blocks import build_reactor_separator_recycle_block, reactor_separator_recycle_reference_values
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.inner_solver import solve_inner
from src.solvers.outer_solver import solve_path

NESTED_BLOCK_THRESHOLD = 10
RESIDUAL_TOL = 1e-6
MAX_NFEV = 600


def frozen_subsystem(system, equation_names, variable_names):
    """Subsystem for nested discovery: upstream variables become frozen
    parameters (values from the metadata-free reset point), mirroring how the
    executor holds them fixed while the child block is being solved."""
    from dataclasses import replace

    from src.core.equation_system import EquationSystem

    eq_set = set(equation_names)
    var_set = set(variable_names)
    reset = {name: float(value) for name, value in system.default_initial_values().items()}
    equations = []
    for eq in system.equations:
        if eq.name not in eq_set:
            continue

        def wrapped(values, _func=eq.residual_func):
            merged = dict(reset)
            merged.update(values)
            return _func(merged)

        equations.append(replace(eq, variables=[v for v in eq.variables if v in var_set],
                                 residual_func=wrapped))
    return EquationSystem(
        variables=[v for v in system.variables if v.name in var_set],
        equations=equations,
        parameters=dict(system.parameters),
        metadata=dict(system.metadata),
    )


def block_equations(path, block) -> list[str]:
    if block.equations:
        return list(block.equations)
    members = set(block.variables)
    return [eq for eq, var in path.M.items() if var in members]


def find_nested_block(path):
    largest = max(path.B, key=lambda b: b.size)
    if largest.size < NESTED_BLOCK_THRESHOLD:
        return None
    return largest


def _bracket_root(fun, x0: float, lower: float, upper: float, max_expand: int = 12):
    """Expand a bracket around x0 inside [lower, upper]; return (a, b) or None."""
    f0 = fun(x0)
    if not np.isfinite(f0):
        return None
    if abs(f0) < 1e-14:
        return (x0, x0)
    step = max(1e-3, 0.1 * (abs(x0) if np.isfinite(x0) and abs(x0) > 0 else 1.0))
    a = b = x0
    fa = fb = f0
    for _ in range(max_expand):
        step *= 1.8
        if a > lower:
            a = max(lower + 1e-12, a - step)
            fa = fun(a)
            if np.isfinite(fa) and fa * f0 < 0:
                return (a, x0) if a < x0 else (x0, a)
        if b < upper:
            b = min(upper - 1e-12 if np.isfinite(upper) else b + step, b + step)
            fb = fun(b)
            if np.isfinite(fb) and fb * f0 < 0:
                return (x0, b)
    return None


def _scalar_root(fun, x0: float, lower: float, upper: float, xtol: float = 1e-11) -> float | None:
    from scipy.optimize import brentq, least_squares

    bracket = _bracket_root(fun, x0, lower, upper)
    if bracket is not None and bracket[0] < bracket[1]:
        try:
            return float(brentq(fun, bracket[0], bracket[1], xtol=xtol, maxiter=80))
        except Exception:
            pass
    hi = upper if np.isfinite(upper) else x0 + max(10.0, 10 * abs(x0))
    try:
        res = least_squares(lambda t: np.atleast_1d(fun(float(t[0]))), np.array([x0]),
                            bounds=(np.array([lower]), np.array([hi])), max_nfev=60)
        return float(res.x[0])
    except Exception:
        return None


def solve_nested(system, parent, child, nested_block, start_values: dict, max_nfev: int = MAX_NFEV) -> dict:
    """Two-level executor: parent outer loop; per sweep the small induced
    blocks are solved directly and the nested block through the child path's
    own scalar outer iteration."""
    counters = {"inner_solves": 0, "child_outer_iterations": 0}
    nested_vars = set(nested_block.variables)
    nested_eqs = set(block_equations(parent, nested_block))
    child_inner_eqs = [e for e in sorted(nested_eqs) if e not in set(child.R)]
    child_inner_vars = [v for v in sorted(nested_vars) if v not in set(child.T)]
    t2_name = child.T[0]
    t2_lower, t2_upper = system.variable_bounds_vector([t2_name])
    t2_lower, t2_upper = float(t2_lower[0]), float(t2_upper[0])

    def solve_child_block(state: dict) -> bool:
        last_trial: dict = {}

        def r2(t2: float) -> float:
            trial = dict(state)
            trial[t2_name] = float(t2)
            res = solve_inner(system, child, {t2_name: float(t2)}, initial_values=trial,
                              max_nfev=max_nfev // 6, equation_names=child_inner_eqs,
                              variable_names=child_inner_vars)
            counters["inner_solves"] += 1
            trial.update(res["values"])
            last_trial.clear()
            last_trial.update(trial)
            return float(system.evaluate_residual_vector(trial, equation_names=child.R)[0])

        t2_start = float(np.clip(state.get(t2_name, 0.5), t2_lower + 1e-9, min(t2_upper - 1e-9, 1e6)))
        root = _scalar_root(r2, t2_start, t2_lower, t2_upper)
        counters["child_outer_iterations"] += 1
        if root is None:
            return False
        r_final = r2(root)
        state.update(last_trial)
        return abs(r_final) <= 1e-7

    t1_name = parent.T[0]
    t1_lower, t1_upper = system.variable_bounds_vector([t1_name])
    t1_lower, t1_upper = float(t1_lower[0]), float(t1_upper[0])
    state = dict(start_values)

    def sweep(t1: float) -> float:
        state[t1_name] = float(t1)
        for _pass in range(2):  # second pass repairs any non-topological listing
            for block in parent.B:
                if set(block.variables) == nested_vars:
                    solve_child_block(state)
                    continue
                res = solve_inner(system, parent, {t1_name: float(t1)}, initial_values=state,
                                  max_nfev=max_nfev // 6,
                                  equation_names=block_equations(parent, block),
                                  variable_names=list(block.variables))
                counters["inner_solves"] += 1
                state.update(res["values"])
        return float(system.evaluate_residual_vector(state, equation_names=parent.R)[0])

    t1_start = float(np.clip(state.get(t1_name, 1.0), t1_lower + 1e-9, t1_upper - 1e-9 if np.isfinite(t1_upper) else 1e9))
    root = _scalar_root(sweep, t1_start, t1_lower, t1_upper)
    if root is not None:
        sweep(root)
    full = float(np.linalg.norm(system.evaluate_residual_vector(state)))
    return {"success": bool(full <= RESIDUAL_TOL), "final_residual_norm": full,
            "values": state, **counters}


def run_rss() -> dict:
    rng = np.random.default_rng(7601)
    discovery_rows: list[dict] = []
    solve_rows: list[dict] = []
    for variant, obfuscate in [("semantic", False), ("neutral", True)]:
        for spec in _case_specs():
            system = build_reactor_separator_recycle_block(
                feed_A=spec["feed_A"], feed_B=spec["feed_B"], conversion=spec["conversion"],
                recycle_fraction=spec["recycle_fraction"], liquid_composition=spec["liquid_composition"],
                obfuscate=obfuscate)
            case_id = spec["case_id"]
            paths = optimize_paths_joint_binary(system, top_k=12, max_outer_dim=1, max_iterations=120)
            parent = next((p for p in paths if "recycle_tear_equality" in _path_labels(system, p)), None)
            row = {"case_id": case_id, "variant": variant, "parent_found": parent is not None}
            if parent is None:
                discovery_rows.append(row)
                continue
            row["parent_rank"] = paths.index(parent) + 1
            row["parent_T"] = json_dumps(parent.T)
            row["parent_R"] = json_dumps(parent.R)
            nested_block = find_nested_block(parent)
            row["nested_block_size"] = nested_block.size if nested_block else 0
            if nested_block is None:
                discovery_rows.append(row)
                continue
            sub = frozen_subsystem(system, block_equations(parent, nested_block), nested_block.variables)
            sub_paths = optimize_paths_joint_binary(sub, top_k=8, max_outer_dim=1, max_iterations=120)
            expected_split = system.metadata["expected_phase_split_variable"]
            expected_closures = set(system.metadata["expected_phase_closures"])
            child = None
            child_rank = None
            for rank, cand in enumerate(sub_paths, start=1):
                if expected_split in cand.T and expected_closures.intersection(cand.R):
                    child, child_rank = cand, rank
                    break
            row["child_found"] = child is not None
            row["child_rank"] = child_rank
            if child is not None:
                row["child_T"] = json_dumps(child.T)
                row["child_R"] = json_dumps(child.R)
                row["child_max_inner_block"] = child.max_inner_block_size()
            discovery_rows.append(row)

            if variant != "semantic" or child is None:
                continue
            reference = reactor_separator_recycle_reference_values(system)
            starts = [("default", system.default_initial_values())]
            lower, upper = system.variable_bounds_vector(system.get_variable_names())
            for k in range(5):
                perturbed = {}
                for j, name in enumerate(system.get_variable_names()):
                    ref = float(reference[name])
                    scale = abs(ref) if abs(ref) > 1e-8 else 1.0
                    val = ref + 0.2 * scale * float(rng.uniform(-1.0, 1.0))
                    lo = lower[j] + 1e-10 if np.isfinite(lower[j]) else -np.inf
                    hi = upper[j] - 1e-10 if np.isfinite(upper[j]) else np.inf
                    perturbed[name] = float(np.clip(val, lo, hi))
                starts.append((f"perturbed_{k}", perturbed))
            for start_label, start in starts:
                full = solve_full_eo(system, dict(start), max_nfev=MAX_NFEV)
                single = solve_path(system, parent, initial_values=dict(start), max_nfev=MAX_NFEV,
                                    enable_grid_search=True)
                nested = solve_nested(system, parent, child, nested_block, dict(start))
                for arm, res in [("full_eo", full), ("single_level_path", single), ("nested_path", nested)]:
                    final = res.get("final_residual_norm", res.get("residual_norm", float("inf")))
                    values = res.get("values") or {}
                    verified = float(np.linalg.norm(system.evaluate_residual_vector(values))) if values else float("inf")
                    solve_rows.append({
                        "case_id": case_id, "start": start_label, "arm": arm,
                        "solver_success": bool(res.get("success")),
                        "residual_norm": float(final),
                        "verified_residual_norm": verified,
                        "success": bool(res.get("success")) and verified <= RESIDUAL_TOL,
                        "inner_solves": res.get("inner_solves"),
                    })
    return {"discovery": discovery_rows, "solves": solve_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["rss", "methanol"], default="rss")
    args = parser.parse_args()
    ensure_result_dirs()
    out_dir = ROOT / "results" / "nested"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.part == "rss":
        payload = run_rss()
        solves = payload["solves"]
        summary = {}
        for arm in ["full_eo", "single_level_path", "nested_path"]:
            arm_rows = [r for r in solves if r["arm"] == arm]
            summary[arm] = {
                "n": len(arm_rows),
                "success_rate": float(np.mean([r["success"] for r in arm_rows])) if arm_rows else None,
            }
        discovery = payload["discovery"]
        summary["parent_top1_rate"] = float(np.mean([r.get("parent_rank") == 1 for r in discovery if r.get("parent_found")]))
        summary["child_found_rate"] = float(np.mean([bool(r.get("child_found")) for r in discovery if r.get("nested_block_size", 0) >= NESTED_BLOCK_THRESHOLD]))
        child_ranks = [r["child_rank"] for r in discovery if r.get("child_rank")]
        summary["child_rank_max"] = max(child_ranks) if child_ranks else None
        payload["summary"] = summary
        (out_dir / "rss_nested.json").write_text(json.dumps(payload, indent=2))
        print(json.dumps(summary, indent=2))
        for row in discovery:
            print(row)
    else:
        run_methanol(out_dir)


def run_methanol(out_dir: Path) -> None:
    import csv

    from experiments.idaes_l2_common import run_l2

    topk = list(csv.DictReader(open(ROOT / "results/idaes/methanol_l2_topk.csv")))
    rows = [r for r in topk if r.get("variant", "roles_plus_probing") == "roles_plus_probing"] or topk
    selected = sorted(rows, key=lambda r: (r.get("certified") != "True", int(r["max_inner_block_size"])))[0]
    print("recursing on selected path max block:", selected["max_inner_block_size"])
    result = run_l2(
        model_key="methanol",
        parent_selection={"T": selected["T"].split(";"), "R": selected["R"].split(";")},
        out_prefix="methanol_nested",
    )
    (out_dir / "methanol_nested.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result.get(k) for k in ("block_size", "top1_T_dim", "top1_max_inner_block", "certified_count")}, indent=2))


if __name__ == "__main__":
    main()
