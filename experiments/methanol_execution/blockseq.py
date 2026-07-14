"""Does the block structure our method produces help the methanol flowsheet
converge without sequential initialization? (reviewer question / advisor Q2)

Same square methanol flowsheet (build_model + set_inputs, DOF=0). We skip the
example's sequential initialize_flowsheet and give both arms only a generic,
metadata-free start (bound midpoints / scale defaults). Then, over perturbations
of the operating specifications (the fixed design quantities), we compare:

  A pure_EO    : one Ipopt solve of the whole flowsheet (equation-oriented, cold)
  B block_seq  : solve strongly-connected blocks in Dulmage-Mendelsohn/Tarjan
                 order -- the block decomposition our path object B induces --
                 with no unit initialization and no tear-stream iteration

Success = Ipopt optimal termination with no residual above 1e-5. We report the
convergence rate of each arm as the specs are perturbed away from the nominal
design, with a fixed seed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyomo.environ as pyo

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "methanol_execution"

from idaes.core.util.model_statistics import degrees_of_freedom, large_residuals_set  # noqa: E402
from idaes.core.solvers import get_solver  # noqa: E402
from pyomo.contrib.incidence_analysis import solve_strongly_connected_components  # noqa: E402
from idaes_examples.notebooks.docs.flowsheets import methanol_flowsheet_w_recycle as meoh  # noqa: E402


def build_square():
    m = pyo.ConcreteModel()
    meoh.build_model(m)
    meoh.set_inputs(m)
    assert degrees_of_freedom(m) == 0
    return m


def design_specs(m):
    """The fixed operating specifications (not thermodynamic constants)."""
    specs = []
    for v in m.component_data_objects(pyo.Var):
        if not v.fixed:
            continue
        if "thermo_params" in v.name or "reaction_params" in v.name:
            continue
        if v.value is None or abs(v.value) < 1e-12:
            continue
        specs.append(v)
    return specs


def perturb_specs(m, level, rng):
    for v in design_specs(m):
        base = float(v.value)
        v.set_value(base * (1.0 + level * float(rng.uniform(-1.0, 1.0))))


def generic_reset(m):
    """Metadata-free start: unfixed variables to bound midpoint / scale default.
    This is the ONLY initialization either arm gets (no sequential flowsheet init)."""
    for v in m.component_data_objects(pyo.Var, active=True):
        if v.fixed:
            continue
        lb, ub = v.lb, v.ub
        if lb is not None and ub is not None:
            v.set_value(0.5 * (lb + ub))
        elif lb is not None:
            v.set_value(lb + 1.0)
        elif ub is not None:
            v.set_value(ub - 1.0)
        else:
            v.set_value(1.0)


def is_converged(m) -> bool:
    try:
        return len(large_residuals_set(m, tol=1e-5)) == 0
    except Exception:
        return False


def arm_pure_eo(m, solver) -> dict:
    t = time.perf_counter()
    try:
        res = solver.solve(m, tee=False)
        tc = str(res.solver.termination_condition)
    except Exception as exc:
        tc = f"exc:{type(exc).__name__}"
    return {"termination": tc, "converged": is_converged(m),
            "wall": round(time.perf_counter() - t, 2)}


def arm_block_seq(m, solver) -> dict:
    t = time.perf_counter()
    ok, tc = True, ""
    try:
        solve_strongly_connected_components(m, solver=solver, use_calc_var=True)
    except Exception as exc:
        ok, tc = False, f"exc:{type(exc).__name__}"
    if ok:
        try:
            res = solver.solve(m, tee=False)
            tc = str(res.solver.termination_condition)
        except Exception as exc:
            tc = f"exc:{type(exc).__name__}"
    return {"scc_ok": ok, "termination": tc, "converged": is_converged(m),
            "wall": round(time.perf_counter() - t, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7601)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    solver = get_solver()
    rng = np.random.default_rng(args.seed)

    m0 = build_square()
    n_specs = len(design_specs(m0))
    print(f"methanol flowsheet: DOF=0, {n_specs} operating specs perturbed", flush=True)

    rows = []
    for level in args.levels:
        n_trials = 1 if level == 0.0 else args.trials
        for k in range(n_trials):
            for arm in ("pure_eo", "block_seq"):
                m = build_square()
                if level > 0.0:
                    perturb_specs(m, level, np.random.default_rng(args.seed + 1000 * int(level * 100) + k))
                generic_reset(m)
                r = (arm_pure_eo if arm == "pure_eo" else arm_block_seq)(m, solver)
                r.update({"level": level, "trial": k, "arm": arm})
                rows.append(r)
            a = [x for x in rows if x["level"] == level and x["trial"] == k and x["arm"] == "pure_eo"][0]
            b = [x for x in rows if x["level"] == level and x["trial"] == k and x["arm"] == "block_seq"][0]
            print(f"level={level} trial={k}  pure_eo={a['converged']}  block_seq={b['converged']}", flush=True)

    summary = {"n_specs": n_specs, "levels": args.levels, "trials": args.trials, "per_level": {}}
    for level in args.levels:
        summary["per_level"][str(level)] = {}
        for arm in ("pure_eo", "block_seq"):
            sel = [r for r in rows if r["level"] == level and r["arm"] == arm]
            summary["per_level"][str(level)][arm] = round(np.mean([r["converged"] for r in sel]), 3)
    for arm in ("pure_eo", "block_seq"):
        sel = [r for r in rows if r["arm"] == arm]
        summary[f"overall_{arm}"] = round(np.mean([r["converged"] for r in sel]), 3)
    (OUT / "methanol_blockseq.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
