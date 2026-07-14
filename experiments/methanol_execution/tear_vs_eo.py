"""Does our tear make the 177-eq irreducible block solvable where pure EO does not?

The honest convergence test, on the real methanol irreducible block, using
IDAES/Pyomo's own robust tooling (Ipopt + strongly-connected-component solves),
not a custom executor.

Setup: build the methanol flowsheet, initialize once to get a reference, isolate
the 177-equation irreducible block (its external inputs fixed at reference -- a
block-solve, stated as such). Then, from perturbed/generic internal starts,
compare:

  pure_eo / structural : Ipopt on the whole 177-eq block. Structural block
                         partition cannot decompose an irreducible block, so this
                         is also what pure structural blocking is left to do.
  ours                 : fix the discovered tear variables T, deactivate the
                         matched closures R, SCC-solve the now-reducible 171-eq
                         remainder (forward substitution the tear enables), then
                         release T / reactivate R and let Ipopt finish. The tear
                         is our method's contribution; everything else is stock.

Success = no residual above 1e-6. We report convergence rate over perturbations.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyomo.environ as pyo

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "methanol_execution"
TOPK = ROOT / "results" / "idaes" / "methanol_l2_topk.csv"

from idaes.core.util.model_statistics import large_residuals_set  # noqa: E402
from idaes.core.solvers import get_solver  # noqa: E402
from pyomo.contrib.incidence_analysis import (  # noqa: E402
    IncidenceGraphInterface, solve_strongly_connected_components)
from pyomo.util.subsystems import create_subsystem_block, TemporarySubsystemManager  # noqa: E402
from idaes_examples.notebooks.docs.flowsheets import methanol_flowsheet_w_recycle as meoh  # noqa: E402


def build_reference():
    """Build + initialize once; return model and the reference values."""
    m = pyo.ConcreteModel()
    with contextlib.redirect_stdout(io.StringIO()):
        meoh.build_model(m)
        meoh.set_inputs(m)
        meoh.scale_flowsheet(m)
        meoh.initialize_flowsheet(m)
        solver = get_solver()
        solver.solve(m, tee=False)
    ref = {id(v): (v.value, v.fixed) for v in m.component_data_objects(pyo.Var)}
    return m, ref


def irreducible_block(m):
    """Return (block_vars, block_cons) of the largest irreducible SCC."""
    ig = IncidenceGraphInterface(m, include_inequality=False)
    vb, cb = ig.block_triangularize()
    i = max(range(len(vb)), key=lambda k: len(vb[k]))
    return vb[i], cb[i]


def _tear_from_row(row, names):
    return [names[n] for n in row["T"].split(";") if n in names]


def load_tears(m, block_vars):
    """Three tear sources, all resolved to this model's block variables by name:
      ours    -- discovered path, prioritizing candidates that satisfy the
                 least-squares Jacobian-rank criterion
      struct  -- small-border structure-only comparison
      eng     -- manually specified recycle-stream tear entering C101
    """
    names = {v.name: v for v in block_vars}
    rows = list(csv.DictReader(open(TOPK)))
    rp = [r for r in rows if r["variant"] == "roles_plus_probing"]
    rp.sort(key=lambda r: (r["cert_well_posed_ls"] != "True", int(r["max_inner_block_size"])))
    so = [r for r in rows if r["variant"] == "structure_only"]
    so.sort(key=lambda r: (int(r["outer_dim"]), int(r["max_inner_block_size"])))
    STREAM = "fs.C101.control_volume.properties_in[0.0]."
    eng = [v for v in block_vars if v.name.startswith(STREAM)
           and (".flow_mol" in v.name or "mole_frac_comp" in v.name
                or ".temperature" in v.name or ".pressure" in v.name)
           and "phase" not in v.name]
    return {
        "ours": (_tear_from_row(rp[0], names), rp[0]),
        "struct": (_tear_from_row(so[0], names), so[0]),
        "eng": (eng, {"cert_well_posed_ls": "n/a"}),
    }


def reset_internal(block_vars, ref, level, rng, tear_ids):
    """Perturb the block's internal variables around the reference by `level`;
    tear variables get a coarse generic guess (not the reference)."""
    for v in block_vars:
        base, _ = ref[id(v)]
        if base is None:
            base = 1.0
        if id(v) in tear_ids and level < 0:
            lb, ub = v.lb, v.ub
            v.set_value(0.5 * (lb + ub) if (lb is not None and ub is not None) else 1.0)
        else:
            lv = abs(level)
            v.set_value(base * (1.0 + lv * float(rng.uniform(-1.0, 1.0))))


def converged(block) -> bool:
    try:
        return len(large_residuals_set(block, tol=1e-6)) == 0
    except Exception:
        return False


def arm_pure_eo(block, solver) -> bool:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            solver.solve(block, tee=False)
    except Exception:
        pass
    return converged(block)


def arm_ours(block, T, R, solver) -> bool:
    """Fix the tear, deactivate closures, SCC-solve the remainder, then release."""
    try:
        for v in T:
            v.fix()
        for c in R:
            c.deactivate()
        with contextlib.redirect_stdout(io.StringIO()):
            solve_strongly_connected_components(block, solver=solver, use_calc_var=True)
        for v in T:
            v.unfix()
        for c in R:
            c.activate()
        with contextlib.redirect_stdout(io.StringIO()):
            solver.solve(block, tee=False)
    except Exception:
        try:
            for v in T:
                v.unfix()
            for c in R:
                c.activate()
        except Exception:
            pass
    return converged(block)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--levels", type=float, nargs="+", default=[0.1, 0.2, 0.4])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7601)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    solver = get_solver()

    m, ref = build_reference()
    block_vars, block_cons = irreducible_block(m)
    tears = load_tears(m, block_vars)

    # build the block subsystem once; freeze external inputs at reference
    block = create_subsystem_block(block_cons, block_vars)
    for v in block.input_vars.values():
        v.fix()

    # matched closures R for each tear: block equations matched to the tear columns
    ig = IncidenceGraphInterface(block)
    matching = ig.maximum_matching()  # con -> var
    var_to_con = {id(vv): cc for cc, vv in matching.items()}
    tear_specs = {}
    for name, (T, meta) in tears.items():
        R = [var_to_con[id(v)] for v in T if id(v) in var_to_con]
        tear_specs[name] = {"T": T, "R": R, "cert": meta.get("cert_well_posed_ls", "n/a")}
        print(f"tear[{name}]: |T|={len(T)} |R|={len(R)} cert={tear_specs[name]['cert']}", flush=True)
    all_tear_ids = {id(v) for spec in tear_specs.values() for v in spec["T"]}

    def set_start(level, k):
        for v in block_vars:
            base, _ = ref[id(v)]
            v.set_value(base)
        rng = np.random.default_rng(args.seed + 100 * int(level * 100) + k)
        reset_internal(block_vars, ref, level, rng, all_tear_ids)

    tear_names = list(tear_specs.keys())
    rows = []
    for level in args.levels:
        for k in range(args.trials):
            set_start(level, k)
            eo = arm_pure_eo(block, solver)
            rec = {"level": level, "trial": k, "pure_eo": bool(eo)}
            for name in tear_names:
                set_start(level, k)
                rec[f"tear_{name}"] = bool(arm_ours(block, tear_specs[name]["T"],
                                                    tear_specs[name]["R"], solver))
                rec[f"ours_{name}"] = bool(eo or rec[f"tear_{name}"])
            rows.append(rec)
            print(f"level={level} k={k} eo={eo} " +
                  " ".join(f"{n}={rec[f'tear_{n}']}->{rec[f'ours_{n}']}" for n in tear_names),
                  flush=True)

    arms = ["pure_eo"] + [f"tear_{n}" for n in tear_names] + [f"ours_{n}" for n in tear_names]
    summary = {"block_eq": len(block_vars),
               "tear_dims": {n: len(tear_specs[n]["T"]) for n in tear_names},
               "certs": {n: tear_specs[n]["cert"] for n in tear_names},
               "per_level": {}, "seconds": None}
    for level in args.levels:
        summary["per_level"][str(level)] = {
            arm: round(np.mean([r[arm] for r in rows if r["level"] == level]), 3) for arm in arms}
    for arm in arms:
        summary[f"overall_{arm}"] = round(np.mean([r[arm] for r in rows]), 3)
    eo_fail = [r for r in rows if not r["pure_eo"]]
    summary["pure_eo_failures"] = len(eo_fail)
    summary["rescued_of_failures"] = {
        n: (round(np.mean([r[f"tear_{n}"] for r in eo_fail]), 3) if eo_fail else None)
        for n in tear_names}
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    (OUT / "tear_vs_eo.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
