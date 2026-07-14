"""T1.1 v2: convergence comparison on the methanol 177-eq block, done right.

Fixes two flaws of v1: (a) the boundary is now frozen at the flowsheet's
reference solution, so the block problem provably has a solution and the test
measures convergence, not feasibility of a garbage problem; (b) every arm gets
the same adequate evaluation budget (no arm is budget-starved below one
Jacobian).

Arms (equal total budget of scaled-residual evaluations):
  monolithic      bounded least squares on all 177 equations (exact Jacobian,
                  row-equilibrated), as in exp37
  disc_path       discovered path executed alone: BLT-sequential inner solves +
                  Schur-Newton outer (S = R_T - R_y G_y^+ G_T is the exact
                  reduced-system Jacobian, eq. (3) of the paper)
  disc_warm       discovered path run with half the budget, its final state
                  handed to the monolithic solve for the other half
                  (path-as-warm-start, the paper's warm-start semantics)
  eng_warm        the engineering stream tear treated identically to disc_warm

Starts: an interior midpoint start plus a perturbation ladder around the
reference (eps in {0.05, 0.1, 0.2, 0.4}) with fixed seeds. Success =
row-equilibrated max-abs residual <= 1e-6 (exp37 criterion).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp37_idaes_methanol_robustness import (  # noqa: E402
    BlockOracle,
    _col_to_row_matching,
    blt_blocks,
    matched_closures,
    perturbed_start,
    solve_full,
)

OUT = ROOT / "results" / "methanol_execution"
TOPK = ROOT / "results" / "idaes" / "methanol_l2_topk.csv"
STREAM_PREFIX = "fs.C101.control_volume.properties_in[0.0]."


def solve_path_state(oracle: BlockOracle, x0: np.ndarray, tear_pos: np.ndarray,
                     closure_pos: np.ndarray, budget: int, tol: float,
                     max_outer: int = 30) -> dict:
    """exp37's Schur-Newton executor, returning the final state for warm starts.

    BLT-sequential inner sweeps; the outer Newton matrix is the certificate
    Schur complement S (the reduced system's exact Jacobian). Same execution
    semantics as the paper: bounded least squares inner, Newton/backtracking
    outer on the border residuals.
    """
    oracle.n_evals = 0
    n = oracle.block_size
    tear_pos = np.asarray(sorted(tear_pos))
    closure_pos = np.asarray(sorted(closure_pos))
    inner_cols = np.array([i for i in range(n) if i not in set(tear_pos.tolist())])
    inner_rows = np.array([i for i in range(n) if i not in set(closure_pos.tolist())])
    sparsity = oracle.incidence[np.ix_(inner_rows, inner_cols)].astype(float)
    blocks = blt_blocks(sparsity)
    match = _col_to_row_matching(csr_matrix(sparsity))

    x = x0.copy()

    def sweep(t_values: np.ndarray) -> bool:
        x[tear_pos] = t_values
        for block in blocks:
            if oracle.n_evals >= budget:
                return False
            cols = inner_cols[block]
            rows = inner_rows[match[block]]

            def fun(xb, cols=cols, rows=rows):
                x[cols] = xb
                return oracle.scaled_residual(x)[rows]

            def jac(xb, cols=cols, rows=rows):
                x[cols] = xb
                return oracle.scaled_jacobian(x)[np.ix_(rows, cols)]

            res = least_squares(fun, x[cols], jac=jac,
                                bounds=(oracle.lower[cols], oracle.upper[cols]),
                                max_nfev=60, xtol=1e-12, ftol=1e-12, gtol=1e-12)
            x[cols] = res.x
        return True

    t = x0[tear_pos].astype(float).copy()
    for _ in range(max_outer):
        if not sweep(t) or oracle.n_evals >= budget:
            break
        r = oracle.scaled_residual(x)[closure_pos]
        norm = float(np.max(np.abs(r)))
        if norm <= tol and oracle.scaled_norm(oracle.residual(x)) <= tol:
            return {"success": True, "scaled_residual": oracle.scaled_norm(oracle.residual(x)),
                    "n_evals": oracle.n_evals, "x": x}
        jac_full = oracle.scaled_jacobian(x)
        G_Y = jac_full[np.ix_(inner_rows, inner_cols)]
        G_T = jac_full[np.ix_(inner_rows, tear_pos)]
        R_Y = jac_full[np.ix_(closure_pos, inner_cols)]
        R_T = jac_full[np.ix_(closure_pos, tear_pos)]
        X_sol, *_ = np.linalg.lstsq(G_Y, G_T, rcond=None)
        S = R_T - R_Y @ X_sol
        try:
            step = np.linalg.lstsq(S, -r, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        alpha = 1.0
        for _bt in range(6):
            t_new = np.clip(t + alpha * step, oracle.lower[tear_pos] + 1e-12,
                            np.where(np.isfinite(oracle.upper[tear_pos]),
                                     oracle.upper[tear_pos] - 1e-12, t + alpha * step))
            x_save = x.copy()
            if not sweep(t_new):
                x[:] = x_save
                alpha *= 0.5
                continue
            r_new = oracle.scaled_residual(x)[closure_pos]
            if np.max(np.abs(r_new)) < norm or alpha <= 0.06:
                t = t_new
                break
            x[:] = x_save
            alpha *= 0.5
        else:
            hi = np.where(np.isfinite(oracle.upper[tear_pos]),
                          oracle.upper[tear_pos] - 1e-12, np.inf)
            t = np.clip(t + 0.05 * step, oracle.lower[tear_pos] + 1e-12, hi)
    final = oracle.scaled_norm(oracle.residual(x))
    return {"success": bool(final <= tol), "scaled_residual": final,
            "n_evals": oracle.n_evals, "x": x}


def solve_full_state(oracle: BlockOracle, x0: np.ndarray, budget: int, tol: float) -> dict:
    oracle.n_evals = 0
    result = least_squares(
        oracle.scaled_residual, x0, jac=lambda v: oracle.scaled_jacobian(v),
        bounds=(oracle.lower, oracle.upper), max_nfev=budget,
        xtol=1e-12, ftol=1e-12, gtol=1e-12)
    norm = oracle.scaled_norm(oracle.residual(result.x))
    return {"success": bool(norm <= tol), "scaled_residual": norm,
            "n_evals": oracle.n_evals, "x": result.x}


def warm_arm(oracle, x0, T, R, budget, tol) -> dict:
    """Path with half the budget, then monolithic polish from its state."""
    stage1 = solve_path_state(oracle, x0.copy(), T, R, budget // 2, tol)
    e1 = stage1["n_evals"]
    if stage1["success"]:
        return {**stage1, "n_evals": e1, "polished": False}
    x1 = np.clip(stage1["x"], oracle.lower, oracle.upper)
    stage2 = solve_full_state(oracle, x1, budget - e1, tol)
    return {"success": stage2["success"], "scaled_residual": stage2["scaled_residual"],
            "n_evals": e1 + stage2["n_evals"], "polished": True, "x": stage2["x"]}


def midpoint_interior(oracle: BlockOracle) -> np.ndarray:
    """Finite-bounded coordinates to bound midpoints; unbounded stay at the
    given block conditions (reference), stated in the log."""
    x = oracle.reference_block.copy()
    finite = np.isfinite(oracle.lower) & np.isfinite(oracle.upper)
    x[finite] = 0.5 * (oracle.lower[finite] + oracle.upper[finite])
    return x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", type=int, default=20000)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--levels", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7601)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    oracle = BlockOracle()
    name_to_col = {n: i for i, n in enumerate(oracle.variable_names)}
    name_to_row = {n: i for i, n in enumerate(oracle.constraint_names)}

    topk = [r for r in csv.DictReader(open(TOPK)) if r["variant"] == "roles_plus_probing"]
    topk.sort(key=lambda r: (r["cert_well_posed_ls"] != "True", int(r["max_inner_block_size"])))
    chosen = topk[0]
    disc_T = np.asarray(sorted(name_to_col[n] for n in chosen["T"].split(";")))
    disc_R = np.asarray(sorted(name_to_row[n] for n in chosen["R"].split(";")))

    eng_names = [n for n in oracle.variable_names if n.startswith(STREAM_PREFIX)
                 and (".flow_mol" in n or "mole_frac_comp" in n or ".temperature" in n
                      or ".pressure" in n) and "phase" not in n]
    eng_T = np.asarray(sorted(name_to_col[n] for n in eng_names))
    eng_R = np.asarray(sorted(matched_closures(oracle, eng_T).tolist()))

    # pure-structural / minimum-border-width tear (Baharev objective proxy):
    # the structure-only control, smallest border width then smallest block
    so = [r for r in csv.DictReader(open(TOPK)) if r["variant"] == "structure_only"]
    so.sort(key=lambda r: (int(r["outer_dim"]), int(r["max_inner_block_size"])))
    struct = so[0]
    struct_T = np.asarray(sorted(name_to_col[n] for n in struct["T"].split(";")))
    struct_R = np.asarray(sorted(name_to_row[n] for n in struct["R"].split(";")))

    print(f"block={oracle.block_size} disc_dim={len(disc_T)} eng_dim={len(eng_T)} "
          f"budget={args.budget} reference={oracle.reference_status}", flush=True)

    rng = np.random.default_rng(args.seed)
    starts: list[tuple[str, np.ndarray]] = [("midpoint_interior", midpoint_interior(oracle))]
    for level in args.levels:
        for k in range(args.trials):
            starts.append((f"eps{level}_t{k}", perturbed_start(oracle, level, rng)))

    rows = []
    for label, x0 in starts:
        outcomes = {
            "pure_eo": solve_full(oracle, x0.copy(), args.budget, args.tol),
            "our_path": solve_path_state(oracle, x0.copy(), disc_T, disc_R, args.budget, args.tol),
            "our_warm": warm_arm(oracle, x0, disc_T, disc_R, args.budget, args.tol),
            "struct_warm": warm_arm(oracle, x0, struct_T, struct_R, args.budget, args.tol),
            "eng_warm": warm_arm(oracle, x0, eng_T, eng_R, args.budget, args.tol),
        }
        for arm, o in outcomes.items():
            rows.append({"start": label, "arm": arm, "success": bool(o["success"]),
                         "scaled_residual": float(o["scaled_residual"]),
                         "n_evals": int(o["n_evals"])})
        print(f"{label}: " + " ".join(f"{a}={'Y' if o['success'] else 'n'}({o['n_evals']})"
                                      for a, o in outcomes.items()), flush=True)

    with open(OUT / "methanol_execution_v2_trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary: dict = {"status": "ok", "protocol": "v2_boundary_at_reference",
                     "block_size": oracle.block_size, "budget": args.budget,
                     "tol": args.tol, "trials_per_level": args.trials,
                     "levels": args.levels, "seed": args.seed,
                     "reference_status": oracle.reference_status,
                     "struct_dim": int(len(struct_T)),
                     "discovered": {"dim": int(len(disc_T)),
                                    "max_inner_block": chosen["max_inner_block_size"],
                                    "cert": chosen["cert_well_posed_ls"]},
                     "engineering": {"dim": int(len(eng_T))},
                     "seconds": None, "per_arm": {}, "per_level": {}}
    arms = ["pure_eo", "our_path", "our_warm", "struct_warm", "eng_warm"]
    for arm in arms:
        sel = [r for r in rows if r["arm"] == arm]
        wins = [r for r in sel if r["success"]]
        summary["per_arm"][arm] = {
            "success_rate": round(len(wins) / len(sel), 4), "n": len(sel),
            "mean_evals_success": round(float(np.mean([r["n_evals"] for r in wins])), 1) if wins else None}
    for level in args.levels:
        summary["per_level"][str(level)] = {
            arm: round(np.mean([r["success"] for r in rows
                                if r["arm"] == arm and r["start"].startswith(f"eps{level}_")]), 4)
            for arm in arms}
    summary["per_level"]["midpoint_interior"] = {
        arm: next(float(r["success"]) for r in rows
                  if r["arm"] == arm and r["start"] == "midpoint_interior")
        for arm in arms}
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    (OUT / "methanol_execution_v2.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["per_arm"], indent=2))
    print(json.dumps(summary["per_level"], indent=2))


if __name__ == "__main__":
    main()
