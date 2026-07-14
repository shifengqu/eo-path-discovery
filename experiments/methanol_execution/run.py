"""T1.1: execution-level comparison on the imported methanol 177-equation block.

Answers reviewer M1 (no L3 evidence), M2 (weak baseline), and the Figure 2(c)
contradiction (why is the discovered path preferred over the engineering stream
tear, which has better structure?) in one experiment.

Arms (all under the paper's fixed execution semantics; no new solver logic):
  A  discovered  -- the selected L2 path (certified-first, then smallest inner block)
  B  engineering -- the engineering stream tear: the block-resident state variables
                    of the recycle stream entering C101, closures by matching
  C  monolithic  -- solve the 177-equation block directly (bounded least squares)
  D  idaes_init  -- (reference only) IDAES-initialized values, post-discovery marker

For A and B we additionally compute, at the deterministic reset point, the IFT
certificate (jacobian_certificate), the Schur outer sensitivity sigma_min(S),
and the grid probe (phi_inner, phi_bracket, s_probe). This is the direct answer
to Figure 2(c): the engineering tear may decompose the block better structurally
yet fail the numerical well-posedness certificate.

Reset: finite-bounded block variables to bound midpoints (the metadata-free
reset used in discovery); N perturbed reset points at a fixed seed. Boundary
variables outside the block are the block's given conditions (block-execution
test, not a full-flowsheet solve); this is stated in the paper.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapters.pyomo_block import block_inventory, build_equation_block, subsystem_from_names  # noqa: E402
from src.discovery.constrained_path_optimization import _build_path  # noqa: E402
from src.discovery.path_probing import full_jacobian, jacobian_certificate, probe_path  # noqa: E402
from src.discovery.path_sensitivity import schur_outer_sensitivity  # noqa: E402
from src.discovery.role_inference import infer_roles  # noqa: E402
from src.solvers.full_eo_solver import solve_full_eo  # noqa: E402
from src.solvers.outer_solver import solve_path  # noqa: E402

OUT = ROOT / "results" / "methanol_execution"
TOPK = ROOT / "results" / "idaes" / "methanol_l2_topk.csv"
TOL = 1e-6
STREAM_PREFIX = "fs.C101.control_volume.properties_in[0.0]."


def build_methanol():
    spec = importlib.util.spec_from_file_location("idaes_l1_inventory", ROOT / "scripts" / "idaes_l1_inventory.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_methanol()


def build_subsystem():
    model = build_methanol()
    full_system, _ = build_equation_block(model, name="idaes_methanol")
    inventory = block_inventory(model)
    largest = inventory["blocks"][0]
    sub = subsystem_from_names(full_system, largest["variables"], largest["constraints"],
                               name="idaes_methanol_largest_block")
    return sub, inventory


def matched_closures(system, tear_names: list[str]) -> list[str]:
    """Equations matched to the tear columns under a perfect matching of the
    block incidence (the M semantics of the path object)."""
    variables = system.get_variable_names()
    equations = system.get_equation_names()
    v_index = {n: i for i, n in enumerate(variables)}
    e_index = {n: i for i, n in enumerate(equations)}
    rows, cols = [], []
    for eq in system.equations:
        i = e_index[eq.name]
        for vn in eq.variables:
            j = v_index.get(vn)
            if j is not None:
                rows.append(i)
                cols.append(j)
    incidence = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(equations), len(variables)))
    # match variables (columns) to equations (rows)
    col_match = maximum_bipartite_matching(incidence.tocsc(), perm_type="column")
    closures = []
    for name in tear_names:
        eq_row = col_match[v_index[name]]
        if eq_row < 0:
            raise RuntimeError(f"no matched equation for tear variable {name}")
        closures.append(equations[eq_row])
    return closures


def discovered_path(system, roles):
    rows = [r for r in csv.DictReader(open(TOPK)) if r["variant"] == "roles_plus_probing"]
    # selection rule (matches exp37 / the figure): certified first, then smallest block
    rows.sort(key=lambda r: (r["cert_well_posed_ls"] != "True", int(r["max_inner_block_size"])))
    chosen = rows[0]
    T = chosen["T"].split(";")
    R = chosen["R"].split(";")
    path = _build_path(system, T, R, roles=roles)
    return path, chosen


def engineering_path(system, roles):
    T = [n for n in system.get_variable_names() if n.startswith(STREAM_PREFIX)
         and (".flow_mol" in n or "mole_frac_comp" in n or ".temperature" in n or ".pressure" in n)
         and "phase" not in n]
    R = matched_closures(system, T)
    path = _build_path(system, T, R, roles=roles)
    return path, T


def certify_and_probe(system, path, jacobian, n_grid: int, max_nfev: int) -> dict:
    cert = jacobian_certificate(system, path, jacobian)
    sens = schur_outer_sensitivity(system, path)
    probe = probe_path(system, path, n_grid=n_grid, max_nfev=max_nfev)
    return {
        "tear_dim": len(path.T),
        "max_inner_block": path.max_inner_block_size(),
        "cert_well_conditioned": cert.get("cert_well_conditioned"),
        "cert_well_posed_ls": cert.get("cert_well_posed_ls"),
        "cert_inner_rank": cert.get("cert_inner_rank"),
        "cert_inner_size": cert.get("cert_inner_size"),
        "cert_schur_rank": cert.get("cert_schur_rank"),
        "schur_min_singular_value": sens.get("min_singular_value"),
        "gy_min_singular_value": sens.get("gy_min_singular_value"),
        "probe_score": probe.get("probe_score"),
        "probed": probe.get("probed", False),
        "phi_inner": probe.get("probe_inner_success_fraction"),
        "phi_bracket": probe.get("probe_axis_bracket_fraction", probe.get("probe_outer_sign_change")),
    }


def perturbed_values(system, base: dict, level: float, rng) -> dict:
    out = {}
    for name in system.get_variable_names():
        var = system.variable(name)
        lo, hi = var.bounds
        scale = abs(float(var.scale)) if var.scale else 1.0
        v = float(base[name])
        step = (abs(v) if abs(v) > 1e-8 else scale) * level * float(rng.uniform(-1.0, 1.0))
        v2 = v + step
        if lo is not None and np.isfinite(lo):
            v2 = max(v2, float(lo) + 1e-9)
        if hi is not None and np.isfinite(hi):
            v2 = min(v2, float(hi) - 1e-9)
        out[name] = v2
    return out


def execute_arm(system, kind, path, start_values, max_nfev, grid_search=False) -> dict:
    t0 = time.perf_counter()
    if kind == "monolithic":
        res = solve_full_eo(system, dict(start_values), max_nfev=max_nfev)
        values = res.get("values") or {}
        final = float(res.get("final_residual_norm", res.get("residual_norm", np.inf)))
        inner = None
        outer = res.get("iterations", res.get("nfev"))
    else:
        # grid_search rescue is off by default: the probe already shows phi_inner=0
        # from the bound-midpoint reset, so the rescue is guaranteed-futile compute
        res = solve_path(system, path, initial_values=dict(start_values), max_nfev=max_nfev,
                         enable_grid_search=grid_search)
        values = res.get("values") or {}
        final = float(res.get("final_residual_norm", np.inf))
        inner = res.get("inner_solves")
        outer = res.get("outer_iterations")
    verified = (float(np.linalg.norm(system.evaluate_residual_vector(values)))
                if values else float("inf"))
    return {
        "solver_success": bool(res.get("success")),
        "final_residual_norm": final,
        "verified_residual_norm": verified,
        "success": bool(res.get("success")) and verified <= TOL,
        "inner_solves": inner,
        "outer_iterations": outer,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--perturbations", type=int, default=3)
    ap.add_argument("--level", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7601)
    ap.add_argument("--max-nfev", type=int, default=150)
    ap.add_argument("--probe-grid", type=int, default=9)
    ap.add_argument("--grid-search", action="store_true", help="enable grid-search rescue (slow)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    sub, inventory = build_subsystem()
    roles = infer_roles(sub)
    jacobian = full_jacobian(sub)
    block_rank = int(np.linalg.matrix_rank(jacobian))

    path_A, chosen = discovered_path(sub, roles)
    path_B, eng_T = engineering_path(sub, roles)
    if path_A is None or path_B is None:
        raise RuntimeError(f"path build failed: A={path_A is not None} B={path_B is not None}")
    probe_budget = 25 * (len(sub.variables) + 1)

    cert = {
        "discovered": certify_and_probe(sub, path_A, jacobian, args.probe_grid, probe_budget),
        "engineering": certify_and_probe(sub, path_B, jacobian, args.probe_grid, probe_budget),
    }
    cert["discovered"]["T"] = list(path_A.T)
    cert["engineering"]["T"] = list(path_B.T)
    print("=== certificate + probe (Fig 2c ammunition) ===")
    print(json.dumps(cert, indent=2, default=str), flush=True)

    midpoint = sub.default_initial_values()
    rng = np.random.default_rng(args.seed)
    resets = [("midpoint", midpoint)] + [
        (f"perturbed_{k}", perturbed_values(sub, midpoint, args.level, rng))
        for k in range(args.perturbations)
    ]

    arms = {"discovered": ("path", path_A), "engineering": ("path", path_B),
            "monolithic": ("monolithic", None)}
    exec_rows = []
    for reset_name, start in resets:
        for arm, (kind, path) in arms.items():
            r = execute_arm(sub, kind, path, start, args.max_nfev, grid_search=args.grid_search)
            r.update({"reset": reset_name, "arm": arm})
            exec_rows.append(r)
        print(f"reset={reset_name} " + " ".join(
            f"{a}={[x for x in exec_rows if x['reset']==reset_name and x['arm']==a][0]['success']}"
            for a in arms), flush=True)

    summary = {"status": "ok", "block_size": len(sub.variables),
               "block_numerical_rank": block_rank,
               "block_rank_deficiency": len(sub.equations) - block_rank,
               "reset": "bound_midpoint + perturbations",
               "n_perturbations": args.perturbations, "level": args.level,
               "seed": args.seed, "max_nfev": args.max_nfev, "tol": TOL,
               "seconds": round(time.perf_counter() - t_start, 1),
               "certificate_probe": cert, "execution": {}}
    for arm in arms:
        sel = [r for r in exec_rows if r["arm"] == arm]
        wins = [r for r in sel if r["success"]]
        summary["execution"][arm] = {
            "success_rate": round(len(wins) / len(sel), 4),
            "n_success": len(wins), "n_total": len(sel),
            "median_verified_residual": round(float(np.median([r["verified_residual_norm"] for r in sel])), 6),
            "mean_wall_seconds": round(float(np.mean([r["wall_seconds"] for r in sel])), 3),
        }
    (OUT / "methanol_execution.json").write_text(json.dumps(summary, indent=2, default=str))
    with open(OUT / "methanol_execution_trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(exec_rows[0].keys()))
        w.writeheader()
        w.writerows(exec_rows)
    print("=== execution summary ===")
    print(json.dumps(summary["execution"], indent=2))


if __name__ == "__main__":
    main()
