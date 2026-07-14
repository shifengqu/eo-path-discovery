"""exp37: perturbation robustness on the methanol block, path vs full EO.

Evaluation protocol: both arms use the same
solver quality (bounded least squares with exact PyNumero Jacobians), the same
paired perturbed starts around the example's own converged reference, the same
residual-evaluation budget, and the same scaled convergence criterion. Arm A
solves the 177-variable block simultaneously; arm B iterates the frozen L2
top-1 discovered path (one tear variable, one closure residual) with the inner
system solved on the remaining variables.

Artifacts:
  results/idaes/methanol_robustness.csv
  results/idaes/methanol_robustness.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, brentq

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapters.pyomo_block import block_inventory, build_equation_block  # noqa: E402

OUT = ROOT / "results" / "idaes"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=float, nargs="+", default=[0.05, 0.10, 0.20, 0.40])
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7601)
    parser.add_argument("--budget", type=int, default=400, help="residual evaluations per solve")
    parser.add_argument("--tol", type=float, default=1e-6)
    return parser.parse_args()


class BlockOracle:
    """Residual/Jacobian oracle for the largest irreducible block with the
    remaining variables frozen at the reference solution."""

    def __init__(self):
        import pyomo.environ as pyo
        from idaes_examples.notebooks.docs.flowsheets import methanol_flowsheet_w_recycle as meoh

        model = pyo.ConcreteModel()
        meoh.build_model(model)
        meoh.set_inputs(model)
        meoh.scale_flowsheet(model)
        meoh.initialize_flowsheet(model)
        solver = meoh.get_solver()
        result = solver.solve(model, tee=False)
        self.reference_status = str(result.solver.termination_condition)

        system, context = build_equation_block(model, name="idaes_methanol", reset_to_midpoint=False)
        inventory = block_inventory(model)
        largest = inventory["blocks"][0]
        self.block_size = largest["size"]
        self.variable_names = list(largest["variables"])
        self.constraint_names = list(largest["constraints"])
        self.context = context
        self.system = system

        self.row_index = np.array([context.constraint_index[name] for name in self.constraint_names])
        self.col_index = np.array([context.variable_index[name] for name in self.variable_names])
        self.reference_full = np.asarray(context.nlp.get_primals(), dtype=float).copy()
        self.reference_block = self.reference_full[self.col_index].copy()

        lows, highs = [], []
        for name in self.variable_names:
            variable = system.variable(name)
            lo, hi = variable.bounds
            lows.append(-np.inf if lo is None else float(lo))
            highs.append(np.inf if hi is None else float(hi))
        self.lower = np.asarray(lows)
        self.upper = np.asarray(highs)
        self.scales = np.asarray([abs(float(system.variable(n).scale) or 1.0) for n in self.variable_names])
        self.n_evals = 0

        # structural incidence (igraph adjacency), NOT numeric jacobian nonzeros:
        # structurally present couplings can be numerically zero at the reference
        name_to_col_local = {n: i for i, n in enumerate(self.variable_names)}
        self.incidence = np.zeros((self.block_size, self.block_size), dtype=bool)
        for i, cname in enumerate(self.constraint_names):
            for vname in system.equation(cname).variables:
                j = name_to_col_local.get(vname)
                if j is not None:
                    self.incidence[i, j] = True

        self.reference_residual = self.residual(self.reference_block)
        jacobian = self.jacobian(self.reference_block)
        row_scale = np.maximum(np.max(np.abs(jacobian), axis=1), 1e-12)
        self.row_scale = row_scale
        self.n_evals = 0

    def _full_vector(self, x: np.ndarray) -> np.ndarray:
        vec = self.reference_full.copy()
        vec[self.col_index] = x
        return vec

    def residual(self, x: np.ndarray) -> np.ndarray:
        self.n_evals += 1
        nlp = self.context.nlp
        nlp.set_primals(self._full_vector(x))
        try:
            all_res = np.asarray(nlp.evaluate_constraints(), dtype=float)
        except Exception:
            return np.full(len(self.row_index), 1e6)
        res = all_res[self.row_index]
        return np.nan_to_num(res, nan=1e6, posinf=1e6, neginf=-1e6)

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        nlp = self.context.nlp
        nlp.set_primals(self._full_vector(x))
        try:
            jac = nlp.evaluate_jacobian().tocsr()
        except Exception:
            # AMPL domain error at an out-of-domain trial point: reuse the last
            # valid Jacobian; the residual wall (1e6) pushes iterates back inside
            if getattr(self, "_last_good_jac", None) is not None:
                return self._last_good_jac
            return np.zeros((len(self.row_index), len(self.col_index)))
        sub = jac[self.row_index, :][:, self.col_index].toarray()
        sub = np.nan_to_num(sub, nan=0.0, posinf=0.0, neginf=0.0)
        self._last_good_jac = sub
        return sub

    def scaled_norm(self, res: np.ndarray) -> float:
        return float(np.max(np.abs(res / self.row_scale)))

    # both arms solve the row-equilibrated system so the optimization objective
    # coincides with the convergence criterion (raw rows span ten orders)
    def scaled_residual(self, x: np.ndarray) -> np.ndarray:
        return self.residual(x) / self.row_scale

    def scaled_jacobian(self, x: np.ndarray) -> np.ndarray:
        return self.jacobian(x) / self.row_scale[:, None]


def perturbed_start(oracle: BlockOracle, level: float, rng: np.random.Generator) -> np.ndarray:
    u = rng.uniform(-1.0, 1.0, size=oracle.block_size)
    base = oracle.reference_block
    step = np.where(np.abs(base) > 1e-8, np.abs(base) * level, oracle.scales * level)
    x0 = base + step * u
    span = np.where(np.isfinite(oracle.upper - oracle.lower), oracle.upper - oracle.lower, 1.0)
    return np.clip(x0, oracle.lower + 1e-9 * span, oracle.upper - 1e-9 * span)


def solve_full(oracle: BlockOracle, x0: np.ndarray, budget: int, tol: float) -> dict:
    oracle.n_evals = 0
    result = least_squares(
        oracle.scaled_residual, x0, jac=lambda x: oracle.scaled_jacobian(x),
        bounds=(oracle.lower, oracle.upper), max_nfev=budget, xtol=1e-12, ftol=1e-12, gtol=1e-12,
    )
    norm = oracle.scaled_norm(oracle.residual(result.x))
    return {"success": bool(norm <= tol), "scaled_residual": norm, "n_evals": oracle.n_evals}


def solve_path(oracle: BlockOracle, x0: np.ndarray, tear_pos: int, closure_pos: int, budget: int, tol: float) -> dict:
    oracle.n_evals = 0
    inner_cols = np.array([i for i in range(oracle.block_size) if i != tear_pos])
    inner_rows = np.array([i for i in range(len(oracle.constraint_names)) if i != closure_pos])
    state = {"inner": x0[inner_cols].copy()}

    def inner_solve(t: float) -> np.ndarray | None:
        if oracle.n_evals >= budget:
            return None
        def fun(xi):
            x = np.empty(oracle.block_size)
            x[inner_cols] = xi
            x[tear_pos] = t
            return oracle.scaled_residual(x)[inner_rows]
        def jac(xi):
            x = np.empty(oracle.block_size)
            x[inner_cols] = xi
            x[tear_pos] = t
            return oracle.scaled_jacobian(x)[np.ix_(inner_rows, inner_cols)]
        res = least_squares(fun, state["inner"], jac=jac,
                            bounds=(oracle.lower[inner_cols], oracle.upper[inner_cols]),
                            max_nfev=max(5, budget - oracle.n_evals), xtol=1e-12, ftol=1e-12, gtol=1e-12)
        inner_norm = float(np.max(np.abs(fun(res.x))))
        if inner_norm > 1e2 * tol:
            return None
        state["inner"] = res.x
        return res.x

    def closure(t: float) -> float:
        xi = inner_solve(t)
        if xi is None:
            return np.nan
        x = np.empty(oracle.block_size)
        x[inner_cols] = xi
        x[tear_pos] = t
        return float(oracle.scaled_residual(x)[closure_pos])

    t0 = float(x0[tear_pos])
    lo = oracle.lower[tear_pos] if np.isfinite(oracle.lower[tear_pos]) else t0 - 10 * max(1.0, abs(t0))
    hi = oracle.upper[tear_pos] if np.isfinite(oracle.upper[tear_pos]) else t0 + 10 * max(1.0, abs(t0))
    r0 = closure(t0)
    t_star = None
    if np.isfinite(r0) and abs(r0) <= tol:
        t_star = t0
    else:
        # expanding bracket around the perturbed tear value, then brentq
        bracket = None
        for width in (0.02, 0.05, 0.1, 0.2, 0.4):
            if oracle.n_evals >= budget:
                break
            a = max(lo + 1e-12, t0 * (1 - width) if t0 != 0 else -width)
            b = min(hi - 1e-12, t0 * (1 + width) if t0 != 0 else width)
            ra, rb = closure(a), closure(b)
            if np.isfinite(ra) and np.isfinite(rb) and ra * rb < 0:
                bracket = (a, b)
                break
        if bracket is not None and oracle.n_evals < budget:
            try:
                t_star = brentq(closure, bracket[0], bracket[1], xtol=1e-12, maxiter=60)
            except Exception:
                t_star = None
    if t_star is None:
        return {"success": False, "scaled_residual": float("inf"), "n_evals": oracle.n_evals}
    xi = inner_solve(float(t_star))
    if xi is None:
        return {"success": False, "scaled_residual": float("inf"), "n_evals": oracle.n_evals}
    x = np.empty(oracle.block_size)
    x[inner_cols] = xi
    x[tear_pos] = t_star
    norm = oracle.scaled_norm(oracle.residual(x))
    return {"success": bool(norm <= tol), "scaled_residual": norm, "n_evals": oracle.n_evals}


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    oracle = BlockOracle()

    l2 = json.loads((OUT / "methanol_l2_summary.json").read_text())
    tear_name = l2["top1_T"]
    closure_name = l2["top1_R"]
    tear_pos = oracle.variable_names.index(tear_name)
    closure_pos = oracle.constraint_names.index(closure_name)

    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    for level in args.levels:
        for trial in range(args.trials):
            x0 = perturbed_start(oracle, level, rng)
            full = solve_full(oracle, x0, args.budget, args.tol)
            path = solve_path(oracle, x0.copy(), tear_pos, closure_pos, args.budget, args.tol)
            for arm, outcome in (("full_eo", full), ("discovered_path", path)):
                rows.append({
                    "level": level, "trial": trial, "arm": arm,
                    "success": outcome["success"],
                    "scaled_residual": outcome["scaled_residual"],
                    "n_evals": outcome["n_evals"],
                })
            print(f"level={level} trial={trial} full={full['success']}({full['n_evals']}) "
                  f"path={path['success']}({path['n_evals']})", flush=True)

    with open(OUT / "methanol_robustness.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict = {
        "status": "ok",
        "reference_status": oracle.reference_status,
        "block_size": oracle.block_size,
        "tear": tear_name,
        "closure": closure_name,
        "budget": args.budget,
        "tol": args.tol,
        "trials_per_level": args.trials,
        "seconds": round(time.perf_counter() - t_start, 1),
        "per_level": {},
    }
    for level in args.levels:
        stats = {}
        for arm in ("full_eo", "discovered_path"):
            sel = [r for r in rows if r["level"] == level and r["arm"] == arm]
            wins = [r for r in sel if r["success"]]
            stats[arm] = {
                "success_rate": round(len(wins) / len(sel), 4),
                "mean_evals_success": round(float(np.mean([r["n_evals"] for r in wins])), 1) if wins else None,
            }
        summary["per_level"][str(level)] = stats
    overall = {}
    for arm in ("full_eo", "discovered_path"):
        sel = [r for r in rows if r["arm"] == arm]
        overall[arm] = round(sum(r["success"] for r in sel) / len(sel), 4)
    summary["overall_success"] = overall
    (OUT / "methanol_robustness.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))




# ---------------- v2: BLT-sequential execution and three-arm protocol ----------------

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching, connected_components


def _col_to_row_matching(sparsity_csr) -> np.ndarray:
    """Perfect matching as col -> row, orientation-validated at runtime.

    scipy's maximum_bipartite_matching orientation is easy to misread; instead
    of trusting perm_type semantics, compute both and keep the one that maps
    every column j to a row m[j] with a structural nonzero at (m[j], j)."""
    import scipy.sparse as sps
    n = sparsity_csr.shape[0]
    dense = sparsity_csr.toarray() != 0
    for perm in ("row", "column"):
        m = np.asarray(maximum_bipartite_matching(sparsity_csr, perm_type=perm))
        if len(m) == n and np.all(m >= 0) and all(dense[m[j], j] for j in range(n)):
            return m
        mt = np.asarray(maximum_bipartite_matching(sps.csr_matrix(sparsity_csr.T), perm_type=perm))
        if len(mt) == n and np.all(mt >= 0) and all(dense[mt[j], j] for j in range(n)):
            return mt
    raise ValueError("no orientation of the bipartite matching is structurally valid")


def blt_blocks(sparsity: np.ndarray) -> list[np.ndarray]:
    """Column blocks of a square sparsity pattern in solvable (topological) order.

    Perfect matching assigns each row to a column; directed dependencies among
    columns give SCCs; the condensation is ordered so every block only depends
    on previously solved blocks.
    """
    n = sparsity.shape[0]
    sp = csr_matrix(sparsity)
    try:
        row_of_col = _col_to_row_matching(sp)
    except ValueError:
        return [np.arange(n)]
    # directed graph on columns: edge j -> k if column j appears in the row matched to column k
    rows_idx, cols_idx = sparsity.nonzero()
    col_of_row = np.empty(n, dtype=int)
    col_of_row[row_of_col] = np.arange(n)
    targets = col_of_row[rows_idx]
    mask = cols_idx != targets
    graph = csr_matrix((np.ones(mask.sum()), (cols_idx[mask], targets[mask])), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=True, connection="strong")
    # topological order of the condensation (Kahn on component DAG)
    comp_edges = set()
    src, dst = graph.nonzero()
    for a, b in zip(labels[src], labels[dst]):
        if a != b:
            comp_edges.add((a, b))
    indegree = np.zeros(n_comp, dtype=int)
    for _, b in comp_edges:
        indegree[b] += 1
    from collections import deque
    queue = deque([c for c in range(n_comp) if indegree[c] == 0])
    order = []
    adjacency: dict[int, list[int]] = {}
    for a, b in comp_edges:
        adjacency.setdefault(a, []).append(b)
    while queue:
        c = queue.popleft()
        order.append(c)
        for b in adjacency.get(c, []):
            indegree[b] -= 1
            if indegree[b] == 0:
                queue.append(b)
    blocks = [np.where(labels == c)[0] for c in order]
    return blocks


def solve_path_blt(oracle: BlockOracle, x0: np.ndarray, tear_pos: np.ndarray, closure_pos: np.ndarray,
                   budget: int, tol: float) -> dict:
    """d-dimensional tear with BLT-sequential inner execution (v2 semantics)."""
    oracle.n_evals = 0
    n = oracle.block_size
    tear_pos = np.asarray(sorted(tear_pos))
    closure_pos = np.asarray(sorted(closure_pos))
    inner_cols = np.array([i for i in range(n) if i not in set(tear_pos.tolist())])
    inner_rows = np.array([i for i in range(n) if i not in set(closure_pos.tolist())])

    sparsity = oracle.incidence[np.ix_(inner_rows, inner_cols)].astype(float)
    # rows of the inner system matched to inner columns define per-block equations
    blocks = blt_blocks(sparsity)
    match = _col_to_row_matching(csr_matrix(sparsity))
    state = {"x": x0.copy()}

    def sweep(t_values: np.ndarray) -> float | None:
        x = state["x"].copy()
        x[tear_pos] = t_values
        for block in blocks:
            if oracle.n_evals >= budget:
                return None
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
        state["x"] = x
        closure_norm = float(np.max(np.abs(oracle.scaled_residual(x)[closure_pos])))
        return closure_norm

    def closure_vec(t_values: np.ndarray) -> np.ndarray:
        result = sweep(t_values)
        if result is None:
            return np.full(len(closure_pos), 1e6)
        return oracle.scaled_residual(state["x"])[closure_pos]

    t0 = x0[tear_pos].copy()
    try:
        res = least_squares(closure_vec, t0, bounds=(oracle.lower[tear_pos], oracle.upper[tear_pos]),
                            diff_step=1e-6, max_nfev=40,
                            xtol=1e-12, ftol=1e-12, gtol=1e-12)
        sweep(res.x)
    except Exception:
        pass
    norm = oracle.scaled_norm(oracle.residual(state["x"]))
    return {"success": bool(norm <= tol), "scaled_residual": norm, "n_evals": oracle.n_evals}


def matched_closures(oracle: BlockOracle, tear_pos: np.ndarray) -> np.ndarray:
    """Closure rows for a tear set: rows matched to the tear columns under a
    perfect matching of the block sparsity (the M semantics of the path object)."""
    match_col_to_row = _col_to_row_matching(csr_matrix(oracle.incidence.astype(float)))
    return match_col_to_row[np.asarray(tear_pos)]


def main_v2() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    oracle = BlockOracle()
    budget = max(args.budget, 20000)

    name_to_col = {n: i for i, n in enumerate(oracle.variable_names)}
    name_to_row = {n: i for i, n in enumerate(oracle.constraint_names)}

    # discovered arm: frozen L2 top-K, rule = certified first, then smallest inner block
    import csv as _csv
    topk = [r for r in _csv.DictReader(open(OUT / "methanol_l2_topk.csv")) if r["variant"] == "roles_plus_probing"]
    def _key(r):
        return (r["cert_well_posed_ls"] != "True", int(r["max_inner_block_size"]))
    discovered = sorted(topk, key=_key)[0]
    disc_T = [name_to_col[n] for n in discovered["T"].split(";")]
    disc_R = [name_to_row[n] for n in discovered["R"].split(";")]

    # oracle arm: engineering stream tear (all block-resident state variables of
    # the recycle stream entering C101), closures from the matching (M semantics)
    stream_prefix = "fs.C101.control_volume.properties_in[0.0]."
    oracle_T_names = [n for n in oracle.variable_names if n.startswith(stream_prefix)
                      and (".flow_mol" in n or "mole_frac_comp" in n or ".temperature" in n or ".pressure" in n)
                      and "phase" not in n]
    oracle_T = [name_to_col[n] for n in oracle_T_names]
    oracle_R = matched_closures(oracle, np.asarray(oracle_T)).tolist()

    arms = {
        "full_eo": None,
        "discovered_path": (np.asarray(disc_T), np.asarray(disc_R)),
        "oracle_stream_tear": (np.asarray(oracle_T), np.asarray(oracle_R)),
    }
    meta = {
        "discovered_dim": len(disc_T),
        "discovered_cert": discovered["cert_well_posed_ls"],
        "discovered_max_inner_block": discovered["max_inner_block_size"],
        "oracle_tear_dim": len(oracle_T),
        "oracle_tear_names": oracle_T_names,
    }
    print("ARMS:", json.dumps(meta, indent=1), flush=True)

    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    for level in args.levels:
        for trial in range(args.trials):
            x0 = perturbed_start(oracle, level, rng)
            outcomes = {}
            outcomes["full_eo"] = solve_full(oracle, x0, budget, args.tol)
            for arm, (T, R) in ((a, tr) for a, tr in arms.items() if tr is not None):
                outcomes[arm] = solve_path_blt(oracle, x0.copy(), T, R, budget, args.tol)
            for arm, outcome in outcomes.items():
                rows.append({"level": level, "trial": trial, "arm": arm,
                             "success": outcome["success"],
                             "scaled_residual": outcome["scaled_residual"],
                             "n_evals": outcome["n_evals"]})
            print(f"level={level} trial={trial} " + " ".join(
                f"{a}={o['success']}({o['n_evals']})" for a, o in outcomes.items()), flush=True)

    with open(OUT / "methanol_robustness_v2.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary: dict = {
        "status": "ok", "protocol": "v2_blt_sequential",
        "reference_status": oracle.reference_status,
        "block_size": oracle.block_size, "budget": budget, "tol": args.tol,
        "trials_per_level": args.trials, "seconds": round(time.perf_counter() - t_start, 1),
        **meta, "per_level": {}, "overall_success": {},
    }
    arm_names = list(arms.keys())
    for level in args.levels:
        summary["per_level"][str(level)] = {}
        for arm in arm_names:
            sel = [r for r in rows if r["level"] == level and r["arm"] == arm]
            wins = [r for r in sel if r["success"]]
            summary["per_level"][str(level)][arm] = {
                "success_rate": round(len(wins) / len(sel), 4),
                "mean_evals_success": round(float(np.mean([r["n_evals"] for r in wins])), 1) if wins else None,
            }
    for arm in arm_names:
        sel = [r for r in rows if r["arm"] == arm]
        summary["overall_success"][arm] = round(sum(r["success"] for r in sel) / len(sel), 4)
    (OUT / "methanol_robustness_v2.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if "--v2" in sys.argv:
        sys.argv.remove("--v2")
        main_v2()
    else:
        main()


def solve_path_schur(oracle: BlockOracle, x0: np.ndarray, tear_pos: np.ndarray, closure_pos: np.ndarray,
                     budget: int, tol: float, max_outer: int = 30) -> dict:
    """v3: BLT-sequential inner sweeps + exact Schur-complement outer Newton.

    The outer derivative dr/dT = R_T - R_Y G_Y^+ G_T is exactly the certificate
    quantity of eq. (3); using it as the Newton matrix replaces finite
    differences over the tear variables (one sweep per FD column) with a single
    Jacobian evaluation per outer iteration.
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
    best_norm = np.inf
    for _ in range(max_outer):
        if not sweep(t) or oracle.n_evals >= budget:
            break
        r = oracle.scaled_residual(x)[closure_pos]
        norm = float(np.max(np.abs(r)))
        best_norm = min(best_norm, oracle.scaled_norm(oracle.residual(x)))
        if norm <= tol and oracle.scaled_norm(oracle.residual(x)) <= tol:
            return {"success": True, "scaled_residual": oracle.scaled_norm(oracle.residual(x)),
                    "n_evals": oracle.n_evals}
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
        # damped update with bound clipping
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
            t = np.clip(t + 0.05 * step, oracle.lower[tear_pos] + 1e-12, None)
    final = oracle.scaled_norm(oracle.residual(x))
    return {"success": bool(final <= tol), "scaled_residual": min(final, best_norm), "n_evals": oracle.n_evals}
