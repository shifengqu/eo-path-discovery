"""Shared IDAES block-discovery and candidate-execution runner.

For the largest irreducible block of an unmodified IDAES model, the runner
performs functional-role inference, role-pruned tear-set discovery over a
dimension scan, Jacobian-based screening, short nonlinear probing, and a
structure-only comparison. It can then execute the re-ranked candidates from
bound-midpoint initial values.

The model is imported without semantic categories or unit metadata. Mixed-
integer solves accept a HiGHS incumbent at the time limit; exact matching
feasibility and numerical probing are checked afterward.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from src.adapters.pyomo_block import block_inventory, build_equation_block, subsystem_from_names
from src.discovery.constrained_path_optimization import optimize_paths_joint_binary
from src.discovery.path_probing import full_jacobian, jacobian_certificate, probe_rerank_paths
from src.discovery.role_inference import RoleInferenceResult, infer_roles
from src.solvers.outer_solver import solve_path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "idaes"


def _path_row(roles: RoleInferenceResult, path, variant: str, rank: int) -> dict:
    diagnostics = path.diagnostics
    first_T = path.T[0] if path.T else ""
    return {
        "variant": variant,
        "rank": rank,
        "outer_dim": len(path.T),
        "T": ";".join(path.T),
        "R": ";".join(path.R),
        "T_roles_first": ";".join(sorted(roles.variable_roles.get(first_T, set()))),
        "binary_selection_objective": path.scores.get("binary_selection_objective"),
        "max_inner_block_size": diagnostics.get("max_inner_block_size"),
        "path_class": diagnostics.get("path_class"),
        "probe_rank": diagnostics.get("probe_rank"),
        "probe_original_rank": diagnostics.get("probe_original_rank"),
        "probe_score": diagnostics.get("probe_score"),
        "probe_inner_success_fraction": diagnostics.get("probe_inner_success_fraction"),
        "probe_outer_sign_change": diagnostics.get("probe_outer_sign_change"),
        "probe_axis_bracket_fraction": diagnostics.get("probe_axis_bracket_fraction"),
        "cert_well_conditioned": diagnostics.get("cert_well_conditioned"),
        "cert_well_posed_ls": diagnostics.get("cert_well_posed_ls"),
        "cert_inner_rank": diagnostics.get("cert_inner_rank"),
        "cert_schur_rank": diagnostics.get("cert_schur_rank"),
        "exec_attempted": diagnostics.get("exec_attempted", False),
        "exec_local_success": diagnostics.get("exec_local_success"),
        "exec_rescued_success": diagnostics.get("exec_rescued_success"),
        "exec_inner_solves": diagnostics.get("exec_inner_solves"),
        "exec_final_residual_norm": diagnostics.get("exec_final_residual_norm"),
    }


def run_l2(
    model_builder: Callable,
    *,
    model_name: str,
    out_stem: str,
    dims: list[int],
    per_dim_k: int = 3,
    per_dim_iterations: int = 24,
    pool: int = 40,
    probe_grid: int = 5,
    probe_nfev: int = 0,
    execute_top: int = 3,
    execute_nfev: int = 0,
    milp_time_limit: float = 10.0,
) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"status": "failed", "model": model_name, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    t0 = time.perf_counter()
    model = model_builder()
    summary["seconds_build_model"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    full_system, _context = build_equation_block(model, name=model_name)
    inventory = block_inventory(model)
    largest = inventory["blocks"][0]
    subsystem = subsystem_from_names(
        full_system, largest["variables"], largest["constraints"], name=f"{model_name}_largest_block"
    )
    summary["seconds_adapter"] = round(time.perf_counter() - t0, 2)
    summary["block_size"] = largest["size"]
    summary["n_blocks"] = inventory["n_blocks"]
    summary["square"] = len(subsystem.variables) == len(subsystem.equations)
    residuals = subsystem.evaluate_residual_vector(subsystem.default_initial_values())
    summary["reset_residual_finite_fraction"] = float(np.mean(np.isfinite(residuals)))

    t0 = time.perf_counter()
    roles = infer_roles(subsystem)
    summary["seconds_role_inference"] = round(time.perf_counter() - t0, 2)
    summary["n_variables_with_roles"] = len(roles.variable_roles)
    summary["n_equations_with_roles"] = len(roles.equation_roles)

    n_block = len(subsystem.variables)
    probe_budget = probe_nfev or 25 * (n_block + 1)
    execute_budget = execute_nfev or 40 * (n_block + 1)
    summary["probe_nfev"] = probe_budget
    summary["execute_nfev"] = execute_budget
    summary["tear_dims_scanned"] = list(dims)

    t0 = time.perf_counter()
    role_paths = []
    per_dim: dict[str, dict] = {}
    for dim in dims:
        dim_paths = optimize_paths_joint_binary(
            subsystem,
            top_k=per_dim_k,
            max_outer_dim=dim,
            min_outer_dim=dim,
            candidate_pool_size=pool,
            max_iterations=per_dim_iterations,
            roles=roles,
            distinct_coordinates=True,
            time_limit=milp_time_limit,
        )
        per_dim[str(dim)] = {
            "n_paths": len(dim_paths),
            "matching_infeasible_selections": max(
                (int(p.diagnostics.get("binary_infeasible_selection_count_before", 0)) for p in dim_paths),
                default=None,
            ),
        }
        role_paths.extend(dim_paths)
    summary["per_dim"] = per_dim
    summary["seconds_discovery"] = round(time.perf_counter() - t0, 2)
    summary["n_role_paths"] = len(role_paths)

    t0 = time.perf_counter()
    role_paths = probe_rerank_paths(subsystem, role_paths, n_grid=probe_grid, max_nfev=probe_budget)
    jacobian = full_jacobian(subsystem)
    summary["block_numerical_rank"] = int(np.linalg.matrix_rank(jacobian))
    summary["block_rank_deficiency"] = int(len(subsystem.equations)) - summary["block_numerical_rank"]
    for path in role_paths:
        path.diagnostics.update(jacobian_certificate(subsystem, path, jacobian))
    summary["seconds_probing"] = round(time.perf_counter() - t0, 2)

    # L3 attempt: execute the probe-ranked leaders from reset midpoint values
    t0 = time.perf_counter()
    executed = 0
    for path in role_paths[: max(0, execute_top)]:
        path.diagnostics["exec_attempted"] = True
        local = solve_path(subsystem, path, initial_values=None, max_nfev=execute_budget, enable_grid_search=False)
        path.diagnostics["exec_local_success"] = bool(local["success"])
        result = local
        if not local["success"]:
            rescued = solve_path(subsystem, path, initial_values=None, max_nfev=execute_budget, enable_grid_search=True)
            path.diagnostics["exec_rescued_success"] = bool(rescued["success"])
            if rescued["success"]:
                result = rescued
        else:
            path.diagnostics["exec_rescued_success"] = True
        path.diagnostics["exec_inner_solves"] = result.get("inner_solves")
        path.diagnostics["exec_final_residual_norm"] = result.get("final_residual_norm")
        executed += 1
    summary["seconds_execution"] = round(time.perf_counter() - t0, 2)
    summary["n_executed"] = executed

    t0 = time.perf_counter()
    structure_paths = []
    for dim in dims:
        structure_paths.extend(
            optimize_paths_joint_binary(
                subsystem,
                top_k=per_dim_k,
                max_outer_dim=dim,
                min_outer_dim=dim,
                candidate_pool_size=pool,
                max_iterations=per_dim_iterations,
                roles=RoleInferenceResult(),
                physics_aware=False,
                distinct_coordinates=True,
                time_limit=milp_time_limit,
            )
        )
    summary["seconds_structure_only"] = round(time.perf_counter() - t0, 2)
    summary["n_structure_paths"] = len(structure_paths)

    rows = [_path_row(roles, path, "roles_plus_probing", rank) for rank, path in enumerate(role_paths, start=1)]
    rows += [_path_row(roles, path, "structure_only", rank) for rank, path in enumerate(structure_paths, start=1)]

    if role_paths:
        top = role_paths[0]
        summary["top1_T"] = list(top.T)
        summary["top1_R"] = list(top.R)
        summary["top1_outer_dim"] = len(top.T)
        summary["top1_T_roles"] = sorted(roles.variable_roles.get(top.T[0], set())) if top.T else []
        summary["top1_probe_score"] = top.diagnostics.get("probe_score")
        summary["top1_probe_inner_success_fraction"] = top.diagnostics.get("probe_inner_success_fraction")
        summary["top1_probe_outer_sign_change"] = bool(top.diagnostics.get("probe_outer_sign_change"))
        summary["top1_max_inner_block_size"] = top.diagnostics.get("max_inner_block_size")
        summary["top1_exec_local_success"] = top.diagnostics.get("exec_local_success")
        summary["top1_exec_rescued_success"] = top.diagnostics.get("exec_rescued_success")
        structure_pairs = [(tuple(p.T), tuple(p.R)) for p in structure_paths]
        key = (tuple(top.T), tuple(top.R))
        summary["structure_only_rank_of_role_top1"] = (
            structure_pairs.index(key) + 1 if key in structure_pairs else None
        )
        probed = [p for p in role_paths if p.diagnostics.get("probed")]
        summary["n_probed"] = len(probed)
        summary["n_probe_certified"] = sum(
            1
            for p in probed
            if p.diagnostics.get("probe_outer_sign_change")
            and float(p.diagnostics.get("probe_inner_success_fraction", 0.0)) >= 0.6
        )
        summary["n_cert_well_posed_ls"] = sum(1 for p in role_paths if p.diagnostics.get("cert_well_posed_ls"))
        summary["n_cert_well_conditioned"] = sum(1 for p in role_paths if p.diagnostics.get("cert_well_conditioned"))
        summary["status"] = "ok"

    with open(OUT_DIR / f"{out_stem}_topk.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(OUT_DIR / f"{out_stem}.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return summary
