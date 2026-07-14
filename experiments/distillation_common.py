from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import discover_case_paths
from src.discovery.bp_equivalence import check_bp_equivalence
from src.discovery.profile_path_discovery import discover_profile_paths
from src.models.distillation_bp_synthetic import build_synthetic_distillation_column
from src.models.distillation_case_generator import generate_distillation_cases
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.manual_bp import solve_manual_bp
from src.solvers.outer_solver import solve_path


def ensure_dirs() -> None:
    for path in [
        ROOT / "results" / "paths",
        ROOT / "results" / "solve_results",
        ROOT / "results" / "figures",
        ROOT / "results" / "logs",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def json_dumps(value: Any) -> str:
    def default(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return str(obj)

    return json.dumps(value, default=default, sort_keys=True)


def default_cases(n_cases: int, seed: int, stage_counts=(3, 5), component_counts=(2, 3)) -> list[dict]:
    return generate_distillation_cases(stage_counts, component_counts, n_cases=n_cases, seed=seed)


def discover_v2(system, top_k: int = 10, scoring_mode: str = "full"):
    return discover_profile_paths(system, top_k=top_k, scoring_mode=scoring_mode, max_pairs=24)


def discover_v1(system, top_k: int = 10):
    return discover_case_paths(system, top_k=top_k, scoring_mode="structure_only", candidate_pool_size=16)


def bp_rank(rows: list[dict]) -> float:
    ranks = [row["rank"] for row in rows if row.get("bp_equivalent")]
    return float(min(ranks)) if ranks else float("nan")


def path_record(case: dict, method: str, rank: int, path, check: dict | None = None) -> dict:
    check = check or {}
    return {
        "case_id": case["case_id"],
        "N_stages": case["N_stages"],
        "N_components": case["N_components"],
        "method": method,
        "rank": rank,
        "T_group": path.diagnostics.get("T_group", json_dumps(path.T)),
        "R_group": path.diagnostics.get("R_group", json_dumps(path.R)),
        "outer_dim": path.outer_dim(),
        "is_structured_profile": bool(path.diagnostics.get("is_structured_profile", False)),
        "matching_success": bool(path.diagnostics.get("matching_success", False)),
        "inner_block_class": path.diagnostics.get("inner_block_class", path.path_class()),
        "max_inner_block_size": path.diagnostics.get("max_inner_block_size", path.max_inner_block_size()),
        "num_structured_banded_blocks": path.diagnostics.get("num_structured_banded_blocks", 0),
        "num_stagewise_blocks": path.diagnostics.get("num_stagewise_blocks", 0),
        "structure_score": path.scores.get("structure_score"),
        "physics_score": path.scores.get("physics_score"),
        "init_score": path.scores.get("init_score"),
        "numerical_score": path.scores.get("numerical_score"),
        "profile_score": path.scores.get("profile_score", 0.0),
        "total_score": path.scores.get("total_score"),
        "bp_equivalent": bool(check.get("bp_equivalent", False)),
        "T_error_vs_oracle": check.get("T_error_vs_oracle"),
        "residual_norm": check.get("residual_norm"),
        "failure_reason": check.get("failure_reason", ""),
    }


def topk_hit_rates(df: pd.DataFrame, method: str, ks=(1, 3, 5, 10)) -> dict[str, float]:
    subset = df[df["method"] == method]
    case_ids = pd.Index(subset["case_id"].unique())
    ranks = subset[subset["bp_equivalent"]].groupby("case_id")["rank"].min().reindex(case_ids)
    return {f"top_{k}": float((ranks <= k).sum() / len(case_ids)) if len(case_ids) else 0.0 for k in ks}


def run_path_warm_start(system, path) -> dict:
    result = solve_path(system, path, max_nfev=250)
    if result["success"]:
        return result["values"]
    return system.default_initial_values()


def temperature_bound_violations(system, values: dict[str, float]) -> int:
    count = 0
    for variable in system.variables:
        if variable.kind != "temperature":
            continue
        value = float(values.get(variable.name, np.nan))
        lo, hi = variable.bounds
        if lo is not None and value < float(lo) - 1e-8:
            count += 1
        if hi is not None and value > float(hi) + 1e-8:
            count += 1
    return count


def normalization_violations(system, values: dict[str, float], threshold: float = 1e-6) -> int:
    count = 0
    for equation in system.equations:
        if equation.kind in {"normalization_liq", "normalization_vap"} and abs(equation.residual(values)) > threshold:
            count += 1
    return count


def full_eo_from_values(system, values: dict[str, float]) -> dict:
    return solve_full_eo(system, initial_values=values, max_nfev=300)


def save_bar(labels: list[str], values: list[float], ylabel: str, title: str, path: Path, ylim=(0.0, 1.05)) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.bar(labels, values, color="#3775BA", edgecolor="#272727", linewidth=0.6)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
