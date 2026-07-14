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

from src.diagnostics.failure_diagnostics import diagnostic_examples
from src.discovery.path_discovery import discover_paths
from src.discovery.rr_equivalence import check_rr_equivalence
from src.models.flash_constant_k import build_constant_k_flash, build_no_explicit_beta_flash
from src.solvers.manual_rr import solve_rachford_rice


RESULT_DIRS = [
    ROOT / "results" / "paths",
    ROOT / "results" / "solve_results",
    ROOT / "results" / "figures",
    ROOT / "results" / "logs",
    ROOT / "results" / "role_inference",
    ROOT / "results" / "ablation",
]


def ensure_result_dirs() -> None:
    for directory in RESULT_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def write_diagnostic_examples() -> None:
    ensure_result_dirs()
    path = ROOT / "results" / "logs" / "diagnostic_examples.json"
    path.write_text(json.dumps(diagnostic_examples(), indent=2), encoding="utf-8")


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


def build_explicit_system(case: dict):
    return build_constant_k_flash(case["z"], case["K"], F=case.get("F", 1.0), formulation="both_norm_drop_last_balance")


def build_no_beta_system(case: dict):
    return build_no_explicit_beta_flash(case["z"], case["K"], F=case.get("F", 1.0), include_derived=True)


def path_record(case: dict, rank: int, path, rr_check: dict | None = None) -> dict:
    rr_check = rr_check or {}
    return {
        "case_id": case["case_id"],
        "Nc": case["Nc"],
        "rank": rank,
        "T": json_dumps(path.T),
        "R": json_dumps(path.R),
        "outer_dim": path.outer_dim(),
        "matching_success": bool(path.diagnostics.get("matching_success", False)),
        "max_inner_block_size": path.diagnostics.get("max_inner_block_size", path.max_inner_block_size()),
        "num_blocks": path.diagnostics.get("num_blocks", len(path.B)),
        "singleton_ratio": path.diagnostics.get("singleton_ratio", 0.0),
        "num_small_blocks": path.diagnostics.get("num_small_blocks", 0),
        "path_class": path.path_class(),
        "structure_score": path.scores.get("structure_score"),
        "physics_score": path.scores.get("physics_score"),
        "init_score": path.scores.get("init_score"),
        "numerical_score": path.scores.get("numerical_score"),
        "total_score": path.scores.get("total_score"),
        "rr_equivalent": bool(rr_check.get("rr_equivalent", False)),
        "beta_rr": case.get("beta_rr"),
        "beta_path": rr_check.get("beta_path"),
        "failure_reason": rr_check.get("failure_reason", ""),
    }


def discover_case_paths(system, top_k: int = 20, scoring_mode: str = "full", candidate_pool_size: int = 12):
    return discover_paths(
        system,
        max_outer_dim=1,
        top_k=top_k,
        scoring_mode=scoring_mode,
        candidate_pool_size=candidate_pool_size,
        allow_small_blocks=True,
        small_block_threshold=5,
    )


def rr_checks_for_paths(system, paths: list, rr_solution: dict) -> list[dict]:
    checks: list[dict] = []
    for path in paths:
        checks.append(check_rr_equivalence(system, path, rr_solution))
    return checks


def min_rr_rank(group: pd.DataFrame) -> float:
    hits = group[group["rr_equivalent"]]
    if hits.empty:
        return np.nan
    return float(hits["rank"].min())


def topk_hit_rates(path_df: pd.DataFrame, ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, float]:
    case_ids = pd.Index(path_df["case_id"].unique())
    ranks = path_df[path_df["rr_equivalent"]].groupby("case_id")["rank"].min().reindex(case_ids)
    total = len(case_ids)
    rates: dict[str, float] = {}
    for k in ks:
        rates[f"top_{k}"] = float((ranks <= k).sum() / total) if total else 0.0
    return rates


def simple_bar(labels: list[str], values: list[float], ylabel: str, title: str, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color="#3c78a8")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def save_cases_csv(cases: list[dict]) -> None:
    rows = []
    for case in cases:
        rows.append(
            {
                "case_id": case["case_id"],
                "Nc": case["Nc"],
                "z": json_dumps(case["z"]),
                "K": json_dumps(case["K"]),
                "beta_rr": case["beta_rr"],
                "x_rr": json_dumps(case["x_rr"]),
                "y_rr": json_dumps(case["y_rr"]),
            }
        )
    pd.DataFrame(rows).to_csv(ROOT / "results" / "solve_results" / "flash_cases.csv", index=False)


def rr_solution_for_case(case: dict) -> dict:
    rr = solve_rachford_rice(case["z"], case["K"])
    if not rr["success"]:
        raise RuntimeError(f"Generated case {case['case_id']} unexpectedly has no RR root.")
    return rr
