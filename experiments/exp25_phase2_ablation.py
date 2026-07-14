from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs
from src.core import EquationSystem, SolutionPath
from src.discovery.bp_equivalence import is_bubble_closure_profile, is_temperature_profile_path
from src.discovery.constrained_path_optimization import optimize_paths_joint_binary, optimize_profile_paths_constrained
from src.discovery.profile_path_discovery import discover_profile_paths
from src.models.distillation_r1_cmo import build_r1_cmo_distillation_column, generate_r1_cmo_realistic_case
from src.models.distillation_r2_mesh import build_r2_mesh_distillation_column, generate_r2_mesh_case
from src.models.recycle_blocks import build_reactor_separator_recycle_block


def _rate(best: pd.Series, limit: int) -> float:
    return float(np.mean(best <= limit)) if not best.empty else float("nan")


def _rank_summary(rows: list[dict], *, benchmark: str, ablation: str, path_label: str, n_cases: int) -> dict:
    df = pd.DataFrame(rows)
    subset = df[df["path_label"] == path_label]
    best = subset.groupby("case_id")["rank"].min()
    return {
        "benchmark": benchmark,
        "ablation": ablation,
        "path_label": path_label,
        "n_cases": n_cases,
        "cases_with_path": int(best.shape[0]),
        "top1_rate": _rate(best, 1),
        "top3_rate": _rate(best, 3),
        "top5_rate": _rate(best, 5),
        "best_rank_mean": float(best.mean()) if not best.empty else float("nan"),
    }


def _profile_path_label(system: EquationSystem, path: SolutionPath) -> str:
    if is_temperature_profile_path(system, path) and is_bubble_closure_profile(system, path):
        return "bp_like_temperature_vapor_normalization"
    if is_temperature_profile_path(system, path) and all(system.equation(name).kind == "energy_balance" for name in path.R):
        return "thermal_profile_temperature_energy_balance"
    if is_temperature_profile_path(system, path):
        return "temperature_profile_other_closure"
    return "other"


def _r1_cases() -> list[tuple[str, EquationSystem]]:
    return [
        (
            f"r1_enhanced_{index:03d}",
            build_r1_cmo_distillation_column(
                generate_r1_cmo_realistic_case(n_stages=n_stages, n_components=n_components, seed=seed, case_id=f"r1_enhanced_ablation_{index:03d}")
            ),
        )
        for index, (n_stages, n_components, seed) in enumerate([(6, 3, 4101), (8, 4, 4102), (7, 2, 4103)])
    ]


def _r2_cases() -> list[tuple[str, EquationSystem]]:
    return [
        (
            f"r2_mesh_{index:03d}",
            build_r2_mesh_distillation_column(generate_r2_mesh_case(n_stages=n_stages, n_components=n_components, seed=seed, case_id=f"r2_mesh_ablation_{index:03d}")),
        )
        for index, (n_stages, n_components, seed) in enumerate([(4, 3, 6201), (5, 3, 6202), (4, 4, 6203)])
    ]


def _profile_ablation_rows(benchmark: str, cases: list[tuple[str, EquationSystem]], max_pairs: int) -> tuple[list[dict], list[dict]]:
    detail_rows: list[dict] = []
    summary_rows: list[dict] = []
    selectors = {
        "physics_constrained": lambda system: optimize_profile_paths_constrained(system, top_k=8, max_pairs=max_pairs),
        "full_profile_scoring": lambda system: discover_profile_paths(system, top_k=8, scoring_mode="full", max_pairs=max_pairs),
        "structure_only_scoring": lambda system: discover_profile_paths(system, top_k=8, scoring_mode="structure_only", max_pairs=max_pairs),
    }
    for ablation, selector in selectors.items():
        local_rows: list[dict] = []
        for case_id, system in cases:
            paths = selector(system)
            for rank, path in enumerate(paths, start=1):
                row = {
                    "benchmark": benchmark,
                    "case_id": case_id,
                    "ablation": ablation,
                    "rank": rank,
                    "path_label": _profile_path_label(system, path),
                    "T": ";".join(path.T),
                    "R": ";".join(path.R),
                    "max_inner_block_size": path.diagnostics.get("max_inner_block_size", path.max_inner_block_size()),
                }
                detail_rows.append(row)
                local_rows.append(row)
        labels = ["bp_like_temperature_vapor_normalization"]
        if benchmark == "R2_MESH_distillation":
            labels.append("thermal_profile_temperature_energy_balance")
        for label in labels:
            summary_rows.append(_rank_summary(local_rows, benchmark=benchmark, ablation=ablation, path_label=label, n_cases=len(cases)))
    return detail_rows, summary_rows


def _reactor_label(system: EquationSystem, path: SolutionPath) -> str:
    if system.metadata["expected_phase_split_variable"] in path.T and bool(set(system.metadata["expected_phase_closures"]).intersection(path.R)):
        return "phase_split_normalization"
    if system.metadata["expected_recycle_closure"] in path.R and bool(set(system.metadata["expected_recycle_variables"]).intersection(path.T)):
        return "recycle_tear_equality"
    if path.T == [system.metadata["expected_conversion_variable"]] and path.R == [system.metadata["expected_kinetic_closure"]]:
        return "conversion_kinetic"
    return "other"


def _reactor_ablation_rows() -> tuple[list[dict], list[dict]]:
    specs = [
        ("reactor_separator_recycle_000", 100.0, 130.0, 0.45, 0.50, (0.45, 0.45, 0.10)),
        ("reactor_separator_recycle_001", 120.0, 150.0, 0.38, 0.45, (0.50, 0.40, 0.10)),
        ("reactor_separator_recycle_002", 90.0, 140.0, 0.52, 0.55, (0.40, 0.48, 0.12)),
    ]
    detail_rows: list[dict] = []
    summary_rows: list[dict] = []
    for variant, obfuscate in [("semantic_roles", False), ("neutral_obfuscated_roles", True)]:
        local_rows: list[dict] = []
        for case_id, feed_A, feed_B, conversion, recycle_fraction, liquid_composition in specs:
            system = build_reactor_separator_recycle_block(
                feed_A=feed_A,
                feed_B=feed_B,
                conversion=conversion,
                recycle_fraction=recycle_fraction,
                liquid_composition=liquid_composition,
                obfuscate=obfuscate,
            )
            paths = optimize_paths_joint_binary(system, top_k=12, max_outer_dim=1, max_iterations=120)
            for rank, path in enumerate(paths, start=1):
                row = {
                    "benchmark": "reactor_separator_recycle",
                    "case_id": case_id,
                    "ablation": variant,
                    "rank": rank,
                    "path_label": _reactor_label(system, path),
                    "T": ";".join(path.T),
                    "R": ";".join(path.R),
                    "max_inner_block_size": path.diagnostics.get("max_inner_block_size", path.max_inner_block_size()),
                }
                detail_rows.append(row)
                local_rows.append(row)
        for label in ["recycle_tear_equality", "phase_split_normalization", "conversion_kinetic"]:
            summary_rows.append(_rank_summary(local_rows, benchmark="reactor_separator_recycle", ablation=variant, path_label=label, n_cases=len(specs)))
    return detail_rows, summary_rows


def main() -> None:
    ensure_result_dirs()
    detail_rows: list[dict] = []
    summary_rows: list[dict] = []
    for rows, summaries in [
        _profile_ablation_rows("R1_CMO_enhanced", _r1_cases(), max_pairs=80),
        _profile_ablation_rows("R2_MESH_distillation", _r2_cases(), max_pairs=80),
        _reactor_ablation_rows(),
    ]:
        detail_rows.extend(rows)
        summary_rows.extend(summaries)

    detail_df = pd.DataFrame(detail_rows)
    summary_df = pd.DataFrame(summary_rows)
    detail_output = ROOT / "results" / "paths" / "phase2_ablation_paths.csv"
    summary_output = ROOT / "results" / "solve_results" / "phase2_ablation_summary.csv"
    detail_df.to_csv(detail_output, index=False)
    summary_df.to_csv(summary_output, index=False)
    print(f"Wrote {detail_output}")
    print(f"Wrote {summary_output}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
