"""exp34: discovery/probing runtime table (paper Phase 4 checklist).

Times the pipeline stages -- role inference, joint path selection, probing --
on one representative block per case family, plus the IDAES methanol largest
irreducible block (timings read from results/idaes/methanol_l2.json when that
artifact exists, so this script stays IDAES-free).

Artifact: results/logs/runtime_table.csv
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.discovery.constrained_path_optimization import (  # noqa: E402
    optimize_paths_joint_binary,
    optimize_profile_paths_joint_trmbid,
)
from src.discovery.path_probing import probe_rerank_paths  # noqa: E402
from src.discovery.role_inference import infer_roles  # noqa: E402
from src.models.bubble_dew import build_bubble_point_block  # noqa: E402
from src.models.distillation_r1_cmo import build_r1_cmo_distillation_column, generate_r1_cmo_realistic_case  # noqa: E402
from src.models.flash_constant_k import build_constant_k_flash  # noqa: E402
from src.models.heat_integrated_blocks import build_heat_integrated_two_block  # noqa: E402
from src.models.level1_executable_blocks import level1_executable_block_builders  # noqa: E402
from src.models.nonisothermal_flash import build_nonisothermal_flash  # noqa: E402
from src.models.recycle_blocks import build_mixer_splitter_recycle_block, build_reactor_separator_recycle_block  # noqa: E402

OUT = ROOT / "results" / "logs" / "runtime_table.csv"


def _time_low_dimensional(name: str, system) -> dict:
    t0 = time.perf_counter()
    roles = infer_roles(system)
    t_roles = time.perf_counter() - t0
    t0 = time.perf_counter()
    paths = optimize_paths_joint_binary(system, top_k=3, max_outer_dim=1, max_iterations=12, roles=roles)
    t_discovery = time.perf_counter() - t0
    t0 = time.perf_counter()
    probe_rerank_paths(system, paths)
    t_probe = time.perf_counter() - t0
    return {
        "case": name,
        "n_variables": len(system.variables),
        "n_equations": len(system.equations),
        "selector": "joint_binary_top3",
        "seconds_role_inference": round(t_roles, 3),
        "seconds_discovery": round(t_discovery, 3),
        "seconds_probing": round(t_probe, 3),
    }


def _time_profile(name: str, system) -> dict:
    t0 = time.perf_counter()
    infer_roles(system)
    t_roles = time.perf_counter() - t0
    t0 = time.perf_counter()
    optimize_profile_paths_joint_trmbid(system, top_k=1, max_pairs=80, time_limit=30)
    t_discovery = time.perf_counter() - t0
    return {
        "case": name,
        "n_variables": len(system.variables),
        "n_equations": len(system.equations),
        "selector": "profile_joint_trm_top1",
        "seconds_role_inference": round(t_roles, 3),
        "seconds_discovery": round(t_discovery, 3),
        "seconds_probing": "",
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    rows.append(_time_low_dimensional(
        "flash_constant_k_nc10",
        build_constant_k_flash(z=[0.1] * 10, K=[2.6, 2.1, 1.7, 1.4, 1.15, 0.9, 0.7, 0.55, 0.4, 0.3]),
    ))
    rows.append(_time_low_dimensional("level1_heat_exchanger", level1_executable_block_builders()["heat_exchanger"](obfuscate=False)))
    rows.append(_time_low_dimensional(
        "nonisothermal_flash_b5",
        build_nonisothermal_flash(z=[0.4, 0.35, 0.25], k_ref=[2.4, 1.1, 0.5], k_slopes=[0.015, 0.012, 0.009],
                                  cp_liquid=[90.0, 110.0, 130.0], cp_vapor=[60.0, 75.0, 90.0],
                                  latent_heat=[3.0e4, 3.4e4, 3.8e4], feed_enthalpy=1.2e4,
                                  reference_temperature=350.0),
    ))
    rows.append(_time_low_dimensional(
        "bubble_point_b6",
        build_bubble_point_block(x=[0.5, 0.3, 0.2], k_ref=[2.4, 1.1, 0.5], k_slopes=[0.014, 0.011, 0.008],
                                 reference_temperature=350.0),
    ))
    rows.append(_time_low_dimensional("mixer_splitter_recycle_c1", build_mixer_splitter_recycle_block()))
    rows.append(_time_low_dimensional("heat_integrated_two_block_c2", build_heat_integrated_two_block()))
    rows.append(_time_low_dimensional(
        "reactor_separator_recycle",
        build_reactor_separator_recycle_block(feed_A=100.0, feed_B=130.0, conversion=0.45, recycle_fraction=0.50,
                                              liquid_composition=(0.45, 0.45, 0.10)),
    ))
    r1_case = generate_r1_cmo_realistic_case(n_stages=6, n_components=3, case_id="runtime_r1")
    rows.append(_time_profile("distillation_r1_enhanced", build_r1_cmo_distillation_column(r1_case)))

    methanol_json = ROOT / "results" / "idaes" / "methanol_l2.json"
    if methanol_json.exists():
        summary = json.loads(methanol_json.read_text())
        if summary.get("status") == "ok":
            rows.append(
                {
                    "case": "idaes_methanol_largest_block",
                    "n_variables": summary.get("block_size"),
                    "n_equations": summary.get("block_size"),
                    "selector": "joint_binary_top6_pool40",
                    "seconds_role_inference": summary.get("seconds_role_inference"),
                    "seconds_discovery": summary.get("seconds_discovery"),
                    "seconds_probing": summary.get("seconds_probing"),
                }
            )

    with open(OUT, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
