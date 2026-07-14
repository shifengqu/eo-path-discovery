from __future__ import annotations

"""Test joint-MILP path selection over all corners of a broad pair-cost box."""

import argparse
import sys
from itertools import product
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs, json_dumps
from src.core import EquationSystem
from src.discovery.constrained_path_optimization import (
    DEFAULT_PAIR_COSTS,
    PairCostSchedule,
    optimize_paths_joint_trmbid,
)
from src.models.bubble_dew import generate_bubble_dew_cases
from src.models.heat_integrated_blocks import build_heat_integrated_two_block
from src.models.nonisothermal_flash import generate_nonisothermal_flash_cases
from src.models.recycle_blocks import build_mixer_splitter_recycle_block, build_reactor_separator_recycle_block


# Non-overlapping intervals preserve only the qualitative ordering
# recycle < allocation < state/profile < other < local < specification.
PAIR_COST_INTERVALS = {
    "recycle_equality": (-3.0, -0.75),
    "allocation_normalization": (-0.25, 0.25),
    "state_profile_normalization": (0.30, 0.80),
    "other": (1.0, 3.0),
    "local_constitutive": (3.5, 5.0),
    "specification_controlled": (5.5, 10.5),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-limit", type=float, default=5.0)
    return parser.parse_args()


def _held_out_suite() -> list[tuple[str, str, EquationSystem]]:
    cases: list[tuple[str, str, EquationSystem]] = []
    for index, system in enumerate(generate_nonisothermal_flash_cases(n_cases=2, seed=8911, obfuscate=True)):
        cases.append(("nonisothermal_flash", f"noniso_{index:03d}", system))
    for index, system in enumerate(generate_bubble_dew_cases(n_cases=2, seed=8912, obfuscate=True)):
        cases.append(("phase_boundary", f"phase_boundary_{index:03d}", system))
    for index, (feed_flow, split_fraction) in enumerate(((90.0, 0.30), (135.0, 0.48))):
        cases.append(
            (
                "mixer_splitter_recycle",
                f"recycle_{index:03d}",
                build_mixer_splitter_recycle_block(
                    feed_flow=feed_flow,
                    split_fraction=split_fraction,
                    obfuscate=True,
                ),
            )
        )
    cases.append(
        (
            "heat_integrated_two_block",
            "heat_integration_000",
            build_heat_integrated_two_block(
                source_temperature=445.0,
                sink_temperature=375.0,
                ua=1050.0,
                obfuscate=True,
            ),
        )
    )
    cases.append(
        (
            "reactor_separator_recycle",
            "rss_000",
            build_reactor_separator_recycle_block(
                feed_A=115.0,
                feed_B=145.0,
                conversion=0.41,
                recycle_fraction=0.47,
                liquid_composition=(0.48, 0.40, 0.12),
                obfuscate=True,
            ),
        )
    )
    return cases


def _corner_schedules() -> list[tuple[str, PairCostSchedule]]:
    names = list(PAIR_COST_INTERVALS)
    schedules: list[tuple[str, PairCostSchedule]] = [("nominal", DEFAULT_PAIR_COSTS)]
    for corner_index, choices in enumerate(product((0, 1), repeat=len(names))):
        values = {
            name: PAIR_COST_INTERVALS[name][choice]
            for name, choice in zip(names, choices, strict=True)
        }
        schedules.append((f"corner_{corner_index:02d}", PairCostSchedule(**values)))
    return schedules


def _select_top1(system: EquationSystem, schedule: PairCostSchedule, time_limit: float):
    paths = optimize_paths_joint_trmbid(
        system,
        top_k=1,
        max_outer_dim=1,
        time_limit=time_limit,
        pair_costs=schedule,
    )
    if not paths:
        raise RuntimeError(f"No path selected for {system.metadata.get('case_id', system.metadata.get('model'))}")
    return paths[0]


def main() -> None:
    args = parse_args()
    ensure_result_dirs()
    cases = _held_out_suite()
    schedules = _corner_schedules()
    nominal = {
        case_id: _select_top1(system, DEFAULT_PAIR_COSTS, args.time_limit)
        for _, case_id, system in cases
    }

    rows: list[dict] = []
    for schedule_id, schedule in schedules:
        for family, case_id, system in cases:
            path = _select_top1(system, schedule, args.time_limit)
            reference = nominal[case_id]
            rows.append(
                {
                    "schedule_id": schedule_id,
                    "family": family,
                    "case_id": case_id,
                    **schedule.as_dict(),
                    "nominal_T": json_dumps(reference.T),
                    "nominal_R": json_dumps(reference.R),
                    "selected_T": json_dumps(path.T),
                    "selected_R": json_dumps(path.R),
                    "tear_retained": tuple(path.T) == tuple(reference.T),
                    "closure_retained": tuple(path.R) == tuple(reference.R),
                    "exact_path_retained": tuple(path.T) == tuple(reference.T) and tuple(path.R) == tuple(reference.R),
                }
            )

    detail = pd.DataFrame(rows)
    perturbed = detail[detail["schedule_id"] != "nominal"]
    summary = pd.DataFrame(
        [
            {
                "n_held_out_cases": len(cases),
                "n_extreme_schedules": len(schedules) - 1,
                "n_perturbed_selections": len(perturbed),
                "tear_retention_rate": float(perturbed["tear_retained"].mean()),
                "closure_retention_rate": float(perturbed["closure_retained"].mean()),
                "exact_path_retention_rate": float(perturbed["exact_path_retained"].mean()),
                "cases_stable_at_all_corners": int(perturbed.groupby("case_id")["exact_path_retained"].all().sum()),
            }
        ]
    )
    family_summary = (
        perturbed.groupby("family", as_index=False)
        .agg(
            n_cases=("case_id", "nunique"),
            n_selections=("case_id", "size"),
            exact_path_retention_rate=("exact_path_retained", "mean"),
        )
        .sort_values("family")
    )

    detail_path = ROOT / "results" / "paths" / "pair_cost_robustness_paths.csv"
    summary_path = ROOT / "results" / "solve_results" / "pair_cost_robustness_summary.csv"
    family_path = ROOT / "results" / "solve_results" / "pair_cost_robustness_by_family.csv"
    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)
    family_summary.to_csv(family_path, index=False)
    print(f"Wrote {detail_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {family_path}")
    print(summary.to_string(index=False))
    print(family_summary.to_string(index=False))


if __name__ == "__main__":
    main()
