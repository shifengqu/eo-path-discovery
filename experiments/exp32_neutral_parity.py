"""exp32: fully anonymized parity for the flash anchor and R1 distillation.

The neutral variants rename all objects, set kind="unknown", and drop metadata.
Flash uses the joint T/R/M MILP. R1 uses structural/numerical profile inference
followed by the profile joint MILP.

Artifacts:
  results/solve_results/neutral_parity_cases.csv
  results/solve_results/neutral_parity_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.discovery.constrained_path_optimization import (  # noqa: E402
    optimize_paths_joint_trmbid,
    optimize_profile_paths_joint_trmbid,
)
from src.models.distillation_r1_cmo import (  # noqa: E402
    build_r1_cmo_distillation_column,
    generate_r1_cmo_realistic_case,
)
from src.models.flash_case_generator import generate_flash_cases  # noqa: E402
from src.models.flash_constant_k import build_constant_k_flash  # noqa: E402
from src.models.role_motif_generator import obfuscate_system  # noqa: E402

OUT = ROOT / "results" / "solve_results"


def _mapped_sets(neutral_system, T: list[str], R: list[str]) -> tuple[set[str], set[str]]:
    variable_map = neutral_system.metadata["variable_name_map"]
    equation_map = neutral_system.metadata["equation_name_map"]
    reverse_variables = {new: old for old, new in variable_map.items()}
    reverse_equations = {new: old for old, new in equation_map.items()}
    return {reverse_variables[name] for name in T}, {reverse_equations[name] for name in R}


def run_flash(n_cases: int, seed: int) -> list[dict]:
    records = []
    for case in generate_flash_cases([3, 5], n_cases=n_cases, seed=seed):
        semantic = build_constant_k_flash(case["z"], case["K"])
        neutral = obfuscate_system(semantic, prefix="w", residual_prefix="g")
        semantic_paths = optimize_paths_joint_trmbid(semantic, top_k=1, max_outer_dim=1, time_limit=10)
        neutral_paths = optimize_paths_joint_trmbid(neutral, top_k=1, max_outer_dim=1, time_limit=10)
        ok = bool(semantic_paths) and bool(neutral_paths)
        if ok:
            mapped_T, mapped_R = _mapped_sets(neutral, neutral_paths[0].T, neutral_paths[0].R)
            parity = mapped_T == set(semantic_paths[0].T) and mapped_R == set(semantic_paths[0].R)
        else:
            parity = False
        records.append(
            {
                "family": "flash_constant_k",
                "case_id": f"flash_{case['case_id']:03d}",
                "Nc": case["Nc"],
                "semantic_T": ";".join(semantic_paths[0].T) if semantic_paths else "",
                "semantic_R": ";".join(semantic_paths[0].R) if semantic_paths else "",
                "neutral_T_mapped": ";".join(sorted(mapped_T)) if ok else "",
                "neutral_R_mapped": ";".join(sorted(mapped_R)) if ok else "",
                "top1_parity": parity,
            }
        )
    return records


def run_r1(seed: int) -> list[dict]:
    records = []
    specs = [(4, 3, seed), (5, 3, seed + 1), (6, 2, seed + 2)]
    for index, (n_stages, n_components, case_seed) in enumerate(specs):
        case = generate_r1_cmo_realistic_case(
            n_stages=n_stages,
            n_components=n_components,
            seed=case_seed,
            case_id=f"r1_parity_{index:03d}",
        )
        semantic = build_r1_cmo_distillation_column(case)
        neutral = obfuscate_system(semantic, prefix="w", residual_prefix="g", keep_structure_annotations=False)
        semantic_paths = optimize_profile_paths_joint_trmbid(semantic, top_k=1, max_pairs=80, time_limit=20)
        neutral_paths = optimize_profile_paths_joint_trmbid(neutral, top_k=1, max_pairs=80, time_limit=20)
        ok = bool(semantic_paths) and bool(neutral_paths)
        if ok:
            mapped_T, mapped_R = _mapped_sets(neutral, neutral_paths[0].T, neutral_paths[0].R)
            parity = mapped_T == set(semantic_paths[0].T) and mapped_R == set(semantic_paths[0].R)
        else:
            parity = False
        records.append(
            {
                "family": "distillation_r1_enhanced",
                "case_id": case["case_id"],
                "Nc": n_components,
                "semantic_T": ";".join(semantic_paths[0].T) if semantic_paths else "",
                "semantic_R": ";".join(semantic_paths[0].R) if semantic_paths else "",
                "neutral_T_mapped": ";".join(sorted(mapped_T)) if ok else "",
                "neutral_R_mapped": ";".join(sorted(mapped_R)) if ok else "",
                "top1_parity": parity,
            }
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flash-cases", type=int, default=10)
    parser.add_argument("--seed", type=int, default=4207)
    args = parser.parse_args()

    records = run_flash(args.flash_cases, args.seed) + run_r1(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "neutral_parity_cases.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary = []
    for family in ("flash_constant_k", "distillation_r1_enhanced"):
        family_rows = [row for row in records if row["family"] == family]
        parity_rate = sum(1 for row in family_rows if row["top1_parity"]) / len(family_rows)
        summary.append({"family": family, "n_cases": len(family_rows), "top1_parity_rate": parity_rate})
        print(f"{family}: parity {parity_rate:.3f} over {len(family_rows)} cases")
    with (OUT / "neutral_parity_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["family", "n_cases", "top1_parity_rate"])
        writer.writeheader()
        writer.writerows(summary)
    return 0 if all(row["top1_parity"] for row in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
