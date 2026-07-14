from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs
from src.discovery.role_inference import (
    BOUNDED_ALLOCATION_SCALAR,
    EQUALITY_CLOSURE,
    NORMALIZED_DISTRIBUTION_MEMBER,
    PROFILE_COORDINATE_CANDIDATE,
    PROPERTY_STATE_DRIVER,
    infer_roles,
)
from src.models.role_motif_generator import role_motif_builders


EXPECTED = {
    "normalized_simplex": ("variable", NORMALIZED_DISTRIBUTION_MEMBER),
    "bounded_split": ("variable", BOUNDED_ALLOCATION_SCALAR),
    "property_state": ("variable", PROPERTY_STATE_DRIVER),
    "recycle_equality": ("equation", EQUALITY_CLOSURE),
    "stage_profile": ("variable", PROFILE_COORDINATE_CANDIDATE),
}


def main() -> None:
    ensure_result_dirs()
    rows: list[dict] = []
    detail_rows: list[dict] = []
    for motif_name, builder in role_motif_builders().items():
        for variant, obfuscate in [("semantic", False), ("neutral", True)]:
            system = builder(obfuscate=obfuscate)
            result = infer_roles(system)
            expected_object, expected_role = EXPECTED[motif_name]
            hits = (
                result.variables_with_role(expected_role)
                if expected_object == "variable"
                else result.equations_with_role(expected_role)
            )
            rows.append(
                {
                    "motif": motif_name,
                    "variant": variant,
                    "expected_object": expected_object,
                    "expected_role": expected_role,
                    "hit_count": len(hits),
                    "passed": bool(hits),
                    "hit_names": ";".join(hits),
                }
            )
            for record in result.to_records():
                detail_rows.append({"motif": motif_name, "variant": variant, **record})

    summary = pd.DataFrame(rows)
    details = pd.DataFrame(detail_rows)
    summary_path = ROOT / "results" / "solve_results" / "role_inference_motifs.csv"
    detail_path = ROOT / "results" / "logs" / "role_inference_motif_details.csv"
    summary.to_csv(summary_path, index=False)
    details.to_csv(detail_path, index=False)
    print(f"Wrote {summary_path}")
    print(f"Wrote {detail_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
