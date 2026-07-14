from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs
from src.discovery.role_inference import (
    ENERGY_BALANCE_EQUATION,
    ENTHALPY_OR_ENERGY_STATE,
    FLOW_VARIABLE,
    HEAT_DUTY_VARIABLE,
    HEAT_TRANSFER_EQUATION,
    KINETIC_EQUATION,
    PRESSURE_FLOW_RELATION,
    PRESSURE_VARIABLE,
    REACTION_EXTENT_VARIABLE,
    REACTION_RATE_VARIABLE,
    SPECIFICATION_CLOSURE,
    infer_roles,
)
from src.models.role_coverage_generator import level1_role_coverage_builders


EXPECTED_ROLES = {
    "energy_heat_transfer": [
        ("variable", HEAT_DUTY_VARIABLE),
        ("variable", ENTHALPY_OR_ENERGY_STATE),
        ("equation", ENERGY_BALANCE_EQUATION),
        ("equation", HEAT_TRANSFER_EQUATION),
    ],
    "reaction_kinetics": [
        ("variable", REACTION_RATE_VARIABLE),
        ("variable", REACTION_EXTENT_VARIABLE),
        ("equation", KINETIC_EQUATION),
    ],
    "pressure_flow": [
        ("variable", PRESSURE_VARIABLE),
        ("variable", FLOW_VARIABLE),
        ("equation", PRESSURE_FLOW_RELATION),
    ],
    "specification_closure": [
        ("equation", SPECIFICATION_CLOSURE),
    ],
    "soec_electrochemical": [
        ("variable", HEAT_DUTY_VARIABLE),
        ("equation", ENERGY_BALANCE_EQUATION),
    ],
}


def _hits(result, object_type: str, role: str) -> list[str]:
    if object_type == "variable":
        return result.variables_with_role(role)
    return result.equations_with_role(role)


def main() -> None:
    ensure_result_dirs()
    rows: list[dict] = []
    detail_rows: list[dict] = []
    for motif_name, builder in level1_role_coverage_builders().items():
        for variant, obfuscate in [("semantic", False), ("neutral", True)]:
            system = builder(obfuscate=obfuscate)
            result = infer_roles(system)
            for expected_object, expected_role in EXPECTED_ROLES[motif_name]:
                hits = _hits(result, expected_object, expected_role)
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
    summary_path = ROOT / "results" / "solve_results" / "role_coverage_expansion.csv"
    detail_path = ROOT / "results" / "logs" / "role_coverage_expansion_details.csv"
    summary.to_csv(summary_path, index=False)
    details.to_csv(detail_path, index=False)
    print(f"Wrote {summary_path}")
    print(f"Wrote {detail_path}")
    print(summary.to_string(index=False))
    pass_rate = float(summary["passed"].mean()) if len(summary) else 0.0
    print(f"Level 1 role coverage pass rate: {pass_rate:.3f} ({int(summary['passed'].sum())}/{len(summary)})")


if __name__ == "__main__":
    main()
