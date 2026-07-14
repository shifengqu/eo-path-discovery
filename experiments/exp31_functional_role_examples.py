from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs
from src.discovery.role_inference import infer_roles
from src.models.distillation_bp_synthetic import build_synthetic_distillation_column
from src.models.distillation_case_generator import generate_distillation_cases
from src.models.flash_constant_k import build_constant_k_flash
from src.models.recycle_blocks import build_reactor_separator_recycle_block
from src.models.role_coverage_generator import build_soec_electrochemical_motif
from src.models.role_motif_generator import build_stage_profile_motif


def _role_records(case_name: str, system) -> pd.DataFrame:
    records = infer_roles(system).to_records()
    return pd.DataFrame({"case": case_name, **record} for record in records)


def _write_case(case_name: str, filename: str, system) -> pd.DataFrame:
    df = _role_records(case_name, system)
    path = ROOT / "results" / "role_inference" / filename
    df.to_csv(path, index=False)
    print(f"Wrote {path}")
    return df


def _plot_functional_role_counts(df: pd.DataFrame) -> None:
    rows: list[dict[str, object]] = []
    for _, record in df.iterrows():
        for item in str(record.get("functional_roles", "")).split(";"):
            if not item:
                continue
            role = item.split(":", 1)[0]
            rows.append({"case": record["case"], "role": role})
    if not rows:
        return
    counts = pd.DataFrame(rows).value_counts(["case", "role"]).reset_index(name="count")
    pivot = counts.pivot(index="role", columns="case", values="count").fillna(0.0)
    ax = pivot.plot(kind="barh", figsize=(8.5, 5.0), width=0.78)
    ax.set_xlabel("Role count")
    ax.set_ylabel("")
    ax.set_title("Physical functional role examples")
    ax.grid(axis="x", color="#E5E8EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.figure.tight_layout()
    output = ROOT / "results" / "figures" / "role_inference_examples.png"
    ax.figure.savefig(output, dpi=240, bbox_inches="tight")
    ax.figure.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    ax.figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(ax.figure)
    print(f"Wrote {output}")


def main() -> None:
    ensure_result_dirs()
    flash = build_constant_k_flash([0.4, 0.6], [2.0, 0.5], formulation="both_norm_drop_last_balance")
    dist_case = generate_distillation_cases([3], [2], n_cases=1, seed=8101)[0]
    distillation = build_synthetic_distillation_column(dist_case)
    soec = build_soec_electrochemical_motif()
    methanol_surrogate = build_reactor_separator_recycle_block()
    moving_bed_surrogate = build_stage_profile_motif(n=6)

    frames = [
        _write_case("flash", "flash_roles.csv", flash),
        _write_case("distillation", "distillation_roles.csv", distillation),
        _write_case("soec", "soec_roles.csv", soec),
        _write_case("methanol_recycle_surrogate", "methanol_roles.csv", methanol_surrogate),
        _write_case("moving_bed_profile_surrogate", "moving_bed_roles.csv", moving_bed_surrogate),
    ]
    _plot_functional_role_counts(pd.concat(frames, ignore_index=True))


if __name__ == "__main__":
    main()
