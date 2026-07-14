from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs


SOLVE_DIR = ROOT / "results" / "solve_results"
FIG_DIR = ROOT / "results" / "figures"


def _read(name: str) -> pd.DataFrame:
    path = SOLVE_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing required result file: {path}")
    return pd.read_csv(path)


def _append_recovery_rows(rows: list[dict]) -> None:
    constrained = _read("physics_constrained_optimization_summary.csv")
    for _, record in constrained.iterrows():
        label = "RR-equivalent flash path" if record["domain"] == "flash" else "synthetic distillation BP-like path"
        rows.append(
            {
                "evidence_axis": "canonical_path_recovery",
                "benchmark_family": record["domain"],
                "method_or_path": label,
                "n_cases_or_records": int(record["n_cases"]),
                "top1_rate": float(record["top1_equivalent_rate"]),
                "top3_rate": np.nan,
                "success_rate": np.nan,
                "direct_full_eo_iterations": np.nan,
                "path_warm_full_eo_iterations": np.nan,
                "iteration_reduction_factor": np.nan,
                "source_file": "physics_constrained_optimization_summary.csv",
                "paper_interpretation": "canonical anchor recovered as top-ranked path",
            }
        )

    profile = _read("profile_joint_trmbid_recovery_summary.csv")
    selected = profile[
        (
            profile["path_label"].isin(
                [
                    "bp_like_temperature_vapor_normalization",
                    "thermal_profile_temperature_energy_balance",
                ]
            )
        )
    ]
    for _, record in selected.iterrows():
        rows.append(
            {
                "evidence_axis": "profile_path_recovery",
                "benchmark_family": record["benchmark"],
                "method_or_path": record["path_label"],
                "n_cases_or_records": int(record["n_cases_with_path"]),
                "top1_rate": float(record["top1_rate"]),
                "top3_rate": float(record["top3_rate"]),
                "success_rate": np.nan,
                "direct_full_eo_iterations": np.nan,
                "path_warm_full_eo_iterations": np.nan,
                "iteration_reduction_factor": np.nan,
                "source_file": "profile_joint_trmbid_recovery_summary.csv",
                "paper_interpretation": "structured profile path recovered by joint group T/R/M optimization",
            }
        )


def _append_perturbation_rows(rows: list[dict]) -> None:
    low_dim = _read("joint_trmbid_perturbation_improvement.csv")
    max_low_level = float(low_dim["perturbation_level"].max())
    for _, record in low_dim[low_dim["perturbation_level"] == max_low_level].iterrows():
        rows.append(
            {
                "evidence_axis": "perturbation_warm_start",
                "benchmark_family": record["family"],
                "method_or_path": "low_dimensional_joint_TRM_path",
                "n_cases_or_records": np.nan,
                "top1_rate": np.nan,
                "top3_rate": np.nan,
                "success_rate": float(record["joint_path_warm_success_rate"]),
                "direct_full_eo_iterations": float(record["direct_full_eo_mean_iterations"]),
                "path_warm_full_eo_iterations": float(record["joint_path_warm_mean_iterations"]),
                "iteration_reduction_factor": float(record["iteration_reduction_factor"]),
                "source_file": "joint_trmbid_perturbation_improvement.csv",
                "paper_interpretation": f"warm-start benefit at perturbation level {max_low_level:g}",
            }
        )

    profile = _read("profile_joint_trmbid_perturbation_improvement.csv")
    max_profile_level = float(profile["perturbation_level"].max())
    selected = profile[profile["perturbation_level"] == max_profile_level].copy()
    selected = selected[
        selected["warm_method"].isin(
            [
                "top1_profile_joint_path_warm_full_eo",
                "best_bp_like_profile_joint_path_warm_full_eo",
            ]
        )
    ]
    for _, record in selected.iterrows():
        rows.append(
            {
                "evidence_axis": "profile_perturbation_warm_start",
                "benchmark_family": record["benchmark"],
                "method_or_path": record["warm_method"].replace("_profile_joint_path_warm_full_eo", ""),
                "n_cases_or_records": np.nan,
                "top1_rate": np.nan,
                "top3_rate": np.nan,
                "success_rate": float(record["warm_success_rate"]),
                "direct_full_eo_iterations": float(record["direct_full_eo_mean_iterations"]),
                "path_warm_full_eo_iterations": float(record["warm_full_eo_mean_iterations"]),
                "iteration_reduction_factor": float(record["iteration_reduction_factor"]),
                "source_file": "profile_joint_trmbid_perturbation_improvement.csv",
                "paper_interpretation": f"profile warm-start benefit at perturbation level {max_profile_level:g}",
            }
        )


def _append_ablation_rows(rows: list[dict]) -> None:
    ablation = _read("phase2_ablation_summary.csv")
    selected = ablation[
        (
            (ablation["ablation"] == "structure_only_scoring")
            & ablation["path_label"].isin(
                [
                    "bp_like_temperature_vapor_normalization",
                    "thermal_profile_temperature_energy_balance",
                    "conversion_kinetic",
                ]
            )
        )
        | ((ablation["ablation"] == "physics_constrained") & (ablation["path_label"] == "bp_like_temperature_vapor_normalization"))
    ]
    for _, record in selected.iterrows():
        cases_with_path = record.get("cases_with_path")
        if pd.isna(cases_with_path):
            cases_with_path = 0
        rows.append(
            {
                "evidence_axis": "ablation",
                "benchmark_family": record["benchmark"],
                "method_or_path": f"{record['ablation']}::{record['path_label']}",
                "n_cases_or_records": int(record["n_cases"]),
                "top1_rate": float(record["top1_rate"]) if not pd.isna(record["top1_rate"]) else np.nan,
                "top3_rate": float(record["top3_rate"]) if not pd.isna(record["top3_rate"]) else np.nan,
                "success_rate": float(cases_with_path) / float(record["n_cases"]) if float(record["n_cases"]) > 0 else np.nan,
                "direct_full_eo_iterations": np.nan,
                "path_warm_full_eo_iterations": np.nan,
                "iteration_reduction_factor": np.nan,
                "source_file": "phase2_ablation_summary.csv",
                "paper_interpretation": "physics-aware terms change rank/recovery relative to structure-only scoring",
            }
        )


def _claim_rows(matrix: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    rr_flash = matrix[(matrix["evidence_axis"] == "canonical_path_recovery") & (matrix["benchmark_family"] == "flash")]
    profile_recovery = matrix[matrix["evidence_axis"] == "profile_path_recovery"]
    perturb = matrix[matrix["evidence_axis"].str.contains("perturbation")]
    low_dim_perturb = perturb[perturb["evidence_axis"] == "perturbation_warm_start"]
    profile_perturb = perturb[perturb["evidence_axis"] == "profile_perturbation_warm_start"]
    ablation = matrix[matrix["evidence_axis"] == "ablation"]
    rows.append(
        {
            "claim_id": "C1",
            "claim": "The optimizer recovers canonical RR/BP-like and profile-path archetypes as high-ranking paths.",
            "support": (
                f"Flash RR-equivalent top1={rr_flash['top1_rate'].iloc[0]:.3f}; "
                f"profile recovery rows={len(profile_recovery)}, min top3={profile_recovery['top3_rate'].min():.3f}."
            ),
            "residual_risk": "Profile groups are identified from generated profile structure in the current suite; arbitrary metadata-free profile partitioning remains future work.",
        }
    )
    profile_top1 = profile_perturb[profile_perturb["method_or_path"] == "top1"]
    rows.append(
        {
            "claim_id": "C2",
            "claim": "Discovered paths provide useful downstream warm starts under representative perturbations.",
            "support": (
                f"Low-dimensional blocks: mean reduction factor at max perturbation="
                f"{low_dim_perturb['iteration_reduction_factor'].mean():.2f}; "
                f"profile top-1 blocks: mean reduction factor at max perturbation="
                f"{profile_top1['iteration_reduction_factor'].mean():.2f}."
            ),
            "residual_risk": "Direct full EO also converges in these controlled cases, so the current evidence is convergence effort, not success/failure separation.",
        }
    )
    rows.append(
        {
            "claim_id": "C3",
            "claim": "Functional-role constraints and role-aware terms are necessary, not cosmetic.",
            "support": (
                f"Ablation rows={len(ablation)}; structure-only misses or demotes accepted paths in R1/R2/RSS summaries."
            ),
            "residual_risk": "Ablation is representative and should be expanded when imported process graphs are added.",
        }
    )
    rows.append(
        {
            "claim_id": "C4",
            "claim": "The present code is a conference-paper prototype, not the final industrial flowsheet solver.",
            "support": "T/R/M are optimized jointly and block structure is attached after selection, with SCC size represented by proxy costs in the MILP. Execution metadata and warm-start values are post-selection records, not parts of P.",
            "residual_risk": "Exact SCC/block linearization and plant-scale imported EO blocks remain extensions.",
        }
    )
    return pd.DataFrame(rows)


def _plot_evidence(matrix: pd.DataFrame) -> Path:
    recovery = matrix[matrix["evidence_axis"].isin(["canonical_path_recovery", "profile_path_recovery"])].copy()
    recovery["top3_display"] = recovery["top3_rate"].fillna(recovery["top1_rate"])
    perturb = matrix[matrix["evidence_axis"].str.contains("perturbation")].copy()

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.0, 3.0), gridspec_kw={"width_ratios": [1.0, 1.25]})

    rec_labels = recovery["benchmark_family"] + "\n" + recovery["method_or_path"].str.replace("_", " ", regex=False)
    rec_y = np.arange(len(recovery))
    ax0.barh(rec_y - 0.13, recovery["top1_rate"], height=0.24, color="#4C78A8", label="Top-1")
    ax0.barh(rec_y + 0.13, recovery["top3_display"], height=0.24, color="#A0CBE8", label="Top-3")
    ax0.set_yticks(rec_y)
    ax0.set_yticklabels(rec_labels, fontsize=6)
    ax0.set_xlim(0, 1.05)
    ax0.set_xlabel("Recovery rate", fontsize=8)
    ax0.tick_params(axis="x", labelsize=7)
    ax0.grid(axis="x", color="#E5E8EB", linewidth=0.8)
    ax0.set_axisbelow(True)
    ax0.set_title("Path recovery", fontsize=9, fontweight="bold")
    ax0.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(0.0, 1.06), ncol=2)

    pert_labels = perturb["benchmark_family"] + "\n" + perturb["method_or_path"].str.replace("_", " ", regex=False)
    colors = np.where(perturb["evidence_axis"] == "profile_perturbation_warm_start", "#59A14F", "#F28E2B")
    ax1.barh(np.arange(len(perturb)), perturb["iteration_reduction_factor"], color=colors)
    ax1.axvline(1.0, color="#333333", linewidth=0.8)
    ax1.set_yticks(np.arange(len(perturb)))
    ax1.set_yticklabels(pert_labels, fontsize=6)
    ax1.set_xlabel("Full EO iteration reduction", fontsize=8)
    ax1.tick_params(axis="x", labelsize=7)
    ax1.grid(axis="x", color="#E5E8EB", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.set_title("Perturbation warm starts", fontsize=9, fontweight="bold")

    for ax in (ax0, ax1):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=2.5)
    output = FIG_DIR / "final_conference_evidence_matrix.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    ensure_result_dirs()
    rows: list[dict] = []
    _append_recovery_rows(rows)
    _append_perturbation_rows(rows)
    _append_ablation_rows(rows)
    matrix = pd.DataFrame(rows)
    claims = _claim_rows(matrix)

    matrix_output = SOLVE_DIR / "final_conference_comparison_matrix.csv"
    claims_output = SOLVE_DIR / "final_conference_claim_evidence.csv"
    matrix.to_csv(matrix_output, index=False)
    claims.to_csv(claims_output, index=False)
    figure_output = _plot_evidence(matrix)
    print(f"Wrote {matrix_output}")
    print(f"Wrote {claims_output}")
    print(f"Wrote {figure_output}")
    print(matrix.to_string(index=False))
    print(claims.to_string(index=False))


if __name__ == "__main__":
    main()
