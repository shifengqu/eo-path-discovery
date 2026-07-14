from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import ensure_result_dirs, json_dumps
from src.discovery.constrained_path_optimization import optimize_paths_joint_binary
from src.discovery.role_inference import infer_roles
from src.models.level1_executable_blocks import level1_executable_block_builders


EXPECTED_PATHS = {
    "heat_exchanger": ("Q", "heat_transfer_closure"),
    "cstr": ("X", "arrhenius_rate_law"),
    "pressure_flow": ("F", "valve_pressure_flow"),
    "specification": ("reflux_ratio", "purity_specification"),
}

PALETTE = {
    "ink": "#20242A",
    "muted": "#68707D",
    "grid": "#FFFFFF",
    "empty": "#F3F5F7",
    "edge": "#CBD2D9",
    "incidence": "#334E68",
    "accent": "#C44E52",
    "accent_light": "#F8E7E8",
}

ADJACENCY_CMAP = ListedColormap([PALETTE["empty"], PALETTE["incidence"]])


def _configure_matplotlib() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": PALETTE["edge"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _mapped_expected(system, variable_name: str, equation_name: str) -> tuple[str, str]:
    variable_map = system.metadata.get("variable_name_map", {})
    equation_map = system.metadata.get("equation_name_map", {})
    return variable_map.get(variable_name, variable_name), equation_map.get(equation_name, equation_name)


def _roles_for_names(role_result, names: list[str], object_type: str) -> dict[str, list[str]]:
    records: dict[str, list[str]] = {}
    for name in names:
        if object_type == "variable":
            records[name] = sorted(role_result.variable_roles.get(name, set()))
        else:
            records[name] = sorted(role_result.equation_roles.get(name, set()))
    return records


def _pretty_label(name: str, *, max_line: int = 11) -> str:
    if len(name) <= max_line:
        return name
    parts = name.split("_")
    lines: list[str] = []
    current = ""
    for part in parts:
        candidate = part if not current else f"{current}_{part}"
        if len(candidate) <= max_line:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = part
    if current:
        lines.append(current)
    return "\n".join(lines)


def _short_join(names: list[str]) -> str:
    return ", ".join(_pretty_label(name, max_line=16).replace("\n", "_") for name in names)


def _incidence_subset(system, equations: list[str], variables: list[str]) -> np.ndarray:
    variable_position = {name: index for index, name in enumerate(variables)}
    matrix = np.zeros((len(equations), len(variables)), dtype=int)
    for row, equation_name in enumerate(equations):
        for variable_name in system.equation(equation_name).variables:
            if variable_name in variable_position:
                matrix[row, variable_position[variable_name]] = 1
    return matrix


def _style_selected_ticklabels(ax, rows: list[str], columns: list[str], selected_rows: set[str], selected_columns: set[str]) -> None:
    for label, name in zip(ax.get_xticklabels(), columns):
        if name in selected_columns:
            label.set_color(PALETTE["accent"])
            label.set_fontweight("bold")
    for label, name in zip(ax.get_yticklabels(), rows):
        if name in selected_rows:
            label.set_color(PALETTE["accent"])
            label.set_fontweight("bold")


def _plot_matrix(
    ax,
    matrix: np.ndarray,
    rows: list[str],
    columns: list[str],
    title: str,
    *,
    panel_label: str,
    selected_rows: set[str] | None = None,
    selected_columns: set[str] | None = None,
) -> None:
    selected_rows = selected_rows or set()
    selected_columns = selected_columns or set()
    ax.imshow(matrix, cmap=ADJACENCY_CMAP, interpolation="nearest", aspect="auto", vmin=0, vmax=1)
    ax.set_title(title, fontsize=8.5, fontweight="bold", pad=8)
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels([_pretty_label(name) for name in columns], rotation=90, fontsize=6, ha="center")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([_pretty_label(name) for name in rows], fontsize=6)
    ax.set_xticks(np.arange(-0.5, len(columns), 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1.0), minor=True)
    ax.grid(which="minor", color=PALETTE["grid"], linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", which="major", length=0, pad=2)
    ax.set_xlabel("Variables", fontsize=7.5, labelpad=5, color=PALETTE["muted"])
    ax.set_ylabel("Equations", fontsize=7.5, labelpad=5, color=PALETTE["muted"])
    _style_selected_ticklabels(ax, rows, columns, selected_rows, selected_columns)

    for column in selected_columns:
        if column not in columns:
            continue
        index = columns.index(column)
        ax.axvspan(index - 0.5, index + 0.5, color=PALETTE["accent_light"], alpha=0.75, zorder=0)
        ax.add_patch(
            Rectangle(
                (index - 0.5, -0.5),
                1.0,
                len(rows),
                fill=False,
                edgecolor=PALETTE["accent"],
                linewidth=1.4,
                clip_on=False,
            )
        )
    for row in selected_rows:
        if row not in rows:
            continue
        index = rows.index(row)
        ax.axhspan(index - 0.5, index + 0.5, color=PALETTE["accent_light"], alpha=0.75, zorder=0)
        ax.add_patch(
            Rectangle(
                (-0.5, index - 0.5),
                len(columns),
                1.0,
                fill=False,
                edgecolor=PALETTE["accent"],
                linewidth=1.4,
                clip_on=False,
            )
        )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(PALETTE["edge"])
        spine.set_linewidth(0.7)
    ax.text(
        0.02,
        0.98,
        panel_label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="top",
        ha="left",
        color=PALETTE["ink"],
        bbox={"facecolor": "white", "edgecolor": "none", "boxstyle": "round,pad=0.12", "alpha": 0.85},
    )


def _save_adjacency_figure(system, block_name: str, variant: str, T: list[str], R: list[str]) -> Path:
    all_variables = system.get_variable_names()
    all_equations = system.get_equation_names()
    inner_variables = [name for name in all_variables if name not in set(T)]
    inner_equations = [name for name in all_equations if name not in set(R)]
    full_matrix = _incidence_subset(system, all_equations, all_variables)
    inner_matrix = _incidence_subset(system, inner_equations, inner_variables)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25), constrained_layout=True)
    _plot_matrix(
        axes[0],
        full_matrix,
        all_equations,
        all_variables,
        "Full EO block",
        panel_label="a",
        selected_rows=set(R),
        selected_columns=set(T),
    )
    _plot_matrix(
        axes[1],
        inner_matrix,
        inner_equations,
        inner_variables,
        "Inner block after T/R selection",
        panel_label="b",
    )
    title = block_name.replace("_", " ").title()
    fig.suptitle(f"{title} ({variant})", fontsize=9.5, fontweight="bold", y=1.04)
    fig.text(
        0.5,
        0.99,
        f"Selected T: {_short_join(T)}   |   Closure R: {_short_join(R)}",
        ha="center",
        va="top",
        fontsize=7,
        color=PALETTE["accent"],
    )
    output = ROOT / "results" / "figures" / f"level1_binary_{block_name}_{variant}_adjacency.png"
    fig.savefig(output, dpi=450, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    _configure_matplotlib()
    ensure_result_dirs()
    path_rows: list[dict] = []
    role_rows: list[dict] = []
    objective_rows: list[dict] = []
    figure_rows: list[dict] = []

    for block_name, builder in level1_executable_block_builders().items():
        for variant, obfuscate in [("semantic", False), ("neutral", True)]:
            system = builder(obfuscate=obfuscate)
            roles = infer_roles(system)
            expected_T, expected_R = _mapped_expected(system, *EXPECTED_PATHS[block_name])
            paths = optimize_paths_joint_binary(system, top_k=3, max_outer_dim=1)
            for record in roles.to_records():
                role_rows.append({"block": block_name, "variant": variant, **record})

            for rank, path in enumerate(paths, start=1):
                binary_terms = dict(path.diagnostics.get("binary_objective_terms", {}))
                posthoc_terms = dict(path.diagnostics.get("optimization_objective_terms", {}))
                expected_match = path.T == [expected_T] and path.R == [expected_R]
                path_rows.append(
                    {
                        "block": block_name,
                        "variant": variant,
                        "rank": rank,
                        "T": json_dumps(path.T),
                        "R": json_dumps(path.R),
                        "expected_T": expected_T,
                        "expected_R": expected_R,
                        "expected_match": expected_match,
                        "T_roles": json_dumps(_roles_for_names(roles, path.T, "variable")),
                        "R_roles": json_dumps(_roles_for_names(roles, path.R, "equation")),
                        "selection_method": path.diagnostics.get("selection_method"),
                        "binary_selection_objective": path.diagnostics.get("binary_selection_objective"),
                        "posthoc_optimization_objective": path.diagnostics.get("optimization_objective"),
                        "matching_success": bool(path.diagnostics.get("matching_success", False)),
                        "square_inner_system": bool(path.diagnostics.get("square_inner_system", False)),
                        "max_inner_block_size": path.diagnostics.get("max_inner_block_size"),
                        "path_class": path.path_class(),
                        "binary_iteration": path.diagnostics.get("binary_iteration"),
                        "binary_infeasible_selection_count_before": path.diagnostics.get("binary_infeasible_selection_count_before"),
                    }
                )
                for term_name, value in binary_terms.items():
                    objective_rows.append(
                        {
                            "block": block_name,
                            "variant": variant,
                            "rank": rank,
                            "objective_family": "binary_selection",
                            "term": term_name,
                            "value": value,
                        }
                    )
                for term_name, value in posthoc_terms.items():
                    objective_rows.append(
                        {
                            "block": block_name,
                            "variant": variant,
                            "rank": rank,
                            "objective_family": "posthoc_path",
                            "term": term_name,
                            "value": value,
                        }
                    )
            if paths:
                figure_path = _save_adjacency_figure(system, block_name, variant, paths[0].T, paths[0].R)
                figure_rows.append(
                    {
                        "block": block_name,
                        "variant": variant,
                        "figure": str(figure_path),
                        "figure_svg": str(figure_path.with_suffix(".svg")),
                        "figure_pdf": str(figure_path.with_suffix(".pdf")),
                    }
                )

    path_df = pd.DataFrame(path_rows)
    role_df = pd.DataFrame(role_rows)
    objective_df = pd.DataFrame(objective_rows)
    figure_df = pd.DataFrame(figure_rows)

    path_output = ROOT / "results" / "paths" / "level1_binary_path_selection_paths.csv"
    role_output = ROOT / "results" / "logs" / "level1_binary_path_selection_roles.csv"
    objective_output = ROOT / "results" / "logs" / "level1_binary_path_selection_objective_terms.csv"
    figure_output = ROOT / "results" / "logs" / "level1_binary_path_selection_figures.csv"
    summary_output = ROOT / "results" / "solve_results" / "level1_binary_path_selection_summary.csv"

    path_df.to_csv(path_output, index=False)
    role_df.to_csv(role_output, index=False)
    objective_df.to_csv(objective_output, index=False)
    figure_df.to_csv(figure_output, index=False)

    top1 = path_df[path_df["rank"] == 1].copy()
    summary_df = (
        top1.groupby("variant")
        .agg(
            n_blocks=("block", "count"),
            top1_expected_match_rate=("expected_match", "mean"),
            mean_binary_objective=("binary_selection_objective", "mean"),
            mean_max_inner_block_size=("max_inner_block_size", "mean"),
        )
        .reset_index()
    )
    summary_df.to_csv(summary_output, index=False)

    print(f"Wrote {path_output}")
    print(f"Wrote {summary_output}")
    print(f"Wrote {role_output}")
    print(f"Wrote {objective_output}")
    print(f"Wrote {figure_output}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
