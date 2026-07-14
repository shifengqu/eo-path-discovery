from __future__ import annotations

from src.core import EquationSystem, SolutionPath
from src.discovery.assignment_search import search_assignment
from src.discovery.path_scoring import score_path
from src.discovery.profile_candidate_generation import generate_profile_candidate_pairs
from src.discovery.structured_block_analysis import classify_internal_blocks
from src.graph.block_analysis import analyze_blocks
from src.graph.dependency_graph import build_dependency_graph


def _profile_execution_metadata(system: EquationSystem, T: list[str]) -> dict:
    defaults = system.default_initial_values()
    profile_kind = system.variable(T[0]).kind if T else "unknown"
    return {
        "outer_initial_values": {name: defaults[name] for name in T},
        "inner_seed": "system_default_values",
        "outer_solver": "bounded_least_squares",
        "profile_kind": profile_kind,
        "profile_seed": "linear_profile" if profile_kind == "temperature" else "system_default_profile",
        "inner_residual_tol": float(system.metadata.get("path_inner_residual_tol", 1e-7)),
        "outer_residual_tol": float(system.metadata.get("path_outer_residual_tol", 1e-7)),
        "outer_residual_inexact_inner_tol": float(system.metadata.get("path_inexact_inner_tol", 1e-2)),
    }


def discover_profile_paths(
    system: EquationSystem,
    top_k: int = 20,
    scoring_mode: str = "full",
    max_pairs: int = 24,
    include_composition_controls: bool = True,
    allow_small_blocks: bool = True,
    small_block_threshold: int = 5,
) -> list[SolutionPath]:
    pairs = generate_profile_candidate_pairs(
        system,
        max_pairs=max_pairs,
        include_composition_controls=include_composition_controls,
    )
    paths: list[SolutionPath] = []
    all_variables = system.get_variable_names()
    for variable_group, residual_group in pairs:
        T = list(variable_group.members)
        R = list(residual_group.members)
        if len(T) != len(R):
            continue
        assignment_result = search_assignment(
            system,
            T,
            R,
            mode="weighted" if scoring_mode != "structure_only" else "structure_only",
        )
        if not assignment_result["success"]:
            continue
        assignment = assignment_result["assignment"]
        internal_variables = [name for name in all_variables if name not in set(T)]
        dependency_graph = build_dependency_graph(system, assignment, outer_variables=T, internal_variables=internal_variables)
        block_metrics = analyze_blocks(dependency_graph, assignment, small_block_threshold=small_block_threshold)
        if not allow_small_blocks and block_metrics["max_inner_block_size"] > 1:
            continue
        diagnostics = dict(assignment_result["diagnostics"])
        diagnostics.update(
            {
                "T_group": variable_group.name,
                "R_group": residual_group.name,
                "T_group_role": variable_group.role,
                "R_group_role": residual_group.role,
                "is_structured_profile": True,
                "max_inner_block_size": block_metrics["max_inner_block_size"],
                "num_blocks": block_metrics["num_blocks"],
                "singleton_ratio": block_metrics["singleton_ratio"],
                "num_small_blocks": block_metrics["num_small_blocks"],
                "block_sizes": block_metrics["block_sizes"],
                "path_class": block_metrics["path_class"],
            }
        )
        path = SolutionPath(
            T=T,
            R=R,
            M=assignment,
            B=block_metrics["blocks"],
            execution=_profile_execution_metadata(system, T),
            diagnostics=diagnostics,
        )
        path.diagnostics.update(classify_internal_blocks(system, path, block_metrics))
        path.scores = score_path(system, path, scoring_mode=scoring_mode)
        paths.append(path)

    paths.sort(
        key=lambda path: (
            -path.scores["total_score"],
            path.max_inner_block_size(),
            ",".join(path.T),
            ",".join(path.R),
        )
    )
    return paths[:top_k]
