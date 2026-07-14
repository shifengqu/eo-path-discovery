from __future__ import annotations

from src.core import EquationSystem, SolutionPath
from src.discovery.assignment_search import search_assignment
from src.discovery.candidate_generation import (
    enumerate_candidate_sets,
    generate_closure_candidates,
    generate_coordination_candidates,
)
from src.discovery.path_scoring import score_path
from src.discovery.role_inference import infer_roles
from src.graph.block_analysis import analyze_blocks
from src.graph.dependency_graph import build_dependency_graph


def _execution_metadata(system: EquationSystem, T: list[str]) -> dict:
    defaults = system.default_initial_values()
    return {
        "outer_initial_values": {name: defaults[name] for name in T},
        "inner_seed": "system_default_values",
        "outer_solver": "brentq_then_bounded_least_squares" if len(T) == 1 else "bounded_least_squares",
    }


def discover_paths(
    system: EquationSystem,
    max_outer_dim: int = 1,
    top_k: int = 20,
    scoring_mode: str = "full",
    candidate_pool_size: int = 50,
    allow_small_blocks: bool = True,
    small_block_threshold: int = 5,
) -> list[SolutionPath]:
    physics_aware_candidates = scoring_mode != "structure_only"
    roles = infer_roles(system)
    variable_candidates = generate_coordination_candidates(
        system, candidate_pool_size, physics_aware=physics_aware_candidates, roles=roles
    )
    residual_candidates = generate_closure_candidates(
        system, candidate_pool_size, physics_aware=physics_aware_candidates, roles=roles
    )
    T_sets = enumerate_candidate_sets(variable_candidates, max_outer_dim)
    R_sets = enumerate_candidate_sets(residual_candidates, max_outer_dim)
    paths: list[SolutionPath] = []
    all_variables = system.get_variable_names()

    for T_tuple in T_sets:
        T = list(T_tuple)
        for R_tuple in R_sets:
            R = list(R_tuple)
            if len(T) != len(R):
                continue
            assignment_result = search_assignment(
                system,
                T,
                R,
                mode="weighted" if scoring_mode != "structure_only" else "structure_only",
                roles=roles,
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
                    "max_inner_block_size": block_metrics["max_inner_block_size"],
                    "num_blocks": block_metrics["num_blocks"],
                    "singleton_ratio": block_metrics["singleton_ratio"],
                    "num_small_blocks": block_metrics["num_small_blocks"],
                    "block_sizes": block_metrics["block_sizes"],
                    "path_class": block_metrics["path_class"],
                }
            )
            if block_metrics["path_class"] == "D":
                diagnostics["large_inner_block"] = True
            path = SolutionPath(
                T=T,
                R=R,
                M=assignment,
                B=block_metrics["blocks"],
                execution=_execution_metadata(system, T),
                diagnostics=diagnostics,
            )
            path.scores = score_path(system, path, scoring_mode=scoring_mode, roles=roles)
            paths.append(path)

    variable_position = {name: i for i, name in enumerate(system.get_variable_names())}
    equation_position = {name: i for i, name in enumerate(system.get_equation_names())}
    paths.sort(
        key=lambda path: (
            -path.scores["total_score"],
            path.outer_dim(),
            path.max_inner_block_size(),
            tuple(sorted(variable_position[name] for name in path.T)),
            tuple(sorted(equation_position[name] for name in path.R)),
        )
    )
    return paths[:top_k]
