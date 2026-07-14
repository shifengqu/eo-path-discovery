from __future__ import annotations

from collections.abc import Iterable

import networkx as nx

from src.core import EquationSystem


def get_incidence_edges(
    system: EquationSystem,
    equation_names: Iterable[str] | None = None,
    variable_names: Iterable[str] | None = None,
) -> list[tuple[str, str]]:
    equations = set(equation_names) if equation_names is not None else set(system.get_equation_names())
    variables = set(variable_names) if variable_names is not None else set(system.get_variable_names())
    edges: list[tuple[str, str]] = []
    for equation_name in equations:
        equation = system.equation(equation_name)
        for variable_name in equation.variables:
            if variable_name in variables:
                edges.append((equation_name, variable_name))
    return sorted(edges)


def build_bipartite_incidence_graph(
    system: EquationSystem,
    equation_names: Iterable[str] | None = None,
    variable_names: Iterable[str] | None = None,
) -> nx.Graph:
    equations = list(equation_names) if equation_names is not None else system.get_equation_names()
    variables = list(variable_names) if variable_names is not None else system.get_variable_names()
    graph = nx.Graph()
    graph.add_nodes_from([f"eq:{name}" for name in equations], bipartite=0)
    graph.add_nodes_from([f"var:{name}" for name in variables], bipartite=1)
    for equation_name, variable_name in get_incidence_edges(system, equations, variables):
        graph.add_edge(f"eq:{equation_name}", f"var:{variable_name}")
    return graph

