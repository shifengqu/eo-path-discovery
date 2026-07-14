from __future__ import annotations

from collections.abc import Iterable

import networkx as nx

from src.core import EquationSystem


def build_dependency_graph(
    system: EquationSystem,
    assignment: dict[str, str],
    outer_variables: Iterable[str] | None = None,
    internal_variables: Iterable[str] | None = None,
) -> nx.DiGraph:
    outer = set(outer_variables or [])
    internal = set(internal_variables or assignment.values())
    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(internal))
    for equation_name, solved_variable in assignment.items():
        if solved_variable in outer or solved_variable not in internal:
            continue
        equation = system.equation(equation_name)
        for dependency in equation.variables:
            if dependency != solved_variable and dependency in internal and dependency not in outer:
                graph.add_edge(dependency, solved_variable, equation=equation_name)
    return graph

