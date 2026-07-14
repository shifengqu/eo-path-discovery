from __future__ import annotations

import networkx as nx

from src.core import BlockInfo


def _path_class(max_size: int, small_block_threshold: int) -> str:
    if max_size <= 1:
        return "A"
    if max_size <= small_block_threshold:
        return "B"
    if max_size <= 2 * small_block_threshold:
        return "C"
    return "D"


def analyze_blocks(
    dependency_graph: nx.DiGraph,
    assignment: dict[str, str] | None = None,
    small_block_threshold: int = 5,
) -> dict:
    sccs = list(nx.strongly_connected_components(dependency_graph))
    sccs = sorted((sorted(component) for component in sccs), key=lambda names: (len(names), names))
    var_to_equations: dict[str, list[str]] = {}
    for equation, variable in (assignment or {}).items():
        var_to_equations.setdefault(variable, []).append(equation)
    blocks: list[BlockInfo] = []
    for block_id, variables in enumerate(sccs):
        equations: list[str] = []
        for variable in variables:
            equations.extend(var_to_equations.get(variable, []))
        size = len(variables)
        if size <= 1:
            kind = "singleton"
        elif size <= small_block_threshold:
            kind = "small"
        elif size <= 2 * small_block_threshold:
            kind = "medium"
        else:
            kind = "large"
        blocks.append(
            BlockInfo(
                block_id=block_id,
                variables=variables,
                size=size,
                equations=sorted(equations),
                kind=kind,
            )
        )
    block_sizes = [block.size for block in blocks]
    max_size = max(block_sizes, default=0)
    num_blocks = len(blocks)
    singleton_ratio = (sum(1 for size in block_sizes if size == 1) / num_blocks) if num_blocks else 1.0
    num_small_blocks = sum(1 for size in block_sizes if 1 < size <= small_block_threshold)
    return {
        "blocks": blocks,
        "max_inner_block_size": max_size,
        "num_blocks": num_blocks,
        "singleton_ratio": singleton_ratio,
        "num_small_blocks": num_small_blocks,
        "block_sizes": block_sizes,
        "path_class": _path_class(max_size, small_block_threshold),
    }

