from __future__ import annotations

import numpy as np

from src.discovery.constrained_path_optimization import optimize_paths_joint_binary
from src.models.level1_executable_blocks import level1_executable_block_builders
from src.solvers.full_eo_solver import solve_full_eo
from src.solvers.outer_solver import solve_path


def _perturbed_initial_values(system, rng: np.random.Generator) -> dict[str, float]:
    values: dict[str, float] = {}
    for variable in system.variables:
        lo, hi = variable.bounds
        if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
            lower = float(lo)
            upper = float(hi)
            span = upper - lower
            margin = max(1e-10, 1e-6 * span)
            values[variable.name] = float(rng.uniform(lower + margin, upper - margin))
        else:
            values[variable.name] = float(variable.initial_value if variable.initial_value is not None else 1.0)
    return values


def test_level1_binary_paths_execute_and_warm_start_full_eo():
    rng = np.random.default_rng(2027)
    for builder in level1_executable_block_builders().values():
        for obfuscate in [False, True]:
            system = builder(obfuscate=obfuscate)
            paths = optimize_paths_joint_binary(system, top_k=1, max_outer_dim=1)
            assert paths
            path = paths[0]
            initial_values = _perturbed_initial_values(system, rng)
            path_result = solve_path(system, path, initial_values=initial_values, max_nfev=80, enable_grid_search=True)
            assert path_result["success"]
            assert path_result["inner_solves"] <= 20
            warm_full = solve_full_eo(system, path_result["values"], max_nfev=80)
            assert warm_full["success"]
            assert warm_full["iterations"] <= 3
