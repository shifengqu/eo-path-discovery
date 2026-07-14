from __future__ import annotations

import numpy as np

from src.discovery.constrained_path_optimization import optimize_paths_joint_binary
from src.discovery.path_probing import probe_path, probe_rerank_paths
from src.models.flash_constant_k import build_constant_k_flash
from src.models.recycle_blocks import build_reactor_separator_recycle_block
from src.solvers.outer_solver import solve_path


def _rss_system():
    return build_reactor_separator_recycle_block(
        feed_A=100.0,
        feed_B=130.0,
        conversion=0.45,
        recycle_fraction=0.50,
        liquid_composition=(0.45, 0.45, 0.10),
        obfuscate=False,
    )


def test_probe_is_deterministic_and_attaches_metrics():
    system = _rss_system()
    paths = optimize_paths_joint_binary(system, top_k=3, max_outer_dim=1, max_iterations=120)
    first = probe_path(system, paths[0])
    second = probe_path(system, paths[0])
    assert first == second
    reranked = probe_rerank_paths(system, paths)
    for rank, path in enumerate(reranked, start=1):
        assert path.diagnostics["probe_rank"] == rank
        assert "probe_original_rank" in path.diagnostics
        assert "probe_score" in path.diagnostics


def test_probe_top1_rss_path_executes_from_random_starts():
    system = _rss_system()
    paths = optimize_paths_joint_binary(system, top_k=3, max_outer_dim=1, max_iterations=120)
    top = probe_rerank_paths(system, paths)[0]
    rng = np.random.default_rng(321)
    for _ in range(3):
        start = {}
        for name in system.get_variable_names():
            variable = system.variable(name)
            lo, hi = variable.bounds
            lo = 0.0 if lo is None else float(lo)
            hi = (2.0 * abs(variable.scale) if variable.scale else 10.0) if hi is None else float(hi)
            start[name] = float(rng.uniform(lo, hi))
        result = solve_path(system, top, initial_values=start, max_nfev=300, enable_grid_search=True)
        assert result["success"], result.get("failure_reason")


def test_probe_covers_one_and_multi_dimensional_paths_but_not_profiles():
    system = build_constant_k_flash(
        z=[0.4, 0.4, 0.2],
        K=[2.2, 0.9, 0.4],
        formulation="both_norm_drop_last_balance",
    )
    paths = optimize_paths_joint_binary(system, top_k=2, max_outer_dim=1, max_iterations=60)
    assert paths
    metrics = probe_path(system, paths[0])
    assert metrics["probed"] is True

    multi = optimize_paths_joint_binary(
        _rss_system(), top_k=1, max_outer_dim=2, min_outer_dim=2, max_iterations=30
    )
    assert multi
    multi_metrics = probe_path(_rss_system(), multi[0])
    assert multi_metrics["probed"] is True
    assert "probe_axis_bracket_fraction" in multi_metrics

    class FakeProfilePath:
        T = ["a", "b"]
        R = ["r1", "r2"]
        diagnostics = {"is_structured_profile": True}

    fake = FakeProfilePath()
    neutral = probe_path(system, fake)  # type: ignore[arg-type]
    assert neutral["probed"] is False
    assert neutral["probe_score"] == 0.0
