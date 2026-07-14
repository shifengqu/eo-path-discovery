from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.core import EquationBlock, SolutionPath
from src.discovery.constrained_path_optimization import (
    optimize_paths_constrained,
    optimize_paths_joint_trmbid,
    optimize_profile_paths_constrained,
    optimize_profile_paths_joint_trmbid,
)
from src.discovery.path_discovery import discover_paths
from src.discovery.profile_path_discovery import discover_profile_paths


DiscoveryMode = Literal["standard", "profile", "constrained", "constrained_profile", "joint_trmbid", "profile_joint_trmbid"]


@dataclass(frozen=True)
class DiscoveryConfig:
    """Configuration for block-level path discovery.

    The default mode is the remediated joint T/R/M MILP; "standard" remains as
    the legacy heuristic baseline for ablation comparisons.
    """

    mode: DiscoveryMode = "joint_trmbid"
    top_k: int = 20
    max_outer_dim: int = 1
    scoring_mode: str = "full"
    candidate_pool_size: int = 50
    max_pairs: int = 24
    include_composition_controls: bool = True
    allow_small_blocks: bool = True
    small_block_threshold: int = 5


class PathDiscoveryEngine:
    """Block-level facade for path discovery algorithms."""

    def discover_paths(self, block: EquationBlock, config: DiscoveryConfig | None = None) -> list[SolutionPath]:
        cfg = config or DiscoveryConfig()
        if cfg.mode == "standard":
            return discover_paths(
                block,
                max_outer_dim=cfg.max_outer_dim,
                top_k=cfg.top_k,
                scoring_mode=cfg.scoring_mode,
                candidate_pool_size=cfg.candidate_pool_size,
                allow_small_blocks=cfg.allow_small_blocks,
                small_block_threshold=cfg.small_block_threshold,
            )
        if cfg.mode == "profile":
            return discover_profile_paths(
                block,
                top_k=cfg.top_k,
                scoring_mode=cfg.scoring_mode,
                max_pairs=cfg.max_pairs,
                include_composition_controls=cfg.include_composition_controls,
                allow_small_blocks=cfg.allow_small_blocks,
                small_block_threshold=cfg.small_block_threshold,
            )
        if cfg.mode == "constrained":
            return optimize_paths_constrained(
                block,
                max_outer_dim=cfg.max_outer_dim,
                top_k=cfg.top_k,
                candidate_pool_size=cfg.candidate_pool_size,
                small_block_threshold=cfg.small_block_threshold,
            )
        if cfg.mode == "constrained_profile":
            return optimize_profile_paths_constrained(
                block,
                top_k=cfg.top_k,
                max_pairs=cfg.max_pairs,
                include_composition_controls=cfg.include_composition_controls,
                small_block_threshold=cfg.small_block_threshold,
            )
        if cfg.mode == "joint_trmbid":
            return optimize_paths_joint_trmbid(
                block,
                max_outer_dim=cfg.max_outer_dim,
                top_k=cfg.top_k,
                small_block_threshold=cfg.small_block_threshold,
            )
        if cfg.mode == "profile_joint_trmbid":
            return optimize_profile_paths_joint_trmbid(
                block,
                top_k=cfg.top_k,
                max_pairs=cfg.max_pairs,
                include_composition_controls=cfg.include_composition_controls,
                small_block_threshold=cfg.small_block_threshold,
            )
        raise ValueError(f"Unknown discovery mode: {cfg.mode}")
