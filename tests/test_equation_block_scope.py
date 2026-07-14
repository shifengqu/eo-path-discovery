from __future__ import annotations

import pytest

from src.core import BlockContext, EquationBlock, EquationSystem, extract_blocks_from_flowsheet
from src.discovery import DiscoveryConfig, PathDiscoveryEngine
from src.models.flash_constant_k import build_constant_k_flash


def test_equation_block_is_compatible_with_equation_system():
    system = build_constant_k_flash([0.4, 0.6], [2.0, 0.5])
    assert isinstance(system, EquationSystem)
    assert EquationBlock is EquationSystem


def test_block_context_serializes_to_metadata():
    context = BlockContext(
        block_type="flash",
        source="simple_unit",
        index_sets={"components": [0, 1]},
        physical_features={"has_phase_equilibrium": True},
        source_info={"benchmark": "constant_k_flash"},
    )
    metadata = context.to_metadata()
    assert metadata["block_context"]["block_type"] == "flash"
    assert metadata["block_context"]["source"] == "simple_unit"
    assert metadata["block_context"]["physical_features"]["has_phase_equilibrium"]


def test_flowsheet_block_extraction_placeholder_is_explicit():
    with pytest.raises(NotImplementedError):
        extract_blocks_from_flowsheet(object())


def test_path_discovery_engine_accepts_equation_block_input():
    block = build_constant_k_flash([0.4, 0.6], [2.0, 0.5])
    engine = PathDiscoveryEngine()
    paths = engine.discover_paths(block, DiscoveryConfig(mode="constrained", top_k=3, candidate_pool_size=20))
    assert paths
    assert paths[0].T == ["beta"]
