from src.discovery.path_discovery import discover_paths
from src.models.flash_constant_k import build_constant_k_flash


def test_path_discovery_returns_family_with_beta_normalization_path():
    system = build_constant_k_flash([0.4, 0.6], [2.0, 0.5], formulation="both_norm_drop_last_balance")
    paths = discover_paths(system, top_k=10, candidate_pool_size=10)
    assert len(paths) > 1
    assert any(
        path.T == ["beta"] and any("normalization" in residual for residual in path.R)
        for path in paths
    )
    assert all(path.diagnostics["matching_success"] for path in paths)


def test_path_serialization_keeps_execution_metadata_out_of_path_tuple():
    system = build_constant_k_flash([0.4, 0.6], [2.0, 0.5], formulation="both_norm_drop_last_balance")
    path = discover_paths(system, top_k=1, candidate_pool_size=10)[0]
    record = path.to_json_dict()
    assert set(["T", "R", "M", "B"]).issubset(record)
    assert "execution" in record
    assert "I" not in record
