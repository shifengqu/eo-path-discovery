from src.discovery.path_discovery import discover_paths
from src.discovery.rr_equivalence import check_rr_equivalence
from src.models.flash_constant_k import build_constant_k_flash
from src.solvers.manual_rr import solve_rachford_rice


def test_discovered_rr_equivalent_path_matches_manual_rr_beta():
    z = [0.4, 0.6]
    K = [2.0, 0.5]
    system = build_constant_k_flash(z, K, formulation="both_norm_drop_last_balance")
    rr = solve_rachford_rice(z, K)
    paths = discover_paths(system, top_k=10, candidate_pool_size=10)
    checks = [check_rr_equivalence(system, path, rr) for path in paths]
    equivalent = [check for check in checks if check["rr_equivalent"]]
    assert equivalent
    assert min(check["abs_error"] for check in equivalent) < 1e-6

