import numpy as np

from src.solvers.manual_rr import solve_rachford_rice


def test_manual_rr_two_phase_solution_satisfies_flash_equations():
    z = np.array([0.4, 0.6])
    K = np.array([2.0, 0.5])
    result = solve_rachford_rice(z, K)
    assert result["success"]
    beta = result["beta"]
    x = result["x"]
    y = result["y"]
    assert 0.0 < beta < 1.0
    assert np.isclose(np.sum(x), 1.0)
    assert np.isclose(np.sum(y), 1.0)
    assert np.linalg.norm(z - (1.0 - beta) * x - beta * y) < 1e-10
    assert np.linalg.norm(y - K * x) < 1e-10

