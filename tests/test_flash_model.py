import numpy as np

from src.graph.incidence import build_bipartite_incidence_graph
from src.models.flash_constant_k import build_constant_k_flash
from src.solvers.manual_rr import solve_rachford_rice


def test_flash_model_builds_square_formulations_and_evaluates_residuals():
    z = [0.2, 0.5, 0.3]
    K = [2.5, 0.4, 1.5]
    for formulation in ["vapor_norm", "liquid_norm", "both_norm_drop_last_balance"]:
        system = build_constant_k_flash(z, K, formulation=formulation)
        assert len(system.variables) == len(system.equations)
        assert len(system.variables) == 2 * 3 + 1
        values = system.default_initial_values()
        residuals = system.evaluate_residuals(values)
        assert set(residuals) == set(system.get_equation_names())
        assert all(np.isfinite(value) for value in residuals.values())
        assert any(v.kind == "phase_fraction" for v in system.variables)
        assert any(e.kind.startswith("normalization") for e in system.equations)


def test_flash_model_incidence_graph_has_expected_nodes_and_edges():
    system = build_constant_k_flash([0.4, 0.6], [2.0, 0.5], formulation="both_norm_drop_last_balance")
    graph = build_bipartite_incidence_graph(system)
    assert graph.number_of_nodes() == len(system.variables) + len(system.equations)
    assert graph.number_of_edges() == len(system.incidence_edges())
    assert ("component_balance_0", "beta") in system.incidence_edges()


def test_flash_model_residuals_small_at_rr_solution_for_vapor_norm():
    z = [0.4, 0.6]
    K = [2.0, 0.5]
    rr = solve_rachford_rice(z, K)
    system = build_constant_k_flash(z, K, formulation="vapor_norm")
    values = {"beta": rr["beta"], "x_0": rr["x"][0], "x_1": rr["x"][1], "y_0": rr["y"][0], "y_1": rr["y"][1]}
    assert np.linalg.norm(system.evaluate_residual_vector(values)) < 1e-10

