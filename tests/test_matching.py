from src.graph.incidence import get_incidence_edges
from src.graph.matching import has_perfect_matching
from src.models.flash_constant_k import build_constant_k_flash


def test_flash_inner_system_has_perfect_matching_for_beta_vapor_norm_path():
    system = build_constant_k_flash([0.4, 0.6], [2.0, 0.5], formulation="both_norm_drop_last_balance")
    inner_variables = [name for name in system.get_variable_names() if name != "beta"]
    inner_equations = [name for name in system.get_equation_names() if name != "vapor_normalization"]
    edges = get_incidence_edges(system, inner_equations, inner_variables)
    assert len(inner_variables) == len(inner_equations)
    assert has_perfect_matching(inner_equations, inner_variables, edges)

