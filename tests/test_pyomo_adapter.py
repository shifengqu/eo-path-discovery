import math

import pytest

pyo = pytest.importorskip("pyomo.environ")

from src.adapters import block_inventory, build_equation_block


def _toy_model():
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(0.0, 2.0), initialize=1.7)
    m.y = pyo.Var(bounds=(-4.0, 4.0), initialize=3.0)
    m.z = pyo.Var(initialize=0.5)
    m.c1 = pyo.Constraint(expr=m.x + m.y == 2.0)
    m.c2 = pyo.Constraint(expr=m.x * m.y - m.z == 0.0)
    m.c3 = pyo.Constraint(expr=m.z + m.x**2 == 1.5)
    return m


def test_adapter_builds_metadata_free_block():
    system, context = build_equation_block(_toy_model(), name="toy")
    assert sorted(system.get_variable_names()) == ["x", "y", "z"]
    assert sorted(system.get_equation_names()) == ["c1", "c2", "c3"]
    for variable in system.variables:
        assert variable.kind == "unknown"
        assert variable.metadata == {}
    for equation in system.equations:
        assert equation.kind == "unknown"
        assert equation.metadata == {}
    x = system.variable("x")
    assert x.bounds == (0.0, 2.0)
    # completeness trap: finite-bounded variables are reset to bound midpoints
    assert x.initial_value == pytest.approx(1.0)
    assert system.variable("y").initial_value == pytest.approx(0.0)


def test_adapter_incidence_matches_expressions():
    system, _ = build_equation_block(_toy_model(), name="toy")
    incident = {equation.name: sorted(equation.variables) for equation in system.equations}
    assert incident["c1"] == ["x", "y"]
    assert incident["c2"] == ["x", "y", "z"]
    assert incident["c3"] == ["x", "z"]


def test_adapter_residuals_match_manual_evaluation():
    system, _ = build_equation_block(_toy_model(), name="toy")
    values = {"x": 0.7, "y": 1.1, "z": -0.2}
    assert system.equation("c1").residual(values) == pytest.approx(0.7 + 1.1 - 2.0)
    assert system.equation("c2").residual(values) == pytest.approx(0.7 * 1.1 + 0.2)
    assert system.equation("c3").residual(values) == pytest.approx(-0.2 + 0.49 - 1.5)


def test_block_inventory_reports_square_system():
    inventory = block_inventory(_toy_model())
    assert inventory["n_variables"] == 3
    assert inventory["n_constraints"] == 3
    assert inventory["degrees_of_freedom"] == 0
    assert sum(inventory["block_sizes"]) == 3


def test_adapter_handles_evaluation_errors_as_nan():
    m = pyo.ConcreteModel()
    m.x = pyo.Var(initialize=1.0)
    m.c = pyo.Constraint(expr=pyo.log(m.x) == 0.0)
    system, _ = build_equation_block(m, name="toy_log", reset_to_midpoint=False)
    assert system.equation("c").residual({"x": 1.0}) == pytest.approx(0.0)
    assert math.isnan(system.equation("c").residual({"x": -1.0}))
