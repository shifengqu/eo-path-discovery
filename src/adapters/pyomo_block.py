"""Pyomo/IDAES to internal EquationBlock adapter.

The adapter converts an active Pyomo model into the internal representation:

- structural incidence comes from ``pyomo.contrib.incidence_analysis`` (external
  functions declare their input variables, so incidence stays complete);
- numerical residuals and derivatives come from PyNumero ``PyomoNLP`` (exact ASL
  evaluation, including opaque ExternalFunction nodes);
- every imported variable gets ``kind="unknown"`` and empty metadata, so the
  discovery method must work from structure, bounds, scales, and numerics.

IDAES examples are initialized only if an ``initialize`` or solve call has run.
For discovery experiments, callers must not initialize or solve the model
before import. Additionally, every
variable with finite bounds is reset to its bound midpoint before probing;
unbounded variables keep the model's declared default (or 1.0 when absent),
which for a freshly built model is not a solved answer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyomo.environ as pyo

from src.core import Equation, EquationSystem, Variable


@dataclass
class PyomoBlockContext:
    """Handle pairing the internal block with its PyNumero evaluator state."""

    nlp: Any
    variable_order: list[str]
    constraint_order: list[str]
    base_primals: np.ndarray
    variable_index: dict[str, int] = field(init=False)
    constraint_index: dict[str, int] = field(init=False)
    _last_key: bytes | None = field(init=False, default=None, repr=False)
    _last_result: np.ndarray | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self.variable_index = {name: i for i, name in enumerate(self.variable_order)}
        self.constraint_index = {name: i for i, name in enumerate(self.constraint_order)}

    def evaluate_all(self, values: dict[str, float]) -> np.ndarray:
        vector = self.base_primals.copy()
        for name, value in values.items():
            index = self.variable_index.get(name)
            if index is not None:
                vector[index] = float(value)
        # per-equation residual closures all evaluate the same point in sequence;
        # memoizing the last point makes a block residual sweep cost one NLP call
        key = vector.tobytes()
        if key == self._last_key and self._last_result is not None:
            return self._last_result
        self.nlp.set_primals(vector)
        try:
            result = np.asarray(self.nlp.evaluate_constraints(), dtype=float)
        except Exception:
            result = np.full(len(self.constraint_order), np.nan)
        self._last_key = key
        self._last_result = result
        return result


def _midpoint_value(var, default_value: float) -> float:
    lo, hi = var.bounds
    if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
        return 0.5 * (float(lo) + float(hi))
    if var.value is not None and np.isfinite(var.value):
        return float(var.value)
    return float(default_value)


def _scaling_factor(var) -> float:
    parent = var.parent_block()
    while parent is not None:
        suffix = getattr(parent, "scaling_factor", None)
        if suffix is not None:
            factor = suffix.get(var)
            if factor is None and var.parent_component() is not var:
                factor = suffix.get(var.parent_component())
            if factor:
                return 1.0 / float(factor)
        parent = parent.parent_block()
    return 1.0


def build_equation_block(
    model: pyo.ConcreteModel,
    *,
    name: str = "pyomo_block",
    default_value: float = 1.0,
    reset_to_midpoint: bool = True,
) -> tuple[EquationSystem, PyomoBlockContext]:
    """Convert the active equalities of ``model`` into an internal EquationSystem."""
    try:  # importing idaes registers ~/.idaes/bin (libpynumero_ASL) BEFORE asl.py caches its probe
        import idaes  # noqa: F401
    except ImportError:
        pass

    from pyomo.contrib.incidence_analysis import IncidenceGraphInterface
    from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP

    igraph = IncidenceGraphInterface(model, active=True, include_inequality=False)
    pyomo_constraints = list(igraph.constraints)
    pyomo_variables = list(igraph.variables)

    # PyomoNLP needs every primal valued and at least one objective.
    for var in model.component_data_objects(pyo.Var, descend_into=True):
        if var.value is None:
            var.set_value(_midpoint_value(var, default_value) if reset_to_midpoint else default_value,
                          skip_validation=True)
        elif reset_to_midpoint and not var.fixed:
            var.set_value(_midpoint_value(var, default_value), skip_validation=True)
    if not any(model.component_data_objects(pyo.Objective, active=True)):
        model._adapter_objective = pyo.Objective(expr=0.0)

    nlp = PyomoNLP(model)
    nlp_variables = nlp.get_pyomo_variables()
    nlp_constraints = nlp.get_pyomo_constraints()
    context = PyomoBlockContext(
        nlp=nlp,
        variable_order=[var.name for var in nlp_variables],
        constraint_order=[con.name for con in nlp_constraints],
        base_primals=np.asarray(nlp.get_primals(), dtype=float),
    )

    block_variable_names = {var.name for var in pyomo_variables}
    variables: list[Variable] = []
    for var in pyomo_variables:
        lo, hi = var.bounds
        variables.append(
            Variable(
                name=var.name,
                kind="unknown",
                bounds=(None if lo is None else float(lo), None if hi is None else float(hi)),
                scale=_scaling_factor(var),
                initial_value=float(var.value),
                metadata={},
            )
        )

    equations: list[Equation] = []
    for con in pyomo_constraints:
        constraint_position = context.constraint_index[con.name]
        incident = [var.name for var in igraph.get_adjacent_to(con) if var.name in block_variable_names]

        def residual(values: dict[str, float], _position: int = constraint_position) -> float:
            return float(context.evaluate_all(values)[_position])

        equations.append(
            Equation(
                name=con.name,
                kind="unknown",
                variables=incident,
                residual_func=residual,
                metadata={},
            )
        )

    system = EquationSystem(
        variables=variables,
        equations=equations,
        metadata={"model": name, "source": "pyomo_adapter"},
    )
    return system, context


def block_inventory(model: pyo.ConcreteModel) -> dict[str, Any]:
    """Return a DM/BLT structural inventory of the active equality system."""
    from pyomo.contrib.incidence_analysis import IncidenceGraphInterface

    igraph = IncidenceGraphInterface(model, active=True, include_inequality=False)
    n_con = len(igraph.constraints)
    n_var = len(igraph.variables)
    var_dm, con_dm = igraph.dulmage_mendelsohn()
    inventory: dict[str, Any] = {
        "n_variables": n_var,
        "n_constraints": n_con,
        "degrees_of_freedom": n_var - n_con,
        "dm": {
            "var_unmatched": len(var_dm.unmatched),
            "var_underconstrained": len(var_dm.underconstrained),
            "var_square": len(var_dm.square),
            "var_overconstrained": len(var_dm.overconstrained),
            "con_underconstrained": len(con_dm.underconstrained),
            "con_square": len(con_dm.square),
            "con_overconstrained": len(con_dm.overconstrained),
        },
    }

    if n_con == n_var and not var_dm.unmatched and not var_dm.underconstrained:
        var_blocks, con_blocks = igraph.block_triangularize()
    elif var_dm.square:
        sub = IncidenceGraphInterface()
        var_blocks, con_blocks = sub.block_triangularize(list(var_dm.square), list(con_dm.square))
    else:
        var_blocks, con_blocks = [], []

    blocks = []
    for index, (vars_in_block, cons_in_block) in enumerate(zip(var_blocks, con_blocks)):
        blocks.append(
            {
                "block_index": index,
                "size": len(vars_in_block),
                "variables": [var.name for var in vars_in_block],
                "constraints": [con.name for con in cons_in_block],
            }
        )
    blocks.sort(key=lambda block: -block["size"])
    inventory["n_blocks"] = len(blocks)
    inventory["block_sizes"] = [block["size"] for block in blocks]
    inventory["blocks"] = blocks
    return inventory


def subsystem_from_names(
    system: EquationSystem,
    variable_names: list[str],
    constraint_names: list[str],
    *,
    name: str = "pyomo_subsystem",
) -> EquationSystem:
    """Extract an irreducible-block subsystem of an adapted model.

    Equations keep their full-model residual closures; variables outside the
    block stay at the adapter's reset base values (bound midpoints), which is
    the honest block-boundary semantics required by the completeness trap.
    """
    variable_set = set(variable_names)
    variables = [system.variable(variable_name) for variable_name in variable_names]
    equations = []
    for constraint_name in constraint_names:
        equation = system.equation(constraint_name)
        equations.append(
            Equation(
                name=equation.name,
                kind="unknown",
                variables=[v for v in equation.variables if v in variable_set],
                residual_func=equation.residual_func,
                metadata={},
            )
        )
    return EquationSystem(
        variables=variables,
        equations=equations,
        metadata={"model": name, "source": "pyomo_adapter_subsystem"},
    )
