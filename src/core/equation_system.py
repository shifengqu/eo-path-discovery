from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from .equation import Equation
from .variable import Variable


@dataclass
class EquationSystem:
    variables: list[Variable]
    equations: list[Equation]
    parameters: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        variable_names = [v.name for v in self.variables]
        equation_names = [e.name for e in self.equations]
        if len(variable_names) != len(set(variable_names)):
            raise ValueError("Variable names must be unique.")
        if len(equation_names) != len(set(equation_names)):
            raise ValueError("Equation names must be unique.")
        object.__setattr__(self, "_variable_map", {v.name: v for v in self.variables})
        object.__setattr__(self, "_equation_map", {e.name: e for e in self.equations})

    def variable(self, name: str) -> Variable:
        return self._variable_map[name]

    def equation(self, name: str) -> Equation:
        return self._equation_map[name]

    def get_variable_names(self) -> list[str]:
        return [v.name for v in self.variables]

    def get_equation_names(self) -> list[str]:
        return [e.name for e in self.equations]

    def evaluate_residuals(self, values: dict[str, float]) -> dict[str, float]:
        return {eq.name: eq.residual(values) for eq in self.equations}

    def evaluate_residual_vector(
        self,
        values: dict[str, float],
        equation_names: Iterable[str] | None = None,
    ) -> np.ndarray:
        names = list(equation_names) if equation_names is not None else self.get_equation_names()
        return np.array([self._equation_map[name].residual(values) for name in names], dtype=float)

    def incidence_edges(self) -> list[tuple[str, str]]:
        known = set(self.get_variable_names())
        return [
            (eq.name, var_name)
            for eq in self.equations
            for var_name in eq.variables
            if var_name in known
        ]

    def incidence_matrix(self) -> np.ndarray:
        eq_names = self.get_equation_names()
        var_names = self.get_variable_names()
        var_index = {name: i for i, name in enumerate(var_names)}
        matrix = np.zeros((len(eq_names), len(var_names)), dtype=int)
        for row, eq in enumerate(self.equations):
            for var_name in eq.variables:
                if var_name in var_index:
                    matrix[row, var_index[var_name]] = 1
        return matrix

    def subsystem(self, equations: Iterable[str], variables: Iterable[str]) -> "EquationSystem":
        eq_names = set(equations)
        var_names = set(variables)
        return EquationSystem(
            variables=[v for v in self.variables if v.name in var_names],
            equations=[e for e in self.equations if e.name in eq_names],
            parameters=dict(self.parameters),
            metadata=dict(self.metadata),
        )

    def default_initial_values(self) -> dict[str, float]:
        """Metadata-free default start point: declared initial value, else bound
        midpoint, else half the declared scale. Variable kinds are never read."""
        values: dict[str, float] = {}
        for variable in self.variables:
            if variable.initial_value is not None:
                values[variable.name] = float(variable.initial_value)
                continue
            lower, upper = variable.bounds
            if lower is not None and upper is not None and np.isfinite(lower) and np.isfinite(upper):
                values[variable.name] = 0.5 * (float(lower) + float(upper))
            else:
                values[variable.name] = 0.5 * abs(float(variable.scale)) if variable.scale else 1.0
        return values

    def variable_bounds_vector(self, variable_names: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        lower: list[float] = []
        upper: list[float] = []
        for name in variable_names:
            lo, hi = self._variable_map[name].bounds
            lower.append(-np.inf if lo is None else float(lo))
            upper.append(np.inf if hi is None else float(hi))
        return np.array(lower, dtype=float), np.array(upper, dtype=float)

    def values_to_vector(self, values: dict[str, float], variable_names: Iterable[str]) -> np.ndarray:
        return np.array([values[name] for name in variable_names], dtype=float)

    def vector_to_values(
        self,
        vector: Iterable[float],
        variable_names: Iterable[str],
        base_values: dict[str, float] | None = None,
    ) -> dict[str, float]:
        values = dict(base_values or {})
        for name, value in zip(variable_names, vector):
            values[name] = float(value)
        return values

