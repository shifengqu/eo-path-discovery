from __future__ import annotations

import numpy as np

from src.core import EquationSystem


def default_probe_values(system: EquationSystem) -> dict[str, float]:
    values = system.default_initial_values()
    for variable in system.variables:
        if variable.name in values and np.isfinite(values[variable.name]):
            continue
        lo, hi = variable.bounds
        if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
            values[variable.name] = 0.5 * (float(lo) + float(hi))
        else:
            values[variable.name] = 1.0
    return values


def finite_difference_gradient(
    system: EquationSystem,
    equation_name: str,
    values: dict[str, float] | None = None,
) -> dict[str, float]:
    probe_values = default_probe_values(system) if values is None else dict(values)
    equation = system.equation(equation_name)
    gradient: dict[str, float] = {}
    for variable_name in equation.variables:
        if variable_name not in probe_values:
            continue
        variable = system.variable(variable_name)
        base = float(probe_values[variable_name])
        step = max(1e-7, abs(base) * 1e-6, abs(variable.scale) * 1e-6)
        lo, hi = variable.bounds
        can_backward = lo is None or base - step >= float(lo) - 1e-12
        can_forward = hi is None or base + step <= float(hi) + 1e-12
        plus_values = dict(probe_values)
        minus_values = dict(probe_values)
        if can_forward and can_backward:
            plus_values[variable_name] = base + step
            minus_values[variable_name] = base - step
            gradient[variable_name] = (equation.residual(plus_values) - equation.residual(minus_values)) / (2.0 * step)
        elif can_forward:
            plus_values[variable_name] = base + step
            gradient[variable_name] = (equation.residual(plus_values) - equation.residual(probe_values)) / step
        elif can_backward:
            minus_values[variable_name] = base - step
            gradient[variable_name] = (equation.residual(probe_values) - equation.residual(minus_values)) / step
        else:
            gradient[variable_name] = 0.0
    return gradient


def edge_signature_records(system: EquationSystem, values: dict[str, float] | None = None) -> list[dict[str, float | str]]:
    probe_values = default_probe_values(system) if values is None else dict(values)
    records: list[dict[str, float | str]] = []
    for equation in system.equations:
        gradient = finite_difference_gradient(system, equation.name, probe_values)
        row_norm = max(float(np.linalg.norm(list(gradient.values()))), 1e-12)
        for variable_name, derivative in gradient.items():
            variable = system.variable(variable_name)
            normalized = abs(float(derivative)) * max(abs(variable.scale), 1e-12) / row_norm
            records.append(
                {
                    "equation_name": equation.name,
                    "variable_name": variable_name,
                    "normalized_derivative": float(normalized),
                    "derivative": float(derivative),
                    "derivative_score": float(min(1.0, normalized)),
                    "solvability_score": float(min(1.0, normalized)),
                    "assignment_cost": float(1.0 / max(normalized, 1e-9)),
                    "evidence": "finite-difference normalized edge sensitivity",
                }
            )
    return records


def variable_signature_records(system: EquationSystem, values: dict[str, float] | None = None) -> list[dict[str, float | str | bool]]:
    probe_values = default_probe_values(system) if values is None else dict(values)
    degree = {name: 0 for name in system.get_variable_names()}
    column_norm = {name: 0.0 for name in system.get_variable_names()}
    for record in edge_signature_records(system, probe_values):
        name = str(record["variable_name"])
        degree[name] += 1
        column_norm[name] += float(record["derivative"]) ** 2
    rows: list[dict[str, float | str | bool]] = []
    for variable in system.variables:
        lo, hi = variable.bounds
        rows.append(
            {
                "variable_name": variable.name,
                "finite_lower_bound": lo is not None,
                "finite_upper_bound": hi is not None,
                "nonnegative": lo is not None and float(lo) >= 0.0,
                "scale": float(variable.scale),
                "initial_value": float(probe_values.get(variable.name, 0.0)),
                "incidence_degree": float(degree[variable.name]),
                "jacobian_column_norm": float(np.sqrt(column_norm[variable.name])),
            }
        )
    return rows


def equation_signature_records(system: EquationSystem, values: dict[str, float] | None = None) -> list[dict[str, float | str | bool]]:
    probe_values = default_probe_values(system) if values is None else dict(values)
    rows: list[dict[str, float | str | bool]] = []
    for equation in system.equations:
        gradient = finite_difference_gradient(system, equation.name, probe_values)
        residual = equation.residual(probe_values)
        active = [value for value in gradient.values() if abs(value) > 1e-9]
        rows.append(
            {
                "equation_name": equation.name,
                "residual_scale": float(abs(residual)),
                "num_variables": float(len(equation.variables)),
                "jacobian_row_norm": float(np.linalg.norm(list(gradient.values()))),
                "active_derivative_count": float(len(active)),
                "approximately_linear_local": bool(len(active) <= max(1, len(equation.variables))),
            }
        )
    return rows
