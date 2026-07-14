from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.core import Equation, EquationSystem, Variable


def obfuscate_system(
    system: EquationSystem,
    *,
    prefix: str = "u",
    residual_prefix: str = "r",
    keep_structure_annotations: bool = False,
) -> EquationSystem:
    """Neutral-name variant: rename everything, kind="unknown", drop metadata.

    With ``keep_structure_annotations=True``, legacy experiments may retain
    repetition-structure annotations as neutral tokens. Current profile-group
    inference does not require this option.
    """
    variable_map = {name: f"{prefix}_{index}" for index, name in enumerate(system.get_variable_names())}
    equation_map = {name: f"{residual_prefix}_{index}" for index, name in enumerate(system.get_equation_names())}
    reverse_variable_map = {new: old for old, new in variable_map.items()}

    family_tokens: dict[str, str] = {}

    def neutral_metadata(metadata: dict) -> dict:
        if not keep_structure_annotations:
            return {}
        kept: dict = {}
        if "family" in metadata:
            family = str(metadata["family"])
            if family not in family_tokens:
                family_tokens[family] = f"fam_{len(family_tokens)}"
            kept["family"] = family_tokens[family]
        for key in ("stage", "component"):
            if key in metadata:
                kept[key] = int(metadata[key])
        if "profile_axis" in metadata:
            kept["profile_axis"] = "axis"
        return kept

    variables = [
        Variable(
            name=variable_map[variable.name],
            kind="unknown",
            index=variable.index,
            bounds=variable.bounds,
            scale=variable.scale,
            initial_value=variable.initial_value,
            metadata=neutral_metadata(variable.metadata),
        )
        for variable in system.variables
    ]

    equations: list[Equation] = []
    for equation in system.equations:
        new_name = equation_map[equation.name]
        new_variables = [variable_map[name] for name in equation.variables]

        def residual(values, equation=equation, reverse_variable_map=reverse_variable_map):
            old_values = {old: values[new] for new, old in reverse_variable_map.items()}
            return equation.residual(old_values)

        equations.append(
            Equation(
                name=new_name,
                kind="unknown",
                variables=new_variables,
                residual_func=residual,
                metadata=neutral_metadata(equation.metadata),
            )
        )

    return EquationSystem(
        variables=variables,
        equations=equations,
        parameters={},
        metadata={
            "model": "obfuscated_role_motif",
            "variable_name_map": variable_map,
            "equation_name_map": equation_map,
            "source_model": system.metadata.get("model", "unknown"),
        },
    )


def _maybe_obfuscate(system: EquationSystem, obfuscate: bool) -> EquationSystem:
    return obfuscate_system(system) if obfuscate else system


def build_normalized_simplex_motif(n: int = 3, *, obfuscate: bool = False) -> EquationSystem:
    variables = [
        Variable(
            f"x_{i}",
            "liquid_composition",
            index=i,
            bounds=(0.0, 1.0),
            scale=1.0,
            initial_value=1.0 / n,
            metadata={"family": "simplex_distribution", "component": i},
        )
        for i in range(n)
    ]
    names = [variable.name for variable in variables]
    equations = [
        Equation(
            "simplex_normalization",
            "normalization_liq",
            names,
            lambda values, names=names: sum(values[name] for name in names) - 1.0,
            metadata={"family": "normalization_closure"},
        )
    ]
    system = EquationSystem(variables=variables, equations=equations, metadata={"model": "normalized_simplex_motif"})
    return _maybe_obfuscate(system, obfuscate)


def build_bounded_split_motif(n: int = 3, *, obfuscate: bool = False) -> EquationSystem:
    variables = [Variable("alpha", "phase_fraction", bounds=(0.0, 1.0), scale=1.0, initial_value=0.4)]
    for i in range(n):
        variables.extend(
            [
                Variable(f"a_{i}", "flow", index=i, bounds=(0.0, 10.0), scale=1.0, initial_value=1.0 + i),
                Variable(f"b_{i}", "flow", index=i, bounds=(0.0, 10.0), scale=1.0, initial_value=2.0 + i),
                Variable(f"out_{i}", "flow", index=i, bounds=(0.0, 10.0), scale=1.0, initial_value=1.5 + i),
            ]
        )
    equations: list[Equation] = []
    for i in range(n):
        equations.append(
            Equation(
                f"split_mixing_{i}",
                "component_balance",
                ["alpha", f"a_{i}", f"b_{i}", f"out_{i}"],
                lambda values, i=i: values[f"out_{i}"] - ((1.0 - values["alpha"]) * values[f"a_{i}"] + values["alpha"] * values[f"b_{i}"]),
                metadata={"component": i, "family": "split_mixing"},
            )
        )
    system = EquationSystem(variables=variables, equations=equations, metadata={"model": "bounded_split_motif"})
    return _maybe_obfuscate(system, obfuscate)


def build_property_state_motif(n: int = 3, *, obfuscate: bool = False) -> EquationSystem:
    variables = [
        Variable("theta", "temperature", bounds=(300.0, 500.0), scale=400.0, initial_value=360.0),
    ]
    for i in range(n):
        variables.append(
            Variable(
                f"p_{i}",
                "auxiliary",
                index=i,
                bounds=(0.0, None),
                scale=1.0,
                initial_value=float(np.exp(0.01 * (i + 1))),
                metadata={"family": "property_values", "component": i},
            )
        )
    equations: list[Equation] = []
    for i in range(n):
        slope = 0.002 * (i + 1)
        equations.append(
            Equation(
                f"property_relation_{i}",
                "property_relation",
                ["theta", f"p_{i}"],
                lambda values, i=i, slope=slope: values[f"p_{i}"] - np.exp(slope * (values["theta"] - 350.0)),
                metadata={"family": "property_relation", "component": i},
            )
        )
    system = EquationSystem(variables=variables, equations=equations, metadata={"model": "property_state_motif"})
    return _maybe_obfuscate(system, obfuscate)


def build_recycle_equality_motif(n: int = 3, *, obfuscate: bool = False) -> EquationSystem:
    variables: list[Variable] = []
    for i in range(n):
        variables.extend(
            [
                Variable(f"in_{i}", "flow", index=i, bounds=(0.0, 10.0), scale=1.0, initial_value=1.0 + i),
                Variable(f"out_{i}", "flow", index=i, bounds=(0.0, 10.0), scale=1.0, initial_value=1.0 + i),
            ]
        )
    equations = [
        Equation(
            f"stream_equality_{i}",
            "stream_equality",
            [f"in_{i}", f"out_{i}"],
            lambda values, i=i: values[f"in_{i}"] - values[f"out_{i}"],
            metadata={"family": "stream_equality", "component": i},
        )
        for i in range(n)
    ]
    system = EquationSystem(variables=variables, equations=equations, metadata={"model": "recycle_equality_motif"})
    return _maybe_obfuscate(system, obfuscate)


def build_stage_profile_motif(n: int = 5, *, obfuscate: bool = False) -> EquationSystem:
    variables = [
        Variable(
            f"T_{j}",
            "temperature",
            index=(j,),
            bounds=(300.0, 500.0),
            scale=400.0,
            initial_value=320.0 + 10.0 * j,
            metadata={"family": "temperature_profile", "stage": j, "profile_axis": "stage"},
        )
        for j in range(n)
    ]
    equations: list[Equation] = []
    for j in range(n):
        equation_variables = [f"T_{j}"]
        if j > 0:
            equation_variables.append(f"T_{j - 1}")
        if j < n - 1:
            equation_variables.append(f"T_{j + 1}")

        def residual(values, j=j, n=n):
            value = values[f"T_{j}"]
            if j > 0:
                value -= 0.35 * values[f"T_{j - 1}"]
            if j < n - 1:
                value -= 0.35 * values[f"T_{j + 1}"]
            return value - 100.0

        equations.append(
            Equation(
                f"profile_residual_{j}",
                "profile_balance",
                equation_variables,
                residual,
                metadata={"family": "profile_balance", "stage": j, "banded_stage_coupling": True},
            )
        )
    system = EquationSystem(variables=variables, equations=equations, metadata={"model": "stage_profile_motif"})
    return _maybe_obfuscate(system, obfuscate)


def role_motif_builders() -> dict[str, Callable[..., EquationSystem]]:
    return {
        "normalized_simplex": build_normalized_simplex_motif,
        "bounded_split": build_bounded_split_motif,
        "property_state": build_property_state_motif,
        "recycle_equality": build_recycle_equality_motif,
        "stage_profile": build_stage_profile_motif,
    }
