from __future__ import annotations

from typing import Any

import numpy as np

from src.core import Equation, EquationSystem, Variable
from src.models.distillation_bp_synthetic import liquid_name, synthetic_k_values, temperature_name, vapor_name
from src.models.distillation_r1_cmo import generate_r1_cmo_realistic_case


def liquid_flow_name(stage: int) -> str:
    return f"L_{stage + 1}"


def vapor_flow_name(stage: int) -> str:
    return f"V_{stage + 1}"


def liquid_enthalpy_name(stage: int) -> str:
    return f"hL_{stage + 1}"


def vapor_enthalpy_name(stage: int) -> str:
    return f"hV_{stage + 1}"


def condenser_duty_name() -> str:
    return "Q_cond"


def reboiler_duty_name() -> str:
    return "Q_reb"


def _liquid_enthalpy(T: float, x: np.ndarray, cp_liq: np.ndarray, T_href: float) -> float:
    return float(np.dot(x, cp_liq) * (float(T) - T_href))


def _vapor_enthalpy(T: float, y: np.ndarray, cp_vap: np.ndarray, latent: np.ndarray, T_href: float) -> float:
    return float(np.dot(y, latent + cp_vap * (float(T) - T_href)))


def _array(case: dict[str, Any], name: str) -> np.ndarray:
    return np.asarray(case[name], dtype=float)


def build_r2_mesh_distillation_column(case: dict[str, Any]) -> EquationSystem:
    """Build a controlled R2 MESH-like distillation EO block.

    R2 extends the R1 CMO block with variable internal flows, liquid/vapor
    enthalpy states, stage energy balances, and condenser/reboiler duty
    equations. The generator supplies a feasible reference state, but discovery
    only sees the resulting equation system.
    """

    n_stages = int(case["N_stages"])
    n_components = int(case["N_components"])
    T_min = float(case.get("T_min", 320.0))
    T_max = float(case.get("T_max", 430.0))
    T_ref = float(case.get("T_ref", 370.0))
    T_href = float(case.get("T_href", 298.15))
    k_a = _array(case, "k_a")
    k_b = _array(case, "k_b")
    F = _array(case, "F")
    z = _array(case, "z")
    W_liq = _array(case, "W_liq")
    W_vap = _array(case, "W_vap")
    cp_liq = _array(case, "cp_liq")
    cp_vap = _array(case, "cp_vap")
    latent = _array(case, "latent_heat")
    feed_enthalpy = _array(case, "feed_enthalpy")
    UA_cond = float(case["UA_cond"])
    UA_reb = float(case["UA_reb"])
    T_coolant = float(case["T_coolant"])
    T_steam = float(case["T_steam"])
    component_scale = float(case.get("component_balance_scale", 120.0))
    enthalpy_scale = float(case.get("enthalpy_scale", 50000.0))
    energy_scale = float(case.get("energy_balance_scale", 5.0e6))
    duty_scale = float(case.get("duty_scale", 10000.0))
    if z.shape != (n_components, n_stages):
        raise ValueError("z must have shape (N_components, N_stages).")

    variables: list[Variable] = []
    T_initial = np.asarray(case.get("T_initial_profile", np.full(n_stages, T_ref)), dtype=float)
    L_initial = np.asarray(case.get("L_initial", case["L_true"]), dtype=float)
    V_initial = np.asarray(case.get("V_initial", case["V_true"]), dtype=float)
    hL_initial = np.asarray(case.get("hL_initial", case["hL_true"]), dtype=float)
    hV_initial = np.asarray(case.get("hV_initial", case["hV_true"]), dtype=float)
    flow_upper = float(case.get("flow_upper", 400.0))
    enthalpy_upper = float(case.get("enthalpy_upper", 120000.0))
    duty_upper = float(case.get("duty_upper", 100000.0))

    for j in range(n_stages):
        variables.append(
            Variable(
                temperature_name(j),
                "temperature",
                index=(j,),
                bounds=(T_min, T_max),
                scale=max(T_ref, 1.0),
                initial_value=float(T_initial[j]),
                metadata={"family": "temperature_profile", "stage": j, "profile_role": "outer_coordinate"},
            )
        )
    for i in range(n_components):
        for j in range(n_stages):
            variables.append(
                Variable(
                    liquid_name(i, j),
                    "liquid_composition",
                    index=(i, j),
                    bounds=(0.0, 1.0),
                    scale=1.0 / n_components,
                    initial_value=1.0 / n_components,
                    metadata={"family": f"liquid_composition_component_{i}", "component": i, "stage": j, "profile_axis": "stage"},
                )
            )
    for i in range(n_components):
        for j in range(n_stages):
            variables.append(
                Variable(
                    vapor_name(i, j),
                    "vapor_composition",
                    index=(i, j),
                    bounds=(0.0, 1.0),
                    scale=1.0 / n_components,
                    initial_value=1.0 / n_components,
                    metadata={"family": f"vapor_composition_component_{i}", "component": i, "stage": j, "profile_axis": "stage"},
                )
            )
    for j in range(n_stages):
        variables.append(
            Variable(
                liquid_flow_name(j),
                "flow",
                index=(j,),
                bounds=(0.0, flow_upper),
                scale=120.0,
                initial_value=float(L_initial[j]),
                metadata={"family": "liquid_flow_profile", "stage": j, "profile_axis": "stage"},
            )
        )
    for j in range(n_stages):
        variables.append(
            Variable(
                vapor_flow_name(j),
                "flow",
                index=(j,),
                bounds=(0.0, flow_upper),
                scale=120.0,
                initial_value=float(V_initial[j]),
                metadata={"family": "vapor_flow_profile", "stage": j, "profile_axis": "stage"},
            )
        )
    for j in range(n_stages):
        variables.append(
            Variable(
                liquid_enthalpy_name(j),
                "liquid_enthalpy",
                index=(j,),
                bounds=(0.0, enthalpy_upper),
                scale=enthalpy_scale,
                initial_value=float(hL_initial[j]),
                metadata={"family": "liquid_enthalpy_profile", "stage": j, "profile_axis": "stage"},
            )
        )
    for j in range(n_stages):
        variables.append(
            Variable(
                vapor_enthalpy_name(j),
                "vapor_enthalpy",
                index=(j,),
                bounds=(0.0, enthalpy_upper),
                scale=enthalpy_scale,
                initial_value=float(hV_initial[j]),
                metadata={"family": "vapor_enthalpy_profile", "stage": j, "profile_axis": "stage"},
            )
        )
    variables.extend(
        [
            Variable(
                condenser_duty_name(),
                "heat_duty",
                bounds=(0.0, duty_upper),
                scale=duty_scale,
                initial_value=float(case.get("Q_cond_initial", case["Q_cond_true"])),
                metadata={"role_hint": "condenser_duty", "boundary": "top"},
            ),
            Variable(
                reboiler_duty_name(),
                "heat_duty",
                bounds=(0.0, duty_upper),
                scale=duty_scale,
                initial_value=float(case.get("Q_reb_initial", case["Q_reb_true"])),
                metadata={"role_hint": "reboiler_duty", "boundary": "bottom"},
            ),
        ]
    )

    equations: list[Equation] = []
    for i in range(n_components):
        for j in range(n_stages):
            t_name = temperature_name(j)
            x_name = liquid_name(i, j)
            y_name = vapor_name(i, j)

            def residual(vals, i=i, t_name=t_name, x_name=x_name, y_name=y_name):
                K = synthetic_k_values(vals[t_name], k_a, k_b, T_ref)
                return vals[y_name] - K[i] * vals[x_name]

            equations.append(
                Equation(
                    f"equilibrium_{i + 1}_{j + 1}",
                    "equilibrium",
                    [t_name, x_name, y_name],
                    residual,
                    metadata={"family": "equilibrium_profile", "component": i, "stage": j},
                )
            )

    for i in range(n_components):
        for j in range(n_stages):
            equation_variables = [
                liquid_flow_name(j),
                vapor_flow_name(j),
                liquid_name(i, j),
                vapor_name(i, j),
            ]
            if j > 0:
                equation_variables.extend([liquid_flow_name(j - 1), liquid_name(i, j - 1)])
            if j < n_stages - 1:
                equation_variables.extend([vapor_flow_name(j + 1), vapor_name(i, j + 1)])

            def residual(vals, i=i, j=j):
                inflow_liq = vals[liquid_flow_name(j - 1)] * vals[liquid_name(i, j - 1)] if j > 0 else 0.0
                inflow_vap = vals[vapor_flow_name(j + 1)] * vals[vapor_name(i, j + 1)] if j < n_stages - 1 else 0.0
                feed = F[j] * z[i, j]
                out_liq = (vals[liquid_flow_name(j)] + W_liq[j]) * vals[liquid_name(i, j)]
                out_vap = (vals[vapor_flow_name(j)] + W_vap[j]) * vals[vapor_name(i, j)]
                return (inflow_liq + inflow_vap + feed - out_liq - out_vap) / component_scale

            equations.append(
                Equation(
                    f"component_balance_{i + 1}_{j + 1}",
                    "component_balance",
                    equation_variables,
                    residual,
                    metadata={"family": f"component_balance_component_{i}", "component": i, "stage": j, "banded_stage_coupling": True},
                )
            )

    for j in range(n_stages):
        y_names = [vapor_name(i, j) for i in range(n_components)]
        equations.append(
            Equation(
                f"vapor_normalization_{j + 1}",
                "normalization_vap",
                y_names,
                lambda vals, y_names=y_names: sum(vals[name] for name in y_names) - 1.0,
                metadata={"family": "vapor_normalization_profile", "stage": j, "profile_role": "bubble_closure", "bubble_point_like": True},
            )
        )

    for j in range(n_stages):
        x_names = [liquid_name(i, j) for i in range(n_components)]
        equations.append(
            Equation(
                f"liquid_normalization_{j + 1}",
                "normalization_liq",
                x_names,
                lambda vals, x_names=x_names: sum(vals[name] for name in x_names) - 1.0,
                metadata={"family": "liquid_normalization_profile", "stage": j, "profile_role": "liquid_simplex_closure"},
            )
        )

    for j in range(n_stages):
        x_names = [liquid_name(i, j) for i in range(n_components)]
        variable_names = [temperature_name(j), liquid_enthalpy_name(j), *x_names]

        def residual(vals, j=j, x_names=x_names):
            x = np.array([vals[name] for name in x_names], dtype=float)
            target = _liquid_enthalpy(vals[temperature_name(j)], x, cp_liq, T_href)
            return (vals[liquid_enthalpy_name(j)] - target) / enthalpy_scale

        equations.append(
            Equation(
                f"liquid_enthalpy_relation_{j + 1}",
                "enthalpy_relation",
                variable_names,
                residual,
                metadata={"family": "liquid_enthalpy_relation_profile", "stage": j, "phase": "liquid"},
            )
        )

    for j in range(n_stages):
        y_names = [vapor_name(i, j) for i in range(n_components)]
        variable_names = [temperature_name(j), vapor_enthalpy_name(j), *y_names]

        def residual(vals, j=j, y_names=y_names):
            y = np.array([vals[name] for name in y_names], dtype=float)
            target = _vapor_enthalpy(vals[temperature_name(j)], y, cp_vap, latent, T_href)
            return (vals[vapor_enthalpy_name(j)] - target) / enthalpy_scale

        equations.append(
            Equation(
                f"vapor_enthalpy_relation_{j + 1}",
                "enthalpy_relation",
                variable_names,
                residual,
                metadata={"family": "vapor_enthalpy_relation_profile", "stage": j, "phase": "vapor"},
            )
        )

    for j in range(n_stages):
        equation_variables = [
            liquid_flow_name(j),
            vapor_flow_name(j),
            liquid_enthalpy_name(j),
            vapor_enthalpy_name(j),
        ]
        if j > 0:
            equation_variables.extend([liquid_flow_name(j - 1), liquid_enthalpy_name(j - 1)])
        if j < n_stages - 1:
            equation_variables.extend([vapor_flow_name(j + 1), vapor_enthalpy_name(j + 1)])
        if j == 0:
            equation_variables.append(condenser_duty_name())
        if j == n_stages - 1:
            equation_variables.append(reboiler_duty_name())

        def residual(vals, j=j):
            inflow_liq = vals[liquid_flow_name(j - 1)] * vals[liquid_enthalpy_name(j - 1)] if j > 0 else 0.0
            inflow_vap = vals[vapor_flow_name(j + 1)] * vals[vapor_enthalpy_name(j + 1)] if j < n_stages - 1 else 0.0
            feed = F[j] * feed_enthalpy[j]
            out_liq = (vals[liquid_flow_name(j)] + W_liq[j]) * vals[liquid_enthalpy_name(j)]
            out_vap = (vals[vapor_flow_name(j)] + W_vap[j]) * vals[vapor_enthalpy_name(j)]
            duty = 0.0
            if j == 0:
                duty -= vals[condenser_duty_name()]
            if j == n_stages - 1:
                duty += vals[reboiler_duty_name()]
            return (inflow_liq + inflow_vap + feed + duty - out_liq - out_vap) / energy_scale

        equations.append(
            Equation(
                f"energy_balance_{j + 1}",
                "energy_balance",
                equation_variables,
                residual,
                metadata={"family": "energy_balance_profile", "stage": j, "banded_stage_coupling": True},
            )
        )

    equations.extend(
        [
            Equation(
                "condenser_duty_relation",
                "heat_transfer",
                [condenser_duty_name(), temperature_name(0)],
                lambda vals: (vals[condenser_duty_name()] - UA_cond * (vals[temperature_name(0)] - T_coolant)) / duty_scale,
                metadata={"boundary": "top", "family": "condenser_heat_transfer"},
            ),
            Equation(
                "reboiler_duty_relation",
                "heat_transfer",
                [reboiler_duty_name(), temperature_name(n_stages - 1)],
                lambda vals: (vals[reboiler_duty_name()] - UA_reb * (T_steam - vals[temperature_name(n_stages - 1)])) / duty_scale,
                metadata={"boundary": "bottom", "family": "reboiler_heat_transfer"},
            ),
        ]
    )

    parameters = {
        **{key: value for key, value in case.items() if key not in {"case_id"}},
        "N_stages": n_stages,
        "N_components": n_components,
        "T_min": T_min,
        "T_max": T_max,
        "T_ref": T_ref,
        "T_href": T_href,
        "k_a": k_a,
        "k_b": k_b,
        "F": F,
        "z": z,
        "W_liq": W_liq,
        "W_vap": W_vap,
        "cp_liq": cp_liq,
        "cp_vap": cp_vap,
        "latent_heat": latent,
        "feed_enthalpy": feed_enthalpy,
    }
    metadata = {
        "model": "r2_mesh_distillation",
        "manufactured_solution": False,
        "controlled_reference_solution": True,
        "N_stages": n_stages,
        "N_components": n_components,
        "temperature_variables": [temperature_name(j) for j in range(n_stages)],
        "vapor_normalization_equations": [f"vapor_normalization_{j + 1}" for j in range(n_stages)],
        "liquid_normalization_equations": [f"liquid_normalization_{j + 1}" for j in range(n_stages)],
        "energy_balance_equations": [f"energy_balance_{j + 1}" for j in range(n_stages)],
        "heat_duty_variables": [condenser_duty_name(), reboiler_duty_name()],
        "path_inner_residual_tol": 1e-5,
        "path_outer_residual_tol": 1e-6,
        "path_inexact_inner_tol": 1e-2,
        "full_eo_residual_tol": 1e-5,
    }
    return EquationSystem(variables=variables, equations=equations, parameters=parameters, metadata=metadata)


def generate_r2_mesh_case(
    *,
    n_stages: int = 5,
    n_components: int = 3,
    case_id: str = "r2_mesh_000",
    seed: int = 6201,
) -> dict[str, Any]:
    if n_stages < 4:
        raise ValueError("R2 MESH cases require at least four stages.")
    if n_components < 2:
        raise ValueError("At least two components are required.")

    base = generate_r1_cmo_realistic_case(
        n_stages=n_stages,
        n_components=n_components,
        case_id=f"{case_id}_r1_base",
        seed=seed,
    )
    rng = np.random.default_rng(seed + 17)
    T_true = np.asarray(base["T_true"], dtype=float)
    x_true = np.asarray(base["x_true"], dtype=float)
    y_true = np.asarray(base["y_true"], dtype=float)
    L_true = np.asarray(base["L"], dtype=float)
    V_true = np.asarray(base["V"], dtype=float)
    T_href = 298.15
    cp_liq = np.linspace(72.0, 108.0, n_components)
    cp_vap = np.linspace(32.0, 52.0, n_components)
    latent_heat = np.linspace(28000.0, 44000.0, n_components)
    hL_true = np.array([_liquid_enthalpy(T_true[j], x_true[:, j], cp_liq, T_href) for j in range(n_stages)], dtype=float)
    hV_true = np.array([_vapor_enthalpy(T_true[j], y_true[:, j], cp_vap, latent_heat, T_href) for j in range(n_stages)], dtype=float)

    UA_cond = 18.0 + 1.5 * rng.random()
    UA_reb = 21.0 + 1.5 * rng.random()
    T_coolant = float(T_true[0] - (42.0 + 2.0 * rng.random()))
    T_steam = float(T_true[-1] + (48.0 + 2.0 * rng.random()))
    Q_cond_true = float(UA_cond * (T_true[0] - T_coolant))
    Q_reb_true = float(UA_reb * (T_steam - T_true[-1]))

    F = np.asarray(base["F"], dtype=float)
    W_liq = np.asarray(base["W_liq"], dtype=float)
    W_vap = np.asarray(base["W_vap"], dtype=float)
    feed_enthalpy = np.zeros(n_stages, dtype=float)
    for j in range(n_stages):
        inflow_liq = L_true[j - 1] * hL_true[j - 1] if j > 0 else 0.0
        inflow_vap = V_true[j + 1] * hV_true[j + 1] if j < n_stages - 1 else 0.0
        out_liq = (L_true[j] + W_liq[j]) * hL_true[j]
        out_vap = (V_true[j] + W_vap[j]) * hV_true[j]
        duty = 0.0
        if j == 0:
            duty -= Q_cond_true
        if j == n_stages - 1:
            duty += Q_reb_true
        feed_enthalpy[j] = (out_liq + out_vap - inflow_liq - inflow_vap - duty) / max(F[j], 1e-12)

    return {
        "case_id": case_id,
        "N_stages": n_stages,
        "N_components": n_components,
        "T_min": float(np.min(T_true) - 35.0),
        "T_max": float(np.max(T_true) + 35.0),
        "T_ref": float(base["T_ref"]),
        "T_href": T_href,
        "T_initial_profile": np.linspace(float(T_true[0] + 2.0), float(T_true[-1] - 2.0), n_stages),
        "k_a": np.asarray(base["k_a"], dtype=float),
        "k_b": np.asarray(base["k_b"], dtype=float),
        "F": F,
        "z": np.asarray(base["z"], dtype=float),
        "W_liq": W_liq,
        "W_vap": W_vap,
        "L_true": L_true,
        "V_true": V_true,
        "L_initial": np.maximum(0.0, L_true * (0.96 + 0.03 * np.sin(np.arange(n_stages)))),
        "V_initial": np.maximum(0.0, V_true * (1.03 - 0.02 * np.cos(np.arange(n_stages)))),
        "cp_liq": cp_liq,
        "cp_vap": cp_vap,
        "latent_heat": latent_heat,
        "feed_enthalpy": feed_enthalpy,
        "hL_true": hL_true,
        "hV_true": hV_true,
        "hL_initial": np.maximum(1e-6, hL_true * (1.02 - 0.015 * np.sin(np.arange(n_stages)))),
        "hV_initial": np.maximum(1e-6, hV_true * (0.98 + 0.012 * np.cos(np.arange(n_stages)))),
        "UA_cond": UA_cond,
        "UA_reb": UA_reb,
        "T_coolant": T_coolant,
        "T_steam": T_steam,
        "Q_cond_true": Q_cond_true,
        "Q_reb_true": Q_reb_true,
        "Q_cond_initial": Q_cond_true * 1.05,
        "Q_reb_initial": Q_reb_true * 0.95,
        "T_true": T_true,
        "x_true": x_true,
        "y_true": y_true,
        "realism_features": {
            **dict(base.get("realism_features", {})),
            "energy_balances": True,
            "variable_internal_flows": True,
            "condenser_reboiler_duties": True,
            "explicit_enthalpy_states": True,
        },
    }


def r2_reference_solution_values(case: dict[str, Any]) -> dict[str, float]:
    n_stages = int(case["N_stages"])
    n_components = int(case["N_components"])
    values: dict[str, float] = {}
    for j in range(n_stages):
        values[temperature_name(j)] = float(case["T_true"][j])
        values[liquid_flow_name(j)] = float(case["L_true"][j])
        values[vapor_flow_name(j)] = float(case["V_true"][j])
        values[liquid_enthalpy_name(j)] = float(case["hL_true"][j])
        values[vapor_enthalpy_name(j)] = float(case["hV_true"][j])
    for i in range(n_components):
        for j in range(n_stages):
            values[liquid_name(i, j)] = float(case["x_true"][i, j])
            values[vapor_name(i, j)] = float(case["y_true"][i, j])
    values[condenser_duty_name()] = float(case["Q_cond_true"])
    values[reboiler_duty_name()] = float(case["Q_reb_true"])
    return values


def r2_reference_oracle_solution(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "success": True,
        "T_bp": np.asarray(case["T_true"], dtype=float),
        "x_bp": np.asarray(case["x_true"], dtype=float),
        "y_bp": np.asarray(case["y_true"], dtype=float),
        "values": r2_reference_solution_values(case),
        "residual_norm": 0.0,
        "iterations": 0,
        "failure_reason": "",
    }
