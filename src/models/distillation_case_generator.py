from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import brentq

from src.models.distillation_bp_synthetic import bubble_residual, synthetic_k_values


def _smooth_composition_profile(n_components: int, n_stages: int, rng: np.random.Generator) -> np.ndarray:
    stage_axis = np.linspace(0.0, 1.0, n_stages)
    if n_components == 2:
        top = rng.uniform(0.70, 0.88)
        bottom = rng.uniform(0.12, 0.30)
        exponent = rng.uniform(0.85, 1.25)
        light = bottom + (top - bottom) * (1.0 - stage_axis) ** exponent
        light += rng.normal(0.0, 0.015, size=n_stages)
        light = np.clip(light, 0.08, 0.92)
        x = np.vstack([light, 1.0 - light])
    else:
        centers = np.linspace(-0.45, 1.45, n_components)
        widths = rng.uniform(0.40, 0.75, size=n_components)
        weights = []
        for center, width in zip(centers, widths):
            weights.append(np.exp(-0.5 * ((stage_axis - center) / width) ** 2))
        raw = np.vstack(weights)
        raw *= rng.lognormal(mean=0.0, sigma=0.10, size=(n_components, 1))
        raw += 0.05
        x = raw / raw.sum(axis=0, keepdims=True)
    return x


def _solve_bubble_profile(
    x: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    T_ref: float,
    T_min: float,
    T_max: float,
) -> np.ndarray | None:
    n_stages = x.shape[1]
    T = np.zeros(n_stages, dtype=float)
    for j in range(n_stages):
        f_lo = bubble_residual(T_min, x[:, j], a, b, T_ref)
        f_hi = bubble_residual(T_max, x[:, j], a, b, T_ref)
        if not (f_lo <= 0.0 <= f_hi):
            return None
        T[j] = brentq(lambda value: bubble_residual(value, x[:, j], a, b, T_ref), T_min, T_max)
    return T


def _source_terms(x: np.ndarray, y: np.ndarray, L: np.ndarray, V: np.ndarray) -> np.ndarray:
    n_components, n_stages = x.shape
    s = np.zeros((n_components - 1, n_stages), dtype=float)
    for i in range(n_components - 1):
        for j in range(n_stages):
            inflow_liq = L[j - 1] * x[i, j - 1] if j > 0 else 0.0
            inflow_vap = V[j + 1] * y[i, j + 1] if j < n_stages - 1 else 0.0
            outflow = L[j] * x[i, j] + V[j] * y[i, j]
            s[i, j] = outflow - inflow_liq - inflow_vap
    return s


def generate_distillation_cases(
    stage_counts: Sequence[int],
    component_counts: Sequence[int],
    n_cases: int,
    seed: int,
    T_min: float = 320.0,
    T_max: float = 420.0,
    T_ref: float = 370.0,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    cases: list[dict] = []
    case_id = 0
    for n_stages in stage_counts:
        for n_components in component_counts:
            generated = 0
            attempts = 0
            while generated < n_cases:
                attempts += 1
                if attempts > max(2000, 300 * n_cases):
                    raise RuntimeError(f"Could not generate distillation cases for N={n_stages}, C={n_components}.")
                volatility_span = rng.uniform(1.55, 2.10)
                a = np.linspace(volatility_span / 2.0, -volatility_span / 2.0, n_components)
                a += rng.normal(0.0, 0.035, size=n_components)
                b = np.full(n_components, rng.uniform(0.015, 0.022), dtype=float)
                x = _smooth_composition_profile(int(n_components), int(n_stages), rng)
                T = _solve_bubble_profile(x, a, b, T_ref, T_min + 1e-6, T_max - 1e-6)
                if T is None:
                    continue
                K = np.column_stack([synthetic_k_values(T[j], a, b, T_ref) for j in range(n_stages)])
                y = K * x
                if np.max(np.abs(y.sum(axis=0) - 1.0)) > 1e-8:
                    continue
                L = np.full(int(n_stages), rng.uniform(1.05, 1.45), dtype=float)
                V = np.full(int(n_stages), rng.uniform(0.95, 1.35), dtype=float)
                s = _source_terms(x, y, L, V)
                cases.append(
                    {
                        "case_id": case_id,
                        "N_stages": int(n_stages),
                        "N_components": int(n_components),
                        "T_min": float(T_min),
                        "T_max": float(T_max),
                        "T_ref": float(T_ref),
                        "k_a": a,
                        "k_b": b,
                        "L": L,
                        "V": V,
                        "s": s,
                        "T_true": T,
                        "x_true": x,
                        "y_true": y,
                    }
                )
                case_id += 1
                generated += 1
    return cases
