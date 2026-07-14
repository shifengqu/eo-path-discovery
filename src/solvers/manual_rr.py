from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import brentq


def rachford_rice_residual(beta: float, z: Sequence[float], K: Sequence[float]) -> float:
    z_arr = np.array(z, dtype=float)
    k_arr = np.array(K, dtype=float)
    denom = 1.0 + float(beta) * (k_arr - 1.0)
    if np.any(np.isclose(denom, 0.0)):
        return float(np.inf)
    return float(np.sum(z_arr * (k_arr - 1.0) / denom))


def solve_rachford_rice(
    z: Sequence[float],
    K: Sequence[float],
    tol: float = 1e-12,
    maxiter: int = 100,
) -> dict:
    z_arr = np.array(z, dtype=float)
    k_arr = np.array(K, dtype=float)
    z_arr = z_arr / np.sum(z_arr)
    rr0 = rachford_rice_residual(0.0, z_arr, k_arr)
    rr1 = rachford_rice_residual(1.0, z_arr, k_arr)
    if not (rr0 > 0.0 and rr1 < 0.0):
        return {
            "success": False,
            "beta": None,
            "x": None,
            "y": None,
            "residual_norm": None,
            "failure_reason": "no_two_phase_root",
            "rr0": rr0,
            "rr1": rr1,
        }
    beta = float(
        brentq(
            lambda b: rachford_rice_residual(b, z_arr, k_arr),
            0.0,
            1.0,
            xtol=tol,
            rtol=tol,
            maxiter=maxiter,
        )
    )
    x = z_arr / (1.0 + beta * (k_arr - 1.0))
    y = k_arr * x
    residuals = []
    residuals.extend(z_arr - (1.0 - beta) * x - beta * y)
    residuals.extend(y - k_arr * x)
    residuals.append(float(np.sum(x) - 1.0))
    residuals.append(float(np.sum(y) - 1.0))
    return {
        "success": True,
        "beta": beta,
        "x": x,
        "y": y,
        "residual_norm": float(np.linalg.norm(np.array(residuals, dtype=float), ord=2)),
        "failure_reason": "",
        "rr0": rr0,
        "rr1": rr1,
    }

