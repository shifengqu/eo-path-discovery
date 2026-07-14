from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.solvers.manual_rr import solve_rachford_rice


def generate_flash_cases(
    components: Sequence[int],
    n_cases: int,
    seed: int,
    k_min: float = 0.2,
    k_max: float = 5.0,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    cases: list[dict] = []
    case_id = 0
    for nc in components:
        generated = 0
        attempts = 0
        while generated < n_cases:
            attempts += 1
            if attempts > max(10000, 2000 * n_cases):
                raise RuntimeError(f"Could not generate enough two-phase cases for Nc={nc}.")
            z = rng.dirichlet(np.ones(int(nc)))
            log_k = rng.uniform(np.log(k_min), np.log(k_max), size=int(nc))
            K = np.exp(log_k)
            if not (np.any(K > 1.0) and np.any(K < 1.0)):
                continue
            rr = solve_rachford_rice(z, K)
            if not rr["success"]:
                continue
            cases.append(
                {
                    "case_id": case_id,
                    "Nc": int(nc),
                    "z": z,
                    "K": K,
                    "F": 1.0,
                    "beta_rr": float(rr["beta"]),
                    "x_rr": rr["x"],
                    "y_rr": rr["y"],
                }
            )
            case_id += 1
            generated += 1
    return cases

