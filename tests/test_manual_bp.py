from __future__ import annotations

import numpy as np

from src.models.distillation_bp_synthetic import build_synthetic_distillation_column
from src.models.distillation_case_generator import generate_distillation_cases
from src.solvers.manual_bp import solve_manual_bp


def test_manual_bp_oracle_recovers_manufactured_solution():
    case = generate_distillation_cases([3], [2], n_cases=1, seed=11)[0]
    system = build_synthetic_distillation_column(case)
    result = solve_manual_bp(system)
    assert result["success"]
    assert result["residual_norm"] < 1e-7
    assert np.max(np.abs(result["T_bp"] - case["T_true"])) < 1e-5
    assert np.max(np.abs(result["x_bp"] - case["x_true"])) < 1e-6
    assert np.max(np.abs(result["y_bp"] - case["y_true"])) < 1e-6
