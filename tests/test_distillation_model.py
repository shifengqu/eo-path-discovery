from __future__ import annotations

import numpy as np

from src.models.distillation_bp_synthetic import build_synthetic_distillation_column, true_solution_values
from src.models.distillation_case_generator import generate_distillation_cases


def test_synthetic_distillation_model_is_square_and_satisfied_by_manufactured_solution():
    case = generate_distillation_cases([3], [2], n_cases=1, seed=7)[0]
    system = build_synthetic_distillation_column(case)
    assert len(system.variables) == len(system.equations)
    assert len(system.variables) == case["N_stages"] * (2 * case["N_components"] + 1)
    values = true_solution_values(case)
    residual = system.evaluate_residual_vector(values)
    assert np.linalg.norm(residual, ord=2) < 1e-8
    assert {variable.kind for variable in system.variables} >= {"temperature", "liquid_composition", "vapor_composition"}
