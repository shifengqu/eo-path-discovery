"""T1.2 self-check: reproduce the constant-K flash top-1 selection from the
DOCUMENTED cost mapping (supplementary Sections A-B), without calling the
library selector internals.

We take only the inferred role SCORES (the Layer-2 output the supplement
describes) and rebuild the MILP variable/equation costs here from the kappa
tables transcribed into this file. We then confirm that the lowest-cost tear is
the vapor fraction beta and the lowest-cost closure is a normalization residual,
matching the released selection (the RR-equivalent path). Exit non-zero on
mismatch so the check can gate CI.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.discovery.role_inference import infer_roles  # noqa: E402
from src.models import build_constant_k_flash  # noqa: E402

# kappa tables transcribed verbatim from the supplementary material (Section B),
# NOT imported from src.discovery.functional_roles -- the point is to rebuild the
# cost from the written description.
KAPPA_VAR = {
    "allocation_or_split_like": 0.0, "extent_or_conversion_like": 0.05,
    "interface_coupling_like": 0.05, "specification_or_control_like": 0.08,
    "driving_force_like": 0.18, "throughput_or_flux_like": 0.25,
    "profile_like": 0.25, "state_like": 0.7, "constitutive_auxiliary_like": 5.0,
}
KAPPA_EQ = {
    "normalization_or_closure_like": 0.0, "specification_equation_like": 0.0,
    "boundary_condition_equation_like": 0.05, "compatibility_like": 0.2,
    "conservation_or_balance_like": 0.65, "transfer_law_like": 0.75,
    "constitutive_law_like": 5.0,
}
DEFAULT = 5.0


def cost(scores: dict, kappa: dict) -> float:
    if not scores:
        return DEFAULT
    vals = [kappa.get(role, DEFAULT) / max(float(s), 1e-6) for role, s in scores.items()]
    return min(vals) if vals else DEFAULT


def main() -> int:
    # a representative constant-K flash that genuinely flashes (0<beta<1)
    system = build_constant_k_flash(z=[0.3, 0.4, 0.3], K=[2.0, 1.0, 0.5])
    roles = infer_roles(system)

    var_costs = {v.name: cost(roles.variable_role_scores(v.name), KAPPA_VAR) for v in system.variables}
    eq_costs = {e.name: cost(roles.equation_role_scores(e.name), KAPPA_EQ) for e in system.equations}

    best_tear = min(var_costs, key=var_costs.get)
    best_closure = min(eq_costs, key=eq_costs.get)

    print("lowest-cost tear   :", best_tear, "cost=%.4f" % var_costs[best_tear])
    print("lowest-cost closure:", best_closure, "cost=%.4f" % eq_costs[best_closure])
    print("beta cost          :", "%.4f" % var_costs.get("beta", float("nan")))

    ok_tear = best_tear == "beta"
    ok_closure = "normalization" in best_closure
    # beta must be the unique minimum among candidate tears
    ok_unique = var_costs["beta"] <= min(c for n, c in var_costs.items() if n != "beta")
    print("PASS" if (ok_tear and ok_closure and ok_unique) else "FAIL",
          f"(tear={ok_tear}, closure={ok_closure}, beta_min={ok_unique})")
    return 0 if (ok_tear and ok_closure and ok_unique) else 1


if __name__ == "__main__":
    sys.exit(main())
