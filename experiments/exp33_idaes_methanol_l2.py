"""Discover candidate paths on the largest IDAES methanol flowsheet block.

The experiment extracts the largest irreducible block (177 equations) of the
methanol synthesis flowsheet with recycle, scans role-pruned tear-set
dimensions, applies Jacobian and nonlinear screens, compares structure-only
selection, and executes the leading candidates from bound-midpoint values.

Artifacts: results/idaes/methanol_l2.json + methanol_l2_topk.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.idaes_l2_common import run_l2  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-dim-k", type=int, default=3)
    parser.add_argument("--per-dim-iterations", type=int, default=24)
    parser.add_argument("--pool", type=int, default=40)
    parser.add_argument("--dims", type=int, nargs="+", default=[1, 2, 4, 6, 8, 10, 12])
    parser.add_argument("--probe-grid", type=int, default=5)
    parser.add_argument("--probe-nfev", type=int, default=0)
    parser.add_argument("--execute-top", type=int, default=3)
    return parser.parse_args()


def _build_methanol():
    spec = importlib.util.spec_from_file_location("idaes_l1_inventory", ROOT / "scripts" / "idaes_l1_inventory.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_methanol()


def main() -> None:
    args = parse_args()
    run_l2(
        _build_methanol,
        model_name="idaes_methanol",
        out_stem="methanol_l2",
        dims=list(args.dims),
        per_dim_k=args.per_dim_k,
        per_dim_iterations=args.per_dim_iterations,
        pool=args.pool,
        probe_grid=args.probe_grid,
        probe_nfev=args.probe_nfev,
        execute_top=args.execute_top,
    )


if __name__ == "__main__":
    main()
