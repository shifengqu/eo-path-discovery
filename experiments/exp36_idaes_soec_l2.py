"""exp36: IDAES SOEC cell-level block ladder L2 (mission section 9).

Thin wrapper over the shared runner: largest irreducible block (850) of the
SolidOxideCell (herring replication configuration, operating conditions fixed,
zero Helmholtz exposure). Budgets are tighter than methanol because the block
is ~5x larger; the dimension list and probe grid are reduced accordingly.

Expected coordinate family per mission: current-density / potential / water
utilization / temperature-like variables.

Artifacts: results/idaes/soec_l2.json + soec_l2_topk.csv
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
    parser.add_argument("--per-dim-k", type=int, default=2)
    parser.add_argument("--per-dim-iterations", type=int, default=12)
    parser.add_argument("--pool", type=int, default=40)
    parser.add_argument("--dims", type=int, nargs="+", default=[1, 4, 8, 12])
    parser.add_argument("--probe-grid", type=int, default=3)
    parser.add_argument("--probe-nfev", type=int, default=0, help="0 = 25*(n+1); n=850 makes this ~21k")
    parser.add_argument("--execute-top", type=int, default=1)
    parser.add_argument("--milp-time-limit", type=float, default=15.0)
    return parser.parse_args()


def _build_soec():
    spec = importlib.util.spec_from_file_location("idaes_l1_inventory", ROOT / "scripts" / "idaes_l1_inventory.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_soec_cell()


def main() -> None:
    args = parse_args()
    run_l2(
        _build_soec,
        model_name="idaes_soec_cell",
        out_stem="soec_l2",
        dims=list(args.dims),
        per_dim_k=args.per_dim_k,
        per_dim_iterations=args.per_dim_iterations,
        pool=args.pool,
        probe_grid=args.probe_grid,
        probe_nfev=args.probe_nfev,
        execute_top=args.execute_top,
        milp_time_limit=args.milp_time_limit,
    )


if __name__ == "__main__":
    main()
