"""T2.3: bootstrap 95% CI for the probe-score vs execution Spearman correlation.

Resamples the U3 candidate-path table (probe_score, execution_success_rate) with
replacement and recomputes Spearman, reporting the percentile 95% CI. Fixed seed.
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / "results/logs/u3_rank_predictive_power.csv")))
probe = np.array([float(r["probe_score"]) for r in rows])
succ = np.array([float(r["execution_success_rate"]) for r in rows])
n = len(rows)
point = float(spearmanr(probe, succ)[0])

rng = np.random.default_rng(20260709)
B = 10000
boots = np.empty(B)
for b in range(B):
    idx = rng.integers(0, n, n)
    boots[b] = spearmanr(probe[idx], succ[idx])[0]
boots = boots[np.isfinite(boots)]
lo, hi = np.percentile(boots, [2.5, 97.5])

out = {"n_paths": n, "spearman_point": round(point, 4),
       "bootstrap_B": B, "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4),
       "excludes_zero": bool(hi < 0 or lo > 0), "seed": 20260709}
(ROOT / "results/logs/spearman_bootstrap.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
