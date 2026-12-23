"""A closer look at the tools made for a shock, with more random seeds than the full sweep.

    python scripts/check_crisis_tools.py --seeds 12      # about 2 minutes on 6 workers

The full sweep (run_shock_sweep.py) averages three seeds, too few to see effects below about one percent.
This repeats the energy crisis and the banking crisis, with no AI and with fast AI, for the tools meant for
them, with the sweep's settings and measures. Writes results/shocks/closer_look.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_shock_sweep as sweep  # noqa: E402

TOOLS = {"energy_crisis": ("energy_cap", "strategic_reserve", "cash_targeted"),
         "financial_crisis": ("credit_backstop", "job_retention", "cash_targeted")}
SHOW = ("wellbeing", "low40", "gdp", "unemp", "debt")


def block(job):
    shock, ai, seed, households = job
    sweep.YEARS = 9  # the measures use the three years from the start of the shock in year 6
    return pd.concat([sweep.run((ai, 1.0, p, shock, seed), households)[0] for p in ("welfare_state",) + TOOLS[shock]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--households", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument("--out", type=Path, default=sweep.ROOT / "results" / "shocks" / "closer_look.csv")
    a = ap.parse_args()
    jobs = [(k, ai, s, a.households) for s in range(a.seeds) for k in TOOLS for ai in ("none", "fast")]
    with ProcessPoolExecutor(a.workers) as ex:
        q = pd.concat(ex.map(block, jobs), ignore_index=True)
    d = sweep.paired(sweep.measures(q), "policy", "welfare_state")
    g = d[d.index.get_level_values("policy") != "welfare_state"].groupby(["shock", "ai", "policy"])[list(SHOW)]
    out = pd.concat([g.mean(), g.sem().add_suffix("_se")], axis=1).round(3)
    out.insert(0, "seeds", a.seeds)
    out.reset_index().to_csv(a.out, index=False)
    print("Against the welfare state with the same shock (mean, +/- two standard errors)")
    print(pd.DataFrame({k: [f"{m:+.2f} +/- {2 * s:.2f}" for m, s in zip(out[k], out[k + "_se"])] for k in SHOW}, index=out.index).to_string())


if __name__ == "__main__":
    main()
