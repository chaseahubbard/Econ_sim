#!/usr/bin/env python3
"""Run the standard experiment suites and write results + charts + HTML report.

Examples
--------
    python scripts/run_experiments.py --suite quick              # ~1 min smoke test
    python scripts/run_experiments.py --suite all --seeds 3      # full study
    python scripts/run_experiments.py --suite policies --households 50000 --seeds 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd  # noqa: E402

from econsim.config import CRISIS_PACKAGES, POLICY_PRESETS  # noqa: E402
from econsim.experiments import RunSpec, Scale, grid, run_grid, summarize  # noqa: E402


def suites(seeds):
    S = tuple(range(seeds))
    pols = tuple(p for p in POLICY_PRESETS if p not in CRISIS_PACKAGES)  # crisis tools need the extended model
    return {
        # How far and how fast AI goes, crossed with how fast new work appears.
        "ladder": grid(ai=("none", "slow", "moderate", "fast", "agi"), innovation=("low", "medium", "high"), seeds=S),
        # Who gains from augmentation: skill-biased vs. equalising AI tools.
        "augmentation": [
            RunSpec(ai, "medium", "welfare_state", s, label=f"{ai}|bias={b:+.1f}|breadth={br}",
                    ai_overrides=(("augmentation_skill_bias", b), ("breadth", br)))
            for ai in ("moderate", "fast") for b in (-1.0, 0.0, 1.0, 2.0) for br in (0.0, 0.8) for s in S
        ],
        # Distribution regimes under strong AI.
        "policies": grid(ai=("moderate", "fast", "agi"), policy=pols, seeds=S),
        "quick": grid(ai=("none", "fast"), policy=("welfare_state", "ubi_compute_tax"), seeds=(0,)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="quick", help="ladder | augmentation | policies | quick | all")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--households", type=int, default=20_000)
    ap.add_argument("--firms", type=int, default=None)
    ap.add_argument("--years", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    firms = a.firms or max(20, a.households // 125)
    scale = Scale(a.households, firms, a.years)
    names = ["ladder", "augmentation", "policies"] if a.suite == "all" else [a.suite]
    all_s = suites(a.seeds)
    for name in names:
        out = os.path.join(a.out, name)
        os.makedirs(out, exist_ok=True)
        specs = all_s[name]
        print(f"== {name}: {len(specs)} runs, {scale.n_households} households, {scale.years:.0f} years", flush=True)
        t0 = time.time()
        ts = run_grid(specs, scale, workers=a.workers)
        ts.to_csv(os.path.join(out, "timeseries.csv.gz"), index=False)
        sm = summarize(ts)
        sm.to_csv(os.path.join(out, "summary.csv"), index=False)
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump({"suite": name, "runs": len(specs), "seeds": a.seeds, "households": scale.n_households,
                       "firms": scale.n_firms, "years": scale.years, "seconds": round(time.time() - t0)}, f, indent=2)
        print(f"   wrote {out}/ ({time.time() - t0:.0f}s)", flush=True)
    if not a.no_report:
        from econsim.report import build_report
        path = build_report(a.out)
        print(f"report: {path}")


if __name__ == "__main__":
    main()
