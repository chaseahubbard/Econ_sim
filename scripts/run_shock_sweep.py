"""Which interventions help against which shocks, and does the answer change with AI?

    python scripts/run_shock_sweep.py                    # about 1,700 runs, ~30 minutes on 6 workers
    python scripts/run_shock_sweep.py --seeds 1 --policies welfare_state cash_all --shocks none pandemic
    python scripts/run_shock_sweep.py --summary          # rebuild the tables from finished runs

Two grids on the extended model, 12 years each. AI arrives in year 3, every policy starts then, and
the shock hits in year 6:

* **main**: 15 interventions x 10 shocks (and none) x AI none / moderate / fast.
* **jobs**: 6 interventions x 3 shocks x AI moderate / fast x slow / fast creation of new kinds of work.

Every comparison is *paired*: all scenarios with the same seed share people, firms and luck, so
differences come from the policy or the shock. Two numbers matter for each intervention:

* ``damage``: what the shock does under that policy, against the same policy without the shock;
* ``relief``: how much better things are than under the plain welfare state, with the same shock.

Finished runs are kept in ``results/shocks/parts`` and skipped when the script is started again.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from econsim import Economy, make_config  # noqa: E402
from econsim.shocks import Shock  # noqa: E402

YEARS, SHOCK_YEAR = 12, 6.0
AI = ("none", "moderate", "fast")
POLICIES = ("welfare_state", "laissez_faire", "cash_all", "cash_targeted", "energy_cap", "job_retention",
            "credit_backstop", "strategic_reserve", "stimulus", "wage_subsidy", "ubi_floor", "ubi_compute_tax",
            "job_guarantee", "retraining", "sovereign_fund")
SHOCKS = ("none", "energy_crisis", "supply_chain", "war_abroad", "war_home", "pandemic", "financial_crisis",
          "trade_war", "chip_embargo", "ai_outage", "crop_failure")
JOBS_GRID = dict(ai=("moderate", "fast"), jobs=(0.25, 2.5), shocks=("none", "war_abroad", "financial_crisis"),
                 policies=("welfare_state", "cash_targeted", "job_retention", "ubi_floor", "job_guarantee", "retraining"))
# kept as quarterly averages
SERIES = ("gdp_real", "mean_cons_real", "low40_cons_real", "wellbeing_log", "welfare_log_cons", "services_real", "unemployment", "not_looking", "deprivation",
          "price_level", "inflation", "gov_debt_gdp", "gini_income", "labor_share", "ai_task_share", "crisis_spending_gdp",
          "investment_gdp", "bankruptcies", "energy_price", "policy_rate")
KEYS = ["ai", "jobs", "policy", "shock"]


def grid(seeds, policies, shocks, ai, jobs_grid):
    out = [(a, 1.0, p, k, s) for s in range(seeds) for a in ai for k in shocks for p in policies]
    if jobs_grid:
        g = JOBS_GRID
        out += [(a, j, p, k, s) for s in range(seeds) for a in g["ai"] for j in g["jobs"] for k in g["shocks"]
                for p in g["policies"]]
    return out


def run(job, households):
    ai, jobs, policy, shock, seed = job
    cfg = make_config(ai, jobs, policy, model="extended", years=YEARS, seed=seed, n_households=households,
                      shocks=() if shock == "none" else (Shock(shock, start_year=SHOCK_YEAR),))
    df = Economy(cfg).run().dataframe()
    q = df[list(SERIES)].groupby(df.t // 3).mean()
    q.insert(0, "quarter", q.index)
    for k, v in zip(KEYS + ["seed"], (ai, jobs, policy, shock, seed)):
        q.insert(0, k, v)
    return q, float(df.money_drift.abs().max())


def batch(jobs, households):
    r = [run(j, households) for j in jobs]
    return pd.concat([x[0] for x in r], ignore_index=True), max(x[1] for x in r)


def measures(q: pd.DataFrame) -> pd.DataFrame:
    """One row per run: averages over the three years from the start of the shock."""
    s = int(SHOCK_YEAR * 4)
    w = q[(q.quarter >= s) & (q.quarter < s + 12)].groupby(KEYS + ["seed"])
    e = q[q.quarter == s + 11].set_index(KEYS + ["seed"])
    return pd.DataFrame({
        "gdp": w.gdp_real.mean(), "cons": w.mean_cons_real.mean(), "low40": w.low40_cons_real.mean(),
        "wellbeing": w.wellbeing_log.mean(), "private": w.welfare_log_cons.mean(), "services": w.services_real.mean(), "unemp": w.unemployment.mean(), "unemp_peak": w.unemployment.max(),
        "idle": (w.unemployment.mean() + w.not_looking.mean()), "deprivation": w.deprivation.mean(),
        "price": w.price_level.mean(), "gini": w.gini_income.mean(), "debt": e.gov_debt_gdp,
        "spend": w.crisis_spending_gdp.mean(), "ai_share": w.ai_task_share.mean()})


LOGS = ("gdp", "cons", "low40", "services", "price")
POINTS = ("unemp", "unemp_peak", "idle", "deprivation", "gini", "debt", "spend")


def compare(m: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Difference from ``ref`` (same seeds) in % for levels, in points for rates."""
    out = pd.DataFrame({k: 100 * (m[k] / ref[k] - 1) for k in LOGS})
    for k in POINTS:
        out[k] = 100 * (m[k] - ref[k])
    # % change in everyone's living standard that is worth the same. "wellbeing" counts private spending
    # plus public services, "private" only private spending.
    for k in ("wellbeing", "private"):
        out[k] = 100 * (np.exp(m[k] - ref[k]) - 1)
    return out


def paired(m, level, base):
    """Each row against the row that differs only in ``level`` == ``base``."""
    x = m.reset_index()
    keys = [k for k in KEYS + ["seed"] if k != level]
    b = x[x[level] == base].set_index(keys).drop(columns=level)
    idx = pd.MultiIndex.from_frame(x[keys]) if len(keys) > 1 else x[keys[0]]
    ref = b.reindex(idx)
    ref.index = m.index
    return compare(m, ref)


def summarise(q: pd.DataFrame, out: Path) -> None:
    m = measures(q)
    frames = []
    for name, d in (("damage", paired(m, "shock", "none")), ("relief", paired(m, "policy", "welfare_state"))):
        g = d.groupby(KEYS)
        n = g.size()
        t = g.mean().add_suffix("")
        se = (g.std() / np.sqrt(n.to_numpy()[:, None])).add_suffix("_se")
        x = pd.concat([t, se], axis=1).reset_index()
        x.insert(0, "kind", name)
        frames.append(x)
    pd.concat(frames, ignore_index=True).round(4).to_csv(out / "effects.csv", index=False)
    m.groupby(KEYS).mean().round(4).reset_index().to_csv(out / "levels.csv", index=False)
    q.groupby(KEYS + ["quarter"])[list(SERIES)].mean().round(4).reset_index().to_csv(out / "paths.csv.gz", index=False)

    d = frames[0]
    print("\nWhat each shock does under the welfare state (three-year average; GDP and low-income spending in %, jobless in points)")
    x = d[(d.policy == "welfare_state") & (d.shock != "none") & (d.jobs == 1.0)]
    print(x.pivot(index="shock", columns="ai", values=["gdp", "low40", "unemp"]).round(1).to_string())
    r = frames[1]
    for ai in dict.fromkeys(r.ai):
        x = r[(r.ai == ai) & (r.jobs == 1.0)]
        print(f"\nBetter or worse than the welfare state, AI {ai}: change in wellbeing (private spending plus public services), %")
        print(x.pivot(index="policy", columns="shock", values="wellbeing").round(1).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--households", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument("--policies", nargs="+", default=list(POLICIES))
    ap.add_argument("--shocks", nargs="+", default=list(SHOCKS))
    ap.add_argument("--ai", nargs="+", default=list(AI))
    ap.add_argument("--no-jobs-grid", action="store_true")
    ap.add_argument("--summary", action="store_true", help="only rebuild the tables")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "shocks")
    a = ap.parse_args()
    parts = a.out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        jobs = grid(a.seeds, a.policies, a.shocks, a.ai, not a.no_jobs_grid)
        # batches of one seed, AI path and shock: workers then rebuild the starting economy rarely
        groups: dict[str, list] = {}
        for j in jobs:
            groups.setdefault(f"s{j[4]}_{j[0]}_j{j[1]:g}_{j[3]}", []).append(j)
        todo = {k: v for k, v in groups.items() if not (parts / f"{k}_{len(v)}_{a.households}.csv.gz").exists()}
        print(f"{len(jobs)} runs in {len(groups)} batches, {len(todo)} batches to do")
        t0, done = time.time(), 0
        with ProcessPoolExecutor(a.workers) as ex:
            fs = {ex.submit(batch, v, a.households): k for k, v in todo.items()}
            for f in as_completed(fs):
                k = fs[f]
                df, drift = f.result()
                if drift > 1e-3:
                    raise RuntimeError(f"money leak of {drift} in {k}")
                df.to_csv(parts / f"{k}_{len(todo[k])}_{a.households}.csv.gz", index=False)
                done += 1
                if done % 10 == 0 or done == len(todo):
                    dt = time.time() - t0
                    print(f"{done}/{len(todo)} batches, {dt / 60:.1f} min, about {dt / done * (len(todo) - done) / 60:.0f} min left",
                          flush=True)
        (a.out / "manifest.json").write_text(json.dumps({
            "years": YEARS, "shock_year": SHOCK_YEAR, "seeds": a.seeds, "households": a.households, "runs": len(jobs),
            "policies": a.policies, "shocks": a.shocks, "ai": a.ai, "jobs_grid": None if a.no_jobs_grid else JOBS_GRID}, indent=1))
    q = pd.concat([pd.read_csv(p, keep_default_na=False) for p in sorted(parts.glob("*.csv.gz"))], ignore_index=True)
    q = q.drop_duplicates(KEYS + ["seed", "quarter"])
    summarise(q, a.out)


if __name__ == "__main__":
    main()
