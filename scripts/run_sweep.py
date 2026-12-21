#!/usr/bin/env python3
"""Sweep the economy over levels of AI usefulness, new-work creation and other drivers.

Every agent is algorithmic unless --llm-policy is given, so a sweep costs nothing but CPU.

Suites (each writes results/sweep/<suite>/):

* ``levels``      AI usefulness 0-4 (1 slow, 2 moderate, 3 fast, 4 AGI, interpolated in
                  between) x new-work creation 0-4x the medium rate, fixed welfare-state
                  policy, plus a no-AI reference.
* ``sensitivity`` One driver at a time around fast AI and medium new-work creation: compute
                  supply, preference for human-made goods, retraining speed, firm adoption
                  speed, task substitutability, AI tool boost, AI cost decline, human-only work.
* ``response``    How the policymaker responds: a fixed welfare state (strength 0) against an
                  adaptive rule at strength 1 and 2, across AI usefulness x new-work creation.
                  ``--llm-policy MODEL`` adds a Claude policymaker (one decision a year) in the
                  same cells through the Claude Code CLI on a subscription login.

    python scripts/run_sweep.py --suite all --seeds 2
    python scripts/run_sweep.py --suite response --llm-policy claude-haiku-5-5          # prints estimate
    python scripts/run_sweep.py --suite response --llm-policy claude-haiku-5-5 --llm-only --yes

Outputs: ``summary.csv`` (one row per cell, averaged over seeds), ``yearly.csv`` (yearly means
per cell and year, averaged over seeds), ``timeseries.csv.gz`` (every month of every run, not
committed), ``decisions.csv`` (policymaker decisions), ``meta.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from econsim import Economy, make_config  # noqa: E402

AI_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
JOB_LEVELS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)

# driver: (where, field, levels, label, how to show a level)
SENSITIVITY = {
    "compute_growth": ("ai", "compute_growth", (None, 0.6, 0.35, 0.2), "Compute supply growth per year",
                       lambda v: "unlimited" if v is None else f"{v:.0%}"),
    "human_preference": ("sim", "human_preference", (0.0, 0.25, 0.5, 0.75), "Preference for human-made goods",
                         lambda v: f"{v:g}"),
    "retrain_time": ("sim", "retrain_time", (0.5, 1.0, 1.5, 2.0), "Time to retrain (x normal)", lambda v: f"{v:g}x"),
    "firm_adoption_speed": ("ai", "firm_adoption_speed", (0.03, 0.06, 0.10, 0.20), "Firm AI adoption speed",
                            lambda v: f"{v:.0%}/mo"),
    "task_sigma": ("sim", "task_sigma", (0.4, 0.7, 0.9, 1.3), "Task substitutability (sigma)", lambda v: f"{v:g}"),
    "augmentation_max": ("ai", "augmentation_max", (0.0, 0.75, 1.5, 3.0), "AI tool boost to workers",
                         lambda v: f"{v:g}"),
    "cost_decline": ("ai", "cost_decline", (0.10, 0.20, 0.35, 0.50), "AI cost decline per year",
                     lambda v: f"{v:.0%}"),
    "human_only_share": ("ai", "human_only_share", (0.0, 0.08, 0.20, 0.35), "Work reserved for humans",
                         lambda v: f"{v:.0%}"),
}
SENS_BASE = dict(ai=3.0, jobs=1.0)

RESPONSE_AI = (1.0, 2.0, 3.0, 4.0)
RESPONSE_JOBS = (0.25, 1.0, 4.0)
RESPONSE_STRENGTHS = (0.0, 1.0, 2.0)

# monthly columns kept in yearly.csv
YEARLY = ["unemployment", "long_term_unemp", "labor_share", "ai_task_share", "gdp_real", "median_cons_real",
          "p10_cons_real", "welfare_log_cons", "gini_income", "gini_wealth", "top1_wealth", "deprivation",
          "poverty_rate", "gov_debt_gdp", "new_occ_emp_share", "n_occupations", "median_wage_real",
          "p10_wage_real", "p90_wage_real", "p90_p10_wage", "adoption", "firms_using_ai", "labor_productivity",
          "ai_profit_share", "profit_share", "ubi_real", "transfers_gdp", "tax_revenue_gdp", "training_share",
          "retrain_starts", "mean_unemp_months", "essentials_cost", "compute_scarcity", "inflation",
          "human_only_emp_share", "ai_price"]
LEVERS = ["income_tax", "corporate_tax", "compute_tax", "ubi", "ubi_from_compute_tax", "ui_replacement",
          "retrain_subsidy"]


@dataclass(frozen=True)
class Cell:
    suite: str
    cell: str  # unique id within the suite
    ai: object  # float level or preset name
    jobs: float
    seed: int = 0
    policymaker: str = "fixed"  # fixed | rule:<strength> | llm:<model>
    driver: str = ""
    level: object = None
    ai_over: tuple = ()
    sim_over: tuple = ()


def cells(suite: str, seeds: int, llm_model: str | None = None, llm_only: bool = False) -> list[Cell]:
    S = range(seeds)
    out = []
    if suite == "levels":
        out += [Cell("levels", f"ai={a:g}|jobs={j:g}", a, j, s) for a in AI_LEVELS for j in JOB_LEVELS for s in S]
        out += [Cell("levels", "no AI", "none", 1.0, s) for s in S]
    elif suite == "sensitivity":
        for d, (where, fld, levels, _, _) in SENSITIVITY.items():
            for v in levels:
                kw = {"ai_over": ((fld, v),)} if where == "ai" else {"sim_over": ((fld, v),)}
                out += [Cell("sensitivity", f"{d}={v}", SENS_BASE["ai"], SENS_BASE["jobs"], s, driver=d, level=v, **kw)
                        for s in S]
    elif suite == "response":
        pms = [] if llm_only else [f"rule:{k:g}" for k in RESPONSE_STRENGTHS]
        if llm_model:
            pms.append(f"llm:{llm_model}")
        for a in RESPONSE_AI:
            for j in RESPONSE_JOBS:
                for pm in pms:
                    out += [Cell("response", f"ai={a:g}|jobs={j:g}|{pm}", a, j, s, policymaker=pm) for s in S]
    else:
        raise ValueError(suite)
    return out


def build(c: Cell, households: int, firms: int, years: float):
    cfg = make_config(c.ai, c.jobs, "welfare_state", seed=c.seed, n_households=households, n_firms=firms,
                      years=years)
    if c.ai_over:
        cfg = replace(cfg, ai=replace(cfg.ai, **dict(c.ai_over)))
    if c.sim_over:
        cfg = replace(cfg, **dict(c.sim_over))
    return cfg


def run_cell(c: Cell, households: int, firms: int, years: float, effort: str = "low"):
    from econsim.llm_agents import ClaudeCodeBackend, LLMPolicyController, RulePolicyBackend
    cfg = build(c, households, firms, years)
    ctrls, be = [], None
    if c.policymaker.startswith("rule:"):
        be = RulePolicyBackend(float(c.policymaker[5:]))
    elif c.policymaker.startswith("llm:"):
        be = ClaudeCodeBackend(model=c.policymaker[4:], effort=effort, max_workers=1, max_calls=int(years) + 2)
    if be is not None:
        ctrls.append(LLMPolicyController(be))
    t0 = time.time()
    error = None
    econ = Economy(cfg, controllers=ctrls)
    try:
        econ.run()
    except RuntimeError as e:  # usage limit reached in an LLM run: keep what ran
        error = str(e)[:300]
    df = econ.dataframe()
    for k, v in dict(suite=c.suite, cell=c.cell, ai=str(c.ai), jobs=c.jobs, seed=c.seed, policymaker=c.policymaker,
                     driver=c.driver, level=str(c.level)).items():
        df[k] = v
    dec = []
    for ctrl in ctrls:
        for e in ctrl.log:
            dec.append({"suite": c.suite, "cell": c.cell, "seed": c.seed, "policymaker": c.policymaker,
                        "t": e["t"], "year": round(e["t"] / 12, 2), **{k: v for k, v in (e["applied"] or {}).items()},
                        "rationale": (e["decision"] or {}).get("rationale", "")})
    usage = {}
    if be is not None and hasattr(be, "input_tokens"):
        usage = {"calls": be.calls, "fallbacks": be.fallbacks_used, "input_tokens": be.input_tokens,
                 "output_tokens": be.output_tokens, "cache_read_tokens": be.cache_read_tokens,
                 "cost_usd": round(be.cost_usd, 4), "errors": be.errors[:5], "models": sorted(be.models_used)}
    return df, dec, {"cell": c.cell, "seed": c.seed, "seconds": round(time.time() - t0, 1), "error": error, **usage}


def _star(a):
    return run_cell(*a)


def _safe_star(a):
    """run_cell that reports a failure instead of raising, so one bad run can't sink a suite."""
    import traceback
    try:
        return run_cell(*a)
    except Exception as e:  # noqa: BLE001
        return None, [], {"cell": a[0].cell, "seed": a[0].seed, "seconds": 0, "error": f"{type(e).__name__}: {e}",
                          "trace": traceback.format_exc()[-1500:]}


def _run_file(runs_dir: str, c: Cell) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "=.-" else "_" for ch in c.cell)
    return os.path.join(runs_dir, f"{safe}__seed{c.seed}.pkl")


def summarize(ts: pd.DataFrame, ai_start_year: float = 3.0, window: float = 5.0) -> pd.DataFrame:
    rows = []
    keys = ["suite", "cell", "ai", "jobs", "policymaker", "driver", "level"]
    for (cell, seed), d in ts.groupby(["cell", "seed"], sort=False):
        d = d.sort_values("t")
        pre = d[(d.year >= ai_start_year - 2) & (d.year < ai_start_year)]
        end = d[d.year >= d.year.max() - window]
        post = d[d.year >= ai_start_year]
        u12 = post.unemployment.rolling(12, min_periods=1).mean()
        r = {k: d[k].iat[0] for k in keys}
        r["seed"] = seed
        for k in YEARLY:
            r[f"{k}_end"] = end[k].mean()
        r["unemployment_peak"] = u12.max()
        r["unemployment_avg"] = post.unemployment.mean()
        r["years_unemp_over_10"] = (u12 > 0.10).sum() / 12
        r["deprivation_avg"] = post.deprivation.mean()
        r["gdp_growth_x"] = end.gdp_real.mean() / pre.gdp_real.mean()
        r["median_cons_growth_x"] = end.median_cons_real.mean() / pre.median_cons_real.mean()
        r["p10_cons_growth_x"] = end.p10_cons_real.mean() / pre.p10_cons_real.mean()
        r["welfare_cum"] = (post.welfare_log_cons - pre.welfare_log_cons.mean()).mean()
        r["years"] = float(d.year.max() + 1 / 12)
        rows.append(r)
    out = pd.DataFrame(rows)
    num = [c for c in out.select_dtypes("number").columns if c not in keys + ["seed"]]
    agg = out.groupby(keys, sort=False, dropna=False)[num].mean().reset_index()
    agg["n_seeds"] = out.groupby(keys, sort=False, dropna=False).size().values
    return agg


def yearly(ts: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    ts = ts.assign(yr=(ts.t // 12).astype(int))
    keys = ["suite", "cell", "ai", "jobs", "policymaker", "driver", "level"]
    y = ts.groupby(keys + ["seed", "yr"], dropna=False)[YEARLY].mean().reset_index()
    if len(decisions):  # lever settings in force during each year (decided at the end of the year before)
        dd = decisions.assign(yr=(decisions.t // 12).astype(int) + 1)
        y = y.merge(dd[["cell", "seed", "yr", *[k for k in LEVERS if k in dd]]], on=["cell", "seed", "yr"], how="left")
        y = y.sort_values(["cell", "seed", "yr"])
        lev = [k for k in LEVERS if k in y]
        y[lev] = y.groupby(["cell", "seed"])[lev].ffill()
    num = [c for c in y.columns if c not in keys + ["seed", "yr"]]
    return y.groupby(keys + ["yr"], dropna=False)[num].mean().reset_index()


def estimate_llm(specs: list[Cell], years: float, effort: str):
    """Price an LLM-policymaker sweep from the pilot's measured tokens per call (no request sent)."""
    from econsim.llm_agents import AnthropicBackend
    n = sum(1 for c in specs if c.policymaker.startswith("llm:"))
    calls = n * max(0, int(years - 3.0))
    model = next((c.policymaker[4:] for c in specs if c.policymaker.startswith("llm:")), None)
    pin, pout = AnthropicBackend.PRICES.get(model, (4.0, 20.0))
    # measured through claude -p at low effort: a policymaker decision is ~1,900 input tokens (written
    # to the prompt cache) and 400-1,000 output tokens (Haiku 5.5 writes the longer replies)
    per = (1900 * pin * 1.25 + 1000 * pout) / 1e6
    return n, calls, model, calls * per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", help="levels | sensitivity | response | all")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--households", type=int, default=20_000)
    ap.add_argument("--years", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default="results/sweep")
    ap.add_argument("--llm-policy", default=None, help="model for a Claude policymaker arm in the response suite")
    ap.add_argument("--llm-only", action="store_true", help="run only the LLM cells of the response suite")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--yes", action="store_true", help="send the LLM requests (otherwise only print the estimate)")
    ap.add_argument("--resume", action="store_true", help="reuse runs already saved in <out>/<suite>/runs/")
    a = ap.parse_args()
    firms = max(20, a.households // 125)
    names = ["levels", "sensitivity", "response"] if a.suite == "all" else [a.suite]
    for name in names:
        specs = cells(name, a.seeds, a.llm_policy if name == "response" else None, a.llm_only)
        n_llm, calls, model, usd = estimate_llm(specs, a.years, a.effort)
        if n_llm:
            print(f"{name}: {n_llm} runs with a {model} policymaker, ~{calls} calls, "
                  f"~${usd:.2f} at API prices (billed to the Claude subscription via the Claude Code CLI)")
            if not a.yes:
                print("  nothing sent: add --yes to run them")
                specs = [c for c in specs if not c.policymaker.startswith("llm:")]
                if not specs:
                    continue
        out = os.path.join(a.out, name + ("_llm" if a.llm_only else ""))
        os.makedirs(out, exist_ok=True)
        workers = a.workers or max(1, min(len(specs), (os.cpu_count() or 2) - 2))
        print(f"== {name}: {len(specs)} runs, {a.households} households, {a.years:g} years, {workers} workers",
              flush=True)
        t0 = time.time()
        frames, decs, metas, failed = [], [], [], []
        runs_dir = os.path.join(out, "runs")  # one file per finished run, so a crash loses nothing
        os.makedirs(runs_dir, exist_ok=True)
        todo = []
        for c in specs:
            f = _run_file(runs_dir, c)
            if a.resume and os.path.exists(f):
                df, dec, meta = pd.read_pickle(f)
                frames.append(df)
                decs += dec
                metas.append(meta)
            else:
                todo.append(c)
        if a.resume:
            print(f"  reusing {len(specs) - len(todo)} saved runs, {len(todo)} to run", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_safe_star, (c, a.households, firms, a.years, a.effort)): c for c in todo}
            for i, fut in enumerate(as_completed(futs)):
                c = futs[fut]
                df, dec, meta = fut.result()
                if df is None:
                    failed.append(meta)
                    print(f"  FAILED {meta['cell']} seed={meta['seed']}: {meta['error']}", flush=True)
                    continue
                pd.to_pickle((df, dec, meta), _run_file(runs_dir, c))
                frames.append(df)
                decs += dec
                metas.append(meta)
                if (i + 1) % 10 == 0 or i + 1 == len(todo) or meta.get("error"):
                    print(f"  [{i + 1}/{len(todo)}] {meta['cell']} seed={meta['seed']} ({meta['seconds']:.0f}s)"
                          + (f" ERROR {meta['error']}" if meta.get("error") else ""), flush=True)
        if failed:
            print(f"  {len(failed)} runs failed; rerun with --resume to retry only those", flush=True)
            with open(os.path.join(out, "failed.json"), "w") as f:
                json.dump(failed, f, indent=2)
        if not frames:
            continue
        order = {(c.cell, c.seed): i for i, c in enumerate(specs)}
        frames.sort(key=lambda d: order.get((d["cell"].iat[0], int(d["seed"].iat[0])), 0))
        ts = pd.concat(frames, ignore_index=True)
        dec = pd.DataFrame(decs)
        ts.to_csv(os.path.join(out, "timeseries.csv.gz"), index=False)
        summarize(ts).to_csv(os.path.join(out, "summary.csv"), index=False)
        yearly(ts, dec).to_csv(os.path.join(out, "yearly.csv"), index=False, float_format="%.6g")
        if len(dec):
            dec.to_csv(os.path.join(out, "decisions.csv"), index=False)
        llm = [m for m in metas if "calls" in m]
        meta = {"suite": name, "runs": len(frames), "failed": len(failed), "seeds": a.seeds, "households": a.households, "firms": firms,
                "years": a.years, "seconds": round(time.time() - t0), "llm_policy": a.llm_policy if llm else None}
        if llm:
            meta["llm"] = {k: sum(m[k] for m in llm) for k in ("calls", "fallbacks", "input_tokens", "output_tokens",
                                                                "cache_read_tokens", "cost_usd")}
            meta["llm"]["errors"] = [e for m in llm for e in m["errors"]][:20] + [m["error"] for m in llm if m["error"]]
            meta["llm"]["models"] = sorted({x for m in llm for x in m["models"]})
            meta["llm"]["effort"] = a.effort
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"   wrote {out}/ ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
