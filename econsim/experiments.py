"""Run grids of scenarios in parallel and summarise them.

A run is identified by (ai, innovation, policy, seed, overrides). ``run_grid`` farms runs
out to worker processes and returns one long DataFrame of monthly records with the run's
identifiers attached. ``summarize`` collapses each run into headline numbers.
"""
from __future__ import annotations

import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Iterable

import numpy as np
import pandas as pd

from .config import make_config
from .model import Economy


@dataclass(frozen=True)
class RunSpec:
    ai: str = "moderate"
    innovation: str = "medium"
    policy: str = "welfare_state"
    seed: int = 0
    label: str = ""
    ai_overrides: tuple = ()  # (("augmentation_skill_bias", 1.0), ...)
    sim_overrides: tuple = ()  # (("task_sigma", 0.5), ...)

    @property
    def name(self) -> str:
        return self.label or f"{self.ai}|{self.innovation}|{self.policy}"


@dataclass
class Scale:
    n_households: int = 20_000
    n_firms: int = 160
    years: float = 30.0


def build_config(spec: RunSpec, scale: Scale):
    cfg = make_config(spec.ai, spec.innovation, spec.policy, seed=spec.seed,
                      n_households=scale.n_households, n_firms=scale.n_firms, years=scale.years)
    if spec.ai_overrides:
        cfg = replace(cfg, ai=replace(cfg.ai, **dict(spec.ai_overrides)))
    if spec.sim_overrides:
        cfg = replace(cfg, **dict(spec.sim_overrides))
    return cfg


def run_one(spec: RunSpec, scale: Scale) -> pd.DataFrame:
    cfg = build_config(spec, scale)
    t0 = time.time()
    econ = Economy(cfg).run()
    df = econ.dataframe()
    df["ai"], df["innovation"], df["policy"], df["seed"], df["run"] = (
        spec.ai, spec.innovation, spec.policy, spec.seed, spec.name)
    df["ai_start_year"] = cfg.ai.start_year
    df.attrs["seconds"] = time.time() - t0
    df.attrs["events"] = econ.events
    return df


def _run_star(args):
    return run_one(*args)


def run_grid(specs: Iterable[RunSpec], scale: Scale | None = None, workers: int | None = None,
             verbose: bool = True) -> pd.DataFrame:
    specs = list(specs)
    scale = scale or Scale()
    workers = workers or max(1, min(len(specs), os.cpu_count() or 1))
    t0 = time.time()
    frames = []
    if workers == 1:
        for i, s in enumerate(specs):
            frames.append(run_one(s, scale))
            if verbose:
                print(f"  [{i + 1}/{len(specs)}] {s.name} seed={s.seed}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, df in enumerate(ex.map(_run_star, [(s, scale) for s in specs])):
                frames.append(df)
                if verbose:
                    print(f"  [{i + 1}/{len(specs)}] {df['run'].iat[0]} seed={df['seed'].iat[0]} "
                          f"({df.attrs['seconds']:.0f}s)", flush=True)
    if verbose:
        print(f"  {len(specs)} runs in {time.time() - t0:.0f}s")
    return pd.concat(frames, ignore_index=True)


def grid(ai=("moderate",), innovation=("medium",), policy=("welfare_state",), seeds=(0,), **kw) -> list[RunSpec]:
    return [RunSpec(a, i, p, s, **kw) for a, i, p, s in itertools.product(ai, innovation, policy, seeds)]


# --------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------
HEADLINE = {
    "unemployment": "Unemployment rate",
    "labor_share": "Labour share of GDP",
    "ai_task_share": "Share of task work done by AI",
    "gdp_real": "Real GDP",
    "median_cons_real": "Median real consumption",
    "p10_cons_real": "10th-percentile real consumption",
    "welfare_log_cons": "Welfare (mean log consumption)",
    "gini_income": "Income Gini",
    "gini_wealth": "Wealth Gini",
    "top1_wealth": "Top-1% wealth share",
    "deprivation": "Share below subsistence",
    "gov_debt_gdp": "Public debt / annual GDP",
    "new_occ_emp_share": "Employment in new occupations",
    "median_wage_real": "Median real wage",
    "p90_p10_wage": "90/10 wage ratio (employed)",
    "jg_share": "Share of households in job-guarantee work",
    "adoption": "Share of households using AI tools",
}


def summarize(ts: pd.DataFrame, window_years: float = 5.0) -> pd.DataFrame:
    """One row per run (averaged over seeds): end-of-horizon averages, peaks, and change vs
    the pre-AI period."""
    rows = []
    for (run, seed), d in ts.groupby(["run", "seed"], sort=False):
        d = d.sort_values("t")
        start = d["ai_start_year"].iat[0]
        pre = d[(d.year >= start - 2) & (d.year < start)]
        end = d[d.year >= d.year.max() - window_years]
        post = d[d.year >= start]
        r = {"run": run, "seed": seed, "ai": d.ai.iat[0], "innovation": d.innovation.iat[0],
             "policy": d.policy.iat[0]}
        for k in HEADLINE:
            r[f"{k}_end"] = end[k].mean()
            r[f"{k}_pre"] = pre[k].mean()
        r["unemployment_peak"] = post.unemployment.rolling(12, min_periods=1).mean().max()
        r["unemployment_avg"] = post.unemployment.mean()
        r["deprivation_avg"] = post.deprivation.mean()
        r["years_unemp_over_15"] = (post.unemployment.rolling(12, min_periods=1).mean() > 0.15).sum() / 12
        r["gdp_growth_x"] = r["gdp_real_end"] / r["gdp_real_pre"]
        r["median_cons_growth_x"] = r["median_cons_real_end"] / r["median_cons_real_pre"]
        r["p10_cons_growth_x"] = r["p10_cons_real_end"] / r["p10_cons_real_pre"]
        r["welfare_gain"] = r["welfare_log_cons_end"] - r["welfare_log_cons_pre"]
        r["welfare_cum"] = (post.welfare_log_cons - r["welfare_log_cons_pre"]).mean()
        rows.append(r)
    out = pd.DataFrame(rows)
    num = out.select_dtypes("number").columns.drop("seed")
    agg = out.groupby(["run", "ai", "innovation", "policy"], sort=False)[list(num)].mean().reset_index()
    agg["n_seeds"] = out.groupby(["run"], sort=False).size().values
    return agg


def seed_bands(ts: pd.DataFrame, metric: str, freq_months: int = 3) -> pd.DataFrame:
    """Mean and 10-90% band across seeds for ``metric`` by run and year (for plotting)."""
    d = ts[ts.t % freq_months == 0]
    g = d.groupby(["run", "year"])[metric]
    return pd.DataFrame({"mean": g.mean(), "lo": g.quantile(0.1), "hi": g.quantile(0.9)}).reset_index()
