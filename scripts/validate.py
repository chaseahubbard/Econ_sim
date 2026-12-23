"""Check the extended model against real-world patterns.

    python scripts/validate.py                 # ~1-2 minutes on 6 workers
    python scripts/validate.py --seeds 12 --households 10000
    python scripts/validate.py --limits        # with lasting shortages of energy, materials, land and building

Two parts:

1. **Everyday behaviour.** Twenty years without AI or shocks: levels (unemployment, inflation, labour
   share...) and business-cycle statistics (how volatile investment and consumption are relative to
   GDP, Okun's coefficient...), each next to a range seen in real economies.
2. **Responses to shocks.** Each seed runs with and without a shock. The difference is the effect,
   compared with published estimates of real episodes.

Targets are ranges, not points, because real economies differ. Misses are printed as misses. The model
was calibrated against these ranges on seeds 0-5, so passing shows a fit, not an independent proof;
``--first-seed 100`` repeats the check with luck the calibration never saw.
Writes ``results/validation.json``.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from econsim import Economy, LimitsConfig, futures, make_config  # noqa: E402
from econsim.shocks import Shock  # noqa: E402

SHOCK_YEAR = 1.0
IRF_YEARS = 7.0
IRF_KINDS = ("energy_crisis", "supply_chain", "war_abroad", "war_home", "pandemic", "financial_crisis", "trade_war",
             "crop_failure", "confidence_slump")

# key: (label, low, high, unit, source)
FACTS = {
    "unemployment": ("Unemployment rate", 0.04, 0.075, "%", "advanced economies, normal times"),
    "inflation": ("Inflation, per year", 0.010, 0.030, "%", "2% targets"),
    "labor_share": ("Labour share of income", 0.55, 0.66, "%", "OECD range"),
    "investment_gdp": ("Investment / GDP", 0.13, 0.24, "%", "OECD range"),
    "imports_gdp": ("Imports / GDP", 0.11, 0.35, "%", "large advanced economies"),
    "gini_income": ("Income Gini (after tax)", 0.27, 0.39, "", "OECD range"),
    "gini_wealth": ("Wealth Gini", 0.65, 0.88, "", "OECD range"),
    "p90_p10_wage": ("Wage gap, 90th / 10th percentile", 2.5, 5.0, "x", "OECD range"),
    "spell": ("Unemployment spell so far, months", 4.0, 9.0, "", "US and Europe, normal times"),
    "price_freq": ("Share of prices changed per month", 0.09, 0.15, "%", "Nakamura-Steinsson: prices last 7-9 months"),
    "exit_rate": ("Firms closing per year", 0.03, 0.12, "%", "US and EU business registers"),
    "sd_gdp": ("GDP volatility (cycle, std. dev.)", 0.010, 0.022, "%", "US: about 1.5% (HP filter)"),
    "rel_c": ("Consumption volatility / GDP volatility", 0.4, 1.0, "x", "US: about 0.8"),
    "rel_i": ("Investment volatility / GDP volatility", 2.0, 5.0, "x", "US private investment about 4.6x GDP, total less"),
    "corr_u": ("Correlation of unemployment with GDP", -0.98, -0.6, "", "strongly countercyclical"),
    "okun": ("Okun coefficient (unemployment per % of GDP)", -0.65, -0.3, "", "Ball, Leigh & Loungani: -0.45 for the US"),
    "ac_gdp": ("GDP persistence (quarterly autocorrelation)", 0.6, 0.95, "", "about 0.84 in the US"),
    "corr_pi": ("Correlation of inflation with GDP a year earlier", 0.0, 0.7, "", "inflation lags the cycle"),
}
# shock: [(measure, label, low, high, unit, source)]
RESPONSES = {
    "energy_crisis": [("gdp_y2", "GDP, second year", -3.0, -0.5, "%", "Bachmann et al.: -0.5 to -3% for Germany without Russian energy")],
    "war_abroad": [("gdp_y1", "GDP, first year", -2.5, -0.7, "%", "Fed staff on Ukraine: about -1.5% after a year"),
                   ("infl_y1", "Inflation, first year", 0.7, 2.6, "pts", "Fed staff on Ukraine: about +1.3 points")],
    "war_home": [("gdp_y5", "GDP, five years on", -32.0, -15.0, "%", "Federle et al.: -20 to -30%"),
                 ("infl_peak", "Inflation, peak", 6.0, 18.0, "pts", "Federle et al.: +6 to +15 points")],
    "pandemic": [("cons_trough", "Consumption, worst month", -22.0, -10.0, "%", "about -15% in the US in spring 2020")],
    "financial_crisis": [("gdp_trough", "GDP, worst quarter", -7.0, -2.5, "%", "US 2007-09: -4.3% from peak to trough"),
                         ("unemp_peak", "Unemployment, peak", 2.0, 6.0, "pts", "US 2007-09: +5 points")],
    "trade_war": [("price_y2", "Price level, second year", 0.8, 2.8, "%", "Yale Budget Lab 2025: +1.5 to 2.3%"),
                  ("gdp_y2", "GDP, second year", -1.5, -0.2, "%", "Yale Budget Lab 2025: -0.5 points of growth a year"),
                  ("unemp_y2", "Unemployment, second year", 0.05, 1.0, "pts", "Yale Budget Lab 2025: +0.3 to 0.5 points")],
}


def hp(x, lam=1600.0):
    """Cyclical part of a series (Hodrick-Prescott filter)."""
    n = len(x)
    D = np.diff(np.eye(n), 2, axis=0)
    return x - np.linalg.solve(np.eye(n) + lam * D.T @ D, x)


def facts(df: pd.DataFrame) -> dict:
    d = df[df.t >= 12]
    q = d.groupby(d.t // 3).mean(numeric_only=True)
    y, c, i = (hp(np.log(q[k].to_numpy())) for k in ("gdp_real", "mean_cons_real", "investment_real"))
    u, pi = hp(q.unemployment.to_numpy()), hp(q.inflation.to_numpy())
    return {
        "unemployment": d.unemployment.mean(), "inflation": (d.price_level.iloc[-1] / d.price_level.iloc[0]) ** (12 / (len(d) - 1)) - 1,
        "labor_share": d.labor_share.mean(), "investment_gdp": d.investment_gdp.mean(), "imports_gdp": d.imports_gdp.mean(),
        "gini_income": d.gini_income.mean(), "gini_wealth": d.gini_wealth.mean(), "p90_p10_wage": d.p90_p10_wage.mean(),
        "spell": d.mean_unemp_months.mean(), "price_freq": d.price_change_share.mean(),
        "exit_rate": 12 * (d.bankruptcies / d.n_firms).mean(),
        "sd_gdp": y.std(), "rel_c": c.std() / y.std(), "rel_i": i.std() / y.std(),
        "corr_u": np.corrcoef(u, y)[0, 1], "okun": np.polyfit(y, u, 1)[0], "ac_gdp": np.corrcoef(y[1:], y[:-1])[0, 1],
        "corr_pi": np.corrcoef(pi[4:], y[:-4])[0, 1],
    }


PATHS = ("gdp_real", "mean_cons_real", "price_level", "unemployment")


def effects(runs, bases) -> tuple[dict, dict]:
    """Effect of a shock: seed-averaged paths with it, compared with the same seeds without it.
    (Averaging first keeps the luck of single seeds out of peaks and troughs.)"""
    m, b = ({k: np.mean([r[k] for r in rs], 0) for k in PATHS} for rs in (runs, bases))
    s = int(SHOCK_YEAR * 12)
    g, c, p = (100 * (m[k] / b[k] - 1) for k in PATHS[:3])
    u = 100 * (m["unemployment"] - b["unemployment"])
    smooth = lambda x: np.convolve(x, np.ones(3) / 3, "valid")  # noqa: E731
    yr = lambda x, k: float(x[s + 12 * (k - 1): s + 12 * k].mean())  # noqa: E731
    infl = np.array([p[t] - p[t - 12] for t in range(s, len(p))])
    out = {"gdp_y1": yr(g, 1), "gdp_y2": yr(g, 2), "gdp_y5": yr(g, 5), "gdp_trough": float(smooth(g[s:]).min()),
           "cons_trough": float(c[s:].min()), "infl_y1": float(p[s + 11]), "infl_peak": float(infl.max()),
           "price_y2": yr(p, 2), "unemp_y2": yr(u, 2), "unemp_peak": float(smooth(u[s:]).max())}
    return out, {"gdp": g, "price": p, "unemployment": u, "consumption": c}


def limited(cfg, on):
    """The same economy, with lasting shortages switched on as in the AI futures."""
    return replace(cfg, limits=LimitsConfig(on=True), macro=replace(cfg.macro, **futures.SAVE_ENERGY)) if on else cfg


def job(a):
    kind, seed, n, limits = a
    if kind == "facts":
        cfg = make_config("none", model="extended", years=20, seed=seed, n_households=n)
        return kind, seed, facts(Economy(limited(cfg, limits)).run().dataframe())
    # one worker does a seed's no-shock run and all its shocks, so the starting economy is built once
    runs = {}
    for k in ("base",) + kind:
        shocks = () if k == "base" else (Shock(k, start_year=SHOCK_YEAR),)
        cfg = make_config("none", model="extended", years=IRF_YEARS, seed=seed, n_households=n, shocks=shocks)
        df = Economy(limited(cfg, limits)).run().dataframe()
        runs[k] = {c: df[c].to_numpy() for c in PATHS}
    return "irf", seed, runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--first-seed", type=int, default=0, help="use other seeds than the calibration did (0-5)")
    ap.add_argument("--households", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument("--limits", action="store_true", help="energy, materials, land and building can run short")
    ap.add_argument("--out", type=Path, help="default: results/validation.json, or validation_limits.json with --limits")
    a = ap.parse_args()
    a.out = a.out or ROOT / "results" / ("validation_limits.json" if a.limits else "validation.json")
    t0 = time.time()
    split = (IRF_KINDS[::2], IRF_KINDS[1::2])
    seeds = range(a.first_seed, a.first_seed + a.seeds)
    jobs = [("facts", s, a.households, a.limits) for s in seeds] + [(k, s, a.households, a.limits) for s in seeds for k in split]
    base, shocked, quiet = [], {k: [] for k in IRF_KINDS}, {k: [] for k in IRF_KINDS}
    with ProcessPoolExecutor(a.workers) as ex:
        for kind, seed, res in ex.map(job, jobs):
            if kind == "facts":
                base.append(res)
            else:
                for k in res:
                    if k != "base":
                        shocked[k].append(res[k])
                        quiet[k].append(res["base"])
    irf, paths = {}, {}
    for k in IRF_KINDS:
        irf[k], paths[k] = effects(shocked[k], quiet[k])
    B = pd.DataFrame(base)
    rows = []

    def show(v, unit):
        return f"{100 * v:.1f}%" if unit == "%" else f"{v:.2f}{unit}"
    print(f"\nEVERYDAY BEHAVIOUR  ({a.seeds} seeds, 20 years, no AI, no shocks)")
    for k, (label, lo, hi, unit, src) in FACTS.items():
        v = float(B[k].mean())
        ok = lo <= v <= hi
        rows.append({"group": "facts", "key": k, "label": label, "value": v, "sd": float(B[k].std()), "low": lo, "high": hi,
                     "unit": unit, "source": src, "ok": ok})
        print(f"  {'ok  ' if ok else 'MISS'} {label:<48}{show(v, unit):>8}   real {show(lo, unit)} to {show(hi, unit)}   ({src})")
    print("\nRESPONSES TO SHOCKS  (difference from the same seed without the shock)")
    for k, checks in RESPONSES.items():
        for m, label, lo, hi, unit, src in checks:
            v = irf[k][m]
            ok = lo <= v <= hi
            rows.append({"group": k, "key": m, "label": label, "value": v, "low": lo, "high": hi,
                         "unit": unit, "source": src, "ok": ok})
            print(f"  {'ok  ' if ok else 'MISS'} {k:<17}{label:<28}{v:+7.2f} {unit:<4} real {lo:+.1f} to {hi:+.1f}   ({src})")
    print("\nALL SHOCKS  (seed averages; GDP and prices in %, unemployment in points)")
    T = pd.DataFrame(irf).T
    print(T[["gdp_y1", "gdp_y2", "gdp_y5", "gdp_trough", "cons_trough", "infl_y1", "infl_peak", "price_y2", "unemp_y2", "unemp_peak"]]
          .round(2).to_string())
    hits = sum(r["ok"] for r in rows)
    print(f"\n{hits} of {len(rows)} checks inside the real-world range. {time.time() - t0:.0f} s")
    a.out.parent.mkdir(exist_ok=True)
    a.out.write_text(json.dumps({
        "seeds": a.seeds, "households": a.households, "checks": rows, "shock_year": SHOCK_YEAR,
        "responses": irf, "paths": {k: {m: np.round(x, 3).tolist() for m, x in v.items()} for k, v in paths.items()},
    }, indent=1, default=float))


if __name__ == "__main__":
    main()
