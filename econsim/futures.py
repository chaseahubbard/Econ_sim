"""AI futures for the projections (rules: ``projections/PLAN.md``, runner: ``scripts/project.py``).

Nobody knows how AI will develop, so a projection here is not one run but hundreds: every future draws its own AI path
and its own guess about how the economy reacts. The history tests then say how wrong the model tends to be, and that
error is added on top (``Errors``).
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import history as H
from .config import AIScenario, LimitsConfig, SimConfig, ai_level, job_creation, make_config
from .model import Economy, logistic
from .shocks import SHOCK_KINDS, Shock

ROOT = Path(__file__).resolve().parents[1]
FIRST_YEAR, TODAY, YEARS = 2022, 2026, 25  # the model starts in 2022, AI arrives in 2023, the last year is 2046
GROWTH_WITHOUT_AI = 0.012  # yearly rise in productivity when AI is left out
# Room for new occupations and products over 25 years (the usual limits run out when there is a lot of new work). Fewer spare
# places for firms (about 200 is the most ever used) keep the big tables small, which makes runs half again as fast on Windows.
LIMITS = dict(max_firms=280, max_occupations=230, max_sectors=48)

# name: (lowest, highest, "lin" or "log" spacing, what it means)
AI_INPUTS = {
    "level": (0.5, 4.0, "lin", "How capable AI gets in the end"),
    "halfway": (5.0, 25.0, "log", "Years from 2023 until it is halfway there"),
    "suddenness": (1.5, 4.0, "lin", "How gradual the climb is"),
    "robot_lag": (1.2, 2.5, "lin", "How much longer robots take than software"),
    "price_fall": (0.10, 0.50, "lin", "Yearly fall in AI's price"),
    "price_floor": (0.02, 0.20, "log", "Lowest price AI reaches"),
    "adoption": (0.01, 0.15, "log", "How fast firms adopt AI"),
    "tool_boost": (0.2, 2.5, "lin", "Boost to people who use AI as a tool"),
    "human_only": (0.04, 0.40, "lin", "Work reserved for people"),
    "oversight": (0.003, 0.10, "log", "Human supervision AI needs"),
    "computing": (0.15, 1.50, "log", "Yearly growth of computing capacity"),
}
ECONOMY_INPUTS = {
    "new_work": (0.0, 3.0, "lin", "New kinds of work"),
    "retraining": (0.5, 2.0, "log", "Time it takes to retrain"),
    "pay_falls": (0.2, 0.8, "lin", "How easily pay falls"),
    "investment": (12.0, 24.0, "lin", "How slowly firms expand"),
}
TASTE_INPUTS = {
    "human_made": (0.0, 0.6, "lin", "Buyers' preference for human-made"),
    "profits_abroad": (0.0, 0.6, "lin", "AI profits going abroad"),
}
INPUTS = {**AI_INPUTS, **TASTE_INPUTS, **ECONOMY_INPUTS}
# Shortages that last (rules and sources: ``projections/SHORTAGES.md``). The pace is what supply can serve at most, savings included.
SUPPLY_INPUTS = {
    "energy": (0.03, 0.10, "log", "How fast energy supply can grow"),
    "materials": (0.025, 0.08, "log", "How fast mining can grow"),
    "land": (0.003, 0.03, "lin", "How fast usable land can grow"),
    "building": (0.06, 0.20, "log", "How fast construction can grow"),
    "build_time": (6.0, 30.0, "log", "How long building takes"),
}
POWER_INPUTS = {
    "grid": (0.002, 0.02, "log", "New power for data centres a year"),
    "power_saving": (0.10, 0.35, "lin", "Yearly fall in power AI needs"),
}
SHORTAGE_INPUTS = {**SUPPLY_INPUTS, **POWER_INPUTS}
# How far firms cut energy use when it gets dear, at once and after some years. Set so that 3.5% less energy (the oil lost in
# 1973, about 7% of the world's oil) costs about 2.5% of GDP, as it did in the US.
SAVE_ENERGY = dict(energy_sigma=0.10, energy_sigma_long=0.42)
SUDDEN = ("energy_crisis", "supply_chain", "war_abroad", "crop_failure", "chip_embargo")  # shortages that come and go
SINGLE = {"power": ("energy", "grid"), "materials": ("materials",), "land": ("land",), "building": ("building", "build_time"), "computing": ()}

# Futures are grouped by the share of today's work AI could do in 2030, whoever pays for it and whether or not anybody
# uses it. The odds are the average ones 69 economists gave to three similar descriptions (Forecasting Research Institute 2026).
GROUPS = {"slow": (0.0, 0.10), "moderate": (0.10, 0.50), "rapid": (0.50, 1.01)}
ODDS = {"slow": 0.386, "moderate": 0.474, "rapid": 0.140}
# Futures must fit today. People who use AI at work say it saves them about 5% of their hours, so in 2026 the gain of a
# user has to lie between 2% and 15%, and AI on its own may do at most 5% of all work.
GAIN_TODAY, AI_SHARE_TODAY = (0.02, 0.15), 0.05


# ---------------------------------------------------------------- drawing futures
def spread(n: int, inputs: dict, seed: int) -> dict:
    """``n`` even draws per input (Latin hypercube): each input covers its whole range, in unrelated order."""
    rng, out = np.random.default_rng(seed), {}
    for k, (lo, hi, scale, _) in inputs.items():
        u = (rng.permutation(n) + rng.random(n)) / n
        out[k] = lo * (hi / lo) ** u if scale == "log" else lo + (hi - lo) * u
    return out


def ai_path(f: dict) -> AIScenario:
    base = ai_level(f["level"])
    r = f["robot_lag"]
    # order: cognitive, social, physical, creative; the presets have the same ranking
    late = (1.0, 1 + 0.55 * (r - 1), r, 1 + 0.25 * (r - 1))
    return replace(base, name="future", start_year=1.0, mid_years=tuple(f["halfway"] * x for x in late), steep_years=f["suddenness"],
                   cost_decline=f["price_fall"], cost_floor=f["price_floor"], firm_adoption_speed=f["adoption"],
                   augmentation_max=f["tool_boost"], human_only_share=f["human_only"], oversight_min=f["oversight"],
                   compute_growth=f["computing"])


def with_shortages(rows: list[dict], inputs: dict, seed: int) -> list[dict]:
    """The same futures, each with its own draw of how tight the physical limits are."""
    d = spread(len(rows), inputs, seed)
    return [{**r, **{k: float(v[i]) for k, v in d.items()}} for i, r in enumerate(rows)]


def sudden_shortages(seed: int, with_ai: bool) -> tuple:
    """Shortages that hit without warning, about as often as in the past, from 2026 on."""
    rng, out = np.random.default_rng([seed, 40961]), []
    for kind in SUDDEN:
        u, z = rng.random(12 * YEARS), rng.standard_normal(12 * YEARS)
        busy = 0
        for t in range(12 * (TODAY - FIRST_YEAR), 12 * YEARS):
            if u[t] < SHOCK_KINDS[kind]["hazard"] / 12 and t >= busy and (with_ai or kind != "chip_embargo"):
                out.append(Shock(kind, start_year=t / 12, size=float(np.clip(math.exp(0.4 * z[t] - 0.08), 0.3, 2.0))))
                busy = t + sum(SHOCK_KINDS[kind]["profile"])
    return tuple(out)


def only(f: dict, which: str) -> dict:
    """The same future with one kind of shortage and always enough of the rest. (Computers limit AI in all of them.)"""
    ample = {**dict.fromkeys(("energy", "materials", "land", "building", "grid"), math.inf), "build_time": 1.0}
    return {**f, **{k: v for k, v in ample.items() if k not in SINGLE[which]}}


def limits(f: dict) -> LimitsConfig:
    c = LimitsConfig(on=True, start_year=float(TODAY - FIRST_YEAR), energy_growth=f["energy"], material_growth=f["materials"], land_growth=f["land"],
                     building_growth=f["building"], build_months=f["build_time"])
    return replace(c, grid_growth=f["grid"], ai_power_saving=f["power_saving"]) if "grid" in f else c


def scenario(f: dict, seed: int, households: int, with_ai: bool = True) -> SimConfig:
    cfg = make_config("none", float(f["new_work"]), "welfare_state", model="extended", years=float(YEARS), seed=seed,
                      n_households=households, tfp_growth=GROWTH_WITHOUT_AI, retrain_time=f["retraining"],
                      wage_down_rigidity=f["pay_falls"], policy_start_year=0.0, **LIMITS)
    cfg = replace(cfg, macro=replace(cfg.macro, invest_months=f["investment"]))
    if "energy" in f:
        cfg = replace(cfg, limits=limits(f), macro=replace(cfg.macro, **SAVE_ENERGY))
    if f.get("sudden"):
        cfg = replace(cfg, shocks=sudden_shortages(seed, with_ai))
    if with_ai:
        cfg = replace(cfg, ai=ai_path(f), human_preference=f["human_made"], start=replace(cfg.start, ai_foreign_share=f["profits_abroad"]))
    return cfg


@lru_cache(maxsize=1)
def todays_work():
    """Skills needed, difficulty and share of jobs of every occupation in the model's starting economy."""
    e = Economy(make_config("none", model="extended", n_households=4000, years=1))
    n = np.bincount(e.h_occ[e.h_firm >= 0], minlength=e.K).astype(float)
    on = n > 0
    return e.occ_req[on], e.occ_cx[on], n[on] / n.sum()


def ability(ai: AIScenario, year: float) -> np.ndarray:
    """AI's level in thinking, social, physical and creative work (same formula as the model)."""
    start, top, mid = (np.array(x) for x in (ai.cap_start, ai.cap_max, ai.mid_years))
    x0, yrs = logistic(-mid / ai.steep_years), year - FIRST_YEAR - ai.start_year
    return start + (top - start) * (logistic((yrs - mid) / ai.steep_years) - x0) / (1 - x0)


def tool_gain(ai: AIScenario, year: float) -> float:
    """How much more a person gets done with AI as a tool, for work made up entirely of what tools help with."""
    return float(ai.augmentation_max * (ability(ai, year)[0] - ai.cap_start[0]))


def could_do(ai: AIScenario, year: float) -> float:
    """Share of today's work AI could do in ``year`` at usable quality, before price, trust, law or adoption."""
    req, cx, share = todays_work()
    A = ability(ai, year)
    q = np.exp((req * np.log(logistic((A[None, :] - cx[:, None]) / ai.softness) + 1e-12)).sum(1))
    lo, hi = ai.usable_quality
    return float(share @ np.clip((q - lo) / (hi - lo), 0, 1))


def group_of(share: float) -> str:
    return next(g for g, (lo, hi) in GROUPS.items() if lo <= share < hi)


def draw(per_group: int, seed: int, pool: int = 60000) -> list[dict]:
    """The same number of futures in every group, in the order they turn up in one large even draw that fits today."""
    d, left, out = spread(pool, INPUTS, seed), dict.fromkeys(GROUPS, per_group), []
    for i in range(pool):
        f = {k: float(v[i]) for k, v in d.items()}
        ai = ai_path(f)
        if not GAIN_TODAY[0] <= tool_gain(ai, TODAY + 0.5) <= GAIN_TODAY[1]:
            continue
        f.update({f"could_do_{y}": could_do(ai, y + 0.5) for y in (2030, 2036, 2046)})
        g = group_of(f["could_do_2030"])
        if left[g]:
            left[g] -= 1
            out.append({"group": g, **f})
        if not any(left.values()):
            return out
    raise RuntimeError(f"pool too small: {left}")


# ---------------------------------------------------------------- running one future
MEASURES = ("gdp", "unemployment", "no_job", "pay", "low40", "labour_share", "ai_share", "top10_income", "inflation", "debt", "gdp_fixed_prices")
# With shortages also: prices of energy, raw materials and land relative to normal, share of building orders that wait, share of
# energy that AI uses, how much the lack of computing raises AI's price, and the share of wanted AI work that is not delivered.
SCARCITY = {"energy_scarcity": 1.0, "material_scarcity": 1.0, "land_scarcity": 1.0, "building_queue": 0.0, "ai_energy_share": 0.0, "compute_scarcity": 1.0, "ai_refused": 0.0}


def run(cfg: SimConfig) -> np.ndarray:
    """Yearly averages of ``MEASURES`` and, with shortages, ``SCARCITY`` (years x measures).

    Amounts are in real terms with price weights renewed every year, as statistical offices do. The model's own real GDP keeps
    the prices of the first year, which would exaggerate growth if AI made only some goods very cheap."""
    e = Economy(cfg)
    sold, spent, inner = [], [], e._firm_finance

    def counting():  # goods have just been sold and prices not been changed yet
        on = np.flatnonzero(e.f_revenue > 0)
        by = lambda x: np.bincount(e.f_sector[on], weights=x[on], minlength=e.S)
        spent.append(by(e.f_revenue))
        sold.append(by(e.f_revenue / np.maximum(e.f_price, 1e-9)))
        inner()

    e._firm_finance = counting
    d = e.run().dataframe()
    if float(d.money_drift.abs().max()) > 1e-3:
        raise RuntimeError("money leak")
    y = (d.t // 12).to_numpy()
    n = int(y.max()) + 1
    q, v = (np.array([np.sum(x[12 * i:12 * i + 12], 0) for i in range(n)]) for x in (sold, spent))
    amount = chained(q, v)
    price = v.sum(1) / amount
    mean = lambda s: np.bincount(y, weights=s.to_numpy()) / np.bincount(y)
    real = lambda s: mean(s * d.price_level) / price  # the model's own price level out, the chained one in
    short = [mean(d[k].fillna(v)) for k, v in SCARCITY.items()] if cfg.limits.on else []  # nothing is short before 2026
    return np.column_stack([
        amount, mean(d.unemployment), 1 - mean(d.employment_rate), real(d.mean_wage_real), real(d.low40_cons_real), mean(d.labor_share),
        mean(d.ai_task_share), mean(d.top10_income), mean(d.inflation), mean(d.gov_debt_gdp), mean(d.gdp_real), *short])


def chained(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Quantity index over sectors (rows are years): growth of each sector weighted by its share of spending in both years."""
    out = [1.0]
    for a in range(1, len(q)):
        on = (q[a - 1] > 0) & (q[a] > 0)
        w = 0.5 * (v[a - 1, on] / v[a - 1, on].sum() + v[a, on] / v[a, on].sum())
        out.append(out[-1] * math.exp(float(w @ np.log(q[a, on] / q[a - 1, on]))))
    return np.array(out) * v[0].sum()


# ---------------------------------------------------------------- how wrong the model tends to be
RICH = "AUS AUT BEL CAN CHE DEU DNK ESP FIN FRA GBR GRC IRL ITA JPN KOR NLD NOR NZL SWE USA".split()
AHEAD = 20
WIDER = 1.4  # without it the 80% bands held only 66% (GDP) and 73% (unemployment) of past events (``scripts/project.py --check``)


def kind_scales(target: str, skip: str | None = None, seed: int = 1) -> dict:
    """For each kind of past event: real effect / the model's effect, with its standard error (drift taken out of both)."""
    with open(ROOT / "results" / "history" / "predictions2.csv", encoding="utf-8", newline="") as fh:
        pred = {r["event"]: r for r in csv.DictReader(fh)}
    groups = defaultdict(list)
    for e in H.load_fresh(outcomes=True):
        if e.y[target] is not None and e.kind != skip:
            base = float(pred[e.id][f"{target}_drift"])
            groups[e.kind].append((e.y[target] - base, float(pred[e.id][f"{target}_round2"]) - base))
    rng, out = np.random.default_rng(seed), {}
    slope = lambda a, m: (a * m).sum(-1) / np.maximum((m * m).sum(-1), 1e-9)
    for k, x in groups.items():
        a, m = np.array(x).T
        pick = rng.integers(0, len(a), (2000, len(a)))
        out[k] = (float(slope(a, m)), float(slope(a[pick], m[pick]).std()), len(a))
    return out


def new_kind(scales: dict) -> tuple[float, float]:
    """What to expect for a kind of event that is not in the list: average scale, and how far a new kind may be from it
    (random-effects average of DerSimonian and Laird)."""
    k, se = np.array([v[0] for v in scales.values()]), np.array([v[1] for v in scales.values()])
    w = 1 / se ** 2
    Q = float((w * (k - (w @ k) / w.sum()) ** 2).sum())
    tau2 = max(0.0, (Q - (len(k) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w = 1 / (se ** 2 + tau2)
    return float(w @ k / w.sum()), math.sqrt(tau2 + 1 / w.sum())


def rich_countries() -> tuple[dict, dict]:
    """Yearly growth and unemployment of 21 rich countries, put together from the files of the history test."""
    num = lambda v: float(v) if v not in ("", None) else None
    after = {}
    with open(H.DATA.parent / "outcomes_round2.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            after[r["kind"], r["country"], r["year"]] = r
    growth, jobless = defaultdict(dict), defaultdict(dict)
    for name in ("quiet_years.csv", "events.csv", "events_round2.csv"):
        with open(H.DATA.parent / name, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                r = {**r, **after.get((r.get("kind"), r["country"], r["year"]), {})}
                c, y = r["country"], int(r["year"])
                trend, g0, g1, u = (num(r.get(k)) for k in ("trend", "gdp0", "gdp1", "unemp"))
                if c not in RICH:
                    continue
                if u is not None:
                    jobless[c][y - 1] = u  # the files give the year before
                if None not in (trend, g0):
                    growth[c][y] = trend + g0
                    if g1 is not None:
                        growth[c].setdefault(y + 1, trend + g1 - g0)
    return growth, jobless


def ordinary_errors() -> dict:
    """How far rich countries ended up from a simple forecast made 1 to 20 years earlier, one row per country and starting
    year: GDP in log points, unemployment in points. Both are three-year averages around the target year."""
    growth, jobless = rich_countries()
    fill = lambda d: np.interp(np.arange(min(d), max(d) + 1), sorted(d), [d[y] for y in sorted(d)])
    rows = []
    for c in RICH:
        g, u, g0, u0 = fill(growth[c]), fill(jobless[c]), min(growth[c]), min(jobless[c])
        level = np.concatenate([[0.0], np.cumsum(np.log1p(g / 100))])  # level[i] is the end of year g0 - 1 + i
        for y in range(max(g0 + 7, u0), min(max(growth[c]), max(jobless[c])) - AHEAD):
            i, j = y - g0 + 1, y - u0
            smooth = lambda x, k, h: x[k + h - 1:k + h + 2].mean()
            rows.append((c, y, float(np.median(g[i - 8:i])), u[j], [100 * (smooth(level, i, h) - level[i]) for h in range(1, AHEAD + 1)],
                         [smooth(u, j, h) - u[j] for h in range(1, AHEAD + 1)]))
    trend, u0 = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
    out = {"who": [(r[0], r[1]) for r in rows]}
    for name, x, y in (("gdp", trend, np.array([r[4] for r in rows])), ("unemployment", u0, np.array([r[5] for r in rows]))):
        X = np.column_stack([np.ones(len(x)), x])
        out[name] = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return out


class Errors:
    """Draws of everything the history tests say can go wrong besides the AI path itself."""

    def __init__(self, skip: str | None = None):
        # effects that never reach the unemployment figures were already taken out of the model's side (``unseen``)
        self.scale = {"gdp": new_kind(kind_scales("gdp1", skip)), "unemployment": new_kind(kind_scales("du", skip))}
        self.ordinary = ordinary_errors()

    def draw(self, n: int, seed: int = 5, wider: float = WIDER) -> dict:
        rng = np.random.default_rng(seed)
        z, row = rng.standard_normal(n), rng.integers(0, len(self.ordinary["who"]), n)
        # one z for both: kinds whose GDP effect the model overstates are also the ones whose job losses it overstates
        out = {f"{k}_scale": np.maximum(0.0, m + wider * s * z) for k, (m, s) in self.scale.items()}
        return {**out, **{k: wider * self.ordinary[k][row] for k in ("gdp", "unemployment")}}


def quantiles(x, w, at=(0.1, 0.25, 0.5, 0.75, 0.9)) -> list[float]:
    """Weighted quantiles."""
    o = np.argsort(x)
    c = np.cumsum(np.asarray(w, float)[o])
    return np.interp(np.array(at) * c[-1], c - 0.5 * np.asarray(w, float)[o], np.asarray(x)[o]).tolist()
