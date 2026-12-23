"""Past events the model is marked on (rules: ``history/PROTOCOL.md``, runner: ``scripts/backtest.py``).

Each event in ``history/events.csv`` holds a country's situation the year before, the measured size of a shock, and
what happened to GDP, unemployment and inflation. This module turns the first two into a scenario without names or
dates, splits the events into a tuning half and a held-back half, and scores predictions, the model's or a simple rule's.
"""
from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from .config import SimConfig, StartConfig, make_config
from .shocks import SHOCK_KINDS, MeasuredShock

FOLDER = Path(__file__).resolve().parents[1] / "history"
DATA = FOLDER / "events.csv"  # round one: 156 events
FRESH, FRESH_OUTCOMES = FOLDER / "events_round2.csv", FOLDER / "outcomes_round2.csv"  # round two: 406 more
QUIET_YEARS = FOLDER / "quiet_years.csv"
KINDS = {"war": "War", "bank": "Banking crisis", "disaster": "Disaster", "harvest": "Harvest failure",
         "energy": "Energy price jump", "export": "Export slump", "pandemic": "Pandemic"}
TARGETS = ("gdp0", "gdp1", "du", "dpi")  # GDP in years one and two, unemployment, inflation
CAPS = {"gdp0": 25.0, "gdp1": 25.0, "du": 10.0, "dpi": 20.0}
QUIET = {"gdp0": 2.81, "gdp1": 4.99}  # average distance from trend in years without any event (select_events.js)
QUIET_DRIFT = {"gdp0": 2.51, "gdp1": 4.15}  # the same after allowing for drift (``drift``), on countries left out of its fit
SPLIT_SEED = 20261222
MONTHS = 24


@dataclass(frozen=True)
class Event:
    kind: str
    country: str
    year: int
    x: dict  # what the model may know: situation the year before and size of the shock (None = unknown)
    y: dict  # what happened (None = unknown), capped

    @property
    def id(self) -> str:
        return f"{self.kind}-{self.country}-{self.year}"

    @property
    def group(self) -> str:
        """Events that share a group stay on the same side of the split."""
        if self.kind == "energy":
            return f"energy-{self.year}"
        if self.kind == "bank" and self.year in (2007, 2008):
            return "bank-2008"
        return f"{self.kind}-{self.country}"


def load_events(path: Path = DATA) -> list[Event]:
    out = []
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            v = {k: (float(s) if s != "" else None) for k, s in r.items() if k not in ("kind", "country", "year")}
            y = {k: None if v.get(k) is None else float(np.clip(v[k], -CAPS[k], CAPS[k])) for k in TARGETS}
            out.append(Event(r["kind"], r["country"], int(r["year"]), {k: s for k, s in v.items() if k not in TARGETS}, y))
    return out


def load_fresh(outcomes: bool = False) -> list[Event]:
    """The events round one left out. Their outcomes are in a separate file and stay unread unless asked for."""
    events = load_events(FRESH)
    if not outcomes:
        return events
    with open(FRESH_OUTCOMES, encoding="utf-8", newline="") as fh:
        real = {(r["kind"], r["country"], int(r["year"])): r for r in csv.DictReader(fh)}
    return [replace(e, y={t: None if real[e.kind, e.country, e.year][t] == "" else
                          float(np.clip(float(real[e.kind, e.country, e.year][t]), -CAPS[t], CAPS[t])) for t in TARGETS}) for e in events]


def split(events: list[Event], seed: int = SPLIT_SEED) -> tuple[list[Event], list[Event]]:
    """(tuning half, held-back half), balanced within each kind, whole groups together."""
    rng, tune, test = random.Random(seed), [], []
    for kind in KINDS:
        groups: dict[str, list[Event]] = {}
        for e in events:
            if e.kind == kind:
                groups.setdefault(e.group, []).append(e)
        names = sorted(groups)
        rng.shuffle(names)
        a, b = [], []
        for g in sorted(names, key=lambda n: -len(groups[n])):  # stable: big groups first, ties in shuffled order
            smaller = a if (len(a), rng.random()) < (len(b), rng.random()) else b
            smaller.extend(groups[g])
        tune += a
        test += b
    return tune, test


# --------------------------------------------------------------------------------------
# From an event to a scenario
# --------------------------------------------------------------------------------------
# How strongly each measured shock hits. Starting values follow the model's own shock kinds or are plain assumptions,
# fixed before any event was run.
STRENGTH = {
    "energy": 0.6,  # rise in energy bills per unit rise in the oil price (as in SHOCK_KINDS["energy_crisis"])
    "export": 1.0,  # fall in foreign demand per unit fall in exports
    "harvest": 0.5,  # fall in farm output per unit fall in cereal yields
    "disaster": 1.0,  # share of reported damage that is productive capacity
    "bank": 1.0,  # size of a banking crisis after an ordinary credit boom, relative to SHOCK_KINDS
    "boom": 0.5,  # how much worse it is per 20 points of GDP of extra credit
    "currency": 0.0,  # rise in import prices when the currency crashes with the banks, in a poor country
    "war": 1.0,  # size at 50 deaths per 100,000, relative to SHOCK_KINDS["war_home"]
    "war_after": 1.0,  # second-year strength of a war, relative to the first
    "war_power": 0.5,  # how fast damage grows with deaths (0.5 = four times the deaths, twice the damage)
    "war_scar": 0.25,  # least second-year deaths assumed, relative to the first year: disruption outlasts the fighting
    "war_short": 1.0,  # shortage of imported inputs, relative to SHOCK_KINDS["war_home"]
    "war_start": 6,  # month of the first year in which it starts
    "bank_start": 6,  # the same for banking crises
    "pandemic": 1.0,  # size at the average strictness of 60, relative to SHOCK_KINDS["pandemic"]
    "adapted": 0.35,  # its strength in 2021 for the same strictness, once people had adapted
    "travel": 0.7,  # fall in tourism from abroad in 2020 and 2021
    "unseen": 0.0,  # share of a rise in joblessness that never shows up in the unemployment figures (see ``counted``)
}
FOOD_SHARE = 0.10  # weight of the food sector in the model's output
CAPITAL_TO_GDP = 2.5  # damage is measured against this much capital
ENERGY_GDP = 6.3  # energy use of the base economy, % of GDP, if all of it is imported
OTHER_IMPORTS_GDP = 11.6  # its other imported inputs, % of GDP


def starting_economy(e: Event) -> StartConfig:
    x = e.x
    kw = {}
    if x["unemp"] is not None:
        kw["unemployment"] = float(np.clip(x["unemp"] / 100, 0.02, 0.20))
    if x["debt"] is not None:
        kw["public_debt"] = float(np.clip(x["debt"] / 100, 0.05, 2.0))
    if x["credit"] is not None:  # about half of bank credit goes to firms
        kw["firm_debt"] = float(np.clip(0.5 * x["credit"] / 100, 0.05, 0.6))
    fuel = x["net_fuel"]
    if fuel is not None:
        need = max(fuel, 0.0) / ENERGY_GDP
        kw["energy_intensity"] = float(np.clip(need / 0.95, 1.0, 3.0))
        kw["energy_import_share"] = float(np.clip(need / kw["energy_intensity"], 0.05, 1.0))
    if x["imports"] is not None:
        kw["import_intensity"] = float(np.clip((x["imports"] - max(fuel or 0.0, 0.0)) / OTHER_IMPORTS_GDP, 0.4, 5.0))
    return StartConfig(name="country", **kw)


def _yearly(a, b, start=0, ramp=3):
    """Monthly path that is ``a`` in year one and ``b`` in year two, with ``ramp`` months of transition."""
    p, now = [], 0.0
    for m in range(MONTHS):
        goal = 0.0 if m < start else (a if m < 12 else b)
        now += (goal - now) / max(1, ramp) if ramp > 1 else goal - now
        p.append(now)
    return p


def shock_of(e: Event, strength: dict | None = None) -> MeasuredShock:
    k, x = {**STRENGTH, **(strength or {})}, e.x
    d0, d1 = x["d0"], x["d1"]
    paths: dict = {}
    sev = [0.0] * MONTHS

    def kind_paths(kind, size):  # the model's own shock kind, with a size for every month
        for ch, v in SHOCK_KINDS[kind]["effects"].items():
            if ch in ("equity", "bank_loss"):
                jump = [max(0.0, s - (size[i - 1] if i else 0.0)) for i, s in enumerate(size)]
                paths[ch] = tuple(v * j for j in jump)
            else:
                paths[ch] = tuple(v * s for s in size)

    if e.kind == "energy":
        p = _yearly(k["energy"] * d0 / 100, k["energy"] * (d1 if d1 is not None else d0) / 100)
        paths["energy_price"] = tuple(p)
        sev = [min(1.0, abs(v) / 0.6) for v in p]
    elif e.kind == "export":
        full = k["export"] * d0 / 100
        p = [full * min(1.0, (m + 1) / 3) if m < 12 else full * 0.5 * (1 + math.cos(math.pi * (m - 12) / 18)) for m in range(MONTHS)]
        paths["export_demand"] = tuple(max(-0.95, v) for v in p)
        sev = [min(1.0, abs(v) / 0.3) for v in p]
    elif e.kind == "harvest":
        weight = k["harvest"] * (x["farm"] or 8.0) / 100 / FOOD_SHARE
        p = [float(np.clip(weight * v / 100, -0.85, 0.5)) for v in _yearly(d0, d1 if d1 is not None else 0.0)]
        paths["food_productivity"] = tuple(p)
        sev = [min(1.0, max(0.0, -v) / 0.3) for v in p]
    elif e.kind == "disaster":
        lost = k["disaster"] * d0 / 100 / CAPITAL_TO_GDP
        paths["destruction"] = tuple(min(0.5, lost) / 2 if m in (6, 7) else 0.0 for m in range(MONTHS))
        sev = [min(1.0, d0 / 10) * max(0.0, 1 - (m - 6) / 12) if m >= 6 else 0.0 for m in range(MONTHS)]
    elif e.kind == "bank":
        boom = 10.0 if d0 is None else d0  # an ordinary boom when credit data are missing
        size = k["bank"] * float(np.clip(1 + k["boom"] * (boom - 10) / 20, 0.3, 3.0))
        level = [0.0 if m < k["bank_start"] else min(1.0, (m - k["bank_start"] + 1) / 3) for m in range(MONTHS)]
        kind_paths("financial_crisis", [size * v for v in level])
        paths["credit"] = tuple(max(-0.9, v) for v in paths["credit"])
        # poorer countries borrow in foreign money, so their currency usually falls with their banks
        poor = float(np.clip(1.25 - (x["income"] or 20.0) / 20, 0.0, 1.0))
        if k["currency"] > 0 and poor > 0:
            paths["import_price"] = tuple(k["currency"] * poor * v for v in level)
        sev = [min(1.0, size) * v for v in level]
    elif e.kind == "war":
        first = k["war"] * (d0 / 50) ** k["war_power"]
        second = k["war"] * ((d0 if d1 is None else max(d1, k["war_scar"] * d0)) / 50) ** k["war_power"] * k["war_after"]
        level = [min(2.5, v) for v in _yearly(first, second, start=k["war_start"])]
        kind_paths("war_home", level)
        paths["import_shortage"] = tuple(k["war_short"] * v for v in paths["import_shortage"])
        for ch in ("export_demand", "credit", "hours", "confidence"):
            paths[ch] = tuple(max(-0.9, v) for v in paths[ch])
        sev = [min(1.0, v) for v in level]
    elif e.kind == "pandemic":
        d1 = d0 if d1 is None else d1
        level = [0.0 if m < 2 else d0 / 60 * (1.0 if m < 6 else 0.55) if m < 12 else k["adapted"] * d1 / 60 for m in range(MONTHS)]
        kind_paths("pandemic", [k["pandemic"] * v for v in level])
        for ch in ("contact_demand", "hours_contact"):
            paths[ch] = tuple(max(-0.9, v) for v in paths[ch])
        tour = k["travel"] * (x["tourism"] or 0.0) / 100
        paths["export_demand"] = tuple(0.0 if m < 2 else -tour - (0.05 if m < 12 else 0.0) for m in range(MONTHS))
        sev = [min(1.0, v) for v in level]
    else:
        raise ValueError(f"unknown kind of event {e.kind!r}")
    return MeasuredShock(paths, 0.0, tuple(sev), name=e.kind)


def scenario(e: Event, seed: int, households: int, strength: dict | None = None, shocked: bool = True,
             macro: dict | None = None, behaviour: dict | None = None, sim: dict | None = None) -> SimConfig:
    """The model's version of an event: no names, no dates, no AI."""
    cfg = make_config("none", model="extended", start=starting_economy(e), years=MONTHS / 12, seed=seed,
                      n_households=households, policy_start_year=0.0,
                      shocks=(shock_of(e, strength),) if shocked else (), **(sim or {}))
    return replace(cfg, macro=replace(cfg.macro, **(macro or {})), behaviour=replace(cfg.behaviour, **(behaviour or {})))


def counted(strength: dict | None = None) -> float:
    """Share of the model's extra unemployment that shows up in real unemployment figures. In the model everybody without a
    job looks for one full time; real people also get shorter hours, live on odd jobs, retire early or stop looking."""
    return 1 - {**STRENGTH, **(strength or {})}["unseen"]


def outcome(shocked, quiet, counted: float = 1.0) -> dict:
    """The model's answer in the units of the real data: seed-averaged run with the shock against the same without."""
    y = [100 * math.log(max(shocked["gdp_real"][i:i + 12].mean() / quiet["gdp_real"][i:i + 12].mean(), 1e-3)) for i in (0, 12)]
    du = 100 * counted * (shocked["unemployment"][12:24].mean() - quiet["unemployment"][12:24].mean())
    p = 100 * np.log(shocked["price_level"] / quiet["price_level"])
    # yearly average inflation in the two years: change in the average price level, halved
    dpi = float(p[12:24].mean()) / 2
    raw = {"gdp0": y[0], "gdp1": y[1], "du": du, "dpi": dpi}
    return {k: float(np.clip(v, -CAPS[k], CAPS[k])) for k, v in raw.items()}


# --------------------------------------------------------------------------------------
# Marks
# --------------------------------------------------------------------------------------
def weights(events, most: int = 24) -> dict:
    """Weight of each event when a kind may count as ``most`` events at the most (round two has 200 energy events)."""
    n = {k: sum(e.kind == k for e in events) for k in KINDS}
    return {e.id: min(1.0, most / n[e.kind]) for e in events}


def errors(events, pred: dict, targets=("gdp0", "gdp1")):
    """(absolute errors, absolute outcomes, event ids) over the events where the outcome is known."""
    e, a, ids = [], [], []
    for ev in events:
        for t in targets:
            if ev.y[t] is not None:
                e.append(abs(pred[ev.id][t] - ev.y[t]))
                a.append(abs(ev.y[t]))
                ids.append(ev.id)
    return np.array(e), np.array(a), ids


def mark(events, pred: dict, targets=("gdp0", "gdp1"), w: dict | None = None) -> float:
    e, a, ids = errors(events, pred, targets)
    if w is not None:
        v = np.array([w[i] for i in ids])
        e, a = e * v, a * v
    return float(100 * (1 - e.sum() / a.sum())) if len(a) and a.sum() > 0 else float("nan")


def mark_range(events, preds: dict, targets=("gdp0", "gdp1"), draws: int = 4000, seed: int = 1, w: dict | None = None) -> dict:
    """90% range of each predictor's mark, and of its lead over every other, drawing whole events again."""
    rng = np.random.default_rng(seed)
    by = {}
    for name, p in preds.items():
        E, A = [], []
        for ev in events:
            e, a, _ = errors([ev], p, targets)
            E.append(e.sum() * (1.0 if w is None else w[ev.id]))
            A.append(a.sum() * (1.0 if w is None else w[ev.id]))
        by[name] = (np.array(E), np.array(A))
    if w is None:
        pick = rng.integers(0, len(events), (draws, len(events)))
    else:  # within kinds, so that the weights keep their meaning
        ix = [[i for i, e in enumerate(events) if e.kind == k] for k in KINDS]
        pick = np.concatenate([rng.choice(i, (draws, len(i))) for i in ix if i], 1)
    m = {n: 100 * (1 - E[pick].sum(1) / np.maximum(A[pick].sum(1), 1e-9)) for n, (E, A) in by.items()}
    out = {n: tuple(np.quantile(v, (0.05, 0.95)).round(1).tolist()) for n, v in m.items()}
    lead = {(a, b): tuple(np.quantile(m[a] - m[b], (0.05, 0.95)).round(1).tolist()) for a in m for b in m if a != b}
    return {"marks": out, "leads": lead}


# --------------------------------------------------------------------------------------
# Simple rules to beat
# --------------------------------------------------------------------------------------
def exposure(e: Event) -> float:
    """Size of the shock times how exposed the country is: the same information the model gets, in one number."""
    x = e.x
    if e.kind == "energy":
        return x["net_fuel"] * x["d0"] / 100
    if e.kind == "export":
        return -x["d0"] * (x["exports"] or 30) / 100
    if e.kind == "harvest":
        return -x["d0"] * (x["farm"] or 8) / 100
    if e.kind == "disaster":
        return x["d0"]
    if e.kind == "bank":
        return max(5.0, 20 + (10.0 if x["d0"] is None else x["d0"]))
    if e.kind == "war":
        return math.sqrt(x["d0"])
    return x["d0"] / 10 + (x["tourism"] or 0) * (x["exports"] or 30) / 100


def usual_effect(tune) -> Callable:
    """The middle outcome of the kind."""
    med = {}
    for k in KINDS:
        for t in TARGETS:
            v = [e.y[t] for e in tune if e.kind == k and e.y[t] is not None]
            med[k, t] = float(np.median(v)) if v else 0.0
    return lambda e: {t: med[e.kind, t] for t in TARGETS}


def straight_line(tune) -> Callable:
    """Outcome = slope x exposure, one slope per kind and outcome, with the smallest total absolute error."""
    slope = {}
    for k in KINDS:
        for t in TARGETS:
            pts = [(exposure(e), e.y[t]) for e in tune if e.kind == k and e.y[t] is not None]
            slope[k, t] = 0.0
            if pts:  # the best slope passes through one of the points: a weighted median of the ratios
                r = sorted((y / x, abs(x)) for x, y in pts if abs(x) > 1e-9)
                half, run = sum(w for _, w in r) / 2, 0.0
                for v, w in r:
                    run += w
                    if run >= half:
                        slope[k, t] = v
                        break
    return lambda e: {t: float(np.clip(slope[e.kind, t] * exposure(e), -CAPS[t], CAPS[t])) for t in TARGETS}


def nothing(_tune=None) -> Callable:
    return lambda e: {t: 0.0 for t in TARGETS}


def _drift_inputs(unemp, income, trend, infl):
    return np.stack([np.ones(len(trend)), np.clip(trend, -4, 10), np.log(np.clip(np.where(np.isnan(income), 10.0, income), 2.5, 80)),
                     np.clip(np.where(np.isnan(unemp), 8.0, unemp), 0, 25), np.clip(np.where(np.isnan(infl), 4.0, infl), -2, 20)], 1)


def drift(path: Path = QUIET_YEARS) -> Callable:
    """What happens on average to a country in that situation in years *without* any event: fast growth slows, slumps end,
    high unemployment and inflation come down. Measured on event-free country-years only (smallest total absolute error)."""
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    num = {c: np.array([float(r[c]) if r[c] != "" else np.nan for r in rows]) for c in ("unemp", "income", "trend", "infl", *TARGETS)}
    X, coef = _drift_inputs(num["unemp"], num["income"], num["trend"], num["infl"]), {}
    for t in TARGETS:
        ok = np.isfinite(num[t])
        x, y, w = X[ok], np.clip(num[t][ok], -CAPS[t], CAPS[t]), np.ones(int(ok.sum()))
        for _ in range(80):  # least absolute deviations by reweighting
            b = np.linalg.lstsq(x * w[:, None] ** 0.5, y * w ** 0.5, rcond=None)[0]
            w = 1 / np.maximum(np.abs(y - x @ b), 0.05)
        coef[t] = b

    def rule(e: Event) -> dict:
        z = [np.array([np.nan if e.x[k] is None else e.x[k]], float) for k in ("unemp", "income", "trend", "infl")]
        return {t: float((_drift_inputs(*z) @ coef[t])[0]) for t in TARGETS}
    return rule


def add(p: dict, q: dict) -> dict:
    """Two predictions on top of each other (what a shock does + what would have happened anyway), within the caps."""
    return {i: {t: float(np.clip(p[i][t] + q[i][t], -CAPS[t], CAPS[t])) for t in TARGETS} for i in p}


def net_of(events: list[Event], base: dict) -> list[Event]:
    """The same events with ``base`` (the drift) taken out of what happened: what is left for the shock to explain."""
    return [replace(e, y={t: None if e.y[t] is None else e.y[t] - base[e.id][t] for t in TARGETS}) for e in events]


# --------------------------------------------------------------------------------------
# Checks that knowing the usual story is not enough
# --------------------------------------------------------------------------------------
def order_right(events, pred: dict, target="gdp1", gap: float = 3.0) -> tuple[float, int]:
    """Of all pairs of events of the same kind whose outcomes differ by at least ``gap``, the share where the
    predictor also puts the worse one below the other. 50 is a coin toss; ties count half."""
    good, n = 0.0, 0
    for i, a in enumerate(events):
        for b in events[i + 1:]:
            if a.kind != b.kind or a.y[target] is None or b.y[target] is None or abs(a.y[target] - b.y[target]) < gap:
                continue
            d = pred[a.id][target] - pred[b.id][target]
            good += 0.5 if abs(d) < 1e-9 else float((d > 0) == (a.y[target] > b.y[target]))
            n += 1
    return (100 * good / n if n else float("nan")), n


def order_range(events, pred: dict, target="gdp1", gap: float = 3.0, draws: int = 1000, seed: int = 1) -> tuple:
    """90% range of ``order_right``, drawing whole events again within each kind."""
    n, by = len(events), {}
    W = np.full((n, n), np.nan)
    for i, a in enumerate(events):
        by.setdefault(a.kind, []).append(i)
        for j, b in enumerate(events):
            if i != j and a.kind == b.kind and None not in (a.y[target], b.y[target]) and abs(a.y[target] - b.y[target]) >= gap:
                d = pred[a.id][target] - pred[b.id][target]
                W[i, j] = 0.5 if abs(d) < 1e-9 else float((d > 0) == (a.y[target] > b.y[target]))
    rng, out = np.random.default_rng(seed), []
    for _ in range(draws):
        good = tot = 0.0
        for ix in by.values():
            p = rng.choice(ix, len(ix))
            w = W[np.ix_(p, p)]
            good += np.nansum(w)
            tot += np.isfinite(w).sum()
        if tot:
            out.append(100 * good / tot)
    return tuple(np.quantile(out, (0.05, 0.95)).round(1).tolist()) if out else (float("nan"),) * 2


def swapped_mark(events, pred: dict, targets=("gdp0", "gdp1")) -> float:
    """The mark if every event got the answer meant for another event of its kind (average over all swaps). A model
    that only knows the usual story of a kind scores the same swapped or not."""
    e = a = 0.0
    for ev in events:
        others = [o for o in events if o.kind == ev.kind and o.id != ev.id]
        for t in targets:
            if ev.y[t] is not None and others:
                e += float(np.mean([abs(pred[o.id][t] - ev.y[t]) for o in others]))
                a += abs(ev.y[t])
    return 100 * (1 - e / a) if a else float("nan")


def best_possible(events, w: dict | None = None, quiet: dict = QUIET) -> float:
    """Rough mark of a forecaster who gets every shock exactly right but cannot foresee the ordinary ups and downs that
    happen in years without any event (``QUIET``)."""
    noise = real = 0.0
    for t, q in quiet.items():
        v = [(1.0 if w is None else w[e.id], abs(e.y[t])) for e in events if e.y[t] is not None]
        noise, real = noise + q * sum(a for a, _ in v), real + sum(a * b for a, b in v)
    return 100 * (1 - noise / real) if real else float("nan")


def blend(p: dict, q: dict, w: float = 0.5) -> dict:
    return {i: {t: w * p[i][t] + (1 - w) * q[i][t] for t in TARGETS} for i in p}
