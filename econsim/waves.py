"""Past waves of automation the model is tested on (rules: ``history/PROTOCOL.md``, runner: ``scripts/waves.py``).

A wave is a ten-year stretch in which output per worker in farming or industry raced ahead of the rest of a country's
economy. The model is told the sector and the size, hands that much of the sector's work to machines
(``shocks.MachineWave``), and has to work out what happens to the sector's jobs and to employment as a whole. It uses
the same code that AI uses in the projections.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SimConfig, StartConfig, make_config
from .model import Economy
from .shocks import MachineWave

FOLDER = Path(__file__).resolve().parents[1] / "history"
SECTOR = {"farm": "Food & agriculture", "factory": "Manufactured goods"}
KINDS = {"farm": "Farm machines", "factory": "Factory productivity"}
TARGETS = ("dj", "du", "de")  # sector's share of all jobs (log points), unemployment (points), share of people with a job (points)
CAPS = {"dj": 60.0, "du": 10.0, "de": 10.0}
YEARS = 10
SETTINGS = {
    "cost": 0.5,  # price of machine work relative to the work it replaces
    "abroad": 0.0,  # how strongly foreign buyers turn to a sector that gets cheaper than the rest (elasticity)
}


@dataclass(frozen=True)
class Wave:
    kind: str
    country: str
    year: int
    half: str
    lead: float  # how much faster output per worker rose than in services, log points over ten years
    x: dict
    y: dict

    @property
    def id(self) -> str:
        return f"{self.kind}-{self.country}-{self.year}"


def load_waves(half: str = "tune") -> list[Wave]:
    """Waves of one half (``tune`` or ``held``) with their outcomes; asking for ``held`` opens the sealed file."""
    real = {}
    with open(FOLDER / f"waves_outcomes_{'tuning' if half == 'tune' else 'held'}.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            real[r["kind"], r["country"], r["year"]] = {t: float(np.clip(float(r[t]), -CAPS[t], CAPS[t])) for t in TARGETS}
    out = []
    with open(FOLDER / "waves.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["half"] == half:
                x = {k: float(r[k]) if r[k] != "" else None for k in ("machines", "jobs", "unemp", "income", "peers")}
                out.append(Wave(r["kind"], r["country"], int(r["year"]), half, float(r["lead"]), x, real[r["kind"], r["country"], r["year"]]))
    return out


def scenario(kind: str, lead: float, unemp: float | None, seed: int, households: int, settings: dict | None = None,
             **overrides) -> SimConfig:
    """The model's version of a wave: no names, no dates, no AI. ``lead=0`` is the same country without it."""
    s = {**SETTINGS, **(settings or {})}
    start = StartConfig(name="country") if unemp is None else StartConfig(name="country", unemployment=float(np.clip(unemp / 100, 0.02, 0.20)))
    # work saved per unit of output when output per worker rises by ``lead``
    wave = MachineWave(SECTOR[kind], 1 - math.exp(-lead / 100), YEARS, s["cost"], s["abroad"]) if lead > 0 else None
    return make_config("none", model="extended", start=start, years=YEARS, seed=seed, n_households=households,
                       policy_start_year=0.0, wave=wave, **overrides)


def run(kind, lead, unemp, seed, households, settings=None, **overrides) -> np.ndarray:
    """(sector's share of jobs, unemployment, share of people with a job, output per worker in the sector), last year."""
    e = Economy(scenario(kind, lead, unemp, seed, households, settings, **overrides))
    s, rows = e.sec_names.index(SECTOR[kind]), []
    for m in range(12 * YEARS):
        e.step()
        if m >= 12 * (YEARS - 1):
            at = e.h_firm[e.h_firm >= 0]
            here = int((e.f_sector[at] == s).sum())
            made = float(e.f_output[e.f_alive & (e.f_sector == s)].sum())
            rows.append((here / max(len(at), 1), e.records[-1]["unemployment"], len(at) / e.N, made / max(here, 1)))
    return np.mean(rows, 0)


def outcome(moved: np.ndarray, quiet: np.ndarray, counted: float = 1.0) -> dict:
    """The model's answer in the units of the real data (seed-averaged runs with and without the wave)."""
    raw = {"dj": 100 * math.log(max(moved[0], 1e-4) / quiet[0]), "du": 100 * counted * (moved[1] - quiet[1]), "de": 100 * (moved[2] - quiet[2])}
    return {t: float(np.clip(v, -CAPS[t], CAPS[t])) for t, v in raw.items()}


# ---------------------------------------------------------------- marks and simple rules
def mark(waves, pred: dict, target: str = "dj") -> float:
    """100 x (1 - total error / total error of saying nothing happens)."""
    a = sum(abs(w.y[target]) for w in waves)
    return float(100 * (1 - sum(abs(pred[w.id][target] - w.y[target]) for w in waves) / a)) if a else float("nan")


def mark_range(waves, pred: dict, target: str = "dj", draws: int = 4000, seed: int = 1) -> tuple:
    e = np.array([abs(pred[w.id][target] - w.y[target]) for w in waves])
    a = np.array([abs(w.y[target]) for w in waves])
    pick = np.random.default_rng(seed).integers(0, len(waves), (draws, len(waves)))
    return tuple(np.quantile(100 * (1 - e[pick].sum(1) / np.maximum(a[pick].sum(1), 1e-9)), (0.05, 0.95)).round(1).tolist())


def rules(tune) -> dict:
    """Simple rules to beat. Fitted ones only use the tuning half."""
    med = {(k, t): float(np.median([w.y[t] for w in tune if w.kind == k])) for k in KINDS for t in TARGETS}
    slope = {(k, t): float(np.median([w.y[t] / w.lead for w in tune if w.kind == k])) for k in KINDS for t in TARGETS}
    return {
        "nothing happens": lambda w: dict.fromkeys(TARGETS, 0.0),
        "every hour saved is a job lost": lambda w: {"dj": -w.lead, "du": min(CAPS["du"], w.lead / 100 * w.x["jobs"]), "de": 0.0},
        "usual effect": lambda w: {t: med[w.kind, t] for t in TARGETS},
        "straight line": lambda w: {t: slope[w.kind, t] * w.lead for t in TARGETS},
    }
