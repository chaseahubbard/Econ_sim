"""Shocks that can hit the economy (extended model only).

A ``Shock`` has a kind, a start year, a size (1 = the reference calibration of its kind) and a
time profile: it ramps up, stays at full strength, then fades. Each month ``ShockBook.update``
turns every active shock into *channels* the model reads: the world price of energy, the price
and availability of imported inputs, export demand, sector productivity, hours people can work,
demand for contact-intensive services, confidence, credit supply, risk premia, defence spending,
tariffs, compute price and supply, AI availability, and destruction of productive capital.

Several shocks can overlap. Multiplicative channels multiply, additive ones add.

Where a published estimate exists, the reference size was chosen so that the model's response lands in
its range (``scripts/validate.py`` repeats the comparison); the others are assumptions and say so in
``SHOCK_KINDS[...]["basis"]``. A shock only sets what *happens to* the economy; output, prices and
jobs follow from how firms and households react.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Shock:
    kind: str = "energy_crisis"
    start_year: float = 5.0
    size: float = 1.0  # 1 = reference calibration of the kind
    # Months to build up, at full strength, and to fade. None = the kind's own profile.
    ramp: float | None = None
    hold: float | None = None
    fade: float | None = None
    name: str = ""

    def __post_init__(self):
        if self.kind not in SHOCK_KINDS:
            raise ValueError(f"unknown shock kind {self.kind!r}; choose from {', '.join(SHOCK_KINDS)}")
        if not (self.size >= 0 and math.isfinite(self.size)):
            raise ValueError("shock size must be a non-negative number")

    @property
    def profile(self) -> tuple[float, float, float]:
        d = SHOCK_KINDS[self.kind]["profile"]
        return tuple(float(d[i] if v is None else v) for i, v in enumerate((self.ramp, self.hold, self.fade)))

    @property
    def months(self) -> float:
        return sum(self.profile)

    def level(self, t: int) -> float:
        """Strength (0..1) of the shock in month ``t``."""
        x = t - round(self.start_year * 12)
        ramp, hold, fade = self.profile
        if x < 0:
            return 0.0
        if x < ramp:
            return (x + 1) / (ramp + 1)
        if x <= ramp + hold:
            return 1.0
        # fades smoothly (half a cosine) and is gone after ``fade`` months
        y = (x - ramp - hold) / max(fade, 1e-9)
        return 0.0 if y >= 1 else 0.5 * (1 + math.cos(math.pi * y))


@dataclass
class MeasuredShock:
    """A shock given as month-by-month measurements instead of a kind and a size (used for past events).

    ``paths`` maps a channel to its values from ``start_year`` on, in the units of ``SHOCK_KINDS[...]["effects"]``
    (``{"energy_price": (0.2, 0.4, 0.4)}`` = energy 20% dearer, then 40%). After the last value the channel is
    back to normal. ``equity`` and ``bank_loss`` are losses per month. ``severity`` (0-1, same length) is what
    crisis policies see."""
    paths: dict
    start_year: float = 0.0
    severity: tuple = ()
    name: str = "measured"

    def __post_init__(self):
        bad = set(self.paths) - set(_MULT + _ADD + _ONCE)
        if bad:
            raise ValueError(f"unknown shock channels: {', '.join(sorted(bad))}")
        if any(not math.isfinite(v) for p in self.paths.values() for v in p):
            raise ValueError("shock paths must be finite numbers")

    def value(self, channel: str, t: int) -> float:
        x, p = t - round(self.start_year * 12), self.severity if channel == "severity" else self.paths[channel]
        return float(p[x]) if 0 <= x < len(p) else 0.0


@dataclass
class MachineWave:
    """Machines that take over a given share of the work in one sector, spread evenly over ``years`` (used to test the
    model on past automation, not a shock). It goes through the same steps as AI: firms buy machine work instead of
    hours, unit costs and prices fall, demand responds, people who are no longer needed look elsewhere."""
    sector: str = "Manufactured goods"
    share: float = 0.3  # of all work in the sector, done by machines at the end
    years: float = 10.0
    cost: float = 0.5  # price of machine work relative to the human work it replaces
    abroad: float = 0.0  # how strongly foreign buyers turn to the sector as it gets cheaper than the rest (elasticity)

    def __post_init__(self):
        if not (0 <= self.share < 1 and self.years > 0 and self.cost > 0 and self.abroad >= 0):
            raise ValueError("a machine wave needs 0 <= share < 1, years > 0, cost > 0 and abroad >= 0")

    def level(self, t: int) -> float:
        return self.share * min(1.0, max(0.0, t / (12 * self.years)))


# --------------------------------------------------------------------------------------
# Kinds
# --------------------------------------------------------------------------------------
# profile: (ramp, hold, fade) in months. effects: channel -> value at size 1 and full strength.
# hazard: chance per year when random shocks are on (rough historical frequencies, assumptions).
SHOCK_KINDS: dict[str, dict] = {
    "energy_crisis": {
        "label": "Energy price crisis",
        "what": "World energy prices double within half a year, stay high for most of a year, then fade. Bills rise 60%.",
        "profile": (6, 9, 12), "hazard": 0.04,
        "effects": {"energy_price": 0.6, "confidence": -0.01},
        "basis": "Timing and price from Kremer et al. 2025 (EU27). GDP effect compared with Bachmann et al.: -0.5 to -3%.",
    },
    "supply_chain": {
        "label": "Global supply-chain breakdown",
        "what": "Shipping and component shortages: imported inputs cost more and arrive late.",
        "profile": (3, 9, 15), "hazard": 0.03,
        "effects": {"import_price": 0.12, "import_shortage": 0.05, "energy_price": 0.05},
        "basis": "Assumption: price and shortage sizes. Duration as in Knicker et al. 2024 (15-month recovery).",
    },
    "war_abroad": {
        "label": "War abroad (trade partners)",
        "what": "A war elsewhere: dearer energy, food and inputs, weaker exports, nerves, more defence spending.",
        "profile": (2, 12, 24), "hazard": 0.03,
        "effects": {"energy_price": 0.30, "import_price": 0.04, "import_shortage": 0.015, "export_demand": -0.06,
                    "confidence": -0.01, "risk_premium": 0.005, "defence": 0.005},
        "basis": "Sized to the Fed staff estimate for Ukraine 2022: world GDP about -1.5%, inflation about +1.3 points.",
    },
    "war_home": {
        "label": "War on home soil",
        "what": "Fighting destroys factories and housing, pulls people out of work and cuts trade.",
        "profile": (2, 34, 36), "hazard": 0.003,
        "effects": {"energy_price": 0.50, "import_price": 0.10, "import_shortage": 0.30, "export_demand": -0.50,
                    "hours": -0.10, "confidence": -0.08, "risk_premium": 0.04, "defence": 0.12,
                    "destruction": 0.007, "credit": -0.4},
        "basis": "Sized to Federle et al. 2026 (AER): GDP 20-30% below trend about five years on, inflation up to 15 points.",
    },
    "pandemic": {
        "label": "Pandemic",
        "what": "Illness and restrictions cut hours and spending in face-to-face services, then fade in waves.",
        "profile": (1, 4, 15), "hazard": 0.015,
        "effects": {"contact_demand": -0.68, "hours_contact": -0.18, "confidence": -0.06, "import_shortage": 0.05,
                    "energy_price": -0.20},
        "basis": "Sized to the 15% fall in US consumption in spring 2020 (Knicker et al.); the split by sector is an assumption.",
    },
    "financial_crisis": {
        "label": "Banking and credit crisis",
        "what": "Banks take losses and stop lending, risk premia jump, share prices fall.",
        "profile": (2, 12, 24), "hazard": 0.04,
        "effects": {"credit": -0.50, "risk_premium": 0.03, "confidence": -0.025, "equity": -0.40, "bank_loss": 0.05},
        "basis": "Sized to the US in 2007-09: GDP -4.3% from peak to trough, unemployment +5 points (Federal Reserve History).",
    },
    "trade_war": {
        "label": "Trade war (tariffs)",
        "what": "Tariffs on imports and retaliation against exports that stay in place for years.",
        "profile": (4, 48, 12), "hazard": 0.04,
        "effects": {"tariff": 0.15, "export_demand": -0.02, "confidence": -0.003},
        "basis": "Sized to Yale Budget Lab 2025: GDP growth -0.5 points a year, prices +1.5 to 2.3%.",
    },
    "chip_embargo": {
        "label": "Chip embargo",
        "what": "Advanced chips stop arriving: AI computing gets scarce and expensive.",
        "profile": (3, 24, 24), "hazard": 0.02,
        "effects": {"compute_price": 2.0, "compute_supply": -0.45, "import_price": 0.05},
        "basis": "Assumption (no historical case): compute price x3 and supply nearly halved for two years.",
    },
    "ai_outage": {
        "label": "AI outage or cyberattack",
        "what": "AI systems fail or are switched off for weeks, so work that relies on them stops.",
        "profile": (0, 2, 3), "hazard": 0.04,
        "effects": {"ai_outage": 0.65, "confidence": -0.02},
        "basis": "Assumption: two thirds of AI work unavailable for about a quarter.",
    },
    "crop_failure": {
        "label": "Crop failure or climate disaster",
        "what": "Harvests fail and some buildings are lost: food gets scarce and expensive.",
        "profile": (1, 9, 6), "hazard": 0.05,
        "effects": {"food_productivity": -0.12, "destruction": 0.001, "energy_price": 0.05},
        "basis": "Assumption: food output per hour down an eighth for most of a year.",
    },
    "confidence_slump": {
        "label": "Slump in confidence",
        "what": "Households and firms cut spending and investment without any physical damage.",
        "profile": (2, 6, 12), "hazard": 0.05,
        "effects": {"confidence": -0.04, "equity": -0.15, "risk_premium": 0.01},
        "basis": "Assumption: a demand-only recession for comparison with supply shocks.",
    },
}

# Channels and how a shock's effect enters: "mult" -> 1 + sum of effects, "add" -> sum of effects.
_MULT = ("energy_price", "import_price", "export_demand", "hours", "contact_demand", "hours_contact",
         "food_productivity", "confidence", "credit", "compute_price", "compute_supply")
_ADD = ("import_shortage", "risk_premium", "defence", "tariff", "ai_outage", "destruction")
_ONCE = ("equity", "bank_loss")  # applied once, spread over the ramp-up

# How strongly each initial sector depends on face-to-face contact (new sectors: 0.2).
CONTACT = {"Hospitality & leisure": 1.0, "Education": 0.35, "Health & care": 0.25, "Manufactured goods": 0.15,
           "Housing & utilities": 0.05, "Professional & financial": 0.10, "Food & agriculture": 0.0,
           "Media & digital": -0.15}


class Channels:
    """What the shocks do to the economy this month. Neutral values when nothing is happening."""

    def __init__(self):
        for c in _MULT:
            setattr(self, c, 1.0)
        for c in _ADD + _ONCE:
            setattr(self, c, 0.0)
        self.severity = 0.0  # strongest active shock (size x level), for policy triggers and charts
        self.active: list[str] = []


class ShockBook:
    """Scheduled shocks plus, optionally, random ones arriving at ``random_rate`` x the hazards."""

    def __init__(self, shocks=(), random_rate: float = 0.0, seed: int = 0, ai_enabled: bool = True):
        self.shocks = [s if isinstance(s, (Shock, MeasuredShock)) else Shock(**s) for s in shocks]
        self.random_rate = float(random_rate)
        # one stream for shocks only, so policies compared on a seed face the same bad luck
        self.rng = np.random.default_rng([seed, 7919])
        self.ai_enabled = ai_enabled
        self.now = Channels()
        self._announced: set[int] = set()

    def draw(self, t: int) -> None:
        """Maybe start random shocks in month ``t``."""
        if self.random_rate <= 0:
            return
        for kind, k in SHOCK_KINDS.items():
            u, z = self.rng.random(), self.rng.standard_normal()  # always drawn: same luck for every scenario
            if kind in ("chip_embargo", "ai_outage") and not self.ai_enabled:
                continue
            if u >= self.random_rate * k["hazard"] / 12:
                continue
            if any(isinstance(s, Shock) and s.kind == kind and s.level(t) > 0 for s in self.shocks):
                continue
            self.shocks.append(Shock(kind, start_year=t / 12, size=float(np.clip(math.exp(0.4 * z - 0.08), 0.3, 2.0)),
                                     name="random"))

    def update(self, t: int, events: list | None = None) -> Channels:
        self.draw(t)
        c = Channels()
        for i, s in enumerate(self.shocks):
            if isinstance(s, MeasuredShock):
                sev = s.value("severity", t)
                if sev > 0:
                    c.active.append(s.name)
                    c.severity = max(c.severity, sev)
                for ch in s.paths:
                    v = s.value(ch, t)
                    setattr(c, ch, max(0.02, getattr(c, ch) * (1 + v)) if ch in _MULT else getattr(c, ch) + v)
                continue
            x = s.level(t)
            if x <= 0 or s.size <= 0 or (s.kind == "ai_outage" and not self.ai_enabled):
                continue
            c.active.append(s.kind)
            c.severity = max(c.severity, x * s.size)
            if events is not None and i not in self._announced:
                self._announced.add(i)
                events.append({"t": t, "type": "shock", "name": SHOCK_KINDS[s.kind]["label"], "kind": s.kind,
                               "size": round(s.size, 2), "random": s.name == "random"})
            prev = s.level(t - 1)
            for ch, v in SHOCK_KINDS[s.kind]["effects"].items():
                if ch in _MULT:
                    setattr(c, ch, max(0.02, getattr(c, ch) * (1 + v * s.size * x)))
                elif ch in _ONCE:
                    setattr(c, ch, getattr(c, ch) + v * s.size * max(0.0, x - prev))
                else:
                    setattr(c, ch, getattr(c, ch) + v * s.size * x)
        c.import_shortage = min(c.import_shortage, 0.9)
        c.ai_outage = min(c.ai_outage, 0.98)
        self.now = c
        return c


def parse_shock(text: str) -> Shock:
    """``kind[@year][xsize]``, e.g. ``war_abroad@6`` or ``energy_crisis@5x1.5``."""
    kind, _, rest = text.partition("@")
    size = 1.0
    if "x" in rest:
        rest, _, sz = rest.partition("x")
        size = float(sz)
    return Shock(kind.strip(), start_year=float(rest) if rest else 5.0, size=size)
