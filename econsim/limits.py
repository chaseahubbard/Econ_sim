"""Physical limits: things that cannot be produced as fast as buyers want them (extended model, ``cfg.limits``).

Power, raw materials, usable land and building capacity each have a supply that follows demand with a delay and never grows
faster than a set pace. When more is wanted than there is, the price rises until use fits supply. Building
capacity has no price of its own: orders wait. New plants also take time to finish, and data centres get a limited amount
of new power a year. AI work beyond what the computers and their power allow is not delivered. A pace of ``inf`` means there
is always enough.

"Pace" always means what the supply can serve: normal yearly savings (less energy, metal or land per product) are included.
"""
from __future__ import annotations

import math

# Share of a sector's imported inputs that are raw materials (metals, minerals, timber, fertiliser), and share of its unit
# cost that is rent for land. Assumptions, in line with the size of land in house prices and of materials in industry.
MATERIAL_SHARE = {"Food & agriculture": 0.25, "Housing & utilities": 0.35, "Manufactured goods": 0.25, "Health & care": 0.05,
                  "Education": 0.03, "Professional & financial": 0.02, "Media & digital": 0.03, "Hospitality & leisure": 0.10}
LAND_SHARE = {"Food & agriculture": 0.08, "Housing & utilities": 0.20, "Manufactured goods": 0.01, "Health & care": 0.02,
              "Education": 0.02, "Professional & financial": 0.02, "Media & digital": 0.01, "Hospitality & leisure": 0.05}
NEW_SECTOR = (0.05, 0.01)  # the same two shares for new products
DEAREST = 50.0  # highest price relative to normal
# Cost share (energy, raw materials, land) from which on a sector cannot do without: it loses all of its missing share, others less.
HEAVY_USE = (0.07, 0.04, 0.08)


class Supply:
    """One scarce thing. ``update(use)`` moves supply and price on by a month; ``price`` is 1 while there is enough.
    ``past`` is what was used in the months before: the most of it, and a reserve, is what can be supplied at the start."""

    def __init__(self, fastest: float, lead_years: float, spare: float, growth: float, past: list, speed: float = 0.7):
        self.fastest, self.lead, self.spare, self.speed = fastest, lead_years, spare, speed
        self.growth, self.trend = min(growth, fastest), growth  # yearly, of supply and of use
        self.supply, self.smooth, self.use = max(past) * (1 + spare), sum(past) / len(past), past[-1]
        self.price, self.short = 1.0, 0.0  # ``short``: share of output that heavy users lose because there is simply none left

    def update(self, use: float) -> None:
        use = max(use, 1e-12)
        if math.isinf(self.fastest):
            self.use = self.smooth = use
            self.supply = use * (1 + self.spare)
            return
        old = self.smooth
        self.smooth *= (use / old) ** (1 / 6)
        self.trend += (12 * math.log(self.smooth / old) - self.trend) / 24
        # suppliers follow the trend, rebuild the usual reserve and expand when prices are high, but new sites take years
        want = self.trend + 0.5 * (math.log(self.smooth / self.supply) + self.spare) + 0.3 * math.log(self.price)
        self.growth += (min(max(want, 0.0), self.fastest) - self.growth) / (12 * self.lead)
        self.supply *= math.exp(self.growth / 12)
        self.use = use
        over = use / self.supply
        self.price = min(max(self.price * over ** self.speed, 1.0), DEAREST)
        self.short = min(max(self.short + 0.25 * math.log(over / 1.05), 0.0), 0.9)  # stocks and overtime cover up to 5%


class Limits:
    """All limits of one economy, with the way its firms use less of what is dear."""

    def __init__(self, cfg, growth: float, past: dict):
        self.cfg = cfg
        self.energy = Supply(cfg.energy_growth, cfg.energy_lead, cfg.spare, growth, past["energy"])
        self.materials = Supply(cfg.material_growth, cfg.material_lead, cfg.spare, growth, past["materials"])
        self.land = Supply(cfg.land_growth, cfg.land_lead, cfg.spare, growth, past["land"])
        self.building = Supply(cfg.building_growth, cfg.building_lead, cfg.spare, growth, past["building"])
        self.material_need = self.land_need = 1.0  # use per product relative to normal, falls when prices are high
        self.energy_ref = self.energy.smooth  # monthly energy use at the start
        self.connected = 1.5 * cfg.ai_power * self.energy_ref  # power data centres may draw
        self.ai_use = 0.0  # power they do draw
        self.queue = 0.0  # share of building orders that had to wait

    def ai_power_per_unit(self, capacity_then: float, years: float, people: int) -> float:
        """Energy per unit of AI work, ``years`` after AI arrived. ``capacity_then`` is computing capacity three years after
        it did: fully used, that capacity needs the share ``ai_power`` of all energy. Better chips save power, down to
        what machines that do the work of one person need at least."""
        c = self.cfg
        return self.energy_ref * max(c.ai_power / capacity_then * (1 - c.ai_power_saving) ** (years - 3), c.ai_power_least / people)

    def connect(self) -> None:
        """New grid connections for data centres, made only where they are wanted."""
        if math.isinf(self.cfg.grid_growth):
            self.connected = math.inf
        elif self.ai_use > 0.7 * self.connected:
            self.connected += self.cfg.grid_growth * self.energy.supply / 12

    def adapt(self) -> None:
        c = self.cfg
        self.material_need += (self.materials.price ** -c.material_sigma - self.material_need) / (12 * c.adjust_years)
        self.land_need += (self.land.price ** -c.land_sigma - self.land_need) / (12 * c.adjust_years)

    @property
    def rent(self) -> float:
        """Extra land cost per unit of normal land cost."""
        return max(0.0, self.land.price * self.land_need - 1)
