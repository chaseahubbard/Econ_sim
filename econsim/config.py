"""Configuration dataclasses and scenario presets.

Three independent axes define an experiment:

* ``AIScenario``         - how fast AI capability, cost and autonomy evolve, and how
                           strongly AI *augments* (rather than replaces) human workers.
* ``InnovationScenario`` - how fast genuinely new occupations ("new roles") and new
                           product sectors appear.
* ``PolicyConfig``       - the distribution regime: taxes, transfers, public ownership,
                           job guarantee, retraining support.

``SimConfig`` bundles the three with population size, horizon and behavioural parameters.
Units: money is nominal, 1.0 ~= the average monthly wage per effective unit of labour at
the start. One tick is one month.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace, asdict
from typing import Tuple


# --------------------------------------------------------------------------------------
# AI technology
# --------------------------------------------------------------------------------------
@dataclass
class AIScenario:
    name: str = "moderate"
    enabled: bool = True
    start_year: float = 3.0  # calendar year (from t=0) at which AI diffusion begins
    # Capability frontier per skill dimension [cognitive, social, physical, creative].
    # Occupation complexity is on a 0..1+ scale; capability >= complexity => AI can do it.
    cap_start: Tuple[float, float, float, float] = (0.20, 0.05, 0.0, 0.10)
    cap_max: Tuple[float, float, float, float] = (0.95, 0.70, 0.55, 0.85)
    mid_years: Tuple[float, float, float, float] = (6.0, 10.0, 14.0, 8.0)
    steep_years: float = 2.5  # logistic time-scale of capability growth
    softness: float = 0.08  # how sharp the capability/complexity threshold is
    # Price of one effective unit of AI labour at quality 1, relative to the initial
    # mean wage per effective unit, and its annual real decline rate.
    cost0: float = 0.60
    cost_decline: float = 0.25
    cost_floor: float = 0.05  # long-run floor (energy/hardware), fraction of cost0
    usable_quality: Tuple[float, float] = (0.30, 0.60)  # AI output unusable below, full above
    hw_share: float = 0.45  # share of AI revenue spent on hardware/energy (real economy)
    # Human oversight needed per unit of AI work (falls as autonomy rises).
    oversight0: float = 0.12
    oversight_min: float = 0.03
    autonomy_years: float = 6.0
    # Augmentation: AI as a tool that raises human productivity.
    augmentation_max: float = 1.0  # extra productivity per unit of cognitive capability gain
    augmentation_skill_bias: float = 0.5  # >0: favours high-ability workers; <0: equalising
    breadth: float = 0.5  # how far AI adoption lets workers perform outside their speciality
    adoption_cost: float = 0.04  # monthly subscription, fraction of initial mean wage
    # Fraction of occupations AI is never allowed / wanted to perform (care, trust, law).
    human_only_share: float = 0.08
    # Firms' organisational adoption speed (per month) and AI-native entrants.
    firm_adoption_speed: float = 0.06
    ai_native_entrants: bool = True
    # Compute supply (chips, energy, data centres). None = unlimited: AI work is sold at the
    # cost path above in any quantity. Otherwise capacity starts at ``compute_start`` x the
    # number of households (in AI work units) when AI arrives and grows ``compute_growth`` a
    # year; when firms want more than that, the price rises until demand fits (scarcity rents
    # go to the AI provider). ``scarcity_speed`` is how fast the price adjusts each month.
    compute_growth: float | None = None
    compute_start: float = 0.05
    scarcity_speed: float = 0.25


# --------------------------------------------------------------------------------------
# New roles / new products
# --------------------------------------------------------------------------------------
@dataclass
class InnovationScenario:
    name: str = "medium"
    new_occ_per_year: float = 1.5  # new occupations (tasks) per year, before AI boost
    new_sector_per_year: float = 0.25  # new consumer product sectors per year
    ai_acceleration: float = 1.0  # innovation rate x (1 + ai_acceleration * ai_progress)
    frontier_gap: Tuple[float, float] = (0.05, 0.35)  # new tasks sit this far above AI
    new_task_weight: Tuple[float, float] = (0.02, 0.06)  # eventual cost share in sector
    human_cx_max: float = 1.2  # most complex work humans can do; new tasks are capped here
    diffusion_years: float = 4.0  # years for a new task/sector to reach its target weight
    new_sector_share: Tuple[float, float] = (0.02, 0.06)  # eventual budget share


# --------------------------------------------------------------------------------------
# Distribution regime
# --------------------------------------------------------------------------------------
@dataclass
class PolicyConfig:
    name: str = "welfare_state"
    # Taxes
    income_tax: float = 0.22  # flat marginal rate above the exemption
    income_exempt: float = 0.25  # exemption, fraction of initial mean wage (indexed)
    top_tax: float = 0.12  # additional marginal rate above top_threshold
    top_threshold: float = 3.0  # multiples of initial mean wage (indexed)
    corporate_tax: float = 0.21
    dividend_tax: float = 0.15
    compute_tax: float = 0.0  # ad-valorem tax on AI/compute purchases ("robot tax")
    wealth_tax: float = 0.0  # annual rate on net wealth above threshold
    wealth_threshold: float = 60.0  # multiples of initial mean monthly wage
    estate_tax: float = 0.0  # share of a deceased household's money taken at inheritance
    # Insurance & transfers
    ui_replacement: float = 0.5
    ui_months: int = 6
    assistance: float = 1.0  # means-tested minimum income, multiple of subsistence cost
    ubi: float = 0.0  # guaranteed floor, fraction of initial mean wage (price indexed)
    ubi_from_income_tax: float = 0.0  # share of income-tax revenue paid out as UBI
    ubi_from_compute_tax: float = 0.0  # share of compute-tax revenue paid out as UBI
    ubi_from_corporate_tax: float = 0.0
    # Public ownership of capital (sovereign wealth fund / universal basic capital)
    swf_initial: float = 0.0  # initial public share of the equity fund
    swf_levy: float = 0.0  # annual new-share issuance to the SWF (fraction of units)
    swf_payout: float = 1.0  # share of SWF dividends paid out equally per household
    # Job guarantee
    job_guarantee: bool = False
    jg_wage: float = 0.55  # fraction of initial mean wage (indexed)
    jg_wait: int = 3  # months unemployed before eligible
    # Retraining
    retrain_subsidy: float = 0.0  # share of tuition paid by government
    retrain_stipend: float = 0.0  # monthly stipend while training (fraction of mean wage)
    # Public consumption & fiscal rule
    gov_consumption: float = 0.14  # normal share of GDP (actual spending follows trend revenue)
    debt_anchor: float = 0.0  # public debt / annual GDP the fiscal rule steers toward
    # Labour-market institutions
    min_wage: float = 0.0  # fraction of initial mean wage (indexed)
    work_hours: float = 1.0  # hours per worker relative to today (work sharing < 1)


# --------------------------------------------------------------------------------------
# Whole simulation
# --------------------------------------------------------------------------------------
@dataclass
class SimConfig:
    n_households: int = 20_000
    n_firms: int = 160
    max_firms: int = 700
    max_occupations: int = 160
    max_sectors: int = 32
    years: float = 30.0
    seed: int = 0
    ai: AIScenario = field(default_factory=AIScenario)
    innovation: InnovationScenario = field(default_factory=InnovationScenario)
    policy: PolicyConfig = field(default_factory=PolicyConfig)

    # --- production ---
    task_sigma: float = 0.7  # elasticity of substitution between tasks (<1: bottlenecks)
    improvise: float = 0.3  # share of an unfilled task other staff can cover
    tfp_growth: float = 0.008  # annual non-AI productivity growth
    # --- firms ---
    markup0: float = 0.35
    markup_step: float = 0.008
    inventory_target: float = 0.25  # months of expected demand
    cash_buffer: float = 1.5  # months of costs kept before paying dividends
    payout: float = 0.5  # share of excess cash paid out each month
    entry_rate: float = 0.03  # potential entrants per sector per month (scaled by excess profit)
    # --- labour market ---
    match_eff: float = 0.55
    natural_u: float = 0.045
    wage_phillips: float = 0.10
    wage_down_rigidity: float = 0.5  # downward wage moves are scaled by this
    wage_indexation: float = 0.5
    quit_rate: float = 0.008
    fire_cap: float = 0.15  # max share of an occupation's staff a firm sheds per month
    # --- macro institutions ---
    monetary_rule: str = "none"  # 'none' | 'public_spending' | 'helicopter' (inflation targeting)
    inflation_target: float = 0.02
    monetary_speed: float = 0.02  # anchor change per month per unit of inflation gap
    # --- households ---
    satiation: float = 15.0  # max real consumption per sector, multiple of initial average
    satiation_essential: float = 4.0
    mpc_base: float = 0.92
    mpc_slope: float = 0.12
    wealth_spend: float = 0.04
    equity_spend: float = 0.003  # monthly consumption out of equity wealth
    liquidity_months: float = 4.0
    subsistence: float = 0.35  # essential real consumption per household-month
    switch_prob: float = 0.25  # chance per sector per month to compare prices
    retire_years: float = 42.0  # mean working life (turnover with inheritance)
    bequest_split: float = 0.5  # share of an estate passed to other (random) households
    retrain_consider: float = 0.15  # monthly chance an eligible worker reviews options
    retrain_horizon: float = 60.0  # months over which retraining payoffs are evaluated
    tuition: float = 0.25  # monthly tuition while retraining (fraction of mean wage)
    retrain_time: float = 1.0  # multiplier on months needed to retrain (0.5 = twice as fast)
    # Consumers' preference for human-made goods and services: each sector's discretionary
    # budget share is scaled by (1 - human_preference x the sector's AI share of task work).
    human_preference: float = 0.0
    # --- capital market ---
    discount_rate: float = 0.05
    fund_retain: float = 0.03

    @property
    def months(self) -> int:
        return int(round(self.years * 12))

    def with_(self, **kw) -> "SimConfig":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------------------
AI_PRESETS = {
    # No AI at all: the counterfactual baseline.
    "none": AIScenario(name="none", enabled=False),
    # AI stays a useful tool for routine cognitive work; robotics barely moves.
    "slow": AIScenario(
        name="slow",
        cap_max=(0.65, 0.40, 0.30, 0.55),
        mid_years=(10.0, 15.0, 20.0, 12.0),
        cost_decline=0.15, cost_floor=0.15,
        augmentation_max=0.5,
        autonomy_years=10.0,
        firm_adoption_speed=0.04,
    ),
    # Most routine and much non-routine cognitive work becomes automatable over ~15 years.
    "moderate": AIScenario(
        name="moderate",
        cap_max=(0.80, 0.55, 0.40, 0.70),
        mid_years=(7.0, 11.0, 15.0, 9.0),
        cost_decline=0.22, cost_floor=0.08,
        augmentation_max=1.0,
    ),
    # Near-human-level cognition within a decade, capable robotics following.
    "fast": AIScenario(
        name="fast",
        cap_max=(1.10, 0.90, 0.75, 1.00),
        mid_years=(4.5, 7.0, 10.0, 5.5),
        cost_decline=0.35, cost_floor=0.05,
        augmentation_max=1.5,
        oversight_min=0.015,
        autonomy_years=4.0,
        firm_adoption_speed=0.10,
    ),
    # Full AGI + robotics: AI exceeds the most complex human work in every dimension.
    "agi": AIScenario(
        name="agi",
        cap_max=(1.60, 1.40, 1.30, 1.50),
        mid_years=(3.0, 5.0, 7.0, 4.0),
        steep_years=2.0,
        cost_decline=0.45, cost_floor=0.02,
        augmentation_max=2.5,
        oversight_min=0.003,
        autonomy_years=3.0,
        human_only_share=0.04,
        firm_adoption_speed=0.14,
    ),
}

INNOVATION_PRESETS = {
    "low": InnovationScenario(name="low", new_occ_per_year=0.4, new_sector_per_year=0.08, ai_acceleration=0.3),
    "medium": InnovationScenario(name="medium"),
    "high": InnovationScenario(
        name="high", new_occ_per_year=4.0, new_sector_per_year=0.5, ai_acceleration=2.0,
        new_task_weight=(0.04, 0.10), new_sector_share=(0.03, 0.08),
    ),
}

POLICY_PRESETS = {
    "laissez_faire": PolicyConfig(
        name="laissez_faire", income_tax=0.10, top_tax=0.0, corporate_tax=0.10, dividend_tax=0.0,
        ui_replacement=0.0, ui_months=0, assistance=0.0, gov_consumption=0.06,
    ),
    "welfare_state": PolicyConfig(name="welfare_state"),
    "ubi_income_tax": PolicyConfig(
        name="ubi_income_tax", income_tax=0.32, top_tax=0.15, ubi_from_income_tax=0.45,
    ),
    "ubi_compute_tax": PolicyConfig(
        name="ubi_compute_tax", compute_tax=0.40, ubi_from_compute_tax=1.0,
    ),
    "ubi_floor": PolicyConfig(name="ubi_floor", ubi=0.30, corporate_tax=0.28, dividend_tax=0.25),
    "sovereign_fund": PolicyConfig(name="sovereign_fund", swf_initial=0.05, swf_levy=0.02, swf_payout=1.0),
    "job_guarantee": PolicyConfig(name="job_guarantee", job_guarantee=True),
    "retraining": PolicyConfig(name="retraining", retrain_subsidy=1.0, retrain_stipend=0.4),
    "work_sharing": PolicyConfig(name="work_sharing", work_hours=0.85),
}


# --------------------------------------------------------------------------------------
# Continuous levels (for sweeps)
# --------------------------------------------------------------------------------------
AI_LADDER = ("slow", "moderate", "fast", "agi")


def _lerp(a, b, w):
    if w <= 0:
        return a
    if w >= 1:
        return b
    if isinstance(a, tuple):
        return tuple(_lerp(x, y, w) for x, y in zip(a, b))
    if isinstance(a, bool) or not isinstance(a, (int, float)) or a is None or b is None:
        return a if w < 0.5 else b
    return a + (b - a) * w


def ai_level(level: float) -> AIScenario:
    """AI usefulness on a continuous scale: 1 = ``slow``, 2 = ``moderate``, 3 = ``fast``,
    4 = ``agi``; values in between interpolate every numeric parameter of the two presets.
    Below 1 the capability gain, tool boost and cost decline of ``slow`` are scaled down, so
    0 is AI that stays at today's capability (not the no-AI counterfactual, which is the
    ``none`` preset)."""
    level = float(level)
    if not 0.0 <= level <= 4.0:
        raise ValueError("ai level must be between 0 and 4")
    if level >= 1.0:
        i = min(int(level), 3)
        lo, hi = AI_PRESETS[AI_LADDER[i - 1]], AI_PRESETS[AI_LADDER[min(i, 3)]]
        w = level - i
        kw = {f: _lerp(getattr(lo, f), getattr(hi, f), w) for f in lo.__dataclass_fields__ if f != "name"}
    else:
        s = AI_PRESETS["slow"]
        kw = {f: getattr(s, f) for f in s.__dataclass_fields__ if f != "name"}
        kw["cap_max"] = tuple(a + (b - a) * level for a, b in zip(s.cap_start, s.cap_max))
        kw["augmentation_max"] = s.augmentation_max * level
        kw["cost_decline"] = s.cost_decline * level
        kw["cost_floor"] = 1.0 - (1.0 - s.cost_floor) * level
    return AIScenario(name=f"ai{level:g}", **kw)


def job_creation(mult: float) -> InnovationScenario:
    """New-work creation as a multiple of the ``medium`` preset: new occupations and new
    product sectors per year are both scaled by ``mult`` (0 = no new kinds of work at all;
    ``low`` is about 0.27 and ``high`` about 2.7, though ``high`` also makes new work bigger)."""
    m = INNOVATION_PRESETS["medium"]
    return replace(m, name=f"jobs{mult:g}", new_occ_per_year=m.new_occ_per_year * mult,
                   new_sector_per_year=m.new_sector_per_year * mult)


def make_config(ai="moderate", innovation="medium", policy: str = "welfare_state",
                **overrides) -> SimConfig:
    """Build a SimConfig from preset names plus keyword overrides. ``ai`` may also be a
    number (continuous level, see ``ai_level``) and ``innovation`` a number (multiple of
    medium new-work creation, see ``job_creation``)."""
    cfg = SimConfig(
        ai=ai_level(ai) if isinstance(ai, (int, float)) else replace(AI_PRESETS[ai]),
        innovation=(job_creation(innovation) if isinstance(innovation, (int, float))
                    else replace(INNOVATION_PRESETS[innovation])),
        policy=replace(POLICY_PRESETS[policy]),
    )
    return replace(cfg, **overrides) if overrides else cfg
