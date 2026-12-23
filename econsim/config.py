"""Configuration dataclasses and scenario presets.

Three independent axes define an experiment:

* ``AIScenario``         - how fast AI capability, cost and autonomy evolve, and how
                           strongly AI *augments* (rather than replaces) human workers.
* ``InnovationScenario`` - how fast genuinely new occupations ("new roles") and new
                           product sectors appear.
* ``PolicyConfig``       - the distribution regime: taxes, transfers, public ownership,
                           job guarantee, retraining support.

``SimConfig`` bundles the three with population size, horizon and behavioural parameters.

``SimConfig.model`` picks the engine. ``"classic"`` is the original model. ``"extended"`` adds energy
and imports, productive capital and investment, bank credit, a central bank, richer household and firm
behaviour, and shocks (``econsim/extended.py``); it reads three more groups of settings:

* ``StartConfig``     - the economy on day one (inequality, debt, savings, trade dependence).
* ``MacroConfig``     - energy, trade, capital, credit and central-bank parameters.
* ``BehaviourConfig`` - how households and firms form expectations and decide.
* ``LimitsConfig``    - how fast power, raw materials, land and building capacity can grow (off by default).

Units: money is nominal, 1.0 ~= the average monthly wage per effective unit of labour at
the start. One tick is one month.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace, asdict
from typing import Tuple

from .shocks import MachineWave, Shock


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
    # --- crisis tools (extended model). They scale with the crisis signal: how strong the current
    # shock is, or how far unemployment is above its starting level, whichever is larger.
    crisis_transfer: float = 0.0  # monthly cash per recipient at full crisis, fraction of mean wage
    crisis_transfer_reach: float = 1.0  # share of households that get it, poorest first
    energy_cap: float = 0.0  # share of an energy-price rise that government pays for firms
    windfall_tax: float = 0.0  # tax on energy producers' extra profit when energy prices are high
    job_retention: float = 0.0  # share of surplus staff kept on, with 70% of their pay covered
    credit_guarantee: float = 0.0  # share of a credit squeeze that public guarantees undo
    strategic_reserve: float = 0.0  # share of an energy or import shock absorbed for the first 9 months
    stimulus: float = 0.0  # extra public investment at full crisis, share of GDP
    # --- standing tools (extended model) ---
    wage_subsidy: float = 0.0  # share of the gap to 75% of the mean wage that government covers
    tariff: float = 0.0  # tax on imported inputs
    payroll_tax: float = 0.08  # employers' tax on wages (makes people dearer relative to AI)


# --------------------------------------------------------------------------------------
# The economy on day one
# --------------------------------------------------------------------------------------
@dataclass
class StartConfig:
    name: str = "advanced"
    # People (used by both models)
    skill_spread: float = 0.30  # standard deviation of log ability in each skill
    wealth_tail: float = 1.25  # Pareto exponent of share ownership (lower = more concentrated)
    no_equity_share: float = 0.35  # share of households that own no shares at all
    savings: float = 1.0  # cash holdings relative to the model's usual level
    # Economy (extended model only)
    unemployment: float = 0.045  # unemployment the economy starts near and wages settle around
    public_debt: float = 0.60  # government debt / annual GDP
    energy_import_share: float = 0.40  # share of energy bought from abroad
    energy_intensity: float = 1.0  # energy used per unit of output, relative to the base economy
    import_intensity: float = 1.0  # imported inputs per unit of output, relative to the base economy
    export_goods_tilt: float = 1.0  # >1: exports lean more on manufactured goods and food
    ai_foreign_share: float = 0.0  # share of the AI provider's profits that goes abroad
    firm_debt: float = 0.25  # firms' bank loans / annual GDP


# --------------------------------------------------------------------------------------
# Energy, trade, capital, credit, central bank (extended model)
# --------------------------------------------------------------------------------------
@dataclass
class MacroConfig:
    # Energy and imported inputs
    energy_sigma: float = 0.05  # how easily firms use less energy at once when it gets dearer
    energy_sigma_long: float = 0.35  # the same after years of adjusting equipment
    import_sigma: float = 0.30
    input_adjust_years: float = 4.0
    shortage_pass: float = 0.45  # output lost per unit of missing imported inputs, scaled by dependence
    ai_energy_share: float = 0.20  # share of AI's price that is energy
    export_elasticity: float = 1.5  # export response to domestic prices relative to world prices
    # Productive capital
    capital_months: float = 15.0  # price of one unit of monthly capacity, in units of output
    depreciation: float = 0.08  # per year
    utilisation: float = 0.85  # share of capacity firms want to use
    overtime: float = 0.15  # output possible above normal capacity (extra shifts, at higher cost)
    invest_months: float = 24.0  # months over which firms close a capacity gap
    plan_months: float = 18.0  # how far back firms look at sales when planning investment
    margin_invest: float = 1.5  # extra capacity firms want per unit of markup above normal
    ai_integration: float = 3.0  # months of wage bill it costs to make a firm fully AI-ready
    # Credit
    loan_months: float = 9.0  # most a firm can owe, in months of revenue
    loan_term: float = 60.0  # months to repay
    loan_spread: float = 0.02
    risk_spread: float = 0.04  # extra rate for a firm at its borrowing limit
    bank_capital: float = 0.10  # banks' own funds / loans
    bank_floor: float = 0.06  # below this ratio banks start to ration credit
    # Central bank
    central_bank: bool = True
    neutral_rate: float = 0.01  # real rate when inflation is on target and jobs are full
    rate_inflation: float = 1.5  # rate change per point of inflation above target
    rate_jobs: float = 1.0  # rate cut per point of unemployment above normal
    rate_smoothing: float = 0.90
    look_through: float = 0.8  # share of imported inflation the central bank does not react to
    rate_floor: float = 0.0
    asset_purchases: float = 0.03  # further easing possible at the floor, as an equivalent rate cut
    money_finance: float = 0.05  # monthly rise in money-financed public spending per unit of missing inflation
    money_finance_max: float = 0.20  # its ceiling, share of GDP
    # Expected inflation: weight on the target while people trust the central bank
    trust_start: float = 0.80
    trust_decay: float = 0.08  # monthly speed at which trust follows the record
    # Budget rule
    potential_revision: float = 0.002  # monthly downward revision of potential output in a slump
    debt_brake: float = 0.10  # cut in public services (share of GDP) per unit of debt/GDP above target


# --------------------------------------------------------------------------------------
# Shortages that last (extended model, see econsim/limits.py)
# --------------------------------------------------------------------------------------
@dataclass
class LimitsConfig:
    on: bool = False
    start_year: float = 3.0  # until then supply simply follows use (the first years of a run are unusually lively)
    # Fastest yearly growth of what supply can serve (normal savings per product included)
    energy_growth: float = 0.05
    material_growth: float = 0.04
    land_growth: float = 0.015
    building_growth: float = 0.09  # of the amount that is built and installed
    # Years until new supply arrives (power plants, mines, building land, builders)
    energy_lead: float = 4.0
    material_lead: float = 8.0
    land_lead: float = 2.0
    building_lead: float = 1.5
    build_months: float = 14.0  # from order to finished plant or machine
    spare: float = 0.05  # supply at the start beyond the most that was used in the two years before
    # Power for AI
    ai_power: float = 0.01  # share of all energy AI needs three years after it arrives, if its computers are fully used
    ai_power_saving: float = 0.25  # yearly fall in power per unit of AI work ...
    ai_power_least: float = 0.02  # ... down to this: share of today's energy for machines that do as much work as everybody does today
    grid_growth: float = 0.006  # new power for data centres a year, share of all energy
    # Using less of what is dear, over ``adjust_years`` (energy: MacroConfig.energy_sigma_long)
    material_sigma: float = 0.30
    land_sigma: float = 0.50
    adjust_years: float = 4.0

    def __post_init__(self):
        if min(self.energy_growth, self.material_growth, self.land_growth, self.building_growth, self.grid_growth, self.spare, self.ai_power, self.ai_power_least, self.start_year) < 0:
            raise ValueError("limits cannot be negative")
        if min(self.energy_lead, self.material_lead, self.land_lead, self.building_lead, self.adjust_years) <= 0 or self.build_months < 1:
            raise ValueError("lead times must be positive and building takes at least a month")
        if not 0 <= self.ai_power_saving < 1:
            raise ValueError("ai_power_saving must be between 0 and 1")


# --------------------------------------------------------------------------------------
# How agents decide (extended model)
# --------------------------------------------------------------------------------------
@dataclass
class BehaviourConfig:
    # Households
    hand_to_mouth: float = 0.30  # share that keeps almost no savings and spends income as it comes
    caution: float = 1.0  # how much more households save when jobs in their field look risky
    smoothing: float = 0.7  # how far households with savings plan on past-year income, not this month's
    habit: float = 0.80  # weight of last month's spending in this month's plan
    rate_response: float = 0.60  # spending cut per point of real interest rate above neutral, in %
    reservation_decay: float = 0.03  # monthly fall in the lowest pay a jobseeker accepts
    give_up: float = 0.03  # monthly chance that a year-long jobseeker stops looking
    trend_following: float = 0.5  # how far workers extrapolate pay trends when choosing an occupation
    # Firms
    reprice: float = 0.06  # monthly chance to change prices when nothing special happens
    reprice_gap: float = 2.5  # extra chance per unit of gap between actual and wanted price
    pass_down: float = 0.60  # share of a cost fall passed on when repricing (cost rises pass fully)
    hoarding: float = 0.6  # how reluctant firms with healthy cash are to lay off staff
    idle_staff: float = 0.06  # surplus staff such firms keep without cutting at all, share of the team
    wage_premia: float = 0.08  # spread of firm pay policies around the occupation's going rate
    forecast_switching: float = 3.0  # how quickly firms switch to the forecasting rule that works best
    share_markup: float = 0.04  # markup change per unit of relative market-share gain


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
    # --- engine, starting conditions, extended model, shocks ---
    model: str = "classic"  # 'classic' | 'extended'
    start: StartConfig = field(default_factory=StartConfig)
    macro: MacroConfig = field(default_factory=MacroConfig)
    behaviour: BehaviourConfig = field(default_factory=BehaviourConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    shocks: Tuple[Shock, ...] = ()  # extended model only
    random_shocks: float = 0.0  # 0 = none, 1 = about their historical frequency
    wave: MachineWave | None = None  # machines taking over one sector's work (past automation; extended model only)
    policy_start_year: float | None = None  # when the policy regime starts (None = when AI arrives)
    burn_in: int = 72  # months the extended model settles before year 0 (not recorded)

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
        ui_replacement=0.0, ui_months=0, assistance=0.0, gov_consumption=0.06, payroll_tax=0.0,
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

# Crisis tools on top of the welfare state (extended model). ``PACKAGE_INFO`` says what each does.
CRISIS_PACKAGES = {
    "cash_all": PolicyConfig(name="cash_all", crisis_transfer=0.06, crisis_transfer_reach=1.0),
    "cash_targeted": PolicyConfig(name="cash_targeted", crisis_transfer=0.15, crisis_transfer_reach=0.4),
    "energy_cap": PolicyConfig(name="energy_cap", energy_cap=0.7, windfall_tax=0.5),
    "job_retention": PolicyConfig(name="job_retention", job_retention=0.7),
    "credit_backstop": PolicyConfig(name="credit_backstop", credit_guarantee=0.8),
    "strategic_reserve": PolicyConfig(name="strategic_reserve", strategic_reserve=0.6),
    "stimulus": PolicyConfig(name="stimulus", stimulus=0.03),
    "wage_subsidy": PolicyConfig(name="wage_subsidy", wage_subsidy=0.5),
}
POLICY_PRESETS.update(CRISIS_PACKAGES)

PACKAGE_INFO = {
    "laissez_faire": ("Laissez-faire", "Low taxes, no safety net, small government."),
    "welfare_state": ("Welfare state", "Unemployment insurance, a minimum-income floor, public services."),
    "ubi_income_tax": ("UBI from income tax", "Higher income tax, 45% of it paid out equally to everyone."),
    "ubi_compute_tax": ("UBI from an AI tax", "40% tax on AI computing, all of it paid out equally."),
    "ubi_floor": ("UBI floor", "Everyone gets 30% of the starting mean wage, funded by capital taxes."),
    "sovereign_fund": ("Sovereign wealth fund", "The public gains a growing stake in all firms and shares the dividends."),
    "job_guarantee": ("Job guarantee", "A public job for anyone out of work for three months."),
    "retraining": ("Retraining support", "Free courses and a stipend for people changing occupation."),
    "work_sharing": ("Work sharing", "Shorter hours for everyone as AI spreads."),
    "cash_all": ("Crisis cash for everyone", "In a crisis every household gets a monthly payment."),
    "cash_targeted": ("Crisis cash, poorest 40%", "The same budget, paid only to the poorest 40%."),
    "energy_cap": ("Energy price cap", "Government pays 70% of an energy-price rise and taxes windfall profits at 50%."),
    "job_retention": ("Job retention scheme", "Firms keep 70% of surplus staff; government covers most of their pay."),
    "credit_backstop": ("Credit guarantees", "Public guarantees undo 80% of a credit squeeze."),
    "strategic_reserve": ("Strategic reserves", "Stockpiles absorb 60% of energy and import shocks for nine months."),
    "stimulus": ("Public investment boost", "Extra public investment of 3% of GDP at the height of a crisis."),
    "wage_subsidy": ("Low-wage subsidy", "Government pays half of the gap for anyone earning less than 75% of the mean wage."),
}

# --------------------------------------------------------------------------------------
# Starting economies (extended model)
# --------------------------------------------------------------------------------------
START_PRESETS = {
    "advanced": StartConfig(),
    "energy_importer": StartConfig(
        name="energy_importer", energy_import_share=0.80, import_intensity=1.3, public_debt=0.85,
        wealth_tail=1.4, no_equity_share=0.45, unemployment=0.06, ai_foreign_share=0.8),
    "energy_exporter": StartConfig(
        name="energy_exporter", energy_import_share=0.05, energy_intensity=1.3, public_debt=0.30,
        ai_foreign_share=0.6),
    "unequal": StartConfig(
        name="unequal", skill_spread=0.40, wealth_tail=1.1, no_equity_share=0.60, savings=0.6,
        public_debt=0.70, unemployment=0.06),
    "fragile": StartConfig(
        name="fragile", public_debt=1.20, firm_debt=0.45, savings=0.6, unemployment=0.07,
        energy_import_share=0.65, import_intensity=1.2, ai_foreign_share=0.8),
}
START_INFO = {
    "advanced": ("Large advanced economy", "Produces most of its own energy, moderate debt, owns its AI firms."),
    "energy_importer": ("Energy importer", "Buys 80% of its energy and most AI services from abroad."),
    "energy_exporter": ("Energy exporter", "Produces almost all of its own energy, uses more of it, and has little public debt."),
    "unequal": ("Unequal economy", "Wide skill gaps, concentrated ownership, thin savings."),
    "fragile": ("Fragile economy", "High public and business debt, thin savings, dependent on imports."),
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


# Settings the extended model needs to match real-world shares (see scripts/validate.py).
EXTENDED_DEFAULTS = dict(model="extended", markup0=0.42, cash_buffer=1.0, payout=0.35, fund_retain=0.05,
                         quit_rate=0.012, wage_indexation=1.0, switch_prob=0.08,
                         inventory_target=0.5, satiation=60.0, satiation_essential=30.0,
                         subsistence=0.27)


def make_config(ai="moderate", innovation="medium", policy: str = "welfare_state",
                model: str = "classic", start: "str | StartConfig" = "advanced", **overrides) -> SimConfig:
    """Build a SimConfig from preset names plus keyword overrides. ``ai`` may also be a
    number (continuous level, see ``ai_level``) and ``innovation`` a number (multiple of
    medium new-work creation, see ``job_creation``). ``model="extended"`` switches on energy,
    trade, capital, credit, a central bank, richer behaviour and shocks."""
    if model not in ("classic", "extended"):
        raise ValueError("model must be 'classic' or 'extended'")
    if model == "extended":
        overrides = {**EXTENDED_DEFAULTS, **overrides}
    elif overrides.get("shocks") or overrides.get("random_shocks"):
        raise ValueError("shocks need model='extended'")
    overrides["start"] = replace(START_PRESETS[start]) if isinstance(start, str) else start
    cfg = SimConfig(
        ai=ai_level(ai) if isinstance(ai, (int, float)) else replace(AI_PRESETS[ai]),
        innovation=(job_creation(innovation) if isinstance(innovation, (int, float))
                    else replace(INNOVATION_PRESETS[innovation])),
        policy=replace(POLICY_PRESETS[policy]),
    )
    return replace(cfg, **overrides) if overrides else cfg
