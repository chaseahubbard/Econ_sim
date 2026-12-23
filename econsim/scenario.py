"""Scenarios as plain JSON: what the settings page edits, saves and runs.

A scenario names presets and lists only what differs from them::

    {"name": "Energy shock, no AI", "years": 15, "households": 6000, "seed": 0, "seeds": 2,
     "start": {"preset": "energy_importer", "values": {"public_debt": 1.0}},
     "ai": {"level": null, "values": {}},                 # null = no AI, otherwise 0-4
     "jobs": 1.0,
     "policy": {"preset": "energy_cap", "values": {}, "start_year": 0},
     "macro": {}, "behaviour": {}, "sim": {},
     "shortages": false, "limits": {},                    # lasting limits on power, materials, land and building
     "shocks": [{"kind": "energy_crisis", "start_year": 5, "size": 1.0, "length": 1.0}],
     "random_shocks": 0.0}

``FIELDS`` lists every setting that may be changed, with its allowed range. The page is drawn from it
(``options()``) and ``build_config`` rejects anything outside it.
"""
from __future__ import annotations

import math
from dataclasses import asdict, replace

from .config import (AI_PRESETS, INNOVATION_PRESETS, PACKAGE_INFO, POLICY_PRESETS, START_INFO, START_PRESETS,
                     ai_level, make_config)
from .shocks import SHOCK_KINDS, Shock


def _f(section, field, label, lo, hi, step, unit, help_="", main=False):
    return dict(section=section, field=field, label=label, min=lo, max=hi, step=step, unit=unit, help=help_, main=main)


# unit: pct (share shown as %), x (multiple), num, years, months, pp (rate shown as %)
FIELDS = [
    # --- the economy on day one ---
    _f("start", "unemployment", "Unemployment", 0.02, 0.15, 0.005, "pct", "Rate the economy starts near, and around which wages settle.", True),
    _f("start", "public_debt", "Public debt", 0.0, 2.5, 0.05, "pct", "Government debt as a share of yearly GDP.", True),
    _f("start", "energy_import_share", "Energy bought abroad", 0.0, 1.0, 0.05, "pct", "Higher means energy shocks drain more income out of the country.", True),
    _f("start", "import_intensity", "Dependence on imported inputs", 0.3, 2.5, 0.1, "x", "Parts and materials bought abroad, relative to a large advanced economy.", True),
    _f("start", "firm_debt", "Business debt", 0.0, 0.8, 0.05, "pct", "Firms' bank loans as a share of yearly GDP.", True),
    _f("start", "savings", "Household savings", 0.2, 2.5, 0.1, "x", "Cash people start with, relative to normal.", True),
    _f("start", "no_equity_share", "Households owning no shares", 0.0, 0.9, 0.05, "pct", "They get none of the profits, including AI profits.", True),
    _f("start", "wealth_tail", "Spread of share ownership", 1.05, 2.5, 0.05, "num", "Lower means a few households own most shares."),
    _f("start", "skill_spread", "Spread of skills", 0.1, 0.6, 0.02, "num", "Wider gaps in ability give wider gaps in pay."),
    _f("start", "energy_intensity", "Energy used per unit of output", 0.4, 2.5, 0.1, "x"),
    _f("start", "export_goods_tilt", "Exports lean on goods", 0.3, 3.0, 0.1, "x", "Above 1: more manufactured goods and food, fewer services."),
    _f("start", "ai_foreign_share", "AI profits going abroad", 0.0, 1.0, 0.05, "pct", "Share of the AI provider's profits paid to foreign owners."),
    # --- AI ---
    _f("ai", "start_year", "AI arrives in year", 0.0, 20.0, 0.5, "num", "", True),
    _f("ai", "firm_adoption_speed", "How fast firms adopt AI", 0.01, 0.30, 0.01, "pct", "Share of the remaining gap closed each month.", True),
    _f("ai", "cost_decline", "Yearly fall in AI's price", 0.0, 0.6, 0.01, "pct"),
    _f("ai", "augmentation_max", "Boost to people using AI tools", 0.0, 4.0, 0.1, "num", "Extra productivity once AI is fully developed; 1 means doubled."),
    _f("ai", "human_only_share", "Work only people may do", 0.0, 0.5, 0.02, "pct", "Occupations closed to AI by law, trust or preference."),
    _f("ai", "oversight_min", "Human oversight in the long run", 0.0, 0.2, 0.005, "pct", "Human work needed per unit of AI work."),
    # --- work and demand ---
    _f("sim", "retrain_time", "Time it takes to retrain", 0.3, 3.0, 0.1, "x", "", True),
    _f("sim", "human_preference", "Preference for human-made", 0.0, 1.0, 0.05, "pct", "How strongly buyers avoid products made mostly by AI.", True),
    _f("sim", "tfp_growth", "Productivity growth without AI", 0.0, 0.03, 0.001, "pp"),
    _f("sim", "wage_down_rigidity", "How easily pay falls", 0.0, 1.0, 0.05, "num", "0 means pay never falls, 1 means it falls as easily as it rises."),
    _f("sim", "quit_rate", "People changing jobs each month", 0.0, 0.04, 0.001, "pp"),
    _f("sim", "entry_rate", "Rate of new firms", 0.0, 0.12, 0.005, "num"),
    # --- government ---
    _f("policy", "income_tax", "Income tax", 0.0, 0.6, 0.01, "pct", "Flat rate above an exemption.", True),
    _f("policy", "corporate_tax", "Tax on profits", 0.0, 0.6, 0.01, "pct", "", True),
    _f("policy", "compute_tax", "Tax on AI computing", 0.0, 1.0, 0.05, "pct", "", True),
    _f("policy", "ubi", "Basic income", 0.0, 0.8, 0.02, "pct", "Monthly payment to everyone, as a share of the starting average wage.", True),
    _f("policy", "assistance", "Minimum income", 0.0, 2.0, 0.1, "x", "Top-up for the poorest; 1 covers the cost of essentials.", True),
    _f("policy", "gov_consumption", "Public services", 0.0, 0.35, 0.01, "pct", "Normal spending as a share of GDP.", True),
    _f("policy", "top_tax", "Extra tax on high pay", 0.0, 0.5, 0.01, "pct"),
    _f("policy", "dividend_tax", "Tax on dividends", 0.0, 0.6, 0.01, "pct"),
    _f("policy", "wealth_tax", "Yearly wealth tax", 0.0, 0.05, 0.0025, "pp", "On wealth above 60 months of the average wage."),
    _f("policy", "payroll_tax", "Employers' tax on wages", 0.0, 0.4, 0.01, "pct"),
    _f("policy", "tariff", "Tariff on imports", 0.0, 0.6, 0.01, "pct"),
    _f("policy", "min_wage", "Minimum wage", 0.0, 0.8, 0.02, "pct", "Share of the starting average wage."),
    _f("policy", "ui_replacement", "Unemployment benefit", 0.0, 1.0, 0.05, "pct", "Share of the last wage."),
    _f("policy", "ui_months", "Months of unemployment benefit", 0, 36, 1, "num"),
    _f("policy", "swf_levy", "Firms' shares moved into a public fund", 0.0, 0.10, 0.005, "pp", "Per year; everyone gets the fund's dividends."),
    _f("policy", "retrain_subsidy", "Tuition paid by the state", 0.0, 1.0, 0.05, "pct"),
    _f("policy", "retrain_stipend", "Pay while retraining", 0.0, 1.0, 0.05, "pct", "Share of the average wage."),
    _f("policy", "work_hours", "Hours per worker", 0.6, 1.0, 0.01, "pct", "Below 100% is work sharing."),
    _f("policy", "wage_subsidy", "Low-wage subsidy", 0.0, 1.0, 0.05, "pct", "Share of the gap to 75% of the average wage that is topped up."),
    _f("policy", "crisis_transfer", "Crisis cash", 0.0, 0.5, 0.01, "pct", "Monthly payment at the height of a crisis, as a share of the average wage."),
    _f("policy", "crisis_transfer_reach", "Who gets crisis cash", 0.05, 1.0, 0.05, "pct", "Share of households, poorest first."),
    _f("policy", "energy_cap", "Energy price cap", 0.0, 1.0, 0.05, "pct", "Share of an energy-price rise the government pays."),
    _f("policy", "windfall_tax", "Windfall tax on energy producers", 0.0, 1.0, 0.05, "pct"),
    _f("policy", "job_retention", "Job retention", 0.0, 1.0, 0.05, "pct", "Share of surplus staff kept on in a crisis."),
    _f("policy", "credit_guarantee", "Credit guarantees", 0.0, 1.0, 0.05, "pct", "Share of a credit squeeze undone."),
    _f("policy", "strategic_reserve", "Strategic reserves", 0.0, 1.0, 0.05, "pct", "Share of an energy or import shock absorbed for nine months."),
    _f("policy", "stimulus", "Crisis public investment", 0.0, 0.10, 0.005, "pp", "Extra spending at the height of a crisis, share of GDP."),
    # --- banks, trade, investment ---
    _f("macro", "bank_capital", "Banks' own funds", 0.06, 0.25, 0.01, "pct", "Share of loans; thinner cushions make credit crises worse.", True),
    _f("macro", "loan_spread", "Normal interest margin on business loans", 0.0, 0.08, 0.005, "pp"),
    _f("macro", "rate_inflation", "Central bank's reaction to inflation", 0.5, 4.0, 0.1, "x", "Rate change per point of inflation above target.", True),
    _f("macro", "look_through", "Imported inflation it ignores", 0.0, 1.0, 0.05, "pct", "", True),
    _f("macro", "debt_brake", "Strictness of the debt rule", 0.0, 0.5, 0.02, "num", "How hard public services are cut when debt is above target."),
    _f("macro", "energy_sigma", "How easily firms save energy at once", 0.0, 0.4, 0.01, "num"),
    _f("macro", "export_elasticity", "How strongly exports react to prices", 0.0, 4.0, 0.1, "num"),
    _f("macro", "ai_energy_share", "Energy share of AI's cost", 0.0, 0.7, 0.05, "pct"),
    _f("macro", "money_finance_max", "Limit on money-financed spending", 0.0, 0.4, 0.02, "pct", "Last resort against falling prices, share of GDP."),
    # --- lasting shortages (only used when they are switched on) ---
    _f("limits", "energy_growth", "Energy supply, fastest growth a year", 0.0, 0.2, 0.005, "pct", "What it can serve, normal savings included.", True),
    _f("limits", "material_growth", "Raw materials, fastest growth a year", 0.0, 0.2, 0.005, "pct", "", True),
    _f("limits", "land_growth", "Usable land, fastest growth a year", 0.0, 0.1, 0.001, "pct", "New building land, denser use and better harvests.", True),
    _f("limits", "building_growth", "Construction, fastest growth a year", 0.0, 0.3, 0.005, "pct", "Orders beyond it have to wait.", True),
    _f("limits", "build_months", "Months from order to finished plant", 1.0, 48.0, 1.0, "num", "", True),
    _f("limits", "grid_growth", "New power for data centres a year", 0.0, 0.05, 0.001, "pct", "Share of all energy."),
    _f("limits", "ai_power", "Power AI needs early on", 0.0, 0.05, 0.001, "pct", "Share of all energy, three years after AI arrives."),
    _f("limits", "ai_power_saving", "Yearly fall in power per unit of AI work", 0.0, 0.5, 0.01, "pct"),
    _f("limits", "spare", "Spare supply at the start", 0.0, 0.3, 0.01, "pct"),
    _f("limits", "start_year", "Supply can fall short from year", 0.0, 20.0, 0.5, "num", "Until then it simply follows use."),
    # --- how people and firms decide ---
    _f("behaviour", "hand_to_mouth", "Households living month to month", 0.0, 0.8, 0.05, "pct", "They spend income as it comes and keep almost no savings.", True),
    _f("behaviour", "caution", "Caution when jobs look risky", 0.0, 4.0, 0.1, "x", "", True),
    _f("behaviour", "hoarding", "Reluctance to lay people off", 0.0, 1.0, 0.05, "num", "", True),
    _f("behaviour", "reprice", "Chance a price changes in a month", 0.01, 0.5, 0.01, "pct", "", True),
    _f("behaviour", "habit", "Spending habits", 0.0, 0.95, 0.05, "num", "Weight of last month's spending in this month's plan."),
    _f("behaviour", "smoothing", "Planning on yearly income", 0.0, 1.0, 0.05, "num", "0 means people react to this month's income."),
    _f("behaviour", "give_up", "Jobseekers giving up", 0.0, 0.2, 0.01, "pct", "Monthly chance after a year without work."),
    _f("behaviour", "trend_following", "Following pay trends into new jobs", 0.0, 2.0, 0.1, "x"),
    _f("behaviour", "pass_down", "Cost cuts passed on to buyers", 0.0, 1.0, 0.05, "pct"),
    _f("behaviour", "forecast_switching", "Switching to the better forecast", 0.0, 10.0, 0.5, "num", "How quickly firms adopt the forecasting rule that works best."),
]
BY_SECTION: dict[str, dict[str, dict]] = {}
for _d in FIELDS:
    BY_SECTION.setdefault(_d["section"], {})[_d["field"]] = _d

LIMITS = {"years": (1, 40), "households": (1000, 20000), "seeds": (1, 6), "seed": (0, 9999), "jobs": (0, 5),
          "random_shocks": (0, 5), "shocks": 12, "shock_size": (0, 3), "shock_length": (0.25, 4)}

DEFAULT = {"name": "", "years": 15, "households": 5000, "seed": 0, "seeds": 1,
           "start": {"preset": "advanced", "values": {}}, "ai": {"level": 2.0, "values": {}}, "jobs": 1.0,
           "policy": {"preset": "welfare_state", "values": {}, "start_year": 0},
           "macro": {}, "behaviour": {}, "sim": {}, "shortages": False, "limits": {}, "shocks": [], "random_shocks": 0.0}


def _num(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{what} must be a number")
    if not lo - 1e-9 <= v <= hi + 1e-9:
        raise ValueError(f"{what} must be between {lo:g} and {hi:g}")
    return v


def _dict(v, what):
    if not isinstance(v, dict):
        raise ValueError(f"{what} must be an object")
    return v


def _values(section, given):
    out = {}
    for k, v in _dict(given, section).items():
        f = BY_SECTION[section].get(k)
        if f is None:
            raise ValueError(f"unknown setting {section}.{k}")
        v = _num(v, f["min"], f["max"], f["label"])
        out[k] = int(v) if f["field"] == "ui_months" else float(v)
    return out


def _preset(given, presets, what):
    p = _dict(given, what).get("preset")
    if not isinstance(p, str) or p not in presets:
        raise ValueError(f"unknown {what} preset {p!r}")
    return p


def complete(sc: dict) -> dict:
    """The scenario with defaults filled in. Unknown top-level keys are an error."""
    _dict(sc, "scenario")
    extra = set(sc) - set(DEFAULT)
    if extra:
        raise ValueError(f"unknown scenario keys: {', '.join(sorted(map(str, extra)))}")
    out = {**DEFAULT, **sc}
    for k in ("start", "ai", "policy"):
        extra = set(_dict(out[k], k)) - set(DEFAULT[k])
        if extra:
            raise ValueError(f"unknown keys in {k}: {', '.join(sorted(map(str, extra)))}")
        out[k] = {**DEFAULT[k], **out[k]}
    out["name"] = str(out["name"])[:80]
    for k in ("households", "seed", "seeds"):
        out[k] = int(_num(out[k], *LIMITS[k], k))
    out["years"] = _num(out["years"], *LIMITS["years"], "years")
    if not isinstance(out["shortages"], bool):
        raise ValueError("shortages must be true or false")
    return out


def build_config(sc: dict, draw: int = 0):
    """SimConfig for a scenario; ``draw`` picks which of its ``seeds`` repetitions."""
    sc = complete(sc)
    start = replace(START_PRESETS[_preset(sc["start"], START_PRESETS, "start")], **_values("start", sc["start"]["values"]))
    policy = replace(POLICY_PRESETS[_preset(sc["policy"], POLICY_PRESETS, "policy")], **_values("policy", sc["policy"]["values"]))
    py = sc["policy"]["start_year"]
    if py is not None:
        py = float(_num(py, 0, LIMITS["years"][1], "policy start year"))
    level = sc["ai"]["level"]
    ai = AI_PRESETS["none"] if level is None else ai_level(_num(level, 0, 4, "AI level"))
    ai = replace(ai, **_values("ai", sc["ai"]["values"]))
    if not isinstance(sc["shocks"], list) or len(sc["shocks"]) > LIMITS["shocks"]:
        raise ValueError(f"shocks must be a list of at most {LIMITS['shocks']}")
    shocks = []
    for s in sc["shocks"]:
        kind = _dict(s, "shock").get("kind")
        if not isinstance(kind, str) or kind not in SHOCK_KINDS:
            raise ValueError(f"unknown shock kind {kind!r}")
        length = _num(s.get("length", 1.0), *LIMITS["shock_length"], "shock length")
        ramp, hold, fade = (length * x for x in SHOCK_KINDS[kind]["profile"])
        shocks.append(Shock(kind, start_year=float(_num(s.get("start_year", 5), 0, LIMITS["years"][1], "shock year")),
                            size=float(_num(s.get("size", 1.0), *LIMITS["shock_size"], "shock size")),
                            ramp=ramp, hold=hold, fade=fade))
    cfg = make_config("moderate", float(_num(sc["jobs"], *LIMITS["jobs"], "new kinds of work")), model="extended",
                      start=start, n_households=sc["households"],
                      years=float(sc["years"]), seed=sc["seed"] + draw,
                      shocks=tuple(shocks), random_shocks=float(_num(sc["random_shocks"], *LIMITS["random_shocks"], "random shocks")),
                      policy_start_year=py, **_values("sim", sc["sim"]))
    return replace(cfg, ai=ai, policy=policy, macro=replace(cfg.macro, **_values("macro", sc["macro"])),
                   behaviour=replace(cfg.behaviour, **_values("behaviour", sc["behaviour"])),
                   limits=replace(cfg.limits, on=sc["shortages"], **_values("limits", sc["limits"])))


def options() -> dict:
    """Everything the settings page needs to draw itself."""
    base = make_config("moderate", model="extended")

    def pick(section, obj):
        d = asdict(obj)
        return {k: d[k] for k in BY_SECTION[section]}

    return {
        "fields": FIELDS, "limits": LIMITS, "default": DEFAULT,
        "start": {k: dict(label=START_INFO[k][0], what=START_INFO[k][1], values=pick("start", v)) for k, v in START_PRESETS.items()},
        "policy": {k: dict(label=PACKAGE_INFO[k][0], what=PACKAGE_INFO[k][1], values=pick("policy", v)) for k, v in POLICY_PRESETS.items()},
        "ai": [pick("ai", ai_level(i / 10)) for i in range(41)],  # index = 10 x level
        "macro": pick("macro", base.macro), "behaviour": pick("behaviour", base.behaviour),
        "limits_base": pick("limits", base.limits),
        "sim": {k: getattr(base, k) for k in BY_SECTION["sim"]},
        "jobs_presets": {k: v.new_occ_per_year / INNOVATION_PRESETS["medium"].new_occ_per_year for k, v in INNOVATION_PRESETS.items()},
        "shocks": {k: {f: v[f] for f in ("label", "what", "basis", "profile", "hazard")} for k, v in SHOCK_KINDS.items()},
    }
