"""The extended model: energy, trade, capital, credit, central bank, shocks and crisis tools."""
import numpy as np
import pytest

import econsim.extended as extended
from econsim import SHOCK_KINDS, START_PRESETS, Economy, Shock, make_config, parse_shock

SMALL = dict(model="extended", n_households=2000, policy_start_year=0.0)


def run(ai="none", policy="welfare_state", years=4, seed=0, **kw):
    return Economy(make_config(ai, policy=policy, years=years, seed=seed, **{**SMALL, **kw})).run()


def frame(**kw):
    return run(**kw).dataframe()


@pytest.mark.parametrize("kw", [
    dict(ai="agi", policy="ubi_compute_tax", shocks=(Shock("chip_embargo", 3.0), Shock("ai_outage", 4.0)), years=6),
    dict(policy="energy_cap", start="energy_importer", shocks=(Shock("war_abroad", 1.0, 2.0),)),
    dict(policy="job_retention", start="fragile", shocks=(Shock("war_home", 0.5), Shock("financial_crisis", 1.0))),
    dict(ai="fast", policy="sovereign_fund", start="unequal", random_shocks=5.0, years=6),
    dict(policy="stimulus", start="energy_exporter", shocks=(Shock("pandemic", 1.0), Shock("trade_war", 2.0))),
], ids=lambda kw: kw["policy"])
def test_money_is_conserved_and_values_stay_finite(kw):
    econ = run(**kw)
    df = econ.dataframe()
    assert df.money_drift.abs().max() < 1e-3
    assert np.isfinite(df.to_numpy(dtype=float)).all()
    assert (econ.h_money > -1e-6).all()
    assert df.unemployment.between(0, 1).all() and (df.gdp_real > 0).all()


def test_same_seed_same_result_with_or_without_the_warm_start_cache():
    kw = dict(shocks=(Shock("energy_crisis", 1.0),), years=2, seed=3)
    extended._WARM.clear()
    a = frame(**kw)
    b = frame(**kw)  # this one reuses the settled starting economy
    assert a.equals(b)
    assert not a.gdp_real.equals(frame(**{**kw, "seed": 4}).gdp_real)


def test_scenarios_are_paired():
    """Same seed: identical until something differs, and tools without a crisis change nothing."""
    base = frame(years=3)
    assert base.equals(frame(years=3, shocks=(Shock("war_home", 1.0, size=0.0),)))
    hit = frame(years=3, shocks=(Shock("war_home", 1.5),))
    assert base.gdp_real[:18].equals(hit.gdp_real[:18])
    assert base.gdp_real[24:].mean() > hit.gdp_real[24:].mean()
    assert base.equals(frame(years=3, policy="energy_cap"))


def test_random_shocks_do_not_depend_on_the_policy():
    def seen(policy):
        return [(e["t"], e["kind"], e["size"]) for e in run(policy=policy, random_shocks=4.0, years=8).events if e["type"] == "shock"]
    a = seen("welfare_state")
    assert a and a == seen("ubi_floor")


@pytest.mark.parametrize("kind,column,sign", [
    ("energy_crisis", "price_level", 1), ("supply_chain", "gdp_real", -1), ("pandemic", "mean_cons_real", -1),
    ("financial_crisis", "investment_real", -1), ("crop_failure", "price_level", 1), ("trade_war", "imports_gdp", -1),
])
def test_shocks_push_the_right_way(kind, column, sign):
    w = slice(12, 27)
    d = [frame(seed=s, years=2.25, shocks=(Shock(kind, 0.75),))[column][w].mean() / frame(seed=s, years=2.25)[column][w].mean() - 1
         for s in (0, 1)]
    assert sign * np.mean(d) > 0


def test_energy_cap_and_targeted_cash_do_their_job():
    shock = dict(shocks=(Shock("energy_crisis", 0.5, 1.5),), years=2.5, start="energy_importer")
    w = slice(9, 30)
    plain, cap, cash = (frame(policy=p, **shock) for p in ("welfare_state", "energy_cap", "cash_targeted"))
    assert cap.price_level[w].mean() < plain.price_level[w].mean()
    assert cap.crisis_spending_gdp[w].mean() > 0
    assert cash.low40_cons_real[w].mean() > plain.low40_cons_real[w].mean()


def test_starting_conditions_show_up():
    d = {k: frame(start=k, years=1).iloc[0] for k in START_PRESETS}
    assert d["fragile"].gov_debt_gdp > d["advanced"].gov_debt_gdp > d["energy_exporter"].gov_debt_gdp
    assert d["energy_importer"].imports_gdp > d["advanced"].imports_gdp
    assert d["unequal"].gini_wealth > d["advanced"].gini_wealth


def test_shock_profile_and_parsing():
    s = Shock("energy_crisis", start_year=2.0)
    ramp, hold, fade = s.profile
    lv = [s.level(t) for t in range(80)]
    assert max(lv[:24]) == 0 and max(lv) == 1 and lv[-1] == 0
    assert sum(x > 0 for x in lv) == pytest.approx(ramp + hold + fade, abs=1)
    p = parse_shock("war_abroad@6x1.5")
    assert (p.kind, p.start_year, p.size) == ("war_abroad", 6.0, 1.5)
    with pytest.raises(ValueError):
        Shock("alien_invasion")
    with pytest.raises(ValueError):
        Shock("pandemic", size=-1)
    for k in SHOCK_KINDS.values():
        assert k["label"] and k["what"] and k["basis"]


def test_classic_model_refuses_shocks():
    with pytest.raises(ValueError):
        make_config("none", shocks=(Shock("pandemic"),))


def test_wellbeing_counts_public_services():
    """A basic income paid for with fewer public services must not look better than it is."""
    a, b = frame(years=5), frame(years=5, policy="ubi_floor")
    late = slice(24, None)
    assert b.services_real[late].mean() < 0.85 * a.services_real[late].mean()
    private = (b.welfare_log_cons - a.welfare_log_cons)[late].mean()
    overall = (b.wellbeing_log - a.wellbeing_log)[late].mean()
    assert overall < private - 0.05
