"""Lasting shortages: power, raw materials, land, building capacity and power for data centres."""
import math
from dataclasses import replace

import numpy as np
import pytest

from econsim import Economy, LimitsConfig, make_config
from econsim import futures as U
from econsim.limits import DEAREST, Supply
from econsim.shocks import Shock

RAPID = dict(level=3.8, halfway=5.5, suddenness=2.0, robot_lag=1.3, price_fall=0.4, price_floor=0.03, adoption=0.10, tool_boost=1.5, human_only=0.06,
             oversight=0.01, computing=1.0, human_made=0.1, profits_abroad=0.2, new_work=1.0, retraining=1.0, pay_falls=0.5, investment=18.0)
TIGHT = dict(energy=0.03, materials=0.025, land=0.003, building=0.06, build_time=24.0, grid=0.004, power_saving=0.15)


def small(cfg, years):
    return Economy(replace(cfg, n_households=1500, years=float(years)))


@pytest.fixture(scope="module")
def pair():
    """One rapid future to 2040, with and without tight limits."""
    return tuple(small(U.scenario(f, 5, 1500), 18).run().dataframe() for f in (RAPID, {**RAPID, **TIGHT}))


def test_supply_keeps_its_pace_and_the_price_balances():
    s = Supply(fastest=0.04, lead_years=2.0, spare=0.05, growth=0.01, past=[1.0] * 24)
    use, before, prices = 1.0, s.supply, []
    for m in range(240):
        use *= math.exp(0.10 / 12) * s.price ** -0.02  # buyers want 10% more a year, and less when it is dear
        s.update(use)
        assert 0 <= math.log(s.supply / before) <= 0.04 / 12 + 1e-12
        before = s.supply
        prices.append(s.price)
        assert 1 <= s.price <= DEAREST and 0 <= s.short <= 0.9
    assert prices[0] == 1  # enough at first
    assert np.mean(prices[-60:]) == pytest.approx(math.exp((0.10 - 0.04) / (12 * 0.02)), rel=0.15)  # the price at which buyers want only 4% more a year
    assert use / s.supply == pytest.approx(1, abs=0.05)


def test_plenty_costs_nothing():
    s = Supply(fastest=0.05, lead_years=3.0, spare=0.05, growth=0.02, past=[1.0] * 24)
    for m in range(240):
        s.update(math.exp(0.02 * m / 12))
    assert s.price == 1 and s.short == 0


def test_limits_that_are_off_change_nothing():
    cfg = make_config("fast", model="extended", n_households=1500, years=3, seed=2)
    a = Economy(cfg).run().dataframe()
    b = Economy(replace(cfg, limits=LimitsConfig(on=False, energy_growth=0.0, build_months=40, grid_growth=0.0))).run().dataframe()
    assert a.equals(b) and "energy_scarcity" not in a


def test_futures_are_the_same_until_the_limits_start(pair):
    free, tight = pair
    n = 12 * (U.TODAY - U.FIRST_YEAR)
    assert np.array_equal(free.unemployment[:n], tight.unemployment[:n]) or np.allclose(free.ai_task_share[:n], tight.ai_task_share[:n])
    assert tight.energy_scarcity[:n - 1].isna().all() and tight.energy_scarcity[n + 1:].notna().all()


def test_tight_limits_hold_growth_back_and_no_money_leaks(pair):
    free, tight = pair
    assert tight.money_drift.abs().max() < 1e-6
    last = lambda d, k: d[k][-24:].mean()
    assert last(tight, "gdp_real") < 0.8 * last(free, "gdp_real")
    assert max(tight[k].max() for k in ("energy_scarcity", "material_scarcity", "land_scarcity")) > 1.3
    assert tight.building_queue.max() > 0.1
    on = tight[tight.energy_supply.notna()]
    years = (len(on) - 1) / 12
    assert math.log(on.energy_supply.iloc[-1] / on.energy_supply.iloc[0]) / years <= TIGHT["energy"] + 1e-9
    assert (on.energy_use / on.energy_supply)[24:].max() < 1.25  # nobody uses much more than there is


def test_ai_only_gets_the_power_it_is_connected_to(pair):
    on = pair[1][pair[1].ai_power_vs_connected.notna()]
    assert on.ai_power_vs_connected[1:].max() <= 1 + 1e-9 and on.compute_use_vs_cap[1:].max() <= 1 + 1e-9
    assert on.ai_refused.max() > 0.1  # firms wanted more
    assert on.ai_energy_share.iloc[-1] > on.ai_energy_share.iloc[0]


def test_without_ai_limits_hardly_matter():
    f = {**RAPID, **TIGHT, "energy": 0.05, "materials": 0.04, "land": 0.015, "building": 0.10, "build_time": 14.0}
    free = {k: v for k, v in f.items() if k not in U.SHORTAGE_INPUTS}
    a, b = (np.mean([small(U.scenario(x, s, 1500, with_ai=False), 14).run().dataframe().gdp_real[-36:].mean() for s in (5, 6)]) for x in (free, f))
    assert b == pytest.approx(a, rel=0.06)


def test_a_sudden_energy_cut_raises_the_price_and_lowers_output():
    gdp, price = [], []
    for seed in (1, 2):
        for cut in (0.0, 0.07):
            cfg = make_config("none", 0.0, model="extended", n_households=1500, years=6, seed=seed, limits=LimitsConfig(on=True, start_year=3))
            e = Economy(replace(cfg, macro=replace(cfg.macro, **U.SAVE_ENERGY)))
            for m in range(72):
                if m == 48 and cut:
                    s = e.lim.energy
                    s.supply, s.fastest, s.growth = s.smooth * (1 - cut), 0.0, 0.0
                e.step()
            d = e.dataframe()
            gdp.append(d.gdp_real[-12:].mean())
            price.append(d.energy_scarcity[-12:].mean())
    assert min(price[1], price[3]) > 1.2 > 1.05 > max(price[0], price[2])
    assert -0.08 < (gdp[1] + gdp[3]) / (gdp[0] + gdp[2]) - 1 < -0.005


def test_a_chip_embargo_cuts_computing_capacity():
    cfg = U.scenario(RAPID, 5, 1000)
    a, b = (small(replace(cfg, shocks=s), 5) for s in ((), (Shock("chip_embargo", start_year=3.5, size=1.0),)))
    for _ in range(56):
        a.step(), b.step()
    assert b.compute_cap < 0.95 * a.compute_cap


def test_bad_limits_are_refused():
    for bad in (dict(energy_growth=-0.1), dict(build_months=0), dict(ai_power_saving=1.0), dict(land_lead=0.0)):
        with pytest.raises(ValueError):
            LimitsConfig(**bad)


def test_shortage_draws_keep_the_futures_paired():
    rows = [{**RAPID, "group": "rapid", "seed": i} for i in range(20)]
    out = U.with_shortages(rows, U.SHORTAGE_INPUTS, 9)
    assert out == U.with_shortages(rows, U.SHORTAGE_INPUTS, 9)
    for a, b in zip(rows, out):
        assert all(b[k] == v for k, v in a.items())
        assert all(lo <= b[k] <= hi for k, (lo, hi, *_) in U.SHORTAGE_INPUTS.items())
        a_, b_ = U.scenario(a, a["seed"], 300), U.scenario(b, b["seed"], 300)
        assert (a_.ai, a_.innovation, a_.seed) == (b_.ai, b_.innovation, b_.seed) and b_.limits.on and not a_.limits.on


def test_sudden_shortages_come_after_today_and_hit_both_sides_alike():
    some = [U.sudden_shortages(s, True) for s in range(200)]
    assert all(x.start_year >= U.TODAY - U.FIRST_YEAR and 0.3 <= x.size <= 2 for s in some for x in s)
    for s in range(20):
        a, b = U.sudden_shortages(s, True), U.sudden_shortages(s, False)
        assert [x for x in a if x.kind != "chip_embargo"] == list(b)
    per_year = np.mean([sum(x.kind == "energy_crisis" for x in s) for s in some]) / (U.FIRST_YEAR + U.YEARS - U.TODAY)
    assert 0.02 < per_year < 0.05  # about one a generation


def test_only_one_kind_of_shortage():
    f = {**RAPID, **TIGHT}
    d = small(U.scenario(U.only(f, "land"), 5, 1500), 14).run().dataframe()
    assert d.land_scarcity.max() > 1.1 and max(d.energy_scarcity.max(), d.material_scarcity.max()) < 1.05 and d.building_queue.max() < 0.05
