"""The AI projections: how futures are drawn, how growth is measured, and how past errors become bands."""
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from econsim import futures as U  # noqa: E402
from econsim.model import Economy  # noqa: E402

RESULTS = ROOT / "results" / "projections"


@pytest.fixture(scope="module")
def drawn():
    return U.draw(3, 11)


def test_even_draws_cover_the_whole_range():
    d = U.spread(50, U.INPUTS, 1)
    for k, (lo, hi, scale, _) in U.INPUTS.items():
        x = np.log(d[k] / lo) / np.log(hi / lo) if scale == "log" else (d[k] - lo) / (hi - lo)
        assert sorted((x * 50).astype(int)) == list(range(50)), k  # exactly one draw in every fiftieth


def test_futures_fit_today_and_their_group(drawn):
    assert [sum(f["group"] == g for f in drawn) for g in U.GROUPS] == [3, 3, 3]
    for f in drawn:
        ai = U.ai_path(f)
        assert U.GAIN_TODAY[0] <= U.tool_gain(ai, 2026.5) <= U.GAIN_TODAY[1]
        lo, hi = U.GROUPS[f["group"]]
        assert lo <= f["could_do_2030"] < hi
        assert f["could_do_2030"] <= f["could_do_2036"] <= f["could_do_2046"]
    assert drawn == U.draw(3, 11)  # the same draw every time
    assert sum(U.ODDS.values()) == pytest.approx(1)


def test_ability_is_what_the_model_uses(drawn):
    f = drawn[4]
    cfg = replace(U.scenario(f, 3, 1000), years=6.0, burn_in=12)
    e = Economy(cfg)
    for _ in range(66):
        e.step()
    assert e.A == pytest.approx(U.ability(cfg.ai, U.FIRST_YEAR + (e.t - 1) / 12), abs=1e-9)


def test_without_ai_only_the_ai_is_gone(drawn):
    a, b = U.scenario(drawn[0], 5, 300), U.scenario(drawn[0], 5, 300, with_ai=False)
    assert a.ai.enabled and not b.ai.enabled
    assert (a.innovation, a.macro, a.retrain_time, a.policy) == (b.innovation, b.macro, b.retrain_time, b.policy)


def test_renewed_price_weights():
    # one good gets four times as plentiful and as cheap, the other does not change: spending shares stay at a half
    q = np.array([[10.0, 10.0], [40.0, 10.0]])
    v = np.array([[10.0, 10.0], [10.0, 10.0]])
    assert U.chained(q, v)[1] / U.chained(q, v)[0] == pytest.approx(2.0)  # fixed prices would say 2.5
    # a new product does not count as growth in the year it appears
    assert U.chained(np.array([[10.0, 0.0], [10.0, 5.0]]), np.array([[10.0, 0.0], [10.0, 5.0]])) == pytest.approx([10.0, 10.0])


def test_a_short_run_gives_sensible_measures(drawn):
    r = U.run(replace(U.scenario(drawn[0], 5, 1200), years=3.0, burn_in=48))
    assert r.shape == (3, len(U.MEASURES)) and np.isfinite(r).all()
    x = dict(zip(U.MEASURES, r.T))
    assert (x["no_job"] >= x["unemployment"] * 0.8).all() and (x["gdp"] > 0).all()
    assert x["gdp"] / x["gdp"][0] == pytest.approx(x["gdp_fixed_prices"] / x["gdp_fixed_prices"][0], rel=0.05)  # AI has hardly begun, so the two must agree


def test_scale_for_a_kind_never_seen():
    m, s = U.new_kind({"a": (1.0, 0.1, 9), "b": (1.0, 0.1, 9), "c": (1.0, 0.1, 9)})
    assert m == pytest.approx(1.0) and s == pytest.approx(0.1 / np.sqrt(3))  # kinds agree: no extra spread
    m, s = U.new_kind({"a": (0.0, 0.01, 9), "b": (1.0, 0.01, 9)})
    assert m == pytest.approx(0.5, abs=0.01) and s > 0.6  # kinds disagree: a new one could be anywhere


def test_errors_come_from_real_countries():
    o = U.ordinary_errors()
    assert o["gdp"].shape == o["unemployment"].shape == (len(o["who"]), U.AHEAD) and len({c for c, _ in o["who"]}) == 21
    assert np.isfinite(o["gdp"]).all() and abs(o["gdp"].mean()) < 1e-6
    sd = o["gdp"].std(0)
    assert sd[0] < sd[4] < sd[-1]  # looking further ahead is harder
    d = U.Errors().draw(2000)
    assert (d["gdp_scale"] >= 0).all() and 0.3 < np.median(d["gdp_scale"]) < 0.8


def test_weighted_quantiles():
    assert U.quantiles(np.arange(101.0), np.ones(101), (0.5,))[0] == pytest.approx(50)
    assert U.quantiles(np.array([0.0, 10.0]), np.array([1.0, 99.0]), (0.5,))[0] > 9


def test_bands_hold_for_past_events():
    import project
    c = project.check(U.WIDER)
    assert 0.78 <= c["gdp1"]["all"][0] <= 0.90 and 0.78 <= c["du"]["all"][0] <= 0.90
    assert project.check(1.0)["gdp1"]["all"][0] < 0.75  # why they are stretched


def table(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.parametrize("folder", ["", "no_shortages", "sudden"])  # lasting shortages, none, sudden ones on top
def test_saved_projections_are_consistent(folder):
    at = RESULTS / folder
    if not (at / "summary.json").exists():
        pytest.skip("projections not run")
    s = json.loads((at / "summary.json").read_text())
    bands, rows = table(at / "bands.csv"), table(at / "futures.csv")
    assert len({r["id"] for r in rows}) == s["futures"] == sum(s["per_group"].values())
    for b in bands:
        assert float(b["p10"]) <= float(b["p25"]) <= float(b["p50"]) <= float(b["p75"]) <= float(b["p90"])
    at = {(b["group"], b["view"], b["measure"], b["year"]): b for b in bands}
    wide = lambda b: float(b["p90"]) - float(b["p10"])
    for g in ("slow", "all"):  # past errors make the bands wider, never narrower, where AI does little
        assert wide(at[g, "with past errors", "gdp", "2036"]) > 0.8 * wide(at[g, "model", "gdp", "2036"])
    med = np.median([float(r["unemployment"]) for r in rows if r["group"] == "rapid" and r["year"] == "2036"])
    assert med == pytest.approx(float(at["rapid", "model", "unemployment", "2036"]["p50"]), abs=0.3)


@pytest.mark.skipif(not (RESULTS / "compared.csv").exists(), reason="scripts/which_shortage.py not run")
def test_saved_comparison_of_shortages():
    one = {(r["year"], r["group"], r["shortage"]): float(r["gdp_against_none"]) for r in table(RESULTS / "one_at_a_time" / "summary.csv")}
    for y in ("2036", "2046"):
        for g in U.GROUPS:
            assert one[y, g, "none"] == 0 and abs(one[y, g, "computing"]) < 10
            assert one[y, g, "all"] < min(one[y, g, k] for k in U.SINGLE)  # together worse than any one alone
    before, now = ({f["id"]: f for f in table(p / "futures.csv") if f["year"] == "2036"} for p in (RESULTS / "no_shortages", RESULTS))
    assert before.keys() == now.keys()
    for i, f in before.items():  # the same futures, only with a draw of the shortages added
        assert all(now[i][k] == f[k] for k in ("group", *U.INPUTS)) and all(k in now[i] for k in U.SHORTAGE_INPUTS)
    for r in table(RESULTS / "scarcity.csv"):
        assert float(r["p50"]) >= U.SCARCITY[r["measure"]] - 1e-6  # nothing is ever cheaper than normal because it is plentiful
