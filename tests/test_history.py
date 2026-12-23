"""The history test: events, split, scenarios, marks and simple rules. Run: pytest tests/test_history.py (~10 s)."""
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from econsim import Economy, history as H  # noqa: E402
from econsim.shocks import MeasuredShock  # noqa: E402

EVENTS = H.load_events()
TUNE, HELD = H.split(EVENTS)


def test_events_follow_the_rules():
    assert len(EVENTS) == 156 and len({e.id for e in EVENTS}) == 156
    assert {e.kind for e in EVENTS} == set(H.KINDS)
    for e in EVENTS:
        assert e.x["income"] >= 2.5 and e.y["gdp0"] is not None
        if e.kind == "disaster":
            assert e.x["d0"] >= 2
        if e.kind == "harvest":
            assert e.x["d0"] <= -20
        if e.kind == "export":
            assert e.x["d0"] <= -8
        if e.kind == "energy":
            assert e.x["d0"] >= 40 and e.x["net_fuel"] >= 2
        for t, cap in H.CAPS.items():
            assert e.y[t] is None or abs(e.y[t]) <= cap


def test_halves_do_not_share_an_episode():
    assert not {e.id for e in TUNE} & {e.id for e in HELD}
    assert not {e.group for e in TUNE} & {e.group for e in HELD}
    assert len(TUNE) + len(HELD) == 156 and abs(len(TUNE) - len(HELD)) <= 8
    assert [e.id for e in H.split(EVENTS)[1]] == [e.id for e in HELD]  # the same split every time


def test_scenarios_carry_no_names_or_outcomes():
    for e in EVENTS:
        cfg = H.scenario(e, 0, 300)
        text = repr(cfg)
        assert not re.search(rf"\b{e.country}\b|(?<![\d.]){e.year}(?![\d.])", text)
        twin = H.Event(e.kind, "XXX", 1900, e.x, {t: 9.9 for t in H.TARGETS})
        assert repr(H.scenario(twin, 0, 300)) == text  # what really happened cannot leak in
        assert not cfg.ai.enabled


def test_every_shock_is_finite_and_sized_by_the_data():
    for e in EVENTS:
        s = H.shock_of(e)
        assert all(math.isfinite(v) for p in s.paths.values() for v in p)
        assert any(abs(v) > 0 for p in s.paths.values() for v in p)
    drought = next(e for e in EVENTS if e.kind == "harvest")
    worse = H.Event("harvest", "", 0, {**drought.x, "d0": drought.x["d0"] * 1.5}, drought.y)
    assert min(H.shock_of(worse).paths["food_productivity"]) < min(H.shock_of(drought).paths["food_productivity"])


def test_measured_shock_rejects_nonsense():
    with pytest.raises(ValueError):
        MeasuredShock({"moon": (1.0,)})
    with pytest.raises(ValueError):
        MeasuredShock({"energy_price": (float("nan"),)})
    s = MeasuredShock({"energy_price": (0.2, 0.4)}, start_year=1)
    assert [s.value("energy_price", t) for t in (11, 12, 13, 14)] == [0.0, 0.2, 0.4, 0.0]


def test_marks_mean_what_they_say():
    truth = {e.id: {t: (e.y[t] or 0.0) for t in H.TARGETS} for e in HELD}
    half = {i: {t: v / 2 for t, v in p.items()} for i, p in truth.items()}
    zero = {e.id: H.nothing()(e) for e in HELD}
    wrong = {i: {t: -v for t, v in p.items()} for i, p in truth.items()}
    assert [round(H.mark(HELD, p)) for p in (truth, half, zero, wrong)] == [100, 50, 0, -100]
    assert H.order_right(HELD, truth)[0] == 100 and H.order_right(HELD, zero)[0] == 50 and H.order_right(HELD, wrong)[0] == 0
    assert H.swapped_mark(HELD, truth) < 40
    assert 20 < H.best_possible(HELD) < 60
    r = H.mark_range(HELD, {"half": half, "zero": zero}, draws=200)
    assert r["marks"]["half"][0] == pytest.approx(50, abs=0.2) and r["leads"]["half", "zero"][0] == pytest.approx(50, abs=0.2)


def test_simple_rules_only_use_the_tuning_half():
    for rule in (H.usual_effect, H.straight_line):
        f = rule(TUNE)
        assert H.mark(TUNE, {e.id: f(e) for e in TUNE}) > 5
        changed = [H.Event(e.kind, e.country, e.year, e.x, {t: 9.0 for t in H.TARGETS}) for e in HELD]
        assert [f(e) for e in changed] == [f(e) for e in HELD]


def test_model_runs_an_event_and_responds():
    e = next(e for e in TUNE if e.kind == "pandemic")
    keep = ("gdp_real", "unemployment", "price_level")
    runs = [Economy(H.scenario(e, 1, 600, shocked=s)).run().dataframe() for s in (True, False)]
    a, b = [{k: d[k].to_numpy() for k in keep} for d in runs]
    out = H.outcome(a, b)
    assert out["gdp0"] < -2 and all(np.isfinite(list(out.values())))
    assert H.outcome(b, b) == {t: 0.0 for t in H.TARGETS}


def test_total_collapse_gives_an_answer():
    worst = max((e for e in EVENTS if e.kind == "war"), key=lambda e: e.x["d0"])
    econ = Economy(H.scenario(worst, 100, 1500, {"war": 1.5})).run()
    d = econ.dataframe()
    assert len(d) == H.MONTHS and np.isfinite(d.to_numpy(dtype=float)).all()
