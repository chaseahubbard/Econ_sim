"""Round two of the history test: unused events, drift, machine waves. Run: pytest tests/test_round_two.py (~20 s)."""
import hashlib
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from econsim import Economy, history as H, make_config, waves as W  # noqa: E402
from econsim.shocks import MachineWave  # noqa: E402

USED, FRESH = H.load_events(), H.load_fresh()


def test_unused_events_are_unused_and_follow_the_rules():
    assert len(FRESH) == 406 and len({e.id for e in FRESH}) == 406
    assert not {e.id for e in FRESH} & {e.id for e in USED}
    for e in FRESH:
        assert e.x["income"] >= (1.0 if e.kind == "war" else 2.5)
        assert all(v is None for v in e.y.values())  # outcomes are not read unless asked for


def test_sealed_files_and_frozen_settings_are_the_ones_in_the_protocol():
    text = (ROOT / "history" / "PROTOCOL.md").read_text(encoding="utf-8")
    for name in ("outcomes_round2.csv", "waves_outcomes_held.csv", "tuned2.json", "tuned_waves.json"):
        assert hashlib.sha256((ROOT / "history" / name).read_bytes()).hexdigest() in text


def test_drift_comes_from_event_free_years_and_pulls_back_to_normal():
    rule, e = H.drift(), USED[0]
    booming, slumping = (H.Event(e.kind, "", 0, {**e.x, "trend": t}, e.y) for t in (9.0, -2.0))
    assert rule(booming)["gdp1"] < -2 < 0 < rule(slumping)["gdp1"]
    jobless, busy = (H.Event(e.kind, "", 0, {**e.x, "unemp": u}, e.y) for u in (18.0, 3.0))
    assert rule(jobless)["du"] < rule(busy)["du"]
    quiet = {tuple(r.split(",")[:2]) for r in H.QUIET_YEARS.read_text(encoding="utf-8").splitlines()[1:]}
    assert len(quiet) > 2000 and not quiet & {(e.country, str(e.year)) for e in USED + FRESH}


def test_a_kind_counts_as_24_events_at_most():
    w = H.weights(FRESH)
    for k in H.KINDS:
        ev = [e for e in FRESH if e.kind == k]
        assert sum(w[e.id] for e in ev) == pytest.approx(min(24, len(ev)))
    truth = {e.id: {t: (e.y[t] or 0.0) for t in H.TARGETS} for e in USED}
    assert H.mark(USED, truth, w=H.weights(USED)) == pytest.approx(100)


def test_every_unused_event_makes_a_sound_scenario():
    for e in FRESH:
        text = repr(H.scenario(e, 0, 300))
        assert not re.search(rf"\b{e.country}\b|(?<![\d.]){e.year}(?![\d.])", text)
        assert all(math.isfinite(v) for p in H.shock_of(e).paths.values() for v in p)


def test_unseen_unemployment_only_changes_how_the_answer_is_read():
    a = {k: np.full(24, v) for k, v in (("gdp_real", 1.0), ("unemployment", 0.05), ("price_level", 1.0))}
    b = {**a, "unemployment": np.full(24, 0.07)}
    full, half = H.outcome(b, a), H.outcome(b, a, H.counted({"unseen": 0.5}))
    assert full["du"] == pytest.approx(2.0) and half["du"] == pytest.approx(1.0) and full["gdp1"] == half["gdp1"]
    assert H.counted() == 1.0


def test_waves_are_split_by_country_and_big_enough():
    tune = W.load_waves("tune")
    assert len(tune) == 27 and all(w.half == "tune" for w in tune)
    rows = [r.split(",") for r in (W.FOLDER / "waves.csv").read_text(encoding="utf-8").splitlines()[1:]]
    assert len(rows) == 55
    assert not {r[1] for r in rows if r[3] == "tune"} & {r[1] for r in rows if r[3] == "held"}
    assert all(float(r[4]) >= (25 if r[0] == "farm" else 20) for r in rows)
    cfg = W.scenario("farm", tune[0].lead, tune[0].x["unemp"], 0, 300)
    assert tune[0].country not in repr(cfg) and not cfg.ai.enabled


def test_machines_raise_output_per_worker_by_what_was_measured():
    for kind in W.KINDS:
        moved, quiet = (np.mean([W.run(kind, lead, None, s, 1500) for s in (0, 1)], 0) for lead in (40.0, 0.0))
        assert 100 * math.log(moved[3] / quiet[3]) == pytest.approx(40, abs=14)
        out = W.outcome(moved, quiet)
        assert out["dj"] < -5  # fewer hands in that sector ...
        assert abs(out["du"]) < 4  # ... without mass unemployment everywhere


def test_machine_wave_keeps_the_books_and_the_default_model_unchanged():
    cfg = dict(model="extended", years=2, seed=3, n_households=600, policy_start_year=0.0)
    e = Economy(make_config("none", wave=MachineWave("Manufactured goods", 0.4, 2, abroad=3.0), **cfg)).run()
    assert abs(e.money_check()) < 1e-6
    plain, off = (Economy(make_config("none", **kw, **cfg)).run().dataframe() for kw in ({}, {"wave": None}))
    assert plain.equals(off) and not plain.equals(e.dataframe())
    with pytest.raises(ValueError):
        MachineWave(share=1.2)
    with pytest.raises(ValueError):
        Economy(make_config("moderate", wave=MachineWave(), **cfg))


def test_wave_marks_mean_what_they_say():
    tune = W.load_waves("tune")
    truth = {w.id: dict(w.y) for w in tune}
    assert W.mark(tune, truth) == pytest.approx(100)
    r = W.rules(tune)
    assert W.mark(tune, {w.id: r["nothing happens"](w) for w in tune}) == pytest.approx(0)
    lo, hi = W.mark_range(tune, truth, draws=100)
    assert lo == hi == 100
