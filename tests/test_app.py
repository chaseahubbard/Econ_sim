"""Scenario files and the local settings server."""
import http.client
import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import app  # noqa: E402
from econsim.scenario import DEFAULT, FIELDS, build_config, options  # noqa: E402


def test_every_preset_and_default_is_inside_its_range():
    o = options()
    for f in FIELDS:
        groups = {"start": o["start"], "policy": o["policy"]}.get(f["section"])
        values = [g["values"][f["field"]] for g in groups.values()] if groups else (
            [a[f["field"]] for a in o["ai"]] if f["section"] == "ai" else
            [o["limits_base" if f["section"] == "limits" else f["section"]][f["field"]]])
        assert all(f["min"] <= v <= f["max"] for v in values), f["field"]
        if f["section"] != "ai":
            assert all(abs((v - f["min"]) / f["step"] - round((v - f["min"]) / f["step"])) < 1e-6 for v in values), f["field"]
    assert build_config({}).model == "extended"


def test_scenario_settings_reach_the_config():
    cfg = build_config({"years": 9, "seed": 4, "start": {"preset": "fragile", "values": {"public_debt": 2.0}},
                        "ai": {"level": 3, "values": {"start_year": 1}}, "jobs": 0, "macro": {"debt_brake": 0},
                        "policy": {"preset": "cash_all", "values": {"ubi": 0.1}, "start_year": None},
                        "behaviour": {"caution": 2}, "sim": {"retrain_time": 2}, "random_shocks": 1,
                        "shocks": [{"kind": "pandemic", "start_year": 2, "size": 0.5, "length": 2}]}, draw=2)
    assert (cfg.years, cfg.seed, cfg.start.public_debt, cfg.start.firm_debt) == (9, 6, 2.0, 0.45)
    assert (cfg.ai.start_year, cfg.innovation.new_occ_per_year, cfg.macro.debt_brake) == (1, 0, 0)
    assert (cfg.policy.ubi, cfg.policy.crisis_transfer, cfg.policy_start_year) == (0.1, 0.06, None)
    assert (cfg.behaviour.caution, cfg.retrain_time, cfg.random_shocks) == (2, 2, 1)
    assert cfg.shocks[0].profile == (2, 8, 30) and cfg.shocks[0].size == 0.5
    assert not build_config({"ai": {"level": None}}).ai.enabled
    assert not cfg.limits.on and not build_config({}).limits.on  # shortages only when asked for
    tight = build_config({"shortages": True, "limits": {"energy_growth": 0.01, "build_months": 24}}).limits
    assert tight.on and (tight.energy_growth, tight.build_months) == (0.01, 24)


@pytest.mark.parametrize("bad", [
    [], {"nope": 1}, {"years": 400}, {"years": "9"}, {"years": float("nan")}, {"households": 10**7}, {"jobs": True},
    {"start": {"preset": "atlantis"}}, {"start": []}, {"start": {"other": 1}}, {"policy": {"values": {"ubi": 9}}},
    {"policy": {"values": {"name": "x"}}}, {"macro": {"nope": 1}}, {"shocks": [{"kind": "x"}]}, {"shocks": [3]},
    {"shortages": 1}, {"limits": {"energy_growth": 9}}, {"limits": {"on": 1}}, {"shocks": [{"kind": "pandemic", "size": 99}]}, {"shocks": [{"kind": "pandemic"}] * 13}, {"ai": {"level": 7}},
])
def test_bad_scenarios_are_rejected(bad):
    with pytest.raises(ValueError):
        build_config(bad)


@pytest.fixture(scope="module")
def server():
    srv = app.make_server(port=0, workers=2)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def call(port, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    h = {"Content-Type": "application/json"} if method == "POST" else {}
    h.update({k.replace("_", "-"): v for k, v in headers.items()})
    c.request(method, path, None if body is None else (body if isinstance(body, str) else json.dumps(body)), h)
    r = c.getresponse()
    data = r.read().decode()
    c.close()
    return r.status, json.loads(data) if r.headers["Content-Type"].startswith("application/json") else data


def wait(port, rid, done, seconds=90):
    end = time.time() + seconds
    while time.time() < end:
        r = call(port, "GET", f"/api/runs/{rid}")[1]
        if done(r):
            return r
        time.sleep(0.2)
    raise AssertionError(f"timed out: {r['status']} {r['error']}")


TINY = {**DEFAULT, "households": 1000, "years": 2, "seeds": 2, "shocks": [{"kind": "energy_crisis", "start_year": 1}]}


def test_page_runs_a_scenario_from_start_to_csv(server):
    assert "<title>Econ_sim" in call(server, "GET", "/")[1]
    o = call(server, "GET", "/api/options")[1]
    assert {m["key"] for m in o["metrics"]} <= set(o["columns"])
    status, run = call(server, "POST", "/api/runs", TINY)
    assert status == 201
    r = wait(server, run["id"], lambda r: r["status"] in ("done", "failed"))
    assert r["status"] == "done", r["error"]
    assert len(r["rows"]) == 24 and len(r["rows"][0]) == len(o["columns"])
    assert [e["kind"] for e in r["events"]] == ["energy_crisis"]
    assert r["spread"]["unemployment"][0] <= r["spread"]["unemployment"][1]
    assert len(call(server, "GET", f"/api/runs/{run['id']}?from=20")[1]["rows"]) == 4
    assert len(call(server, "GET", f"/api/runs/{run['id']}.csv")[1].splitlines()) == 1 + 2 * 24
    # every charted column is one the model really records
    from econsim import Economy
    econ = Economy(build_config({**TINY, "years": 2, "shortages": True, "limits": {"start_year": 0}}))
    for _ in range(13):
        econ.step()
    limited = {m[0] for m in app.SHORTAGE_METRICS}
    assert set(o["columns"]) - limited <= set(econ.records[0]) and set(o["columns"]) <= set(econ.records[-1])


def test_stop_and_delete(server):
    rid = call(server, "POST", "/api/runs", {**TINY, "years": 40, "seeds": 1})[1]["id"]
    wait(server, rid, lambda r: r["ready"] > 0)
    assert call(server, "POST", f"/api/runs/{rid}/cancel", {})[0] == 200
    assert wait(server, rid, lambda r: r["status"] != "running")["status"] == "stopped"
    assert call(server, "POST", f"/api/runs/{rid}/delete", {})[0] == 200
    assert call(server, "GET", f"/api/runs/{rid}")[0] == 404


def test_other_sites_and_bad_requests_are_refused(server):
    assert call(server, "GET", "/api/options", Host="evil.example")[0] == 403
    assert call(server, "POST", "/api/runs", TINY, Origin="http://evil.example")[0] == 403
    assert call(server, "POST", "/api/runs", TINY, Content_Type="text/plain")[0] == 415
    assert call(server, "POST", "/api/runs", "{oops")[0] == 400
    assert call(server, "POST", "/api/runs", "[1]")[0] == 400
    assert call(server, "POST", "/api/runs", {"years": 999})[0] == 400
    assert call(server, "POST", "/api/runs", "x" * 300_000)[0] == 413
    assert call(server, "GET", "/../README.md")[0] == 404
    assert call(server, "GET", "/api/runs/abc")[0] == 404
