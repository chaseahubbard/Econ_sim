import json
from dataclasses import replace
import types

import numpy as np
import pytest

from econsim import Economy, make_config
from econsim.model import gini, group_cumsum, EMP

SMALL = dict(n_households=2500, n_firms=30)


def run(ai="none", policy="welfare_state", years=6, seed=0, controllers=(), **kw):
    cfg = make_config(ai, "medium", policy, years=years, seed=seed, **SMALL, **kw)
    return Economy(cfg, controllers=controllers).run()


def test_helpers():
    keys = np.array([0, 0, 1, 1, 1, 3])
    vals = np.array([1.0, 2, 1, 1, 1, 5])
    assert group_cumsum(keys, vals).tolist() == [1, 3, 1, 2, 3, 5]
    assert gini(np.ones(100)) == pytest.approx(0, abs=1e-9)
    assert gini(np.r_[np.zeros(99), 1.0]) == pytest.approx(0.99, abs=1e-9)


@pytest.mark.parametrize("ai,policy", [
    ("none", "welfare_state"), ("agi", "laissez_faire"), ("fast", "sovereign_fund"),
    ("fast", "job_guarantee"), ("agi", "ubi_compute_tax"), ("fast", "retraining"), ("fast", "work_sharing"),
])
def test_stock_flow_consistency(ai, policy):
    """Every payment moves money between accounts: the total never changes; equity units add up."""
    e = run(ai, policy, years=8)
    scale = e.total_money() + abs(e.money0)
    assert abs(e.money_check()) < 1e-8 * scale
    assert e.h_units.sum() + e.gov_units == pytest.approx(e.units_total, rel=1e-9)
    assert np.isfinite(e.f_price[e.f_alive]).all() and (e.f_price[e.f_alive] > 0).all()


def test_deterministic():
    a = run("moderate", years=5, seed=3).dataframe()
    b = run("moderate", years=5, seed=3).dataframe()
    assert a.equals(b)


def test_baseline_is_stable():
    df = run("none", years=10).dataframe()
    late = df[df.year >= 3]
    assert 0.02 < late.unemployment.mean() < 0.14
    assert 0.6 < late.labor_share.mean() < 0.85
    assert late.ai_task_share.max() == 0
    assert late.n_firms.min() > 10
    assert late.price_level.max() / late.price_level.min() < 1.5


def test_agi_automates_and_new_roles_appear():
    df = run("agi", years=14).dataframe()
    assert df.ai_task_share.max() > 0.6
    assert df.labor_share.iloc[-24:].mean() < df.labor_share.iloc[24:36].mean()
    assert df.n_occupations.iloc[-1] > df.n_occupations.iloc[0]


def test_job_guarantee_absorbs_unemployment():
    jg = run("fast", "job_guarantee", years=14).dataframe()
    ws = run("fast", "welfare_state", years=14).dataframe()
    assert jg.unemployment.iloc[-60:].mean() < ws.unemployment.iloc[-60:].mean()
    assert jg.jg_share.max() > 0


def test_mock_llm_agents_run_alongside_algorithmic_agents():
    from econsim.llm_agents import (LLMFirmController, LLMHouseholdController, LLMPolicyController,
                                    MockBackend)
    be = MockBackend(seed=0)
    ctrls = [LLMFirmController(be, n_firms=4), LLMHouseholdController(be, n=10), LLMPolicyController(be)]
    e = run("fast", years=6, controllers=ctrls)
    assert all(len(c.log) > 0 for c in ctrls)
    assert e.f_llm.sum() == 4
    assert abs(e.money_check()) < 1e-8 * (e.total_money() + abs(e.money0))


def test_occupation_options_and_training():
    e = run("moderate", years=1)
    i = int(np.flatnonzero(e.h_status == EMP)[0])
    opts = e.occupation_options(i, k=4)
    assert len(opts) == 4 and sum(o["current"] for o in opts) == 1
    other = next(o for o in opts if not o["current"])
    e.start_training(i, other["occ_id"], other["training_months"])
    assert e.h_train_target[i] == other["occ_id"]


def _fake_client(stop="end_turn", payload=None, exc=None):
    def create(**kw):
        if exc:
            raise exc
        return types.SimpleNamespace(
            stop_reason=stop, content=[types.SimpleNamespace(type="text", text=json.dumps(payload or {}))],
            usage=types.SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=0))
    return types.SimpleNamespace(beta=types.SimpleNamespace(messages=types.SimpleNamespace(create=create)))


def test_anthropic_backend_parsing_and_fallbacks():
    pytest.importorskip("anthropic")
    from econsim.llm_agents import AnthropicBackend, DecisionRequest, FIRM_SCHEMA
    req = DecisionRequest("firm", 0, "sys", {"a": 1}, FIRM_SCHEMA, {"markup": 0.2})
    good = {"markup": 0.3, "ai_adoption_target": 1, "production_bias": 1, "payout_ratio": 0.5, "rationale": "x"}
    be = AnthropicBackend(client=_fake_client(payload=good))
    assert be.decide([req])[0] == good and be.cost_usd > 0
    be = AnthropicBackend(client=_fake_client(stop="refusal"))
    assert be.decide([req])[0]["markup"] == 0.2 and be.fallbacks_used == 1
    be = AnthropicBackend(client=_fake_client(payload=good), max_calls=1)
    out = be.decide([req, req])
    assert out[0] == good and "budget" in out[1]["rationale"]


def _fake_cli(auth=None, result=None, stdout=None):
    """Stand-in for subprocess calls to the `claude` CLI: auth status, then decisions."""
    calls = []

    def runner(cmd, stdin, env, timeout):
        calls.append((cmd, stdin, env))
        if cmd[1:3] == ["auth", "status"]:
            out = json.dumps(auth if auth is not None else
                             {"loggedIn": True, "authMethod": "claude.ai", "subscriptionType": "max"})
        else:
            out = stdout if stdout is not None else json.dumps(
                {"type": "result", "subtype": "success", "is_error": False, "result": "",
                 "structured_output": result, "total_cost_usd": 0.01,
                 "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50},
                 "modelUsage": {"claude-opus-5-5": {}}})
        return types.SimpleNamespace(stdout=out, stderr="", returncode=0)
    runner.calls = calls
    return runner


def test_claude_code_backend(monkeypatch):
    from econsim.llm_agents import ClaudeCodeBackend, DecisionRequest, FIRM_SCHEMA
    monkeypatch.setenv("CLAUDE_CODE_SIMPLE", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    req = DecisionRequest("firm", 0, "sys", {"a": 1}, FIRM_SCHEMA, {"markup": 0.2})
    good = {"markup": 0.3, "ai_adoption_target": 1, "production_bias": 1, "payout_ratio": 0.5, "rationale": "x"}
    run = _fake_cli(result=good)
    be = ClaudeCodeBackend(runner=run, exe="claude")
    assert be.decide([req])[0] == good and be.fallbacks_used == 0 and be.cost_usd > 0
    cmd, stdin, env = run.calls[-1]
    assert "--json-schema" in cmd and cmd[cmd.index("--tools") + 1] == "" and stdin == req.prompt()
    assert "CLAUDE_CODE_SIMPLE" not in env and "ANTHROPIC_API_KEY" not in env
    assert be.models_used == {"claude-opus-5-5"}
    # missing fields, CLI errors and the call budget all fall back to the algorithmic decision
    be = ClaudeCodeBackend(runner=_fake_cli(result={"markup": 0.3}))
    assert be.decide([req])[0]["markup"] == 0.2 and be.fallbacks_used == 1
    be = ClaudeCodeBackend(runner=_fake_cli(stdout="Not logged in"))
    assert "fallback" in be.decide([req])[0]["rationale"]
    be = ClaudeCodeBackend(runner=_fake_cli(result=good), max_calls=1)
    assert "budget" in be.decide([req, req])[1]["rationale"]
    # a CLI on a Console/API login (no subscription) is refused before any decision is sent
    limited = json.dumps({"type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
                          "result": "Claude usage limit reached"})
    with pytest.raises(RuntimeError, match="limit"):
        ClaudeCodeBackend(runner=_fake_cli(stdout=limited)).decide([req])
    with pytest.raises(RuntimeError, match="subscription"):
        ClaudeCodeBackend(runner=_fake_cli(auth={"loggedIn": True, "authMethod": "oauth_token"}))


def test_continuous_levels():
    from dataclasses import astuple
    from econsim.config import AI_PRESETS, INNOVATION_PRESETS, ai_level, job_creation
    for lv, name in [(1, "slow"), (2, "moderate"), (3, "fast"), (4, "agi")]:
        a, p = ai_level(lv), AI_PRESETS[name]
        assert astuple(replace(a, name="")) == astuple(replace(p, name=""))
    mid = ai_level(2.5)
    assert mid.cap_max[0] == pytest.approx((AI_PRESETS["moderate"].cap_max[0] + AI_PRESETS["fast"].cap_max[0]) / 2)
    assert ai_level(0).cap_max == ai_level(0).cap_start and ai_level(0).augmentation_max == 0
    with pytest.raises(ValueError):
        ai_level(4.5)
    assert job_creation(2).new_occ_per_year == 2 * INNOVATION_PRESETS["medium"].new_occ_per_year
    cfg = make_config(2.5, 0.5)
    assert cfg.ai.name == "ai2.5" and cfg.innovation.name == "jobs0.5"


def test_job_creation_level_controls_new_work():
    none = Economy(make_config(3.0, 0.0, years=10, seed=1, **SMALL)).run().dataframe()
    many = Economy(make_config(3.0, 4.0, years=10, seed=1, **SMALL)).run().dataframe()
    assert none.new_occ_created.iloc[-1] == 0 and none.n_sectors.nunique() == 1
    assert many.new_occ_created.iloc[-1] > 10


def test_compute_limit_raises_price_and_slows_automation():
    free = run("fast", years=12)
    cfg = make_config("fast", "medium", years=12, seed=0, **SMALL)
    cfg = replace(cfg, ai=replace(cfg.ai, compute_growth=0.2))
    tight = Economy(cfg).run()
    a, b = free.dataframe(), tight.dataframe()
    assert b.compute_scarcity.max() > 1.5 and a.compute_scarcity.max() == 1.0
    assert b.ai_task_share.iloc[-12:].mean() < a.ai_task_share.iloc[-12:].mean()
    assert abs(tight.money_check()) < 1e-8 * (tight.total_money() + abs(tight.money0))


def test_human_preference_and_retraining_speed_stay_consistent():
    e = run("fast", years=10, human_preference=0.6, retrain_time=0.5)
    assert abs(e.money_check()) < 1e-8 * (e.total_money() + abs(e.money0))
    assert e.occ_train[0] == pytest.approx(0.5 * (3.0 + 18.0 * e.occ_cx[0]))
    df = e.dataframe()
    for k in ("poverty_rate", "firms_using_ai", "labor_productivity", "p10_wage_real", "retrain_starts"):
        assert np.isfinite(df[k]).all()


def test_rule_policymaker_strength():
    from econsim.llm_agents import LLMPolicyController, RulePolicyBackend
    fixed, strong = LLMPolicyController(RulePolicyBackend(0)), LLMPolicyController(RulePolicyBackend(2))
    e0 = run("fast", years=10, controllers=[fixed])
    e2 = run("fast", years=10, controllers=[strong])
    assert all(d["applied"] == fixed.log[0]["applied"] for d in fixed.log)  # strength 0 never moves a lever
    assert e0.pol.compute_tax == 0 and e2.pol.compute_tax > 0 and e2.pol.ubi_from_compute_tax == 1.0
    assert e2.pol.retrain_subsidy > 0


def test_haiku_requests_skip_server_side_fallbacks():
    pytest.importorskip("anthropic")
    from econsim.llm_agents import AnthropicBackend, DecisionRequest, FIRM_SCHEMA
    seen = {}
    good = {"markup": 0.3, "ai_adoption_target": 1, "production_bias": 1, "payout_ratio": 0.5, "rationale": "x"}
    client = _fake_client(payload=good)
    inner = client.beta.messages.create
    client.beta.messages.create = lambda **kw: (seen.update(kw), inner(**kw))[1]
    req = DecisionRequest("firm", 0, "sys", {"a": 1}, FIRM_SCHEMA, {"markup": 0.2})
    AnthropicBackend(model="claude-haiku-5-5", client=client).decide([req])
    assert "fallbacks" not in seen and "betas" not in seen
    AnthropicBackend(model="claude-opus-5-5", client=client).decide([req])
    assert seen["fallbacks"] == "default"


def test_subagent_backend_hands_rounds_over_through_files(tmp_path):
    """Firms and households of a month decide in one round through request/answer files;
    answers are checked by scripts/subagent_io.py, and a missing answer falls back."""
    import os
    import subprocess
    import sys
    import threading
    import time
    from econsim.llm_agents import (LiveMonitor, LLMFirmController, LLMHouseholdController, RoundController,
                                    SubagentBackend)

    be = SubagentBackend(str(tmp_path), round_timeout=60, poll=0.05, n_rounds=2)
    firms = LLMFirmController(be, n_firms=2, interval=3)
    hh = LLMHouseholdController(be, n=2, interval=3)
    econ = Economy(make_config("fast", "medium", n_households=400, n_firms=20, years=0.5),
                   controllers=[RoundController(be, [firms, hh]), LiveMonitor(be)])
    be.econ = econ
    io = os.path.join(os.path.dirname(__file__), "..", "scripts", "subagent_io.py")
    seen = []

    def answer():  # plays the agents: firm1 answers well, hh01 badly then well, the rest skip
        for rnd in range(2):
            q = tmp_path / "queue" / f"r{rnd:03d}"
            while not (q / "index.json").exists():
                time.sleep(0.05)
            slots = json.loads((q / "index.json").read_text())["slots"]
            seen.append(slots)
            run = lambda *a, inp=None: subprocess.run([sys.executable, io, *a, "--run", str(tmp_path)],  # noqa: E731
                                                     input=inp, capture_output=True, text=True).stdout
            assert "HOW TO ANSWER" in run("get", str(rnd), "firm1")
            out = run("put", str(rnd), "firm1", inp=json.dumps(
                {"markup": 0.5, "ai_adoption_target": 0.4, "production_bias": 1.0, "payout_ratio": 0.3,
                 "rationale": "test"}))
            assert out.startswith("ACCEPTED"), out
            bad = {"spending_multiplier": 1.1, "retrain_into": "no such job", "adopt_ai_tools": True,
                   "rationale": "test"}
            assert run("put", str(rnd), "hh01", inp=json.dumps(bad)).startswith("REJECTED")
            assert run("put", str(rnd), "hh01", inp=json.dumps({**bad, "retrain_into": None})).startswith("ACCEPTED")
            for s in slots:
                if s not in ("firm1", "hh01"):
                    run("skip", str(rnd), s)

    th = threading.Thread(target=answer)
    th.start()
    econ.run()
    be.finish()
    th.join(10)
    assert seen == [["firm1", "firm2", "hh01", "hh02"]] * 2
    assert be.calls == 8 and be.fallbacks_used == 4
    assert econ.f_markup[firms.firms[0]] == pytest.approx(0.5)
    assert len(firms.log) == 4 and len(hh.log) == 4
    status = json.loads((tmp_path / "live" / "status.json").read_text())
    assert status["state"] == "done" and status["decisions"] == 8
    feed = json.loads((tmp_path / "live" / "decisions.json").read_text())
    assert sum(not e["fallback"] for e in feed) == 4
    assert len(json.loads((tmp_path / "live" / "series.json").read_text())) == 6
    # the second round's request carries the agent's first decision as memory
    req = json.loads((tmp_path / "queue" / "r001" / "firm1.req.json").read_text())
    assert req["memory"] and req["memory"][0]["decision"]["markup"] == 0.5
