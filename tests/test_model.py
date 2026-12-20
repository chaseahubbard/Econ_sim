import json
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
