"""LLM-driven agents that live alongside the algorithmic ones.

A *controller* takes over selected decisions for a few agents at given phases of the
monthly step. Everyone else stays algorithmic, so you can drop a handful of LLM firms,
households or a policymaker into a 20,000-household economy and compare how they behave.

Three controllers:

* ``LLMFirmController``       - pricing (markup), AI adoption target, production stance,
                                dividend payout for a few firms.
* ``LLMHouseholdController``  - spending, retraining (choice among offered occupations),
                                AI-tool adoption for a panel of household "personas".
* ``LLMPolicyController``     - an annual policymaker that adjusts tax/transfer levers within
                                bounds toward a stated objective.

Backends (all share ``decide(list[DecisionRequest]) -> list[dict]``):

* ``MockBackend``      - offline heuristic stand-in with persona noise; no network, no cost.
                         Use it to test plumbing and as a "scripted agent" control group.
* ``AnthropicBackend`` - Claude via the official ``anthropic`` SDK, with JSON-schema
                         structured output, concurrent requests, a call budget, token and
                         cost accounting, and safe fallback to the algorithmic decision on
                         errors or refusals.
* ``ClaudeCodeBackend`` - Claude through the Claude Code CLI (``claude -p``) on a Claude
                         subscription login instead of API credits; same prompts and schemas.
* ``SubagentBackend``  - hands each decision to something outside the simulation through
                         files: a Claude Code session whose subagents play the agents reads a
                         request with ``scripts/subagent_io.py get`` and answers with ``put``.
                         Also writes a live status for the agent monitor page.
* ``CallableBackend``  - wrap any ``fn(system, prompt, schema) -> dict`` (other providers,
                         local models).

Every decision is logged (``controller.log``) with the observation and the model's stated
rationale, so runs can be audited afterwards.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np

from .model import EMP, TRAIN, UNEMP, JG


@dataclass
class DecisionRequest:
    role: str  # "firm" | "household" | "policymaker"
    agent_id: int
    system: str
    obs: dict
    schema: dict
    fallback: dict  # what the algorithmic agent would do / safe default

    def prompt(self) -> str:
        return ("Current situation (JSON):\n" + json.dumps(self.obs, indent=1, sort_keys=True) +
                "\n\nReply with your decision as JSON matching the required schema.")


# ======================================================================================
# Backends
# ======================================================================================
class MockBackend:
    """Deterministic heuristic decisions shaped like LLM output (for offline runs/tests)."""

    def __init__(self, seed: int = 0, noise: float = 0.1):
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.calls = 0

    def decide(self, reqs: list[DecisionRequest]) -> list[dict]:
        self.calls += len(reqs)
        return [getattr(self, f"_{r.role}")(r) for r in reqs]

    def _firm(self, r):
        o = r.obs
        mk = o["markup"]
        if o["inventory_months"] < 0.1:
            mk += 0.03
        elif o["inventory_months"] > 0.6:
            mk -= 0.03
        if o["price_vs_sector"] > 1.1:
            mk -= 0.02
        cheaper = sum(1 for t in o["tasks"] if t["ai_cost"] is not None and t["ai_cost"] < t["human_cost"])
        ai = min(1.0, o["ai_readiness"] + 0.15) if cheaper >= max(1, len(o["tasks"]) // 3) else o["ai_readiness"]
        bias = 1.0 + 0.1 * np.tanh(o["demand_trend"] * 5)
        return {"markup": float(mk + self.noise * 0.02 * self.rng.standard_normal()),
                "ai_adoption_target": float(ai), "production_bias": float(bias),
                "payout_ratio": 0.5, "rationale": "heuristic mock"}

    def _household(self, r):
        o = r.obs
        months = o["money_months_of_spending"]
        spend = 1.0 + 0.15 * np.tanh((months - 4) / 4) + self.noise * 0.05 * self.rng.standard_normal()
        cur = next((x for x in o["options"] if x["current"]), o["options"][0])
        best = max(o["options"], key=lambda x: x["monthly_pay_if_employed"] * x["job_chance"])
        retrain = None
        if (o["status"] != "training" and not best["current"] and
                best["monthly_pay_if_employed"] * best["job_chance"] > 1.3 * cur["monthly_pay_if_employed"] * cur["job_chance"]
                and o["money"] > best["training_cost_total"]):
            retrain = best["occupation"]
        adopt = o["ai_tool_gain_per_month"] > o["ai_tool_cost_per_month"]
        return {"spending_multiplier": float(spend), "retrain_into": retrain, "adopt_ai_tools": bool(adopt),
                "rationale": "heuristic mock"}

    def _policymaker(self, r):
        o, lv = r.obs, r.obs["levers"]
        d = dict(lv)
        if o["unemployment"] > 0.10 or o["deprivation"] > 0.02:
            d["ubi"] = lv["ubi"] + 0.03
            d["compute_tax"] = lv["compute_tax"] + 0.05
            d["ubi_from_compute_tax"] = min(1.0, lv["ubi_from_compute_tax"] + 0.25)
        if o["debt_to_gdp"] > o["debt_ceiling"]:
            d["ubi"] = lv["ubi"] - 0.02
            d["income_tax"] = lv["income_tax"] + 0.01
        d["rationale"] = "heuristic mock"
        return d


class RulePolicyBackend:
    """Algorithmic policymaker: the same observation, levers and per-year limits as the LLM
    policymaker, decided by a fixed rule whose ``strength`` scales every response
    (0 = never change the levers, i.e. the fixed welfare-state baseline; 1 = moderate; 2 =
    aggressive). It answers only policymaker requests.

    * Slack labour market (unemployment above 6%): raise UI replacement and retraining
      subsidies in proportion to the gap.
    * AI dividend: move the compute tax toward ``0.5 x strength x AI share of work`` and pay
      all of it out as UBI.
    * Deprivation above 1%: raise the UBI floor.
    * Debt above the ceiling: trim the UBI floor and raise the income tax; well below it
      with a tight labour market, let UI drift back to 0.5.
    """

    def __init__(self, strength: float = 1.0):
        self.strength = float(strength)
        self.calls = 0

    def decide(self, reqs):
        self.calls += len(reqs)
        return [self._policymaker(r) for r in reqs]

    def _policymaker(self, r):
        o, lv, k = r.obs, r.obs["levers"], self.strength
        d = dict(lv)
        if k > 0:
            gap = max(0.0, o["unemployment"] - 0.06)
            d["ui_replacement"] = lv["ui_replacement"] + k * 1.0 * gap
            d["retrain_subsidy"] = lv["retrain_subsidy"] + k * 4.0 * gap
            if o["unemployment"] < 0.05:
                d["ui_replacement"] = lv["ui_replacement"] + 0.5 * (0.5 - lv["ui_replacement"])
            target = min(0.8, 0.5 * k * o["ai_share_of_work"])
            d["compute_tax"] = lv["compute_tax"] + 0.5 * (target - lv["compute_tax"])
            if d["compute_tax"] > 0:
                d["ubi_from_compute_tax"] = 1.0
            if o["deprivation"] > 0.01:
                d["ubi"] = lv["ubi"] + k * 0.02
            if o["debt_to_gdp"] > o["debt_ceiling"]:
                d["ubi"] = d["ubi"] - 0.02
                d["income_tax"] = lv["income_tax"] + 0.01 * k
        d["rationale"] = f"rule (strength {k:g})"
        return d


class CallableBackend:
    """Adapter for any provider: ``fn(system: str, prompt: str, schema: dict) -> dict``."""

    def __init__(self, fn: Callable[[str, str, dict], dict], max_workers: int = 8):
        self.fn, self.max_workers, self.calls = fn, max_workers, 0

    def decide(self, reqs):
        self.calls += len(reqs)

        def one(r):
            try:
                return self.fn(r.system, r.prompt(), r.schema)
            except Exception as e:  # noqa: BLE001 - any provider error falls back
                return {**r.fallback, "rationale": f"fallback: {type(e).__name__}"}
        with ThreadPoolExecutor(self.max_workers) as ex:
            return list(ex.map(one, reqs))


class AnthropicBackend:
    """Claude decisions with structured JSON output.

    * One request per agent, sent concurrently (``max_workers``); the SDK retries transient
      errors itself.
    * ``output_config.format`` constrains the reply to the decision schema.
    * Server-side refusal fallbacks are enabled (``fallbacks="default"``); if a request is
      still refused or errors, the agent falls back to its algorithmic decision.
    * ``max_calls`` caps spend; beyond it every decision falls back.
    * The per-role system prompt is stable, with prompt caching requested (it only takes
      effect once a prompt exceeds the model's minimum cacheable length).

    Credentials come from the environment (``ant auth login`` or ``ANTHROPIC_API_KEY``).
    The Message Batches API (50% cheaper) is not used: it is asynchronous (minutes to hours)
    and decisions are needed inside the simulation step.
    """

    PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
    # models that accept server-side refusal fallbacks (Haiku has none)
    FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", max_workers: int = 8,
                 max_calls: int = 2000, max_tokens: int = 4000, client=None):
        import anthropic
        self.anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.model, self.effort, self.max_workers = model, effort, max_workers
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self.calls = self.fallbacks_used = 0
        self.input_tokens = self.output_tokens = self.cache_read_tokens = 0
        self.errors: list[str] = []

    @property
    def cost_usd(self) -> float:
        pin, pout = self.PRICES.get(self.model, (4.0, 20.0))
        return (self.input_tokens * pin + self.cache_read_tokens * pin * 0.1 + self.output_tokens * pout) / 1e6

    def _one(self, r: DecisionRequest) -> dict:
        a = self.anthropic
        try:
            fb = ({"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
                  if self.model in self.FALLBACK_MODELS else {})
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                **fb,
                system=r.system,
                cache_control={"type": "ephemeral"},
                output_config={"effort": self.effort,
                               "format": {"type": "json_schema", "schema": r.schema}},
                messages=[{"role": "user", "content": r.prompt()}],
            )
        except a.APIConnectionError as e:
            return self._fallback(r, f"connection: {e}")
        except a.RateLimitError as e:
            return self._fallback(r, f"rate limited: {e}")
        except a.APIStatusError as e:
            return self._fallback(r, f"HTTP {e.status_code}: {e.message}")
        u = resp.usage
        self.input_tokens += getattr(u, "input_tokens", 0) or 0
        self.output_tokens += getattr(u, "output_tokens", 0) or 0
        self.cache_read_tokens += getattr(u, "cache_read_input_tokens", 0) or 0
        if resp.stop_reason == "refusal":
            return self._fallback(r, "refusal")
        if resp.stop_reason == "max_tokens":
            return self._fallback(r, "max_tokens")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return self._fallback(r, "invalid JSON")

    def _fallback(self, r, why):
        self.fallbacks_used += 1
        if len(self.errors) < 50:
            self.errors.append(why)
        return {**r.fallback, "rationale": f"fallback ({why})"}

    def decide(self, reqs):
        out = [None] * len(reqs)
        live = []
        for i, r in enumerate(reqs):
            if self.calls >= self.max_calls:
                out[i] = self._fallback(r, "call budget exhausted")
            else:
                self.calls += 1
                live.append(i)
        with ThreadPoolExecutor(self.max_workers) as ex:
            for i, res in zip(live, ex.map(self._one, [reqs[i] for i in live])):
                out[i] = res
        return out


def _run_cli(cmd, stdin, env, timeout):
    return subprocess.run(cmd, input=stdin, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, timeout=timeout)


class ClaudeCodeBackend:
    """Claude decisions through the Claude Code CLI in headless mode (``claude -p``).

    The CLI uses its own sign-in, so with a Claude subscription login (``claude auth login``)
    the calls count against the plan's usage limits instead of API credits. Each decision is
    one CLI process with the same system prompt, observation and JSON schema as
    ``AnthropicBackend``, ``max_workers`` at a time; Claude Code's default system prompt,
    tools, MCP servers and slash commands are switched off.

    With ``require_subscription`` (the default) the backend checks ``claude auth status``
    first and refuses to run unless the CLI is signed in with a Claude subscription: a CLI
    with no login of its own can fall back to an ``ant auth login`` Console profile or an API
    key, which bill API credits. Variables inherited from an enclosing Claude Code session
    (``CLAUDE*``, except ``CLAUDE_CONFIG_DIR``) and API keys are removed from the CLI's
    environment.

    ``cost_usd`` is the CLI's API-equivalent price for the tokens used; on a subscription
    it is not billed.
    """

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", max_workers: int = 8,
                 max_calls: int = 2000, timeout: float = 600, exe: str | None = None,
                 require_subscription: bool = True, runner=None):
        self.exe = exe or shutil.which("claude") or "claude"
        self.model, self.effort, self.max_workers = model, effort, max_workers
        self.max_calls, self.timeout = max_calls, timeout
        self.runner = runner or _run_cli
        self.env = {k: v for k, v in os.environ.items()
                    if not (k.startswith("CLAUDE") and k != "CLAUDE_CONFIG_DIR")
                    and k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        self.calls = self.fallbacks_used = 0
        self.input_tokens = self.output_tokens = self.cache_read_tokens = self.cache_write_tokens = 0
        self.cost_usd = 0.0
        self.limit_hit: str | None = None
        self.models_used: set[str] = set()
        self.errors: list[str] = []
        self._lock = threading.Lock()
        self.auth = self.check_auth(require_subscription)

    def check_auth(self, require_subscription: bool = True) -> dict:
        p = self.runner([self.exe, "auth", "status", "--json"], None, self.env, 60)
        try:
            st = json.loads(p.stdout)
        except (json.JSONDecodeError, TypeError):
            raise RuntimeError(f"`claude auth status` failed: {(p.stderr or p.stdout or '')[:300]}") from None
        # keep only what says how calls are billed (org names can contain an email address)
        st = {k: st.get(k) for k in ("loggedIn", "authMethod", "apiProvider", "subscriptionType")}
        if require_subscription and not (st.get("loggedIn") and st.get("subscriptionType")):
            raise RuntimeError(
                "The Claude Code CLI is not signed in with a Claude subscription "
                f"(auth status: {st}); calls would bill API credits or fail. Run "
                "`claude auth login --claudeai` first, or pass require_subscription=False.")
        return st

    def _cmd(self, r: DecisionRequest) -> list[str]:
        return [self.exe, "-p", "--output-format", "json", "--model", self.model, "--effort", self.effort,
                "--system-prompt", r.system, "--json-schema", json.dumps(r.schema),
                "--tools", "", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"]

    def _one(self, r: DecisionRequest) -> dict:
        try:
            p = self.runner(self._cmd(r), r.prompt(), self.env, self.timeout)
        except subprocess.TimeoutExpired:
            return self._fallback(r, "CLI timeout")
        except OSError as e:
            return self._fallback(r, f"CLI not runnable: {e}")
        try:
            out = json.loads(p.stdout)
        except (json.JSONDecodeError, TypeError):
            return self._fallback(r, f"CLI exit {p.returncode}: {(p.stderr or p.stdout or '')[:200]}")
        u = out.get("usage") or {}
        with self._lock:
            self.input_tokens += (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0)
            self.cache_write_tokens += u.get("cache_creation_input_tokens") or 0
            self.cache_read_tokens += u.get("cache_read_input_tokens") or 0
            self.output_tokens += u.get("output_tokens") or 0
            self.cost_usd += float(out.get("total_cost_usd") or 0)
            self.models_used.update((out.get("modelUsage") or {}).keys())
        if out.get("is_error") or out.get("subtype") != "success":
            msg = str(out.get("result"))
            if out.get("api_error_status") == 429 or "usage limit" in msg.lower() or "rate limit" in msg.lower():
                self.limit_hit = msg[:200]
            return self._fallback(r, f"CLI {out.get('subtype')}: {msg[:200]}")
        if out.get("stop_reason") == "refusal":
            return self._fallback(r, "refusal")
        d = out.get("structured_output")
        if d is None:
            try:
                d = json.loads(out.get("result") or "")
            except json.JSONDecodeError:
                return self._fallback(r, "no structured output")
        if not isinstance(d, dict) or any(k not in d for k in r.schema.get("required", [])):
            return self._fallback(r, "output missing required fields")
        return d

    def _fallback(self, r, why):
        with self._lock:
            self.fallbacks_used += 1
            if len(self.errors) < 50:
                self.errors.append(why)
        return {**r.fallback, "rationale": f"fallback ({why})"}

    def decide(self, reqs):
        out = [None] * len(reqs)
        live = []
        for i, r in enumerate(reqs):
            if self.calls >= self.max_calls:
                out[i] = self._fallback(r, "call budget exhausted")
            else:
                self.calls += 1
                live.append(i)
        with ThreadPoolExecutor(self.max_workers) as ex:
            for i, res in zip(live, ex.map(self._one, [reqs[i] for i in live])):
                out[i] = res
        if self.limit_hit:  # stop rather than finish the run on algorithmic fallbacks
            raise RuntimeError(f"Claude usage or rate limit reached after {self.calls} calls; run stopped: "
                               f"{self.limit_hit}")
        return out


def _atomic_json(path: str, obj) -> None:
    """Write JSON so readers never see a half-written file (retries while Windows has it open)."""
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, default=float)
    for _ in range(100):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


def _read_json(path: str):
    for _ in range(20):
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except (PermissionError, json.JSONDecodeError):
            time.sleep(0.05)
    return None


LIVE_SERIES = ("unemployment", "inflation", "gdp_real", "median_cons_real", "p10_cons_real", "gini_income",
               "ai_task_share", "poverty_rate", "gov_debt_gdp", "compute_scarcity", "labor_share",
               "mean_unemp_months", "deprivation")


class SubagentBackend:
    """Decisions made outside the simulation, handed over through files.

    Each call to ``decide`` is one *round*. For every agent in it the backend writes
    ``<run_dir>/queue/rNNN/<slot>.req.json`` (role, rules, situation, the agent's last few
    decisions as memory, answer schema) and waits. Slots are stable names for the agents of a
    round: ``firm1``.., ``hh01``.., ``policy``. Whatever plays the agents (here: subagents of a
    Claude Code session, one per slot and round) reads its request with
    ``scripts/subagent_io.py get`` and answers with ``scripts/subagent_io.py put``, which checks
    the answer. A slot falls back to the algorithmic decision when its answer is invalid, when
    ``<slot>.skip`` or ``queue/STOP`` appears, or after ``round_timeout`` seconds.

    For the agent monitor page (``monitor/index.html``) it keeps ``<run_dir>/live/status.json``
    (round, every slot's state), ``live/series.json`` (monthly indicators so far) and
    ``live/decisions.json`` (every decision with its rationale) up to date.
    """

    def __init__(self, run_dir: str, round_timeout: float = 1500.0, poll: float = 0.5, memory: int = 3,
                 n_rounds: int | None = None, label: str = "", agent_model: str = ""):
        self.run_dir = run_dir
        self.qdir, self.live = os.path.join(run_dir, "queue"), os.path.join(run_dir, "live")
        os.makedirs(self.qdir, exist_ok=True)
        os.makedirs(self.live, exist_ok=True)
        self.round_timeout, self.poll, self.memory = round_timeout, poll, memory
        self.n_rounds, self.label, self.agent_model = n_rounds, label, agent_model
        self.round = 0
        self.calls = self.fallbacks_used = 0
        self.input_tokens = self.output_tokens = self.cache_read_tokens = 0
        self.cost_usd = 0.0
        self.errors: list[str] = []
        self.history: dict[str, list[dict]] = {}
        self.feed: list[dict] = []
        self.slots_state: dict[str, dict] = {}
        self.state, self.cur = "starting", {}
        self.econ = None  # set by the run script so the live files can show the simulation clock
        self.started = time.time()

    # ------------------------------------------------------------------ naming
    @staticmethod
    def slot_names(reqs) -> list[str]:
        seen: dict[str, int] = {}
        out = []
        for r in reqs:
            seen[r.role] = seen.get(r.role, 0) + 1
            k = seen[r.role]
            out.append("policy" if r.role == "policymaker" else f"hh{k:02d}" if r.role == "household"
                       else f"{r.role}{k}")
        return out

    @staticmethod
    def agent_label(r) -> str:
        if r.role == "firm":
            return f"{str(r.obs.get('sector', '?')).capitalize()} firm #{r.agent_id}"
        if r.role == "household":
            return f"Household #{r.agent_id}"
        return "Finance minister"

    @staticmethod
    def agent_detail(r) -> str:
        o = r.obs
        try:
            if r.role == "firm":
                return (f"{o['employees']} staff, AI does {o['ai_share_of_work']:.0%} of work, "
                        f"cash {o['cash_months_of_costs']:.1f} months of costs")
            if r.role == "household":
                return f"{o['persona']}; {o['status']}, {o['occupation']}"
            return f"unemployment {o['unemployment']:.1%}, debt {o['debt_to_gdp']:.0%} of GDP"
        except (KeyError, TypeError, ValueError):
            return ""

    # ------------------------------------------------------------------ live files
    def tick(self, econ=None):
        econ = econ or self.econ
        if econ is not None and econ.records:
            rows = [{"t": i, **{k: _num(r.get(k, 0), 5) for k in LIVE_SERIES}} for i, r in enumerate(econ.records)]
            _atomic_json(os.path.join(self.live, "series.json"), rows)
        self._write_status()

    def _write_status(self):
        e = self.econ
        _atomic_json(os.path.join(self.live, "status.json"), {
            "label": self.label, "agent_model": self.agent_model, "state": self.state,
            "t": None if e is None else int(e.t), "months": None if e is None else int(e.cfg.months),
            "ai_start": None if e is None else int(e.ai_start),
            "policy_start": None if e is None else int(e.policy_start),
            "round": self.cur.get("round"), "round_t": self.cur.get("t"), "rounds_done": self.round - (
                1 if self.state == "waiting" else 0), "n_rounds": self.n_rounds,
            "slots": list(self.slots_state.values()), "decisions": len(self.feed),
            "fallbacks": self.fallbacks_used, "started": self.started, "updated": time.time()})

    def finish(self):
        self.state = "done"
        self.tick()

    # ------------------------------------------------------------------ decisions
    def _fallback(self, r, why):
        self.fallbacks_used += 1
        if len(self.errors) < 50:
            self.errors.append(why)
        return {**r.fallback, "rationale": f"fallback ({why})"}

    def decide(self, reqs):
        n = self.round
        self.round += 1
        rdir = os.path.join(self.qdir, f"r{n:03d}")
        os.makedirs(rdir, exist_ok=True)
        slots = self.slot_names(reqs)
        t = None if self.econ is None else int(self.econ.t)
        year = None if t is None else round(t / 12, 2)
        for s, r in zip(slots, reqs):
            key = f"{r.role}:{r.agent_id}"
            _atomic_json(os.path.join(rdir, f"{s}.req.json"), {
                "round": n, "t": t, "year": year, "slot": s, "role": r.role, "agent_id": int(r.agent_id),
                "label": self.agent_label(r), "system": r.system, "situation": r.obs,
                "memory": self.history.get(key, [])[-self.memory:], "schema": r.schema})
        _atomic_json(os.path.join(rdir, "index.json"), {"round": n, "t": t, "slots": slots, "open": True})
        self.calls += len(reqs)
        posted = time.time()
        self.slots_state = {s: {"slot": s, "role": r.role, "label": self.agent_label(r),
                                "detail": self.agent_detail(r), "status": "posted", "posted": posted}
                            for s, r in zip(slots, reqs)}
        self.state, self.cur = "waiting", {"round": n, "t": t}
        self.tick()

        out: list[dict | None] = [None] * len(reqs)
        secs: list[float | None] = [None] * len(reqs)
        pending = set(range(len(reqs)))
        deadline = posted + self.round_timeout
        while pending:
            stop = os.path.exists(os.path.join(self.qdir, "STOP"))
            changed = False
            for i in sorted(pending):
                s, r = slots[i], reqs[i]
                base, st = os.path.join(rdir, s), self.slots_state[s]
                if os.path.exists(base + ".resp.json"):
                    d = _read_json(base + ".resp.json")
                    if isinstance(d, dict) and all(k in d for k in r.schema.get("required", [])):
                        out[i] = d
                        st.update(status="decided", decision={k: v for k, v in d.items() if k != "rationale"},
                                  rationale=str(d.get("rationale", "")))
                    else:
                        out[i] = self._fallback(r, "invalid answer")
                        st.update(status="fallback", rationale=out[i]["rationale"])
                    secs[i] = round(time.time() - posted, 1)
                elif os.path.exists(base + ".skip") or stop or time.time() > deadline:
                    why = "skipped" if os.path.exists(base + ".skip") else "stopped" if stop else "timeout"
                    out[i] = self._fallback(r, why)
                    st.update(status="fallback", rationale=out[i]["rationale"])
                elif st["status"] == "posted" and os.path.exists(base + ".picked"):
                    st.update(status="thinking", picked=time.time())
                    changed = True
                    continue
                else:
                    continue
                pending.discard(i)
                changed = True
            if changed:
                self._write_status()
            if pending:
                time.sleep(self.poll)
        _atomic_json(os.path.join(rdir, "index.json"), {"round": n, "t": t, "slots": slots, "open": False})

        for i, (s, r, d) in enumerate(zip(slots, reqs, out)):
            rat = str(d.get("rationale", ""))
            dec = {k: v for k, v in d.items() if k != "rationale"}
            self.feed.append({"round": n, "t": t, "year": year, "slot": s, "role": r.role,
                              "agent_id": int(r.agent_id), "label": self.agent_label(r),
                              "detail": self.agent_detail(r), "decision": dec, "rationale": rat,
                              "fallback": rat.startswith("fallback ("), "secs": secs[i]})
            self.history.setdefault(f"{r.role}:{r.agent_id}", []).append(
                {"year": year, "decision": dec, "rationale": rat[:240]})
        _atomic_json(os.path.join(self.live, "decisions.json"), self.feed)
        self.state = "simulating"
        self._write_status()
        return out


def make_backend(kind: str = "mock", **kw):
    if kind == "mock":
        return MockBackend(**kw)
    if kind in ("anthropic", "claude"):
        return AnthropicBackend(**kw)
    if kind in ("claude-code", "claude_code"):
        return ClaudeCodeBackend(**kw)
    if kind == "rule":
        return RulePolicyBackend(**kw)
    if kind == "subagent":
        return SubagentBackend(**kw)
    raise ValueError(f"unknown backend {kind!r}")


# ======================================================================================
# Controllers
# ======================================================================================
def _num(x, nd=3):
    return None if x is None or not math.isfinite(x) else round(float(x), nd)


def _macro(econ) -> dict:
    r = econ.records[-1] if econ.records else {}
    return {"year": round(econ.t / 12, 2), "unemployment": _num(r.get("unemployment", 0)),
            "inflation_annual": _num(r.get("inflation", 0)), "ai_capability_index": _num(econ.prog),
            "ai_share_of_all_task_work": _num(r.get("ai_task_share", 0))}


class Controller:
    phase = "month_start"

    def __init__(self, backend, interval: int = 3, start_month: int = 0):
        self.backend, self.interval, self.start_month = backend, interval, start_month
        self.log: list[dict] = []

    def fires(self, econ, phase) -> bool:
        return phase == self.phase and econ.t >= self.start_month and (econ.t - self.start_month) % self.interval == 0

    def on_phase(self, econ, phase):
        if not self.fires(econ, phase):
            return
        reqs = self.requests(econ)
        if reqs:
            self.record(econ, reqs, self.backend.decide(reqs))

    def record(self, econ, reqs, decisions):
        """Apply each decision and log it with the observation it answered."""
        for r, d in zip(reqs, decisions):
            applied = self.apply(econ, r, d or r.fallback)
            self.log.append({"t": econ.t, "role": r.role, "agent": r.agent_id, "decision": d, "applied": applied,
                             "obs": r.obs})

    def requests(self, econ) -> list[DecisionRequest]:
        raise NotImplementedError

    def apply(self, econ, req, d) -> dict:
        raise NotImplementedError


class RoundController:
    """Sends the requests of several controllers that fire in the same phase to the backend as
    one batch, so all agents of a round decide together (one round of subagents instead of one
    per controller). The child controllers keep their own logs."""

    def __init__(self, backend, controllers):
        self.backend, self.controllers = backend, list(controllers)

    def on_phase(self, econ, phase):
        batch = [(c, c.requests(econ)) for c in self.controllers if c.fires(econ, phase)]
        reqs = [r for _, rs in batch for r in rs]
        if not reqs:
            return
        ds, i = self.backend.decide(reqs), 0
        for c, rs in batch:
            c.record(econ, rs, ds[i:i + len(rs)])
            i += len(rs)

    @property
    def log(self):
        return [e for c in self.controllers for e in c.log]


class LiveMonitor:
    """Refreshes a backend's live files once a simulated month (``backend.tick``)."""

    def __init__(self, backend):
        self.backend, self.log = backend, []

    def on_phase(self, econ, phase):
        if phase == "month_start":
            self.backend.tick(econ)


# ---------------------------------- firms ---------------------------------------------
FIRM_SYSTEM = """You are the chief executive of a firm in a simulated market economy in which AI \
systems are becoming able to do more and more of the tasks your workers do. Each quarter you \
receive your firm's figures and set four levers:
- markup: price over marginal cost (0.02-1.0). Higher margins earn more per unit but lose \
customers to cheaper rivals; selling out signals room to raise it, unsold stock the opposite.
- ai_adoption_target: how far the organisation should be ready to hand tasks to AI (0-1). \
AI is only used for a task where it is cheaper than people; readiness takes time to build.
- production_bias: scale production relative to the demand forecast (0.7-1.3).
- payout_ratio: share of surplus cash paid out to owners each month (0-1).
Aim for long-run profit and survival (firms that run out of cash close). Keep the rationale \
to one or two sentences."""

FIRM_SCHEMA = {
    "type": "object",
    "properties": {
        "markup": {"type": "number"},
        "ai_adoption_target": {"type": "number"},
        "production_bias": {"type": "number"},
        "payout_ratio": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["markup", "ai_adoption_target", "production_bias", "payout_ratio", "rationale"],
    "additionalProperties": False,
}


class LLMFirmController(Controller):
    """Hands pricing, AI adoption, production stance and payout of ``n_firms`` firms to a backend."""

    def __init__(self, backend, n_firms: int = 6, interval: int = 3, start_month: int = 0, seed: int = 0):
        super().__init__(backend, interval, start_month)
        self.n_firms = n_firms
        self.rng = np.random.default_rng(seed)
        self.firms: list[int] = []

    def _pick(self, econ):
        self.firms = [f for f in self.firms if econ.f_alive[f]]
        econ.f_llm[:] = False
        while len(self.firms) < self.n_firms:
            cand = np.flatnonzero(econ.f_alive & ~np.isin(np.arange(econ.F), self.firms))
            if len(cand) == 0:
                break
            used = {econ.f_sector[f] for f in self.firms}
            fresh = [f for f in cand if econ.f_sector[f] not in used] or list(cand)
            w = econ.f_exp_d[fresh] + 1e-9
            self.firms.append(int(self.rng.choice(fresh, p=w / w.sum())))
        econ.f_llm[self.firms] = True

    def requests(self, econ):
        self._pick(econ)
        h, a = econ._h_cost, econ._a_cost
        reqs = []
        for f in self.firms:
            s = econ.f_sector[f]
            m = econ.f_alive & (econ.f_sector == s)
            sec_price = float(np.average(econ.f_price[m], weights=econ.f_exp_d[m] + 1e-9))
            alpha = econ.alpha[s]
            top = np.argsort(-alpha)[:6]
            heads = int(((econ.h_firm == f) & (econ.h_status == EMP)).sum())
            HA = econ.f_H[f].sum() + econ.f_A[f].sum()
            obs = {
                "sector": econ.sec_names[s], "macro": _macro(econ),
                "markup": _num(econ.f_markup[f]), "price_vs_sector": _num(econ.f_price[f] / max(sec_price, 1e-9)),
                "market_share": _num(econ.f_exp_d[f] / max(econ.f_exp_d[m].sum(), 1e-9)),
                "demand_trend": _num(econ.f_demand[f] / max(econ.f_exp_d[f], 1e-9) - 1),
                "inventory_months": _num(econ.f_inv[f] / max(econ.f_exp_d[f], 1e-9)),
                "cash_months_of_costs": _num(econ.f_money[f] / max(econ.f_cost_ema[f], 1e-9)),
                "profit_margin": _num(econ.f_profit_ema[f] / max(econ.f_rev_ema[f], 1e-9)),
                "employees": heads, "ai_share_of_work": _num(econ.f_A[f].sum() / max(HA, 1e-9)),
                "ai_readiness": _num(econ.f_ready[f]), "payout_ratio": _num(econ.f_payout[f]),
                "compute_price_multiple": _num(econ.compute_mult),
                "buyers_shift_away_from_ai_made_goods": _num(econ.cfg.human_preference),
                "tasks": [{"task": econ.occ_names[j], "weight": _num(alpha[j]), "human_cost": _num(h[j]),
                           "ai_cost": _num(a[j]) if np.isfinite(a[j]) else None} for j in top],
            }
            fb = {"markup": float(econ.f_markup[f]), "ai_adoption_target": float(econ.f_ready[f]),
                  "production_bias": 1.0, "payout_ratio": float(econ.cfg.payout)}
            reqs.append(DecisionRequest("firm", f, FIRM_SYSTEM, obs, FIRM_SCHEMA, fb))
        return reqs

    def apply(self, econ, req, d):
        f = req.agent_id
        mk = float(np.clip(d.get("markup", econ.f_markup[f]), 0.02, 1.0))
        econ.f_markup[f] = mk
        econ.f_price[f] = (1 + mk) * econ.f_mc[f]
        if econ.cfg.ai.enabled and econ.t >= econ.ai_start:
            econ.f_ready_target[f] = float(np.clip(d.get("ai_adoption_target", econ.f_ready[f]), 0, 1))
        econ.f_prod_bias[f] = float(np.clip(d.get("production_bias", 1.0), 0.7, 1.3))
        econ.f_payout[f] = float(np.clip(d.get("payout_ratio", econ.cfg.payout), 0, 1))
        return {"markup": mk, "ai_target": float(np.nan_to_num(econ.f_ready_target[f])),
                "production_bias": float(econ.f_prod_bias[f]), "payout": float(econ.f_payout[f])}


# ---------------------------------- households ----------------------------------------
HOUSEHOLD_SYSTEM = """You are the head of a household in a simulated economy in which AI is \
changing which jobs exist and what they pay. Every few months you review your situation and decide:
- spending_multiplier: how much to spend relative to your usual habit (0.5-1.5).
- retrain_into: the exact name of one offered occupation to train for, or null to stay. \
Training means months without wages and a cost; weigh pay, job chance and how much of the \
work AI can already do (ai_can_do_share near 1 means the job is likely to be automated).
- adopt_ai_tools: whether to pay the monthly fee for AI tools that make you more productive.
Act in your household's long-run interest given your persona. One or two sentence rationale."""

HOUSEHOLD_SCHEMA = {
    "type": "object",
    "properties": {
        "spending_multiplier": {"type": "number"},
        "retrain_into": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "adopt_ai_tools": {"type": "boolean"},
        "rationale": {"type": "string"},
    },
    "required": ["spending_multiplier", "retrain_into", "adopt_ai_tools", "rationale"],
    "additionalProperties": False,
}

PERSONAS = [
    "cautious saver who fears losing income",
    "ambitious and willing to take risks to move up",
    "values stability and dislikes change",
    "tech enthusiast eager to use new tools",
    "supports a family and prioritises steady income",
    "near retirement, short planning horizon",
]

STATUS = {UNEMP: "unemployed", EMP: "employed", TRAIN: "training", JG: "public job-guarantee work",
          4: "not looking for work"}


class LLMHouseholdController(Controller):
    """A panel of ``n`` households (stratified by wealth) whose choices come from a backend."""

    def __init__(self, backend, n: int = 24, interval: int = 3, start_month: int = 0, seed: int = 0):
        super().__init__(backend, interval, start_month)
        self.n, self.seed = n, seed
        self.panel: list[int] = []
        self.persona: dict[int, str] = {}

    def _init_panel(self, econ):
        rng = np.random.default_rng(self.seed)
        w = econ.h_money + econ.h_units * econ.unit_price
        order = np.argsort(w)
        strata = np.array_split(order, self.n)
        self.panel = [int(rng.choice(s)) for s in strata]
        self.persona = {i: PERSONAS[k % len(PERSONAS)] for k, i in enumerate(self.panel)}

    def requests(self, econ):
        if not self.panel:
            self._init_panel(econ)
        reqs = []
        fee = econ.cfg.ai.adoption_cost * econ.W0 * econ.P
        for i in self.panel:
            opts = econ.occupation_options(i, k=4)
            occ = econ.h_occ[i]
            match = float((econ.h_abil[i] * econ.occ_req[occ]).sum())
            gain = float(econ.occ_wage[occ] * econ.h_prod_noaug[i] *
                         ((1 + econ.gamma * econ.occ_comp[occ] * match ** econ.cfg.ai.augmentation_skill_bias) ** 0.5 - 1))
            spend = float(max(getattr(econ, "h_cons_nom", np.ones(econ.N))[i], 1e-6))
            obs = {"persona": self.persona[i], "macro": _macro(econ), "status": STATUS[int(econ.h_status[i])],
                   "occupation": econ.occ_names[occ], "monthly_wage": _num(econ.h_wage[i]),
                   "monthly_income_after_tax": _num(econ.h_inc_last[i] if hasattr(econ, "h_inc_last") else 0),
                   "money": _num(econ.h_money[i]), "money_months_of_spending": _num(econ.h_money[i] / spend),
                   "months_unemployed": int(econ.h_unemp_dur[i]),
                   "uses_ai_tools": bool(econ.h_adopt[i] > 0.5),
                   "ai_tool_gain_per_month": _num(0.0 if econ.h_adopt[i] > 0.5 else gain),
                   "ai_tool_cost_per_month": _num(fee), "options": opts}
            fb = {"spending_multiplier": 1.0, "retrain_into": None, "adopt_ai_tools": bool(econ.h_adopt[i] > 0.5)}
            reqs.append(DecisionRequest("household", i, HOUSEHOLD_SYSTEM, obs, HOUSEHOLD_SCHEMA, fb))
        return reqs

    def apply(self, econ, req, d):
        i = req.agent_id
        econ.h_spend_adj[i] = float(np.clip(d.get("spending_multiplier", 1.0), 0.5, 1.5))
        out = {"spend": float(econ.h_spend_adj[i]), "retrain": None, "adopt": False}
        tgt = d.get("retrain_into")
        if tgt and econ.h_status[i] != TRAIN:
            opt = next((o for o in req.obs["options"] if o["occupation"] == tgt and not o["current"]), None)
            if opt is not None:
                econ.start_training(i, opt["occ_id"], opt["training_months"])
                out["retrain"] = tgt
        if d.get("adopt_ai_tools") and econ.cfg.ai.enabled and econ.t >= econ.ai_start and econ.h_adopt[i] < 1:
            econ.h_adopting[i] = True
            out["adopt"] = True
        return out


# ---------------------------------- policymaker ---------------------------------------
POLICY_SYSTEM = """You are the finance minister of a simulated economy going through rapid AI \
adoption. Once a year you see the main statistics and the current policy levers, and set the \
levers for next year. Objective: {objective}
Rules: tax rates are fractions (0.25 = 25%); ubi is a monthly payment per household as a \
fraction of the original average wage; ubi_from_compute_tax is the share of AI/compute-tax \
revenue paid out as extra UBI. Change each rate by at most 0.05 per year. Explain briefly."""

POLICY_LEVERS = {  # name: (min, max, max change per year)
    "income_tax": (0.0, 0.6, 0.05), "corporate_tax": (0.0, 0.6, 0.05), "compute_tax": (0.0, 0.8, 0.05),
    "ubi": (0.0, 0.8, 0.05), "ubi_from_compute_tax": (0.0, 1.0, 0.25), "ui_replacement": (0.0, 0.9, 0.1),
    "retrain_subsidy": (0.0, 1.0, 0.25),
}

POLICY_SCHEMA = {
    "type": "object",
    "properties": {**{k: {"type": "number"} for k in POLICY_LEVERS}, "rationale": {"type": "string"}},
    "required": [*POLICY_LEVERS, "rationale"],
    "additionalProperties": False,
}


class LLMPolicyController(Controller):
    phase = "year_end"

    def __init__(self, backend, objective: str = ("maximise the wellbeing of the typical household and keep "
                                                  "everyone above subsistence, while keeping public debt below "
                                                  "100% of annual GDP"), debt_ceiling: float = 1.0,
                 start_month: int | None = None):
        super().__init__(backend, interval=12, start_month=0)
        self.objective, self.debt_ceiling = objective, debt_ceiling
        self._start = start_month

    def fires(self, econ, phase) -> bool:
        return phase == self.phase and econ.t >= (econ.policy_start if self._start is None else self._start)

    def requests(self, econ):
        recs = econ.records[-12:]
        avg = lambda k: _num(float(np.mean([r[k] for r in recs])))  # noqa: E731
        obs = {"year": round(econ.t / 12, 1), "unemployment": avg("unemployment"), "inflation": avg("inflation"),
               "labor_share": avg("labor_share"), "ai_share_of_work": avg("ai_task_share"),
               "median_real_consumption": avg("median_cons_real"), "p10_real_consumption": avg("p10_cons_real"),
               "deprivation": avg("deprivation"), "income_gini": avg("gini_income"),
               "debt_to_gdp": avg("gov_debt_gdp"), "debt_ceiling": self.debt_ceiling,
               "tax_revenue_to_gdp": avg("tax_revenue_gdp"), "transfers_to_gdp": avg("transfers_gdp"),
               "poverty_rate": avg("poverty_rate"), "mean_months_unemployed": avg("mean_unemp_months"),
               "ai_company_profits_to_gdp": avg("ai_profit_share"),
               "compute_price_multiple": avg("compute_scarcity"),
               "new_occupations_since_start": int(recs[-1].get("new_occ_created", 0)),
               "levers": {k: _num(getattr(econ.pol, k)) for k in POLICY_LEVERS}}
        fb = dict(obs["levers"])
        return [DecisionRequest("policymaker", 0, POLICY_SYSTEM.format(objective=self.objective), obs,
                                POLICY_SCHEMA, fb)]

    def apply(self, econ, req, d):
        new = {}
        for k, (lo, hi, step) in POLICY_LEVERS.items():
            cur = float(getattr(econ.pol, k))
            v = float(d.get(k, cur))
            new[k] = float(np.clip(np.clip(v, cur - step, cur + step), lo, hi))
        econ.pol = replace(econ.pol, **new)
        return new


def summarize_log(log: list[dict]) -> "pd.DataFrame":  # noqa: F821
    import pandas as pd
    rows = []
    for e in log:
        row = {"t": e["t"], "role": e["role"], "agent": e["agent"]}
        row.update({f"applied_{k}": v for k, v in (e["applied"] or {}).items()})
        row["rationale"] = (e["decision"] or {}).get("rationale", "")
        rows.append(row)
    return pd.DataFrame(rows)
