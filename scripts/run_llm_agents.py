#!/usr/bin/env python3
"""Run a mixed economy: a few LLM-driven agents among thousands of algorithmic ones.

    python scripts/run_llm_agents.py --backend mock                       # offline, free
    python scripts/run_llm_agents.py --backend claude --firms 6 --households 24 --policymaker
    python scripts/run_llm_agents.py --backend claude --model claude-sonnet-5-5 --max-calls 500
    python scripts/run_llm_agents.py --backend claude-code --firms 4 --households 12 --policymaker

The claude-code backend sends each decision through the Claude Code CLI (`claude -p`) signed in
with a Claude subscription (`claude auth login --claudeai`), so it uses the plan's usage limits
instead of API credits; it refuses to start if the CLI is not on a subscription login.

The Claude backend needs credentials (`ant auth login`, or ANTHROPIC_API_KEY) and network
access to api.anthropic.com; run it on your own machine. A Claude run first prints the expected
number of calls and a rough cost, and sends nothing until you add --yes. Cost scales with agents x decisions: e.g. 6 firms + 24 households
deciding quarterly for 20 years is ~2,400 calls; with --max-calls the rest fall back to the
algorithmic rule. Outputs: decision log CSV, macro time series, and a comparison of LLM-run
firms against algorithmic firms in the same sectors.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from econsim import Economy, make_config  # noqa: E402
from econsim.llm_agents import (LLMFirmController, LLMHouseholdController, LLMPolicyController,  # noqa: E402
                                make_backend, summarize_log)


def _controllers(be, a):
    ctrls = []
    if a.firms:
        ctrls.append(LLMFirmController(be, n_firms=a.firms, interval=a.interval, seed=a.seed))
    if a.households:
        ctrls.append(LLMHouseholdController(be, n=a.households, interval=a.interval, seed=a.seed))
    if a.policymaker:
        ctrls.append(LLMPolicyController(be))
    return ctrls


def estimate(a, out_tokens_per_call: int = 400):
    """Count the decisions a run will request and price them, using a short offline mock run
    to measure prompt sizes. Nothing is sent to the API."""
    import econsim.llm_agents as la
    from econsim.llm_agents import AnthropicBackend, MockBackend
    be = MockBackend(seed=a.seed)
    ctrls = _controllers(be, a)
    yrs = min(a.years, 5.0)
    cfg = make_config(a.ai, a.innovation, a.policy, seed=a.seed, n_households=min(a.population, 3000),
                      n_firms=24, years=yrs)
    Economy(cfg, controllers=ctrls).run()
    chars, n = 0, 0
    for c in ctrls:
        for e in c.log:
            system = {"firm": "FIRM", "household": "HOUSEHOLD", "policymaker": "POLICY"}[e["role"]]
            chars += len(getattr(la, f"{system}_SYSTEM")) + len(json.dumps(e["obs"], indent=1)) + 600  # + schema
            n += 1
    calls = min(int(round(n * a.years / yrs)), a.max_calls)
    in_tok = chars / max(n, 1) / 3.5
    pin, pout = AnthropicBackend.PRICES.get(a.model, (4.0, 20.0))
    return calls, calls * (in_tok * pin + out_tokens_per_call * pout) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="mock", choices=["mock", "claude", "claude-code"])
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-calls", type=int, default=3000)
    ap.add_argument("--ai", default="fast")
    ap.add_argument("--innovation", default="medium")
    ap.add_argument("--policy", default="welfare_state")
    ap.add_argument("--population", type=int, default=10_000)
    ap.add_argument("--years", type=float, default=20)
    ap.add_argument("--firms", type=int, default=6, help="number of LLM-run firms (0 to disable)")
    ap.add_argument("--households", type=int, default=24, help="LLM household panel size (0 to disable)")
    ap.add_argument("--policymaker", action="store_true", help="let the LLM set fiscal levers yearly")
    ap.add_argument("--interval", type=int, default=3, help="months between firm/household decisions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/llm_run")
    ap.add_argument("--yes", action="store_true", help="confirm spending on a real Claude run")
    a = ap.parse_args()

    use_llm = a.backend in ("claude", "claude-code")
    if use_llm:
        calls, cost = estimate(a)
        if a.backend == "claude":
            print(f"Estimated Claude usage: ~{calls:,} calls (capped at --max-calls {a.max_calls:,}), "
                  f"roughly ${cost:,.2f} with {a.model} at effort '{a.effort}' (rough: actual output length varies).")
        else:
            print(f"Estimated Claude Code CLI usage: ~{calls:,} calls (capped at --max-calls {a.max_calls:,}) with "
                  f"{a.model} at effort '{a.effort}', counted against your Claude subscription's usage limits "
                  f"(API-equivalent roughly ${cost:,.2f}; not billed as API credits).")
        if not a.yes:
            print("Nothing was sent. Re-run with --yes to start the run.")
            return

    kw = {"model": a.model, "effort": a.effort, "max_calls": a.max_calls} if use_llm else {"seed": a.seed}
    be = make_backend(a.backend, **kw)
    ctrls = _controllers(be, a)
    cfg = make_config(a.ai, a.innovation, a.policy, seed=a.seed, n_households=a.population,
                      n_firms=max(20, a.population // 125), years=a.years)
    econ = Economy(cfg, controllers=ctrls)
    print(f"running {a.years:.0f} years, {a.population} households, backend={a.backend}")
    econ.run(progress=True)

    os.makedirs(a.out, exist_ok=True)
    econ.dataframe().to_csv(os.path.join(a.out, "timeseries.csv"), index=False)
    log = pd.concat([summarize_log(c.log) for c in ctrls], ignore_index=True) if ctrls else pd.DataFrame()
    log.to_csv(os.path.join(a.out, "decisions.csv"), index=False)
    # full audit trail: observation, raw decision (before clamping) and what was applied
    with open(os.path.join(a.out, "decisions_full.jsonl"), "w") as fh:
        for c in ctrls:
            for e in c.log:
                fh.write(json.dumps(e, default=float) + "\n")

    firm_ctrl = next((c for c in ctrls if isinstance(c, LLMFirmController)), None)
    if firm_ctrl:
        alive = econ.f_alive
        llm = np.zeros(econ.F, bool)
        llm[[f for f in firm_ctrl.firms if alive[f]]] = True
        secs = set(econ.f_sector[llm])
        peers = alive & ~llm & np.isin(econ.f_sector, list(secs))
        def stats(m):
            HA = econ.f_H[m].sum(1) + econ.f_A[m].sum(1)
            return {"firms": int(m.sum()), "profit_margin": float(np.mean(econ.f_profit_ema[m] / np.maximum(econ.f_rev_ema[m], 1e-9))),
                    "markup": float(econ.f_markup[m].mean()), "ai_share": float(np.mean(econ.f_A[m].sum(1) / np.maximum(HA, 1e-9))),
                    "cash_months": float(np.mean(econ.f_money[m] / np.maximum(econ.f_cost_ema[m], 1e-9)))}
        cmp = pd.DataFrame({"LLM firms": stats(llm), "algorithmic peers": stats(peers)}).T
        print("\nLLM-run firms vs algorithmic firms in the same sectors (end of run):")
        print(cmp.round(3).to_string())
        cmp.to_csv(os.path.join(a.out, "firm_comparison.csv"))
    meta = {"backend": a.backend, "args": vars(a), "calls": be.calls}
    if use_llm:
        label = "est. cost" if a.backend == "claude" else "API-equivalent cost (subscription, not billed)"
        print(f"\nClaude calls: {be.calls}, fallbacks: {be.fallbacks_used}, {label} ${be.cost_usd:.2f}")
        if be.errors:
            print("first errors:", be.errors[:3])
        meta.update(fallbacks=be.fallbacks_used, input_tokens=be.input_tokens, output_tokens=be.output_tokens,
                    cache_read_tokens=be.cache_read_tokens, cost_usd=be.cost_usd, errors=be.errors)
        if a.backend == "claude-code":
            meta.update(billing="Claude subscription via Claude Code CLI; cost_usd is API-equivalent",
                        models_used=sorted(be.models_used), cache_write_tokens=be.cache_write_tokens,
                        cli_auth=be.auth)
    with open(os.path.join(a.out, "run_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    print(f"wrote {a.out}/")


if __name__ == "__main__":
    main()
