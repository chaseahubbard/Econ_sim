#!/usr/bin/env python3
"""Compare an LLM-agent run with a control run (same settings and seed, other backend).

    python scripts/analyse_llm_run.py --run results/llm_run --control results/llm_mock

Reads each run's ``decisions_full.jsonl``, ``timeseries.csv``, ``firm_comparison.csv`` and
``run_meta.json`` (written by scripts/run_llm_agents.py) and writes markdown tables to
``<run>/analysis_tables.md``. Nothing is sent to any API.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

MACRO = ["unemployment", "labor_share", "gini_income", "deprivation", "median_cons_real", "p10_cons_real",
         "gov_debt_gdp", "ubi_real", "ai_task_share", "mean_markup", "n_firms"]
LEVERS = ["income_tax", "corporate_tax", "compute_tax", "ubi", "ubi_from_compute_tax", "ui_replacement",
          "retrain_subsidy"]


def load(d):
    rows = [json.loads(line) for line in open(os.path.join(d, "decisions_full.jsonl"))]
    meta = json.load(open(os.path.join(d, "run_meta.json")))
    ts = pd.read_csv(os.path.join(d, "timeseries.csv"))
    cmp = pd.read_csv(os.path.join(d, "firm_comparison.csv"), index_col=0)
    return rows, meta, ts, cmp


def _cell(x, fmt):
    if isinstance(x, (float, np.floating)):
        return "" if pd.isna(x) else fmt.format(x)
    return str(x).replace("|", "/")


def md(df, fmt="{:.3f}"):
    """Markdown table (no tabulate dependency)."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [" ".join(map(str, c)) for c in df.columns]
    head = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def whole(col):  # integer-valued numeric column (counts): print without decimals
        v = pd.to_numeric(df[col], errors="coerce").dropna()
        return len(v) and len(v) == df[col].notna().sum() and bool(np.all(np.mod(v, 1) == 0)) and v.abs().max() >= 1
    fmts = [("{:.0f}" if whole(c) else fmt) for c in df.columns]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([_cell(idx, "{:g}")] + [_cell(v, f) for v, f in zip(row, fmts)]) + " |")
    return "\n".join(lines)


def is_fb(d):
    return str((d or {}).get("rationale", "")).startswith("fallback")


# ------------------------------------------------------------------ firms
def firm_frame(rows, ai_start):
    out = []
    for r in rows:
        if r["role"] != "firm":
            continue
        o, d, a = r["obs"], r["decision"] or {}, r["applied"]
        out.append({"t": r["t"], "firm": r["agent"], "sector": o["sector"], "era": "AI era" if r["t"] >= ai_start else "pre-AI",
                    "req_markup": d.get("markup"), "markup": a["markup"], "ai_target": a["ai_target"],
                    "req_ai_target": d.get("ai_adoption_target"), "production_bias": a["production_bias"],
                    "payout": a["payout"], "obs_profit_margin": o["profit_margin"], "obs_cash_months": o["cash_months_of_costs"],
                    "obs_ai_share": o["ai_share_of_work"], "obs_ai_readiness": o["ai_readiness"],
                    "price_vs_sector": o["price_vs_sector"], "market_share": o["market_share"],
                    "inventory_months": o["inventory_months"], "fallback": is_fb(d),
                    "cheaper_ai_tasks": sum(1 for t in o["tasks"] if t["ai_cost"] is not None and t["ai_cost"] < t["human_cost"])})
    return pd.DataFrame(out)


def firm_tables(F, last_t):
    cols = ["markup", "ai_target", "production_bias", "payout", "obs_profit_margin", "obs_cash_months", "obs_ai_share",
            "price_vs_sector", "market_share"]
    by_era = F.groupby("era")[cols].mean().T
    life = F.groupby("firm").agg(sector=("sector", "first"), first_t=("t", "min"), last_t=("t", "max"),
                                 decisions=("t", "size"), mean_markup=("markup", "mean"),
                                 last_margin=("obs_profit_margin", "last"), last_cash=("obs_cash_months", "last"))
    life["closed"] = life["last_t"] < last_t
    return by_era, life


# ------------------------------------------------------------------ households
def household_frame(rows, ai_start):
    first = [r for r in rows if r["role"] == "household" and r["t"] == min(x["t"] for x in rows if x["role"] == "household")]
    rank = {r["agent"]: k for k, r in enumerate(first)}  # panel order = wealth stratum (0 = poorest)
    n = max(len(rank), 1)
    out = []
    for r in rows:
        if r["role"] != "household":
            continue
        o, d, a = r["obs"], r["decision"] or {}, r["applied"]
        opts = {x["occupation"]: x for x in o["options"]}
        cur = next((x for x in o["options"] if x["current"]), None)
        req = d.get("retrain_into")
        tgt = opts.get(req) if req else None
        k = rank.get(r["agent"], -1)
        out.append({"t": r["t"], "hh": r["agent"], "persona": o["persona"], "stratum": k,
                    "wealth": "poorer half" if k < n / 2 else "richer half", "status": o["status"],
                    "era": "AI era" if r["t"] >= ai_start else "pre-AI", "money_months": o["money_months_of_spending"],
                    "spend": a["spend"], "req_spend": d.get("spending_multiplier"),
                    "req_retrain": bool(req), "retrain_valid": bool(tgt is not None and not tgt["current"]),
                    "retrained": a["retrain"] is not None, "retrain_target": a["retrain"],
                    "target_ai_share": tgt["ai_can_do_share"] if tgt else np.nan,
                    "current_ai_share": cur["ai_can_do_share"] if cur else np.nan,
                    "target_pay_ratio": (tgt["monthly_pay_if_employed"] / max(cur["monthly_pay_if_employed"], 1e-9))
                    if tgt and cur else np.nan,
                    "req_adopt": bool(d.get("adopt_ai_tools")), "uses_ai": o["uses_ai_tools"],
                    "tool_gain": o["ai_tool_gain_per_month"], "tool_cost": o["ai_tool_cost_per_month"],
                    "adopted": bool(a["adopt"]), "fallback": is_fb(d)})
    return pd.DataFrame(out)


def household_summary(H, key):
    g = H.groupby(key)
    return pd.DataFrame({
        "decisions": g.size(),
        "mean_spend_mult": g["spend"].mean(),
        "retrain_requests": g["req_retrain"].sum(),
        "retrainings_started": g["retrained"].sum(),
        "adopt_request_rate": g["req_adopt"].mean(),
        "share_unemployed_obs": g["status"].apply(lambda s: (s == "unemployed").mean()),
        "share_training_obs": g["status"].apply(lambda s: (s == "training").mean()),
    })


# ------------------------------------------------------------------ policy
def policy_frame(rows):
    out = []
    for r in rows:
        if r["role"] != "policymaker":
            continue
        o, d, a = r["obs"], r["decision"] or {}, r["applied"]
        row = {"year": round(r["t"] / 12, 1)}
        row.update({k: a[k] for k in LEVERS})
        row.update({f"req_{k}": d.get(k) for k in LEVERS})
        row.update({"obs_unemp": o["unemployment"], "obs_debt": o["debt_to_gdp"], "obs_depriv": o["deprivation"],
                    "obs_gini": o["income_gini"], "rationale": d.get("rationale", ""), "fallback": is_fb(d)})
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/llm_run")
    ap.add_argument("--control", default="results/llm_mock")
    a = ap.parse_args()
    runs = {"claude": load(a.run), "mock": load(a.control)}
    ai_start = 36
    out = []
    p = out.append

    # ---- usage
    p("## Usage\n")
    for name, (rows, meta, _, _) in runs.items():
        fb = sum(is_fb(r["decision"]) for r in rows)
        p(f"- **{name}**: {meta.get('calls')} calls, {len(rows)} logged decisions, {fb} fallbacks"
          + (f"; tokens in/out {meta.get('input_tokens'):,}/{meta.get('output_tokens'):,}, "
             f"cache reads {meta.get('cache_read_tokens'):,}, est. cost ${meta.get('cost_usd', 0):.2f}"
             if "input_tokens" in meta else ""))
        if meta.get("errors"):
            p(f"  - errors: {sorted(set(meta['errors']))[:5]}")
    p("")

    # ---- firms
    p("## Firms\n")
    frames = {}
    for name, (rows, _, ts, cmp) in runs.items():
        last_t = max(r["t"] for r in rows if r["role"] == "firm")
        F = firm_frame(rows, ai_start)
        frames[name] = F
        by_era, life = firm_tables(F, last_t)
        p(f"### {name}: mean decision and firm state by era (per quarterly decision)\n")
        p(md(by_era) + "\n")
        p(f"### {name}: firm lifetimes (last decision quarter t={last_t}; closed = no decision after its last)\n")
        p(md(life) + "\n")
        p(f"### {name}: end-of-run snapshot vs algorithmic peers in the same sectors\n")
        p(md(cmp) + "\n")
        econ_mk = ts.groupby(ts["t"] >= ai_start)["mean_markup"].mean()
        p(f"Economy-wide mean markup: pre-AI {econ_mk.get(False, np.nan):.3f}, AI era {econ_mk.get(True, np.nan):.3f}\n")
        clip = F["req_markup"].notna() & ((F["req_markup"] < 0.02) | (F["req_markup"] > 1.0))
        p(f"Requested markups outside [0.02, 1]: {int(clip.sum())} of {len(F)}\n")
    # AI adoption response to cheap AI tasks
    p("### AI-adoption target vs number of top tasks where AI is already cheaper (AI era)\n")
    tab = pd.concat({n: F[F["era"] == "AI era"].groupby("cheaper_ai_tasks")["ai_target"].agg(["mean", "size"])
                     for n, F in frames.items()}, axis=1)
    p(md(tab) + "\n")

    # ---- households
    p("## Households\n")
    hframes = {}
    for name, (rows, *_rest) in runs.items():
        H = household_frame(rows, ai_start)
        hframes[name] = H
        p(f"### {name}: by persona\n")
        p(md(household_summary(H, "persona")) + "\n")
        p(f"### {name}: by wealth half (panel stratified by initial wealth)\n")
        p(md(household_summary(H, "wealth")) + "\n")
        p(f"### {name}: by status at decision time\n")
        p(md(household_summary(H, "status")) + "\n")
        R = H[H["retrained"]]
        if len(R):
            p(f"### {name}: retraining decisions actually started\n")
            p(md(R[["t", "hh", "persona", "wealth", "status", "retrain_target", "target_pay_ratio",
                    "target_ai_share", "current_ai_share", "money_months"]].reset_index(drop=True)) + "\n")
        bad = H[H["req_retrain"] & ~H["retrained"]]
        p(f"Retraining requests not applied (invalid name, current occupation, or already training): {len(bad)}\n")
        AE = H[H["era"] == "AI era"]
        if len(AE):
            p(f"AI era: tools adopted in {int(AE['adopted'].sum())} decisions; adoption requested in "
              f"{AE['req_adopt'].mean():.0%} of AI-era decisions; "
              f"share of AI-era decisions where gain > fee: {(AE['tool_gain'] > AE['tool_cost']).mean():.0%}\n")
            not_using = AE[~AE["uses_ai"]]
            if len(not_using):
                ct = pd.crosstab(not_using["tool_gain"] > not_using["tool_cost"], not_using["req_adopt"])
                ct.index = [f"gain>fee={i}" for i in ct.index]
                ct.columns = [f"adopt={c}" for c in ct.columns]
                p("Adoption choice when not yet using tools:\n\n" + md(ct) + "\n")

    # ---- policy
    p("## Policymaker\n")
    for name, (rows, *_rest) in runs.items():
        P = policy_frame(rows)
        if P.empty:
            continue
        p(f"### {name}: levers applied each year (after bounds and step limits)\n")
        p(md(P[["year", *LEVERS, "obs_unemp", "obs_debt", "obs_depriv", "obs_gini"]].set_index("year")) + "\n")
        if name == "claude":
            p("### claude: stated rationale\n")
            for _, r in P.iterrows():
                p(f"- **year {r['year']}**: {r['rationale']}")
            p("")
            req = P[[f"req_{k}" for k in LEVERS]].to_numpy(float)
            app = P[LEVERS].to_numpy(float)
            p(f"Lever requests altered by the bounds/step limits: {int((np.abs(req - app) > 1e-6).sum())} of {req.size}\n")

    # ---- macro
    p("## Macro outcomes (annual means)\n")
    tsc, tsm = runs["claude"][2], runs["mock"][2]
    for col in MACRO:
        if col not in tsc:
            continue
        yc = tsc.groupby(tsc["t"] // 12)[col].mean()
        ym = tsm.groupby(tsm["t"] // 12)[col].mean()
        df = pd.DataFrame({"claude": yc, "mock": ym, "diff": yc - ym})
        df.index.name = "year"
        p(f"### {col}\n")
        p(md(df.T) + "\n")
    summ = pd.DataFrame({n: {f"{c} (yrs 3-10)": ts.loc[ts["t"] >= ai_start, c].mean() for c in MACRO if c in ts}
                         | {f"{c} (final yr)": ts.loc[ts["t"] >= ts["t"].max() - 11, c].mean() for c in MACRO if c in ts}
                         for n, ts in (("claude", tsc), ("mock", tsm))})
    summ["diff"] = summ["claude"] - summ["mock"]
    p("### Summary\n")
    p(md(summ) + "\n")

    path = os.path.join(a.run, "analysis_tables.md")
    with open(path, "w") as fh:
        fh.write("\n".join(out))
    print("\n".join(out))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
