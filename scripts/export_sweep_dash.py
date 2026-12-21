#!/usr/bin/env python3
"""Export the scenario sweep (results/sweep) into compact JSON files for the sweep dashboard.

    python scripts/export_sweep_dash.py results/sweep <out_dir>

Each file is {"rows": [...], "meta": [...]}, where meta carries this script's own text.
Reads levels/, sensitivity/, response/ and, if present, response_llm/ (the Claude
policymaker cells run with --llm-only).
"""
from __future__ import annotations

import json
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from run_sweep import SENSITIVITY  # noqa: E402

SELF = open(os.path.abspath(__file__), encoding="utf-8").read()

# summary metric -> column in summary.csv; *_x are multiples of the 2 years before AI arrives
CELL = {
    "u_peak": "unemployment_peak", "u_end": "unemployment_end", "u_years10": "years_unemp_over_10",
    "u_long_end": "long_term_unemp_end", "med_cons_x": "median_cons_growth_x", "p10_cons_x": "p10_cons_growth_x",
    "gdp_x": "gdp_growth_x", "gini_end": "gini_income_end", "labor_share_end": "labor_share_end",
    "ai_share_end": "ai_task_share_end", "depriv_avg": "deprivation_avg", "poverty_end": "poverty_rate_end",
    "new_occ_end": "new_occ_emp_share_end", "p10_wage_end": "p10_wage_real_end",
    "firms_ai_end": "firms_using_ai_end", "ai_profit_end": "ai_profit_share_end", "debt_end": "gov_debt_gdp_end",
    "ubi_end": "ubi_real_end", "welfare_cum": "welfare_cum",
}
PATH = ["unemployment", "long_term_unemp", "median_cons_real", "p10_cons_real", "gdp_real", "gini_income",
        "labor_share", "ai_task_share", "deprivation", "poverty_rate", "new_occ_emp_share", "p10_wage_real",
        "firms_using_ai", "ai_profit_share", "gov_debt_gdp", "ubi_real", "compute_scarcity"]
LEVERS = ["income_tax", "corporate_tax", "compute_tax", "ubi", "ubi_from_compute_tax", "ui_replacement",
          "retrain_subsidy"]
DEFAULT_LEVERS = {"income_tax": 0.22, "corporate_tax": 0.21, "compute_tax": 0.0, "ubi": 0.0,
                  "ubi_from_compute_tax": 0.0, "ui_replacement": 0.5, "retrain_subsidy": 0.0}


def num(x, sig=5):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return float(f"{x:.{sig}g}") if math.isfinite(x) else None


def ai_val(a):
    return "none" if str(a) == "none" else num(a)


def pm_key(p):
    return {"rule:0": "fixed", "rule:1": "rule1", "rule:2": "rule2"}.get(p, "haiku" if str(p).startswith("llm:") else p)


def cell_metrics(r):
    out = {}
    for k, col in CELL.items():
        v = r.get(col)
        out[k] = num(v)
    return out


def dump(out, name, rows, inputs):
    doc = {"rows": rows, "meta": [{"label": "export_sweep_dash.py", "value": SELF, "type": "code", "lang": "python"},
                                  {"label": "Input", "value": inputs}]}
    p = os.path.join(out, name)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"{name}: {len(rows)} rows, {os.path.getsize(p):,} bytes")


def read(d, name):
    p = os.path.join(d, name)
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def main(src, out):
    os.makedirs(out, exist_ok=True)
    lv, sv = os.path.join(src, "levels"), os.path.join(src, "sensitivity")
    rv, lm = os.path.join(src, "response"), os.path.join(src, "response_llm")

    # ---- AI usefulness x new-work creation ----
    s = read(lv, "summary.csv")
    rows = [{"cell": r["cell"], "ai": ai_val(r["ai"]), "jobs": num(r["jobs"]), **cell_metrics(r)}
            for r in s.to_dict("records")]
    dump(out, "levels_cells.json", rows, "results/sweep/levels/summary.csv (means over seeds)")
    y = read(lv, "yearly.csv")
    rows = [{"cell": r["cell"], "ai": ai_val(r["ai"]), "jobs": num(r["jobs"]), "year": int(r["yr"]),
             **{k: num(r[k]) for k in PATH}} for r in y.to_dict("records")]
    dump(out, "levels_paths.json", rows, "results/sweep/levels/yearly.csv (yearly means, averaged over seeds)")

    # ---- one driver at a time ----
    s = read(sv, "summary.csv")
    rows = []
    for r in s.to_dict("records"):
        d = r["driver"]
        where, fld, levels, label, show = SENSITIVITY[d]
        lvl = next(v for v in levels if str(v) == r["cell"].split("=", 1)[1])
        rows.append({"cell": r["cell"], "driver": d, "driver_label": label, "level": num(lvl),
                     "level_label": show(lvl), "order": levels.index(lvl), **cell_metrics(r)})
    dump(out, "drivers_cells.json", rows, "results/sweep/sensitivity/summary.csv (means over seeds)")
    y = read(sv, "yearly.csv")
    lab = {c["cell"]: c for c in rows}
    rows = [{"cell": r["cell"], "driver": r["driver"], "level_label": lab[r["cell"]]["level_label"],
             "order": lab[r["cell"]]["order"], "year": int(r["yr"]), **{k: num(r[k]) for k in PATH}}
            for r in y.to_dict("records")]
    dump(out, "drivers_paths.json", rows, "results/sweep/sensitivity/yearly.csv")

    # ---- policymaker responses ----
    s = pd.concat([read(rv, "summary.csv"), read(lm, "summary.csv")], ignore_index=True)
    rows = [{"cell": f"ai={num(r['ai']):g}|jobs={num(r['jobs']):g}|{pm_key(r['policymaker'])}", "ai": num(r["ai"]),
             "jobs": num(r["jobs"]), "pm": pm_key(r["policymaker"]), "seeds": int(r["n_seeds"]), **cell_metrics(r)}
            for r in s.to_dict("records")]
    dump(out, "response_cells.json", rows,
         "results/sweep/response/summary.csv and results/sweep/response_llm/summary.csv")
    y = pd.concat([read(rv, "yearly.csv"), read(lm, "yearly.csv")], ignore_index=True)
    rows = []
    for r in y.to_dict("records"):
        row = {"cell": f"ai={num(r['ai']):g}|jobs={num(r['jobs']):g}|{pm_key(r['policymaker'])}", "ai": num(r["ai"]),
               "jobs": num(r["jobs"]), "pm": pm_key(r["policymaker"]), "year": int(r["yr"]),
               **{k: num(r[k]) for k in PATH}}
        for k in LEVERS:  # before the first decision the welfare-state defaults are in force
            v = num(r.get(k))
            row[k] = DEFAULT_LEVERS[k] if v is None else v
        rows.append(row)
    dump(out, "response_paths.json", rows, "results/sweep/response/yearly.csv and response_llm/yearly.csv")

    d = read(lm, "decisions.csv")
    rows = []
    for r in d.to_dict("records"):
        rows.append({"id": f"{num(r['cell'].split('|')[0][3:]):g}-{r['cell'].split('|')[1][5:]}-{int(r['seed'])}-{int(r['t'])}",
                     "ai": num(r["cell"].split("|")[0][3:]), "jobs": num(r["cell"].split("|")[1][5:]),
                     "seed": int(r["seed"]), "t": int(r["t"]), "year": num(r["t"] / 12 + 1 / 12, 4),
                     **{k: num(r[k]) for k in LEVERS}, "rationale": str(r["rationale"])})
    dump(out, "haiku_decisions.json", rows, "results/sweep/response_llm/decisions.csv")

    # ---- facts ----
    facts = []
    for name, d in [("levels", lv), ("sensitivity", sv), ("response", rv), ("response_llm", lm)]:
        p = os.path.join(d, "meta.json")
        if not os.path.exists(p):
            continue
        m = json.load(open(p))
        facts.append({"metric": f"{name}_runs", "label": f"Runs: {name.replace('_llm', ' (Haiku policymaker)')}",
                      "value": m["runs"]})
        if name == "levels":
            facts += [{"metric": "households", "label": "Households per run", "value": m["households"]},
                      {"metric": "firms", "label": "Firms at the start of each run", "value": m["firms"]},
                      {"metric": "years", "label": "Years per run", "value": m["years"]},
                      {"metric": "seeds", "label": "Random seeds per setting", "value": m["seeds"]}]
        if m.get("llm"):
            L = m["llm"]
            facts += [{"metric": "llm_calls", "label": "Haiku policymaker decisions", "value": L["calls"]},
                      {"metric": "llm_fallbacks", "label": "Decisions that fell back to the rule", "value": L["fallbacks"]},
                      {"metric": "llm_input_tokens", "label": "Haiku input tokens", "value": L["input_tokens"]},
                      {"metric": "llm_output_tokens", "label": "Haiku output tokens", "value": L["output_tokens"]},
                      {"metric": "llm_cost_usd", "label": "Haiku cost at API prices (US$)", "value": num(L["cost_usd"], 4)}]
    dump(out, "sweep_facts.json", facts, "results/sweep/*/meta.json")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
