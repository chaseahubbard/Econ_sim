#!/usr/bin/env python3
"""Export the shock sweep and the validation results into files for the results page.

    python scripts/export_shock_dash.py <out_dir>

Reads results/shocks/{effects.csv,levels.csv,paths.csv.gz,manifest.json} and results/validation.json.
Each JSON file is {"rows": [...], "meta": [...]}, where meta carries this script's own text.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from econsim.config import CRISIS_PACKAGES, PACKAGE_INFO  # noqa: E402
from econsim.shocks import SHOCK_KINDS  # noqa: E402

SELF = Path(__file__).read_text(encoding="utf-8")
SRC = ROOT / "results" / "shocks"
KEYS = ["ai", "jobs", "policy", "shock"]
MEASURES = ["wellbeing", "low40", "gdp", "unemp", "deprivation", "price", "debt", "services", "private", "gini", "spend"]
AI_LABEL = {"none": "No AI", "moderate": "Moderate AI", "fast": "Fast AI"}
SHORT = {"none": "No shock", "energy_crisis": "Energy crisis", "supply_chain": "Supply chain", "war_abroad": "War abroad",
         "war_home": "War at home", "pandemic": "Pandemic", "financial_crisis": "Banking crisis", "trade_war": "Trade war",
         "chip_embargo": "Chip embargo", "ai_outage": "AI outage", "crop_failure": "Crop failure"}
STANDING = set(PACKAGE_INFO) - set(CRISIS_PACKAGES) | {"wage_subsidy"}  # always on; the others only in a crisis
PATHS = {"wellbeing": "wellbeing_log", "low40": "low40_cons_real", "gdp": "gdp_real", "unemp": "unemployment",
         "deprivation": "deprivation", "price": "price_level", "debt": "gov_debt_gdp"}


def num(x, nd=3):
    if isinstance(x, (float, np.floating)):
        return round(float(x), nd) if math.isfinite(x) else None
    return int(x) if isinstance(x, np.integer) else bool(x) if isinstance(x, np.bool_) else x


def read(name):
    d = pd.read_csv(SRC / name, keep_default_na=False)
    for c in d.columns.difference(["kind", "ai", "policy", "shock"]):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def labels(d):
    d["ai_label"] = d.ai.map(AI_LABEL)
    d["policy_label"] = d.policy.map(lambda p: PACKAGE_INFO[p][0])
    d["shock_label"] = d.shock.map(lambda s: "No shock" if s == "none" else SHOCK_KINDS[s]["label"])
    d["shock_short"] = d.shock.map(SHORT)
    d["policy_group"] = np.where(d.policy.isin(STANDING), "Always on", "Only in a crisis")
    d["group_order"] = d.policy.isin(STANDING).astype(int)
    return d


def dump(out, name, d, inputs):
    rows = [{k: num(v) for k, v in r.items()} for r in d.to_dict("records")]
    doc = {"rows": rows, "meta": [{"label": "export_shock_dash.py", "value": SELF, "type": "code", "lang": "python"},
                                  {"label": "Input", "value": inputs}]}
    p = out / name
    p.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"{name}: {len(rows)} rows, {p.stat().st_size:,} bytes")


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((SRC / "manifest.json").read_text())

    e = read("effects.csv")
    # a difference counts as clear when it is over twice the run-to-run error, taking the usual error
    # of that measure and AI path where a cell's own three runs happen to agree by luck
    for m in MEASURES:
        usual = e[e[f"{m}_se"] > 0].groupby(["kind", "ai"])[f"{m}_se"].median()
        floor = pd.Series([usual.get((k, a), np.nan) for k, a in zip(e.kind, e.ai)], index=e.index)
        e[f"{m}_clear"] = e[m].abs() > 2 * np.maximum(e[f"{m}_se"], floor)
    e = labels(e)
    e.insert(0, "id", e.kind + "-" + e.ai + "-" + e.jobs.map("{:g}".format) + "-" + e.policy + "-" + e.shock)
    e = e[~(((e.kind == "damage") & (e.shock == "none")) | ((e.kind == "relief") & (e.policy == "welfare_state")))]
    cols = ["id", "kind", "ai", "jobs", "policy", "shock", "ai_label", "policy_label", "shock_label", "shock_short",
            "policy_group", "group_order"]
    cols += [c for m in MEASURES for c in (m, f"{m}_se", f"{m}_clear")]
    for kind in ("damage", "relief"):
        dump(out, f"shock_{kind}.json", e.loc[e.kind == kind, cols].drop(columns="kind"),
             f"results/shocks/effects.csv, rows of kind {kind}")

    # the same welfare state with fewer or more new kinds of work
    lv = read("levels.csv")
    lv = lv[(lv.policy == "welfare_state") & lv.ai.isin(["moderate", "fast"])]
    lv = lv[lv.shock.isin(lv[lv.jobs != 1.0].shock.unique())]
    normal = lv[lv.jobs == 1.0].set_index(["ai", "shock"]).low40
    lv["low40_vs_normal"] = 100 * (lv.low40 / normal.reindex(pd.MultiIndex.from_frame(lv[["ai", "shock"]])).to_numpy() - 1)
    for k in ("unemp", "unemp_peak", "debt"):
        lv[k] = 100 * lv[k]
    lv["id"] = lv.ai + "-" + lv.shock + "-" + lv.jobs.map("{:g}".format)
    dump(out, "new_work_levels.json", lv[["id", "ai", "shock", "jobs", "unemp", "unemp_peak", "low40_vs_normal", "debt"]],
         "results/shocks/levels.csv, welfare state only")

    c = labels(read("closer_look.csv"))
    c["id"] = c.shock + "-" + c.ai + "-" + c.policy
    for k in ("wellbeing", "low40", "gdp", "unemp", "debt"):
        c[f"{k}_clear"] = c[k].abs() > 2 * c[f"{k}_se"]
    dump(out, "closer_look.json", c.drop(columns=["policy_group", "group_order", "shock_short"]),
         "results/shocks/closer_look.csv, from scripts/check_crisis_tools.py")

    # paths: distance from the same economy with the standard welfare state and no shock, quarter by quarter
    q = read("paths.csv.gz")
    q = q[(q.jobs == 1.0) & (q.quarter >= 16)]
    base = q[(q.policy == "welfare_state") & (q.shock == "none")].set_index(["ai", "quarter"])
    ref = base.reindex(pd.MultiIndex.from_frame(q[["ai", "quarter"]]))
    p = q[["ai", "policy", "shock"]].copy()
    p["year"] = q.quarter / 4
    for k, c in PATHS.items():
        r = ref[c].to_numpy()
        p[k] = (100 * (np.exp(q[c] - r) - 1) if k == "wellbeing" else 100 * (q[c] - r)
                if k in ("unemp", "deprivation", "debt") else 100 * (q[c] / r - 1))
    p.round(2).to_csv(out / "shock_paths.csv", index=False)
    print(f"shock_paths.csv: {len(p)} rows, {(out / 'shock_paths.csv').stat().st_size:,} bytes")

    v = json.loads((ROOT / "results" / "validation.json").read_text(encoding="utf-8"))
    c = pd.DataFrame(v["checks"])
    c["id"] = c.group + "-" + c.key
    c["group_label"] = c.group.map(lambda g: "Normal times" if g == "facts" else SHOCK_KINDS[g]["label"])
    c["result"] = np.where(c.ok, "in range", "outside")
    scale = np.where((c.unit == "%") & (c.group == "facts"), 100, 1)
    for k in ("value", "low", "high"):
        c[k] = c[k] * scale
    dump(out, "model_checks.json", c[["id", "group_label", "label", "value", "low", "high", "unit", "source", "result"]],
         "results/validation.json")

    facts = [("runs", "Simulation runs", man["runs"]), ("policies", "Policies", len(man["policies"])),
             ("shocks", "Kinds of shock", len(man["shocks"]) - 1), ("ai", "AI paths", len(man["ai"])),
             ("seeds", "Runs averaged per combination", man["seeds"]), ("households", "Households per run", man["households"]),
             ("years", "Years per run", man["years"]), ("checks_ok", "Real-world checks passed", int(c.result.eq("in range").sum())),
             ("checks", "Real-world checks", len(c)), ("check_runs", "Runs averaged in the checks", v["seeds"])]
    unseen = ROOT / "results" / "validation_unseen_seeds.json"
    if unseen.exists():
        u = json.loads(unseen.read_text(encoding="utf-8"))["checks"]
        facts.append(("checks_unseen_ok", "Checks passed on random seeds not used for tuning", sum(x["ok"] for x in u)))
    dump(out, "sweep_facts.json", pd.DataFrame(facts, columns=["metric", "label", "value"]),
         "results/shocks/manifest.json, results/validation.json and results/validation_unseen_seeds.json")


if __name__ == "__main__":
    main(sys.argv[1])
