#!/usr/bin/env python3
"""Export the history test into files for the results page.

    python scripts/export_history_dash.py <out_dir>

Reads results/history/{marks2.json,predictions2.csv,waves.json} (round two) and {marks.json,memory_probe.json} (round one). Same file format as export_shock_dash.py.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from econsim import history as H, waves as W  # noqa: E402

SELF = Path(__file__).read_text(encoding="utf-8")
SRC = ROOT / "results" / "history"
NAMES = dict(x.split("=") for x in """AGO=Angola;ALB=Albania;ARG=Argentina;ARM=Armenia;AUT=Austria;AZE=Azerbaijan;BEL=Belgium;BGR=Bulgaria
BHR=Bahrain;BLR=Belarus;BWA=Botswana;CHE=Switzerland;CHL=Chile;CRI=Costa Rica;CUB=Cuba;CYP=Cyprus;CZE=Czechia;DNK=Denmark;DOM=Dominican Republic
DZA=Algeria;ECU=Ecuador;EGY=Egypt;ESP=Spain;EST=Estonia;FIN=Finland;FRA=France;GBR=United Kingdom;GEO=Georgia;GNQ=Equatorial Guinea;GRC=Greece
GTM=Guatemala;HKG=Hong Kong;HRV=Croatia;HUN=Hungary;IDN=Indonesia;IRN=Iran;IRQ=Iraq;ISR=Israel;ITA=Italy;JAM=Jamaica;JOR=Jordan;JPN=Japan
KAZ=Kazakhstan;KOR=South Korea;KWT=Kuwait;LBN=Lebanon;LBY=Libya;LKA=Sri Lanka;MAR=Morocco;MDA=Moldova;MEX=Mexico;MKD=North Macedonia
MUS=Mauritius;NAM=Namibia;NLD=Netherlands;NOR=Norway;PAN=Panama;PER=Peru;PHL=Philippines;POL=Poland;PRI=Puerto Rico;PRT=Portugal;PRY=Paraguay
PSE=West Bank and Gaza;ROU=Romania;RUS=Russia;SGP=Singapore;SLV=El Salvador;SVN=Slovenia;SWE=Sweden;SWZ=Eswatini;THA=Thailand;TKM=Turkmenistan
TTO=Trinidad and Tobago;TUR=Turkey;URY=Uruguay;UZB=Uzbekistan;VEN=Venezuela""".replace("\n", ";").split(";"))
NAMES.update(x.split("=") for x in """AUS=Australia;BOL=Bolivia;BRA=Brazil;CAN=Canada;CHN=China;CIV=Ivory Coast;CMR=Cameroon;COG=Republic of the Congo;COL=Colombia
DEU=Germany;GAB=Gabon;GHA=Ghana;HND=Honduras;IND=India;IRL=Ireland;JAM=Jamaica;KEN=Kenya;KGZ=Kyrgyzstan;LAO=Laos;LBR=Liberia;LTU=Lithuania;LVA=Latvia
MMR=Myanmar;MNG=Mongolia;MRT=Mauritania;MYS=Malaysia;NGA=Nigeria;NIC=Nicaragua;NZL=New Zealand;OMN=Oman;PAK=Pakistan;QAT=Qatar;SAU=Saudi Arabia
SDN=Sudan;SEN=Senegal;SRB=Serbia;SVK=Slovakia;SYR=Syria;TUN=Tunisia;UKR=Ukraine;USA=United States;VNM=Vietnam;XKX=Kosovo;ZAF=South Africa;ARE=United Arab Emirates
BGD=Bangladesh;KHM=Cambodia;ZWE=Zimbabwe;ZMB=Zambia;TJK=Tajikistan;PNG=Papua New Guinea;BIH=Bosnia and Herzegovina;DJI=Djibouti;BEN=Benin;NPL=Nepal""".replace("\n", ";").split(";"))
WHO = [("round-two model", "model", "Model after round two", "Model"), ("round-one model", "before", "Model after round one", "Model"),
       ("drift alone", "drift", "No shock at all, only drift back to normal", "Simple rules"),
       ("straight line", "line", "Drift + size of the shock times exposure", "Simple rules"),
       ("usual effect", "usual", "Drift + usual effect of that kind of event", "Simple rules")]


def dump(out: Path, name: str, rows: list, inputs: str):
    doc = {"rows": rows, "meta": [{"inputs": inputs, "code": SELF}]}
    (out / name).write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"{name}: {len(rows)} rows")


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m, m1, p, w = (json.loads((SRC / f).read_text(encoding="utf-8")) for f in ("marks2.json", "marks.json", "memory_probe.json", "waves.json"))
    fresh, got = m["fresh"], m["fresh"]["predictors"]
    dump(out, "history_marks.json", [
        {"id": key, "label": label, "group": group, "mark": got[n]["mark"], "low": got[n]["range"][0], "high": got[n]["range"][1],
         "order": got[n]["order_full"], "order_low": got[n]["order_full_range"][0], "order_high": got[n]["order_full_range"][1], "plain_mark": got[n]["plain_mark"],
         "strict_mark": m["strict"]["predictors"][n]["mark"], **{f"mark_{t}": got[n]["by_target"][t] for t in H.TARGETS},
         "du_low": got[n]["du_range"][0], "du_high": got[n]["du_range"][1]} for n, key, label, group in WHO], "results/history/marks2.json")
    old = m1["held"]["predictors"]
    dump(out, "history_kinds.json", [
        {"id": k, "label": label, "events": fresh["counts"][k], **{key: got[n]["by_kind"][k] for n, key, *_ in WHO}, "best": fresh["best_possible"][k],
         "round1_held": old["tuned model"]["by_kind"][k]} for k, label in H.KINDS.items()], "results/history/marks2.json and results/history/marks.json")
    real = {e.id: e for e in H.load_fresh(outcomes=True)}
    pct = lambda v: round(100 * (math.exp(v / 100) - 1), 2)  # noqa: E731  log points to percent
    num = lambda v: None if v is None or pd.isna(v) else round(float(v), 2)  # noqa: E731
    rows = []
    for r in pd.read_csv(SRC / "predictions2.csv").to_dict("records"):
        e, clip = real[r["event"]], lambda t, v: max(-H.CAPS[t], min(H.CAPS[t], v))
        rows.append({"id": e.id, "country": NAMES[e.country], "year": e.year, "kind": e.kind, "kind_label": H.KINDS[e.kind],
                     **{f"{t}_real": num(e.y[t]) for t in H.TARGETS},
                     **{f"{t}_model": num(clip(t, r[f"{t}_drift"] + r[f"{t}_round2"])) for t in H.TARGETS},
                     **{f"{t}_drift": num(clip(t, r[f"{t}_drift"])) for t in H.TARGETS}})
    dump(out, "history_events.json", rows, "results/history/predictions2.csv and history/outcomes_round2.csv")
    dump(out, "history_waves.json", [{"id": r["id"], "country": NAMES[r["country"]], "year": r["year"], "kind": r["kind"], "kind_label": W.KINDS[r["kind"]],
                                      "half": r["half"], "lead": pct(r["lead"]), **{f"{t}_{x}": pct(r[f"{t}_{x}"]) if t == "dj" else r[f"{t}_{x}"] for t in W.TARGETS for x in ("real", "model")}}
                                     for r in w["rows"]], "results/history/waves.json")
    label = {"tuned model": "Model", "model before tuning": "Model before tuning", "nothing happens": "Nothing happens",
             "every hour saved is a job lost": "Every hour saved is a job lost", "usual effect": "Usual effect", "straight line": "Straight line"}
    dump(out, "history_wave_marks.json", [
        {"id": n.replace(" ", "_"), "label": label[n], **{t: v[t]["mark"] for t in W.TARGETS}, "low": v["dj"]["range"][0], "high": v["dj"]["range"][1],
         **{f"dj_{k}": v["by_kind"][k] for k in W.KINDS}} for n, v in w["marks"]["held"].items()], "results/history/waves.json")
    used, lead = H.load_events(), m["fresh"]["leads"]
    held = [r for r in w["rows"] if r["half"] == "held"]

    def mean(k, c):  # the marks use log points; the page shows percent
        v = sum(r[c] for r in held if r["kind"] == k) / max(1, sum(r["kind"] == k for r in held))
        return pct(v) if c.startswith("dj") else v
    facts = [("events", "Unused events it was marked on", fresh["events"]), ("used", "Events used for tuning", len(used)),
             ("countries", "Countries", len({e.country for e in used} | {e.country for e in real.values()})),
             ("best", "Roughly the best mark anyone could get", fresh["best_possible"]["all"]),
             *[(f"lead_{k}_{s}", f"Lead over {n}, {x} end of the 90% range", lead[f"round-two model - {n}"][i]) for n, k in
               (("drift alone", "drift"), ("round-one model", "before"), ("straight line", "line"), ("usual effect", "usual")) for i, (s, x) in enumerate((("low", "low"), ("high", "high")))],
             ("war_low", "Mark for wars, low end of the 90% range", got["round-two model"]["kind_range"]["war"][0]),
             ("war_high", "The same, high end", got["round-two model"]["kind_range"]["war"][1]),
             ("nodrift", "Mark of the unchanged round-one model without drift", got["round-one model, no drift"]["mark"]),
             ("strict", "Mark on events that share no worldwide shock with a used one", m["strict"]["predictors"]["round-two model"]["mark"]),
             ("round1", "Round one: mark on its own held-back half", old["tuned model"]["mark"]),
             ("round1_du", "Round one: mark for unemployment", old["tuned model"]["by_target"]["du"]),
             ("miss_low", "Four in five real second-year results fall this far below the model's answer or less, points", m["misses"]["gdp1"]["p10"]),
             ("miss_high", "And this far above it or less, points", m["misses"]["gdp1"]["p90"]),
             ("haiku_named", "Round one: a small language model told country and year", p["marks"]["held"]["named"]["mark"]),
             ("haiku_disguised", "The same model with the events disguised", p["marks"]["held"]["disguised"]["mark"]),
             ("waves", "Past automation waves", len(w["rows"])), ("waves_held", "Automation waves held back", len(held)),
             ("wave_countries", "Countries with a wave", len({r["country"] for r in w["rows"]})),
             *[(f"{k}_{t}_{x}", f"{W.KINDS[k]}: average {what}, {who}", mean(k, f"{t}_{x}")) for k in W.KINDS
               for t, what in (("dj", "change in the sector's share of jobs, %"), ("du", "change in unemployment, points"), ("de", "change in the share of people with a job, points"))
               for x, who in (("real", "real"), ("model", "model"))]]
    dump(out, "history_facts.json", [{"metric": a, "label": b, "value": round(float(c), 2)} for a, b, c in facts], "results/history/")


if __name__ == "__main__":
    main(sys.argv[1])
