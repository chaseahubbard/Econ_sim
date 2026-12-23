"""Write the AI projections as small JSON files for the results page.

    python scripts/export_projections.py <out_dir>
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from econsim import futures as U  # noqa: E402

SRC, SELF = ROOT / "results" / "projections", "scripts/export_projections.py"
AMOUNTS = ("gdp", "pay", "low40")
SHOWN = ("gdp", "unemployment", "no_job", "pay", "low40", "labour_share", "ai_share", "top10_income")
GROUP = {"all": "All, weighted by economists' odds", "slow": "Slow AI", "moderate": "Moderate AI", "rapid": "Rapid AI"}
PRICES = ("energy_scarcity", "material_scarcity", "land_scarcity", "compute_scarcity")  # multiples; everything else is a share
ALONE = {"none": "No shortages", "computing": "Computers only", "power": "Power", "materials": "Raw materials", "land": "Land", "building": "Building", "all": "All together"}
VIEW = {"model": "model", "with past errors": "errors"}


def dump(out: Path, name: str, rows: list, inputs: str) -> None:
    doc = {"rows": rows, "meta": [{"inputs": inputs, "code": SELF}]}
    (out / name).write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"{name}: {len(rows)} rows")


def read(name: str, folder: Path = SRC) -> list[dict]:
    with open(folder / name, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main(out) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s = json.loads((SRC / "summary.json").read_text(encoding="utf-8"))
    bands, wide = [], {}
    # with shortages first; the same futures without any have ids that start with "none-"
    for b, short in [(b, "with") for b in read("bands.csv")] + [(b, "none") for b in read("bands.csv", SRC / "no_shortages")]:
        if b["measure"] not in SHOWN:
            continue
        pre = "" if short == "with" else "none-"
        year, view = int(b["year"]), VIEW[b["view"]]
        p = {k: float(b[k]) for k in ("p10", "p25", "p50", "p75", "p90")}
        if b["measure"] in AMOUNTS:  # the chart shows levels, 2026 = 100
            level = {k: round(100 * (1 + v / 100) ** (year - U.TODAY), 1) for k, v in p.items()}
        else:
            level = {k: round(v, 3) for k, v in p.items()}
        bands.append({"id": f"{pre}{b['group']}-{view}-{b['measure']}-{year}", "shortages": short, "group": b["group"], "view": view, "measure": b["measure"], "year": year, **level})
        if year in (2036, 2046):
            row = wide.setdefault((short, b["group"], view, year), {"id": f"{pre}{b['group']}-{view}-{year}", "shortages": short, "group": b["group"], "group_label": GROUP[b["group"]], "view": view, "year": year})
            row.update({b["measure"]: round(p["p50"], 4), f"{b['measure']}_low": round(p["p10"], 4), f"{b['measure']}_high": round(p["p90"], 4)})
    both = "results/projections/bands.csv, results/projections/no_shortages/bands.csv"
    dump(out, "projection_bands.json", bands, both)
    dump(out, "projection_table.json", list(wide.values()), both)
    dump(out, "projection_scarcity.json", [{"id": f"{b['group']}-{b['measure']}-{b['year']}", "group": b["group"], "measure": b["measure"], "year": int(b["year"]),
                                            **{k: round(float(b[k]) * (1 if b["measure"] in PRICES else 100), 3) for k in ("p10", "p25", "p50", "p75", "p90")}}
                                           for b in read("scarcity.csv")], "results/projections/scarcity.csv")
    alone = read("summary.csv", SRC / "one_at_a_time")
    dump(out, "projection_which.json", [{"id": f"{b['group']}-{b['shortage']}-{b['year']}", "group": b["group"], "shortage": b["shortage"], "label": ALONE[b["shortage"]], "year": int(b["year"]),
                                         **{k: float(v) for k, v in b.items() if k not in ("group", "shortage", "year")}} for b in alone], "results/projections/one_at_a_time/summary.csv")

    rows = []
    for r in read("futures.csv"):
        year = int(r["year"])
        if year not in (2036, 2046):
            continue
        h = year - U.TODAY
        yearly = lambda k: round(100 * ((2.718281828459045 ** (float(r[k]) / 100)) ** (1 / h) - 1), 2)  # log points since 2026 -> % a year
        rows.append({"id": f"{r['id']}-{year}", "group": r["group"], "year": year, **{k: round(float(r[k]), 4) for k in (*U.INPUTS, *U.SHORTAGE_INPUTS)},
                     "could_do": round(100 * float(r[f"could_do_{year}"]), 1), **{f"o_{k}": yearly(k) if k in AMOUNTS else round(float(r[k]), 2) for k in SHOWN}})
    dump(out, "projection_futures.json", rows, "results/projections/futures.csv")
    dump(out, "projection_drivers.json", [{"id": f"{d['measure']}-{d['year']}-{d['input']}", **d, "year": int(d["year"]), "strength": float(d["strength"])}
                                          for d in read("drivers.csv")], "results/projections/drivers.csv")

    c = json.loads((SRC / "band_check.json").read_text(encoding="utf-8"))
    raw, final = c["stretched 1"], c[f"stretched {U.WIDER:g}"]
    n = s["normal"]
    facts = [("futures", "Futures", s["futures"]), ("without", "Runs without AI", s["without_ai"]), ("thrown_out", "Futures thrown out because they do not fit 2026", len(s["thrown_out"])),
             ("households", "Households in each run", s["households"]), ("inputs", "Inputs drawn for every future", len(U.INPUTS) + len(U.SHORTAGE_INPUTS)),
             *[(f"odds_{g}", f"Odds of {GROUP[g].lower()}, %", 100 * o) for g, o in s["odds"].items()],
             ("normal_growth", "Growth per person without AI, % a year", n["gdp"]["2036"]), ("normal_unemployment", "Unemployment without AI in 2036, %", n["unemployment"]["2036"]),
             ("scale_gdp", "Real effect on GDP for each 100 the model says, average over kinds of past event", 100 * s["scales"]["gdp"]["average"]),
             ("scale_unemployment", "The same for unemployment", 100 * s["scales"]["unemployment"]["average"]),
             ("held_raw", "Past GDP results inside the 80% band before stretching, %", 100 * raw["gdp1"]["all"][0]), ("held", "The same after stretching, %", 100 * final["gdp1"]["all"][0]),
             ("held_du_raw", "Past unemployment results inside the band before stretching, %", 100 * raw["du"]["all"][0]), ("held_du", "The same after stretching, %", 100 * final["du"]["all"][0])]
    for k, v in s["risk"].items():
        g, y = k.split()
        short = {"model: unemployment above 10%": "u10", "with past errors: unemployment above 10%": "u10e", "without AI, ordinary ups and downs only: unemployment above 10%": "u10n",
                 "model: more than a quarter out of work": "nojob25", "model: average pay lower than without AI": "pay_less",
                 "model: poorest 40% can buy less than without AI": "low40_less", "model: poorest 40% can buy less than in 2026": "low40_fall"}
        facts += [(f"{short[a]}_{g}_{y}", f"{GROUP[g]}, {y}: share of futures, {a}, %", 100 * b) for a, b in v.items()]
    pace = json.loads((SRC / "pace.json").read_text(encoding="utf-8"))
    at = {(r["ai_share_from"], r["rise_from"]): r["out_of_work"] for r in pace["pace"]}
    facts += [("pace_steady", "Out of work where AI does over 60% of all work and its share rose by under 5 points in three years, %", at[60, 0]),
              ("pace_fast", "The same where it rose by 30 points or more, %", at[60, 30]),
              *[(f"peak_year_{g}", f"{GROUP[g]}: year in which most people are out of work, middle case", v["peak_year"]) for g, v in pace["groups"].items()]]
    before = json.loads((SRC / "no_shortages" / "summary.json").read_text(encoding="utf-8"))
    for g in (*U.GROUPS, "all"):
        for y in ("2036", "2046"):
            facts.append((f"none_low40_less_{g}_{y}", f"{GROUP[g]}, {y}: share of futures without shortages, model: poorest 40% can buy less than without AI, %",
                          100 * before["risk"][f"{g} {y}"]["model: poorest 40% can buy less than without AI"]))
            facts.append((f"none_nojob25_{g}_{y}", f"{GROUP[g]}, {y}: share of futures without shortages, model: more than a quarter out of work, %",
                          100 * before["risk"][f"{g} {y}"]["model: more than a quarter out of work"]))
    unit = {"gdp": "GDP, %", "unemployment": "unemployment, points", "no_job": "everyone out of work, points", "low40": "spending of the poorest 40%, %"}
    for r in read("compared.csv"):
        if r["group"] in ("all", "without AI"):
            facts.append((f"{'sudden' if r['change'].startswith('sudden') else 'lasting'}_{r['measure']}_{r['group'].replace('without AI', 'noai')}_{r['year']}",
                          f"{GROUP.get(r['group'], 'Without AI')}, {r['year']}: {r['change'].replace('against', 'shortages against')}, average change in {unit[r['measure']]}", float(r["difference"])))
    facts.append(("none_normal_growth", "Growth per person without AI and without shortages, % a year", before["normal"]["gdp"]["2036"]))
    dump(out, "projection_facts.json", [{"metric": a, "label": b, "value": round(float(v), 2)} for a, b, v in facts], "results/projections/")


if __name__ == "__main__":
    main(sys.argv[1])
