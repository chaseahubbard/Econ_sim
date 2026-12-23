"""Which shortage holds AI back most? The same futures with one kind of shortage at a time.

    python scripts/which_shortage.py            # about 8 minutes on 6 workers; needs all three sets of scripts/project.py
    python scripts/which_shortage.py --summary

Every future is compared with itself: without any shortage, with computers as the only limit, with one more, and with all of them.
Also compares all 330 futures between the three sets of ``scripts/project.py`` (``compared.csv``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import project as P
from econsim import futures as U

OUT = P.OUT / "one_at_a_time"
EACH = 36  # futures per group
KINDS = tuple(U.SINGLE)


def chosen() -> list[dict]:
    futures, _ = P.plan(P.PER_GROUP, P.WITHOUT, "lasting")
    return [f for g in U.GROUPS for f in [x for x in futures if x["group"] == g][:EACH]]


def load(parts: Path, households: int) -> dict:
    done = {}
    for p in sorted(parts.glob(f"*_{households}.json")):
        done.update(json.loads(p.read_text()))
    return done


def compare(households: int) -> list[dict]:
    """What lasting shortages change, and what sudden ones add: average difference over the same futures, with its standard error."""
    futures, base = P.plan(P.PER_GROUP, P.WITHOUT, "lasting")
    group, rows = np.array([f["group"] for f in futures]), []
    sets = {k: load(d / "parts", households) for k, d in P.SETS.items()}
    x = {k: [P.tidy([[y[:len(U.MEASURES)] for y in r[f["id"]]] for f in some]) for some in (futures, base)] for k, r in sets.items()}
    for new, old in (("lasting", "none"), ("sudden", "lasting")):
        for y in P.HORIZONS:
            for m in ("gdp", "unemployment", "no_job", "low40"):
                d, b = (x[new][i][m][:, y - U.FIRST_YEAR] - x[old][i][m][:, y - U.FIRST_YEAR] for i in (0, 1))
                mean, se = ({g: f(d[group == g]) for g in U.GROUPS} for f in (np.mean, lambda v: v.std(ddof=1) / len(v) ** 0.5))
                out = {**{g: (mean[g], se[g]) for g in U.GROUPS}, "all": (sum(U.ODDS[g] * mean[g] for g in mean), sum((U.ODDS[g] * se[g]) ** 2 for g in se) ** 0.5),
                       "without AI": (b.mean(), b.std(ddof=1) / len(b) ** 0.5)}
                for g, (a, e) in out.items():
                    a, e = (100 * np.expm1(a / 100), e * np.exp(a / 100)) if m in P.AMOUNTS else (a, e)
                    rows.append({"year": y, "change": f"{new} against {old}", "group": g, "measure": m, "difference": round(float(a), 2), "standard_error": round(float(e), 2)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--households", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    pick = chosen()
    if not a.summary:
        (OUT / "parts").mkdir(parents=True, exist_ok=True)
        P.simulate([{**U.only(f, k), "id": f"{f['id']}-{k}"} for k in KINDS for f in pick], [], a.households, a.workers, OUT / "parts")
    one = load(OUT / "parts", a.households)
    runs = {"none": load(P.SETS["none"] / "parts", a.households), **{k: {f["id"]: one[f"{f['id']}-{k}"] for f in pick} for k in KINDS},
            "all": load(P.OUT / "parts", a.households)}
    rows = []
    x = {k: P.tidy([[y[:len(U.MEASURES)] for y in r[f["id"]]] for f in pick]) for k, r in runs.items()}
    group, now = np.array([f["group"] for f in pick]), U.TODAY - U.FIRST_YEAR
    for y in P.HORIZONS:
        i = y - U.FIRST_YEAR
        for g in U.GROUPS:
            on = group == g
            for k in runs:
                grow = {m: 100 * (np.exp((x[k][m][on, i] - x[k][m][on, now]) / 100 / (y - U.TODAY)) - 1) for m in ("gdp", "pay", "low40")}
                lost = (x[k]["gdp"] - x["none"]["gdp"])[on, i]
                rows.append({"year": y, "group": g, "shortage": k, **{f"{m}_growth": round(float(np.median(v)), 2) for m, v in grow.items()},
                             "gdp_against_none": round(100 * float(np.expm1(np.median(lost) / 100)), 1), "standard_error": round(1.25 * float(lost.std(ddof=1) / on.sum() ** 0.5), 1),
                             **{m: round(float(np.median(x[k][m][on, i])), 1) for m in ("no_job", "ai_share", "labour_share")}})
    P.save(OUT / "summary.csv", rows)
    both = compare(a.households)
    P.save(P.OUT / "compared.csv", both)
    for r in rows:
        print("{year} {group:9s} {shortage:10s} growth {gdp_growth:5.1f}  GDP {gdp_against_none:6.1f}% (+-{standard_error})  out of work {no_job:5.1f}  AI does {ai_share:5.1f}  pay {pay_growth:5.1f}  poorest {low40_growth:5.1f}".format(**r))
    for r in both:
        print("{year} {change:24s} {group:10s} {measure:12s} {difference:7.1f} (+-{standard_error:.1f})".format(**r))


if __name__ == "__main__":
    sys.exit(main())
