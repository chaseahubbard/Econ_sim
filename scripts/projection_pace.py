"""How long joblessness lasts in the AI projections, and whether it follows the pace of change or the level.

    python scripts/projection_pace.py            # with shortages
    python scripts/projection_pace.py none       # the first projections, without any

Looked at only AFTER the results were known (they showed joblessness rising and falling back), so it describes the
runs and tests nothing planned. Needs the yearly results in ``parts``; writes pace.json next to them.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from econsim import futures as U  # noqa: E402

SRC, START = ROOT / "results" / "projections" / ("no_shortages" if sys.argv[1:] == ["none"] else ""), 2022
PACES, SHARES = ((0, 5), (5, 15), (15, 30), (30, 101)), ((20, 60), (60, 101))


def main() -> None:
    runs = {}
    for p in sorted((SRC / "parts").glob("*.json")):
        runs.update(json.loads(p.read_text(encoding="utf-8")))
    with open(SRC / "futures.csv", encoding="utf-8", newline="") as fh:
        group = {r["id"]: r["group"] for r in csv.DictReader(fh)}
    col = {m: i for i, m in enumerate(U.MEASURES)}
    smooth = lambda a: np.convolve(a, np.ones(3) / 3, "same")  # three-year averages, as everywhere else
    peaks, years = {g: [] for g in U.GROUPS}, []
    for k, g in group.items():
        a = np.array(runs[k], float)
        out, ai = (100 * smooth(a[:, col[m]]) for m in ("no_job", "ai_share"))
        at = lambda s, y: s[y - START]
        span = range(2027, 2046)
        top = max(span, key=lambda y: at(out, y))
        fastest = max(span, key=lambda y: at(ai, y) - at(ai, y - 1))
        peaks[g].append((top, at(out, top), at(out, 2045), fastest))
        years += [(at(out, y), at(ai, y), at(ai, y) - at(ai, y - 3)) for y in range(2029, 2046)]
    years, doc = np.array(years), {"groups": {}, "pace": []}
    for g, rows in peaks.items():
        v = np.array(rows, float)
        doc["groups"][g] = {"peak_year": float(np.median(v[:, 0])), "peak_out_of_work": round(float(np.median(v[:, 1])), 1),
                            "out_of_work_2045": round(float(np.median(v[:, 2])), 1), "fastest_ai_year": float(np.median(v[:, 3])),
                            "peak_above_25": round(float(np.mean(v[:, 1] > 25)), 3)}
    doc["all_peak_above_25"] = round(sum(U.ODDS[g] * doc["groups"][g]["peak_above_25"] for g in U.GROUPS), 3)
    for a, b in SHARES:
        for lo, hi in PACES:
            v = years[(years[:, 1] >= a) & (years[:, 1] < b) & (years[:, 2] >= lo) & (years[:, 2] < hi), 0]
            doc["pace"].append({"ai_share_from": a, "ai_share_to": min(b, 100), "rise_from": lo, "rise_to": min(hi, 100), "out_of_work": round(float(np.median(v)), 1), "future_years": len(v)})
    (SRC / "pace.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
