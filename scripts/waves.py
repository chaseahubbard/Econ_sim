"""Test the model on past waves of automation (rules: history/PROTOCOL.md, section "Past automation").

    python scripts/waves.py look     # tuning half, the model as it is, ~3 minutes
    python scripts/waves.py tune     # price of machines and foreign demand, tuning half only, ~7 minutes
    python scripts/waves.py mark     # once, on the held-back half, writes results/history/waves.json, ~10 minutes
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from econsim import history as H, waves as W  # noqa: E402

TUNED = ROOT / "history" / "tuned_waves.json"
OUT = ROOT / "results" / "history" / "waves.json"
GRID = [{"cost": c, "abroad": a} for c in (0.5, 0.3, 0.8) for a in (0.0, 2.0, 4.0)]  # the default comes first: a change must beat it


def job(a):
    return W.run(*a)


def country(a):
    """One wave and seed: the country without the wave, then with it under each setting (they share one warm-up)."""
    kind, lead, unemp, seed, households, options = a
    return [W.run(kind, 0.0, unemp, seed, households)] + [W.run(kind, lead, unemp, seed, households, g) for g in options]


def predict(ex, waves, seeds, households, options, counted=1.0):
    """One dictionary of answers per setting in ``options``."""
    jobs = [(w.kind, w.lead, w.x["unemp"], s, households, options) for w in waves for s in seeds]
    r = np.array(list(ex.map(country, jobs))).reshape(len(waves), len(seeds), len(options) + 1, 4).mean(1)
    return [{w.id: W.outcome(q[n + 1], q[0], counted) for w, q in zip(waves, r)} for n in range(len(options))]


def show(waves, preds, title):
    print(f"\n{title} ({len(waves)} waves)")
    for n, p in preds.items():
        by = "  ".join(f"{k} {W.mark([w for w in waves if w.kind == k], p):6.1f} (mean {np.mean([p[w.id]['dj'] for w in waves if w.kind == k]):5.1f})" for k in W.KINDS)
        print(f"  {n:<32} jobs {W.mark(waves, p):6.1f}  {by}  unemployment {W.mark(waves, p, 'du'):6.1f}  people with a job {W.mark(waves, p, 'de'):6.1f}")
    print("  real means:", {k: {t: round(float(np.mean([w.y[t] for w in waves if w.kind == k])), 1) for t in W.TARGETS} for k in W.KINDS})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("look", "tune", "mark"))
    ap.add_argument("--seeds", type=int, help="default 2, for tune 6, for mark 4")
    ap.add_argument("--first-seed", type=int, help="default 0, for tune 10, for mark 300")
    ap.add_argument("--households", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    a = ap.parse_args()
    a.seeds = a.seeds or {"tune": 6, "mark": 4}.get(a.what, 2)
    a.first_seed = {"tune": 10, "mark": 300}.get(a.what, 0) if a.first_seed is None else a.first_seed
    t0, tune, seeds = time.time(), W.load_waves("tune"), range(a.first_seed, a.first_seed + a.seeds)
    rules = {n: {w.id: f(w) for w in tune} for n, f in W.rules(tune).items()}
    two = ROOT / "history" / "tuned2.json"
    counted = H.counted(json.loads(two.read_text(encoding="utf-8"))["strength"]) if two.exists() else 1.0
    with ProcessPoolExecutor(a.workers) as ex:
        if a.what == "look":
            show(tune, {"model": predict(ex, tune, seeds, a.households, [{}], counted)[0], **rules}, "TUNING HALF")
        elif a.what == "tune":
            # the answer hardly depends on the country, so the search runs a few sizes and reads off the rest in between
            sizes = (20.0, 35.0, 50.0)
            jobs = [(k, lead, None, s, a.households, g) for k in W.KINDS for g in GRID for lead in sizes for s in seeds]
            base = [(k, 0.0, None, s, a.households) for k in W.KINDS for s in seeds]
            r = list(ex.map(job, base + jobs))
            still = np.array(r[:len(base)]).reshape(2, len(seeds), 4)
            quiet = dict(zip(W.KINDS, still.mean(1)))
            each = np.array(r[len(base):]).reshape(2, len(GRID), len(sizes), len(seeds), 4)
            got = each.mean(3)
            # how far the sector's jobs still depend on luck, at +35: standard error over the seeds
            luck = np.std(100 * np.log(each[:, :, 1, :, 0] / still[:, None, :, 0]), axis=2, ddof=1) / np.sqrt(len(seeds))
            best = None
            for j, g in enumerate(GRID):
                line = {k: [W.outcome(got[i, j, n], quiet[k], counted) for n in range(len(sizes))] for i, k in enumerate(W.KINDS)}
                p = {w.id: {t: float(np.interp(w.lead, (0.0,) + sizes, [0.0] + [q[t] for q in line[w.kind]])) for t in W.TARGETS} for w in tune}
                m = W.mark(tune, p)
                print(f"  {g}  jobs mark {m:6.1f}  at +35: " + "  ".join(f"{k} {line[k][1]['dj']:6.1f} ±{luck[i, j]:.1f}, unemployment {line[k][1]['du']:5.2f}" for i, k in enumerate(W.KINDS)), flush=True)
                if best is None or m > best[0] + 1.0:  # a change must earn its keep
                    best = (m, g)
            TUNED.write_text(json.dumps({"settings": best[1], "tuned_on": len(tune), "mark_on_tuning_half": round(best[0], 1)}, indent=1) + "\n",
                             encoding="utf-8", newline="\n")
            show(tune, rules, "TUNING HALF")
            print("chosen", best)
        else:
            fit = json.loads(TUNED.read_text(encoding="utf-8"))["settings"]
            held = W.load_waves("held")
            both = tune + held
            before, tuned = predict(ex, both, seeds, a.households, [{}, fit], counted)
            preds = {"model before tuning": before, "tuned model": tuned,
                     **{n: {w.id: f(w) for w in both} for n, f in W.rules(tune).items()}}
            show(tune, preds, "TUNING HALF")
            show(held, preds, "HELD-BACK HALF")
            res = {"settings": fit, "counted": counted, "waves": {"tune": len(tune), "held": len(held)},
                   "marks": {half: {n: {t: {"mark": round(W.mark(ws, p, t), 1), "range": W.mark_range(ws, p, t)} for t in W.TARGETS}
                                    | {"by_kind": {k: round(W.mark([w for w in ws if w.kind == k], p), 1) for k in W.KINDS}} for n, p in preds.items()}
                             for half, ws in (("tune", tune), ("held", held))},
                   "means": {half: {k: {**{f"real_{t}": round(float(np.mean([w.y[t] for w in ws if w.kind == k])), 2) for t in W.TARGETS},
                                        **{f"model_{t}": round(float(np.mean([preds["tuned model"][w.id][t] for w in ws if w.kind == k])), 2) for t in W.TARGETS}}
                                    for k in W.KINDS} for half, ws in (("tune", tune), ("held", held))},
                   "rows": [{"id": w.id, "kind": w.kind, "country": w.country, "year": w.year, "half": w.half, "lead": w.lead,
                             **{f"{t}_real": w.y[t] for t in W.TARGETS}, **{f"{t}_model": round(preds["tuned model"][w.id][t], 2) for t in W.TARGETS}} for w in both]}
            OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
            print("ranges, held-back half:", {n: v["dj"]["range"] for n, v in res["marks"]["held"].items()})
            print(f"wrote {OUT}")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
