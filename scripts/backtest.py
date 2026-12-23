"""Mark the extended model on past events (rules: history/PROTOCOL.md).

    python scripts/backtest.py look              # the current model on the tuning half only, ~2 minutes
    python scripts/backtest.py tune              # tune on that half, writes history/tuned.json, ~25 minutes
    python scripts/backtest.py mark              # the held-back half, old and tuned model, ~10 minutes

``look`` and ``tune`` never touch the held-back events. ``mark`` writes results/history/.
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
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from econsim import Economy, history as H  # noqa: E402

KEEP = ("gdp_real", "unemployment", "price_level")
TUNED = ROOT / "history" / "tuned.json"
OUT = ROOT / "results" / "history"
WEIGHT = {"gdp0": 0.3, "gdp1": 0.3, "du": 0.2, "dpi": 0.2}  # in the tuning target; GDP counts most


def job(a):
    """One event and seed: the run without the shock and one run per variant of the shock."""
    e, seed, households, variants, structure = a
    quiet = Economy(H.scenario(e, seed, households, shocked=False, **structure)).run().dataframe()
    out = [{k: quiet[k].to_numpy() for k in KEEP}]
    for v in variants:
        d = Economy(H.scenario(e, seed, households, v, **structure)).run().dataframe()
        out.append({k: d[k].to_numpy() for k in KEEP})
    return out


def predict(ex, plan, seeds, households, structure=None):
    """plan: [(event, [strength variants])]. Returns, per event, one outcome per variant (seeds averaged first)."""
    jobs = [(e, s, households, vs, structure or {}) for e, vs in plan for s in seeds]
    res = list(ex.map(job, jobs, chunksize=1))
    out = []
    for i, (e, vs) in enumerate(plan):
        runs = res[i * len(seeds):(i + 1) * len(seeds)]
        mean = [{k: np.mean([r[j][k] for r in runs], 0) for k in KEEP} for j in range(len(vs) + 1)]
        out.append([H.outcome(m, mean[0], H.counted(v)) for m, v in zip(mean[1:], vs)])
    return out


def loss(events, pred, scale):
    """Average error relative to the size of the outcomes; every event counts the same within a target."""
    tot = 0.0
    for t, w in WEIGHT.items():
        e, a, _ = H.errors(events, pred, (t,))
        if len(e):
            tot += w * e.mean() / scale[t]
    return tot


def scales(events):
    return {t: H.errors(events, {e.id: {t: 0.0} for e in events}, (t,))[1].mean() for t in H.TARGETS}


def table(events, preds, title):
    print(f"\n{title}")
    rows = []
    for kind in ("ALL",) + tuple(H.KINDS):
        ev = [e for e in events if kind in ("ALL", e.kind)]
        r = {"kind": kind, "events": len(ev)}
        for n, p in preds.items():
            r[n] = H.mark(ev, p)
        rows.append(r)
    print(pd.DataFrame(rows).set_index("kind").round(1).to_string())
    print("other marks:", {n: {t: round(H.mark(events, p, (t,)), 1) for t in H.TARGETS} for n, p in preds.items()})


def rules(tune, events):
    return {n: {e.id: f(tune)(e) for e in events} for n, f in
            (("usual effect", H.usual_effect), ("straight line", H.straight_line))}


# ---------------------------------------------------------------- tuning
X = (0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
GRID = {
    "energy": [{"energy": round(0.6 * m, 4)} for m in X[:-1]],
    "export": [{"export": m} for m in X],
    "harvest": [{"harvest": 0.5 * m} for m in X],
    "disaster": [{"disaster": m} for m in X],
    "bank": [{"bank": m, "boom": b, "currency": c} for m in (1.0, 1.5, 2.0, 3.0) for b in (0.0, 0.5) for c in (0.0, 0.2, 0.4)],
    "war": [{"war": m, "war_after": f} for m in (0.125, 0.25, 0.5, 0.75, 1.0) for f in (0.25, 0.5, 1.0)],
    "pandemic": [{"pandemic": m, "travel": t, "adapted": f} for m in (0.5, 0.75, 1.0, 1.25) for t in (0.35, 0.7) for f in (0.1, 0.2, 0.35)],
}
PULL = 0.02  # penalty for doubling or halving a starting value
# settings of behaviour and institutions that may move, one step down and one step up
STEPS = [("behaviour", "hoarding", (0.3, 0.9)), ("behaviour", "caution", (0.5, 2.0)), ("behaviour", "smoothing", (0.4, 0.9)),
         ("macro", "invest_months", (12.0, 48.0)), ("macro", "debt_brake", (0.05, 0.25)), ("macro", "export_elasticity", (0.75, 2.5)),
         ("macro", "rate_inflation", (1.0, 2.5)), ("sim", "wage_phillips", (0.05, 0.2))]


def penalty(v):
    ref, p = H.STRENGTH, 0.0
    for k, x in v.items():
        p += PULL * (2 * abs(x - ref[k]) if k in ("boom", "currency") else np.log2(x / ref[k]) ** 2)
    return p


def fit_strength(ex, events, seeds, households, structure, scale):
    pred = predict(ex, [(e, GRID[e.kind]) for e in events], seeds, households, structure)
    best = {}
    for kind, grid in GRID.items():
        ix = [i for i, e in enumerate(events) if e.kind == kind]
        ev = [events[i] for i in ix]
        # each kind is judged against its own outcomes blended with the overall size, so quiet kinds do not vanish
        val = [loss(ev, {events[i].id: pred[i][j] for i in ix}, scale) + penalty(v) for j, v in enumerate(grid)]
        j = int(np.argmin(val))
        best.update(grid[j])
        print(f"  {kind:<9} {grid[j]}  loss {val[j]:.3f}  (start {val[[k for k, v in enumerate(grid) if penalty(v) < 1e-9][0]]:.3f}, "
              f"no effect {loss(ev, {e.id: dict.fromkeys(H.TARGETS, 0.0) for e in ev}, scale):.3f})", flush=True)
    return best


def tune(a, events):
    t0, scale, structure = time.time(), scales(events), {}
    seeds = list(range(a.first_seed, a.first_seed + a.seeds))
    with ProcessPoolExecutor(a.workers) as ex:
        def total(strength, st, use):
            p = predict(ex, [(e, [strength]) for e in events], use, a.households, st)
            return loss(events, {e.id: q[0] for e, q in zip(events, p)}, scale)
        print("strength of the shocks, first pass", flush=True)
        strength = fit_strength(ex, events, seeds, a.households, structure, scale)
        print(f"{time.time() - t0:.0f} s\nbehaviour and institutions, one at a time", flush=True)
        # each step is tried on one seed; what looks better must also win on two seeds not used so far
        fresh = [seeds[-1] + 1, seeds[-1] + 2]
        first, sure = total(strength, structure, seeds[:1]), total(strength, structure, fresh)
        print(f"start: {first:.4f} / {sure:.4f}", flush=True)
        for sec, name, options in STEPS:
            for v in options:
                st = {**structure, sec: {**structure.get(sec, {}), name: v}}
                new, note = total(strength, st, seeds[:1]), ""
                if new < first - 0.003:
                    again = total(strength, st, fresh)
                    note = f" / {again:.4f}"
                    if again < sure - 0.003:
                        first, sure, structure, note = new, again, st, note + "  kept"
                print(f"  {name} = {v}: {new:.4f}{note}", flush=True)
                if structure is st:
                    break
        if structure:
            print("strength of the shocks, second pass", flush=True)
            strength = fit_strength(ex, events, seeds, a.households, structure, scale)
    TUNED.write_text(json.dumps({"strength": strength, "structure": structure, "tuned_on": len(events), "seeds": a.seeds,
                                 "households": a.households}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {TUNED}  {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- marking
def summary(events, preds, ranges=True):
    """Everything worth reporting about a set of predictors on a set of events."""
    out = {}
    r = H.mark_range(events, preds) if ranges else None
    for n, p in preds.items():
        o, pairs = H.order_right(events, p)
        out[n] = {"mark": H.mark(events, p), "range": r and r["marks"][n],
                  "by_target": {t: H.mark(events, p, (t,)) for t in H.TARGETS},
                  "by_kind": {k: H.mark([e for e in events if e.kind == k], p) for k in H.KINDS},
                  "order": o, "order_range": H.order_range(events, p), "pairs": pairs, "swapped": H.swapped_mark(events, p),
                  "mean_error": {t: float(H.errors(events, p, (t,))[0].mean()) for t in H.TARGETS}}
    leads = {f"{a} - {b}": v for (a, b), v in r["leads"].items()} if r else None
    best = {"all": H.best_possible(events), **{k: H.best_possible([e for e in events if e.kind == k]) for k in H.KINDS}}
    return {"events": len(events), "best_possible": best, "predictors": out, "leads": leads}


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return round(float(o), 2) if isinstance(o, (float, np.floating)) else o


def mark(a, tune_half, held):
    t0, fit = time.time(), json.loads(TUNED.read_text(encoding="utf-8"))
    both, seeds = tune_half + held, range(a.first_seed, a.first_seed + a.seeds)
    with ProcessPoolExecutor(a.workers) as ex:
        if fit["structure"]:
            old = [q[0] for q in predict(ex, [(e, [{}]) for e in both], seeds, a.households)]
            new = [q[0] for q in predict(ex, [(e, [fit["strength"]]) for e in both], seeds, a.households, fit["structure"])]
        else:
            res = predict(ex, [(e, [{}, fit["strength"]]) for e in both], seeds, a.households)
            old, new = [q[0] for q in res], [q[1] for q in res]
    preds = {"model before tuning": {e.id: q for e, q in zip(both, old)}, "tuned model": {e.id: q for e, q in zip(both, new)},
             **rules(tune_half, both)}
    preds["model + line"] = H.blend(preds["tuned model"], preds["straight line"])
    res = {"held": summary(held, preds), "tuning": summary(tune_half, preds)}
    miss = {t: [ev.y[t] - preds["tuned model"][ev.id][t] for ev in held if ev.y[t] is not None] for t in H.TARGETS}
    res["misses"] = {t: dict(zip(("p10", "p25", "p50", "p75", "p90"), np.quantile(v, (.1, .25, .5, .75, .9)))) for t, v in miss.items()}
    res["run"] = {"seeds": a.seeds, "first_seed": a.first_seed, "households": a.households, **fit}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "marks.json").write_text(json.dumps(clean(res), indent=1) + "\n", encoding="utf-8", newline="\n")
    held_ids = {e.id for e in held}
    rows = [{"event": e.id, "kind": e.kind, "country": e.country, "year": e.year, "half": "held" if e.id in held_ids else "tuning",
             **{f"{t}_real": e.y[t] for t in H.TARGETS},
             **{f"{t}_{short}": p[e.id][t] for n, short in (("model before tuning", "old"), ("tuned model", "new"), ("straight line", "line"),
                                                            ("usual effect", "usual")) for p in (preds[n],) for t in H.TARGETS}} for e in both]
    pd.DataFrame(rows).round(2).to_csv(OUT / "predictions.csv", index=False, lineterminator="\n")
    table(tune_half, preds, "TUNING HALF")
    table(held, preds, "HELD-BACK HALF")
    for n, v in res["held"]["predictors"].items():
        print(f"{n:<20} mark {v['mark']:5.1f} {v['range']}  order right {v['order']:.0f}% {v['order_range']} of {v['pairs']} pairs  "
              f"swapped {v['swapped']:5.1f}")
    print("leads:", {k: v for k, v in res["held"]["leads"].items() if k.startswith(("tuned model -", "model + line -"))})
    print(f"wrote {OUT}  {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("look", "tune", "mark"))
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--first-seed", type=int)
    ap.add_argument("--households", type=int)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    a = ap.parse_args()
    dflt = {"look": (2, 0, 4000), "tune": (2, 0, 3000), "mark": (3, 100, 4000)}[a.what]
    a.seeds, a.first_seed, a.households = (d if v is None else v for v, d in zip((a.seeds, a.first_seed, a.households), dflt))
    events, held = H.split(H.load_events())
    if a.what == "tune":
        return tune(a, events)
    if a.what == "mark":
        return mark(a, events, held)
    if a.what == "look":
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            p = predict(ex, [(e, [{}]) for e in events], range(a.first_seed, a.first_seed + a.seeds), a.households)
        pred = {e.id: q[0] for e, q in zip(events, p)}
        table(events, {"model": pred, **rules(events, events)}, "TUNING HALF (the simple rules are fitted on these same events)")
        rows = [{"event": e.id, **{f"{t}_real": e.y[t] for t in H.TARGETS}, **{f"{t}_model": pred[e.id][t] for t in H.TARGETS}} for e in events]
        print(pd.DataFrame(rows).round(1).to_string())
        print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
