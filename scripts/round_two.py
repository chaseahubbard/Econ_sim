"""Round two of the history test (rules: second half of history/PROTOCOL.md).

    python scripts/round_two.py tune      # on the 156 used events, writes history/tuned2.json, ~20 minutes
    python scripts/round_two.py mark      # once, on the 406 unused events, writes results/history/marks2.json, ~35 minutes
    python scripts/round_two.py score     # mark the saved predictions again, seconds

Only ``mark`` and ``score`` open the outcomes of the unused events, after the predictions are saved.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as B  # noqa: E402  (sets one thread per process before NumPy is loaded)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

H = B.H
TUNED2 = B.ROOT / "history" / "tuned2.json"
X = (0.125, 0.25, 0.5, 0.75, 1.0, 1.5)
# searched one row after the other; each row starts from the best of the rows before
GRID = {
    "energy": [[{"energy": round(0.6 * m, 4)} for m in X]],
    "export": [[{"export": m} for m in X]],
    "harvest": [[{"harvest": 0.5 * m} for m in X]],
    "disaster": [[{"disaster": m} for m in X]],
    "bank": [[{"bank": m, "bank_start": s} for m in (0.75, 1.0, 1.5, 2.0) for s in (0, 3, 6)],
             [{"boom": b, "currency": c} for b in (0.0, 0.5) for c in (0.0, 0.2, 0.4)]],
    "war": [[{"war": m, "war_power": q} for m in (0.25, 0.5, 0.75, 1.0) for q in (0.5, 0.75, 1.0)],
            [{"war_scar": s, "war_short": q} for s in (0.0, 0.05, 0.25) for q in (0.25, 0.5, 1.0)],
            [{"war_start": s, "war_after": f} for s in (0, 3, 6) for f in (0.5, 1.0)]],
    "pandemic": [[{"pandemic": m, "adapted": f} for m in (0.5, 0.75, 1.0) for f in (0.1, 0.2, 0.35)],
                 [{"travel": t} for t in (0.175, 0.35, 0.7)]],
}
UNSEEN = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8)
# round one already tried the other settings; these two came closest then
STEPS = [("behaviour", "smoothing", (0.9,)), ("macro", "debt_brake", (0.25,))]


def pull(v, ref):
    """Small penalty for moving away from the round-one setting, so that weak evidence changes little."""
    p = 0.0
    for k, x in v.items():
        a, b = x, ref[k]
        p += B.PULL * (np.log2(a / b) ** 2 if a > 0 and b > 0 and k not in ("war_start", "bank_start", "boom", "currency")
                       else abs(a - b) / 6 if k.endswith("_start") else 2 * abs(a - b))
    return p


def recount(events, preds, unseen):
    """Unemployment if a share ``unseen`` of its rise never reaches the figures (predictions made with all of it seen)."""
    return {e.id: {**preds[e.id], "du": preds[e.id]["du"] * H.counted({"unseen": unseen})} for e in events}


def tune(a):
    t0, events = time.time(), H.load_events()
    base = {e.id: f(e) for f in (H.drift(),) for e in events}
    scale = B.scales(events)
    r1 = json.loads(B.TUNED.read_text(encoding="utf-8"))
    ref = {**H.STRENGTH, **r1["strength"], "unseen": 0.5}  # about what the used events showed before any fitting (PROTOCOL.md)
    halves = [set(e.id for e in h) for h in H.split(events)]
    log = {}

    def loss(ev, eff):
        return B.loss(ev, H.add(eff, base), scale)

    with ProcessPoolExecutor(a.workers) as ex:
        def run(st, strength, use, ev=events):
            p = B.predict(ex, [(e, [strength]) for e in ev], use, a.households, st)
            return {e.id: q[0] for e, q in zip(ev, p)}

        def raw(strength):
            return {**strength, "unseen": 0.0}

        def fit(st, strength):
            """Best strengths for every kind; also what each round-one half alone would have picked (for an honest check)."""
            best, picks = dict(strength), [dict(strength), dict(strength)]
            for row in range(max(len(g) for g in GRID.values())):
                plan = [(e, [{**best, **v} for v in GRID[e.kind][row]]) for e in events if len(GRID[e.kind]) > row]
                res = B.predict(ex, plan, range(a.first_seed, a.first_seed + a.seeds), a.households, st)
                start = dict(best)
                for kind, rows in GRID.items():
                    if len(rows) <= row:
                        continue
                    ev = [(e, r) for (e, _), r in zip(plan, res) if e.kind == kind]

                    def pick(keep):
                        use = [(e, r) for e, r in ev if keep(e)]
                        val = [loss([e for e, _ in use], {e.id: r[j] for e, r in use}) + pull(v, ref) for j, v in enumerate(rows[row])]
                        return rows[row][int(np.argmin(val))], min(val)
                    v, val = pick(lambda e: True)
                    best.update(v)
                    for h, p in zip(halves, picks):
                        p.update(pick(lambda e: e.id in h)[0])
                    none = loss([e for e, _ in ev], {e.id: dict.fromkeys(H.TARGETS, 0.0) for e, _ in ev})
                    print(f"  {kind:<9} {v}  loss {val:.3f} (drift alone {none:.3f}; before {({k: start[k] for k in v})})", flush=True)
            return best, picks

        structure = r1["structure"]
        print(f"strengths, first pass", flush=True)
        strength, _ = fit(structure, ref)
        print(f"{time.time() - t0:.0f} s\nbehaviour, one at a time (first seed / two fresh seeds)", flush=True)
        s1, s2 = [a.first_seed], [a.first_seed + 10, a.first_seed + 11]

        def unseen_best(eff):
            val = {o: loss(events, recount(events, eff, o)) + B.PULL * o for o in UNSEEN}
            o = min(val, key=val.get)
            return o, val[o]
        first, sure = run(structure, raw(strength), s1), run(structure, raw(strength), s2)
        (unseen, l1), l2 = unseen_best(first), unseen_best(sure)[1]
        print(f"  start: {l1:.4f} / {l2:.4f}  unseen {unseen}", flush=True)
        for sec, name, options in STEPS:
            for v in options:
                st = {**structure, sec: {**structure.get(sec, {}), name: v}}
                eff = run(st, raw(strength), s1)
                o, n1 = unseen_best(eff)
                note = ""
                if n1 < l1 - 0.003:
                    n2 = unseen_best(run(st, raw(strength), s2))[1]
                    note = f" / {n2:.4f}"
                    if n2 < l2 - 0.003:
                        structure, l1, l2, unseen, note = st, n1, n2, o, note + "  kept"
                print(f"  {name} = {v}: {n1:.4f}{note}", flush=True)
                if structure is st:
                    break
        print(f"{time.time() - t0:.0f} s\nstrengths, second pass", flush=True)
        strength["unseen"] = unseen
        strength, picks = fit(structure, strength)
        # honest check: settings picked on one round-one half, marked on the other, fresh seeds
        names = {}
        for i, (p, h) in enumerate(zip(picks, halves)):
            other = [e for e in events if e.id not in h]
            names.update(run(structure, raw(p), s2, other))
        final = run(structure, raw(strength), s2)
        unseen = unseen_best(final)[0]
    strength["unseen"] = unseen
    old = {r["event"]: {t: r[f"{t}_new"] for t in H.TARGETS} for r in pd.read_csv(B.OUT / "predictions.csv").to_dict("records")}
    old = {e.id: old[e.id] for e in events}
    preds = {"round-one model": old, "tuned on all": recount(events, final, unseen), "tuned on the other half": recount(events, names, unseen)}
    table = {n: H.add(p, base) for n, p in preds.items()}
    table["drift alone"] = base
    for title, h in (("ALL USED EVENTS", events),):
        B.table(h, table, title)
    log["check"] = {n: {**{t: H.mark(events, p, (t,)) for t in H.TARGETS}, "gdp": H.mark(events, p)} for n, p in table.items()}
    TUNED2.write_text(json.dumps({"strength": strength, "structure": structure, "tuned_on": len(events), "seeds": a.seeds,
                                  "households": a.households, "check_on_used_events": B.clean(log["check"])}, indent=1) + "\n",
                      encoding="utf-8", newline="\n")
    print(json.dumps(strength), json.dumps(structure), f"\nwrote {TUNED2}  {time.time() - t0:.0f} s")



# ---------------------------------------------------------------- marking
SHARED = {"energy", "pandemic"}  # kinds where every event shares its worldwide shock with an event used for tuning


def summary(events, preds, effects):
    w = H.weights(events)
    r = H.mark_range(events, preds, w=w)
    plain = H.mark_range(events, preds)
    out = {}
    for n, p in preds.items():
        o, pairs = H.order_right(events, effects.get(n, p))
        out[n] = {"mark": H.mark(events, p, w=w), "range": r["marks"][n], "plain_mark": H.mark(events, p), "plain_range": plain["marks"][n],
                  "by_target": {t: H.mark(events, p, (t,), w) for t in H.TARGETS},
                  "by_kind": {k: H.mark([e for e in events if e.kind == k], p) for k in H.KINDS if any(e.kind == k for e in events)},
                  "du_range": H.mark_range(events, {n: p}, ("du",), w=w)["marks"][n],
                  "order": o, "order_range": H.order_range(events, effects.get(n, p)), "pairs": pairs,  # the shock part only
                  "order_full": H.order_right(events, p)[0], "order_full_range": H.order_range(events, p),  # with drift
                  "kind_range": {k: H.mark_range([e for e in events if e.kind == k], {n: p})["marks"][n] for k in H.KINDS if any(e.kind == k for e in events)}}
    main = "round-two model"
    q = H.QUIET_DRIFT
    return {"events": len(events), "counts": {k: sum(e.kind == k for e in events) for k in H.KINDS},
            "best_possible": {"all": H.best_possible(events, w, q), **{k: H.best_possible([e for e in events if e.kind == k], None, q) for k in H.KINDS}},
            "predictors": out, "leads": {f"{main} - {b}": r["leads"][main, b] for b in preds if b != main},
            "plain_leads": {f"{main} - {b}": plain["leads"][main, b] for b in preds if b != main}}


def mark(a):
    t0, used = time.time(), H.load_events()
    r1, r2 = (json.loads(f.read_text(encoding="utf-8")) for f in (B.TUNED, TUNED2))
    fresh, seeds = H.load_fresh(), range(a.first_seed, a.first_seed + a.seeds)
    with ProcessPoolExecutor(a.workers) as ex:  # predictions first, outcomes unread
        model = [{e.id: q[0] for e, q in zip(fresh, B.predict(ex, [(e, [r["strength"]]) for e in fresh], seeds, a.households, r["structure"]))}
                 for r in (r1, r2)]
    d = H.drift()
    rows = [{"event": e.id, "kind": e.kind, "country": e.country, "year": e.year, **{f"{t}_drift": d(e)[t] for t in H.TARGETS},
             **{f"{t}_{n}": m[e.id][t] for n, m in zip(("round1", "round2"), model) for t in H.TARGETS}} for e in fresh]
    pd.DataFrame(rows).round(3).to_csv(B.OUT / "predictions2.csv", index=False, lineterminator="\n")
    print(f"predictions saved, {time.time() - t0:.0f} s", flush=True)
    score()


def score():
    """Open the outcomes and mark the saved predictions."""
    used, fresh, d = H.load_events(), H.load_fresh(outcomes=True), H.drift()
    p = {r["event"]: r for r in pd.read_csv(B.OUT / "predictions2.csv").to_dict("records")}
    base = {e.id: d(e) for e in fresh}
    net = H.net_of(used, {e.id: d(e) for e in used})
    eff = {"round-two model": {e.id: {t: p[e.id][f"{t}_round2"] for t in H.TARGETS} for e in fresh},
           "round-one model": {e.id: {t: p[e.id][f"{t}_round1"] for t in H.TARGETS} for e in fresh},
           "usual effect": {e.id: H.usual_effect(net)(e) for e in fresh}, "straight line": {e.id: H.straight_line(net)(e) for e in fresh}}
    preds = {n: H.add(q, base) for n, q in eff.items()}
    preds["drift alone"] = base
    preds["model + line"] = H.blend(preds["round-two model"], preds["straight line"])
    preds["round-one model, no drift"] = eff["round-one model"]
    strict = [e for e in fresh if e.kind not in SHARED and not (e.kind == "bank" and e.year in (2007, 2008))]
    res = {"fresh": summary(fresh, preds, eff), "strict": summary(strict, preds, eff)}
    miss = {t: [e.y[t] - preds["round-two model"][e.id][t] for e in fresh if e.y[t] is not None] for t in H.TARGETS}
    res["misses"] = {t: dict(zip(("p10", "p25", "p50", "p75", "p90"), np.quantile(v, (.1, .25, .5, .75, .9)))) for t, v in miss.items()}
    r2 = json.loads(TUNED2.read_text(encoding="utf-8"))
    res["run"] = {"strength": r2["strength"], "structure": r2["structure"]}
    (B.OUT / "marks2.json").write_text(json.dumps(B.clean(res), indent=1) + "\n", encoding="utf-8", newline="\n")
    for title, part in (("UNUSED EVENTS", "fresh"), ("STRICT", "strict")):
        s = res[part]
        print(f"\n{title}: {s['events']} events {s['counts']}  best possible {s['best_possible']['all']:.0f}")
        for n, v in s["predictors"].items():
            print(f"  {n:<26} mark {v['mark']:5.1f} {v['range']}  plain {v['plain_mark']:5.1f} {v['plain_range']}  order {v['order']:.0f}% {v['order_range']}  "
                  f"unemployment {v['by_target']['du']:5.1f} {v['du_range']}  inflation {v['by_target']['dpi']:5.1f}")
            print("      ", {k: round(x) for k, x in v["by_kind"].items()})
        print("  order with drift:", {n: (round(v["order_full"]), v["order_full_range"]) for n, v in s["predictors"].items()})
        print("  war, range:", {n: v["kind_range"].get("war") for n, v in s["predictors"].items()})
        print("  best by kind:", {k: round(x) for k, x in s["best_possible"].items() if x == x})
        print("  leads:", s["leads"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("tune", "mark", "score"))
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--first-seed", type=int)
    ap.add_argument("--households", type=int)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    a = ap.parse_args()
    dflt = {"tune": (1, 0, 3000), "mark": (3, 200, 4000), "score": (0, 0, 0)}[a.what]
    a.seeds, a.first_seed, a.households = (d if v is None else v for v, d in zip((a.seeds, a.first_seed, a.households), dflt))
    return {"tune": tune, "mark": mark, "score": lambda _: score()}[a.what](a)


if __name__ == "__main__":
    main()
