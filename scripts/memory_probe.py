"""How much does knowing history help? The same past events put to a small language model four ways.

    python scripts/memory_probe.py        # 16 calls to Claude Haiku through the Claude Code CLI, ~210k tokens (~$0.07 at API prices), 2 minutes

* named: country, year and all the numbers the simulation gets;
* disguised: the same numbers, blurred by up to 5%, without country or year;
* named, altered: country and year are real but the shock is stated as a third of its true size;
* disguised, altered: the same smaller shock without names.

If the model reasons from the numbers, a shock a third as large gets a clearly smaller answer, named or not. If it
remembers, the named answer stays near what really happened. Writes results/history/memory_probe.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from econsim import history as H  # noqa: E402
from econsim.llm_agents import ClaudeCodeBackend, DecisionRequest  # noqa: E402

SYSTEM = """You forecast how national economies respond to shocks. For each case you get the country's situation the \
year before and the size of the shock. For each case give your best single estimate of:
gdp0: how far GDP in the first year ends up from where normal growth would have taken it, in percentage points
gdp1: the same for the second year (cumulative over both years)
du: change in the unemployment rate from the year before to the year after the shock starts, in points
dpi: average inflation over the two years minus normal inflation, in points
Falls are negative. Many shocks have small effects; do not exaggerate. Answer every case."""
SIZE = {
    "war": "war: {d0:.3g} deaths per 100,000 people in year one, {d1} in year two",
    "bank": "systemic banking crisis starts; bank credit had grown by {d0:.3g} points of GDP in five years",
    "disaster": "natural disaster with damage of {d0:.3g}% of GDP",
    "harvest": "harvest failure: cereal yields {d0:.3g}% against normal in year one, {d1}% in year two",
    "energy": "oil price up {d0:.3g}% on its earlier average in year one, {d1}% in year two",
    "export": "export volume changes by {d0:.3g}% in year one",
    "pandemic": "pandemic year; strictness of restrictions {d0:.3g} of 100 in year one, {d1} in year two",
}
FACTS = (("unemp", "unemployment {:.3g}%"), ("imports", "imports {:.3g}% of GDP"), ("exports", "exports {:.3g}% of GDP"),
         ("net_fuel", "net fuel imports {:.3g}% of GDP"), ("farm", "farming {:.3g}% of GDP"), ("credit", "bank credit {:.3g}% of GDP"),
         ("debt", "public debt {:.3g}% of GDP"), ("tourism", "tourism {:.3g}% of exports"), ("income", "income {:.3g} thousand $ a head"),
         ("trend", "normal growth {:.3g}%"), ("infl", "normal inflation {:.3g}%"))
WAYS = {"named": (True, 1.0), "disguised": (False, 1.0), "named, altered": (True, 1 / 3), "disguised, altered": (False, 1 / 3)}


def describe(e, named, scale, rng):
    blur = (lambda v: v) if named else (lambda v: v * rng.uniform(0.95, 1.05))
    x = {k: None if v is None else blur(v) for k, v in e.x.items()}
    d0 = 10.0 if x["d0"] is None else x["d0"]
    d1 = d0 if x["d1"] is None else x["d1"]
    shock = SIZE[e.kind].format(d0=d0 * scale, d1=f"{d1 * scale:.3g}")
    where = f"{e.country} {e.year}: " if named else ""
    return where + shock + ". Before: " + ", ".join(t.format(x[k]) for k, t in FACTS if x[k] is not None) + "."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--batch", type=int, default=39)
    ap.add_argument("--dry", action="store_true", help="print the first prompt and stop")
    a = ap.parse_args()
    events = H.load_events()
    tune, held = H.split(events)
    schema = {"type": "object", "additionalProperties": False, "required": ["answers"], "properties": {"answers": {
        "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["case", *H.TARGETS],
                                   "properties": {"case": {"type": "integer"}, **{t: {"type": "number"} for t in H.TARGETS}}}}}}
    reqs, where = [], []
    for w, (way, (named, scale)) in enumerate(WAYS.items()):
        order = events[:]
        random.Random(7 + (0 if named else 1)).shuffle(order)
        for i in range(0, len(order), a.batch):
            part, rng = order[i:i + a.batch], random.Random(1000 + i)
            text = "\n".join(f"Case {j + 1}. {describe(e, named, scale, rng)}" for j, e in enumerate(part))
            reqs.append(DecisionRequest(agent_id=100 * w + i, role="forecaster", system=SYSTEM, obs={"cases": text.split("\n")}, schema=schema,
                                        fallback={"answers": []}))
            where.append((way, part))
    if a.dry:
        print(len(reqs), "calls\n", reqs[a.batch and 4].prompt()[:1500])
        return
    be = ClaudeCodeBackend(model=a.model, effort="low", max_workers=4, max_calls=40)
    pred = {w: {} for w in WAYS}
    for (way, part), out in zip(where, be.decide(reqs)):
        for r in out.get("answers", []):
            if 1 <= r["case"] <= len(part):
                pred[way][part[r["case"] - 1].id] = {t: float(np.clip(r[t], -H.CAPS[t], H.CAPS[t])) for t in H.TARGETS}
    full = [e for e in events if all(e.id in p for p in pred.values())]
    ids = {e.id for e in held}
    res = {"model": a.model, "answered": len(full), "calls": be.calls, "failed": be.fallbacks_used, "errors": be.errors[:3],
           "tokens": {"in": be.input_tokens, "cached": be.cache_read_tokens, "out": be.output_tokens}, "marks": {}, "shrink": {}}
    for name, ev in (("all", full), ("held", [e for e in full if e.id in ids])):
        r = H.mark_range(ev, {w: pred[w] for w in ("named", "disguised")})
        res["marks"][name] = {w: {"mark": H.mark(ev, pred[w]), "range": r["marks"][w], "order": H.order_right(ev, pred[w])[0],
                                  "by_kind": {k: H.mark([e for e in ev if e.kind == k], pred[w]) for k in H.KINDS}} for w in ("named", "disguised")}
        res["marks"][name]["lead of named"] = r["leads"]["named", "disguised"]
    # a banking crisis has no size of its own, so it is left out here
    alt = [e for e in full if e.kind != "bank"]
    for w in ("named", "disguised"):
        size = lambda p: float(np.mean([abs(p[e.id][t]) for e in alt for t in ("gdp0", "gdp1")]))
        res["shrink"][w] = {"true size": size(pred[w]), "a third": size(pred[w + ", altered"]), "kept": 100 * size(pred[w + ", altered"]) / size(pred[w])}
    res["answers"] = {w: {i: [v[t] for t in H.TARGETS] for i, v in p.items()} for w, p in pred.items()}
    path = ROOT / "results" / "history" / "memory_probe.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rnd = lambda o: {k: rnd(v) for k, v in o.items()} if isinstance(o, dict) else [rnd(v) for v in o] if isinstance(o, (list, tuple)) else round(float(o), 2) if isinstance(o, float) else o
    path.write_text(json.dumps(rnd(res)) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(rnd({k: v for k, v in res.items() if k != "answers"}), indent=1))


if __name__ == "__main__":
    main()
