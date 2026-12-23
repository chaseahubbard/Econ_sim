#!/usr/bin/env python3
"""Hand-off between a running simulation and the subagents that play its agents.

The simulation (``scripts/run_llm_agents.py --backend subagent``) posts one request per agent
and decision round. A subagent reads its request, decides, and submits its answer:

    python scripts/subagent_io.py get 12 firm2          # prints role, situation, memory, format
    python scripts/subagent_io.py put 12 firm2 <<'EOF'  # checks the answer, then hands it over
    {"markup": 0.3, ...}
    EOF
    python scripts/subagent_io.py skip 12 firm2         # give up: the algorithmic rule decides

``get`` waits up to ``--wait`` seconds for the simulation to reach the round. ``put`` prints
ACCEPTED, or REJECTED with the reason so the answer can be fixed and sent again.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SELF = os.path.abspath(__file__).replace("\\", "/")


def _read(path):
    for _ in range(40):
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except (PermissionError, json.JSONDecodeError):
            time.sleep(0.05)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _write(path, obj):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)
    for _ in range(100):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


def _type_name(spec):
    if "anyOf" in spec:
        return " or ".join(_type_name(s) for s in spec["anyOf"])
    return {"number": "number", "string": "text", "boolean": "true/false", "null": "null"}.get(spec.get("type"), "?")


def _options(req):
    return [o["occupation"] for o in (req["situation"].get("options") or []) if not o.get("current")]


def _example(req):
    ex = {}
    for k, spec in req["schema"]["properties"].items():
        if k == "rationale":
            ex[k] = "One or two sentences on why."
        elif k == "retrain_into":
            ex[k] = None
        elif spec.get("type") == "boolean":
            ex[k] = False
        else:
            cur = req["situation"].get("levers", {}).get(k, req["situation"].get(k))
            ex[k] = cur if isinstance(cur, (int, float)) and not isinstance(cur, bool) else 1.0
    return json.dumps(ex)


def get(rdir, rnd, slot, wait, run_arg):
    path = os.path.join(rdir, f"{slot}.req.json")
    end = time.time() + wait
    while not os.path.exists(path):
        if time.time() > end:
            print(f"NOT READY: the simulation has not reached round {rnd} yet. Run the same command again.")
            return 0
        time.sleep(0.5)
    req = _read(path)
    picked = os.path.join(rdir, f"{slot}.picked")
    if not os.path.exists(picked):
        with open(picked, "w") as fh:
            fh.write(str(time.time()))
    keys = req["schema"]["required"]
    mem = req.get("memory") or []
    print(f"You are playing: {req['label']} (slot {slot}), simulated year {req['year']}, decision round {rnd}.\n")
    print("ROLE AND RULES\n" + req["system"] + "\n")
    print("YOUR SITUATION NOW (JSON)\n" + json.dumps(req["situation"], indent=1) + "\n")
    print("YOUR PREVIOUS DECISIONS (oldest first)")
    if mem:
        for m in mem:
            print(f"- year {m['year']}: {json.dumps(m['decision'])}  because: {m['rationale']}")
    else:
        print("- none yet")
    print("\nHOW TO ANSWER\nOne JSON object with exactly these keys:")
    for k in keys:
        print(f"  {k}: {_type_name(req['schema']['properties'][k])}")
    if req["role"] == "household":
        opts = _options(req)
        print("retrain_into must be null (stay) or exactly one of: " + ", ".join(json.dumps(o) for o in opts))
    print("\nSubmit it with this command, keeping the two EOF lines exactly as shown:")
    print(f"python {SELF} put {rnd} {slot} --run {run_arg} <<'EOF'\n{_example(req)}\nEOF")
    return 0


def check(req, d):
    if not isinstance(d, dict):
        return "the answer must be one JSON object"
    props = req["schema"]["properties"]
    missing = [k for k in req["schema"]["required"] if k not in d]
    if missing:
        return "missing keys: " + ", ".join(missing)
    for k, spec in props.items():
        v = d.get(k)
        kinds = [s.get("type") for s in spec.get("anyOf", [spec])]
        ok = ((v is None and "null" in kinds) or (isinstance(v, bool) and "boolean" in kinds) or
              (isinstance(v, (int, float)) and not isinstance(v, bool) and "number" in kinds) or
              (isinstance(v, str) and "string" in kinds))
        if not ok:
            return f"{k} must be {_type_name(spec)}, got {json.dumps(v)}"
    if req["role"] == "household" and d.get("retrain_into") is not None and d["retrain_into"] not in _options(req):
        return ("retrain_into must be null or exactly one of: " + ", ".join(json.dumps(o) for o in _options(req)))
    if not str(d.get("rationale", "")).strip():
        return "rationale must not be empty"
    return None


def put(rdir, rnd, slot, text):
    path = os.path.join(rdir, f"{slot}.req.json")
    if not os.path.exists(path):
        print(f"REJECTED: there is no request for round {rnd}, slot {slot}. Run get first.")
        return 1
    idx = os.path.join(rdir, "index.json")
    if os.path.exists(idx) and not _read(idx).get("open", True):
        print("TOO LATE: this round has closed and the simulation moved on; your answer was not used.")
        return 1
    out = os.path.join(rdir, f"{slot}.resp.json")
    if os.path.exists(out):
        print("ALREADY SUBMITTED: an answer for this round is in; nothing changed.")
        return 0
    lines = [ln for ln in text.strip().splitlines() if not ln.strip().startswith("```")]
    try:
        d = json.loads("\n".join(lines))
    except json.JSONDecodeError as e:
        print(f"REJECTED: not valid JSON ({e}). Fix it and run put again.")
        return 1
    req = _read(path)
    err = check(req, d)
    if err:
        print(f"REJECTED: {err}. Fix it and run put again.")
        return 1
    _write(out, {k: d[k] for k in req["schema"]["properties"]})
    print("ACCEPTED: your decision is in. You are done for this round.")
    return 0


def main():
    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["get", "put", "skip"])
    ap.add_argument("round", type=int)
    ap.add_argument("slot")
    ap.add_argument("--run", default="results/subagent_run", help="run folder (relative to the repo)")
    ap.add_argument("--wait", type=float, default=90.0, help="seconds get waits for the round")
    a = ap.parse_args()
    run = a.run if os.path.isabs(a.run) else os.path.join(ROOT, a.run)
    rdir = os.path.join(run, "queue", f"r{a.round:03d}")
    if a.cmd == "get":
        return get(rdir, a.round, a.slot, a.wait, a.run)
    if a.cmd == "put":
        return put(rdir, a.round, a.slot, sys.stdin.read())
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, f"{a.slot}.skip"), "w") as fh:
        fh.write(str(time.time()))
    print("SKIPPED: the simulation's own rule will decide for this agent this round.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
