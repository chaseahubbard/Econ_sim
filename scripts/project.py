"""What might AI do to the economy? Hundreds of possible futures, with the model's past errors added on top.

    python scripts/project.py --check      # do the error bands hold for past events? (seconds)
    python scripts/project.py              # 330 futures and 120 economies without AI, 7 to 25 minutes on 6 workers
    python scripts/project.py --set none   # the same without any shortages (the first projections)
    python scripts/project.py --set sudden # lasting shortages and sudden ones on top
    python scripts/project.py --summary    # rebuild the tables from finished runs

The rules, the ranges and what was expected beforehand are in ``projections/PLAN.md`` and, for shortages, in
``projections/SHORTAGES.md``. Finished runs are kept in ``parts`` next to the results and skipped when the script is started again.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from econsim import futures as U, history as H  # noqa: E402

OUT = ROOT / "results" / "projections"
PER_GROUP, WITHOUT, SEED, BATCH = 110, 120, 20261222, 5
YEAR = U.FIRST_YEAR + np.arange(U.YEARS)
AMOUNTS = ("gdp", "pay", "low40", "gdp_fixed_prices")  # compared in log points; everything else in percentage points
HORIZONS = (2036, 2046)
SETS = {"lasting": OUT, "sudden": OUT / "sudden", "none": OUT / "no_shortages"}  # which shortages there are, and where the results go
DRAWS = 200  # error draws per future


# ---------------------------------------------------------------- running
def plan(per_group: int, without: int, kind: str = "none") -> tuple[list[dict], list[dict]]:
    futures = [{"id": f"f{i:03d}", "seed": 1000 + i, **f} for i, f in enumerate(U.draw(per_group, SEED))]
    d = U.spread(without, U.ECONOMY_INPUTS, SEED + 1)
    base = [{"id": f"b{i:03d}", "seed": 5000 + i, **{k: float(v[i]) for k, v in d.items()}} for i in range(without)]
    if kind != "none":  # the same futures and the same luck, plus a draw of how tight each limit is
        futures, base = U.with_shortages(futures, U.SHORTAGE_INPUTS, SEED + 2), U.with_shortages(base, U.SUPPLY_INPUTS, SEED + 3)
    if kind == "sudden":
        futures, base = ([{**r, "sudden": True} for r in rows] for rows in (futures, base))
    return futures, base


def batch(jobs: list[dict], households: int) -> dict:
    return {j["id"]: U.run(U.scenario(j, j["seed"], households, with_ai=j["id"][0] == "f")).round(6).tolist() for j in jobs}


def simulate(futures, base, households, workers, parts) -> None:
    jobs = [x for pair in zip(*[iter(base + futures)] * BATCH) for x in [pair]] + (
        [tuple((base + futures)[-(len(base + futures) % BATCH):])] if len(base + futures) % BATCH else [])
    todo = [j for j in jobs if not (parts / f"{j[0]['id']}_{len(j)}_{households}.json").exists()]
    print(f"{len(futures)} futures, {len(base)} economies without AI, {len(todo)} of {len(jobs)} batches to do", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        fs = {ex.submit(batch, list(j), households): j for j in todo}
        for n, f in enumerate(as_completed(fs), 1):
            j = fs[f]
            (parts / f"{j[0]['id']}_{len(j)}_{households}.json").write_text(json.dumps(f.result()))
            if n % 10 == 0 or n == len(todo):
                dt = time.time() - t0
                print(f"{n}/{len(todo)} batches, {dt / 60:.1f} min, about {dt / n * (len(todo) - n) / 60:.0f} min left", flush=True)


# ---------------------------------------------------------------- from runs to effects
def smooth(x: np.ndarray) -> np.ndarray:
    """Three-year averages around each year (two at the ends), so that one boom or slump does not decide a result."""
    n = x.shape[1]
    return np.stack([x[:, max(0, i - 1):i + 2].mean(1) for i in range(n)], 1)


def tidy(runs: list) -> dict:
    a = np.array(runs)
    out = {}
    for i, k in enumerate(U.MEASURES):
        x = a[:, :, i]
        x = 100 * np.log(np.maximum(x, 1e-6) / np.maximum(x[:, :1], 1e-6)) if k in AMOUNTS else 100 * x
        out[k] = smooth(x)
    return out


def unit(rows, inputs) -> np.ndarray:
    """Inputs on a scale from -1 (lowest) to 1 (highest)."""
    cols = []
    for k, (lo, hi, scale, _) in inputs.items():
        x = np.array([r[k] for r in rows])
        cols.append(2 * (np.log(x / lo) / np.log(hi / lo) if scale == "log" else (x - lo) / (hi - lo)) - 1)
    return np.column_stack(cols)


def without_ai(base, b, futures) -> dict:
    """The same economy without AI for every future: a straight-line fit through the runs without AI, so that one run's
    luck is not mistaken for an effect of AI."""
    inputs = {k: v for k, v in {**U.ECONOMY_INPUTS, **U.SUPPLY_INPUTS}.items() if k in base[0]}
    X, Z = (np.column_stack([np.ones(len(r)), unit(r, inputs)]) for r in (base, futures))
    return {k: Z @ np.linalg.lstsq(X, v, rcond=None)[0] for k, v in b.items()}


def partial_ranks(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Partial rank correlation of every column with ``y``: how steadily y moves with one input, the others held fixed."""
    rank = lambda v: np.argsort(np.argsort(v, 0), 0).astype(float)
    R, r, out = rank(X), rank(y), []
    for i in range(X.shape[1]):
        Z = np.column_stack([np.ones(len(y)), np.delete(R, i, 1)])
        res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
        a, b = res(R[:, i]), res(r)
        out.append(float(a @ b / np.sqrt((a @ a) * (b @ b))))
    return np.array(out)


def summarise(futures, base, households, parts, out) -> dict:
    done = {}
    for p in sorted(parts.glob(f"*_{households}.json")):
        done.update(json.loads(p.read_text()))
    missing = [r["id"] for r in futures + base if r["id"] not in done]
    if missing:
        raise SystemExit(f"{len(missing)} runs missing, first {missing[0]}")
    now, share = U.TODAY - U.FIRST_YEAR, U.MEASURES.index("ai_share")
    out_of_line = [f["id"] for f in futures if done[f["id"]][now][share] > U.AI_SHARE_TODAY]
    futures = [f for f in futures if f["id"] not in out_of_line]
    a, b = tidy([done[f["id"]] for f in futures]), tidy([done[r["id"]] for r in base])
    ref = without_ai(base, b, futures)
    group = np.array([f["group"] for f in futures])
    weight = np.array([U.ODDS[g] / (group == g).sum() for g in group])

    # effect of AI since 2026: what had already happened by then (same for the whole group, single runs are noisy) is left out
    effect = {k: a[k] - ref[k] for k in a}
    for k in effect:
        for g in U.GROUPS:
            effect[k][group == g] -= effect[k][group == g][:, now].mean()
    ahead = np.arange(1, U.YEARS - now)  # years after 2026
    normal = {k: ref[k] - ref[k][:, [now]] if k in AMOUNTS else ref[k] for k in ref}
    model = {k: normal[k] + effect[k] for k in effect}

    # past errors on top
    err = U.Errors()
    n, r = len(futures), np.repeat(np.arange(len(futures)), DRAWS)
    e = err.draw(n * DRAWS)
    seen = H.counted(json.loads((ROOT / "history" / "tuned2.json").read_text())["strength"])
    at = now + ahead
    real = {"gdp": normal["gdp"][r][:, at] + e["gdp_scale"][:, None] * effect["gdp"][r][:, at] + e["gdp"][:, ahead - 1],
            "unemployment": np.clip(normal["unemployment"][r][:, at] + seen * e["unemployment_scale"][:, None] * effect["unemployment"][r][:, at]
                                    + e["unemployment"][:, ahead - 1], 1.0, 95.0)}

    views = {**{g: group == g for g in U.GROUPS}, "all": np.ones(n, bool)}
    fan, table, risk = [], {}, {}
    for v, on in views.items():
        w = weight if v == "all" else on.astype(float)
        for kind, data, idx in (("model", {k: model[k][:, at] for k in model}, np.arange(n)), ("with past errors", real, r)):
            for k, x in data.items():
                for j, h in enumerate(ahead):
                    y = x[on[idx], j] / (h if k in AMOUNTS else 1)  # amounts: average growth a year since 2026, log points
                    y = 100 * np.expm1(y / 100) if k in AMOUNTS else y
                    fan.append({"group": v, "view": kind, "measure": k, "year": int(U.TODAY + h), **dict(
                        zip(("p10", "p25", "p50", "p75", "p90"), np.round(U.quantiles(y, w[idx][on[idx]]), 3)))})
        for year in HORIZONS:
            i, j, wt = year - U.FIRST_YEAR, year - U.TODAY - 1, w[on] / w[on].sum()
            wr, ur = w[r][on[r]], real["unemployment"][on[r], j]
            risk[f"{v} {year}"] = {
                "model: unemployment above 10%": float(wt @ (model["unemployment"][on, i] > 10)),
                "with past errors: unemployment above 10%": float((wr * (ur > 10)).sum() / wr.sum()),
                "without AI, ordinary ups and downs only: unemployment above 10%": float((normal["unemployment"][r][:, i] + e["unemployment"][:, j] > 10)[on[r]].mean()),
                "model: more than a quarter out of work": float(wt @ (model["no_job"][on, i] > 25)),
                "model: average pay lower than without AI": float(wt @ (effect["pay"][on, i] < 0)),
                "model: poorest 40% can buy less than without AI": float(wt @ (effect["low40"][on, i] < 0)),
                "model: poorest 40% can buy less than in 2026": float(wt @ (model["low40"][on, i] < 0)),
            }
    inputs = {k: v for k, v in {**U.INPUTS, **U.SHORTAGE_INPUTS}.items() if k in futures[0]}
    X = unit(futures, inputs)
    drivers = [{"year": y, "measure": k, "input": n_, "label": inputs[n_][3], "strength": round(float(c), 3)}
               for y in HORIZONS for k in ("gdp", "no_job", "pay", "low40", "labour_share")
               for n_, c in zip(inputs, partial_ranks(X, effect[k][:, y - U.FIRST_YEAR]))]
    noise = {k: float(np.std(b[k][:, now + 10] - (without_ai(base, b, base)[k][:, now + 10]))) for k in ("gdp", "unemployment", "pay", "low40")}
    table = {
        "futures": n, "thrown_out": out_of_line, "without_ai": len(base), "households": households, "per_group": {g: int((group == g).sum()) for g in U.GROUPS},
        "odds": U.ODDS, "scales": {k: {"average": round(m, 3), "spread": round(s, 3)} for k, (m, s) in err.scale.items()},
        "by_kind": {t: {k: [round(x, 3) for x in v[:2]] + [v[2]] for k, v in U.kind_scales(t).items()} for t in ("gdp1", "du")},
        "counted": seen, "normal": {k: {str(y): round(float(normal[k][:, y - U.FIRST_YEAR].mean() / (y - U.TODAY if k in AMOUNTS else 1)), 3) for y in HORIZONS} for k in normal},
        "luck_of_one_run": {k: round(v, 2) for k, v in noise.items()}, "risk": {k: {a_: round(b_, 3) for a_, b_ in v.items()} for k, v in risk.items()}}
    out.mkdir(parents=True, exist_ok=True)
    save(out / "bands.csv", fan)
    save(out / "drivers.csv", drivers)
    if "energy" in futures[0]:
        save(out / "scarcity.csv", scarcity(np.array([done[f["id"]] for f in futures]), views, weight))
    rows = []
    for i, f in enumerate(futures):
        for y in (2030, *HORIZONS):
            j = y - U.FIRST_YEAR
            rows.append({"id": f["id"], "group": f["group"], "year": y, **{k: round(f[k], 4) for k in inputs},
                         **{k: round(f[k], 4) for k in ("could_do_2030", "could_do_2036", "could_do_2046")},
                         **{k: round(float(model[k][i, j]), 3) for k in model}, **{f"{k}_effect": round(float(effect[k][i, j]), 3) for k in effect}})
    save(out / "futures.csv", rows)
    (out / "summary.json").write_text(json.dumps(table, indent=1))
    show(fan, table, drivers)
    return table


def scarcity(runs: np.ndarray, views: dict, weight: np.ndarray) -> list[dict]:
    """How short things are: three-year averages by year, middle case and range."""
    rows = []
    for i, k in enumerate(U.SCARCITY):
        x = smooth(runs[:, :, len(U.MEASURES) + i])
        for v, on in views.items():
            for y in range(U.TODAY + 1, U.TODAY + 21):
                q = U.quantiles(x[on, y - U.FIRST_YEAR], weight[on] if v == "all" else np.ones(on.sum()))
                rows.append({"group": v, "measure": k, "year": y, **dict(zip(("p10", "p25", "p50", "p75", "p90"), np.round(q, 4)))})
    return rows


def save(path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def show(fan, table, drivers) -> None:
    print(f"\n{table['futures']} futures ({table['per_group']}), thrown out: {len(table['thrown_out'])}. Without AI: {table['normal']}")
    for k in ("gdp", "unemployment", "no_job", "pay", "low40", "labour_share", "ai_share", "top10_income", "gdp_fixed_prices"):
        for view in ("model", "with past errors"):
            for y in HORIZONS:
                x = {f["group"]: f for f in fan if f["measure"] == k and f["view"] == view and f["year"] == y}
                if x:
                    print(f"{k:17s} {view:17s} {y}  " + "   ".join(f"{g} {f['p50']:.1f} ({f['p10']:.1f} to {f['p90']:.1f})" for g, f in x.items()))
    for k, v in table["risk"].items():
        print(k, v)
    for y in HORIZONS:
        for k in ("gdp", "no_job", "pay", "low40"):
            x = sorted((d for d in drivers if d["year"] == y and d["measure"] == k), key=lambda d: -abs(d["strength"]))[:6]
            print(y, k, "  ".join(f"{d['input']} {d['strength']:+.2f}" for d in x))


# ---------------------------------------------------------------- do the bands hold for past events?
def check(wider: float, draws: int = 4000) -> dict:
    """The same recipe on the 406 past events: does the 80% band hold about 80% of what really happened? The size of the
    errors comes from the other kinds of event only, as if the kind had never been seen."""
    with open(ROOT / "results" / "history" / "predictions2.csv", encoding="utf-8", newline="") as fh:
        pred = {r["event"]: r for r in csv.DictReader(fh)}
    events = H.load_fresh(outcomes=True)
    rule = H.drift()
    calm = {"gdp1": [], "du": []}
    with open(H.QUIET_YEARS, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            x = {k: float(r[k]) if r[k] != "" else None for k in ("unemp", "income", "trend", "infl")}
            d = rule(H.Event(kind="none", country="", year=0, x=x, y={}))
            for t in calm:
                if r[t] != "":
                    calm[t].append(float(np.clip(float(r[t]), -H.CAPS[t], H.CAPS[t])) - d[t])
    rng, out = np.random.default_rng(3), {}
    for t in calm:
        for kind in dict.fromkeys(e.kind for e in events):
            es = [e for e in events if e.kind == kind and e.y[t] is not None]
            if len(es) < 10:
                continue
            m, s = U.new_kind(U.kind_scales(t, skip=kind))
            k, noise = np.maximum(0, m + wider * s * rng.standard_normal(draws)), wider * rng.choice(calm[t], draws)
            hit = []
            for e in es:
                base = float(pred[e.id][f"{t}_drift"])
                lo, hi = np.quantile(base + k * (float(pred[e.id][f"{t}_round2"]) - base) + noise, (0.1, 0.9))
                hit.append(lo <= e.y[t] <= hi)
            out.setdefault(t, {})[kind] = [round(float(np.mean(hit)), 3), len(hit)]
        w = {k: min(24, v[1]) for k, v in out[t].items()}
        out[t]["all"] = [round(sum(w[k] * out[t][k][0] for k in w) / sum(w.values()), 3), sum(v[1] for v in out[t].values())]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-group", type=int, default=PER_GROUP)
    ap.add_argument("--without", type=int, default=WITHOUT, help="runs without AI")
    ap.add_argument("--households", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument("--summary", action="store_true", help="only rebuild the tables")
    ap.add_argument("--check", action="store_true", help="only test the error bands on past events")
    ap.add_argument("--set", choices=SETS, default="lasting", help="which shortages there are")
    ap.add_argument("--out", type=Path, help="where the results go (default: the folder of the set)")
    a = ap.parse_args()
    out = a.out or SETS[a.set]
    parts = out / "parts"
    if a.check:
        c = {f"stretched {w:g}": check(w) for w in (1.0, U.WIDER)}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "band_check.json").write_text(json.dumps(c, indent=1))
        print(json.dumps(c, indent=1))
        return
    parts.mkdir(parents=True, exist_ok=True)
    futures, base = plan(a.per_group, a.without, a.set)
    if not a.summary:
        simulate(futures, base, a.households, a.workers, parts)
    summarise(futures, base, a.households, parts, out)


if __name__ == "__main__":
    main()
