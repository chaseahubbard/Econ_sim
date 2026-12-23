"""Settings page: set up an economy in the browser, run it, compare runs.

    python scripts/app.py                      # then open http://127.0.0.1:8766
    python scripts/app.py --run mine.json --out mine.csv     # run a saved scenario without the page

Only the Python standard library is needed on top of the simulation itself. The server listens on this
computer only, and refuses requests from other sites. Runs live in memory until the server stops; save
settings or download results from the page to keep them.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import io
import json
import multiprocessing as mp
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from econsim.scenario import build_config, complete, options  # noqa: E402

PAGE = ROOT / "app" / "index.html"
MAX_RUNS = 24
MAX_BODY = 200_000

# What the page can chart: column, label, unit, group, note
METRICS = [
    ("gdp_real", "Output (real GDP)", "index", "overview", "Start = 100"),
    ("unemployment", "Unemployment", "pct", "overview", "Share of people working or looking for work"),
    ("inflation", "Inflation", "pct", "overview", "Yearly rate"),
    ("median_cons_real", "Living standard of the middle household", "index", "overview", "Real monthly spending, start = 100"),
    ("ai_task_share", "Work done by AI", "pct", "overview", "Share of all tasks"),
    ("gov_debt_gdp", "Public debt", "pct", "overview", "Share of yearly GDP"),
    ("low40_cons_real", "Living standard of the poorest 40%", "index", "people", "Real monthly spending, start = 100"),
    ("mean_cons_real", "Average living standard", "index", "people", "Real monthly spending, start = 100"),
    ("deprivation", "Households short of essentials", "pct", "people", "Cannot afford the basic basket"),
    ("gini_income", "Income inequality", "gini", "people", "Gini: 0 equal, 1 one household has everything"),
    ("gini_wealth", "Wealth inequality", "gini", "people", "Gini"),
    ("low_savings_share", "Households with almost no savings", "pct", "people", ""),
    ("not_looking", "Stopped looking for work", "pct", "jobs", "Share of all adults"),
    ("mean_wage_real", "Average real wage", "index", "jobs", "Start = 100"),
    ("labor_share", "Share of income going to workers", "pct", "jobs", ""),
    ("training_share", "People retraining", "pct", "jobs", ""),
    ("new_occ_emp_share", "Jobs in new occupations", "pct", "jobs", "Kinds of work that did not exist at the start"),
    ("mean_unemp_months", "Months out of work", "num", "jobs", "Average of current jobseekers"),
    ("energy_price", "Energy price", "x", "business", "Relative to other prices at the start"),
    ("import_price", "Price of imported inputs", "x", "business", ""),
    ("investment_gdp", "Investment", "pct", "business", "Share of GDP"),
    ("capacity_use", "Use of capacity", "pct", "business", ""),
    ("n_firms", "Number of firms", "num", "business", ""),
    ("business_debt_gdp", "Business debt", "pct", "business", "Share of yearly GDP"),
    ("bank_capital_ratio", "Banks' own funds", "pct", "business", "Share of loans"),
    ("trade_balance_gdp", "Trade balance", "pct", "business", "Share of GDP"),
    ("policy_rate", "Central bank interest rate", "pct", "government", ""),
    ("tax_revenue_gdp", "Tax revenue", "pct", "government", "Share of GDP"),
    ("transfers_gdp", "Benefits and basic income", "pct", "government", "Share of GDP"),
    ("services_real", "Public services per person", "index", "people", "In real terms, start = 100"),
    ("crisis_spending_gdp", "Crisis support", "pct", "government", "Share of GDP"),
    ("gov_cons_gdp", "Public services", "pct", "government", "Share of GDP"),
    ("ai_revenue_share", "Spending on AI", "pct", "government", "Share of GDP"),
]
SHORTAGE_METRICS = [  # recorded only in runs with lasting shortages
    ("energy_scarcity", "Energy: price from scarcity", "x", "shortages", "1 = enough for everybody"),
    ("material_scarcity", "Raw materials: price from scarcity", "x", "shortages", "1 = enough for everybody"),
    ("land_scarcity", "Land: price from scarcity", "x", "shortages", "1 = enough for everybody"),
    ("building_queue", "Building orders that have to wait", "pct", "shortages", "Share of what firms want to build"),
    ("ai_refused", "AI work firms want but cannot get", "pct", "shortages", "Too few computers or too little power for them"),
    ("ai_energy_share", "Energy used by AI", "pct", "shortages", "Share of all energy"),
    ("output_lost", "Output lost because something ran out", "pct", "shortages", "Share of sales"),
]
METRICS += SHORTAGE_METRICS
COLUMNS = [m[0] for m in METRICS] + ["price_level", "wellbeing_log", "shock_severity"]
GROUPS = [("overview", "Overview"), ("people", "Living standards"), ("jobs", "Jobs and pay"),
          ("business", "Business, trade and banks"), ("government", "Government and central bank"), ("shortages", "Shortages")]
ENOUGH = {k: 1.0 for k in ("energy_scarcity", "material_scarcity", "land_scarcity")}  # while nothing is limited


# --------------------------------------------------------------------------------------
# Simulation workers (separate processes, so the page stays responsive)
# --------------------------------------------------------------------------------------
def _sig(x):
    return float(f"{float(x):.5g}")


def worker(conn):
    from econsim import Economy
    while True:
        try:
            msg = conn.recv()
        except (EOFError, KeyboardInterrupt):
            return
        if msg[0] != "job":
            continue  # a cancel that arrived after its job had finished
        _, job, sc, draw = msg
        try:
            econ = Economy(build_config(sc, draw))
            rows, stopped = [], False
            for _ in range(econ.cfg.months):
                econ.step()
                r = econ.records[-1]
                rows.append([_sig(r.get(c, ENOUGH.get(c, 0.0))) for c in COLUMNS])
                if len(rows) == 6:
                    conn.send(("rows", job, rows))
                    rows = []
                    while conn.poll():
                        if conn.recv() == ("cancel", job):
                            stopped = True
                if stopped:
                    break
            if rows:
                conn.send(("rows", job, rows))
            ev = [e for e in econ.events if e["type"] == "shock"]
            conn.send(("done", job, dict(stopped=stopped, events=ev, drift=float(econ.money_check()))))
        except Exception as e:  # noqa: BLE001 - reported on the page
            conn.send(("error", job, f"{type(e).__name__}: {e}"))


class Run:
    def __init__(self, rid, sc):
        self.id, self.scenario = rid, sc
        self.months = int(round(sc["years"] * 12))
        self.rows = [[] for _ in range(sc["seeds"])]
        self.state = ["queued"] * sc["seeds"]  # queued | starting | running | done | stopped | failed
        self.events, self.error = [], ""
        self.cancelled = False
        self.t0 = time.time()

    @property
    def status(self):
        s = self.state
        for k in ("failed", "running", "starting"):
            if k in s:
                return k
        if "queued" in s:
            return "queued" if all(x == "queued" for x in s) else "running"
        return "stopped" if "stopped" in s else "done"

    def ready(self):
        return min(len(r) for r in self.rows)

    def mean(self, i):
        n = len(self.rows)
        return self.rows[0][i] if n == 1 else [_sig(sum(r[i][j] for r in self.rows) / n) for j in range(len(COLUMNS))]

    def head(self):
        done = sum(len(r) for r in self.rows) / (self.months * len(self.rows))
        return dict(id=self.id, scenario=self.scenario, months=self.months, status=self.status, progress=round(done, 3),
                    ready=self.ready(), error=self.error, events=self.events)

    def spread(self):
        """Lowest and highest repetition of each column's average, once all repetitions have finished."""
        if len(self.rows) < 2 or self.status != "done":
            return None
        a = [[sum(x[j] for x in r) / len(r) for j in range(len(COLUMNS))] for r in self.rows]
        return {c: [_sig(min(x[j] for x in a)), _sig(max(x[j] for x in a))] for j, c in enumerate(COLUMNS)}


class Pool:
    def __init__(self, n):
        self.lock = threading.Lock()
        self.jobs: queue.Queue = queue.Queue()
        self.runs: dict[int, Run] = {}
        self.next_id = 1
        self.conns: dict[tuple, object] = {}
        for _ in range(n):
            threading.Thread(target=self._serve, daemon=True).start()

    def add(self, sc):
        with self.lock:
            if len(self.runs) >= MAX_RUNS:
                old = next((k for k, r in self.runs.items() if r.status in ("done", "stopped", "failed")), None)
                if old is None:
                    raise ValueError("too many runs are still going; stop some first")
                del self.runs[old]
            run = Run(self.next_id, sc)
            self.next_id += 1
            self.runs[run.id] = run
        for d in range(sc["seeds"]):
            self.jobs.put((run, d))
        return run

    def cancel(self, run):
        with self.lock:
            run.cancelled = True
            for (rid, d), conn in self.conns.items():
                if rid == run.id:
                    try:
                        conn.send(("cancel", (rid, d)))
                    except OSError:
                        pass

    def _serve(self):
        proc = conn = None
        while True:
            run, d = self.jobs.get()
            job = (run.id, d)
            if run.cancelled:
                run.state[d] = "stopped"
                continue
            if proc is None or not proc.is_alive():
                conn, child = mp.Pipe()
                proc = mp.Process(target=worker, args=(child,), daemon=True)
                proc.start()
                child.close()
            try:
                with self.lock:
                    run.state[d] = "starting"
                    self.conns[job] = conn
                conn.send(("job", job, run.scenario, d))
                while True:
                    kind, _, data = conn.recv()
                    with self.lock:
                        if kind == "rows":
                            run.rows[d] += data
                            run.state[d] = "running"
                        elif kind == "done":
                            run.state[d] = "stopped" if data["stopped"] else "done"
                            if d == 0:
                                run.events = data["events"]
                        else:
                            run.state[d], run.error = "failed", data
                    if kind != "rows":
                        break
            except (EOFError, OSError):
                with self.lock:
                    run.state[d], run.error = "failed", "The simulation process stopped unexpectedly (out of memory?)."
                proc = None
            finally:
                with self.lock:
                    self.conns.pop(job, None)


# --------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "econsim"
    protocol_version = "HTTP/1.1"  # keep connections open: the page asks for new months often
    timeout = 60
    pool: Pool
    hosts: set

    def log_message(self, *a):
        pass

    def _send(self, body, status=200, ctype="application/json", extra=()):
        data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith(("text", "application/json")) else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                                                    "img-src 'self' data:; frame-ancestors 'self'")
        if self.close_connection:
            self.send_header("Connection", "close")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _fail(self, status, msg):
        self.close_connection = True
        self._send({"error": msg}, status)

    def _local(self):
        """Only this page may talk to the server, not another site open in the same browser."""
        if self.headers.get("Host", "").lower() not in self.hosts:
            self._fail(403, "wrong host")
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() not in {f"http://{h}" for h in self.hosts}:
            self._fail(403, "wrong origin")
            return False
        return True

    def _run(self, text):
        try:
            return self.pool.runs[int(text)]
        except (KeyError, ValueError):
            self._fail(404, "no such run")
            return None

    def do_GET(self):  # noqa: N802
        if not self._local():
            return
        path, _, query = self.path.partition("?")
        if path == "/":
            return self._send(PAGE.read_bytes(), ctype="text/html")
        if path == "/api/options":
            return self._send({**options(), "columns": COLUMNS, "groups": GROUPS,
                               "metrics": [dict(zip(("key", "label", "unit", "group", "note"), m)) for m in METRICS]})
        if path == "/api/runs":
            with self.pool.lock:
                return self._send([r.head() for r in self.pool.runs.values()])
        if path.startswith("/api/runs/"):
            name = path[len("/api/runs/"):]
            run = self._run(name.removesuffix(".csv"))
            if run is None:
                return None
            if name.endswith(".csv"):
                with self.pool.lock:
                    rows = [(d, t, *r) for d, rs in enumerate(run.rows) for t, r in enumerate(rs)]
                out = io.StringIO()
                w = csv.writer(out, lineterminator="\n")
                w.writerow(["repetition", "month", *COLUMNS])
                w.writerows(rows)
                return self._send(out.getvalue(), ctype="text/csv",
                                  extra=[("Content-Disposition", f'attachment; filename="econsim_run_{run.id}.csv"')])
            try:
                start = max(0, int(query.partition("from=")[2] or 0))
            except ValueError:
                return self._fail(400, "bad 'from'")
            with self.pool.lock:
                return self._send({**run.head(), "from": start, "spread": run.spread(),
                                   "rows": [run.mean(i) for i in range(start, run.ready())]})
        return self._fail(404, "not found")

    def do_POST(self):  # noqa: N802
        if not self._local():
            return None
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self._fail(415, "send JSON")
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._fail(411, "length needed")
        if not 0 <= n <= MAX_BODY:
            self.rfile.read(max(0, min(n, 5 * MAX_BODY)))  # or Windows may cut the line before the answer arrives
            return self._fail(413, "too large")
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, RecursionError):
            return self._fail(400, "not valid JSON")
        if self.path == "/api/runs":
            try:
                sc = complete(body)
                build_config(sc)
                run = self.pool.add(sc)
            except (ValueError, TypeError) as e:
                return self._fail(400, str(e))
            return self._send(run.head(), 201)
        parts = self.path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] in ("cancel", "delete"):
            run = self._run(parts[2])
            if run is None:
                return None
            self.pool.cancel(run)
            if parts[3] == "delete":
                with self.pool.lock:
                    self.pool.runs.pop(run.id, None)
            return self._send({"ok": True})
        return self._fail(404, "not found")


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"  # on Windows this would let two servers share the port
    daemon_threads = True


def make_server(port=8766, workers=3):
    server = LocalServer(("127.0.0.1", port), Handler)
    port = server.server_address[1]
    server.RequestHandlerClass = type("LocalHandler", (Handler,), {
        "pool": Pool(workers), "hosts": {f"127.0.0.1:{port}", f"localhost:{port}"}})
    return server


def run_file(path: Path, out: Path | None):
    import pandas as pd
    from econsim import Economy
    sc = complete(json.loads(path.read_text(encoding="utf-8")))
    frames = []
    for d in range(sc["seeds"]):
        df = Economy(build_config(sc, d)).run().dataframe()
        df.insert(0, "repetition", d)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    out = out or path.with_suffix(".csv")
    df.to_csv(out, index=False)
    print(f"{len(df)} months written to {out}")
    print(df.groupby(df.t // 12)[["unemployment", "inflation", "gdp_real", "low40_cons_real", "gov_debt_gdp"]].mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--workers", type=int, default=3, help="simulations at the same time")
    ap.add_argument("--run", type=Path, help="run a saved scenario and stop")
    ap.add_argument("--out", type=Path, help="CSV file for --run")
    a = ap.parse_args()
    if a.run:
        return run_file(a.run, a.out)
    server = make_server(a.port, a.workers)
    print(f"Settings page: http://127.0.0.1:{server.server_address[1]}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
