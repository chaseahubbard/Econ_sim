"""Charts and a self-contained HTML report from experiment results.

``build_report(results_dir)`` reads ``<results_dir>/<suite>/timeseries.csv.gz`` and
``summary.csv`` for whichever suites exist (ladder, augmentation, policies), writes PNG
charts to ``<results_dir>/report/`` and a single ``report.html`` with the images embedded.

Colour follows a validated reference palette: AI scenarios are an *ordinal* blue ramp
(more AI = darker, "no AI" in neutral grey); comparisons of 2-4 entities use categorical
slots in fixed order; the nine policy regimes are shown as small multiples, each against
the welfare-state baseline, instead of nine hues on one plot. Static images carry direct
labels, and every section has a table.
"""
from __future__ import annotations

import base64
import html
import io
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
AI_ORDER = ["none", "slow", "moderate", "fast", "agi"]
AI_COLOR = {"none": "#9c9c9c", "slow": "#84b9f3", "moderate": "#338ced", "fast": "#1b64be", "agi": "#0e3d7e"}
AI_LABEL = {"none": "No AI", "slow": "Slow AI", "moderate": "Moderate AI", "fast": "Fast AI", "agi": "AGI"}
POLICY_LABEL = {
    "laissez_faire": "Laissez-faire", "welfare_state": "Welfare state (baseline)", "ubi_income_tax": "UBI from income tax",
    "ubi_compute_tax": "UBI from compute tax", "ubi_floor": "UBI floor + capital taxes", "sovereign_fund": "Sovereign wealth fund",
    "job_guarantee": "Job guarantee", "retraining": "Retraining support", "work_sharing": "Work sharing (shorter hours)",
}
METRIC = {
    "unemployment": ("Unemployment rate", "pct"), "labor_share": ("Labour share of GDP", "pct"),
    "ai_task_share": ("Share of task work done by AI", "pct"), "median_cons_real": ("Median real consumption", "x"),
    "p10_cons_real": ("10th-percentile real consumption", "x"), "gini_income": ("Income Gini", "num"),
    "top1_wealth": ("Top-1% wealth share", "pct"), "new_occ_emp_share": ("Jobs in occupations that did not exist at t=0", "pct"),
    "gdp_real": ("Real GDP", "x"), "deprivation": ("Households below subsistence", "pct"),
    "p90_p10_wage": ("90/10 wage ratio (employed)", "num"), "gov_debt_gdp": ("Public debt / annual GDP", "num"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150,
})


# --------------------------------------------------------------------------------------
def _load(results_dir, suite):
    p = os.path.join(results_dir, suite, "timeseries.csv.gz")
    if not os.path.exists(p):
        return None, None
    ts = pd.read_csv(p)
    sm = pd.read_csv(os.path.join(results_dir, suite, "summary.csv"))
    return ts, sm


def _index(ts, metric):
    """Ratio to the run's own pre-AI level (years start-2..start), for 'x' metrics."""
    out = ts.copy()
    base = (out[(out.year >= out.ai_start_year - 2) & (out.year < out.ai_start_year)]
            .groupby(["run", "seed"])[metric].mean().rename("_base"))
    out = out.join(base, on=["run", "seed"])
    out[metric] = out[metric] / out["_base"]
    return out.drop(columns="_base")


def _bands(ts, metric, by="run", every=3, smooth=6):
    d = ts.sort_values("t").copy()
    d[metric] = d.groupby([by, "seed"])[metric].transform(lambda s: s.rolling(smooth, min_periods=1).mean())
    d = d[d.t % every == 0]
    g = d.groupby([by, "year"])[metric]
    return pd.DataFrame({"mean": g.mean(), "lo": g.quantile(0.1), "hi": g.quantile(0.9)}).reset_index()


def _fmt_axis(ax, kind):
    if ax.get_yscale() == "log":
        lo, hi = ax.get_ylim()
        cand = (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100)
        ticks = [t for t in cand if lo <= t <= hi]
        if len(ticks) > 6:
            ticks = [t for t in ticks if t in (0.25, 0.5, 1, 2, 5, 10, 20, 50, 100)]
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if kind == "pp":
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:+.0f} pp"))
    elif kind == "pct":
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    elif kind == "x":
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))


def _line(ax, b, color, label, lw=2.0, ls="-", band=True, end_label=True, z=3):
    ax.plot(b.year, b["mean"], color=color, lw=lw, ls=ls, label=label, zorder=z, solid_capstyle="round")
    if band:
        ax.fill_between(b.year, b["lo"], b["hi"], color=color, alpha=0.14, lw=0, zorder=z - 1)
    if end_label:
        ax.annotate(label, (b.year.iat[-1], b["mean"].iat[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK2)


def _ai_start(ax, ts):
    s = float(ts.ai_start_year.iat[0])
    ax.axvline(s, color=AXIS, lw=1, ls=(0, (2, 2)), zorder=1)


def _png(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _spread_labels(ax, ys, min_gap):
    """Nudge end-label y positions apart (in data units)."""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out


# --------------------------------------------------------------------------------------
# Ladder: how far/fast AI goes x how fast new work appears
# --------------------------------------------------------------------------------------
def fig_ladder_overview(ts, out):
    d = ts[ts.innovation == "medium"]
    panels = [("unemployment", False), ("labor_share", False), ("ai_task_share", False), ("median_cons_real", True)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for ax, (m, idx) in zip(axes.ravel(), panels):
        dd = _index(d, m) if idx else d
        b = _bands(dd, m, by="ai")
        ends = []
        for ai in AI_ORDER:
            bb = b[b.ai == ai]
            if len(bb):
                _line(ax, bb, AI_COLOR[ai], AI_LABEL[ai], end_label=False)
                ends.append((ai, bb.year.iat[-1], bb["mean"].iat[-1]))
        if idx:
            ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        gap = (np.log10(hi) - np.log10(lo)) * 0.05 if idx else (hi - lo) * 0.05
        ys = [np.log10(e[2]) if idx else e[2] for e in ends]
        ys = _spread_labels(ax, ys, gap)
        for (ai, x, _), y in zip(ends, ys):
            ax.annotate(AI_LABEL[ai], (x, 10 ** y if idx else y), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK2, annotation_clip=False)
        _ai_start(ax, d)
        name, kind = METRIC[m]
        ax.set_title(name + (" (× pre-AI level, log scale)" if idx else ""), loc="left")
        _fmt_axis(ax, "x" if idx else kind)
        ax.set_xlabel("Year")
    fig.suptitle("AI capability ladder (medium innovation): mean of seeds, band = 10-90% across seeds; dotted line = AI arrives",
                 x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 0.97, 0.97))
    return _png(fig, out)


def fig_ladder_innovation(ts, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharey="row")
    for c, inn in enumerate(["low", "medium", "high"]):
        d = ts[ts.innovation == inn]
        for r, m in enumerate(["unemployment", "new_occ_emp_share"]):
            ax = axes[r, c]
            b = _bands(d, m, by="ai")
            for ai in AI_ORDER:
                bb = b[b.ai == ai]
                if len(bb):
                    _line(ax, bb, AI_COLOR[ai], AI_LABEL[ai], end_label=False)
            _ai_start(ax, d)
            _fmt_axis(ax, "pct")
            if r == 0:
                ax.set_title(f"{inn.capitalize()} rate of new occupations", loc="left")
            if c == 0:
                ax.set_ylabel(METRIC[m][0])
            if r == 1:
                ax.set_xlabel("Year")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _png(fig, out)


def _minus_baseline(d, metric):
    """Each run minus the no-AI run with the same seed (and innovation), month by month."""
    base = d[d.ai == "none"].set_index(["seed", "innovation", "t"])[metric].rename("_b")
    out = d.join(base, on=["seed", "innovation", "t"])
    out[metric] = out[metric] - out["_b"]
    return out.drop(columns="_b")


def fig_ladder_distribution(ts, out):
    d = ts[ts.innovation == "medium"]
    panels = [("gini_income", "num", False), ("top1_wealth", "pp", False), ("p10_cons_real", "x", True)]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for ax, (m, kind, idx) in zip(axes, panels):
        dd = _index(d, m) if idx else (_minus_baseline(d, m) if kind == "pp" else d)
        b = _bands(dd, m, by="ai")
        for ai in AI_ORDER:
            bb = b[b.ai == ai]
            if len(bb):
                _line(ax, bb, AI_COLOR[ai], AI_LABEL[ai], end_label=False)
        if idx:
            ax.set_yscale("log")
        _ai_start(ax, d)
        _fmt_axis(ax, kind)
        ax.set_title(METRIC[m][0] + (" (× pre-AI)" if idx else " vs. no-AI run, same seed" if kind == "pp" else ""),
                     loc="left")
        ax.set_xlabel("Year")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.06), fontsize=9)
    fig.tight_layout()
    return _png(fig, out)


# --------------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------------
def fig_policy_multiples(ts, ai, metric, out, index=False):
    d = ts[ts.ai == ai]
    floor = None
    if index:
        d = _index(d, metric)
        floor = 0.25
        d[metric] = d[metric].clip(lower=floor)
    b = _bands(d, metric, by="policy")
    base = b[b.policy == "welfare_state"]
    pols = [p for p in POLICY_LABEL if p in set(b.policy)]
    n = len(pols)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11.5, 2.7 * rows), sharex=True, sharey=True)
    for ax, p in zip(axes.ravel(), pols):
        if p != "welfare_state":
            _line(ax, base, "#9c9c9c", "Welfare state", lw=1.5, band=False, end_label=False, z=2)
        _line(ax, b[b.policy == p], CAT[0], POLICY_LABEL[p], end_label=False)
        ax.set_title(POLICY_LABEL[p], loc="left", fontsize=9.5)
        _ai_start(ax, d)
        if index:
            ax.set_yscale("log")
            if (b[b.policy == p]["mean"] <= floor * 1.01).any():
                ax.annotate("at or below 0.25× (floor of axis)", (0.02, 0.04), xycoords="axes fraction",
                            fontsize=8, color=INK2)
    if index:
        top = float(max(b["hi"].max(), base["mean"].max())) * 1.15
        for ax in axes.ravel()[:n]:
            ax.set_ylim(floor * 0.95, top)
    for ax in axes.ravel()[:n]:
        _fmt_axis(ax, "x" if index else METRIC[metric][1])
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    name = METRIC[metric][0] + (" (× pre-AI level, log scale)" if index else "")
    fig.suptitle(f"{AI_LABEL[ai]}: {name}. Blue = policy (band 10-90% across seeds); grey = welfare-state baseline",
                 x=0.01, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _png(fig, out)


def fig_policy_dots(sm, out):
    cols = [("welfare_cum", "Welfare gain after AI\n(Δ mean log consumption)", "num"),
            ("p10_cons_growth_x", "Bottom-10% consumption\n(end ÷ pre-AI)", "x"),
            ("gini_income_end", "Income Gini (last 5 yrs)", "num"),
            ("unemployment_peak", "Peak unemployment\n(12-month avg.)", "pct"),
            ("gov_debt_gdp_end", "Public debt / annual GDP\n(last 5 yrs)", "num")]
    ais = [a for a in ["moderate", "fast", "agi"] if a in set(sm.ai)]
    pols = [p for p in POLICY_LABEL if p in set(sm.policy)]
    order = (sm[sm.ai == ais[-1]].set_index("policy").welfare_cum.reindex(pols).sort_values().index.tolist())
    fig, axes = plt.subplots(1, len(cols), figsize=(14, 0.42 * len(pols) + 1.6), sharey=True)
    y = np.arange(len(order))
    for ax, (c, title, kind) in zip(axes, cols):
        for k, ai in enumerate(ais):
            v = sm[sm.ai == ai].set_index("policy")[c].reindex(order)
            ax.scatter(v.values, y + (k - 1) * 0.18, s=34, color=CAT[k], label=AI_LABEL[ai], zorder=3,
                       edgecolor="white", linewidth=1)
        ax.set_title(title, loc="left", fontsize=9)
        ax.grid(axis="y", visible=False)
        if kind == "pct":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        elif kind == "x":
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    axes[0].set_yticks(y, [POLICY_LABEL[p] for p in order])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _png(fig, out)


# --------------------------------------------------------------------------------------
# Augmentation
# --------------------------------------------------------------------------------------
def fig_augmentation(sm, out):
    sm = sm.copy()
    sm["bias"] = sm.run.str.extract(r"bias=([+-][\d.]+)").astype(float)
    sm["breadth"] = sm.run.str.extract(r"breadth=([\d.]+)").astype(float)
    panels = [("p90_p10_wage_end", "90/10 wage ratio among the employed", "num"),
              ("gini_income_end", "Income Gini", "num"),
              ("unemployment_avg", "Average unemployment after AI", "pct"),
              ("p10_cons_growth_x", "Bottom-10% consumption (× pre-AI)", "x")]
    series = [(a, br) for a in ["moderate", "fast"] for br in sorted(sm.breadth.dropna().unique())]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, (c, title, kind) in zip(axes, panels):
        for k, (a, br) in enumerate(series):
            d = sm[(sm.ai == a) & (sm.breadth == br)].sort_values("bias")
            lab = f"{AI_LABEL[a]}, breadth {br:g}"
            ax.plot(d.bias, d[c], color=CAT[k], lw=2, marker="o", ms=5, label=lab,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_xlabel("AI-tool skill bias")
        if kind == "pct":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        elif kind == "x":
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.5, -0.04, "Skill bias: −1 = tools help the least able most, 0 = neutral, +2 = tools help the most able most",
             ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout()
    return _png(fig, out)


# --------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------
def _img(path):
    with open(path, "rb") as f:
        return f'<img src="data:image/png;base64,{base64.b64encode(f.read()).decode()}" alt="{html.escape(os.path.basename(path))}">'


def _table(df, fmt=None, caption=""):
    fmt = fmt or {}
    th = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        tds = []
        for c in df.columns:
            v = r[c]
            f = fmt.get(c)
            if isinstance(v, (float, np.floating)):
                s = f(v) if f else f"{v:.3g}"
                tds.append(f'<td class="n">{s}</td>')
            else:
                tds.append(f"<td>{html.escape(str(v))}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    cap = f"<caption>{html.escape(caption)}</caption>" if caption else ""
    return f'<div class="tw"><table>{cap}<thead><tr>{th}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


PCT = lambda v: f"{v:.1%}"  # noqa: E731
X = lambda v: f"{v:.2f}×"  # noqa: E731
N2 = lambda v: f"{v:.2f}"  # noqa: E731

CSS = """
:root{--ink:#191919;--ink2:#666;--grid:#e7e7e7;--page:#f9f9f9;--surface:#fff;--accent:#257de0}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:32px 24px 80px}h1{font-size:28px;margin:0 0 6px}h2{font-size:21px;margin:44px 0 8px;border-top:1px solid var(--grid);padding-top:24px}
h3{font-size:16px;margin:24px 0 6px}.sub{color:var(--ink2);margin:0 0 20px}.card{background:var(--surface);border:1px solid rgba(11,11,11,.08);border-radius:10px;padding:16px 18px;margin:14px 0}
img{max-width:100%;height:auto;display:block;margin:8px 0}.tw{overflow-x:auto}table{border-collapse:collapse;font-size:13px;margin:8px 0;background:var(--surface)}
caption{text-align:left;color:var(--ink2);font-size:12.5px;padding:4px 0}th,td{padding:5px 10px;border-bottom:1px solid var(--grid);text-align:left;white-space:nowrap}
td.n{text-align:right;font-variant-numeric:tabular-nums}th{font-weight:600;color:var(--ink2);font-size:12px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}.kpi{background:var(--surface);border:1px solid rgba(11,11,11,.08);border-radius:10px;padding:12px 14px}
.kpi b{display:block;font-size:24px}.kpi span{color:var(--ink2);font-size:13px}details{margin:6px 0}summary{cursor:pointer;color:var(--ink2)}
ul{padding-left:20px}li{margin:4px 0}code{background:#f0f0f0;padding:1px 4px;border-radius:4px;font-size:13px}
"""


def build_report(results_dir="results", findings_html: str | None = None, title="AI, new work and distribution: simulation results"):
    rdir = os.path.join(results_dir, "report")
    os.makedirs(rdir, exist_ok=True)
    parts = [f"<h1>{html.escape(title)}</h1>"]
    meta = {}
    for s in ("ladder", "policies", "augmentation"):
        p = os.path.join(results_dir, s, "meta.json")
        if os.path.exists(p):
            meta[s] = json.load(open(p))
    if meta:
        m0 = next(iter(meta.values()))
        parts.append(f'<p class="sub">Agent-based model, {m0["households"]:,} households and ~{m0["firms"]} firms per run, '
                     f'{m0["years"]:.0f} simulated years (monthly steps), {m0["seeds"]} random seeds per scenario. '
                     f'AI arrives in year 3.</p>')
    fpath = os.path.join(results_dir, "findings.html")
    if findings_html is None and os.path.exists(fpath):
        findings_html = open(fpath).read()
    if findings_html:
        parts.append(findings_html)

    ts, sm = _load(results_dir, "ladder")
    if ts is not None:
        parts.append("<h2>1. How far and how fast AI goes</h2>")
        parts.append('<p>Five AI trajectories, from none to AGI. "Slow" stays a tool for routine cognitive work; '
                     '"moderate" automates much cognitive work over ~15 years; "fast" reaches near-human cognition '
                     'within a decade; "AGI" exceeds the most complex human work in every dimension, robotics included.</p>')
        parts.append(_img(fig_ladder_overview(ts, os.path.join(rdir, "ladder_overview.png"))))
        parts.append("<h3>Inequality and the bottom of the distribution</h3>")
        parts.append(_img(fig_ladder_distribution(ts, os.path.join(rdir, "ladder_distribution.png"))))
        parts.append("<h3>The race between automation and new work</h3>")
        parts.append("<p>Columns vary how fast genuinely new occupations and products appear (AI also speeds this up). "
                     "The bottom row shows how much of employment ends up in jobs that did not exist at the start.</p>")
        parts.append(_img(fig_ladder_innovation(ts, os.path.join(rdir, "ladder_innovation.png"))))
        tab = sm[["ai", "innovation", "unemployment_peak", "unemployment_end", "labor_share_end", "ai_task_share_end",
                  "new_occ_emp_share_end", "gdp_growth_x", "median_cons_growth_x", "p10_cons_growth_x", "gini_income_end",
                  "top1_wealth_end"]].copy()
        tab["ai"] = pd.Categorical(tab.ai, AI_ORDER)
        tab["innovation"] = pd.Categorical(tab.innovation, ["low", "medium", "high"])
        tab = tab.sort_values(["innovation", "ai"])
        tab.columns = ["AI", "New work", "Peak unemp.", "Unemp. (end)", "Labour share", "AI task share",
                       "Jobs in new occs", "Real GDP ×", "Median cons. ×", "P10 cons. ×", "Income Gini", "Top-1% wealth"]
        f = {c: PCT for c in ["Peak unemp.", "Unemp. (end)", "Labour share", "AI task share", "Jobs in new occs", "Top-1% wealth"]}
        f.update({c: X for c in ["Real GDP ×", "Median cons. ×", "P10 cons. ×"]})
        f["Income Gini"] = N2
        parts.append("<details open><summary>Table: ladder results (end = average of last 5 years; × = relative to the 2 years before AI)</summary>"
                     + _table(tab, f) + "</details>")

    ts, sm = _load(results_dir, "policies")
    if ts is not None:
        parts.append("<h2>2. Distribution regimes</h2>")
        parts.append("<p>Every run starts from the same welfare-state economy; the regime switches on when AI arrives. "
                     "Dots compare regimes across three AI scenarios (rows sorted by welfare under the strongest AI).</p>")
        parts.append(_img(fig_policy_dots(sm, os.path.join(rdir, "policy_dots.png"))))
        for ai in [a for a in ["fast", "agi", "moderate"] if a in set(ts.ai)]:
            parts.append(f"<h3>{AI_LABEL[ai]}: regime by regime</h3>")
            parts.append(_img(fig_policy_multiples(ts, ai, "unemployment", os.path.join(rdir, f"policy_{ai}_unemp.png"))))
            parts.append(_img(fig_policy_multiples(ts, ai, "p10_cons_real", os.path.join(rdir, f"policy_{ai}_p10.png"), index=True)))
        tab = sm[["ai", "policy", "welfare_cum", "median_cons_growth_x", "p10_cons_growth_x", "unemployment_peak",
                  "years_unemp_over_15", "labor_share_end", "gini_income_end", "top1_wealth_end", "deprivation_avg",
                  "gov_debt_gdp_end", "gdp_growth_x"]].copy()
        tab["policy"] = tab.policy.map(POLICY_LABEL)
        tab["ai"] = tab.ai.map(AI_LABEL)
        tab.columns = ["AI", "Regime", "Welfare gain", "Median cons. ×", "P10 cons. ×", "Peak unemp.", "Years unemp.>15%",
                       "Labour share", "Income Gini", "Top-1% wealth", "Below subsistence", "Debt/GDP", "Real GDP ×"]
        f = {"Welfare gain": N2, "Median cons. ×": X, "P10 cons. ×": X, "Peak unemp.": PCT, "Years unemp.>15%": lambda v: f"{v:.1f}",
             "Labour share": PCT, "Income Gini": N2, "Top-1% wealth": PCT, "Below subsistence": PCT, "Debt/GDP": N2, "Real GDP ×": X}
        parts.append("<details open><summary>Table: regimes (welfare gain = average after AI of mean log consumption minus its pre-AI level; "
                     "0.69 ≈ consumption doubled for the typical household)</summary>" + _table(tab, f) + "</details>")

    ts, sm = _load(results_dir, "augmentation")
    if ts is not None:
        parts.append("<h2>3. Who AI tools help: skill bias and breadth</h2>")
        parts.append("<p>AI tools raise workers' productivity. <i>Skill bias</i> sets whether they help the most able most "
                     "(+) or narrow gaps (−); <i>breadth</i> sets how far they let a worker perform outside their speciality "
                     "and retrain faster (the 'one person, many roles' effect).</p>")
        parts.append(_img(fig_augmentation(sm, os.path.join(rdir, "augmentation.png"))))
        tab = sm[["run", "p90_p10_wage_end", "gini_income_end", "unemployment_avg", "median_cons_growth_x", "p10_cons_growth_x"]].copy()
        tab.columns = ["Run", "90/10 wage", "Income Gini", "Avg unemp.", "Median cons. ×", "P10 cons. ×"]
        parts.append("<details><summary>Table: augmentation runs</summary>" +
                     _table(tab, {"90/10 wage": N2, "Income Gini": N2, "Avg unemp.": PCT, "Median cons. ×": X, "P10 cons. ×": X})
                     + "</details>")

    parts.append(METHODS_HTML)
    doc = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>{''.join(parts)}</main></body></html>")
    path = os.path.join(rdir, "report.html")
    with open(path, "w") as fh:
        fh.write(doc)
    return path


METHODS_HTML = """
<h2>How the model works</h2>
<div class="card"><ul>
<li><b>Households</b> (tens of thousands) have a four-dimensional ability (cognitive, social, physical, creative), an occupation with
experience, cash, and shares in an economy-wide equity fund. Each month they look for work, decide whether to retrain into another
occupation (including new ones), whether to pay for AI tools, how much to spend (consumption falls with income rank and rises with
wealth), which firm to buy from, and whether to buy or sell equity. Estates are partly split at death.</li>
<li><b>Firms</b> produce one good per sector from a bundle of occupational tasks that complement one another (CES, σ = 0.7). For every
task they compare the cost of people with the cost of AI, which is only usable where AI capability exceeds the task's complexity in the
dimensions it needs. They forecast demand, hire and fire, set markups from inventory signals, adopt AI organisationally over time, pay
dividends, fail, and enter where profits or shortages are high.</li>
<li><b>AI</b> is sold per unit of work at a nominal price that falls toward a floor (energy and hardware). Part of the revenue buys real
goods; the rest is profit owned through the equity fund. Deploying AI needs some human oversight ("AI operations" jobs), which shrinks as
autonomy rises. AI tools also <i>augment</i> human workers.</li>
<li><b>New work</b>: new occupations appear at a rate that AI itself speeds up, sitting just beyond what AI can currently do but below
a ceiling of human ability; new product sectors appear and win budget share. Demand for each good saturates, so new products matter for jobs.</li>
<li><b>Government</b> taxes wages (progressive), profits, dividends and optionally compute; pays unemployment insurance, means-tested
assistance, UBI, job-guarantee wages and retraining support; can own part of the equity fund; and spends on public services under a
structural-budget rule. Every payment moves money between accounts, so the money stock is conserved exactly (checked every run).</li>
</ul></div>
<h3>Caveats</h3>
<div class="card"><ul>
<li>This is a stylised model for comparing mechanisms and regimes, not a forecast. Magnitudes depend on uncertain parameters: how far AI
capability goes, its cost floor, demand satiation, task complementarity and wage rigidity. The ranking of regimes is more informative than
any single number.</li>
<li>There is no physical capital, land, energy constraint or international trade; the AI price is set on a world market. Without a fixed
factor, cheap AI makes goods cheap, which props up real wages of those still employed.</li>
<li>Monetary policy is off by default (constant money stock), so strong AI is deflationary; real figures are deflated by a chained price index.</li>
<li>Household and firm behaviour follows simple bounded-rationality rules; LLM-driven agents can replace any subset of them (see README).</li>
</ul></div>
"""
