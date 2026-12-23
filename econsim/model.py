"""Vectorised agent-based model of an economy undergoing AI diffusion.

Agents
------
* **Households** (tens of thousands): heterogeneous 4-D ability, an occupation with
  experience, money, shares in the economy-wide equity fund, an AI-tool adoption level.
  Each month they search for jobs, decide whether to retrain into another occupation
  (including brand-new ones), whether to adopt AI tools, how much to consume, which firm to
  buy from, and whether to buy or sell equity.
* **Firms** (hundreds): one sector each; they forecast demand, choose for every task
  whether to use people or AI (cost minimisation over a CES task bundle), hire and fire,
  set prices by markup with inventory feedback, adopt AI organisationally over time, pay
  dividends, go bankrupt, and enter where profits or unmet demand are high.
* **AI provider**: sells AI work by the unit; spends part of revenue on hardware/energy from
  the real economy, the rest is profit owned through the equity fund.
* **Government**: taxes, unemployment insurance, UBI, job guarantee, retraining support,
  public consumption, sovereign wealth fund. Can run deficits.
* **Equity fund**: owns all firms and the AI provider; households and the sovereign fund
  hold units; units trade in a simple clearing market.

Money is stock-flow consistent: every payment moves money between accounts, so the sum of
all balances is constant (``money_check``). One step is one month.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Iterable

import numpy as np

from . import catalog
from .config import SimConfig, POLICY_PRESETS

UNEMP, EMP, TRAIN, JG = 0, 1, 2, 3
D = 4
COG, SOC, PHY, CRE = range(4)


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def group_cumsum(keys_sorted: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Cumulative sum of ``vals`` restarting at every change of ``keys_sorted``."""
    n = len(vals)
    if n == 0:
        return vals.astype(float)
    cs = np.cumsum(vals)
    new = np.empty(n, dtype=bool)
    new[0] = True
    new[1:] = keys_sorted[1:] != keys_sorted[:-1]
    gid = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    base = cs[starts] - vals[starts]
    return cs - base[gid]


def gini(x: np.ndarray) -> float:
    x = np.sort(np.clip(np.asarray(x, dtype=float), 0, None))
    n = len(x)
    s = x.sum()
    if n == 0 or s <= 0:
        return 0.0
    return float((2.0 * np.sum(np.arange(1, n + 1) * x)) / (n * s) - (n + 1.0) / n)


def top_share(x: np.ndarray, q: float) -> float:
    x = np.clip(np.asarray(x, dtype=float), 0, None)
    s = x.sum()
    if s <= 0:
        return 0.0
    k = max(1, int(round(len(x) * q)))
    return float(np.partition(x, len(x) - k)[-k:].sum() / s)


class Economy:
    """The classic model. ``Economy(cfg)`` builds ``econsim.extended.ExtendedEconomy`` instead when
    ``cfg.model == "extended"``; the small methods marked *hook* are what that class overrides."""

    ration_switch = 0.5  # chance that a customer who was turned away stays with the firm that served them

    def __new__(cls, cfg: SimConfig, controllers: Iterable = ()):
        if cls is Economy and cfg.model == "extended":
            from .extended import ExtendedEconomy
            cls = ExtendedEconomy
        elif cfg.model not in ("classic", "extended"):
            raise ValueError("cfg.model must be 'classic' or 'extended'")
        return object.__new__(cls)

    def __init__(self, cfg: SimConfig, controllers: Iterable = ()):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.N, self.F, self.K, self.S = cfg.n_households, cfg.max_firms, cfg.max_occupations, cfg.max_sectors
        self.t = 0
        self.records: list[dict] = []
        self.events: list[dict] = []
        self.controllers = list(controllers)
        self.ai_start = int(round(cfg.ai.start_year * 12))
        self.policy_start = (self.ai_start if cfg.policy_start_year is None
                             else int(round(cfg.policy_start_year * 12)))
        self.baseline_policy = replace(POLICY_PRESETS["welfare_state"])
        self.pol = self.baseline_policy
        self.W0 = 1.0
        self.P = 1.0
        self.living = 1.0  # cost of the subsistence basket relative to the start (indexes guarantees)
        self.infl = 0.0
        self.A = np.zeros(D)
        self.prog = 0.0
        self.gamma = 0.0
        self.kappa = cfg.ai.oversight0
        self.hours = 1.0
        self.ai_price = cfg.ai.cost0
        self.compute_mult = 1.0  # scarcity mark-up on AI work when compute supply binds
        self.compute_used = 0.0  # AI work units bought last month
        self.compute_cap = math.inf
        self._init_catalog()
        self._init_households()
        self._init_equilibrium()
        self._update_tech()
        self.money0 = self.total_money()

    # ==================================================================================
    # Initialisation
    # ==================================================================================
    def _init_catalog(self):
        K, S, rng = self.K, self.S, self.rng
        self.occ_active = np.zeros(K, bool)
        self.occ_req = np.zeros((K, D))
        self.occ_cx = np.zeros(K)
        self.occ_ceiling = np.ones(K)
        self.occ_born = np.zeros(K, int)
        self.occ_wage = np.ones(K)
        self.occ_names: list[str] = [""] * K
        self.occ_u = np.zeros(K)
        self.occ_v = np.zeros(K)
        self.occ_jf = np.full(K, 0.3)
        self.occ_vac_head = np.zeros(K)
        self.n_occ = 0
        for name, (req, cx) in catalog.OCCUPATIONS.items():
            self._add_occupation(name, np.array(req, float), cx, born=-1)
        self.aiops = self.occ_names.index(catalog.AI_OPS)
        self.n_occ_init = self.n_occ
        # occupations AI is never used for (trust/regulation/preference): most social ones
        n_init = self.n_occ
        n_ho = int(round(self.cfg.ai.human_only_share * (n_init - 1)))
        score = self.occ_req[:n_init, SOC] + 0.1 * rng.random(n_init)
        score[self.aiops] = -1
        if n_ho > 0:
            self.occ_ceiling[np.argsort(-score)[:n_ho]] = 0.0

        self.sec_active = np.zeros(S, bool)
        self.sec_names: list[str] = [""] * S
        self.sec_w = np.zeros((S, K))  # raw task weights
        self.sec_w_target = np.zeros((S, K))
        self.sec_share = np.zeros(S)  # raw discretionary budget share
        self.sec_share_target = np.zeros(S)
        self.sec_sub = np.zeros(S)  # subsistence bundle weights
        self.sec_gov = np.zeros(S)
        self.sec_p0 = np.ones(S)  # base price for real aggregates
        self.sec_born = np.zeros(S, int)
        self.n_sec = 0
        for name, (ess, sub, share, gov, tasks) in catalog.SECTORS.items():
            s = self.n_sec
            self.n_sec += 1
            self.sec_active[s] = True
            self.sec_names[s] = name
            for oname, w in tasks.items():
                self.sec_w[s, self.occ_names.index(oname)] = w
            self.sec_w_target[s] = self.sec_w[s]
            self.sec_share[s] = self.sec_share_target[s] = share
            self.sec_sub[s] = sub
            self.sec_gov[s] = gov
            self.sec_born[s] = -1
        self.ai_supply = np.zeros(S)
        for name, w in catalog.AI_SUPPLY_SECTORS.items():
            self.ai_supply[self.sec_names.index(name)] = w

    def _add_occupation(self, name, req, cx, born, ceiling=None, wage=None):
        k = self.n_occ
        if k >= self.K:
            return None
        self.n_occ += 1
        req = np.clip(req, 0, None)
        self.occ_req[k] = req / req.sum()
        self.occ_cx[k] = cx
        self.occ_active[k] = True
        self.occ_born[k] = born
        self.occ_names[k] = name
        if ceiling is None:
            ceiling = 1.0 - 0.4 * self.occ_req[k, SOC]
        self.occ_ceiling[k] = ceiling
        if wage is not None:
            self.occ_wage[k] = wage
        return k

    @property
    def alpha(self) -> np.ndarray:
        tot = self.sec_w.sum(1, keepdims=True)
        return np.divide(self.sec_w, tot, out=np.zeros_like(self.sec_w), where=tot > 0)

    @property
    def occ_comp(self):  # how much AI tools complement the occupation
        r = self.occ_req
        return np.clip(r[:, COG] + r[:, CRE] + 0.5 * r[:, SOC], 0, 1)

    @property
    def occ_train(self):  # base months to train into an occupation
        return (3.0 + 18.0 * self.occ_cx) * self.cfg.retrain_time

    def _init_households(self):
        N, rng, start = self.N, self.rng, self.cfg.start
        sd = start.skill_spread
        corr = np.full((D, D), 0.35) + 0.65 * np.eye(D)
        L = np.linalg.cholesky(corr)
        z = rng.standard_normal((N, D)) @ L.T
        self.h_abil = np.exp(sd * z - sd * sd / 2)
        self.h_occ = np.zeros(N, int)
        self.h_exp = rng.exponential(60.0, N)
        self.h_status = np.full(N, UNEMP, int)
        self.h_firm = np.full(N, -1, int)
        self.h_money = np.zeros(N)
        self.h_units = np.zeros(N)
        self.h_adopt = np.zeros(N)
        self.h_adopting = np.zeros(N, bool)
        self.h_unemp_dur = np.zeros(N)
        self.h_ui_left = np.zeros(N)
        self.h_last_wage = np.zeros(N)
        self.h_wage = np.zeros(N)
        self.h_train_left = np.zeros(N)
        self.h_train_target = np.full(N, -1, int)
        self.h_yperm = np.ones(N)
        self.h_inc = np.zeros(N)
        self.h_cons_real = np.zeros(N)
        self.h_ess_real = np.zeros(N)
        self.h_spend_adj = np.ones(N)  # controllers can scale consumption
        self.h_prod = np.ones(N)
        self.h_prod_noaug = np.ones(N)
        self.h_aug = np.ones(N)
        self.h_pref = np.full((N, self.S), -1, int)
        # equity: 35% hold nothing, the rest Pareto distributed (top-heavy)
        holders = rng.random(N) > start.no_equity_share
        u = rng.pareto(start.wealth_tail, N) + 1.0
        units = np.where(holders, u, 0.0)
        self.units_total = 100.0 * N
        self.h_units = units / units.sum() * self.units_total
        self.gov_units = 0.0

    def _init_equilibrium(self):
        """Solve for wages, occupational choice and firm sizes that roughly clear markets."""
        cfg, rng, N = self.cfg, self.rng, self.N
        sigma, mu0 = cfg.task_sigma, cfg.markup0
        occ = np.flatnonzero(self.occ_active)
        occ = occ[occ != self.aiops]
        secs = np.flatnonzero(self.sec_active)
        alpha = self.alpha[np.ix_(secs, occ)]
        match = self.h_abil @ self.occ_req[occ].T
        eta = 0.5 + 2.0 * self.occ_cx[occ]
        prod_all = match ** eta
        logp = np.log(prod_all)
        noise = rng.gumbel(size=prod_all.shape) / 6.0
        g = self.pol.gov_consumption
        sub_frac = 0.38
        ess_w = self.sec_sub[secs] / self.sec_sub[secs].sum()
        exp_share = (1 - g) * (sub_frac * ess_w + (1 - sub_frac) * self.sec_share[secs]) + g * self.sec_gov[secs]
        w = 0.6 + 0.8 * self.occ_cx[occ]
        inp = self._input_cost_factor(secs)  # unit cost / unit labour cost
        for _ in range(80):
            choice = np.argmax(np.log(w) + logp + noise, axis=1)
            Sj = np.bincount(choice, weights=prod_all[np.arange(N), choice], minlength=len(occ))
            Cs = (alpha * w ** (1 - sigma)).sum(1) ** (1 / (1 - sigma))
            exp_share = self._demand_shares(secs, exp_share)
            ys = exp_share / ((1 + mu0) * Cs * inp)
            Dshape = (ys[:, None] * alpha * (w[None, :] / Cs[:, None]) ** (-sigma)).sum(0)
            scale = self._initial_employment() * Sj.sum() / Dshape.sum()
            Dj = Dshape * scale
            w *= np.clip((Dj / np.maximum(Sj, 1e-9)) ** 0.25, 0.85, 1.2)
            w /= (w * Sj).sum() / Sj.sum()
        Cs = (alpha * w ** (1 - sigma)).sum(1) ** (1 / (1 - sigma))
        Cs = Cs * inp
        Ys = scale * exp_share / ((1 + mu0) * Cs)
        self.occ_wage[occ] = w
        self.occ_wage[self.aiops] = 1.3
        self.h_occ = occ[choice]

        # ---- firms ----
        F = self.F
        self.f_alive = np.zeros(F, bool)
        self.f_sector = np.full(F, -1, int)
        self.f_money = np.zeros(F)
        self.f_inv = np.zeros(F)
        self.f_price = np.ones(F)
        self.f_markup = np.full(F, mu0)
        self.f_mc = np.ones(F)
        self.f_Z = np.ones(F)
        self.f_exp_d = np.zeros(F)
        self.f_ready = np.zeros(F)
        self.f_ready_target = np.full(F, np.nan)  # controller override
        self.f_prod_bias = np.ones(F)  # controller override
        self.f_payout = np.full(F, cfg.payout)
        self.f_age = np.zeros(F)
        self.f_distress = np.zeros(F)
        self.f_small = np.zeros(F)
        self.f_cost_ema = np.zeros(F)
        self.f_rev_ema = np.zeros(F)
        self.f_profit_ema = np.zeros(F)
        self.f_output = np.zeros(F)
        self.f_sales = np.zeros(F)
        self.f_demand = np.zeros(F)
        self.f_revenue = np.zeros(F)
        self.f_cost = np.zeros(F)
        self.f_Ht = np.zeros((F, self.K))
        self.f_At = np.zeros((F, self.K))
        self.f_H = np.zeros((F, self.K))
        self.f_A = np.zeros((F, self.K))
        self.f_llm = np.zeros(F, bool)

        n0 = cfg.n_firms
        nominal = Ys * (1 + mu0) * Cs
        alloc = np.maximum(3, np.floor(n0 * nominal / nominal.sum())).astype(int)
        fid = 0
        Ht = np.zeros((F, len(occ)))
        for si, s in enumerate(secs):
            sizes = rng.lognormal(0, 0.7, alloc[si])
            sizes = sizes / sizes.sum() * Ys[si]
            for y in sizes:
                if fid >= F:
                    break
                z = float(np.exp(rng.normal(0, 0.04)))
                self._spawn_firm(fid, s, money=0.0, exp_d=y, z=z)
                self.f_mc[fid] = Cs[si] / z
                self.f_price[fid] = (1 + mu0) * self.f_mc[fid]
                self.f_inv[fid] = cfg.inventory_target * y
                self.f_cost_ema[fid] = y * Cs[si] / z
                self.f_money[fid] = cfg.cash_buffer * 1.3 * self.f_cost_ema[fid]
                self.f_rev_ema[fid] = y * self.f_price[fid]
                Ht[fid] = y / z * alpha[si] * (w / (Cs[si] / inp[si])) ** (-sigma)
                fid += 1
        self.f_Ht[:, occ] = Ht
        for s in secs:
            self.sec_p0[s] = np.mean(self.f_price[self.f_sector == s])

        # ---- assign workers to firms (cumulative-sum matching per occupation) ----
        self._update_tech()
        self._update_productivity()
        self.h_status[:] = UNEMP
        self._match(np.arange(N), self.f_Ht.copy(), cap_frac=np.ones(self.K), selective=False)
        self.h_unemp_dur[self.h_status == UNEMP] = rng.exponential(3.0, (self.h_status == UNEMP).sum())

        # ---- preferred firms by capacity ----
        for s in secs:
            fs = np.flatnonzero(self.f_sector == s)
            p = self.f_exp_d[fs] / self.f_exp_d[fs].sum()
            self.h_pref[:, s] = rng.choice(fs, size=N, p=p)

        # ---- incomes and money holdings near the consumption steady state ----
        self._pay_wages_estimate()
        gdp = float((self.f_exp_d * self.f_price).sum())
        self.gdp_ema = gdp
        self.cons_ema = gdp * (1 - g)
        profit = gdp * mu0 / (1 + mu0) * (1 - self.pol.corporate_tax)
        self.div_ema = profit / self.units_total
        div_i = self.h_units * self.div_ema * (1 - self.pol.dividend_tax)
        y = np.where(self.h_status == EMP, self.h_wage * (1 - 0.18), 0.5 * self.occ_wage[self.h_occ]) + div_i
        y = np.maximum(y, 0.2)
        self.h_yperm = y.copy()
        mpc = self._mpc()
        Lt = cfg.liquidity_months * y
        target = Lt + (1 - mpc) * y / cfg.wealth_spend
        self.h_money = np.minimum(target, 2.0 * Lt) * rng.lognormal(0, 0.25, N) * cfg.start.savings
        self.h_last_wage = np.where(self.h_wage > 0, self.h_wage, 0.8 * self.occ_wage[self.h_occ])
        self.h_ui_left[self.h_status == UNEMP] = self.pol.ui_months

        self.gov_money = 0.0
        self.ai_money = 0.0
        self.fund_cash = 0.3 * gdp
        self.unit_prem = 0.0
        self.ubi_pot = 0.0
        self.swf_pot = 0.0
        self.sub_cost_ref = cfg.subsistence * float(np.mean(self.f_price[self.f_alive]))
        self.rev_trend = g * gdp
        self.mp_anchor = 0.0  # monetary policy's shift of the public-money target (annual GDP)
        self.heli = 0.0
        self.sec_sat = None
        self.transfer_trend = 0.0
        self.ai_rev_ema = 0.0
        self._h_cost = self.occ_wage.copy()
        self._a_cost = np.full(self.K, np.inf)

    # ---- hooks for the starting equilibrium ----
    def _input_cost_factor(self, secs):
        """Hook: unit cost relative to unit labour cost, by sector (energy and imports)."""
        return np.ones(len(secs))

    def _demand_shares(self, secs, exp_share):
        """Hook: share of all sales going to each sector."""
        return exp_share

    def _initial_employment(self):
        """Hook: share of the labour supply in work at the start."""
        return 0.955

    def _spawn_firm(self, f, s, money, exp_d, z, ready=0.0, price=None):
        self.f_alive[f] = True
        self.f_sector[f] = s
        self.f_money[f] = money
        self.f_exp_d[f] = exp_d
        self.f_Z[f] = z
        self.f_inv[f] = 0.0
        self.f_markup[f] = self.cfg.markup0
        self.f_ready[f] = ready
        self.f_ready_target[f] = np.nan
        self.f_prod_bias[f] = 1.0
        self.f_payout[f] = self.cfg.payout
        self.f_age[f] = 0
        self.f_distress[f] = 0
        self.f_small[f] = 0
        self.f_Ht[f] = 0
        self.f_At[f] = 0
        self.f_H[f] = 0
        self.f_A[f] = 0
        if price is not None:
            self.f_price[f] = price
            self.f_mc[f] = price / (1 + self.cfg.markup0)
        self.f_cost_ema[f] = exp_d * self.f_mc[f]
        self.f_rev_ema[f] = exp_d * self.f_price[f]
        self.f_profit_ema[f] = 0.0

    def _pay_wages_estimate(self):
        emp = self.h_status == EMP
        self.h_wage = np.where(emp, self.occ_wage[self.h_occ] * self.h_prod_noaug * self.h_aug ** 0.5, 0.0)

    # ==================================================================================
    # Main loop
    # ==================================================================================
    def run(self, months: int | None = None, progress: bool = False):
        months = self.cfg.months if months is None else months
        for _ in range(months):
            self.step()
            if progress and self.t % 60 == 0:
                r = self.records[-1]
                print(f"  t={self.t:4d} u={r['unemployment']:.3f} gdp={r['gdp_real']:.0f} "
                      f"ai_share={r['ai_task_share']:.2f} labor_share={r['labor_share']:.2f}")
        return self

    def step(self):
        if self.t == self.policy_start:
            self._activate_policy()
        self.flow = {k: 0.0 for k in (
            "wages", "income_tax", "corp_tax", "div_tax", "compute_tax", "wealth_tax", "estate_tax",
            "ui", "ubi", "assist", "jg", "stipend", "tuition_sub", "gov_cons", "swf_div", "compute", "subs",
            "ai_hw", "dividends", "swf_gov_div", "cons_nom", "cons_real", "gov_real", "ai_real", "hires", "layoffs",
            "bankrupt", "entries", "retrain_starts", "ai_profit")}
        self._update_tech()
        self._innovate()
        self._demographics()
        self._run_controllers("month_start")
        self._household_ai_adoption()
        self._update_productivity()
        self._firm_plan()
        self._labor_market()
        self._update_productivity()
        self._production()
        self._government_transfers()
        self._run_controllers("pre_consumption")
        self._goods_market()
        self._firm_finance()
        self._ai_provider()
        self._capital_market()
        self._government_close()
        self._firm_entry()
        self._record()
        if self.t % 12 == 11:
            self._run_controllers("year_end")
        self.t += 1

    def _run_controllers(self, phase):
        for c in self.controllers:
            c.on_phase(self, phase)

    def _activate_policy(self):
        self.pol = replace(self.cfg.policy)
        if self.pol.swf_initial > 0:
            new = self.pol.swf_initial / (1 - self.pol.swf_initial) * self.units_total
            self.gov_units += new
            self.units_total += new

    # ==================================================================================
    # Technology & innovation
    # ==================================================================================
    def _update_tech(self):
        ai = self.cfg.ai
        yrs = (self.t - self.ai_start) / 12.0
        if not ai.enabled or yrs < 0:
            self.A = np.zeros(D)
            self.gamma = 0.0
            self.kappa = ai.oversight0
            self.ai_price = ai.cost0 * self.W0 * self._nominal_path()
            self.aiq = np.zeros(self.K)
            self.prog = 0.0
        else:
            start, mx, mid = np.array(ai.cap_start), np.array(ai.cap_max), np.array(ai.mid_years)
            x0 = logistic(-mid / ai.steep_years)
            L = (logistic((yrs - mid) / ai.steep_years) - x0) / (1 - x0)
            self.A = start + (mx - start) * L
            self.prog = float(self.A.mean())
            self.gamma = ai.augmentation_max * max(0.0, self.A[COG] - start[COG])
            self.kappa = ai.oversight_min + (ai.oversight0 - ai.oversight_min) * math.exp(-yrs / ai.autonomy_years)
            # compute is priced on a global market: nominal path = cost decline x target inflation
            self.ai_price = ai.cost0 * self.W0 * self._nominal_path() * max(ai.cost_floor, (1 - ai.cost_decline) ** yrs)
            self.compute_cap = self._compute_capacity(yrs)
            if math.isfinite(self.compute_cap):
                # limited compute: the price moves until the work firms buy fits capacity
                if self.compute_used > 0:
                    ratio = self._ai_wanted() / self.compute_cap
                    self.compute_mult = float(np.clip(self.compute_mult * ratio ** ai.scarcity_speed, 1.0, 100.0))
                self.ai_price *= self.compute_mult
            gap = (self.A[None, :] - self.occ_cx[:, None]) / ai.softness
            logq = (self.occ_req * np.log(logistic(gap) + 1e-12)).sum(1)
            q = np.exp(logq)
            lo, hi = ai.usable_quality
            q = self.occ_ceiling * q * np.clip((q - lo) / (hi - lo), 0, 1)
            q[q < 0.02] = 0.0
            q[self.aiops] = 0.0
            q[~self.occ_active] = 0.0
            self.aiq = q
        pol = self.pol
        self.hours = 1.0 - (1.0 - pol.work_hours) * min(1.0, self.prog / 0.5)

    def _compute_capacity(self, yrs):
        """Hook: AI work the world's computers can do for this economy, ``yrs`` years after AI arrived."""
        ai = self.cfg.ai
        return math.inf if ai.compute_growth is None else ai.compute_start * self.N * (1 + ai.compute_growth) ** yrs

    def _ai_wanted(self):
        """Hook: AI work firms wanted to buy last month."""
        return self.compute_used

    def _nominal_path(self):
        return (1 + self.cfg.inflation_target) ** (self.t / 12)

    def _innovate(self):
        inn, rng = self.cfg.innovation, self.rng
        boost = 1.0 + inn.ai_acceleration * self.prog
        r = 2 * math.log(19) / (inn.diffusion_years * 12)
        # grow new tasks/sectors toward their targets (logistic diffusion)
        grow = (self.sec_w_target > self.sec_w * 1.0001) & (self.sec_w > 0)
        if grow.any():
            w, T = self.sec_w[grow], self.sec_w_target[grow]
            self.sec_w[grow] = np.minimum(T, w + r * w * (1 - w / T))
        g2 = (self.sec_share_target > self.sec_share * 1.0001) & (self.sec_share > 0)
        if g2.any():
            w, T = self.sec_share[g2], self.sec_share_target[g2]
            self.sec_share[g2] = np.minimum(T, w + r * w * (1 - w / T))
        if self.t < 12:  # let the economy settle before innovation starts
            return
        for _ in range(rng.poisson(inn.new_occ_per_year / 12 * boost)):
            s = rng.choice(np.flatnonzero(self.sec_active), p=self._sector_sizes())
            self._new_task(s)
        for _ in range(rng.poisson(inn.new_sector_per_year / 12 * boost)):
            self._new_sector()

    def _sector_sizes(self):
        act = np.flatnonzero(self.sec_active)
        size = np.array([self.f_exp_d[self.f_alive & (self.f_sector == s)].sum() for s in act]) + 1e-9
        return size / size.sum()

    def _frontier_cx(self, req):
        """Complexity just beyond what AI can do now for a task with requirements ``req``."""
        inn = self.cfg.innovation
        base = float(req @ self.A) if self.cfg.ai.enabled else 0.0
        cx = max(0.35 + 0.3 * self.rng.random(), base + self.rng.uniform(*inn.frontier_gap))
        return min(cx, inn.human_cx_max * (0.85 + 0.15 * self.rng.random()))

    def _new_task(self, s, weight=None, label=None):
        rng, inn = self.rng, self.cfg.innovation
        used = self.sec_w[s] > 0
        base_req = (self.alpha[s][:, None] * self.occ_req).sum(0)
        req = rng.dirichlet(1.0 + 8.0 * base_req)
        cx = self._frontier_cx(req)
        ceiling = 0.0 if rng.random() < self.cfg.ai.human_only_share else None
        wage = 1.15 * float(np.average(self.occ_wage[used], weights=self.alpha[s][used]))
        name = label or f"New role {self.n_occ - len(catalog.OCCUPATIONS) + 1} ({self.sec_names[s]})"
        k = self._add_occupation(name, req, cx, born=self.t, ceiling=ceiling, wage=wage)
        if k is None:
            return None
        x = weight if weight is not None else rng.uniform(*inn.new_task_weight)
        tot = self.sec_w[s].sum()
        target = x / (1 - x) * tot
        self.sec_w_target[s, k] = target
        self.sec_w[s, k] = 0.05 * target
        self.events.append({"t": self.t, "type": "new_occupation", "name": name, "sector": self.sec_names[s],
                            "complexity": round(cx, 3)})
        return k

    def _new_sector(self):
        rng, inn = self.rng, self.cfg.innovation
        if self.n_sec >= self.S:
            return
        s = self.n_sec
        self.n_sec += 1
        self.sec_active[s] = True
        self.sec_names[s] = f"New product {s - len(catalog.SECTORS) + 1}"
        self.sec_born[s] = self.t
        # mix of existing occupations (skewed to cognitive/creative/social) plus new roles
        act = np.flatnonzero(self.occ_active)
        act = act[act != self.aiops]
        p = 0.2 + self.occ_req[act, COG] + self.occ_req[act, CRE] + 0.5 * self.occ_req[act, SOC]
        pick = rng.choice(act, size=min(len(act), rng.integers(4, 8)), replace=False, p=p / p.sum())
        self.sec_w[s, pick] = rng.dirichlet(np.ones(len(pick)))
        self.sec_w_target[s] = self.sec_w[s]
        for _ in range(rng.integers(1, 3)):
            k = self._new_task(s, weight=rng.uniform(0.15, 0.3))
            if k is not None:
                self.sec_w[s, k] = self.sec_w_target[s, k] * 0.3
        share = rng.uniform(*inn.new_sector_share)
        tot = self.sec_share[self.sec_active].sum() - 0.0
        self.sec_share_target[s] = share / (1 - share) * tot
        self.sec_share[s] = 0.05 * self.sec_share_target[s]
        self.sec_sub[s] = 0.0
        self.sec_gov[s] = 0.0
        if self.sec_sat is not None:
            self.sec_sat[s] = self.cfg.satiation * share * self.sat_ref * self.sec_p0[s] / max(self.sec_p0[s], 1e-9) / \
                max(float(self.sec_p0[self.sec_active].mean()), 1e-9)
        # base price from current wage-cost level
        alpha = self.alpha[s]
        Cs = float((alpha * self.occ_wage ** (1 - self.cfg.task_sigma)).sum() ** (1 / (1 - self.cfg.task_sigma)))
        price = (1 + self.cfg.markup0) * Cs
        self.sec_p0[s] = price / self.P
        # seed firms
        spend = self.sec_share[s] / max(self.sec_share[self.sec_active].sum(), 1e-9) * self.cons_ema * 0.5
        n_new = 4
        for _ in range(n_new):
            f = self._free_firm_slot()
            if f is None:
                break
            exp_d = max(spend / price / n_new, 1e-3)
            cap = min(max(self.fund_cash, 0.0), 3.0 * exp_d * Cs)
            self.fund_cash -= cap
            self._spawn_firm(f, s, money=cap, exp_d=exp_d, z=float(np.exp(self.rng.normal(0, 0.05))) * self._tfp_level(),
                             ready=self._entrant_readiness(s), price=price)
            self.flow["entries"] += 1
        fs = np.flatnonzero(self.f_alive & (self.f_sector == s))
        if len(fs):
            self.h_pref[:, s] = rng.choice(fs, size=self.N)
        self.events.append({"t": self.t, "type": "new_sector", "name": self.sec_names[s], "share": round(share, 3)})

    def _tfp_level(self):
        return (1 + self.cfg.tfp_growth) ** (self.t / 12)

    def _free_firm_slot(self):
        free = np.flatnonzero(~self.f_alive)
        return int(free[0]) if len(free) else None

    def _entrant_readiness(self, s):
        if not self.cfg.ai.enabled or self.t < self.ai_start:
            return 0.0
        fs = self.f_alive & (self.f_sector == s)
        avg = float(self.f_ready[fs].mean()) if fs.any() else 0.0
        if self.cfg.ai.ai_native_entrants:
            return max(avg, min(0.9, 1.2 * self.prog))
        return avg

    # ==================================================================================
    # Households: demographics, AI adoption, productivity
    # ==================================================================================
    def _demographics(self):
        cfg, rng = self.cfg, self.rng
        p = 1.0 / (cfg.retire_years * 12)
        idx = np.flatnonzero(rng.random(self.N) < p)
        if len(idx) == 0:
            return
        # inheritance (with optional estate tax); the heir is a new young worker
        tax = self.pol.estate_tax
        if tax > 0:
            t = tax * np.clip(self.h_money[idx], 0, None)
            self.h_money[idx] -= t
            self.gov_money += t.sum()
            self.flow["estate_tax"] += t.sum()
        # estates are split: part goes to other households (siblings in other households)
        if cfg.bequest_split > 0:
            m_out = cfg.bequest_split * np.maximum(self.h_money[idx], 0)
            u_out = cfg.bequest_split * self.h_units[idx]
            self.h_money[idx] -= m_out
            self.h_units[idx] -= u_out
            rec = rng.integers(0, self.N, size=(len(idx), 2))
            np.add.at(self.h_money, rec.ravel(), np.repeat(m_out / 2, 2))
            np.add.at(self.h_units, rec.ravel(), np.repeat(u_out / 2, 2))
        sd = cfg.start.skill_spread
        corr = np.full((D, D), 0.35) + 0.65 * np.eye(D)
        z = rng.standard_normal((len(idx), D)) @ np.linalg.cholesky(corr).T
        self.h_abil[idx] = np.exp(sd * z - sd * sd / 2)
        self.h_status[idx] = TRAIN
        self.h_firm[idx] = -1
        self.h_exp[idx] = 0
        self.h_unemp_dur[idx] = 0
        self.h_ui_left[idx] = 0
        self.h_adopt[idx] = min(1.0, 0.8 * self.prog) if self.cfg.ai.enabled else 0.0
        self.h_adopting[idx] = False
        self.h_spend_adj[idx] = 1.0
        target, months, _ = self._choose_occupation(idx, entrants=True)
        self.h_train_target[idx] = target
        self.h_train_left[idx] = months

    def _household_ai_adoption(self):
        ai, rng = self.cfg.ai, self.rng
        if not ai.enabled or self.t < self.ai_start or self.gamma <= 0:
            return
        cand = np.flatnonzero((self.h_adopt < 1) & ~self.h_adopting & (self.h_status != TRAIN))
        if len(cand):
            occ = self.h_occ[cand]
            share = np.bincount(self.h_occ, weights=(self.h_adopt > 0.5).astype(float), minlength=self.K) / \
                np.maximum(np.bincount(self.h_occ, minlength=self.K), 1)
            match = (self.h_abil[cand] * self.occ_req[occ]).sum(1)
            sf = match ** ai.augmentation_skill_bias
            gain = self.occ_wage[occ] * self.h_prod_noaug[cand] * \
                ((1 + self.gamma * self.occ_comp[occ] * sf) ** 0.5 - 1)
            cost = ai.adoption_cost * self.W0 * self.P
            p = (0.01 + 0.2 * share[occ]) * (gain > cost)
            go = cand[rng.random(len(cand)) < p]
            self.h_adopting[go] = True
        lrn = self.h_adopting
        self.h_adopt[lrn] = np.minimum(1.0, self.h_adopt[lrn] + 0.15)
        self.h_adopting[self.h_adopt >= 1] = False

    def _prod_for(self, idx, occ, exp=None):
        """Productivity (effective units/month) of households ``idx`` in occupations ``occ``."""
        ai = self.cfg.ai
        r = self.occ_req[occ]
        match = (self.h_abil[idx] * r).sum(-1)
        cx = self.occ_cx[occ]
        u = self.h_adopt[idx]
        if u.ndim < match.ndim:
            u = u[:, None]
        bre = np.clip(ai.breadth * u * min(1.0, self.prog), 0, 0.9)
        base = match ** ((0.5 + 2.0 * cx) * (1 - bre))
        if exp is None:
            expf = 1.0
        else:
            floor = 0.6 + 0.3 * bre
            expf = floor + (1 - floor) * (1 - np.exp(-exp / 18.0))
        noaug = base * expf * self.hours
        aug = 1.0 + self.gamma * u * self.occ_comp[occ] * match ** ai.augmentation_skill_bias
        return noaug, aug

    def _update_productivity(self):
        idx = np.arange(self.N)
        noaug, aug = self._prod_for(idx, self.h_occ, self.h_exp)
        self.h_prod_noaug = noaug
        self.h_aug = aug
        self.h_prod = noaug * aug

    # ==================================================================================
    # Firms: planning
    # ==================================================================================
    def _human_cost(self):
        """Firm cost per effective unit of human work, by occupation (augmentation discount)."""
        pool = (self.h_status == EMP) | (self.h_status == UNEMP) | (self.h_status == JG)
        occ = self.h_occ[pool]
        num = np.bincount(occ, weights=self.h_prod[pool] * self.h_aug[pool] ** -0.5, minlength=self.K)
        den = np.bincount(occ, weights=self.h_prod[pool], minlength=self.K)
        disc = np.divide(num, den, out=np.ones(self.K), where=den > 0)
        return self.occ_wage * disc

    def _ai_cost(self, h):
        tax = self.pol.compute_tax
        with np.errstate(divide="ignore"):
            a = np.where(self.aiq > 0, self.ai_price * (1 + tax) / np.maximum(self.aiq, 1e-12) + self.kappa * h[self.aiops],
                         np.inf)
        return a

    def _firm_plan(self):
        cfg = self.cfg
        sigma = cfg.task_sigma
        fa = np.flatnonzero(self.f_alive)
        alpha = self.alpha[self.f_sector[fa]]
        h = self._human_cost()
        a = self._ai_cost(h)
        ratio = np.where(np.isfinite(a), h / np.where(np.isfinite(a), a, 1.0), 0.0)
        with np.errstate(divide="ignore"):
            pref_ai = np.where(ratio > 0, logistic(8.0 * np.log(np.maximum(ratio, 1e-12))), 0.0)
        s = self.f_ready[fa, None] * pref_ai[None, :]
        afin = np.where(np.isfinite(a), a, 0.0)
        c = s * afin[None, :] + (1 - s) * h[None, :]
        c = np.maximum(c, 1e-9)
        C = (alpha * c ** (1 - sigma)).sum(1) ** (1 / (1 - sigma))
        C_noai = (alpha * np.maximum(h, 1e-9)[None, :] ** (1 - sigma)).sum(1) ** (1 / (1 - sigma))
        c_full = np.where(np.isfinite(a), np.minimum(a, h), h)
        C_full = (alpha * np.maximum(c_full, 1e-9)[None, :] ** (1 - sigma)).sum(1) ** (1 / (1 - sigma))
        self.f_savings = np.zeros(self.F)
        self.f_savings[fa] = 1 - C_full / C_noai
        Z = self.f_Z[fa] * self._tfp_level()
        mc = C / Z
        self.f_mc[fa] = 0.7 * self.f_mc[fa] + 0.3 * mc
        # production target from expected demand and inventory gap
        y = self.f_exp_d[fa] * (1 + cfg.inventory_target) - self.f_inv[fa]
        y = np.maximum(0.0, y) * self.f_prod_bias[fa]
        # liquidity: wages are paid before sales; firms can pre-commit part of expected revenue
        afford = np.maximum(self.f_money[fa] + 0.7 * self.f_rev_ema[fa], 0.0)
        y = np.minimum(y, afford / np.maximum(mc, 1e-9))
        E = (y / Z)[:, None] * alpha * (c / C[:, None]) ** (-sigma)
        Ht = (1 - s) * E
        At = s * E
        Ht[:, self.aiops] += self.kappa * At.sum(1)
        self.f_Ht[fa] = Ht
        self.f_At[fa] = At
        self.f_Et = np.zeros((self.F, self.K))
        self.f_Et[fa] = E
        self.f_ytarget = np.zeros(self.F)
        self.f_ytarget[fa] = y
        self._h_cost = h
        self._a_cost = a

    # ==================================================================================
    # Labour market
    # ==================================================================================
    def _match(self, seekers, vac, cap_frac, selective=True):
        """Assign ``seekers`` (household idx) to firms with vacancies ``vac`` (F x K, effective
        units). In each occupation the hireable mass is ``cap_frac * vacancies``. Returns hired idx."""
        K, rng = self.K, self.rng
        if len(seekers) == 0:
            return seekers
        occ = self.h_occ[seekers]
        prod = self.h_prod[seekers]
        if selective:  # firms prefer more productive applicants (noisy screening)
            score = -np.log(np.maximum(prod, 1e-9)) + rng.gumbel(size=len(seekers)) * 0.5
        else:
            score = rng.random(len(seekers))
        order = np.lexsort((score, occ))
        sk, so, sp = seekers[order], occ[order], prod[order]
        cs = group_cumsum(so, sp) - sp  # start of each applicant's interval
        Vj = vac.sum(0)
        hire = cs < cap_frac[so] * Vj[so] - 0.25 * sp  # hire once a quarter of a worker is missing
        sk, so, cs = sk[hire], so[hire], cs[hire]
        if len(sk) == 0:
            return sk
        vf, vj = np.nonzero(vac > 1e-12)
        vv = vac[vf, vj]
        vord = np.lexsort((self._vacancy_order(vf), vj))
        vf, vj, vv = vf[vord], vj[vord], vv[vord]
        vcs = group_cumsum(vj, vv)
        base = np.concatenate([[0.0], np.cumsum(Vj)])[:-1]
        vend = base[vj] + vcs
        pos = base[so] + cs
        loc = np.clip(np.searchsorted(vend, pos, side="right"), 0, len(vf) - 1)
        firm = vf[loc]
        self.h_status[sk] = EMP
        self.h_firm[sk] = firm
        self.h_unemp_dur[sk] = 0
        self.h_ui_left[sk] = 0
        return sk

    def _separate(self, idx, layoff=True):
        if len(idx) == 0:
            return
        self.h_last_wage[idx] = np.maximum(self.h_wage[idx], 1e-3)
        self.h_status[idx] = UNEMP
        self.h_firm[idx] = -1
        self.h_unemp_dur[idx] = 0
        if layoff:
            self.h_ui_left[idx] = self.pol.ui_months

    def _labor_market(self):
        cfg, rng, K, F = self.cfg, self.rng, self.K, self.F
        # --- voluntary quits ---
        emp = np.flatnonzero(self.h_status == EMP)
        quits = emp[rng.random(len(emp)) < self._quit_prob(emp)]
        self._separate(quits, layoff=False)
        # --- layoffs where firms are over target ---
        emp = np.flatnonzero(self.h_status == EMP)
        key = self.h_firm[emp] * K + self.h_occ[emp]
        Hcur = np.bincount(key, weights=self.h_prod[emp], minlength=F * K).reshape(F, K)
        excess = np.maximum(0.0, Hcur - self.f_Ht * 1.05)
        excess = self._layoff_limit(excess, Hcur)
        if (excess > 0).any():
            score = np.log(np.maximum(self.h_prod[emp], 1e-9)) + rng.gumbel(size=len(emp)) * 0.5
            order = np.lexsort((score, key))
            se, sk = emp[order], key[order]
            sp = self.h_prod[se]
            cs = group_cumsum(sk, sp)  # whole interval must fit in the excess: firing rounds down
            fire = cs <= excess.ravel()[sk]
            fired = se[fire]
            self._separate(fired, layoff=True)
            self.flow["layoffs"] += len(fired)
            Hcur = Hcur - np.bincount(sk[fire], weights=sp[fire], minlength=F * K).reshape(F, K)
        # --- vacancies & matching ---
        vac = np.maximum(0.0, self.f_Ht - Hcur)
        vac[~self.f_alive] = 0
        seekers = np.flatnonzero((self.h_status == UNEMP) | (self.h_status == JG))
        # reservation wage: decline jobs paying less than what you'd keep by not working
        offer = self.occ_wage[self.h_occ[seekers]] * self.h_prod_noaug[seekers] * self.h_aug[seekers] ** 0.5
        res = self._reservation_wage(seekers)
        res = np.where(self.h_status[seekers] == JG, np.maximum(res, self._jg_wage()), res)
        seekers = seekers[offer >= res]
        U = np.bincount(self.h_occ[seekers], weights=self.h_prod[seekers], minlength=K)
        V = vac.sum(0)
        cap = np.minimum(1.0, cfg.match_eff * np.sqrt(U / np.maximum(V, 1e-12)))
        hired = self._match(seekers, vac, cap)
        self.flow["hires"] += len(hired)
        # job-finding rate by occupation
        nseek = np.bincount(self.h_occ[seekers], minlength=K)
        nh = np.bincount(self.h_occ[hired], minlength=K)
        jf = np.divide(nh, nseek, out=np.full(K, np.nan), where=nseek > 0)
        self.occ_jf = np.where(np.isnan(jf), self.occ_jf, 0.8 * self.occ_jf + 0.2 * jf)
        # --- job guarantee ---
        if self.pol.job_guarantee:
            jg = (self.h_status == UNEMP) & (self.h_unemp_dur >= self.pol.jg_wait)
            self.h_status[jg] = JG
        else:
            self.h_status[self.h_status == JG] = UNEMP
        # --- wages: occupation-level Phillips curve ---
        emp_m = self.h_status == EMP
        n_emp = np.bincount(self.h_occ[emp_m], minlength=K)
        unemp_m = (self.h_status == UNEMP) | (self.h_status == JG)
        n_un = np.bincount(self.h_occ[unemp_m], weights=np.where(self.h_status[unemp_m] == JG, 0.5, 1.0), minlength=K)
        Hnow = np.bincount(self.h_occ[emp_m], weights=self.h_prod[emp_m], minlength=K)
        avgp = np.divide(Hnow, np.maximum(n_emp, 1), out=np.ones(K), where=n_emp > 0)
        avgp = np.where(avgp > 0, avgp, 1.0)
        vac_left = np.maximum(0.0, self.f_Ht.sum(0) - Hnow) / avgp
        self.occ_vac_head = vac_left
        lab = n_emp + n_un
        u = np.divide(n_un, lab, out=np.zeros(K), where=lab > 0)
        v = np.divide(vac_left, n_emp + vac_left, out=np.zeros(K), where=(n_emp + vac_left) > 0)
        self.occ_u, self.occ_v = u, v
        dlw = self._wage_growth(u, v)
        act = self.occ_active
        mean_w = np.average(self.occ_wage[act], weights=n_emp[act] + 1e-9)
        self.occ_wage[act] = np.clip(self.occ_wage[act] * np.exp(dlw[act]), 0.02 * self.W0 * self.P, 4.0 * mean_w)
        # --- retraining decisions ---
        self._participation()
        self._retraining()
        # --- duration counters ---
        un = (self.h_status == UNEMP) | (self.h_status == JG)
        self.h_unemp_dur[un] += 1
        self.h_exp[self.h_status == EMP] += 1
        tr = self.h_status == TRAIN
        self.h_train_left[tr] -= 1
        done = np.flatnonzero(tr & (self.h_train_left <= 0))
        if len(done):
            self.h_occ[done] = self.h_train_target[done]
            self.h_exp[done] = 0
            self.h_status[done] = UNEMP
            self.h_unemp_dur[done] = 0
            self.h_train_target[done] = -1

    # ---- labour-market hooks ----
    def _quit_prob(self, emp):
        """Hook: monthly chance that each employed household ``emp`` quits."""
        return self.cfg.quit_rate

    def _layoff_limit(self, excess, Hcur):
        """Hook: how much surplus labour firms shed this month."""
        return np.minimum(excess, self.cfg.fire_cap * Hcur + 1.0 + 0.5 * (self.f_Ht < 1e-9) * Hcur)

    def _reservation_wage(self, seekers):
        """Hook: lowest monthly pay each jobseeker accepts."""
        return (np.where(self.h_ui_left[seekers] > 0, self.pol.ui_replacement * self.h_last_wage[seekers], 0.0)
                + 0.3 * self._ubi_amount() + 0.05 * self.W0 * self.P)

    def _vacancy_order(self, vf):
        """Hook: sort key deciding which firms' vacancies in an occupation fill first."""
        return self.rng.random(len(vf))

    def _wage_growth(self, u, v):
        """Hook: monthly log wage growth by occupation given unemployment ``u`` and vacancies ``v``."""
        cfg = self.cfg
        dlw = cfg.wage_phillips * (cfg.natural_u - u) + 0.03 * np.maximum(0.0, v - u)
        dlw = np.where(dlw < 0, dlw * cfg.wage_down_rigidity, dlw)
        return np.clip(dlw, -0.015, 0.03) + cfg.wage_indexation * self.infl

    def _participation(self):
        """Hook: jobseekers leaving and re-entering the labour force."""

    def _occ_prospects(self):
        """Perceived chance of holding a job in each occupation, accounting for the queue of
        unemployed workers and people already training for it."""
        K = self.K
        st = self.h_status
        emp = np.bincount(self.h_occ[st == EMP], minlength=K).astype(float)
        un = np.bincount(self.h_occ[(st == UNEMP) | (st == JG)], minlength=K).astype(float)
        tt = self.h_train_target[(st == TRAIN) & (self.h_train_target >= 0)]
        tr = np.bincount(tt, minlength=K).astype(float)
        vac = self.occ_vac_head
        prob = (emp * (1 - self.cfg.natural_u) + vac) / (emp + un + tr + 1.0)
        self._prospect = np.clip(prob, 0.05, 0.97)
        return self._prospect

    def _occ_value(self, idx, cand, exp=None):
        """Expected monthly earnings of households ``idx`` (n) in candidate occupations (n x C)."""
        noaug, aug = self._prod_for(idx[:, None] if cand.ndim == 2 else idx, cand,
                                    None if exp is None else exp)
        pay = self.occ_wage[cand] * noaug * aug ** 0.5
        return pay * self._occ_prospects()[cand]

    def _choose_occupation(self, idx, entrants=False):
        cfg, rng = self.cfg, self.rng
        act = np.flatnonzero(self.occ_active)
        emp_n = np.bincount(self.h_occ[self.h_status == EMP], minlength=self.K)[act]
        vac = self.occ_v[act] * (emp_n + 1)
        w = vac + 0.02 * emp_n + 0.5
        C = 8 if entrants else 6
        cand = act[rng.choice(len(act), size=(len(idx), C), p=w / w.sum())]
        val = self._occ_value(idx, cand)
        if entrants:
            T = self.occ_train[cand]
        else:
            cur = self.h_occ[idx]
            dist = 0.5 * np.abs(self.occ_req[cur][:, None, :] - self.occ_req[cand]).sum(-1)
            bre = np.clip(cfg.ai.breadth * self.h_adopt[idx] * min(1.0, self.prog), 0, 0.9)[:, None]
            T = self.occ_train[cand] * (0.3 + 0.7 * dist) * (1 - 0.5 * bre)
        T = np.maximum(1.0, np.round(T))
        tuition = cfg.tuition * self.W0 * self.P * (1 - self.pol.retrain_subsidy)
        V = (cfg.retrain_horizon - T) * val - T * tuition
        best = np.argmax(V, axis=1)
        r = np.arange(len(idx))
        return cand[r, best], T[r, best], V[r, best]

    def _retraining(self):
        cfg, rng = self.cfg, self.rng
        st = self.h_status
        unemp_elig = ((st == UNEMP) | (st == JG)) & (self.h_unemp_dur >= 2)
        emp_elig = (st == EMP) & (self.occ_u[self.h_occ] > 0.12)
        p = np.where(unemp_elig, cfg.retrain_consider, np.where(emp_elig, 0.2 * cfg.retrain_consider, 0.0))
        idx = np.flatnonzero(rng.random(self.N) < p)
        if len(idx) == 0:
            return
        target, T, V = self._choose_occupation(idx)
        noaug, aug = self._prod_for(idx, self.h_occ[idx], self.h_exp[idx])
        stay_pay = self.occ_wage[self.h_occ[idx]] * noaug * aug ** 0.5
        stay_prob = np.where(self.h_status[idx] == EMP, 0.97, self._prospect[self.h_occ[idx]])
        if self.pol.job_guarantee:
            stay_pay = np.maximum(stay_pay * stay_prob, self._jg_wage()) / stay_prob
        V_stay = cfg.retrain_horizon * stay_pay * stay_prob
        tuition = cfg.tuition * self.W0 * self.P * (1 - self.pol.retrain_subsidy)
        sub_cost = cfg.subsistence * self.P * 1.3
        stipend = self.pol.retrain_stipend * self.W0 * self.living
        afford = self.h_money[idx] + T * stipend >= 0.5 * T * tuition + 2 * sub_cost
        go = (V > 1.15 * V_stay + 0.5) & afford & (target != self.h_occ[idx])
        g = idx[go]
        if len(g) == 0:
            return
        was_emp = g[self.h_status[g] == EMP]
        self._separate(was_emp, layoff=False)
        self.h_status[g] = TRAIN
        self.h_train_target[g] = target[go]
        self.h_train_left[g] = T[go]
        self.flow["retrain_starts"] += len(g)

    # ---- public helpers used by external controllers (e.g. LLM agents) ----
    def occupation_options(self, i: int, k: int = 4) -> list[dict]:
        """The ``k`` most attractive occupations for household ``i`` (algorithmic valuation),
        with expected pay, perceived job chance, training months and out-of-pocket cost."""
        cfg = self.cfg
        act = np.flatnonzero(self.occ_active)
        idx = np.array([i])
        noaug, aug = self._prod_for(idx[:, None], act[None, :])
        pay = (self.occ_wage[act] * noaug * aug ** 0.5)[0]
        prob = self._occ_prospects()[act]
        cur = self.h_occ[i]
        dist = 0.5 * np.abs(self.occ_req[cur] - self.occ_req[act]).sum(-1)
        T = np.maximum(1.0, np.round(self.occ_train[act] * (0.3 + 0.7 * dist)))
        T[act == cur] = 0
        tuition = cfg.tuition * self.W0 * self.P * (1 - self.pol.retrain_subsidy)
        value = (cfg.retrain_horizon - T) * pay * prob - T * tuition
        order = np.argsort(-value)[:k]
        if cur not in act[order]:
            order = np.r_[np.flatnonzero(act == cur), order[:k - 1]]
        return [{"occupation": self.occ_names[act[j]], "occ_id": int(act[j]),
                 "monthly_pay_if_employed": round(float(pay[j]), 3), "job_chance": round(float(prob[j]), 2),
                 "training_months": int(T[j]), "training_cost_total": round(float(T[j] * tuition), 3),
                 "ai_can_do_share": round(float(self.aiq[act[j]]), 2), "current": bool(act[j] == cur)}
                for j in order]

    def start_training(self, i: int, occ_id: int, months: int):
        """Send household ``i`` into training for ``occ_id`` (quitting any job)."""
        if occ_id == self.h_occ[i] or not self.occ_active[occ_id]:
            return
        if self.h_status[i] == EMP:
            self._separate(np.array([i]), layoff=False)
        self.h_status[i] = TRAIN
        self.h_train_target[i] = occ_id
        self.h_train_left[i] = max(1, int(months))
        if hasattr(self, "flow"):
            self.flow["retrain_starts"] += 1

    # ==================================================================================
    # Production & payroll
    # ==================================================================================
    def _income_tax(self, gross):
        pol = self.pol
        X = pol.income_exempt * self.W0 * self.P
        T = pol.top_threshold * self.W0 * self.P
        return pol.income_tax * np.maximum(0, gross - X) + pol.top_tax * np.maximum(0, gross - T)

    def _production(self):
        cfg, K, F = self.cfg, self.K, self.F
        sigma = cfg.task_sigma
        rho = (sigma - 1) / sigma
        emp = np.flatnonzero(self.h_status == EMP)
        key = self.h_firm[emp] * K + self.h_occ[emp]
        H = np.bincount(key, weights=self.h_prod[emp], minlength=F * K).reshape(F, K)
        # AI deployment limited by oversight staff (part of which can be improvised)
        need = self.kappa * self.f_At.sum(1)
        have = H[:, self.aiops]
        scale = np.where(need > 1e-12, np.minimum(1.0, (have + cfg.improvise * need) / np.maximum(need, 1e-12)), 1.0)
        A = self.f_At * scale[:, None]
        E = H + A
        Et = self.f_Et
        fill = np.divide(np.minimum(E, Et).sum(1), Et.sum(1), out=np.zeros(F), where=Et.sum(1) > 0)
        Eeff = E + cfg.improvise * np.maximum(Et - E, 0) * fill[:, None]
        fa = np.flatnonzero(self.f_alive)
        alpha = self.alpha[self.f_sector[fa]]
        Ee = np.maximum(Eeff[fa], 1e-9)
        with np.errstate(over="ignore", divide="ignore"):
            terms = np.where(alpha > 0, alpha ** (1 / sigma) * Ee ** rho, 0.0)
            tot = terms.sum(1)
            Y = np.where(tot > 0, tot ** (1 / rho), 0.0)
        Y = Y * self.f_Z[fa] * self._tfp_level()
        Y = np.where(self.f_ytarget[fa] > 0, Y, 0.0)
        Y = np.nan_to_num(Y, nan=0.0, posinf=0.0)
        Y = self._limit_output(fa, Y)
        self.f_output[:] = 0
        self.f_output[fa] = Y
        self.f_inv[fa] = self.f_inv[fa] * 0.95 + Y
        self.f_H, self.f_A = H, A
        # wages
        gross = self.occ_wage[self.h_occ[emp]] * self.h_prod_noaug[emp] * self.h_aug[emp] ** 0.5
        gross = self._firm_pay(emp, gross)
        if self.pol.min_wage > 0:
            gross = np.maximum(gross, self.pol.min_wage * self.W0 * self.living * self.hours)
        self.h_wage[:] = 0
        self.h_wage[emp] = gross
        tax = self._income_tax(gross)
        self.h_money[emp] += gross - tax
        self.h_inc[emp] += gross - tax
        wage_bill = np.bincount(self.h_firm[emp], weights=gross, minlength=F)
        # compute bill
        units = np.divide(A, np.maximum(self.aiq, 1e-12)[None, :], out=np.zeros_like(A), where=self.aiq[None, :] > 0)
        compute = units.sum(1) * self.ai_price
        self.compute_used = float(units.sum())
        ctax = compute * self.pol.compute_tax
        self.f_money -= wage_bill + compute + ctax
        self.f_cost = wage_bill + compute + ctax
        self.ai_money += compute.sum()
        self.gov_money += tax.sum() + ctax.sum()
        self.flow["wages"] += gross.sum()
        self.flow["income_tax"] += tax.sum()
        self.flow["compute"] += compute.sum()
        self.flow["compute_tax"] += ctax.sum()
        self._other_costs(fa, Y)

    # ---- production hooks ----
    def _limit_output(self, fa, Y):
        """Hook: output of living firms ``fa`` after limits other than labour and AI."""
        return Y

    def _firm_pay(self, emp, gross):
        """Hook: pay of employed households ``emp`` after firm-specific pay policies."""
        return gross

    def _other_costs(self, fa, Y):
        """Hook: pay for inputs other than labour and AI work."""

    # ==================================================================================
    # Government transfers
    # ==================================================================================
    def _ubi_amount(self):
        return self.pol.ubi * self.W0 * self.living + self.ubi_pot / self.N

    def _jg_wage(self):
        return self.pol.jg_wage * self.W0 * self.living

    def _government_transfers(self):
        pol, N = self.pol, self.N
        st = self.h_status
        pay = np.zeros(N)
        # unemployment insurance
        ui_m = ((st == UNEMP) | (st == TRAIN)) & (self.h_ui_left > 0)
        ui = np.where(ui_m, np.minimum(pol.ui_replacement * self.h_last_wage, 2.0 * self.W0 * self.P), 0.0)
        self.h_ui_left[ui_m] -= 1
        pay += ui
        # job guarantee wages (public services, counted as government consumption)
        jg = np.where(st == JG, self._jg_wage() * self.hours, 0.0)
        pay += jg
        # retraining stipend
        stip = np.where(st == TRAIN, pol.retrain_stipend * self.W0 * self.living, 0.0)
        pay += stip
        # universal payments: UBI floor + earmarked pots + sovereign-fund social dividend
        ubi = self._ubi_amount()
        swf = self.swf_pot / N
        heli = self.heli / N
        pay += ubi + swf + heli
        # means-tested social assistance: tops income up to a multiple of subsistence cost
        assist = np.zeros(N)
        if pol.assistance > 0:
            floor = pol.assistance * self.sub_cost_ref
            inc = self.h_inc + pay
            poor = (inc < floor) & (self.h_money < 2 * floor) & (st != EMP)
            assist = np.where(poor, floor - inc, 0.0)
            pay += assist
        self.h_money += pay
        self.h_inc += pay
        total = pay.sum()
        self.gov_money -= total
        self.flow["ui"] += ui.sum()
        self.flow["jg"] += jg.sum()
        self.flow["stipend"] += stip.sum()
        self.flow["ubi"] += ubi * N + heli * N
        self.flow["swf_div"] += swf * N
        self.flow["assist"] += assist.sum()
        self.ubi_pot = 0.0
        self.swf_pot = 0.0
        # wealth tax (annual rate, collected monthly)
        if pol.wealth_tax > 0:
            wealth = self.h_money + self.h_units * self.unit_price
            base = np.maximum(0, wealth - pol.wealth_threshold * self.W0 * self.P)
            wt = np.minimum(pol.wealth_tax / 12 * base, np.maximum(self.h_money, 0))
            self.h_money -= wt
            self.gov_money += wt.sum()
            self.flow["wealth_tax"] += wt.sum()

    # ==================================================================================
    # Goods market
    # ==================================================================================
    def _mpc(self):
        cfg = self.cfg
        med = np.median(self.h_yperm)
        return np.clip(cfg.mpc_base - cfg.mpc_slope * np.log(np.maximum(self.h_yperm, 1e-6) / med), 0.5, 0.98)

    def _goods_market(self):
        cfg, rng, N = self.cfg, self.rng, self.N
        has_firm = np.bincount(self.f_sector[self.f_alive], minlength=self.S) > 0
        secs = np.flatnonzero(self.sec_active & has_firm)
        # permanent income & budgets
        self.h_yperm = 0.9 * self.h_yperm + 0.1 * np.maximum(self.h_inc, 0)
        self.h_inc_last = self.h_inc.copy()
        self.h_inc[:] = 0
        mpc = self._mpc()
        Lt = cfg.liquidity_months * self.h_yperm
        self._fix_prefs(secs)
        pref = self.h_pref[:, secs]
        price = self.f_price[pref]
        sub_w = self.sec_sub[secs]
        sub_cost = cfg.subsistence * (price * sub_w).sum(1)
        m = np.maximum(self.h_money, 0)
        # tuition for those in training (education services)
        tr = self.h_status == TRAIN
        tuition = cfg.tuition * self.W0 * self.P
        own_t = np.where(tr, np.minimum(m, tuition * (1 - self.pol.retrain_subsidy)), 0.0)
        m = m - own_t
        eq = self.h_units * self.unit_price
        B = self._spending_plan(mpc, m, Lt, eq) * self.h_spend_adj
        B = np.clip(B, np.minimum(m, sub_cost), m)
        ess = np.minimum(B, sub_cost)
        ess_split = np.divide(price * sub_w, (price * sub_w).sum(1, keepdims=True),
                              out=np.zeros_like(price), where=(price * sub_w).sum(1, keepdims=True) > 0)
        share = self.sec_share[secs] / self.sec_share[secs].sum()
        if cfg.human_preference > 0:  # tilt discretionary spending toward human-made goods
            fa = self.f_alive
            a_s = np.bincount(self.f_sector[fa], weights=self.f_A[fa].sum(1), minlength=self.S)[secs]
            h_s = np.bincount(self.f_sector[fa], weights=self.f_H[fa].sum(1), minlength=self.S)[secs]
            ai_s = np.divide(a_s, a_s + h_s, out=np.zeros_like(a_s), where=(a_s + h_s) > 0)
            share = share * (1 - min(cfg.human_preference, 1.0) * ai_s)
            share = share / share.sum()
        share = self._tilt_shares(secs, share)
        Bm = ess[:, None] * ess_split + (B - ess)[:, None] * share[None, :]
        self.sub_cost_ref = float(np.median(sub_cost))
        if not hasattr(self, "sub_cost0"):
            self.sub_cost0 = self.sub_cost_ref
        self.living = 0.8 * self.living + 0.2 * self.sub_cost_ref / self.sub_cost0
        if self.sec_sat is not None:  # satiation: cap real purchases per sector, reallocate once
            cap = self.sec_sat[secs][None, :] * price
            over = np.maximum(Bm - cap, 0).sum(1)
            Bm = np.minimum(Bm, cap)
            room = np.maximum(cap - Bm, 0) * share[None, :]
            rs = room.sum(1, keepdims=True)
            add = np.divide(room, rs, out=np.zeros_like(room), where=rs > 0) * np.minimum(over, rs[:, 0])[:, None]
            Bm = Bm + np.minimum(add, cap - Bm)
        edu = np.flatnonzero(np.array(self.sec_names)[secs] == "Education")
        if len(edu):
            Bm[:, edu[0]] += own_t
        # ---- round 1: preferred firms ----
        F = self.F
        demand = np.bincount(pref.ravel(), weights=Bm.ravel(), minlength=F)
        qd = demand / np.maximum(self.f_price, 1e-9)
        fill = np.minimum(1.0, np.divide(self.f_inv, qd, out=np.ones(F), where=qd > 0))
        spent = Bm * fill[pref]
        qty = spent / price
        sold = qd * fill
        self.f_inv -= sold
        self.f_inv = np.maximum(self.f_inv, 0)
        revenue = demand * fill
        req_q = qd.copy()
        # ---- round 2: unmet demand spills to other firms in the sector ----
        left = Bm - spent
        for j, s in enumerate(secs):
            lm = left[:, j] > 1e-9
            if not lm.any():
                continue
            fs = np.flatnonzero(self.f_alive & (self.f_sector == s))
            if len(fs) == 0:
                continue
            avail = self.f_inv[fs] * self.f_price[fs]
            if avail.sum() <= 1e-12:
                continue
            hh = np.flatnonzero(lm)
            alt = fs[np.searchsorted(np.cumsum(avail) / avail.sum(), rng.random(len(hh)), side="right").clip(0, len(fs) - 1)]
            d2 = np.bincount(alt, weights=left[hh, j], minlength=F)
            q2 = d2 / np.maximum(self.f_price, 1e-9)
            f2 = np.minimum(1.0, np.divide(self.f_inv, q2, out=np.ones(F), where=q2 > 0))
            sp2 = left[hh, j] * f2[alt]
            spent[hh, j] += sp2
            qty[hh, j] += sp2 / self.f_price[alt]
            s2 = q2 * f2
            self.f_inv = np.maximum(self.f_inv - s2, 0)
            revenue += d2 * f2
            req_q += q2
            # rationed customers sometimes switch to the firm that served them
            sw = (fill[self.h_pref[hh, s]] < 0.9) & (rng.random(len(hh)) < self.ration_switch)
            self.h_pref[hh[sw], s] = alt[sw]
        tot_spent = spent.sum(1)
        self.h_money -= tot_spent  # includes tuition (education column)
        self.h_cons_real = (qty * self.sec_p0[secs][None, :]).sum(1)
        self.h_ess_real = (qty * (sub_w > 0)[None, :]).sum(1)
        self.flow["cons_nom"] += tot_spent.sum()
        if self.sec_sat is None:
            avg = (qty).mean(0)
            self.sec_sat = np.full(self.S, np.inf)
            mult = np.where(self.sec_sub[secs] > 0, cfg.satiation_essential, cfg.satiation)
            self.sec_sat[secs] = mult * np.maximum(avg, 1e-6)
            self.sat_ref = float(self.h_cons_real.mean())
        self.flow["cons_real"] += self.h_cons_real.sum()
        self.h_cons_nom = tot_spent
        # ---- institutional buyers: government and the AI provider ----
        g_budget = self._gov_consumption_budget()
        sub_t = tr.sum() * tuition * self.pol.retrain_subsidy
        gov_by_sec = g_budget * self.sec_gov[secs] / max(self.sec_gov[secs].sum(), 1e-9)
        if len(edu):
            gov_by_sec[edu[0]] += sub_t
        ai_budget = max(0.0, min(self.ai_money, self.cfg.ai.hw_share * self.ai_rev_ema))
        ai_by_sec = ai_budget * self.ai_supply[secs]
        g_spent, g_real, rev_g, q_g = self._institutional(secs, gov_by_sec)
        a_spent, a_real, rev_a, q_a = self._institutional(secs, ai_by_sec)
        revenue += rev_g + rev_a
        req_q += q_g + q_a
        self.gov_money -= g_spent
        self.ai_money -= a_spent
        self.flow["gov_cons"] += g_spent
        self.flow["tuition_sub"] += min(sub_t, g_spent)
        self.flow["ai_hw"] += a_spent
        self.flow["gov_real"] += g_real
        self.flow["ai_real"] += a_real
        x_spent, x_real, rev_x, q_x = self._other_buyers(secs)
        revenue += rev_x
        req_q += q_x
        self.f_money += revenue
        self.f_revenue = revenue
        self.f_demand = req_q
        # ---- price comparison / switching ----
        self._switch_firms(secs)
        # ---- price index ----
        nom = self.flow["cons_nom"] + g_spent + a_spent
        real = self.flow["cons_real"] + g_real + a_real
        P_new = self._price_index(nom, real)
        if P_new > 0:
            infl = P_new / self.P - 1
            self.infl = 0.9 * self.infl + 0.1 * infl
            self.P = P_new
        self.gdp_nom = nom + x_spent + self.flow["jg"]
        self.gdp_ema = 0.9 * self.gdp_ema + 0.1 * self.gdp_nom
        self.cons_ema = 0.9 * self.cons_ema + 0.1 * self.flow["cons_nom"]

    # ---- goods-market hooks ----
    def _spending_plan(self, mpc, m, Lt, eq):
        """Hook: planned spending per household from income, cash ``m`` and equity ``eq``."""
        cfg = self.cfg
        return mpc * self.h_yperm + cfg.wealth_spend * (m - Lt) + cfg.equity_spend * eq

    def _tilt_shares(self, secs, share):
        """Hook: adjust households' discretionary budget shares."""
        return share

    def _other_buyers(self, secs):
        """Hook: purchases beyond households, government and the AI provider. Returns their
        contribution to nominal GDP (net of imports), to real output, firm revenue and demand."""
        return 0.0, 0.0, 0.0, 0.0

    def _price_index(self, nom, real):
        """Hook: the price level this month (0 = keep the last one)."""
        return nom / real if real > 0 else 0.0

    def _institutional(self, secs, budget_by_sec):
        F = self.F
        rev = np.zeros(F)
        qreq = np.zeros(F)
        spent = real = 0.0
        for j, s in enumerate(secs):
            b = budget_by_sec[j]
            if b <= 0:
                continue
            fs = np.flatnonzero(self.f_alive & (self.f_sector == s))
            if len(fs) == 0:
                continue
            val = self.f_inv[fs] * self.f_price[fs]
            share = self.f_exp_d[fs] / max(self.f_exp_d[fs].sum(), 1e-12)
            want = b * share
            got = np.minimum(want, val)
            q = got / self.f_price[fs]
            self.f_inv[fs] -= q
            rev[fs] += got
            qreq[fs] += want / self.f_price[fs]
            spent += got.sum()
            real += (q * self.sec_p0[s]).sum()
        return spent, real, rev, qreq

    def _gov_consumption_budget(self):
        """Structural-budget rule: public services absorb trend revenue net of transfers and
        steer debt toward ``debt_anchor``; bounded around the policy's target share of GDP."""
        pol = self.pol
        target_money = -(pol.debt_anchor + self.mp_anchor) * 12 * self.gdp_ema
        g = self.rev_trend - self.transfer_trend + 0.02 * (self.gov_money - target_money) + self._extra_budget()
        base = pol.gov_consumption * self.gdp_ema
        hi = 3.0
        return float(np.clip(g, 0.25 * base, hi * base))

    def _extra_budget(self):
        """Hook: change to the public-consumption budget (interest, defence)."""
        return 0.0

    def _fix_prefs(self, secs):
        """Re-point customers whose preferred firm died or left the sector."""
        rng = self.rng
        P = self.h_pref[:, secs]
        Pc = np.maximum(P, 0)
        bad = (P < 0) | ~self.f_alive[Pc] | (self.f_sector[Pc] != secs[None, :])
        if not bad.any():
            return
        for j in np.flatnonzero(bad.any(0)):
            s = secs[j]
            fs = np.flatnonzero(self.f_alive & (self.f_sector == s))
            if len(fs) == 0:
                continue
            rows = np.flatnonzero(bad[:, j])
            w = np.maximum(self.f_exp_d[fs], 1e-6)
            self.h_pref[rows, s] = rng.choice(fs, size=len(rows), p=w / w.sum())

    def _switch_firms(self, secs):
        cfg, rng = self.cfg, self.rng
        for s in secs:
            fs = np.flatnonzero(self.f_alive & (self.f_sector == s))
            if len(fs) < 2:
                continue
            hh = np.flatnonzero(rng.random(self.N) < cfg.switch_prob)
            alt = fs[rng.integers(0, len(fs), len(hh))]
            cur = self.h_pref[hh, s]
            better = self.f_price[alt] < self.f_price[cur] * 0.99
            self.h_pref[hh[better], s] = alt[better]

    # ==================================================================================
    # Firm finance, AI provider, capital market, government close
    # ==================================================================================
    def _firm_finance(self):
        cfg, F = self.cfg, self.F
        fa = self.f_alive
        profit = self.f_revenue - self.f_cost
        ctax = np.where(fa & (profit > 0), self.pol.corporate_tax * profit, 0.0)
        self.f_money -= ctax
        self.gov_money += ctax.sum()
        self.flow["corp_tax"] += ctax.sum()
        self.f_cost_ema = np.where(fa, 0.8 * self.f_cost_ema + 0.2 * self.f_cost, 0)
        self.f_rev_ema = np.where(fa, 0.8 * self.f_rev_ema + 0.2 * self.f_revenue, 0)
        self.f_profit_ema = np.where(fa, 0.8 * self.f_profit_ema + 0.2 * (profit - ctax), 0)
        # dividends
        target = cfg.cash_buffer * self.f_cost_ema
        div = np.where(fa, self.f_payout * np.maximum(0, self.f_money - target), 0.0)
        self.f_money -= div
        self._div_in = div.sum()
        # expectations
        self.f_exp_d = np.where(fa, 0.75 * self.f_exp_d + 0.25 * self.f_demand, 0)
        # markups: stock-outs push prices up, unsold inventory pushes them down
        inv_ratio = np.divide(self.f_inv, np.maximum(self.f_exp_d, 1e-9))
        sold_out = self.f_inv < 0.05 * self.f_exp_d
        glut = inv_ratio > 2.0 * cfg.inventory_target
        dm = np.where(sold_out, cfg.markup_step, np.where(glut, -cfg.markup_step, 0.0))
        # competitive pressure: drift toward the sector's average price
        secp = np.zeros(self.S)
        for s in np.flatnonzero(self.sec_active):
            m = fa & (self.f_sector == s)
            if m.any():
                secp[s] = np.average(self.f_price[m], weights=np.maximum(self.f_exp_d[m], 1e-9))
        rel = np.where(fa, self.f_price / np.maximum(secp[np.maximum(self.f_sector, 0)], 1e-9), 1.0)
        dm -= 0.5 * cfg.markup_step * (rel > 1.1)
        llm = self.f_llm
        self.f_markup = np.where(llm, self.f_markup, np.clip(self.f_markup + dm, 0.02, 1.0))
        self.f_price = np.where(fa, (1 + self.f_markup) * self.f_mc, self.f_price)
        # organisational AI adoption
        ai = self.cfg.ai
        if ai.enabled and self.t >= self.ai_start:
            secr = np.zeros(self.S)
            for s in np.flatnonzero(self.sec_active):
                m = fa & (self.f_sector == s)
                if m.any():
                    secr[s] = self.f_ready[m].mean()
            push = np.clip(5 * self.f_savings, 0, 1) * (0.5 + secr[np.maximum(self.f_sector, 0)])
            grow = ai.firm_adoption_speed * push * (1 - self.f_ready)
            tgt = self.f_ready_target
            has_t = ~np.isnan(tgt)
            self.f_ready = np.where(has_t, self.f_ready + 0.1 * (np.nan_to_num(tgt) - self.f_ready),
                                    self.f_ready + grow)
            self.f_ready = np.clip(self.f_ready, 0, 1)
        # exits: insolvent or persistently loss-making with little cash
        self.f_age[fa] += 1
        weak = fa & (self.f_profit_ema < 0) & (self.f_money < 0.5 * self.f_cost_ema)
        self.f_distress = np.where(weak, self.f_distress + 1, np.maximum(self.f_distress - 1, 0))
        med = np.zeros(self.S)
        for s in np.flatnonzero(self.sec_active):
            m = fa & (self.f_sector == s)
            if m.any():
                med[s] = np.median(self.f_exp_d[m])
        tiny = fa & (self.f_exp_d < 0.08 * med[np.maximum(self.f_sector, 0)])
        self.f_small = np.where(tiny, self.f_small + 1, 0)
        dead = fa & ((self.f_money < -0.5 * self.f_cost_ema - 1e-6) | (self.f_distress >= 9) |
                     (self.f_small >= 18) | ((self.f_exp_d < 1e-4) & (self.f_age > 12)))
        for f in np.flatnonzero(dead):
            self._close_firm(f)

    def _close_firm(self, f):
        ws = np.flatnonzero((self.h_firm == f) & (self.h_status == EMP))
        self._separate(ws, layoff=True)
        self.flow["layoffs"] += len(ws)
        self.fund_cash += self.f_money[f]  # residual equity (or losses) go to the owners
        self.f_money[f] = 0.0
        self.f_inv[f] = 0.0
        self.f_alive[f] = False
        self.f_sector[f] = -1
        self.f_Ht[f] = 0
        self.f_At[f] = 0
        self.f_exp_d[f] = 0
        self.f_llm[f] = False
        self.flow["bankrupt"] += 1

    def _firm_entry(self):
        cfg, rng = self.cfg, self.rng
        fa = self.f_alive
        pr_all = self.f_profit_ema[fa].sum() / max(self.f_rev_ema[fa].sum(), 1e-9)
        for s in np.flatnonzero(self.sec_active):
            m = fa & (self.f_sector == s)
            n = m.sum()
            rev = self.f_rev_ema[m].sum()
            pr = self.f_profit_ema[m].sum() / max(rev, 1e-9) if n else 0.0
            dem = self.f_demand[m].sum()
            unmet = max(0.0, dem - self.f_output[m].sum() - self.f_inv[m].sum() * 0.5) / max(dem, 1e-9) if n else 1.0
            excess = (pr - pr_all) / max(abs(pr_all), 0.05)
            lam = cfg.entry_rate * float(np.clip(3 * excess + 6 * unmet, 0, 3)) + 0.004
            if n < 4:
                lam = max(lam, 0.3)
            for _ in range(rng.poisson(lam)):
                f = self._free_firm_slot()
                if f is None:
                    return
                if n:
                    med_cost = float(np.median(self.f_cost_ema[m]))
                    exp_d = 0.3 * float(np.median(self.f_exp_d[m]))
                    price = float(np.median(self.f_price[m]))
                    z = float(np.mean(self.f_Z[m])) * float(np.exp(rng.normal(0.01, 0.05)))
                else:
                    price = self.sec_p0[s] * self.P
                    exp_d = 0.01 * self.cons_ema / price
                    med_cost = exp_d * price
                    z = self._tfp_level()
                cap = 1.5 * med_cost
                if self.fund_cash < cap:
                    return
                self.fund_cash -= cap
                self._spawn_firm(f, s, money=cap, exp_d=exp_d, z=z, ready=self._entrant_readiness(s), price=price)
                self.flow["entries"] += 1

    def _ai_provider(self):
        # subscriptions from households using AI tools
        if self.cfg.ai.enabled and self.t >= self.ai_start:
            users = self.h_adopt > 0
            fee = self.cfg.ai.adoption_cost * self.W0 * self.P
            pay = np.where(users, np.minimum(fee, np.maximum(self.h_money, 0)), 0.0)
            self.h_money -= pay
            self.ai_money += pay.sum()
            self.flow["subs"] += pay.sum()
        rev = self.flow["compute"] + self.flow["subs"]
        self.ai_rev_ema = 0.8 * self.ai_rev_ema + 0.2 * rev
        profit = rev - self.flow["ai_hw"]
        tax = max(0.0, profit) * self.pol.corporate_tax
        tax = min(tax, max(self.ai_money, 0))
        self.ai_money -= tax
        self.gov_money += tax
        self.flow["corp_tax"] += tax
        # pay out cash above a working buffer for next month's hardware purchases
        keep = self.cfg.ai.hw_share * self.ai_rev_ema * 1.5
        div = max(0.0, self.ai_money - keep)
        self.ai_money -= div
        self._div_in += self._ai_dividend_home(div)
        self.flow["ai_profit"] = profit

    def _ai_dividend_home(self, div):
        """Hook: part of the AI provider's dividend that goes to the domestic equity fund."""
        return div

    @property
    def unit_price(self):
        return 12 * self.div_ema / self.cfg.discount_rate * math.exp(self.unit_prem)

    def _capital_market(self):
        cfg, pol = self.cfg, self.pol
        inflow = self._div_in
        retain = inflow if self.fund_cash < 0 else cfg.fund_retain * inflow
        self.fund_cash += retain
        pay = inflow - retain
        cap = 0.5 * self.gdp_ema
        if self.fund_cash > cap:
            pay += self.fund_cash - cap
            self.fund_cash = cap
        d = pay / self.units_total
        self.div_ema = 0.9 * self.div_ema + 0.1 * d
        hh = self.h_units * d
        dtax = pol.dividend_tax * hh
        self.h_money += hh - dtax
        self.h_inc += hh - dtax
        self.gov_money += dtax.sum()
        gov_div = self.gov_units * d
        self.swf_pot += pol.swf_payout * gov_div
        self.gov_money += gov_div  # paid out next month via swf_pot (gov_money -> households)
        self.flow["swf_gov_div"] += gov_div
        self.flow["dividends"] += pay
        self.flow["div_tax"] += dtax.sum()
        # annual share levy into the sovereign fund
        if pol.swf_levy > 0 and self.t % 12 == 0 and self.t >= self.policy_start:
            new = pol.swf_levy * self.units_total
            self.gov_units += new
            self.units_total += new
        # ---- equity trading between households ----
        p = self.unit_price
        if p <= 0:
            return
        Lt = cfg.liquidity_months * self.h_yperm
        m = self.h_money
        buy = np.where(m > 1.5 * Lt, 0.1 * (m - 1.5 * Lt) * math.exp(-2 * self.unit_prem), 0.0)
        sell_need = np.where((m < 0.5 * Lt) & (self.h_units > 0), np.minimum(self.h_units * p, 0.3 * (Lt - m)), 0.0)
        sell_take = self.h_units * p * 0.004 * max(self.unit_prem, 0)
        sell = np.minimum(sell_need + sell_take, self.h_units * p)
        B, Sv = buy.sum(), sell.sum()
        V = min(B, Sv)
        if V > 0:
            bfrac, sfrac = V / B, V / Sv
            self.h_money += sell * sfrac - buy * bfrac
            self.h_units += (buy * bfrac - sell * sfrac) / p
            self.h_units = np.maximum(self.h_units, 0)
        self.unit_prem = float(np.clip(0.98 * self.unit_prem + 0.05 * (B - Sv) / max(B + Sv, 1e-9), -1.5, 1.5))

    def _government_close(self):
        pol = self.pol
        # earmarked revenues become next month's UBI pot
        fl = self.flow
        self.ubi_pot += (pol.ubi_from_income_tax * fl["income_tax"] +
                         pol.ubi_from_compute_tax * fl["compute_tax"] +
                         pol.ubi_from_corporate_tax * fl["corp_tax"])
        rev = (fl["income_tax"] + fl["corp_tax"] + fl["div_tax"] + fl["compute_tax"] + fl["wealth_tax"] +
               fl["estate_tax"] + fl["swf_gov_div"])
        transfers = (fl["ui"] + fl["ubi"] + fl["assist"] + fl["jg"] + fl["stipend"] + fl["swf_div"] +
                     fl["tuition_sub"])
        a = 0.03
        self.rev_trend = (1 - a) * self.rev_trend + a * rev
        self.transfer_trend = (1 - a) * self.transfer_trend + a * transfers
        # monetary policy (consolidated with the treasury): inflation targeting
        cfg = self.cfg
        pi = (1 + self.infl) ** 12 - 1
        gap = cfg.inflation_target - pi
        if cfg.monetary_rule == "public_spending":
            self.mp_anchor = float(np.clip(self.mp_anchor + cfg.monetary_speed * gap, -0.5, 1.0))
        elif cfg.monetary_rule == "helicopter":
            self.heli = max(0.0, 0.5 * self.heli + cfg.monetary_speed * 10 * gap * self.gdp_ema)

    # ==================================================================================
    # Accounting & metrics
    # ==================================================================================
    def total_money(self) -> float:
        return float(self.h_money.sum() + self.f_money.sum() + self.ai_money + self.fund_cash + self.gov_money)

    def money_check(self) -> float:
        return self.total_money() - self.money0

    def _record(self):
        fl = self.flow
        st = self.h_status
        N = self.N
        lf = N - (st == TRAIN).sum()
        unemp = ((st == UNEMP)).sum()
        gdp = self.gdp_nom
        real_gdp = fl["cons_real"] + fl["gov_real"] + fl["ai_real"] + fl["jg"] / max(self.P, 1e-9)
        H = self.f_H.sum()
        A = self.f_A.sum()
        wealth = self.h_money + self.h_units * self.unit_price
        inc = self.h_inc_last
        cons = self.h_cons_real
        emp = st == EMP
        wages = self.h_wage[emp]
        new_occ = self.occ_born[self.h_occ] >= 0
        n_alive = self.f_alive.sum()
        fH, fA = self.f_H.sum(1), self.f_A.sum(1)
        f_ai = np.divide(fA, fA + fH, out=np.zeros_like(fA), where=(fA + fH) > 0)
        rec = {
            "t": self.t, "year": self.t / 12,
            "gdp_nominal": gdp, "gdp_real": real_gdp, "price_level": self.P, "inflation": (1 + self.infl) ** 12 - 1,
            "unemployment": unemp / max(lf, 1), "employment_rate": emp.sum() / N,
            "training_share": (st == TRAIN).sum() / N, "jg_share": (st == JG).sum() / N,
            "long_term_unemp": ((st == UNEMP) & (self.h_unemp_dur >= 12)).sum() / max(lf, 1),
            "labor_share": (fl["wages"] + fl["jg"]) / max(gdp, 1e-9),
            "ai_task_share": A / max(A + H, 1e-9),
            "ai_capability": self.prog, "ai_price": self.ai_price / max(self.P, 1e-9),
            "ai_revenue_share": (fl["compute"] + fl["subs"]) / max(gdp, 1e-9),
            "oversight": self.kappa, "augmentation": self.gamma,
            "adoption": float((self.h_adopt > 0.5).mean()),
            "n_occupations": int(self.occ_active.sum()), "n_sectors": int(self.sec_active.sum()),
            "new_occ_emp_share": float((new_occ & emp).sum() / max(emp.sum(), 1)),
            "ai_ops_emp_share": float(((self.h_occ == self.aiops) & emp).sum() / max(emp.sum(), 1)),
            "mean_wage_real": float(wages.mean() / self.P) if len(wages) else 0.0,
            "median_wage_real": float(np.median(wages) / self.P) if len(wages) else 0.0,
            "p90_p10_wage": float(np.percentile(wages, 90) / max(np.percentile(wages, 10), 1e-9)) if len(wages) else 0.0,
            "median_income_real": float(np.median(inc) / self.P),
            "mean_cons_real": float(cons.mean()), "median_cons_real": float(np.median(cons)),
            "p10_cons_real": float(np.percentile(cons, 10)),
            "welfare_log_cons": float(np.mean(np.log(np.maximum(cons, 0.02)))),
            "deprivation": float((self.h_ess_real < 0.95 * self.cfg.subsistence).mean()),
            "gini_income": gini(inc), "gini_wealth": gini(wealth), "gini_cons": gini(cons),
            "top10_income": top_share(inc, 0.10), "top1_wealth": top_share(wealth, 0.01),
            "top10_wealth": top_share(wealth, 0.10),
            "gov_debt_gdp": -self.gov_money / max(12 * self.gdp_ema, 1e-9),
            "tax_revenue_gdp": (fl["income_tax"] + fl["corp_tax"] + fl["div_tax"] + fl["compute_tax"] +
                                fl["wealth_tax"] + fl["estate_tax"]) / max(gdp, 1e-9),
            "transfers_gdp": (fl["ui"] + fl["ubi"] + fl["assist"] + fl["swf_div"] + fl["stipend"]) / max(gdp, 1e-9),
            "ubi_real": (fl["ubi"] + fl["swf_div"]) / N / max(self.P, 1e-9),
            "gov_cons_gdp": fl["gov_cons"] / max(gdp, 1e-9),
            "n_firms": int(n_alive), "bankruptcies": fl["bankrupt"], "entries": fl["entries"],
            "mean_markup": float(self.f_markup[self.f_alive].mean()) if n_alive else 0.0,
            "profit_share": (fl["dividends"]) / max(gdp, 1e-9),
            "unit_price_real": self.unit_price / max(self.P, 1e-9), "swf_share": self.gov_units / self.units_total,
            "hires": fl["hires"], "layoffs": fl["layoffs"], "money_drift": self.money_check(),
            # --- added indicators ---
            "p10_wage_real": float(np.percentile(wages, 10) / self.P) if len(wages) else 0.0,
            "p90_wage_real": float(np.percentile(wages, 90) / self.P) if len(wages) else 0.0,
            "labor_productivity": real_gdp / max(emp.sum(), 1),
            "poverty_rate": float((cons < 0.6 * np.median(cons)).mean()),
            "firms_using_ai": float((f_ai[self.f_alive] > 0.10).mean()) if n_alive else 0.0,
            "mean_unemp_months": float(self.h_unemp_dur[st == UNEMP].mean()) if unemp else 0.0,
            "essentials_cost": self.living,
            "human_only_emp_share": float(((self.occ_ceiling[self.h_occ] == 0) & emp).sum() / max(emp.sum(), 1)),
            "retrain_starts": fl["retrain_starts"] / N,
            "new_occ_created": self.n_occ - self.n_occ_init,
            "ai_profit_share": fl.get("ai_profit", 0.0) / max(gdp, 1e-9),
            "compute_scarcity": self.compute_mult,
            "compute_use_vs_cap": self.compute_used / self.compute_cap if math.isfinite(self.compute_cap) else 0.0,
        }
        self.records.append(rec)

    def dataframe(self):
        import pandas as pd
        return pd.DataFrame(self.records)
