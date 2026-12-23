"""The extended economy: everything in ``econsim.model`` plus the parts real shocks work through.

What it adds to the classic model
---------------------------------
* **Energy and trade.** Every sector needs energy and imported inputs that firms can hardly
  replace in the short run. Part of the energy is produced at home (its owners gain when prices
  jump), the rest comes from abroad. The rest of the world earns what we import and spends it on
  our exports, with a delay.
* **Productive capital.** Output is capped by capacity, which wears out and is rebuilt by investment.
  Investment follows expected sales, profits, interest rates and confidence. War and disasters destroy it.
* **Credit.** Firms borrow from banks up to a multiple of their revenue; banks need capital of their
  own and ration credit after losses.
* **A central bank** that sets the interest rate by a Taylor rule, with trust that can be lost.
* **Behaviour.** Sticky prices that rise faster than they fall, firms that switch between forecasting
  rules, hoard labour and compete for staff through pay; households that save more when jobs look risky,
  keep habits, lower their pay demands as they search, give up looking, and extrapolate pay trends.
* **Shocks** (``econsim.shocks``) and crisis policies that react to them.
* **Limits** (``econsim.limits``, off by default): power, raw materials, land and building capacity that can only grow so fast.

Money stays stock-flow consistent. Government debt, bank loans and foreign holdings are claims, so the
sum of all balances minus loans is constant (``money_check``).

The economy first runs ``cfg.burn_in`` unrecorded months so that year 0 starts from its own steady state.
"""
from __future__ import annotations

import math
import pickle

import numpy as np

from . import catalog
from .config import SimConfig
from .limits import HEAVY_USE, LAND_SHARE, MATERIAL_SHARE, NEW_SECTOR, Limits
from .model import CRE, COG, EMP, JG, PHY, SOC, TRAIN, UNEMP, Economy, logistic  # noqa: F401
from .shocks import CONTACT, ShockBook

OUT = 4  # household status: stopped looking for work
ENERGY_COST_SHARE = 0.55  # share of energy producers' normal revenue spent on running costs
GOV_SHARE = 0.165  # public consumption / GDP in the starting equilibrium
RETENTION_PAY = 0.70  # share of retained staff's pay covered by a job-retention scheme
RESERVE_MONTHS = 9
NOMINAL_CUT = 0.4  # share of a warranted cut in money wages that happens


_WARM: dict = {}  # settled starting economies, so scenarios that share one do not rebuild it


def _warm_key(cfg: SimConfig):
    """Everything the starting economy depends on (not AI path, new jobs, policy or shocks)."""
    d = cfg.to_dict()
    for k in ("ai", "innovation", "policy", "shocks", "random_shocks", "years", "policy_start_year", "wave", "limits"):
        d.pop(k)
    return repr(sorted(d.items())) + repr(cfg.ai.human_only_share)


class ExtendedEconomy(Economy):
    ration_switch = 0.15  # most customers wait for their usual supplier

    def __init__(self, cfg: SimConfig, controllers=()):
        key = _warm_key(cfg)
        saved = _WARM.get(key)
        if saved is None:
            self._warm_up(cfg)
            while len(_WARM) >= 3:
                _WARM.pop(next(iter(_WARM)))
            _WARM[key] = pickle.dumps(self.__dict__, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            self.__dict__.update(pickle.loads(saved))
        # everything below is specific to this scenario, not to the starting economy
        self.cfg = cfg
        self.ai_start = int(round(cfg.ai.start_year * 12))
        self.policy_start = (self.ai_start if cfg.policy_start_year is None else int(round(cfg.policy_start_year * 12)))
        self.kappa, self.ai_price = cfg.ai.oversight0, cfg.ai.cost0
        self.book = ShockBook(cfg.shocks, cfg.random_shocks, cfg.seed, cfg.ai.enabled)
        self.sh = self.book.now
        self.controllers = list(controllers)
        self._start_wave(cfg.wave)
        self.past_use = {k: [] for k in ("energy", "materials", "land", "building")}
        self._update_tech()

    def _warm_up(self, cfg):
        """Build the starting economy and let it settle under the baseline policy."""
        self.mac, self.beh, self.day1 = cfg.macro, cfg.behaviour, cfg.start
        # separate random streams, so shocks and new behaviour never disturb each other's luck
        self.rng2 = np.random.default_rng([cfg.seed, 104729])
        self.book = ShockBook((), 0.0, cfg.seed, False)
        self.sh = self.book.now
        self._built = False
        self.wave = None
        self.lim = None
        self.ai_ration = 1.0  # share of the AI work firms want that they get
        self.sec_dear = np.ones(cfg.max_sectors)  # price of imported inputs by sector relative to the average import price
        self.f_pipe = np.zeros(cfg.max_firms)  # capacity ordered but not finished
        self.land_money = 0.0
        self.t0 = 0
        self.settling = cfg.burn_in > 0
        self.crisis = 0.0
        self.P_world = 1.0
        self.energy_rel = self.energy_rel_firm = self.import_rel = 1.0
        self.shortage = 0.0
        self.reserve_used = 0.0
        self.reserve_months = float(RESERVE_MONTHS)
        self.tariff_rate = 0.0
        self.outage = self.outage_known = 0.0
        self.rate = cfg.macro.neutral_rate + cfg.inflation_target
        self.debt_rate = self.shadow = self.rate
        self.trust = cfg.macro.trust_start
        self.exp_infl = cfg.inflation_target
        self.rate_gap = 0.0
        self.thrift = 1.0  # spending relative to plan, settled in the warm-up and then fixed
        self.occ_hours = np.ones(cfg.max_occupations)
        self.occ_trend = np.zeros(cfg.max_occupations)
        self.occ_risk = np.full(cfg.max_occupations, cfg.start.unemployment)
        self.credit_mult = 1.0
        self.wage_bias = 0.0
        self.imported_infl = self.direct_cost = 0.0
        self.money_spend = self.monetised = 0.0
        self.markup_ref = cfg.markup0
        self.u_ref = self.u_now = cfg.start.unemployment
        super().__init__(cfg, ())
        if cfg.burn_in > 0:
            self._burn_in(cfg.burn_in)

    # ==================================================================================
    # Starting point
    # ==================================================================================
    def _init_catalog(self):
        super()._init_catalog()
        S, d1 = self.S, self.day1
        self.sec_e, self.sec_m = np.full(S, catalog.NEW_SECTOR_INPUTS[0]), np.full(S, catalog.NEW_SECTOR_INPUTS[1])
        self.contact = np.full(S, 0.2)
        self.sec_raw, self.sec_land = np.full(S, NEW_SECTOR[0]), np.full(S, NEW_SECTOR[1])
        for s in range(self.n_sec):
            e, m = catalog.INPUT_SHARES[self.sec_names[s]]
            self.sec_e[s], self.sec_m[s] = e, m
            self.contact[s] = CONTACT.get(self.sec_names[s], 0.2)
            self.sec_raw[s], self.sec_land[s] = MATERIAL_SHARE[self.sec_names[s]], LAND_SHARE[self.sec_names[s]]
        self.sec_e = np.clip(self.sec_e * d1.energy_intensity, 0, 0.35)
        self.sec_m = np.clip(self.sec_m * d1.import_intensity, 0, 0.55)
        self.w_export = self._sector_weights(catalog.EXPORT_SECTORS)
        goods = np.isin(self.sec_names, ["Manufactured goods", "Food & agriculture"])
        self.w_export = np.where(goods, self.w_export * d1.export_goods_tilt, self.w_export)
        self.w_export /= self.w_export.sum()
        self.w_capital = self._sector_weights(catalog.CAPITAL_SECTORS)
        self.w_energy = self._sector_weights(catalog.ENERGY_SUPPLY_SECTORS)
        self.w_defence = self._sector_weights(catalog.DEFENCE_SECTORS)
        self.sec_qe, self.sec_qm = np.zeros(S), np.zeros(S)  # input units per unit of output
        self.sec_ck = np.zeros(S)  # price of one unit of monthly capacity at base prices
        self.sec_eff = np.ones(S)  # energy efficiency gained since the start (1 = none)
        self.cap_pool = np.zeros(S)  # capacity of closed firms, waiting for new owners

    def _sector_weights(self, d):
        w = np.zeros(self.S)
        for name, x in d.items():
            w[self.sec_names.index(name)] = x
        return w

    def _input_cost_factor(self, secs):
        return (1.0 + self.pol.payroll_tax) / (1.0 - self.sec_e[secs] - self.sec_m[secs])

    def _initial_employment(self):
        return 1.0 - self.day1.unemployment

    def _demand_shares(self, secs, exp_share):
        """Who buys what in the starting steady state, as shares of all sales."""
        mac, mu = self.mac, self.cfg.markup0
        e, m = self.sec_e[secs], self.sec_m[secs]
        cost = exp_share / exp_share.sum() / (1 + mu)
        dep = self.day1.energy_import_share
        imports = float((cost * (m + e * dep)).sum())
        en = ENERGY_COST_SHARE * float((cost * e * (1 - dep)).sum())
        inv = mac.capital_months / mac.utilisation * (mac.depreciation + self.cfg.tfp_growth) / 12
        gov = GOV_SHARE * (1 - imports)
        cons = 1 - imports - en - inv - gov
        sub = 0.38
        ess = self.sec_sub[secs] / self.sec_sub[secs].sum()
        return (cons * (sub * ess + (1 - sub) * self.sec_share[secs] / self.sec_share[secs].sum())
                + gov * self.sec_gov[secs] / self.sec_gov[secs].sum() + inv * self.w_capital[secs]
                + imports * self.w_export[secs] + en * self.w_energy[secs])

    def _init_equilibrium(self):
        self.f_wprem = np.exp(self.rng2.normal(0, self.beh.wage_premia, self.F))  # used in the first match
        super()._init_equilibrium()
        cfg, mac, F, N, rng = self.cfg, self.mac, self.F, self.N, self.rng2
        fa = self.f_alive
        for s in range(self.n_sec):
            uc = self.sec_p0[s] / (1 + cfg.markup0)
            self.sec_qe[s], self.sec_qm[s] = self.sec_e[s] * uc, self.sec_m[s] * uc
            self.sec_ck[s] = mac.capital_months * self.sec_p0[s]
        # what the first teams really make: scale sales, stocks and costs to it
        self.f_yield = np.ones(F)
        ids = np.flatnonzero(fa)
        self.f_yield[ids] = self._first_yield(ids)
        mean = float(np.average(self.f_yield[ids], weights=self.f_exp_d[ids]))
        for a in ("f_exp_d", "f_inv", "f_rev_ema"):
            setattr(self, a, getattr(self, a) * mean)
        self.gdp_ema *= mean
        self.cons_ema *= mean
        # firm state
        self.f_cap = np.where(fa, self.f_exp_d / mac.utilisation, 0.0)
        self.f_long_d = self.f_exp_d.copy()  # slow-moving view of demand, used to plan investment
        self.f_plan = np.zeros(F)  # investment ordered for next month (money)
        self.f_plan_units = np.zeros(F)  # capacity it buys
        self.f_debt = np.where(fa, self.day1.firm_debt * 12 * self.f_rev_ema * rng.lognormal(-0.08, 0.4, F), 0.0)
        self.f_debt = np.minimum(self.f_debt, 0.9 * mac.loan_months * self.f_rev_ema)
        self.f_pred = np.repeat(self.f_exp_d[:, None], 3, axis=1)
        self.f_slope = np.zeros(F)
        self.f_err = np.full((F, 3), 0.01)
        self.f_share_ema = np.zeros(F)
        self.f_retained = np.zeros(F)
        # households: some live hand to mouth, others differ in how much of a cushion they like
        htm = rng.random(N) < self.beh.hand_to_mouth
        self.h_htm = htm
        self.h_cushion = np.where(htm, 0.12, 1.25 * rng.lognormal(-0.125, 0.5, N)) * self.day1.savings
        self.h_cons_nom = np.zeros(N)
        self.h_ylong = self.h_yperm.copy()
        # balance sheets of the new sectors
        gdp = self.gdp_ema
        self.fund_order = 0.0
        self.bank_money = mac.bank_capital * self.f_debt.sum()
        self.energy_money = 0.03 * gdp
        self.row_receipts = float((self.f_exp_d[fa] * (self.sec_qm + self.sec_qe * self.day1.energy_import_share)
                                   [self.f_sector[fa]]).sum())
        self.row_money = 3.0 * self.row_receipts
        self.energy_base = 0.0
        self.gov_money = -self.day1.public_debt * 12 * gdp
        self.gdp_trend = gdp
        self.gov_share = GOV_SHARE
        self.budget = {"rev": 0.21, "prog": 0.0, "int": 0.012}  # slow averages, shares of GDP
        self.budget0 = dict(self.budget)
        self.div_ema *= 0.55  # investment is paid out of profits before dividends
        self.h_yperm = np.maximum(0.2, self.h_yperm - 0.45 / 0.55 * self.h_units * self.div_ema
                                  * (1 - self.pol.dividend_tax))
        self.h_ylong = self.h_yperm.copy()
        self._balance_savings()
        self.row_res = 0.0
        self.row_res = -super().total_money() - self._extra_money()  # foreigners hold the rest of the debt
        self._built = True

    def _first_yield(self, ids):
        cfg, K, F = self.cfg, self.K, self.F
        sigma, rho = cfg.task_sigma, (cfg.task_sigma - 1) / cfg.task_sigma
        emp = np.flatnonzero(self.h_status == EMP)
        H = np.bincount(self.h_firm[emp] * K + self.h_occ[emp], weights=self.h_prod[emp],
                        minlength=F * K).reshape(F, K)[ids]
        want, alpha = self.f_Ht[ids], self.alpha[self.f_sector[ids]]
        fill = np.minimum(H, want).sum(1) / np.maximum(want.sum(1), 1e-9)
        E = np.maximum(H + cfg.improvise * np.maximum(want - H, 0) * fill[:, None], 1e-9)
        Y = (np.where(alpha > 0, alpha ** (1 / sigma) * E ** rho, 0).sum(1)) ** (1 / rho) * self.f_Z[ids]
        return np.clip(Y / np.maximum(self.f_exp_d[ids], 1e-9) / np.maximum(np.minimum(1, H.sum(1) / want.sum(1)), 0.1),
                       0.6, 1.05)

    def _balance_savings(self):
        """Start every household with the savings it would settle at, where its spending equals its
        income. (Starting lower would make richer households hoard for years and starve demand.)"""
        cfg, y = self.cfg, self.h_yperm
        cushion = cfg.liquidity_months * y * self.h_cushion
        gap = (1 - np.where(self.h_htm, 0.985, self._mpc())) * y - cfg.equity_spend * self.h_units * self.unit_price
        m = np.maximum(cushion + gap / self._cash_speed(), 0.1 * y)
        self.h_money = m * self.rng2.lognormal(-0.03, 0.25, self.N)

    def _cash_speed(self):
        """Share of cash above the cushion that is spent each month."""
        return np.where(self.h_htm, 0.30, self.cfg.wealth_spend)

    def _extra_money(self):
        return self.bank_money + self.energy_money + self.row_money + self.row_res - float(self.f_debt.sum()) + self.land_money

    def total_money(self) -> float:
        base = super().total_money()
        return base + self._extra_money() if self._built else base

    def _burn_in(self, months):
        self.t0 = self.t = -months
        us, lean, goal = [], 0.0, self.day1.unemployment
        leans = []
        for _ in range(months):
            self.step()
            us.append(self.records[-1]["unemployment"])
            # find the household thrift at which this economy has its normal unemployment
            gap = float(np.clip(self.u_now - goal, -0.06, 0.06))
            lean = float(np.clip(lean + 0.03 * gap, -0.12, 0.12))
            leans.append(lean)
            self.thrift = math.exp(lean + 0.6 * gap)
        self.thrift = math.exp(float(np.mean(leans[-24:])))
        self.settling = False
        self.u_ref = goal
        self.budget0 = dict(self.budget)
        self.t = 0
        self.records.clear()
        self.events.clear()
        # restate all money in year-0 prices, so that the price level starts at 1
        k = 1.0 / self.P
        for a in ("h_money", "h_yperm", "h_ylong", "h_inc", "h_inc_last", "h_wage", "h_last_wage", "h_cons_nom", "occ_wage",
                  "f_money", "f_price", "f_mc", "f_cost_ema", "f_rev_ema", "f_profit_ema", "f_revenue", "f_cost",
                  "f_debt", "f_plan", "_h_cost", "_a_cost"):
            setattr(self, a, getattr(self, a) * k)
        for a in ("ai_money", "fund_cash", "gov_money", "div_ema", "gdp_ema", "cons_ema", "gdp_nom", "rev_trend",
                  "transfer_trend", "gdp_trend", "ai_rev_ema", "sub_cost_ref", "ubi_pot", "swf_pot", "heli",
                  "bank_money", "energy_money", "row_money", "row_res", "row_receipts", "monetised", "energy_base", "ai_price",
                  "fund_order", "P_world", "P"):
            setattr(self, a, getattr(self, a) * k)
        self.living = 1.0
        self.sub_cost0 = self.sub_cost_ref
        emp = self.h_status == EMP
        self.W0 = float(self.h_wage[emp].sum() / max(self.h_prod[emp].sum(), 1e-9))
        self.money0 = self.total_money()

    def _innovate(self):
        if not self.settling:  # new kinds of work start in year 0
            super()._innovate()

    def _tfp_level(self):
        return (1 + self.cfg.tfp_growth) ** ((self.t - self.t0) / 12)

    def _nominal_path(self):
        return self.P_world

    # ==================================================================================
    # The month
    # ==================================================================================
    def step(self):
        self.xf = {k: 0.0 for k in (
            "imports", "imports_real", "exports", "invest", "invest_real", "ai_integration", "energy_dom", "defence",
            "stimulus", "energy_cap", "retention", "crisis_cash", "wage_subsidy", "windfall", "tariff", "interest",
            "bank_bailout", "payroll_tax", "money_financed", "loans_new", "defaults", "energy_profit", "repriced", "reserve", "other_real",
            "extra_services")}
        self._news()
        super().step()

    def _news(self):
        """Shocks, world prices, the crisis signal and the central bank's rate for this month."""
        cfg, mac, pol = self.cfg, self.mac, self.pol
        if cfg.limits.on and self.lim is None and self.t >= max(1, round(12 * cfg.limits.start_year)):
            self.lim = Limits(cfg.limits, cfg.tfp_growth, {k: v[-24:] for k, v in self.past_use.items()})
            self.f_pipe = self._usual_pipe()  # what was ordered before: enough to replace what wears out
        sh = self.sh = self.sh if self.settling else self.book.update(self.t, self.events)
        # world prices follow domestic ones slowly, so shocks move relative prices
        self.P_world *= (1 + cfg.inflation_target) ** (1 / 12) * (self.P / self.P_world) ** (1 / 36)
        # strategic reserves cushion the first months of an energy or import shock
        energy, imports, short = sh.energy_price, sh.import_price, sh.import_shortage
        if self.lim is not None:
            energy *= self.lim.energy.price
            self.sec_dear = 1 + self.sec_raw * (self.lim.materials.price - 1)
        self.reserve_now = 0.0
        if pol.strategic_reserve > 0:
            if max(energy - 1, imports - 1, short) > 0.05 and self.reserve_months > 0:
                self.reserve_now = pol.strategic_reserve * min(1.0, self.reserve_months)
                self.reserve_months -= 1
            elif energy < 1.1 and short < 0.02:
                self.reserve_months = min(RESERVE_MONTHS, self.reserve_months + 0.5)
        self.energy_rel, self.import_rel = energy, imports
        self.shortage = short * (1 - self.reserve_now)
        felt = 1 + (energy - 1) * (1 - self.reserve_now)
        self.energy_rel_firm = felt - pol.energy_cap * max(0.0, felt - 1)
        self.tariff_rate = pol.tariff + sh.tariff
        self.outage_known, self.outage = self.outage, sh.ai_outage
        r = self.occ_req
        self.occ_hours = 1 + (sh.hours_contact - 1) * np.clip(r[:, PHY] + 0.7 * r[:, SOC], 0, 1)
        # crisis signal: the shock itself, or joblessness well above where the economy started
        jobs = float(np.clip((self.u_now - self.u_ref - 0.015) / 0.04, 0, 1))
        self.crisis = max(min(1.0, sh.severity), jobs)
        # one-off hits to share prices and banks
        if sh.equity < 0:
            self.unit_prem += math.log(max(0.05, 1 + sh.equity))
        if sh.bank_loss > 0:
            loss = sh.bank_loss * float(self.f_debt.sum())
            self.bank_money -= loss
            self.row_res += loss
        if sh.destruction > 0:
            hit = self.rng2.random(self.F) < 0.25  # fighting and storms are local
            lost = np.where(hit, min(0.9, 4 * sh.destruction), 0.0)
            self.f_cap *= 1 - lost
            self.f_inv *= 1 - lost
        # central bank
        pi, target = (1 + self.infl) ** 12 - 1, cfg.inflation_target
        belief = math.exp(-0.25 * abs(pi - target) / max(target, 0.005))
        self.trust = (1 - mac.trust_decay) * self.trust + mac.trust_decay * belief
        self.exp_infl = self.trust * target + (1 - self.trust) * pi
        want = target + mac.neutral_rate
        # Price rises that come straight from energy and import bills pass by themselves, so the bank
        # mostly looks through them and reacts to the rest.
        w = self.sec_share * self.sec_active
        direct = float((w * (self.sec_e * (self.energy_rel_firm - 1) + self.sec_m
                             * (self.import_rel * self.sec_dear * (1 + self.tariff_rate) - 1))).sum() / max(w.sum(), 1e-9))
        if self.lim is not None:
            direct += float((w * self.sec_land).sum() / max(w.sum(), 1e-9)) * self.lim.rent
        self.imported_infl += 0.1 * (12 * (direct - self.direct_cost) - self.imported_infl)
        self.direct_cost = direct
        core = pi - mac.look_through * self.imported_infl
        if mac.central_bank:
            want += mac.rate_inflation * (core - target) - mac.rate_jobs * (self.u_now - self.u_ref)
        # below the floor the bank buys assets instead, which works like a further cut (a "shadow rate")
        self.shadow = max(mac.rate_floor - mac.asset_purchases,
                          mac.rate_smoothing * self.shadow + (1 - mac.rate_smoothing) * want)
        self.rate = max(mac.rate_floor, self.shadow)
        # Last resort against falling prices: the central bank pays for extra public services. (Public
        # services rather than cash, so that no scenario gets a hidden basic income.)
        if mac.central_bank and (self.money_spend > 0 or self.shadow < mac.rate_floor - mac.asset_purchases + 0.002):
            gap = target - core
            self.money_spend = float(np.clip(self.money_spend + mac.money_finance * gap * (1 if gap > 0 else 2),
                                             0, mac.money_finance_max))
        self.debt_rate += (self.rate - self.debt_rate) / 36  # existing debt reprices slowly
        if self.settling:
            self.rate = self.shadow = target + mac.neutral_rate
            self.exp_infl, self.trust, self.money_spend = target, mac.trust_start, 0.0
        self.rate_gap = self.shadow - self.exp_infl - mac.neutral_rate

    # ==================================================================================
    # Technology
    # ==================================================================================
    def _update_tech(self):
        super()._update_tech()
        sh = self.sh
        self.hours *= sh.hours
        if self.wave is not None:  # machine work costs a fixed share of what the task paid at the start, and needs no supervisors
            price = self.wave.cost * self.wave_wage * self._nominal_path()
            self.aiq = np.where(self.wave_mix > 0, self.ai_price / np.maximum(price, 1e-9), 0.0)
            self.kappa = 0.0
        if self.cfg.ai.enabled and self.t >= self.ai_start:
            self.ai_price *= (1 + self.mac.ai_energy_share * (self.energy_rel - 1)) * sh.compute_price
            if self.lim is not None:  # never cheaper than the power it takes
                self.ai_price = max(self.ai_price, 1.25 * self._ai_power() * self.P_world * self.energy_rel)

    def _compute_capacity(self, yrs):
        cap = super()._compute_capacity(yrs) * self.sh.compute_supply
        if self.lim is None:
            return cap
        self.lim.connect()
        return min(cap, self.lim.connected / self._ai_power())

    def _ai_wanted(self):
        return self.compute_used / self.ai_ration

    def _ration_ai(self, At):
        """AI work that no computer can do, or no power line can feed, is not delivered: ``At`` is cut to what there is.
        (Costs were worked out with last month's cut.) AI's price follows what firms wanted, so in time they want less."""
        units = np.divide(At, np.maximum(self.aiq, 1e-12)[None, :], out=np.zeros_like(At), where=self.aiq[None, :] > 0)
        want, old = float(units.sum()) / self.ai_ration, self.ai_ration
        self.ai_ration = min(1.0, self.compute_cap / want) if want > 0 else 1.0
        return At * (self.ai_ration / old)

    # ==================================================================================
    # Physical limits
    # ==================================================================================
    def _usual_pipe(self):
        return self.mac.depreciation / 12 * self.f_cap * self.lim.cfg.build_months

    def _ai_power(self):
        """Energy per unit of AI work this month."""
        ai, yrs = self.cfg.ai, (self.t - self.ai_start) / 12
        then = ai.compute_start * self.N * (1 + (0.5 if ai.compute_growth is None else ai.compute_growth)) ** 3
        return self.lim.ai_power_per_unit(then, yrs, self.N)

    def _count_use(self, sec, Y, firms_energy, um):
        """What the economy used this month, and so next month's prices and supplies."""
        lim, materials, land = self.lim, float((um * self.sec_raw[sec]).sum()), float((Y * self._land_per_unit()[sec]).sum())
        if lim is None:
            for k, v in (("energy", firms_energy), ("materials", materials), ("land", land)):
                self.past_use[k].append(v)
            return
        lim.adapt()
        lim.energy.update(firms_energy + lim.ai_use)
        lim.materials.update(materials * lim.material_need)
        lim.land.update(land * lim.land_need)

    def _land_per_unit(self):
        return self.sec_land * self.sec_p0 / (1 + self.cfg.markup0)

    def _build(self, start_up):
        """Share of this month's orders that builders and machine makers can take on."""
        lim, price = self.lim, self.sec_ck[np.maximum(self.f_sector, 0)]
        orders = float((self.f_plan_units * price).sum()) + start_up / max(self._capital_price(), 1e-9)
        if lim is None:
            self.past_use["building"].append(orders)
            return 1.0
        lim.building.update(orders)
        share = min(1.0, lim.building.supply / max(orders, 1e-12))
        lim.queue = 1 - share
        return share

    def _start_wave(self, wave):
        """Past automation: spread the machines' share of the sector's work over its tasks, hands-on tasks first."""
        self.wave = wave
        if wave is None:
            return
        if self.cfg.ai.enabled:
            raise ValueError("a machine wave replaces the AI scenario: switch AI off")
        self.wave_wage = self.occ_wage / self._nominal_path()
        s = self.sec_names.index(wave.sector)
        a = self.alpha[s]
        hands = (self.occ_req[:, PHY] >= 0.5) & (a > 0)
        first = min(0.95, wave.share / max(a[hands].sum(), 1e-9))  # machines never do quite all of a task
        rest = (wave.share - first * a[hands].sum()) / max(a[~hands].sum(), 1e-9)
        self.wave_sec, self.wave_mix = s, np.where(hands, first, np.where(a > 0, min(0.95, max(rest, 0.0)), 0.0)) / wave.share

    def _prod_for(self, idx, occ, exp=None):
        noaug, aug = super()._prod_for(idx, occ, exp)
        return noaug * self.occ_hours[occ], aug

    def _new_sector(self):
        n = self.n_sec
        super()._new_sector()
        if self.n_sec > n:
            s = self.n_sec - 1
            uc = self.sec_p0[s] / (1 + self.cfg.markup0)
            self.sec_qe[s], self.sec_qm[s] = self.sec_e[s] * uc, self.sec_m[s] * uc
            self.sec_ck[s] = self.mac.capital_months * self.sec_p0[s]
            for f in np.flatnonzero(self.f_alive & (self.f_sector == s)):
                self._equip(f)

    # ==================================================================================
    # Firms: planning
    # ==================================================================================
    def _spawn_firm(self, f, s, money, exp_d, z, ready=0.0, price=None):
        super()._spawn_firm(f, s, money, exp_d, z, ready, price)
        if not self._built:
            return
        self.f_debt[f] = self.f_plan[f] = self.f_plan_units[f] = self.f_slope[f] = self.f_retained[f] = self.f_pipe[f] = 0.0
        self.f_wprem[f] = math.exp(self.rng2.normal(0, self.beh.wage_premia))
        self.f_pred[f] = exp_d
        self.f_long_d[f] = exp_d
        self.f_yield[f] = float(np.mean(self.f_yield[self.f_alive]))
        self.f_err[f] = 0.01
        self.f_share_ema[f] = 0.0
        self.f_cap[f] = 0.0
        if self.sec_ck[s] > 0:
            self._equip(f)

    def _equip(self, f):
        """Give a new firm its first capacity, paid for by the equity fund: second-hand at half
        price if there is any, otherwise new."""
        s = self.f_sector[f]
        need = self.f_exp_d[f] / self.mac.utilisation - self.f_cap[f]
        used = min(need, self.cap_pool[s])
        self.cap_pool[s] -= used
        price = self.sec_ck[s] * self._capital_price()
        self.fund_order += (need - used) * price
        # second-hand equipment comes from failed firms: the money goes to their bank
        paid = 0.5 * used * price
        self.fund_cash -= paid
        self.bank_money += paid
        self.f_cap[f] += need

    def _capital_price(self):
        """Price index of investment goods (1 at the start)."""
        x = 0.0
        for s in np.flatnonzero(self.w_capital):
            m = self.f_alive & (self.f_sector == s)
            p = np.average(self.f_price[m], weights=self.f_exp_d[m] + 1e-9) if m.any() else self.sec_p0[s] * self.P
            x += self.w_capital[s] * p / self.sec_p0[s]
        return float(x)

    def _sector_loss(self):
        """Share of output lost to missing inputs and failed harvests, by sector."""
        mean_m = 0.13
        loss = self.shortage * self.mac.shortage_pass * np.clip(self.sec_m / mean_m, 0, 2.5)
        out = 1 - np.clip(loss, 0, 0.9)
        out[self.sec_names.index("Food & agriculture")] *= self.sh.food_productivity
        if self.lim is not None:
            lim = self.lim
            for thing, share, heavy in zip((lim.energy, lim.materials, lim.land), (self.sec_e, self.sec_m * self.sec_raw, self.sec_land), HEAVY_USE):
                out *= 1 - thing.short * np.minimum(1.0, share / heavy)
        return 1 - out

    def _input_use(self):
        """Energy and import units per unit of output at today's prices, by sector."""
        mac = self.mac
        rel = max(self.energy_rel_firm, 0.05)
        self.sec_eff += (rel ** -(mac.energy_sigma_long - mac.energy_sigma) - self.sec_eff) / (12 * mac.input_adjust_years)
        qe = self.sec_qe * self.sec_eff * rel ** -mac.energy_sigma
        qm = self.sec_qm * (self.import_rel * self.sec_dear * (1 + self.tariff_rate)) ** -mac.import_sigma
        return qe, qm

    def _firm_plan(self):
        cfg, mac = self.cfg, self.mac
        sigma = cfg.task_sigma
        fa = np.flatnonzero(self.f_alive)
        sec = self.f_sector[fa]
        alpha = self.alpha[sec]
        h = self._human_cost()
        a = self._ai_cost(h)
        fin = np.isfinite(a)
        afin = np.where(fin, a, 0.0)
        hf = np.maximum(h[None, :] * self.f_wprem[fa, None] * (1 + self.pol.payroll_tax), 1e-9)  # own pay policy
        with np.errstate(divide="ignore"):
            ratio = np.where(fin[None, :], hf / np.where(fin, np.maximum(a, 1e-12), 1.0)[None, :], 0.0)
            pref_ai = np.where(ratio > 0, logistic(8.0 * np.log(np.maximum(ratio, 1e-12))), 0.0)
        s = self.f_ready[fa, None] * pref_ai * (1 - self.outage_known) * self.ai_ration
        if self.wave is not None:
            s = np.where((sec == self.wave_sec)[:, None], self.wave.level(self.t) * self.wave_mix[None, :], 0.0)
        c = np.maximum(s * afin[None, :] + (1 - s) * hf, 1e-9)

        def bundle(x):
            return (alpha * x ** (1 - sigma)).sum(1) ** (1 / (1 - sigma))
        C, C_noai = bundle(c), bundle(hf)
        C_full = bundle(np.maximum(np.where(fin[None, :], np.minimum(afin[None, :], hf), hf), 1e-9))
        self.f_savings = np.zeros(self.F)
        self.f_savings[fa] = 1 - C_full / C_noai
        Z = self.f_Z[fa] * self._tfp_level()
        self.sec_loss = self._sector_loss()
        self.sec_use = self._input_use()
        keep = 1 - self.sec_loss[sec]
        pe = self.P_world * self.energy_rel_firm
        pm = self.P_world * self.import_rel * (1 + self.tariff_rate)
        yld = self.f_yield[fa]  # how close real teams come to the planned output per hour
        mc = C / Z / yld / keep + self.sec_use[0][sec] * pe + self.sec_use[1][sec] * (pm * self.sec_dear[sec])
        if self.lim is not None:
            mc = mc + self._land_per_unit()[sec] * self.lim.rent * self.P_world
        # extra shifts beyond normal capacity cost more per unit
        load = self.f_exp_d[fa] / np.maximum(self.f_cap[fa], 1e-9)
        mc = mc * (1 + 0.5 * np.clip(load - 1, 0, mac.overtime))
        self.f_mc[fa] = 0.5 * self.f_mc[fa] + 0.5 * mc
        y = np.maximum(0.0, self.f_exp_d[fa] * (1 + cfg.inventory_target) - self.f_inv[fa]) * self.f_prod_bias[fa]
        # paying staff before sales needs cash, expected revenue, or a credit line
        line = np.maximum(self._credit_limit()[fa] - self.f_debt[fa], 0.0)
        afford = np.maximum(self.f_money[fa] + 0.7 * self.f_rev_ema[fa] + 0.5 * line, 0.0)
        y = np.minimum(np.minimum(y, afford / np.maximum(mc, 1e-9)), (1 + mac.overtime) * self.f_cap[fa])
        self.f_yplan = np.zeros(self.F)
        self.f_yplan[fa] = y
        y = y / yld
        E = (y / Z)[:, None] * alpha * (c / C[:, None]) ** (-sigma)
        Ht, At = (1 - s) * E, s * E
        if self.lim is not None:
            At = self._ration_ai(At)
            Ht = np.maximum(E - At, 0.0)
        Ht[:, self.aiops] += self.kappa * At.sum(1)
        self.f_Ht[fa], self.f_At[fa] = Ht, At
        self.f_Et = np.zeros((self.F, self.K))
        self.f_Et[fa] = E
        self.f_ytarget = np.zeros(self.F)
        self.f_ytarget[fa] = y
        self._h_cost, self._a_cost = h, a
        if self.outage > self.outage_known:  # caught by surprise: planned AI work fails to turn up
            self.f_At *= (1 - self.outage) / max(1 - self.outage_known, 1e-9)

    def _credit_limit(self):
        return self.credit_mult * self.mac.loan_months * self.f_rev_ema

    # ==================================================================================
    # Labour market
    # ==================================================================================
    def _quit_prob(self, emp):
        # people leave low-paying firms, and quit more when jobs are easy to find
        prem = self.f_wprem[self.h_firm[emp]]
        easy = np.clip(self.occ_jf[self.h_occ[emp]] / 0.3, 0.4, 1.5)
        return np.clip(self.cfg.quit_rate * np.exp(-5 * (prem - 1)) * easy, 0, 0.05)

    def _layoff_limit(self, excess, Hcur):
        beh, cfg = self.beh, self.cfg
        cash = np.clip(self.f_money / np.maximum(cfg.cash_buffer * self.f_cost_ema, 1e-9), 0, 1)
        cap = 0.20 * (1 - beh.hoarding * cash)
        # firms that can afford it wait before cutting staff: a small surplus is not acted on
        excess = np.maximum(0, excess - (beh.idle_staff * cash)[:, None] * Hcur)
        kept = self.pol.job_retention * self.crisis if self.crisis > 0.1 else 0.0
        if kept > 0:
            pay = self.occ_wage * self.f_wprem[:, None]
            self.f_retained = RETENTION_PAY * kept * (excess * pay).sum(1)
            excess = excess * (1 - kept)
        else:
            self.f_retained = np.zeros(self.F)
        # small teams cannot be cut by a fraction of a person: now and then one goes
        one = self.rng2.random(Hcur.shape) < cap[:, None] * 2.0
        closing = self.f_Ht < 1e-9
        return np.minimum(excess, cap[:, None] * Hcur + one + 0.3 * closing * Hcur)

    def _reservation_wage(self, seekers):
        base = super()._reservation_wage(seekers)
        # people hold out for something close to their last pay, less so the longer they look
        wait = (1 - self.beh.reservation_decay) ** self.h_unemp_dur[seekers]
        own = 0.75 * self.h_last_wage[seekers] * wait * (self.h_exp[seekers] > 0)
        return np.maximum(base, np.where(self.h_htm[seekers], 0.8, 1.0) * own)

    def _vacancy_order(self, vf):
        return self.rng2.random(len(vf)) / self.f_wprem[vf] ** 8  # better-paying firms fill first

    def _wage_growth(self, u, v):
        cfg = self.cfg
        gap = self.day1.unemployment - u
        gap_all = self.day1.unemployment - self.u_now
        dlw = cfg.wage_phillips * gap + 0.03 * np.maximum(0.0, v - u)
        dlw = np.clip(np.where(dlw < 0, dlw * cfg.wage_down_rigidity, dlw), -0.015, 0.02)
        rel = dlw - np.average(dlw[self.occ_active])
        self.occ_trend = 0.92 * self.occ_trend + 0.08 * 12 * rel
        self.occ_risk = 0.9 * self.occ_risk + 0.1 * u
        # pay follows expected inflation, productivity, and part of any unexpected inflation
        pi = (1 + self.infl) ** 12 - 1
        catch_up = 0.113 * (pi - cfg.inflation_target)  # Kremer et al. 2025, EU27 estimate
        # In the warm-up, find the average pay pressure that comes only from some occupations being
        # tight while others are slack, and take it out: pay then settles at normal unemployment.
        emp = np.bincount(self.h_occ[self.h_status == EMP], minlength=self.K) + 1e-9
        if self.settling:
            total = gap_all * cfg.wage_phillips * (1 if gap_all > 0 else cfg.wage_down_rigidity)
            self.wage_bias += 0.05 * (float(np.average(dlw, weights=emp)) - total - self.wage_bias)
        dlw = dlw - self.wage_bias
        out = dlw + (cfg.wage_indexation * self.exp_infl + cfg.tfp_growth + catch_up) / 12
        return np.where(out < 0, NOMINAL_CUT * out, out)  # outright pay cuts are rare

    def _participation(self):
        st, rng = self.h_status, self.rng2
        x = rng.random(self.N)
        jf = self.occ_jf[self.h_occ]
        leave = (st == UNEMP) & (self.h_unemp_dur >= 12) & (x < self.beh.give_up * np.clip(1.3 - jf / 0.3, 0.2, 1.3))
        back = (st == OUT) & (x < 0.02 + 0.25 * np.maximum(0, jf - 0.15))
        self.h_status[leave] = OUT
        self.h_ui_left[leave] = 0
        self.h_status[back] = UNEMP
        self.h_unemp_dur[back] = 1

    def _occ_value(self, idx, cand, exp=None):
        val = super()._occ_value(idx, cand, exp)
        return val * np.exp(np.clip(2.5 * self.beh.trend_following * self.occ_trend[cand], -0.8, 0.4))

    # ==================================================================================
    # Production
    # ==================================================================================
    def _limit_output(self, fa, Y):
        self.f_yield[fa] = 0.85 * self.f_yield[fa] + 0.15 * self._team_yield(fa, Y)
        # staff kept on without enough work stand partly idle instead of piling up stock
        Y = np.minimum(Y, 1.03 * self.f_yplan[fa])
        return np.minimum(Y, (1 + self.mac.overtime) * self.f_cap[fa]) * (1 - self.sec_loss[self.f_sector[fa]])

    def _team_yield(self, fa, Y):
        """Output relative to what the same hours would make if every task were staffed exactly."""
        emp = np.flatnonzero(self.h_status == EMP)
        hours = np.bincount(self.h_firm[emp], weights=self.h_prod[emp], minlength=self.F)[fa] + self.f_At[fa].sum(1)
        plan = self.f_Et[fa].sum(1)
        full = self.f_ytarget[fa] * np.divide(hours, plan, out=np.zeros(len(fa)), where=plan > 0)
        return np.clip(np.divide(Y, full, out=np.ones(len(fa)), where=full > 1e-9), 0.6, 1.05)

    def _firm_pay(self, emp, gross):
        return gross * self.f_wprem[self.h_firm[emp]]

    def _other_costs(self, fa, Y):
        """Energy and imported inputs, bought at world prices."""
        sec, xf, Pw = self.f_sector[fa], self.xf, self.P_world
        dep = self.day1.energy_import_share
        ue = Y * self.sec_use[0][sec]
        um = Y * self.sec_use[1][sec]
        bill_e = ue * Pw * self.energy_rel_firm
        bill_m = um * Pw * self.import_rel * self.sec_dear[sec]
        tariff = bill_m * self.tariff_rate
        self.f_money[fa] -= bill_e + bill_m + tariff
        self.f_cost[fa] += bill_e + bill_m + tariff
        # reserves supply part of the energy at the normal price; government pays the rest of the cap
        UE = float(ue.sum())
        firms_bill = float(bill_e.sum())
        if self.cfg.limits.on and self.lim is None and not self.settling:
            self._count_use(sec, Y, UE, um)
        if self.lim is not None:
            lim = self.lim
            lim.ai_use = self.compute_used * self._ai_power() if self.cfg.ai.enabled and self.t >= self.ai_start else 0.0
            self._count_use(sec, Y, UE, um)
            power = lim.ai_use * Pw * self.energy_rel  # the AI provider's own bill
            self.ai_money -= power
            UE, firms_bill = UE + lim.ai_use, firms_bill + power
            rent = Y * self._land_per_unit()[sec] * lim.rent * Pw
            self.f_money[fa] -= rent
            self.f_cost[fa] += rent
            self.land_money += float(rent.sum())
            xf["land_rent"] = float(rent.sum())
        res = self.reserve_now * UE if self.energy_rel > 1.05 else 0.0
        market = (UE - res) * Pw * self.energy_rel
        home, abroad = market * (1 - dep), market * dep
        self.energy_money += home
        self.row_money += abroad + float(bill_m.sum())
        self.gov_money += float(tariff.sum()) - (market - firms_bill)
        self.reserve_used += res
        if self.reserve_used > 0 and self.energy_rel < 1.1:  # buy back what was used
            back = min(self.reserve_used, 0.1 * UE)
            pay = back * Pw * self.energy_rel
            self.gov_money -= pay
            self.energy_money += pay * (1 - dep)
            self.row_money += pay * dep
            self.reserve_used -= back
            xf["reserve"] += pay
        xf["energy_cap"] += max(0.0, market - firms_bill)
        xf["energy_dom"] += home
        xf["tariff"] += float(tariff.sum())
        xf["imports"] += abroad + float(bill_m.sum())
        xf["imports_real"] += (UE - res) * dep + float(um.sum())
        self.energy_base = 0.8 * self.energy_base + 0.2 * UE * (1 - dep) * Pw if self.energy_base else UE * (1 - dep) * Pw
        # payroll tax
        ptax = self.pol.payroll_tax * np.bincount(self.h_firm[self.h_status == EMP],
                                                  weights=self.h_wage[self.h_status == EMP], minlength=self.F)
        self.f_money -= ptax
        self.f_cost += ptax
        self.gov_money += ptax.sum()
        xf["payroll_tax"] += float(ptax.sum())
        # job-retention scheme
        paid = self.f_retained[fa]
        if paid.any():
            self.f_money[fa] += paid
            self.f_cost[fa] -= paid
            self.gov_money -= paid.sum()
            xf["retention"] += float(paid.sum())

    # ==================================================================================
    # Government
    # ==================================================================================
    def _government_transfers(self):
        super()._government_transfers()
        pol, xf = self.pol, self.xf
        if pol.crisis_transfer > 0 and self.crisis > 0.1:
            amount = pol.crisis_transfer * self.crisis * self.W0 * self.living
            if pol.crisis_transfer_reach >= 1:
                who = np.ones(self.N, bool)
            else:
                rich = self.h_yperm + 0.02 * np.maximum(self.h_money, 0)
                who = rich <= np.quantile(rich, pol.crisis_transfer_reach)
            self.h_money[who] += amount
            self.h_inc[who] += amount
            cost = amount * who.sum()
            self.gov_money -= cost
            self.flow["assist"] += cost
            xf["crisis_cash"] += cost
        if pol.wage_subsidy > 0:
            emp = self.h_status == EMP
            line = 0.75 * self.W0 * self.living
            top = np.where(emp, pol.wage_subsidy * np.maximum(0, line - self.h_wage), 0.0)
            self.h_money += top
            self.h_inc += top
            self.gov_money -= top.sum()
            self.flow["assist"] += top.sum()
            xf["wage_subsidy"] += float(top.sum())

    def _gov_consumption_budget(self):
        """Public services keep their share of trend GDP. That share moves with lasting changes in
        revenue, permanent programmes and interest, and slowly with public debt, but not with
        the extra benefits and lost taxes of a downturn (automatic stabilisers)."""
        pol = self.pol
        trend = self.gdp_trend
        excess = (-self.gov_money - self.monetised) / (12 * trend) - self.day1.public_debt - pol.debt_anchor - self.mp_anchor
        b = self.budget
        share = (GOV_SHARE + (b["rev"] - self.budget0["rev"]) - (b["prog"] - self.budget0["prog"])
                 - (b["int"] - self.budget0["int"]) - self.mac.debt_brake * excess)
        share = float(np.clip(share, 0.5 * pol.gov_consumption, 2.0 * GOV_SHARE))
        self.gov_share = 0.92 * self.gov_share + 0.08 * share
        return self.gov_share * trend

    def _government_close(self):
        super()._government_close()
        fl, xf, gdp = self.flow, self.xf, max(self.gdp_nom, 1e-9)
        growth = self.cfg.inflation_target + self.cfg.tfp_growth
        # budgets are planned on potential output: revised up quickly, down only slowly
        ratio = gdp / self.gdp_trend
        self.gdp_trend *= (1 + growth) ** (1 / 12) * ratio ** (0.02 if ratio > 1 else self.mac.potential_revision)
        rev = (fl["income_tax"] + fl["corp_tax"] + fl["div_tax"] + fl["compute_tax"] + fl["wealth_tax"] + fl["estate_tax"]
               + fl["swf_gov_div"] + xf["payroll_tax"] + xf["tariff"] + xf["windfall"])
        prog = fl["ubi"] + fl["swf_div"] + fl["stipend"] + fl["tuition_sub"] + fl["jg"] + xf["wage_subsidy"]
        for k, v in (("rev", rev), ("prog", prog), ("int", xf["interest"])):
            self.budget[k] += 0.04 * (v / gdp - self.budget[k])

    # ==================================================================================
    # Goods market
    # ==================================================================================
    def _spending_plan(self, mpc, m, Lt, eq):
        cfg, beh = self.cfg, self.beh
        risk = self.occ_risk[self.h_occ] / max(self.u_ref, 0.02) - 1
        cushion = Lt * self.h_cushion * np.clip(1 + 0.25 * beh.caution * risk, 0.7, 2.5)
        mpc = np.where(self.h_htm, 0.985, mpc)
        # people with savings plan on their income over the last year or two, the rest on this month's
        self.h_ylong += 0.04 * (self.h_yperm - self.h_ylong)
        base = np.where(self.h_htm, self.h_yperm, (1 - beh.smoothing) * self.h_yperm + beh.smoothing * self.h_ylong)
        B = mpc * base + self._cash_speed() * (m - cushion) + cfg.equity_spend * eq
        B *= np.clip(1 - beh.rate_response * self.rate_gap, 0.93, 1.07) * self.sh.confidence * self.thrift
        last = self.h_cons_nom
        if beh.habit > 0 and last.any():
            keep = np.where(last > 0, beh.habit, 0.0)
            B = keep * last * (1 + self.infl) + (1 - keep) * B  # habits are about what money buys
        return B

    def _tilt_shares(self, secs, share):
        cd = self.sh.contact_demand
        if cd >= 1:
            return share
        new = share * np.maximum(0.05, 1 + (cd - 1) * self.contact[secs])
        lost = max(0.0, 1 - new.sum())
        safe = share * (self.contact[secs] < 0.3)
        # part of what people cannot buy moves to other goods, the rest is saved
        return new + 0.25 * lost * safe / max(safe.sum(), 1e-9)

    def _other_buyers(self, secs):
        xf, F = self.xf, self.F
        rev, req = np.zeros(F), np.zeros(F)
        nom = real = 0.0

        def buy(budget, weights):
            nonlocal nom, real
            w = weights[secs]
            if budget <= 0 or w.sum() <= 0:
                return 0.0, 0.0
            sp, re, rv, q = self._institutional(secs, budget * w / w.sum())
            np.add(rev, rv, out=rev)
            np.add(req, q, out=req)
            nom += sp
            real += re
            return float(sp), float(re)

        gdp = self.gdp_ema
        # investment ordered last month
        start_up = 0.15 * self.fund_order  # new firms equip themselves over several months
        if self.cfg.limits.on and not self.settling:
            taken = self._build(start_up)
            start_up *= taken
            self.f_plan *= taken
            self.f_plan_units *= taken
        plan = float(self.f_plan.sum()) + start_up
        if plan > 0:
            sp, re = buy(plan, self.w_capital)
            phi = sp / plan
            self.f_money -= phi * self.f_plan
            if self.lim is None:
                self.f_cap += phi * self.f_plan_units
            else:
                self.f_pipe += phi * self.f_plan_units
            self.fund_cash -= phi * start_up
            self.fund_order -= phi * start_up
            xf["invest"], xf["invest_real"] = sp, re
        if self.lim is not None:
            done = self.f_pipe / self.lim.cfg.build_months
            self.f_cap += done
            self.f_pipe -= done
        self.f_plan[:] = 0
        self.f_plan_units[:] = 0
        # the rest of the world spends what it earns here, with a delay
        rel = self.P / self.P_world
        self.row_receipts = 0.97 * self.row_receipts + 0.03 * xf["imports"]
        budget = (self.row_receipts + 0.02 * (self.row_money - 3 * self.row_receipts)) \
            * rel ** -self.mac.export_elasticity * self.sh.export_demand
        w_export = self.w_export
        if self.wave is not None and self.wave.abroad > 0:
            w_export = w_export * self._export_pull(secs)
            budget *= w_export.sum()
        sp, _ = buy(min(max(budget, 0.0), max(self.row_money, 0.0)), w_export)
        self.row_money -= sp
        xf["exports"] = sp
        # energy producers' running costs
        sp, _ = buy(min(ENERGY_COST_SHARE * self.energy_base, max(self.energy_money, 0.0)), self.w_energy)
        self.energy_money -= sp
        # defence and crisis investment
        sp, _ = buy(self.sh.defence * gdp, self.w_defence)
        self.gov_money -= sp
        xf["defence"] = sp
        sp, xf["extra_services"] = buy(self.money_spend * gdp, self.sec_gov)
        self.gov_money -= sp
        self.monetised += sp
        xf["money_financed"] = sp
        extra = self.pol.stimulus * self.crisis if self.crisis > 0.1 else 0.0
        extra += 0.0025 * self.pol.strategic_reserve  # storing the reserves
        sp, _ = buy(extra * gdp, self.w_capital)
        self.gov_money -= sp
        xf["stimulus"] = sp
        nom -= xf["imports"]
        real -= xf["imports_real"]
        xf["other_real"] = real
        return nom, real, rev, req

    def _export_pull(self, secs):
        """Foreign spending on each sector relative to normal: more where goods got cheaper than the average here."""
        price = np.ones(self.S)
        for s in secs:
            m = self.f_alive & (self.f_sector == s)
            price[s] = np.average(self.f_price[m], weights=self.f_exp_d[m] + 1e-9) / self.sec_p0[s]
        rel = price / float((self.w_export * price).sum() / self.w_export.sum())
        return np.clip(rel ** -self.wave.abroad, 0.2, 5.0)

    def _price_index(self, nom, real):
        """Consumer prices (the classic model's index covers all spending)."""
        c = self.flow["cons_real"]
        return self.flow["cons_nom"] / c if c > 0 else 0.0

    # ==================================================================================
    # Firm finance: expectations, prices, investment, credit, exits
    # ==================================================================================
    def _firm_finance(self):
        cfg, mac, beh, xf, rng = self.cfg, self.mac, self.beh, self.xf, self.rng2
        fa = self.f_alive
        sec = np.maximum(self.f_sector, 0)
        # ---- interest, tax, repayment ----
        limit = self._credit_limit()
        lev = np.clip(self.f_debt / np.maximum(mac.loan_months * self.f_rev_ema, 1e-9), 0, 1.5)
        self.f_loan_rate = self.rate + mac.loan_spread + mac.risk_spread * lev ** 2 + self.sh.risk_premium
        interest = np.where(fa, self.f_debt * self.f_loan_rate / 12, 0.0)
        self.f_money -= interest
        self.bank_money += interest.sum()
        profit = self.f_revenue - self.f_cost - interest
        pk = self._capital_price()
        unit = self.sec_ck[sec] * pk  # price of a unit of capacity
        wear = mac.depreciation / 12
        depreciation = wear * self.f_cap * unit
        ctax = np.where(fa, self.pol.corporate_tax * np.maximum(0, profit - depreciation), 0.0)
        self.f_money -= ctax
        self.gov_money += ctax.sum()
        self.flow["corp_tax"] += ctax.sum()
        # normal repayment, plus calls on loans above the bank's limit
        due = self.f_debt / mac.loan_term + 0.03 * np.maximum(0, self.f_debt - limit)
        repay = np.where(fa, np.minimum(np.minimum(due, self.f_debt), np.maximum(self.f_money, 0)), 0.0)
        self.f_money -= repay
        self.f_debt -= repay
        self.f_cost_ema = np.where(fa, 0.8 * self.f_cost_ema + 0.2 * self.f_cost, 0)
        self.f_rev_ema = np.where(fa, 0.8 * self.f_rev_ema + 0.2 * self.f_revenue, 0)
        self.f_profit_ema = np.where(fa, 0.8 * self.f_profit_ema + 0.2 * (profit - ctax), 0)
        self._forecast(fa)
        # ---- wear and investment ----
        self.f_cap *= 1 - wear
        # buildings and machines are planned on sales over the last couple of years, not this month's
        self.f_long_d += np.where(fa, (self.f_exp_d - self.f_long_d) / mac.plan_months, 0.0)
        want = self.f_long_d * (1 + self.cfg.tfp_growth) / mac.utilisation
        if self.settling and fa.any():
            self.markup_ref += 0.05 * (float(self.f_markup[fa].mean()) - self.markup_ref)
        # unusually fat margins make it worth expanding beyond current sales
        want *= np.clip(1 + mac.margin_invest * (self.f_markup - self.markup_ref - 0.12), 1.0, 1.6)
        gap = want - self.f_cap
        if self.lim is not None:
            gap = gap - (self.f_pipe - self._usual_pipe())  # count what is already being built
        units = wear * self.f_cap + gap / mac.invest_months
        real_rate = self.f_loan_rate - self.exp_infl + (self.shadow - self.rate)
        mood = np.exp(-6 * (real_rate - mac.neutral_rate - mac.loan_spread)) * self.sh.confidence ** 3
        units = np.clip(units * np.clip(mood, 0.15, 1.5), 0, 0.04 * self.f_cap + 1e-9)
        units = np.where(fa, np.where(self.f_profit_ema < 0, 0.4, 1.0) * units, 0.0)
        cost = units * unit
        # ---- organisational AI adoption (an investment too) ----
        ready_cost = self._adopt_ai(fa, sec)
        need = cost + ready_cost
        target = cfg.cash_buffer * self.f_cost_ema
        own = np.maximum(0, self.f_money - 0.5 * target)
        line = np.maximum(0, limit - self.f_debt)
        usual = repay + (12 * self.day1.firm_debt * self.f_rev_ema - self.f_debt) / 24
        loan = np.minimum(line, np.maximum(need - own, np.clip(usual, 0, need)))
        # short of working cash: draw on the credit line
        short = np.maximum(0, 0.4 * target - self.f_money)
        loan = np.where(fa, np.maximum(loan, 0) + np.minimum(np.maximum(line - np.maximum(loan, 0), 0), short), 0.0)
        self.f_debt += loan
        self.f_money += loan
        xf["loans_new"] += float(loan.sum())
        can = np.maximum(0, self.f_money - 0.4 * target)
        scale = np.divide(np.minimum(need, can), need, out=np.zeros(self.F), where=need > 0)
        self.f_plan = need * scale
        self.f_plan_units = units * scale
        xf["ai_integration"] += float((ready_cost * scale).sum())
        div = np.where(fa, self.f_payout * np.maximum(0, self.f_money - target - self.f_plan), 0.0)
        self.f_money -= div
        self._div_in = div.sum()
        self._set_prices(fa, sec)
        self._pay_policy(fa, sec, profit)
        # ---- exits ----
        self.f_age[fa] += 1
        weak = fa & (self.f_profit_ema < 0) & (self.f_money < 0.5 * self.f_cost_ema)
        self.f_distress = np.where(weak, self.f_distress + 1, np.maximum(self.f_distress - 1, 0))
        med = np.zeros(self.S)
        for s in np.flatnonzero(self.sec_active):
            m = fa & (self.f_sector == s)
            if m.any():
                med[s] = np.median(self.f_exp_d[m])
        tiny = fa & (self.f_exp_d < 0.08 * med[sec])
        self.f_small = np.where(tiny, self.f_small + 1, 0)
        dead = fa & ((self.f_money < -0.3 * self.f_cost_ema - 1e-6) | (self.f_distress >= 9) |
                     (self.f_small >= 18) | ((self.f_exp_d < 1e-4) & (self.f_age > 12)))
        for f in np.flatnonzero(dead):
            self._close_firm(f)

    def _forecast(self, fa):
        """Three simple forecasting rules; each firm leans on the one that has worked best for it."""
        # customers a firm had to turn away mostly bought elsewhere: count only part of them
        sold = self.f_revenue / np.maximum(self.f_price, 1e-9)
        d = sold + 0.25 * np.maximum(0, self.f_demand - sold)
        scale = np.maximum(self.f_exp_d, 1e-9)[:, None]
        miss = np.clip((self.f_pred - d[:, None]) / scale, -2, 2)
        self.f_err = 0.85 * self.f_err + 0.15 * miss ** 2
        smooth, level, anchor = self.f_pred[:, 0], self.f_pred[:, 1] - 2 * self.f_slope, self.f_pred[:, 2]
        new_level = 0.7 * level + 0.3 * d
        self.f_slope = np.clip(0.8 * self.f_slope + 0.2 * (new_level - level), -0.05 * scale[:, 0], 0.05 * scale[:, 0])
        self.f_pred = np.stack([0.75 * smooth + 0.25 * d, new_level + 2 * self.f_slope, 0.94 * anchor + 0.06 * d], 1)
        rel = self.f_err / np.maximum(self.f_err.mean(1, keepdims=True), 1e-9)
        w = np.exp(-self.beh.forecast_switching * rel)
        self.f_rule_w = w / w.sum(1, keepdims=True)
        self.f_exp_d = np.where(fa, np.maximum((self.f_rule_w * self.f_pred).sum(1), 1e-9), 0.0)

    def _set_prices(self, fa, sec):
        cfg, beh = self.cfg, self.beh
        step = cfg.markup_step
        secp, sect = np.zeros(self.S), np.zeros(self.S)
        for s in np.flatnonzero(self.sec_active):
            m = fa & (self.f_sector == s)
            if m.any():
                secp[s] = np.average(self.f_price[m], weights=np.maximum(self.f_exp_d[m], 1e-9))
                sect[s] = self.f_rev_ema[m].sum()
        share = np.where(fa, self.f_rev_ema / np.maximum(sect[sec], 1e-9), 0)
        self.f_share_ema = np.where(self.f_share_ema > 0, 0.93 * self.f_share_ema + 0.07 * share, share)
        gain = np.clip(share / np.maximum(self.f_share_ema, 1e-9) - 1, -0.2, 0.2)
        sold_out = self.f_inv < 0.05 * self.f_exp_d
        glut = self.f_inv > 2.0 * cfg.inventory_target * self.f_exp_d
        dm = np.where(sold_out, step, np.where(glut, -step, 0.0))
        dm = dm - 0.5 * step * (self.f_price > 1.1 * secp[sec]) + 0.25 * beh.share_markup * gain
        dm += 0.02 * (cfg.markup0 - self.f_markup)  # rivals and entrants pull margins back to normal
        # At full capacity with many customers turned away (not just a short stockout), a firm charges what the market bears.
        # That scarcity profit is also what pays for new capacity.
        sold = self.f_revenue / np.maximum(self.f_price, 1e-9)
        turned_away = np.clip(1 - sold / np.maximum(self.f_demand, 1e-9), 0, 1)
        full = np.clip((self.f_output / np.maximum(self.f_cap, 1e-9) - 0.95) / 0.10, 0, 1)
        dm += (1 + self.f_markup) * np.minimum(0.04, 0.25 * np.maximum(0, turned_away - 0.12) * full)
        self.f_markup = np.where(self.f_llm, self.f_markup, np.clip(self.f_markup + dm, 0.02, 9.0))
        wanted = (1 + self.f_markup) * self.f_mc
        gap = np.where(fa, wanted / np.maximum(self.f_price, 1e-9) - 1, 0.0)
        change = fa & (self.rng2.random(self.F) < np.clip(beh.reprice + beh.reprice_gap * np.abs(gap), 0, 0.95))
        move = np.where(gap > 0, gap, beh.pass_down * gap)
        self.f_price = np.where(change, self.f_price * (1 + move), self.f_price)
        self.xf["repriced"] = float(change.sum() / max(fa.sum(), 1))

    def _pay_policy(self, fa, sec, profit):
        """Firms short of staff or doing well raise pay relative to the going rate; weak ones trim it."""
        want = self.f_Ht.sum(1)
        short = np.clip(1 - np.divide(self.f_H.sum(1), want, out=np.ones(self.F), where=want > 1e-9), 0, 1)
        margin = np.divide(profit, np.maximum(self.f_revenue, 1e-9), out=np.zeros(self.F), where=self.f_revenue > 0)
        usual = np.average(margin[fa], weights=self.f_rev_ema[fa] + 1e-9) if fa.any() else 0.0
        d = 0.02 * np.maximum(0, short - 0.05) + 0.02 * np.clip(margin - usual, -0.2, 0.2) - 0.02 * (self.f_wprem - 1)
        self.f_wprem = np.where(fa, np.clip(self.f_wprem + d + self.rng2.normal(0, 0.1 * self.beh.wage_premia, self.F),
                                            0.75, 1.35), 1.0)

    def _adopt_ai(self, fa, sec):
        """Raise AI readiness where it saves money; returns what the reorganisation costs."""
        ai = self.cfg.ai
        if not ai.enabled or self.t < self.ai_start:
            return np.zeros(self.F)
        secr = np.zeros(self.S)
        for s in np.flatnonzero(self.sec_active):
            m = fa & (self.f_sector == s)
            if m.any():
                secr[s] = self.f_ready[m].mean()
        push = np.clip(5 * self.f_savings, 0, 1) * (0.5 + secr[sec])
        cash = np.clip(self.f_money / np.maximum(self.cfg.cash_buffer * self.f_cost_ema, 1e-9), 0.2, 1.2)
        old = self.f_ready
        tgt = self.f_ready_target
        has_t = ~np.isnan(tgt)
        grow = ai.firm_adoption_speed * push * cash * (1 - old)
        new = np.where(has_t, old + 0.1 * (np.nan_to_num(tgt) - old), old + grow)
        self.f_ready = np.clip(np.where(fa, new, old), 0, 1)
        return self.mac.ai_integration * np.maximum(0, self.f_ready - old) * self.f_cost_ema

    def _close_firm(self, f):
        s = self.f_sector[f]
        # the bank recovers cash first and writes off the rest
        pay = min(max(self.f_money[f], 0.0), self.f_debt[f])
        self.f_money[f] -= pay
        lost = self.f_debt[f] - pay
        self.bank_money -= lost
        self.f_debt[f] = 0.0
        self.xf["defaults"] += float(lost)
        self.cap_pool[s] += 0.8 * (self.f_cap[f] + self.f_pipe[f])
        self.f_cap[f] = self.f_pipe[f] = self.f_plan[f] = self.f_plan_units[f] = 0.0
        super()._close_firm(f)

    # ==================================================================================
    # Energy producers, banks, bond holders
    # ==================================================================================
    def _ai_dividend_home(self, div):
        out = self.day1.ai_foreign_share * div
        self.row_money += out
        self.xf["ai_abroad"] = out
        return div - out

    def _ai_provider(self):
        super()._ai_provider()
        pol, xf = self.pol, self.xf
        # energy producers: running costs were spent in the goods market; tax and pay out the rest
        profit = xf["energy_dom"] - ENERGY_COST_SHARE * self.energy_base
        tax = pol.corporate_tax * max(0.0, profit)
        extra = max(0.0, xf["energy_dom"] - 1.2 * self.energy_base)
        windfall = pol.windfall_tax * extra * (1 - pol.corporate_tax)
        tax, windfall = min(tax, max(self.energy_money, 0)), min(windfall, max(self.energy_money - tax, 0))
        self.energy_money -= tax + windfall
        self.gov_money += tax + windfall
        self.flow["corp_tax"] += tax
        xf["windfall"] += windfall
        xf["energy_profit"] = profit - tax - windfall
        div = max(0.0, self.energy_money - 1.5 * ENERGY_COST_SHARE * self.energy_base)
        self.energy_money -= div
        self._div_in += div
        if self.land_money > 0:  # extra rent goes to the owners of land, who are taken to be the owners of shares
            tax = pol.corporate_tax * self.land_money
            self.gov_money += tax
            self.flow["corp_tax"] += tax
            self._div_in += self.land_money - tax
            self.land_money = 0.0

    def _capital_market(self):
        mac, pol, xf = self.mac, self.pol, self.xf
        loans = float(self.f_debt.sum())
        # banks fund loans at the policy rate and keep the spread
        fund = loans * self.rate / 12
        self.bank_money -= fund
        self.gov_money += fund
        # interest on public debt goes to savers at home and abroad
        i = max(self.debt_rate, 0.0) / 12
        hh = np.maximum(self.h_money, 0) * i
        tax = pol.dividend_tax * hh
        abroad = i * self.row_res
        self.h_money += hh - tax
        self.h_inc += hh - tax
        self.row_money += abroad
        self.gov_money -= hh.sum() - tax.sum() + abroad
        self.flow["div_tax"] += tax.sum()
        xf["interest"] += float(hh.sum() + abroad - fund)
        # bank capital: rebuild first, then pay dividends; the state steps in if it is wiped out
        goal = mac.bank_capital * loans
        if self.bank_money > goal:
            div = 0.2 * (self.bank_money - goal)
            self.bank_money -= div
            self._div_in += div
        elif self.bank_money < 0.02 * loans:
            inject = 0.1 * (0.02 * loans - self.bank_money)
            self.bank_money += inject
            self.gov_money -= inject
            xf["bank_bailout"] += inject
        ratio = self.bank_money / max(loans, 1e-9)
        own = float(np.clip(ratio / mac.bank_floor, 0.25, 1.0))
        squeeze = 1 - min(own, self.sh.credit)
        self.credit_mult = 1 - squeeze * (1 - pol.credit_guarantee)
        super()._capital_market()

    @property
    def unit_price(self):
        rate = self.cfg.discount_rate + float(np.clip(self.rate_gap, -0.02, 0.06)) + 0.5 * self.sh.risk_premium
        return 12 * self.div_ema / max(rate, 0.01) * math.exp(self.unit_prem)

    # ==================================================================================
    # Records
    # ==================================================================================
    def _record(self):
        super()._record()
        r, st, xf, N = self.records[-1], self.h_status, self.xf, self.N
        out = int((st == OUT).sum())
        lf = max(N - int((st == TRAIN).sum()) - out, 1)
        un = st == UNEMP
        r["unemployment"] = un.sum() / lf
        r["long_term_unemp"] = (un & (self.h_unemp_dur >= 12)).sum() / lf
        self.u_now = 0.7 * self.u_now + 0.3 * r["unemployment"]
        gdp, year = max(r["gdp_nominal"], 1e-9), max(12 * self.gdp_ema, 1e-9)
        # Public services per person, valued at cost like in GDP (job-guarantee work included).
        services = (self.flow["gov_real"] + xf["extra_services"] + self.flow["jg"] / max(self.P, 1e-9)) / N
        r["gdp_real"] += xf["other_real"]
        r["gov_debt_gdp"] -= self.monetised / year
        r["tax_revenue_gdp"] += (xf["payroll_tax"] + xf["tariff"] + xf["windfall"]) / gdp
        r["labor_productivity"] = r["gdp_real"] / max(int((st == EMP).sum()), 1)
        cap = float(self.f_cap.sum())
        loans = float(self.f_debt.sum())
        r.update({
            "participation": lf / N, "not_looking": out / N,
            "policy_rate": self.rate, "shadow_rate": self.shadow, "real_rate_gap": self.rate_gap, "expected_inflation": self.exp_infl,
            "trust": self.trust,
            "loan_rate": (float(np.average(self.f_loan_rate[self.f_alive], weights=self.f_rev_ema[self.f_alive] + 1e-9))
                          if self.f_alive.any() else self.rate),  # a shock can wipe out every firm
            "energy_price": self.energy_rel * self.P_world / self.P, "import_price": self.import_rel * self.P_world / self.P,
            "imports_gdp": xf["imports"] / gdp, "exports_gdp": xf["exports"] / gdp,
            "trade_balance_gdp": (xf["exports"] - xf["imports"]) / gdp,
            "investment_gdp": xf["invest"] / gdp, "investment_real": xf["invest_real"],
            "capacity_use": float(self.f_output.sum() / cap) if cap > 0 else 0.0,
            "business_debt_gdp": loans / year, "bank_capital_ratio": self.bank_money / max(loans, 1e-9),
            "credit_supply": self.credit_mult, "defaults_gdp": xf["defaults"] / gdp,
            "money_financed_gdp": xf["money_financed"] / gdp, "interest_gdp": xf["interest"] / gdp, "defence_gdp": xf["defence"] / gdp,
            "crisis_spending_gdp": (xf["energy_cap"] + xf["retention"] + xf["crisis_cash"] + xf["stimulus"]
                                    + xf["wage_subsidy"] + xf["bank_bailout"] + xf["reserve"]) / gdp,
            "energy_profit_gdp": xf["energy_profit"] / gdp, "windfall_tax_gdp": xf["windfall"] / gdp,
            "low40_cons_real": float(np.sort(self.h_cons_real)[:int(0.4 * N)].mean()),
            # Wellbeing: average log of private spending plus an equal share of public services, so that a
            # policy cannot look good just by moving money from services to private spending.
            "services_real": services, "wellbeing_log": float(np.log(np.maximum(self.h_cons_real + services, 0.02)).mean()),
            "price_change_share": xf["repriced"], "low_savings_share": float((self.h_money < 0.5 * self.h_yperm).mean()),
            "shock_severity": self.sh.severity, "crisis": self.crisis,
        })
        if self.lim is not None:
            lim = self.lim
            r.update({
                "energy_scarcity": lim.energy.price, "material_scarcity": lim.materials.price, "land_scarcity": lim.land.price,
                "energy_use": lim.energy.use / lim.energy_ref, "energy_supply": lim.energy.supply / lim.energy_ref,
                "material_use_vs_supply": lim.materials.use / lim.materials.supply, "land_use_vs_supply": lim.land.use / lim.land.supply,
                "ai_energy_share": lim.ai_use / max(lim.energy.use, 1e-12), "ai_power_vs_connected": lim.ai_use / lim.connected,
                "output_lost": float(self.sec_loss[np.maximum(self.f_sector, 0)] @ self.f_rev_ema / max(self.f_rev_ema.sum(), 1e-9)),
                "building_queue": lim.queue, "ai_refused": 1 - self.ai_ration, "land_rent_gdp": xf.get("land_rent", 0.0) / gdp,
            })
