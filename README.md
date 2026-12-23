# econsim: AI, new work, and who gets the gains

An agent-based simulation for studying what happens to an economy when individual workers
and AI systems become far more productive, when some workers can do much more than others
across many roles, when new kinds of work appear at different speeds, and how different
**distribution regimes** (welfare state, UBI, robot/compute tax, sovereign wealth fund, job
guarantee, retraining, work sharing, laissez-faire) change the outcome.

Tens of thousands of individual households and hundreds of firms make their own decisions
every month. The model is vectorised with NumPy: 20,000 households × 30 years runs in about
25 s on one core, and 100,000+ households is practical. A few agents can also be handed to
an LLM (Claude) and run alongside the algorithmic ones.

There are two versions of the economy. The **classic** model is the one behind the first full run below. The
**extended** model adds energy, foreign trade, productive capital, banks and a central bank, so that shocks
such as a war, an energy crisis, a pandemic or a banking crisis can hit it. A **settings page** in the browser
sets up and compares extended-model scenarios without writing code:

```bash
python scripts/app.py          # then open http://127.0.0.1:8766
```

## What the first full run found

174 runs: 20,000 households, 30 years, 3 seeds each. The full report with charts and tables is in
`results/report/report.html`; the numbers are in `results/*/summary.csv`. These are from a stylised model:
read the directions and rankings, not the exact magnitudes.

![AI ladder](results/report/ladder_overview.png)

1. **AI raises output a lot, and labour's share falls.** With moderate AI, AI ends up doing ~63% of task
   work and the labour share falls from 74% to 48%, while real GDP rises ~3.8×. Under fast AI and AGI the
   labour share bottoms out at ~11-16% before partly recovering.
2. **The transition is where the damage is.** Under a standard welfare state, unemployment peaks at ~20% /
   ~53% / ~70% (moderate / fast / AGI) and stays above 15% for 5 / 14 / 11 years. It recovers through falling
   wages and new occupations, which takes about a decade.
3. **New roles matter but can't outrun fast AI.** A high rate of new occupations cuts peak unemployment from
   60% to 40% (fast AI) and roughly triples consumption gains. Under AGI, new roles are soon automated too,
   because AI passes the hardest work humans can do.
4. **"Super-workers":** AI tools that favour the most able widen the 90/10 wage ratio (3.7 → 4.9 under fast AI).
   Tools that let one person work across many roles compress it to ~2 and lift bottom-decile consumption
   30-70%. Neither moves unemployment much.
5. **Ownership beats redistribution of cash.** A sovereign wealth fund (2%/yr share levy, equal social
   dividend) gives the largest welfare gain under fast AI and AGI and the largest bottom-10% gain in every
   scenario, with the income Gini near 0.33 instead of ~0.50. Next best is a UBI floor funded by capital
   taxes. A UBI from a compute tax works when AI is large; a UBI from income tax weakens as wages shrink.
   A job guarantee prevents mass unemployment (peak 8-18% instead of 20-70%) but raises consumption less.
   Work sharing doesn't help mismatch-driven unemployment. Laissez-faire is worst.
6. **Index guarantees to the cost of essentials.** AI makes digital goods cheap long before food and housing,
   so guarantees indexed to the general price level erode toward bare subsistence.

> **Correction to point 5.** Welfare in this run counts only what households buy themselves, not public
> services. Several policies pay for cash by spending less on services, so their gains are overstated, and
> laissez-faire looks better than it is. A recheck that values services at cost (4,000 households, 25 years,
> 2 seeds) keeps the sovereign fund first under fast AI, but with +12% instead of +23% against the welfare
> state. The UBI floor is next at +11%, and the UBI from a compute tax falls from +16% to +2%. Under AGI the
> UBI from a compute tax and the UBI floor lead (about +40%) and the sovereign fund gains +21%. Under
> moderate AI the gains are small for every policy (at most +3%, for retraining and the sovereign fund).
> Laissez-faire is worst everywhere (-8%, -24%, -19%). The extended model records both measures.


## Quick start

```bash
pip install -r requirements.txt
python -m pytest                                              # 114 tests, ~3 min
python scripts/run_experiments.py --suite quick               # smoke test, ~1 min
python scripts/run_experiments.py --suite all --seeds 3       # full study (~30 min on 4 cores)
open results/report/report.html
python scripts/app.py                                         # settings page for the extended model
python scripts/validate.py                                    # extended model against real-world patterns, ~1 min (--limits: with shortages)
python scripts/backtest.py look                               # the model on past events (first tuning half), ~2 min
python scripts/waves.py look                                  # the model on past automation (tuning half), ~3 min
python scripts/project.py                                     # 330 AI futures to 2046 with shortages, ~8 min on 6 cores
python scripts/which_shortage.py                              # which shortage matters most, ~10 min; needs the line above, and again with --set none and --set sudden
python scripts/run_shock_sweep.py --seeds 3                   # 15 policies x 10 shocks x 3 AI paths, ~30 min
python scripts/check_crisis_tools.py --seeds 12               # closer look at two crises, ~2 min
```

In Python:

```python
from econsim import Economy, make_config

cfg = make_config(ai="fast", innovation="high", policy="sovereign_fund",
                  n_households=20_000, years=30, seed=1)
econ = Economy(cfg).run(progress=True)
df = econ.dataframe()          # one row per month, ~60 indicators

# the extended model: an energy crisis in year 5 on top of fast AI, with an energy price cap
from econsim import Shock
cfg = make_config("fast", policy="energy_cap", model="extended", years=12,
                  shocks=(Shock("energy_crisis", start_year=5, size=1.5),))
df = Economy(cfg).run().dataframe()
```

Override any parameter: `make_config("agi", policy="ubi_compute_tax", task_sigma=0.5)`, or
build `AIScenario` / `InnovationScenario` / `PolicyConfig` objects directly (`econsim/config.py`).

## What is in the model

| Agent | State | Decisions each month |
|---|---|---|
| **Household** (10k-100k+) | 4-D ability (cognitive, social, physical, creative), occupation + experience, cash, equity-fund units, AI-tool adoption | search for work, accept/decline offers (reservation wage), retrain into another occupation (incl. brand-new ones), adopt AI tools, consumption & which firm to buy from, buy/sell equity |
| **Firm** (100s) | sector, cash, inventory, price & markup, TFP, organisational AI readiness | forecast demand, choose **people vs AI for every task** by cost, hire/fire, set markup from stock-outs/gluts, adopt AI over time, pay dividends, exit when insolvent; entrants appear where profits or shortages are high (AI-native entrants adopt faster) |
| **AI provider** | — | sells AI work by the unit at a world-market price falling toward an energy/hardware floor; spends part of revenue on real goods, the rest is profit |
| **Government** | taxes, transfers, public equity stake | collects taxes, pays UI / assistance / UBI / job-guarantee wages / retraining support, spends on public services under a structural-budget rule |
| **Equity fund** | owns every firm and the AI provider | pays dividends to unit holders (households, sovereign fund); units trade in a clearing market |

**Production is task-based** (Acemoglu–Restrepo style). Each sector's output is a CES bundle of
occupational tasks with elasticity σ = 0.7 < 1, so tasks are complements: automating some makes
the rest bottlenecks. Each occupation has a requirement vector over the four skill dimensions and a
complexity. AI can do a task once its capability in the dimensions the task needs exceeds the task's
complexity (with a quality threshold: half-capable AI is not usable). Cognitive capability grows
first, physical (robotics) last. Firms use AI for a task only where it is cheaper than people,
including the human oversight it needs ("AI operations" jobs that shrink as autonomy rises).

**Two kinds of "more capable worker":**
1. *Augmentation*: AI tools raise a human worker's productivity. `augmentation_skill_bias`
   controls whether tools help the most able most (+) or narrow gaps (−). `breadth` controls
   how far they let one person perform outside their speciality and retrain faster.
2. *Automation*: AI systems themselves are scalable, broadly capable workers. Buy more compute
   and you get more of them, in every task they are capable of.

**New work**: new occupations appear (faster as AI progresses) just beyond what AI can currently do
but below a ceiling of human ability (`human_cx_max`). New product sectors appear and win budget share.
Demand for each good saturates, so new products matter for jobs. People reach new roles by retraining
(time, tuition, perceived job chances) or as new labour-market entrants.

**Accounting** is stock-flow consistent: every payment moves money between accounts, so the money
stock is conserved to floating-point precision (tested). Wages are sticky downward and partially indexed.

### Scenario axes (`econsim/config.py`)

| Axis | Presets |
|---|---|
| `AI_PRESETS` | `none`, `slow`, `moderate`, `fast`, `agi` (capability path per dimension, cost decline & floor, augmentation strength, autonomy, adoption speed) |
| `INNOVATION_PRESETS` | `low`, `medium`, `high` (new occupations/sectors per year, AI acceleration of innovation, weights) |
| `POLICY_PRESETS` | `laissez_faire`, `welfare_state` (baseline), `ubi_income_tax`, `ubi_compute_tax`, `ubi_floor`, `sovereign_fund`, `job_guarantee`, `retraining`, `work_sharing` |

Every run starts from the same welfare-state economy; the chosen regime switches on when AI arrives (year 3).

**Continuous levels.** `make_config(ai=2.5, innovation=0.5)` takes numbers as well as preset names:
`ai_level(x)` puts AI usefulness on a 0-4 scale (1 `slow`, 2 `moderate`, 3 `fast`, 4 `agi`, every numeric
parameter interpolated in between; below 1 the capability gain, tool boost and cost decline shrink toward
0 = AI stuck at today's ability), and `job_creation(m)` scales the medium rate of new occupations and new
product sectors by `m` (0 = no new kinds of work).

**More drivers** (defaults leave every earlier result unchanged):

| Parameter | What it does |
|---|---|
| `AIScenario.compute_growth`, `compute_start`, `scarcity_speed` | Limited compute (chips, energy). Capacity starts at `compute_start` x households in AI work units and grows `compute_growth` a year; when firms want more, the AI price rises until demand fits and the scarcity rent goes to the AI provider. `None` = unlimited. |
| `SimConfig.human_preference` | Households tilt discretionary spending away from sectors in proportion to their AI share of work (a taste for human-made goods and services). |
| `SimConfig.retrain_time` | Multiplier on the months needed to retrain into another occupation. |

**More indicators** in every run's monthly records: `p10_wage_real`, `p90_wage_real`, `labor_productivity`,
`poverty_rate` (below 60% of median consumption), `firms_using_ai` (AI does over 10% of a firm's task work),
`mean_unemp_months`, `essentials_cost`, `human_only_emp_share`, `retrain_starts`, `new_occ_created`,
`ai_profit_share`, `compute_scarcity` and `compute_use_vs_cap`.

### Sweeps over levels (`scripts/run_sweep.py`)

```bash
python scripts/run_sweep.py --suite all --seeds 2 --workers 6     # ~250 runs, all agents algorithmic
python scripts/run_sweep.py --suite response --llm-policy claude-haiku-5-5 --llm-only --yes   # Claude policymaker arm
python scripts/export_sweep_dash.py results/sweep <out_dir>        # JSON files for the sweep dashboard
```

* `levels`: AI usefulness 0, 0.5, ..., 4 x new-work creation 0, 0.25, 0.5, 1, 2, 4 (fixed welfare state), plus no AI.
* `sensitivity`: one driver at a time around fast AI and medium new work: compute supply, preference for
  human-made goods, retraining time, firm adoption speed, task substitutability, AI tool boost, AI cost
  decline, work reserved for humans.
* `response`: the policymaker as a fixed welfare state, an adaptive rule (`RulePolicyBackend`, strength 1 or 2:
  more UI and retraining support when unemployment is above 6%, a compute tax rising with AI's share of work
  paid out as UBI, cutbacks above the debt ceiling), or optionally a Claude model, across AI 1-4 x new work 0.25/1/4.

Each suite writes `summary.csv`, `yearly.csv`, `meta.json` and (not committed) `timeseries.csv.gz` to
`results/sweep/<suite>/`. Keep `--workers` near the number of physical cores or below: on Windows many
workers at once spend their time in page faults and the sweep gets slower, not faster.

## The extended model: shocks, energy, trade, banks

`make_config(..., model="extended")` runs the economy in `econsim/extended.py`. The default stays the classic
model, whose results are unchanged to the last digit.

| Part | What it adds |
|---|---|
| **Energy and imports** | Every sector needs both and can hardly use less of them at once. Part of the energy is home-made, the rest is imported. Trade partners spend what they earn on the country's exports, with a delay. |
| **Productive capital** | Output is limited by capacity that wears out and is rebuilt by investment. Investment follows expected sales, profits, interest rates and confidence. |
| **Banks and a central bank** | Firms borrow up to a multiple of revenue, and banks ration credit after losses. The central bank follows a Taylor rule and can lose people's trust. If prices keep falling at a zero rate, it pays for some public services with new money. |
| **Firms** | Prices change every 7 months or so and rise faster than they fall. Firms switch between forecasting rules according to which has worked, keep surplus staff when they have the cash, and compete for workers through pay. |
| **Households** | About 30% spend income as it arrives. The others smooth spending, keep habits and save more when jobs in their field look risky. Jobseekers accept lower pay over time, and some stop looking. |
| **Measures** | `wellbeing_log` (private spending plus public services at cost), `services_real`, `low40_cons_real`, `not_looking`, `crisis_spending_gdp`, `energy_price`, `policy_rate`, `investment_gdp` and more. |

**Shocks** (`econsim/shocks.py`). Each has a start year, a size (1 = the reference size) and a build-up, a
plateau and a fade. Several can overlap, and `random_shocks` draws them at random with a yearly chance per kind.

| Kind | What happens | Where the size comes from |
|---|---|---|
| `energy_crisis` | World energy prices double, then fade over two years | [Kremer et al. 2025](https://www.iris.sssup.it/retrieve/38ad8904-0fe0-4018-84ec-2bc892331d74/Kremer_EnEco_2025.pdf), [Bachmann et al.](https://cepr.org/voxeu/columns/what-if-germany-cut-russian-energy) |
| `supply_chain` | Imported parts are dearer and scarce | assumption; duration from [Knicker et al.](https://arxiv.org/abs/2306.01284) |
| `war_abroad` | Dearer energy, food and inputs, weaker exports, defence spending | [Fed staff note on Ukraine](https://www.federalreserve.gov/econres/notes/feds-notes/the-effect-of-the-war-in-ukraine-on-global-activity-and-inflation-20220527.html) |
| `war_home` | Factories destroyed, people pulled out of work, trade cut | [Federle et al.](https://cepr.org/voxeu/columns/mapping-economic-costs-war) |
| `pandemic` | Fewer hours worked and less face-to-face spending | [Knicker et al.](https://arxiv.org/abs/2306.01284) |
| `financial_crisis` | Bank losses, a credit squeeze, falling share prices | [US 2007-09](https://www.federalreservehistory.org/essays/great-recession-of-200709) |
| `trade_war` | Tariffs and retaliation that last for years | [Yale Budget Lab](https://budgetlab.yale.edu) |
| `chip_embargo` | AI computing becomes scarce and three times as dear | assumption |
| `ai_outage` | AI systems fail for weeks | assumption |
| `crop_failure` | Food gets scarce and dear | assumption |
| `confidence_slump` | Households and firms hold back spending | assumption |

**Crisis tools** switch on by themselves when a shock bites and off as it fades: `cash_all`, `cash_targeted`
(the same budget for the poorest 40%), `energy_cap`, `job_retention`, `credit_backstop`, `strategic_reserve`,
`stimulus`. `wage_subsidy` is permanent. They can be combined with each other and with the long-run policies.

**Lasting shortages** (`econsim/limits.py`, off by default, `limits=LimitsConfig(on=True)`). Energy, raw materials, usable land and
construction can only grow at a set pace, and new supply takes years to arrive. When more is wanted than there is, the price rises until use fits,
and if that is not enough, output is lost. Building orders wait, and new plants take months to finish. Data centres get a limited amount of new power a
year, and AI work that no computer can do is not delivered. The extra rent for land goes to owners. New columns: `energy_scarcity`,
`material_scarcity`, `land_scarcity` (price relative to normal), `building_queue`, `output_lost`, `ai_energy_share`, `ai_refused`, `land_rent_gdp`.

```python
from econsim import LimitsConfig
cfg = make_config("fast", model="extended", years=20, limits=LimitsConfig(on=True, energy_growth=0.03, build_months=24))
```

**Starting economies**: `advanced` (default), `energy_importer`, `energy_exporter`, `unequal`, `fragile`, or any
values for debt, savings, inequality, energy dependence, import dependence, unemployment and so on.

### Settings page (`scripts/app.py`)

`python scripts/app.py` starts a small local server (standard library only, reachable from this computer only)
at http://127.0.0.1:8766. Choose the starting economy, AI path, pace of new work, government, shocks on a
timeline, lasting shortages, and the finer settings for banks, trade and behaviour. Tick *Compare with other versions* to run the
same economy without shocks, without shortages, without AI or under other policies, then read the summary table and charts side by
side. Scenarios can be saved to a file and opened again, or run without the page:

```bash
python scripts/app.py --run my_scenario.json --out my_scenario.csv
```

### How well it matches real economies (`scripts/validate.py`)

The script runs 20 quiet years and each shock with and without, and compares 29 numbers with ranges seen in real
economies: unemployment, inflation, inequality, how often prices change, how much jobs move with GDP, and the
published effects of past shocks. The model is inside 27 of the 29 ranges, both on the seeds it was tuned on
(`results/validation.json`) and on six it was not (`--first-seed 100`, `results/validation_unseen_seeds.json`).
The misses are the same two in both:

* consumption swings about 1.1 times as much as GDP (real economies: 0.4 to 1.0);
* unemployment rises 1.0 to 1.2 points in the second year of a trade war (range: up to 1.0).

Settings and shock sizes were tuned to these ranges, so this shows that the model can fit them. It is not proof that
it forecasts well. Ranges marked "OECD range" and similar are general knowledge, not looked up one by one.

### How well it does on past events (`scripts/round_two.py`)

The checks above use well-known averages that the model was tuned to. This test is harder. It asks what the model says
about 562 real shocks in 111 countries since 1970: wars, banking crises, disasters, harvest failures, oil-price jumps,
export slumps and the pandemic. The rules are in [`history/PROTOCOL.md`](history/PROTOCOL.md), written before each round
was run. In short:

* events are picked by fixed rules from World Bank and other public data, so most are little known;
* the model gets the country's situation the year before and the size of the shock, never a name or a date;
* it was tuned on 156 events and then marked **once**, with frozen settings, on **406 others** it had never been run on;
* 0 means no better than saying "nothing happens", 100 is perfect. Economies also move for other reasons, so even a
  forecaster who got every shock right would reach only about 42.

**Drift.** On the used events the best single predictor turned out to have nothing to do with shocks: booming economies slow
down and slumping ones recover. This was measured in 2,187 event-free country-years and added to every row below, simple
rules included, so the model only gets credit for what it adds on top.

Marks for GDP on the 406 unused events (90% range if other events had been drawn; "strict" leaves out every worldwide shock
that also hit an event used for tuning):

| | Mark | Range | Strict | Unemployment |
|---|---|---|---|---|
| Model after round two | **25** | 18 to 32 | 20 | 10 |
| Model after round one | 25 | 18 to 31 | 18 | 3 |
| Simple rule: usual effect of that kind of event | 22 | 17 to 26 | 16 | 13 |
| Simple rule: size of the shock times exposure | 20 | 14 to 26 | 14 | 14 |
| Drift alone, no shock | 3 | -1 to 7 | 4 | 2 |

| Unused events | Events | Model | Best possible, about | Usual effect | Drift alone |
|---|---|---|---|---|---|
| Pandemic | 59 | 50 | 47 | 44 | -6 |
| War | 13 | 33 | 70 | 8 | -14 |
| Banking crisis | 41 | 31 | 53 | 41 | 12 |
| Export slump | 31 | 18 | 46 | 18 | 12 |
| Harvest failure | 23 | 17 | 37 | 17 | 17 |
| Energy price jump | 200 | 9 | 7 | 4 | 10 |
| Disaster | 39 | -12 | | -12 | -15 |

What this means:

* **The shock part of the model works.** It adds 15 to 29 points to drift alone. That is the clearest result of the test.
* **It is not clearly better than "the usual effect of that kind of event"** (lead: -4 to 11 points). It knows roughly how
  bad a banking crisis or a pandemic is. It adds little about which country will be hit harder: it puts 70% of pairs in
  the right order, but drift alone already manages 68%.
* **The new settings did not raise the GDP mark.** They made unemployment better (3 to 10), though the simple rules still do
  better there. Wars score 33 instead of 21, but with 13 wars the range is -12 to 60.
* **Do not compare 25 with the 11 of round one.** The unchanged round-one model scores 19 on these events without drift, so
  most of the rise comes from the events, some from the drift and none from the new settings.
* **Harvest failures, disasters and energy jumps:** the model adds nothing to drift.
* **A single projection is rough.** In four of five events GDP after two years ended between 8 points below and 7 points
  above the model's answer.

The settings live in `history/tuned.json` (round one) and `history/tuned2.json` (round two) and are used by the history
tests only. They are not the defaults, and the policy results below were made without them.

**Does knowing history help? Yes, a lot.** `scripts/memory_probe.py` puts the events held back in round one to a small
language model (Claude Haiku 5.5). Told the country and year it gets 30; with names and dates removed, 4. When a named shock
is cut to a third of its true size it keeps 71% of its answer (59% when disguised, 33% would be in proportion). So a high
score on famous events proves little, and language-model agents should be tested on disguised ones.

### How well it does on past automation (`scripts/waves.py`)

AI has no past to test against. The closest thing is machines replacing work before: 55 ten-year stretches in 38 countries
(1991-2019) in which output per worker on farms or in factories raced ahead of services. The model is told the sector and the
size of the jump, hands that share of the sector's work to machines **through the same code that AI uses**, and has to work
out what happens to jobs. What really happened is measured against similar countries where the sector did not race ahead.
27 waves were used for tuning, 28 were marked once.

| Held-back waves | Sector's jobs | Range | Farms | Factories | Unemployment |
|---|---|---|---|---|---|
| Model | **20** | -2 to 36 | 30 | 10 | -1 |
| Model before tuning | 19 | -16 to 44 | 34 | 3 | 3 |
| Simple rule: usual effect | 17 | -6 to 34 | 37 | -6 | -3 |
| Simple rule: size of the jump | 13 | -7 to 29 | 32 | -7 | -2 |
| Every hour saved is a job lost | -39 | -99 to 4 | 12 | -92 | -133 |

* **The averages fit.** Farms lost 19% of their share of jobs, in reality and in the model. Factories lost 8%, in the model 10%.
* **Unemployment did not rise on average**, in reality or in the model: people moved to other work. Research on past
  automation mostly says the same: [Autor and Salomons](https://www.nber.org/papers/w24871) for 18 rich countries,
  [Graetz and Michaels](https://eprints.lse.ac.uk/87218/) for robots in 17 countries,
  [Dauth and others](https://econpapers.repec.org/RePEc:oup:jeurec:v:19:y:2021:i:6:p:3104-3153.) for Germany.
  [Acemoglu and Restrepo](https://dspace.mit.edu/handle/1721.1/130324) do find job losses in US regions with many robots.
* **It cannot say which country will do well.** Neither can the simple rules, and with 28 waves the lead may be luck.
* **This is no proof for AI.** Farm and factory machines replaced hands over decades. AI may replace thinking, in every sector at
  once and much faster.

The two tuned settings (`history/tuned_waves.json`: cheaper machines, foreign buyers who respond to lower prices) are used by this
test only.

### What might AI do by 2036 and 2046? (`scripts/project.py`)

330 futures, each with its own draw of 24 inputs: how capable AI gets and how soon, how far robots lag, price, adoption, computing
capacity, work reserved for people, how fast new work appears and people retrain, and how fast energy, raw materials, usable land,
construction and power for data centres can grow. Only futures that fit what AI does at work today count. 120 more runs without AI show the
difference it makes. The rules and my expectations were written down before each run (`projections/PLAN.md`, `projections/SHORTAGES.md`).

Every result is shown twice: as the model says it, and **with past errors**. In the history tests real effects were about half the size the model
gave, so its AI effects are scaled down by a draw around that, and the ordinary ups and downs of 21 rich countries are added.
"All" weights the groups by the average odds of 69 economists (slow 39%, moderate 47%, rapid 14%).

| By 2036, middle case (four in five cases) | GDP per person, growth a year | The same with past errors | Unemployment | The same with past errors |
|---|---|---|---|---|
| Without AI | 0.9% | | 6.8% | |
| Slow: AI could do under 10% of today's work in 2030 | 3.2% (1.6 to 5.2) | 2.0% (-0.1 to 5.0) | 8.8% (6.6 to 15) | 7.2% (2.7 to 14) |
| Moderate: 10 to 50% | 4.3% (2.5 to 6.5) | 2.5% (0.1 to 6.1) | 17.2% (8.8 to 33) | 9.7% (4.0 to 21) |
| Rapid: over 50% | 6.2% (3.6 to 7.9) | 3.3% (0.4 to 7.6) | 26.5% (13 to 41) | 11.5% (4.3 to 25) |
| **All** | 4.0% (2.2 to 6.5) | **2.4% (0.0 to 6.0)** | 13.2% (7.3 to 32) | **8.8% (3.4 to 19)** |

By 2046, with past errors, growth is 3.1% a year (0.6 to 7.0) and unemployment 8.5% (3.6 to 19).

**What shortages change** (all futures, against the same futures without shortages):

| | 2036 without | 2036 with | 2046 without | 2046 with |
|---|---|---|---|---|
| Growth a year, with past errors | 3.3% | 2.4% | 4.4% | 3.1% |
| Unemployment, with past errors | 7.7% | 8.8% | 6.4% | 8.5% |
| Everyone out of work, model as it is | 17% | 20% | 13% | 22% |
| Futures where the poorest 40% can buy less than without AI | 27% | 44% | 4% | 51% |
| Wages' share of income, model as it is | 51% | 53% | 43% | 33% |

* **Joblessness no longer falls back.** Without shortages it peaked while AI spread and then mostly recovered. With them 28% (rapid) and 25% (moderate) are still out of
  work in 2046, against 11% without AI. Shortages slow growth much more than they slow AI: it still does 65% of all work by 2046 (79% without shortages), while
  GDP is half as high, so there is less new production to hire people for.
* **Owners gain, the poorest lose.** By 2046, with moderate or rapid AI, energy costs 1.5 to 2.5 times its normal price, land 3 to 4 times and raw materials 3 to 5 times. That money goes to those who own them.
  In half of all futures the poorest 40% can buy less in 2046 than they could without AI.
* **Building is the tightest limit** in 2036: on its own it takes 9% (slow AI) to 38% (rapid) off GDP. By 2046 building, power
  and land cost about the same, too close to rank, and raw materials least (`scripts/which_shortage.py`, 36 futures a group, standard errors of up to 15 points in 2046).
* **Sudden shortages on top** (energy crises, broken supply chains, wars abroad, crop failures, chip embargoes at their usual rate) take another 1.2% off GDP by 2036 and 2.6% by
  2046. Unemployment hardly changes.
* **What makes the difference:** for growth, how capable AI gets and how soon, and by 2046 how fast construction can grow. For jobs, how capable AI gets, how
  fast firms adopt it (faster is worse) and, by 2046, how much work stays reserved for people and how much new work appears.
* **Closer to the experts than before.** With past errors, growth per person is 1.6% a year to 2030, 2.4% to 2036 and 3.1% to 2046. The economists' middle forecast is 2.5% for the
  whole economy in 2030 and in 2050, and 3.5% in 2050 if AI is rapid
  ([Forecasting Research Institute](https://forecastingresearch.org/research/economic-effects-of-ai)).
* **Of my eleven expectations for this run, six were right,** two partly and three wrong or half wrong. Of the twelve for the first run, four were right.

What this cannot tell: the ranges of the inputs are judgements. Lasting shortages, pay, the poorest 40%, wages' share of income and "out of work" have no history test.
Scaling AI's effects by the model's errors on wars and banking crises is an assumption, and the bands were
widened until they held 80% of those same past events (`python scripts/project.py --check`). Those errors were measured without shortages, so scaling down again
may count some of the exaggeration twice. No policy reacts in these futures.

**A flaw in the first projections.** For some years firms could buy up to twice as much AI work as the world's computers could do, because its price reacted slowly. With shortages switched on, AI
work that nobody can compute is not delivered. That limit alone moves GDP by 3% or less. The first results are kept in `results/projections/no_shortages/`. I also fixed the chip embargo: with limited computing it did not reach the price
of AI. Without that limit, as in the shock sweep, nothing changes.

### Which interventions help against which shocks (`scripts/run_shock_sweep.py`)

15 policies × 10 shocks × 3 AI paths, 6,000 households, 3 seeds, 12 years: 1,701 runs with the part on new work
below. AI and the policy arrive in year 3 and the shock in year 6. Effects are averages over the three years after the
shock starts. "Clear" means more than twice the standard error; in a table this large a few clear cells are luck.

**What the shocks do** (standard welfare state, GDP against the same economy without the shock):

| Shock | No AI | Moderate AI | Fast AI |
|---|---|---|---|
| War on home soil | −21.7% | −22.2% | −26.1% |
| Pandemic | −4.5% | −4.6% | −5.6% |
| Banking crisis | −1.5% | −1.6% (unclear) | −5.1% |
| Supply chain break | −2.3% | −1.4% | −2.0% |
| War abroad | −1.0% | −1.5% | −2.2% |
| Energy crisis | −1.3% | −1.1% | −1.6% |
| Chip embargo | −0.1% (unclear) | +0.4% (unclear) | −2.1% |

Crop failure, trade war and an AI outage cost about 1% or less.

**What helps** (wellbeing, counting public services, against the welfare state in the same shock):

* **Crisis cash for the poorest 40%** is the most reliable crisis tool: clearly better in 25 of 30 combinations, by
  3.0% on average. It raises that group's spending by 5 to 12% in every shock but the AI outage. Part of this is
  simply borrowed money reaching poorer people: it also helps in shocks that do almost no damage.
* **An energy price cap** helps in an energy crisis (+1.3 to +1.4% with 12 seeds) and adds no debt. It does little
  elsewhere.
* **Job retention** in a banking crisis cuts unemployment by 1.7 points without AI and 4.3 with fast AI, and adds 3 to
  5 points of debt. Without AI it lowers GDP by 1.7%, because people stay in jobs that no longer sell much.
* **Laissez-faire** is worse in all 30 combinations (−11 to −23%), most of all in a war at home or a pandemic.
* **The basic-income floor** raises spending of the poorest 40% by 28 to 35% but pays for it by cutting public services
  by about 55%. Wellbeing rises by 0 to 6%, so the verdict depends on what those services are worth.
* **The job guarantee** lowers unemployment by 3 to 7 points in normal times but adds little wellbeing and 6 to 9 points
  of debt.
* **Credit guarantees** and **strategic reserves** show no clear wellbeing gain in the crises they are made for, even
  with 12 seeds. Firms here pay for most investment from their own margins, so a credit squeeze matters less than it
  does in reality. Do not read this as evidence against credit guarantees.

`scripts/check_crisis_tools.py` repeats the energy and banking crises with 12 seeds
(`results/shocks/closer_look.csv`).

**Pace of new kinds of work.** At 2.5 times the usual pace, unemployment is higher and the poorest 40% spend 6 to 9%
less over these years, because new occupations need skills few people have yet. The classic model shows the same thing.
Retraining support earns its cost only there: with moderate AI it raises that group's spending by about 6%, and by
nothing at slower paces. New products count at their starting price, so any value people get from more variety is
missing. That biases this result against fast job creation.

## LLM agents alongside algorithmic agents

`econsim/llm_agents.py` lets an LLM take over decisions for a few agents while everyone else stays algorithmic:

- `LLMFirmController`: markup, AI-adoption target, production stance and payout for *n* firms.
- `LLMHouseholdController`: spending, retraining (chosen from offered occupations with pay, job
  chance, training time, cost and how automatable each is) and AI-tool adoption for a wealth-stratified panel.
- `LLMPolicyController`: a yearly finance minister adjusting tax/UBI/UI/retraining levers within bounds toward a stated objective.

Backends: `MockBackend` (offline heuristic, free, for tests and as a scripted control group),
`AnthropicBackend` (Claude via the official SDK: JSON-schema structured output, concurrent
requests, a call budget, token/cost tracking, fallback to the algorithmic decision on errors or
refusals), `ClaudeCodeBackend` (the same prompts and schemas through the Claude Code CLI,
`claude -p`, on a Claude subscription login instead of API credits; `--backend claude-code`),
`SubagentBackend` (hands each decision over through files so that subagents of a Claude Code
session can play the agents; `--backend subagent`, below), and `CallableBackend` to plug in any
other provider.

```bash
python scripts/run_llm_agents.py --backend mock --policymaker            # offline, free
ant auth login   # or set ANTHROPIC_API_KEY
python scripts/run_llm_agents.py --backend claude --firms 4 --households 12 --years 10 --policymaker        # prints estimate
python scripts/run_llm_agents.py --backend claude --firms 4 --households 12 --years 10 --policymaker --yes  # runs it
```

Run Claude-backed agents on your own machine: Claude API keys can't be stored as network secrets in
cloud sessions. A Claude run first prints the expected number of calls and a rough cost and sends nothing
until you add `--yes`. As a guide, on Opus 5.5 at low effort: 4 firms + 12 households + policymaker over 10
years ≈ 640 calls ≈ $7; 6 firms + 24 households + policymaker over 20 years ≈ 2,400 calls ≈ $27.
`--max-calls` caps spend; decisions beyond the cap fall back to the algorithmic rule. `--model` switches
models (e.g. `claude-sonnet-5-5` at about half the price, or `claude-haiku-5-5` at about 1/40th: through
`claude -p` at low effort a policymaker decision measured ~1,900 input and ~1,000 output tokens, about $0.0009). The script
writes every decision with the model's stated rationale, and compares LLM-run firms with algorithmic
firms in the same sectors.

### Agents played by Claude Code subagents (`--backend subagent`)

The simulation pauses at every decision round. Firms and households of the same month decide in one
round, the policymaker in its own. Each agent's situation (with its own last three decisions as
memory) goes to `<out>/queue/rNNN/<slot>.req.json`, and `scripts/subagent_io.py` is how whoever
plays the agent reads it and answers:

```bash
python scripts/subagent_io.py get 12 firm2 --run results/subagent_run   # role, situation, memory, answer format
python scripts/subagent_io.py put 12 firm2 --run results/subagent_run < answer.json   # checked; REJECTED says what to fix
python scripts/subagent_io.py skip 12 firm2 --run results/subagent_run  # let the algorithmic rule decide
```

A Claude Code session plays the agents with a workflow: one subagent (Haiku 5.5 at low effort) per
agent and round, all of a round's agents at once. A missing or invalid answer falls back to the
algorithmic rule after `--round-timeout` seconds, or at once on `skip` or a `queue/STOP` file.

```bash
python scripts/run_llm_agents.py --backend subagent --schedule-only --firms 4 --households 12 --policymaker --years 10 --out results/subagent_run
python scripts/run_llm_agents.py --backend subagent --fresh --twin --firms 4 --households 12 --policymaker --years 10 --out results/subagent_run
```

`--schedule-only` writes `schedule.json`, the rounds and agent slots the session needs. `--twin` also
runs the same economy with no LLM agents for comparison. The sweep's scenario options work here too:
`--ai 3`, `--innovation 1`, `--compute-growth 0.35`, `--human-preference 0.25`, `--retrain-time 1.5`.
The first run (fast AI, compute supply +35% a year, a 25% shift away from AI-made goods, seed 0) took
647 decisions in 47 rounds, about 15 seconds a round.

**Watching a run live.** `monitor/index.html` shows the simulation clock, the main indicators against
the all-algorithmic twin, and a card per agent that changes as it reads its situation, decides and
gives its reason; press a card for the agent's history. Serve the repository and open
`http://localhost:8765/monitor/?run=results/subagent_run`:

```bash
python -m http.server 8765 --bind 127.0.0.1
```

## Layout

```
econsim/config.py        scenario + policy dataclasses and presets
econsim/catalog.py       initial occupations (requirements, complexity) and sectors (task weights)
econsim/model.py         the classic Economy: agents, markets, government, accounting, metrics
econsim/extended.py      the extended Economy: energy, trade, capital, banks, central bank, richer behaviour
econsim/shocks.py        the eleven kinds of shock and how they combine
econsim/limits.py        lasting shortages: energy, raw materials, land, building, power for AI
econsim/scenario.py      scenario files: every adjustable setting with its range, checked before use
econsim/history.py       past events: scenarios without names, drift, marks, simple rules to beat
econsim/waves.py         past automation of farms and factories, played through the code that AI uses
econsim/futures.py       AI futures: the ranges, the filter, past errors and bands
econsim/experiments.py   parallel scenario grids, summaries
econsim/report.py        charts + self-contained HTML report
econsim/llm_agents.py    LLM controllers and backends
scripts/                 run_experiments.py, run_sweep.py, run_shock_sweep.py, check_crisis_tools.py,
                         export_shock_dash.py, export_history_dash.py, validate.py, backtest.py,
                         round_two.py, waves.py, memory_probe.py, project.py, projection_pace.py, which_shortage.py,
                         export_projections.py, app.py,
                         run_llm_agents.py, subagent_io.py
history/                 the past events, the rules for choosing them and the tuned settings
projections/             the rules and expectations for the AI projections, and what came out: PLAN.md without shortages,
                         SHORTAGES.md with them
app/index.html           the settings page served by scripts/app.py
monitor/index.html       live view of a subagent run
tests/                   accounting, determinism, stability, mechanisms, shocks, settings page, LLM plumbing
results/                 summaries, charts and report from the last full run; results/shocks for the shock sweep,
                         results/history for the marks on past events, results/projections for the AI futures
```

## Caveats

This is a stylised model for comparing mechanisms and regimes, not a forecast. Magnitudes depend on
uncertain parameters: how far AI capability goes, its cost floor, demand satiation, task
complementarity, wage rigidity and the human-ability ceiling. The ranking of regimes is more informative
than any single number. Top wealth shares drift up slowly even without AI (savers accumulate equity), so
compare wealth outcomes against the same-seed no-AI run.

*Classic model*: no physical capital, energy, trade, interest rates or credit. Monetary policy is off by default
(a constant money stock, so strong AI is deflationary); an inflation-targeting rule is available
(`monetary_rule`).

*Extended model*: those are in, but it still has no household debt or mortgages, housing market, exchange rate,
regions or politics. Land and other lasting limits are in only when switched on. Public services are valued at cost and shared equally. People do not work less because of
a basic income, so its costs are understated. Shock sizes were set to match published estimates, so agreement
with them shows a fit, not a forecast, and several shocks have no estimate to match (see the table above). On past
events it had not seen, the model scored about as well as the simple rules.
