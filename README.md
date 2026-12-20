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


## Quick start

```bash
pip install -r requirements.txt
python -m pytest                                              # 15 tests, ~25 s
python scripts/run_experiments.py --suite quick               # smoke test, ~1 min
python scripts/run_experiments.py --suite all --seeds 3       # full study (~30 min on 4 cores)
open results/report/report.html
```

In Python:

```python
from econsim import Economy, make_config

cfg = make_config(ai="fast", innovation="high", policy="sovereign_fund",
                  n_households=20_000, years=30, seed=1)
econ = Economy(cfg).run(progress=True)
df = econ.dataframe()          # one row per month, ~60 indicators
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
`claude -p`, on a Claude subscription login instead of API credits; `--backend claude-code`), and
`CallableBackend` to plug in any other provider.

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
models (e.g. `claude-sonnet-5-5` at about half the price). The script
writes every decision with the model's stated rationale, and compares LLM-run firms with algorithmic
firms in the same sectors.

## Layout

```
econsim/config.py        scenario + policy dataclasses and presets
econsim/catalog.py       initial occupations (requirements, complexity) and sectors (task weights)
econsim/model.py         the Economy: agents, markets, government, accounting, metrics
econsim/experiments.py   parallel scenario grids, summaries
econsim/report.py        charts + self-contained HTML report
econsim/llm_agents.py    LLM controllers and backends
scripts/                 run_experiments.py, run_llm_agents.py
tests/                   accounting, determinism, stability, mechanisms, LLM plumbing
results/                 summaries, charts and report from the last full run
```

## Caveats

This is a stylised model for comparing mechanisms and regimes, not a forecast. Magnitudes depend on
uncertain parameters: how far AI capability goes, its cost floor, demand satiation, task
complementarity, wage rigidity and the human-ability ceiling. The ranking of regimes is more informative
than any single number. Not modelled: physical capital, land or energy as scarce factors, trade, interest
rates and credit, and politics. Monetary policy is off by default (a constant money stock, so strong AI is
deflationary); an inflation-targeting rule is available (`monetary_rule`). Top wealth shares drift up
slowly even without AI (savers accumulate equity), so compare wealth outcomes against the same-seed
no-AI run.
