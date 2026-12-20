# Pilot: Claude-driven agents in Econ_sim

First real run of the LLM agents: 4 firms, 12 households and the fiscal policymaker driven by
Claude (claude-opus-5-5, effort `low`) among 10,000 households and about 80 firms, for 10 years
(`fast` AI, `medium` innovation, `welfare_state` policy, seed 0). Run on 2026-12-19, branch
`claude/practical-euler-no6xh2` (base commit 4fb79ca plus the `claude-code` backend added for this run).

```
python scripts/run_llm_agents.py --backend claude-code --firms 4 --households 12 --years 10 --policymaker --yes --out results/llm_run
python scripts/run_llm_agents.py --backend mock        --firms 4 --households 12 --years 10 --policymaker --out results/llm_mock
python scripts/run_llm_agents.py --backend mock        --firms 0 --households 0  --years 10 --out results/llm_none
python scripts/analyse_llm_run.py --run results/llm_run --control results/llm_mock   # -> analysis_tables.md
```

Three runs are compared:

- **claude**: this run.
- **mock**: the same agents driven by `MockBackend`, a heuristic stand-in.
- **none**: no LLM agents, so every firm and household follows the model's algorithmic rules
  and policy stays at the `welfare_state` defaults.

The full tables are in `analysis_tables.md`. The "same firms under the rule" column below comes
from a replay of the `none` run, which reproduces `llm_none/timeseries.csv` exactly.

## Summary

- **Clean run.** 647 calls (160 firm, 480 household, 7 policymaker), 0 fallbacks, 0 errors, all on
  claude-opus-5-5, in about 10 minutes. No API credits were used: the calls went through the
  Claude Code CLI on a Claude Pro subscription. By the CLI's own pricing the run would have cost
  $11.98 on the API.
- **Firms played safe and under-automated.** Claude priced at the sector average, kept payouts
  near 0.1 instead of the default 0.5, and ended with about 3.6 months of cash where the rule-run
  firms held 1.8. It also set AI readiness targets of only 0.45–0.6. Run by the algorithmic rule,
  the same four firms end with a 0.240 AI share and a 0.220 margin; under Claude they end with 0.134
  and 0.100. The Health & care firm shows the gap most: AI share 0.027 against 0.43, and a margin
  of −0.096 against 0.219. All four firms survived in every run.
- **Households were frugal and retrained selectively.** They spent 3–14% below habit, the most
  cautious personas least of all. They started 10 retrainings, every one into a better-paid job
  that AI could not yet do. Who retrained followed the persona: ambitious and tech-enthusiast
  households did, while the near-retirement, family-supporting and stability-loving ones never did.
  Wealth made no difference. AI-tool adoption followed the gain-versus-fee comparison in 147 of
  151 choices. The mock, by contrast, started 36 retrainings, 11 of them into lower-paid jobs, and
  herded 11 of the 12 panel households into "AI operations" in a single quarter.
- **The policymaker built a welfare state ahead of the shock.** From its first decision (year 3.9)
  it introduced a UBI and a compute tax, and raised them every year. By year 10 the UBI was 0.26 of
  the original average wage, the compute tax 0.22 with 45% of it paid out as extra UBI, the
  unemployment benefit 0.65 of the last wage and the retraining subsidy 0.28, while income tax was
  cut from 0.22 to 0.15. None of its 49 lever requests broke a bound or a step limit. The mock did
  nothing until unemployment passed 10%.
- **Macro outcomes follow the policymaker.**
  - **Gains** against the no-LLM run: lower inequality (Gini 0.338 vs 0.372 in the final year),
    higher consumption (median +12%, bottom decile +20% in the final year) and less deprivation
    (0.41% vs 0.55%).
  - **Costs:** public debt rose by 9.5 points of GDP, to +0.8%.
  - **Unemployment:** lower on average over years 3–10, but higher in the final year (12.5% vs
    10.4%). That fits the model's rule that job-seekers turn down offers below their benefit
    plus 0.3 × UBI.
  - **The mock's 16 agents barely moved the macro numbers**, so these gaps come from the policy.

## Calls, fallbacks and cost

| | claude | mock |
|---|---|---|
| decisions requested | 647 | 647 |
| fallbacks / errors | 0 / 0 | 0 / 0 |
| model | claude-opus-5-5 (every call) | n/a |
| wall time | ~10 min (22:11–22:21) | ~4 s |

- **Token use:** 895,705 input tokens (894,411 of them written to the CLI's prompt cache),
  509,931 cache reads and 236,046 output tokens, or about 365 output tokens per decision.
- **What it cost:** nothing on the API. The calls ran on the Claude Pro plan and stayed inside its
  usage limit.
- **API-equivalent cost:** the CLI reports $11.98. That figure counts the CLI's 1-hour cache writes
  at twice the input price. The same tokens at plain API rates without caching come to about $8.30,
  close to the $7.12 that `run_llm_agents.py` estimated.
- **The earlier API smoke test** (`results/llm_smoke`) failed on an empty credit balance and cost
  nothing. A CLI smoke test (`results/llm_smoke_cc`: 8 calls, 0 fallbacks) ran before this pilot.

## Firms

The four Claude firms were the same in all runs (firms 2, 19, 33 and 49, one each in Food &
agriculture, Housing & utilities, Manufactured goods and Health & care), chosen by the
controller's seeded draw.

End of run, mean over the four firms:

| | claude | same firms under the rule (none) | mock |
|---|---|---|---|
| profit margin | 0.100 | 0.220 | 0.054 |
| markup | 0.345 | 0.356 | 0.300 |
| AI share of work | 0.134 | 0.240 | 0.088 |
| cash (months of costs) | 3.64 | 1.81 | 1.76 |
| payout ratio set | 0.12 mean (0.0–0.3) | 0.5 (default) | 0.5 |
| survived | 4 / 4 | 4 / 4 | 4 / 4 |
| sector peers in the same run: margin / AI share / cash | 0.199 / 0.215 / 1.78 | 0.206 / 0.251 / 1.79 | 0.233 / 0.322 / 1.83 |

Per firm at the end (claude vs the same firm under the rule):

| firm | sector | margin | AI share of work | AI readiness | cash months |
|---|---|---|---|---|---|
| 2 | Food & agriculture | 0.169 vs 0.198 | 0.047 vs 0.088 | 0.60 vs 0.62 | 3.96 vs 1.75 |
| 19 | Housing & utilities | 0.168 vs 0.233 | 0.173 vs 0.340 | 0.59 vs 0.92 | 4.02 vs 1.83 |
| 33 | Manufactured goods | 0.207 vs 0.231 | 0.141 vs 0.103 | 0.66 vs 0.47 | 3.15 vs 1.84 |
| 49 | Health & care | −0.096 vs 0.219 | 0.027 vs 0.430 | 0.56 vs 0.96 | 2.82 vs 1.80 |

- **Markup.** Claude's markups averaged 0.361 before AI and 0.370 after, just under the
  economy-wide 0.373 and 0.378, with price close to the sector's (0.995–1.001). It nudged prices
  up when it sold out and down when demand fell or its price sat above the sector. None of the 160
  markup requests fell outside [0.02, 1]. Its firms held more of their sectors than the mock's
  did: a market share of 0.100 vs 0.069 before AI and 0.068 vs 0.042 after.
- **AI adoption.**
  - **Claude was early but shallow.** It started building readiness before AI was cheaper for any
    of its main tasks. Its targets averaged 0.45 with no cheaper task among its six heaviest, 0.56
    with one and 0.75 with two.
  - **The rule went deeper where AI paid off.** It pushes readiness toward 1 as savings accrue, and
    reached 0.92–0.96 in Housing and Health. Claude went further only in Manufactured goods.
  - **The mock never raised its target**, because its heuristic needs two of the top six tasks to be
    cheaper.
- **Margin and the Health & care firm.**
  - **The decline.** Firm 49 kept its AI share under 0.1 while costs and prices fell. Its margin
    slid from 0.23 at month 87 to −0.10 at month 117.
  - **Claude's stated reason.** It repeatedly said AI was "only cheaper for admin work". The firm
    is shown only its six heaviest tasks, so AI savings on smaller tasks never appear in its
    observation.
  - **The last quarter.** After the loss, Claude cut production, set the payout to 0 and raised the
    AI target to 0.75.
- **Survival.** No firm closed in any run. Claude's thick cash buffers make closure unlikely. The
  mock's Housing firm ended near failure, with a −0.42 margin and −0.01 months of cash.

## Households

Panel: 12 households, two of each persona, drawn from 12 wealth strata. Each made 40 quarterly
decisions.

Claude, by persona:

| persona | spending vs habit | retrain requests / started | AI-tool adoption requested | time unemployed / training |
|---|---|---|---|---|
| ambitious, takes risks | 0.946 | 7 / 4 | 5.0% | 3.7% / 7.5% |
| tech enthusiast | 0.951 | 5 / 4 | 8.7% | 3.7% / 8.7% |
| cautious saver | 0.864 | 4 / 2 | 5.0% | 11.3% / 3.7% |
| near retirement | 0.934 | 0 / 0 | 5.0% | 6.2% / 2.5% |
| supports a family | 0.938 | 0 / 0 | 5.0% | 2.5% / 0.0% |
| values stability | 0.970 | 0 / 0 | 5.0% | 0.0% / 0.0% |

- **Spending.** Every persona spent below habit. Spending fell with insecurity: employed 0.946,
  in training 0.825, unemployed 0.791. The poorer and richer halves were close (0.944 vs 0.924).
  The mock spent at about habit (0.96–1.02).
- **Retraining.**
  - **Claude's 10 retrainings** all moved into jobs paying 1.15–1.93× the current one, none of
    which AI could yet do. One was started while unemployed. They split 5 and 5 between the poorer
    and richer halves.
  - **What the rationales say:** the safe personas named months without wages and thin savings as
    the reason to stay put.
  - **The mock's 36 retrainings** were spread across all personas, including 8 by near-retirement
    households. 11 of them went into lower-paid jobs, and 11 of the 12 panel households started
    training for "AI operations" in the same quarter (month 78).
  - **Time in training:** 3.8% of Claude's decisions were made while in training, against 15% of the
    mock's.
- **Requests that weren't applied.** Six retraining requests came from households already in
  training. Four of them named a different occupation from the one being trained for. The
  observation shows the status "training" but not the target, so this is a gap in the prompt, not
  necessarily an error by the model.
- **AI tools.**
  - **Matches:** among households not yet using AI tools, Claude adopted in 24 of the 27 cases where
    the monthly gain exceeded the fee. It declined in 123 of the 124 cases where it didn't.
  - **Exceptions:** the three declines were at break-even (for example a gain of 0.043 against a fee
    of 0.042). There was one adoption where the gain was below the fee.
  - **By persona:** tech enthusiasts asked most often.

## Policymaker

The policymaker decides once a year from year 3.9, so it made 7 decisions. Levers after bounds and
step limits (none of the 49 requests was clipped):

| year | income tax | corp. tax | compute tax | UBI | compute tax → UBI | UI replacement | retrain subsidy | unemployment seen | debt/GDP seen |
|---|---|---|---|---|---|---|---|---|---|
| start | 0.22 | 0.21 | 0.00 | 0.00 | 0.00 | 0.50 | 0.00 | | |
| 3.9 | 0.22 | 0.21 | 0.05 | 0.05 | 0.05 | 0.55 | 0.05 | 7.8% | −9.1% |
| 4.9 | 0.22 | 0.21 | 0.08 | 0.07 | 0.20 | 0.55 | 0.08 | 3.9% | −8.2% |
| 5.9 | 0.22 | 0.21 | 0.10 | 0.10 | 0.25 | 0.55 | 0.12 | 3.4% | −6.7% |
| 6.9 | 0.22 | 0.21 | 0.12 | 0.13 | 0.30 | 0.55 | 0.15 | 5.1% | −4.7% |
| 7.9 | 0.20 | 0.21 | 0.14 | 0.16 | 0.35 | 0.55 | 0.18 | 6.5% | −2.8% |
| 8.9 | 0.18 | 0.23 | 0.18 | 0.21 | 0.40 | 0.60 | 0.23 | 11.7% | −0.8% |
| 9.9 | 0.15 | 0.23 | 0.22 | 0.26 | 0.45 | 0.65 | 0.28 | 12.5% | +0.8% |

**Stated reasons** (full text in `analysis_tables.md`):

- **Years 3.9–6.9.** It cited the government's net assets and mild deflation as room to act. It
  chose to set up a compute tax "before AI adoption takes off" and a modest UBI to protect the
  bottom decile, and to start retraining support "to prepare for job loss". It left income and
  corporate tax alone to avoid slowing growth.
- **Years 7.9–9.9.** It read rising unemployment and accelerating deflation as weak demand. It
  responded with more UBI, unemployment benefit and retraining, an income-tax cut, and a higher
  compute tax "to tax the source of AI job losses". Each time it noted that debt stayed far below
  the 100% ceiling.

**The mock** changed nothing until unemployment passed 10% (year 8.9). Then it set UBI to 0.03 and
0.06 and the compute tax to 0.05 and 0.10.

**One point against Claude's reading of deflation.** In this run deflation is driven by supply.
Inflation in the final year was almost identical across the three runs (−20.7% claude, −20.2%
mock, −20.4% none) and tracks AI's share of task work (1.6% in year 7, 37% in year 10). The extra
spending did not change the price path. The policymaker's observation can't tell the two causes
apart.

## Macro outcomes

Means over years 3–10, and over the final year:

| | claude 3–10 | mock 3–10 | none 3–10 | claude final | mock final | none final |
|---|---|---|---|---|---|---|
| unemployment | 7.27% | 7.95% | 7.67% | 12.48% | 10.46% | 10.40% |
| labour share | 0.710 | 0.702 | 0.707 | 0.642 | 0.645 | 0.653 |
| income Gini | 0.295 | 0.321 | 0.318 | 0.338 | 0.373 | 0.372 |
| deprivation | 0.43% | 0.52% | 0.52% | 0.41% | 0.57% | 0.55% |
| median real consumption | 1.383 | 1.307 | 1.316 | 2.167 | 1.941 | 1.937 |
| p10 real consumption | 0.832 | 0.739 | 0.755 | 1.158 | 0.955 | 0.962 |
| public debt / GDP | −4.5% | −9.0% | −9.1% | +0.8% | −8.4% | −8.7% |
| real UBI | 0.115 | 0.005 | 0 | 0.280 | 0.037 | 0 |
| AI share of task work | 0.074 | 0.083 | 0.085 | 0.370 | 0.381 | 0.389 |
| firms | 85.4 | 77.4 | 78.4 | 90.4 | 79.0 | 83.4 |

- **The mock matches the no-LLM run.** Its gaps are within 0.016 on every measure except the
  firm count. That
  confirms that 16 agents with a passive policymaker don't move the economy.
- **Claude's run differs in line with its levers.**
  - **Inequality and consumption:** a lower Gini, less deprivation and higher consumption,
    especially for the bottom decile, paid for by about 9.5 points more debt.
  - **AI adoption:** slightly less AI, since the compute tax raises AI's cost (`econsim/model.py:716`).
  - **Labour share:** higher until the final year.
  - **Firm count:** 7 more firms.
- **Unemployment** was lower for most of the AI era but higher in the last two years. In the model, a job-seeker
  turns down any offer below their unemployment benefit (replacement rate × last wage) plus
  0.3 × UBI (`econsim/model.py:842`). With UI at 0.65 and a UBI of 0.26, more offers fall below
  that bar as wages in automatable jobs fall. This is the likely mechanism, but one seed can't
  establish it.

## Caveats

- **Single seed.** All three runs use seed 0. The paths diverge as soon as one decision differs,
  so a single gap could be noise. The mock-vs-none gaps give a rough noise floor of about 1–2
  points on rates. Nothing here has a confidence interval.
- **The mock is a heuristic stand-in, not the algorithmic rule.**
  - **How it differs:** it never raises AI readiness, retrains on pay × job chance (which herds),
    pays out 50% and only reacts to policy past fixed thresholds.
  - **What it's good for:** a "scripted agent" control for the plumbing. It is not a measure of
    what the model's own agents would do.
  - **The better firm baseline** is the same-firms-under-the-rule replay above.
- **Agent count.** 16 LLM agents among 10,000 households and about 80 firms can't move aggregates.
  The macro gaps mostly reflect the policymaker, and the mock-vs-none comparison supports that.
- **Backend.**
  - **How it ran:** the Claude Code CLI (`claude -p`) on a Pro subscription, not the Messages API
    (the API account had no credits).
  - **What matched the API backend:** system prompts, observations, JSON schemas and the model.
  - **What differed:** the CLI applies the schema through its own structured-output mechanism, and
    Claude Code's default system prompt and tools were switched off.
  - **Effect:** an API run should behave similarly, but not identically.
- **Observation gaps that shaped behaviour.** Households in training aren't told their target
  occupation. Firms see only their six heaviest tasks, which likely explains why Claude
  under-adopted AI in Health & care.
- **Short policy window.** The policymaker acts only from year 3.9, giving 7 decisions.

## Possible next steps

- Repeat on several seeds (about 650 calls per seed) before reading any single gap as a Claude
  effect.
- Run the policymaker alone with algorithmic firms and households, to separate policy effects from
  agent effects.
- Add the training target and months left to the household observation. Add AI cost savings
  across all tasks (not just the top six) to the firm observation.
