## Usage

- **claude**: 647 calls, 647 logged decisions, 0 fallbacks; tokens in/out 895,705/236,046, cache reads 509,931, est. cost $11.98
- **mock**: 647 calls, 647 logged decisions, 0 fallbacks

## Firms

### claude: mean decision and firm state by era (per quarterly decision)

|  | AI era | pre-AI |
|---|---|---|
| markup | 0.370 | 0.361 |
| ai_target | 0.468 | 0.000 |
| production_bias | 1.003 | 1.012 |
| payout | 0.121 | 0.122 |
| obs_profit_margin | 0.185 | 0.157 |
| obs_cash_months | 3.426 | 3.051 |
| obs_ai_share | 0.020 | 0.000 |
| price_vs_sector | 1.001 | 0.995 |
| market_share | 0.068 | 0.100 |

### claude: firm lifetimes (last decision quarter t=117; closed = no decision after its last)

| firm | sector | first_t | last_t | decisions | mean_markup | last_margin | last_cash | closed |
|---|---|---|---|---|---|---|---|---|
| 2 | Food & agriculture | 0 | 117 | 40 | 0.345 | 0.169 | 3.958 | False |
| 19 | Housing & utilities | 0 | 117 | 40 | 0.395 | 0.168 | 4.015 | False |
| 33 | Manufactured goods | 0 | 117 | 40 | 0.419 | 0.207 | 3.148 | False |
| 49 | Health & care | 0 | 117 | 40 | 0.309 | -0.096 | 2.824 | False |

### claude: end-of-run snapshot vs algorithmic peers in the same sectors

|  | firms | profit_margin | markup | ai_share | cash_months |
|---|---|---|---|---|---|
| LLM firms | 4 | 0.100 | 0.345 | 0.134 | 3.643 |
| algorithmic peers | 53 | 0.199 | 0.368 | 0.215 | 1.784 |

Economy-wide mean markup: pre-AI 0.373, AI era 0.378

Requested markups outside [0.02, 1]: 0 of 160

### mock: mean decision and firm state by era (per quarterly decision)

|  | AI era | pre-AI |
|---|---|---|
| markup | 0.356 | 0.379 |
| ai_target | 0.000 | 0.000 |
| production_bias | 0.994 | 0.961 |
| payout | 0.500 | 0.500 |
| obs_profit_margin | 0.180 | 0.151 |
| obs_cash_months | 1.728 | 1.775 |
| obs_ai_share | 0.000 | 0.000 |
| price_vs_sector | 1.005 | 1.002 |
| market_share | 0.042 | 0.069 |

### mock: firm lifetimes (last decision quarter t=117; closed = no decision after its last)

| firm | sector | first_t | last_t | decisions | mean_markup | last_margin | last_cash | closed |
|---|---|---|---|---|---|---|---|---|
| 2 | Food & agriculture | 0 | 117 | 40 | 0.342 | 0.096 | 1.700 | False |
| 19 | Housing & utilities | 0 | 117 | 40 | 0.382 | -0.422 | -0.006 | False |
| 33 | Manufactured goods | 0 | 117 | 40 | 0.419 | 0.218 | 1.841 | False |
| 49 | Health & care | 0 | 117 | 40 | 0.309 | 0.030 | 1.559 | False |

### mock: end-of-run snapshot vs algorithmic peers in the same sectors

|  | firms | profit_margin | markup | ai_share | cash_months |
|---|---|---|---|---|---|
| LLM firms | 4 | 0.054 | 0.300 | 0.088 | 1.758 |
| algorithmic peers | 35 | 0.233 | 0.395 | 0.322 | 1.833 |

Economy-wide mean markup: pre-AI 0.379, AI era 0.379

Requested markups outside [0.02, 1]: 0 of 160

### AI-adoption target vs number of top tasks where AI is already cheaper (AI era)

| cheaper_ai_tasks | claude mean | claude size | mock mean | mock size |
|---|---|---|---|---|
| 0 | 0.447 | 93 | 0.000 | 91 |
| 1 | 0.561 | 18 | 0.000 | 21 |
| 2 | 0.750 | 1 |  |  |

## Households

### claude: by persona

| persona | decisions | mean_spend_mult | retrain_requests | retrainings_started | adopt_request_rate | share_unemployed_obs | share_training_obs |
|---|---|---|---|---|---|---|---|
| ambitious and willing to take risks to move up | 80 | 0.946 | 7 | 4 | 0.050 | 0.037 | 0.075 |
| cautious saver who fears losing income | 80 | 0.864 | 4 | 2 | 0.050 | 0.113 | 0.037 |
| near retirement, short planning horizon | 80 | 0.934 | 0 | 0 | 0.050 | 0.062 | 0.025 |
| supports a family and prioritises steady income | 80 | 0.938 | 0 | 0 | 0.050 | 0.025 | 0.000 |
| tech enthusiast eager to use new tools | 80 | 0.951 | 5 | 4 | 0.087 | 0.037 | 0.087 |
| values stability and dislikes change | 80 | 0.970 | 0 | 0 | 0.050 | 0.000 | 0.000 |

### claude: by wealth half (panel stratified by initial wealth)

| wealth | decisions | mean_spend_mult | retrain_requests | retrainings_started | adopt_request_rate | share_unemployed_obs | share_training_obs |
|---|---|---|---|---|---|---|---|
| poorer half | 240 | 0.944 | 7 | 5 | 0.058 | 0.042 | 0.033 |
| richer half | 240 | 0.924 | 9 | 5 | 0.054 | 0.050 | 0.042 |

### claude: by status at decision time

| status | decisions | mean_spend_mult | retrain_requests | retrainings_started | adopt_request_rate | share_unemployed_obs | share_training_obs |
|---|---|---|---|---|---|---|---|
| employed | 440 | 0.946 | 9 | 9 | 0.057 | 0 | 0 |
| training | 18 | 0.825 | 6 | 0 | 0.056 | 0 | 1 |
| unemployed | 22 | 0.791 | 1 | 1 | 0.045 | 1 | 0 |

### claude: retraining decisions actually started

|  | t | hh | persona | wealth | status | retrain_target | target_pay_ratio | target_ai_share | current_ai_share | money_months |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 3854 | tech enthusiast eager to use new tools | richer half | employed | Nurse | 1.296 | 0.000 | 0.000 | 12.071 |
| 1 | 15 | 6860 | tech enthusiast eager to use new tools | poorer half | employed | Teacher | 1.148 | 0.000 | 0.000 | 6.878 |
| 2 | 60 | 1902 | ambitious and willing to take risks to move up | poorer half | employed | New role 4 (New product 1) | 1.221 | 0.000 | 0.000 | 4.413 |
| 3 | 66 | 6860 | tech enthusiast eager to use new tools | poorer half | employed | New role 2 (Housing & utilities) | 1.459 | 0.000 | 0.000 | 6.665 |
| 4 | 69 | 7619 | ambitious and willing to take risks to move up | richer half | employed | New role 2 (Housing & utilities) | 1.702 | 0.000 | 0.000 | 5.716 |
| 5 | 72 | 3854 | tech enthusiast eager to use new tools | richer half | employed | New role 1 (Housing & utilities) | 1.716 | 0.000 | 0.000 | 5.729 |
| 6 | 84 | 3917 | cautious saver who fears losing income | poorer half | unemployed | New role 9 (Housing & utilities) | 1.825 | 0.000 | 0.120 | 5.978 |
| 7 | 87 | 5660 | cautious saver who fears losing income | richer half | employed | New role 10 (Health & care) | 1.610 | 0.000 | 0.760 | 6.139 |
| 8 | 93 | 1902 | ambitious and willing to take risks to move up | poorer half | employed | AI operations | 1.759 | 0.000 | 0.000 | 7.507 |
| 9 | 111 | 7619 | ambitious and willing to take risks to move up | richer half | employed | AI operations | 1.927 | 0.000 | 0.000 | 6.888 |

Retraining requests not applied (invalid name, current occupation, or already training): 6

AI era: tools adopted in 25 decisions; adoption requested in 8% of AI-era decisions; share of AI-era decisions where gain > fee: 8%

Adoption choice when not yet using tools:

|  | adopt=False | adopt=True |
|---|---|---|
| gain>fee=False | 123 | 1 |
| gain>fee=True | 3 | 24 |

### mock: by persona

| persona | decisions | mean_spend_mult | retrain_requests | retrainings_started | adopt_request_rate | share_unemployed_obs | share_training_obs |
|---|---|---|---|---|---|---|---|
| ambitious and willing to take risks to move up | 80 | 0.998 | 5 | 5 | 0.025 | 0.062 | 0.175 |
| cautious saver who fears losing income | 80 | 1.008 | 4 | 4 | 0.050 | 0.000 | 0.062 |
| near retirement, short planning horizon | 80 | 0.956 | 8 | 8 | 0.025 | 0.075 | 0.188 |
| supports a family and prioritises steady income | 80 | 0.969 | 6 | 6 | 0.050 | 0.087 | 0.150 |
| tech enthusiast eager to use new tools | 80 | 1.019 | 7 | 7 | 0.037 | 0.075 | 0.163 |
| values stability and dislikes change | 80 | 0.992 | 6 | 6 | 0.037 | 0.075 | 0.163 |

### mock: by wealth half (panel stratified by initial wealth)

| wealth | decisions | mean_spend_mult | retrain_requests | retrainings_started | adopt_request_rate | share_unemployed_obs | share_training_obs |
|---|---|---|---|---|---|---|---|
| poorer half | 240 | 1.005 | 18 | 18 | 0.037 | 0.046 | 0.125 |
| richer half | 240 | 0.976 | 18 | 18 | 0.037 | 0.079 | 0.175 |

### mock: by status at decision time

| status | decisions | mean_spend_mult | retrain_requests | retrainings_started | adopt_request_rate | share_unemployed_obs | share_training_obs |
|---|---|---|---|---|---|---|---|
| employed | 378 | 1.010 | 36 | 36 | 0.032 | 0 | 0 |
| training | 72 | 0.916 | 0 | 0 | 0.069 | 0 | 1 |
| unemployed | 30 | 0.928 | 0 | 0 | 0.033 | 1 | 0 |

### mock: retraining decisions actually started

|  | t | hh | persona | wealth | status | retrain_target | target_pay_ratio | target_ai_share | current_ai_share | money_months |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 678 | near retirement, short planning horizon | poorer half | employed | Cashier / retail sales | 1.394 | 0.000 | 0.000 | 2.447 |
| 1 | 15 | 3854 | tech enthusiast eager to use new tools | richer half | employed | New role 1 (Education) | 1.484 | 0.000 | 0.000 | 4.452 |
| 2 | 18 | 6860 | tech enthusiast eager to use new tools | poorer half | employed | New role 1 (Education) | 1.433 | 0.000 | 0.000 | 5.274 |
| 3 | 18 | 3563 | supports a family and prioritises steady income | richer half | employed | Care aide | 1.152 | 0.000 | 0.000 | 2.376 |
| 4 | 24 | 3917 | cautious saver who fears losing income | poorer half | employed | New role 2 (Professional & financial) | 1.582 | 0.000 | 0.000 | 4.273 |
| 5 | 24 | 5660 | cautious saver who fears losing income | richer half | employed | New role 2 (Professional & financial) | 1.582 | 0.000 | 0.000 | 3.019 |
| 6 | 36 | 1902 | ambitious and willing to take risks to move up | poorer half | employed | New role 1 (Education) | 1.785 | 0.000 | 0.000 | 4.327 |
| 7 | 39 | 678 | near retirement, short planning horizon | poorer half | employed | New role 1 (Education) | 1.654 | 0.000 | 0.000 | 3.364 |
| 8 | 48 | 1902 | ambitious and willing to take risks to move up | poorer half | employed | New role 3 (Housing & utilities) | 0.734 | 0.000 | 0.000 | 3.734 |
| 9 | 48 | 8740 | values stability and dislikes change | poorer half | employed | New role 3 (Housing & utilities) | 1.250 | 0.000 | 0.000 | 4.488 |
| 10 | 48 | 6860 | tech enthusiast eager to use new tools | poorer half | employed | New role 3 (Housing & utilities) | 0.700 | 0.000 | 0.000 | 5.762 |
| 11 | 48 | 678 | near retirement, short planning horizon | poorer half | employed | New role 3 (Housing & utilities) | 0.767 | 0.000 | 0.000 | 2.972 |
| 12 | 48 | 6062 | values stability and dislikes change | richer half | employed | New role 3 (Housing & utilities) | 1.266 | 0.000 | 0.000 | 3.078 |
| 13 | 48 | 3844 | near retirement, short planning horizon | richer half | employed | New role 3 (Housing & utilities) | 1.298 | 0.000 | 0.000 | 2.160 |
| 14 | 51 | 962 | supports a family and prioritises steady income | poorer half | employed | New role 3 (Housing & utilities) | 1.314 | 0.000 | 0.000 | 3.543 |
| 15 | 60 | 962 | supports a family and prioritises steady income | poorer half | employed | New role 4 (Food & agriculture) | 0.852 | 0.000 | 0.000 | 3.047 |
| 16 | 60 | 678 | near retirement, short planning horizon | poorer half | employed | New role 4 (Food & agriculture) | 0.770 | 0.000 | 0.000 | 3.884 |
| 17 | 60 | 6062 | values stability and dislikes change | richer half | employed | New role 4 (Food & agriculture) | 0.809 | 0.000 | 0.000 | 2.800 |
| 18 | 60 | 3854 | tech enthusiast eager to use new tools | richer half | employed | New role 4 (Food & agriculture) | 1.447 | 0.000 | 0.000 | 3.012 |
| 19 | 60 | 3563 | supports a family and prioritises steady income | richer half | employed | New role 4 (Food & agriculture) | 1.211 | 0.000 | 0.000 | 2.224 |
| 20 | 60 | 3844 | near retirement, short planning horizon | richer half | employed | New role 4 (Food & agriculture) | 0.828 | 0.000 | 0.000 | 2.019 |
| 21 | 63 | 7619 | ambitious and willing to take risks to move up | richer half | employed | New role 4 (Food & agriculture) | 1.706 | 0.000 | 0.000 | 3.430 |
| 22 | 69 | 3854 | tech enthusiast eager to use new tools | richer half | employed | New role 6 (Housing & utilities) | 0.734 | 0.000 | 0.000 | 4.104 |
| 23 | 72 | 6062 | values stability and dislikes change | richer half | employed | New role 8 (Food & agriculture) | 0.645 | 0.000 | 0.000 | 3.623 |
| 24 | 78 | 3917 | cautious saver who fears losing income | poorer half | employed | AI operations | 1.672 | 0.000 | 0.000 | 5.073 |
| 25 | 78 | 1902 | ambitious and willing to take risks to move up | poorer half | employed | AI operations | 1.190 | 0.000 | 0.000 | 5.216 |
| 26 | 78 | 8740 | values stability and dislikes change | poorer half | employed | AI operations | 1.108 | 0.000 | 0.000 | 5.340 |
| 27 | 78 | 6860 | tech enthusiast eager to use new tools | poorer half | employed | AI operations | 1.156 | 0.000 | 0.000 | 5.896 |
| 28 | 78 | 962 | supports a family and prioritises steady income | poorer half | employed | AI operations | 0.974 | 0.000 | 0.000 | 4.588 |
| 29 | 78 | 678 | near retirement, short planning horizon | poorer half | employed | AI operations | 1.130 | 0.000 | 0.000 | 4.304 |
| 30 | 78 | 5660 | cautious saver who fears losing income | richer half | employed | AI operations | 1.597 | 0.000 | 0.000 | 4.185 |
| 31 | 78 | 7619 | ambitious and willing to take risks to move up | richer half | employed | AI operations | 1.113 | 0.000 | 0.000 | 4.975 |
| 32 | 78 | 3854 | tech enthusiast eager to use new tools | richer half | employed | AI operations | 1.840 | 0.000 | 0.000 | 3.438 |
| 33 | 78 | 3563 | supports a family and prioritises steady income | richer half | employed | AI operations | 0.957 | 0.000 | 0.000 | 3.405 |
| 34 | 78 | 3844 | near retirement, short planning horizon | richer half | employed | AI operations | 1.091 | 0.000 | 0.000 | 2.162 |
| 35 | 90 | 6062 | values stability and dislikes change | richer half | employed | AI operations | 1.488 | 0.000 | 0.000 | 4.076 |

Retraining requests not applied (invalid name, current occupation, or already training): 0

AI era: tools adopted in 18 decisions; adoption requested in 5% of AI-era decisions; share of AI-era decisions where gain > fee: 5%

Adoption choice when not yet using tools:

|  | adopt=False | adopt=True |
|---|---|---|
| gain>fee=False | 79 | 0 |
| gain>fee=True | 0 | 18 |

## Policymaker

### claude: levers applied each year (after bounds and step limits)

| year | income_tax | corporate_tax | compute_tax | ubi | ubi_from_compute_tax | ui_replacement | retrain_subsidy | obs_unemp | obs_debt | obs_depriv | obs_gini |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3.9 | 0.220 | 0.210 | 0.050 | 0.050 | 0.050 | 0.550 | 0.050 | 0.078 | -0.091 | 0.005 | 0.291 |
| 4.9 | 0.220 | 0.210 | 0.080 | 0.070 | 0.200 | 0.550 | 0.080 | 0.039 | -0.082 | 0.005 | 0.280 |
| 5.9 | 0.220 | 0.210 | 0.100 | 0.100 | 0.250 | 0.550 | 0.120 | 0.034 | -0.067 | 0.004 | 0.275 |
| 6.9 | 0.220 | 0.210 | 0.120 | 0.130 | 0.300 | 0.550 | 0.150 | 0.051 | -0.047 | 0.004 | 0.281 |
| 7.9 | 0.200 | 0.210 | 0.140 | 0.160 | 0.350 | 0.550 | 0.180 | 0.065 | -0.028 | 0.004 | 0.286 |
| 8.9 | 0.180 | 0.230 | 0.180 | 0.210 | 0.400 | 0.600 | 0.230 | 0.117 | -0.008 | 0.004 | 0.313 |
| 9.9 | 0.150 | 0.230 | 0.220 | 0.260 | 0.450 | 0.650 | 0.280 | 0.125 | 0.008 | 0.004 | 0.338 |

### claude: stated rationale

- **year 3.9**: Public finances are strong: the government has net assets (debt is -9.1% of GDP), and prices are falling slightly (-1.4%). AI hasn't replaced any work yet, but unemployment is 7.8%, so I'm setting up a safety net now. A small 5% compute tax starts building revenue before AI adoption takes off. A modest UBI of 5% of the original wage supports demand while prices are falling and protects the poorest 10%. I'm raising unemployment benefits slightly and starting a retraining subsidy so displaced workers can move into new jobs. Income and corporate taxes stay the same to avoid slowing growth. Every change is within the 0.05 limit.
- **year 4.9**: The economy is healthy. The government holds net assets (debt is -8% of GDP), there is slight deflation and AI adoption hasn't started yet. Income and corporate tax stay where they are. Before AI adoption speeds up, I'm adding modest buffers: a slightly higher compute tax, a larger share of that revenue going to UBI, a small UBI increase to support the bottom 10% and demand, and more retraining support to prepare for job loss. Each change is no more than 0.05.
- **year 5.9**: Fiscal position is strong (net assets, debt -6.7% of GDP), there is slight deflation, unemployment is low and AI has not displaced workers yet. A modest stimulus that also prepares for automation is appropriate: raise UBI 0.07->0.10 to lift p10 consumption and counter deflation; raise retraining 0.08->0.12 ahead of AI adoption; nudge compute tax up 0.08->0.10 (base is small now, so minimal distortion) and route more of it to UBI (0.25) to build an automatic stabilizer as AI share grows. Income and corporate taxes and UI unchanged.
- **year 6.9**: With fiscal space (negative debt) and deflation, modestly raise UBI to support demand and the bottom decile. Gradually raise compute tax and its UBI share to build a revenue base that scales with AI adoption. Boost retraining ahead of displacement. Keep income and corporate taxes steady.
- **year 7.9**: Deflation (-4.6%) and 6.5% unemployment, with no net debt, call for demand support. Cut income tax by 2 points and raise UBI by 3 points to boost household consumption. Raise the compute tax and the share of it paid out as UBI a little, so AI profits fund transfers as adoption grows. Raise retraining support to prepare for job displacement. Keep corporate tax and unemployment insurance unchanged. Debt stays well below the ceiling.
- **year 8.9**: With no public debt, unemployment at 11.7% and prices falling 9.4%, the economy needs more spending, and the government can afford to provide it. I'm raising the basic income, unemployment benefits and the retraining subsidy, and cutting income tax slightly to boost household spending and help displaced workers move into new jobs. To pay for this and share the gains from AI, I'm raising the tax on AI/compute and corporate tax a little, and sending more of the AI-tax money to households as extra basic income. Every lever moves by 0.05 or less, and debt should stay well below the 100% limit.
- **year 9.9**: Debt is very low (0.8% of GDP), prices are falling about 21% a year and unemployment is 12.5%, so households aren't spending enough. Spend more to boost demand: cut income tax to 0.15; raise UBI to 0.26, the compute-tax share paid as extra UBI to 0.45, the unemployment benefit to 0.65 and the retraining subsidy to 0.28. Raise the compute tax to 0.22 to tax the source of AI job losses. Keep corporate tax at 0.23. The added deficit stays well within the 100%-of-GDP debt limit.

Lever requests altered by the bounds/step limits: 0 of 49

### mock: levers applied each year (after bounds and step limits)

| year | income_tax | corporate_tax | compute_tax | ubi | ubi_from_compute_tax | ui_replacement | retrain_subsidy | obs_unemp | obs_debt | obs_depriv | obs_gini |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3.9 | 0.220 | 0.210 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.077 | -0.094 | 0.005 | 0.295 |
| 4.9 | 0.220 | 0.210 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.051 | -0.096 | 0.006 | 0.293 |
| 5.9 | 0.220 | 0.210 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.059 | -0.094 | 0.005 | 0.300 |
| 6.9 | 0.220 | 0.210 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.079 | -0.091 | 0.004 | 0.314 |
| 7.9 | 0.220 | 0.210 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.083 | -0.088 | 0.004 | 0.326 |
| 8.9 | 0.220 | 0.210 | 0.050 | 0.030 | 0.250 | 0.500 | 0.000 | 0.102 | -0.086 | 0.006 | 0.348 |
| 9.9 | 0.220 | 0.210 | 0.100 | 0.060 | 0.500 | 0.500 | 0.000 | 0.105 | -0.084 | 0.006 | 0.373 |

## Macro outcomes (annual means)

### unemployment

|  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| claude | 0.003 | 0.092 | 0.102 | 0.078 | 0.039 | 0.034 | 0.051 | 0.065 | 0.117 | 0.125 |
| mock | 0.003 | 0.091 | 0.104 | 0.077 | 0.051 | 0.059 | 0.079 | 0.083 | 0.102 | 0.105 |
| diff | -0.000 | 0.001 | -0.002 | 0.000 | -0.012 | -0.025 | -0.028 | -0.018 | 0.015 | 0.020 |

### labor_share

|  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| claude | 0.752 | 0.742 | 0.728 | 0.727 | 0.729 | 0.735 | 0.730 | 0.724 | 0.685 | 0.642 |
| mock | 0.751 | 0.739 | 0.724 | 0.722 | 0.728 | 0.726 | 0.714 | 0.700 | 0.675 | 0.645 |
| diff | 0.001 | 0.003 | 0.004 | 0.004 | 0.001 | 0.009 | 0.016 | 0.023 | 0.010 | -0.003 |

### gini_income

|  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| claude | 0.260 | 0.278 | 0.290 | 0.291 | 0.280 | 0.275 | 0.281 | 0.286 | 0.313 | 0.338 |
| mock | 0.261 | 0.280 | 0.291 | 0.295 | 0.293 | 0.300 | 0.314 | 0.326 | 0.348 | 0.373 |
| diff | -0.001 | -0.003 | -0.001 | -0.003 | -0.013 | -0.025 | -0.033 | -0.040 | -0.034 | -0.034 |

### deprivation

|  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| claude | 0.002 | 0.004 | 0.005 | 0.005 | 0.005 | 0.004 | 0.004 | 0.004 | 0.004 | 0.004 |
| mock | 0.002 | 0.004 | 0.005 | 0.005 | 0.006 | 0.005 | 0.004 | 0.004 | 0.006 | 0.006 |
| diff | 0.000 | 0.000 | 0.000 | 0.000 | -0.001 | -0.001 | -0.001 | -0.000 | -0.001 | -0.002 |

### median_cons_real

|  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| claude | 1.079 | 1.008 | 1.026 | 1.054 | 1.107 | 1.156 | 1.236 | 1.363 | 1.598 | 2.167 |
| mock | 1.081 | 1.009 | 1.022 | 1.050 | 1.074 | 1.095 | 1.168 | 1.303 | 1.514 | 1.941 |
| diff | -0.002 | -0.001 | 0.004 | 0.003 | 0.033 | 0.061 | 0.068 | 0.060 | 0.084 | 0.226 |

### p10_cons_real

|  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| claude | 0.670 | 0.633 | 0.610 | 0.627 | 0.693 | 0.744 | 0.787 | 0.863 | 0.952 | 1.158 |
| mock | 0.670 | 0.636 | 0.616 | 0.629 | 0.661 | 0.676 | 0.695 | 0.740 | 0.820 | 0.955 |
| diff | -0.000 | -0.004 | -0.007 | -0.002 | 0.032 | 0.068 | 0.092 | 0.123 | 0.132 | 0.203 |

### gov_debt_gdp

|  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| claude | -0.048 | -0.086 | -0.089 | -0.091 | -0.082 | -0.067 | -0.047 | -0.028 | -0.008 | 0.008 |
| mock | -0.049 | -0.088 | -0.093 | -0.094 | -0.096 | -0.094 | -0.091 | -0.088 | -0.086 | -0.084 |
| diff | 0.001 | 0.002 | 0.004 | 0.002 | 0.013 | 0.027 | 0.043 | 0.059 | 0.079 | 0.091 |

### ubi_real

|  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| claude | 0.000 | 0.000 | 0.000 | 0.000 | 0.049 | 0.067 | 0.098 | 0.135 | 0.179 | 0.280 |
| mock | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.036 |
| diff | 0.000 | 0.000 | 0.000 | 0.000 | 0.049 | 0.067 | 0.098 | 0.135 | 0.179 | 0.243 |

### ai_task_share

|  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| claude | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.016 | 0.132 | 0.370 |
| mock | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 | 0.031 | 0.166 | 0.381 |
| diff | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -0.001 | -0.015 | -0.034 | -0.011 |

### mean_markup

|  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| claude | 0.374 | 0.375 | 0.370 | 0.370 | 0.370 | 0.372 | 0.375 | 0.379 | 0.385 | 0.394 |
| mock | 0.377 | 0.381 | 0.380 | 0.378 | 0.377 | 0.377 | 0.376 | 0.377 | 0.381 | 0.387 |
| diff | -0.003 | -0.007 | -0.010 | -0.008 | -0.007 | -0.005 | -0.001 | 0.003 | 0.004 | 0.006 |

### n_firms

|  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| claude | 76.667 | 77.000 | 77.750 | 78.250 | 80.583 | 85.500 | 86.417 | 86.833 | 89.667 | 90.417 |
| mock | 75.917 | 74.167 | 74.417 | 74.833 | 75.000 | 75.917 | 78.000 | 79.667 | 79.500 | 79.000 |
| diff | 0.750 | 2.833 | 3.333 | 3.417 | 5.583 | 9.583 | 8.417 | 7.167 | 10.167 | 11.417 |

### Summary

|  | claude | mock | diff |
|---|---|---|---|
| unemployment (yrs 3-10) | 0.073 | 0.080 | -0.007 |
| labor_share (yrs 3-10) | 0.710 | 0.701 | 0.009 |
| gini_income (yrs 3-10) | 0.295 | 0.321 | -0.026 |
| deprivation (yrs 3-10) | 0.004 | 0.005 | -0.001 |
| median_cons_real (yrs 3-10) | 1.383 | 1.307 | 0.076 |
| p10_cons_real (yrs 3-10) | 0.832 | 0.739 | 0.093 |
| gov_debt_gdp (yrs 3-10) | -0.045 | -0.090 | 0.045 |
| ubi_real (yrs 3-10) | 0.115 | 0.005 | 0.110 |
| ai_task_share (yrs 3-10) | 0.074 | 0.083 | -0.009 |
| mean_markup (yrs 3-10) | 0.378 | 0.379 | -0.001 |
| n_firms (yrs 3-10) | 85.381 | 77.417 | 7.964 |
| unemployment (final yr) | 0.125 | 0.105 | 0.020 |
| labor_share (final yr) | 0.642 | 0.645 | -0.003 |
| gini_income (final yr) | 0.338 | 0.373 | -0.034 |
| deprivation (final yr) | 0.004 | 0.006 | -0.002 |
| median_cons_real (final yr) | 2.167 | 1.941 | 0.226 |
| p10_cons_real (final yr) | 1.158 | 0.955 | 0.203 |
| gov_debt_gdp (final yr) | 0.008 | -0.084 | 0.091 |
| ubi_real (final yr) | 0.280 | 0.036 | 0.243 |
| ai_task_share (final yr) | 0.370 | 0.381 | -0.011 |
| mean_markup (final yr) | 0.394 | 0.387 | 0.006 |
| n_firms (final yr) | 90.417 | 79.000 | 11.417 |
