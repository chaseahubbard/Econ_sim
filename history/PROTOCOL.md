# History test: rules

Written on 22 December 2026, before the model was run on any of these events. It says how events are chosen, what the
model is told, how it is marked, and what may be tuned. Anything changed later is listed at the end.

## Why it is built this way

A model can look good on history for a bad reason: it, or whoever tuned it, already knew the answer. Four guards:

1. **Events are picked by rule, not by hand** (`select_events.js`). Most are events few people could quote numbers for:
   droughts in Namibia, export slumps in Paraguay, a harvest failure in Moldova.
2. **The model never sees names or dates.** It gets numbers: the country's situation the year before, and the size of
   the shock.
3. **Half the events are locked away.** Settings may be tuned only on the tuning half. Events that share one worldwide
   shock (an oil-price jump, the 2008 banking crisis) or one country stay on the same side of the split.
4. **It has to beat simple rules** that use the same information, not just get the direction right.

## Events

Countries with at least 1 million people and an income of at least $2,500 a head (2015 dollars) the year before, with
at least five of the eight previous years of growth known. 1970 to 2024. Planned economies are left out from 1989 to
1995, when most of them collapsed for reasons of their own.

| Kind | Rule | Size given to the model |
|---|---|---|
| War | Deaths of 5 or more per 100,000 people, over four times the worst of the last three years | deaths per 100,000, this year and next |
| Banking crisis | First year of a systemic crisis (World Bank, after Laeven and Valencia) | rise in bank credit over the five years before, points of GDP |
| Disaster | Damage of 2% of GDP or more (EM-DAT) | damage, % of GDP |
| Harvest failure | Cereal yield 20% or more below its five-year average; farming at least 5% of GDP | yield gap, this year and next |
| Energy | Oil at least 40% above its two-year average, first year only; net fuel imports at least 2% of GDP | oil price change, this year and next |
| Export slump | Export volume down 8% or more; exports at least 15% of GDP | the fall in exports in the first year |
| Pandemic | 2020 | strictness of restrictions in 2020 and 2021, tourism's share of exports |

2008 is left out of the energy events, and 2009, 2020 and 2021 out of everything but banking crises and the pandemic,
because a world recession, the pandemic and its rebound swamp everything else. An event within a year of a "bigger"
kind (order of the table) in the same country is dropped, as are repeats within three years. If more than 24 are left
in a kind, a seeded shuffle keeps 24. That leaves 156 events.

## What really happened

Normal growth is the median of the eight years before. The marks compare:

* **GDP**, first and second calendar year: distance from where normal growth would have taken it, in points;
* **unemployment**: change from the year before to the year after, in points;
* **inflation**: average of the two years minus the median of the three before (only if that was 20% or less).

Very large outcomes are capped (GDP 25 points, unemployment 10, inflation 20) so that a few collapses do not decide
the mark.

## Marks

The mark is 100 x (1 - average error / average error of saying "nothing happens"). 0 is no better than
assuming no effect, 100 is perfect, below 0 is worse than assuming no effect. **GDP is the headline.**

No model can reach 100. In years with no event at all, growth in these countries still strays from its trend by 2.8
points in the first year and 5.0 over two (average of 2,187 country-years).

The simple rules to beat, all fitted on the tuning half:

* **usual effect**: the middle outcome of that kind of event;
* **straight line**: outcome proportional to the size of the shock times how exposed the country is.

Uncertainty of a mark: events are drawn again with replacement 4,000 times (90% range).

## What may be tuned

On the tuning half only, by a fixed search: how strongly each measured shock hits (one or two numbers a kind) and a
few settings that govern how firms and households react. Each is pulled toward its starting value, so weak evidence
changes little. The held-back half is scored once, with the settings frozen, for the old and the tuned model together.

## Known limits, stated in advance

* It tests the *response to a given shock*, not whether the shock could have been foreseen.
* Whoever wrote and tuned this (an AI with general knowledge of economic history) may know some outcomes, and saw the
  whole data file when saving it. The search is automatic so that this cannot steer the settings.
* Starting conditions the data lack (savings, share ownership, skills) are the model's defaults. The exact month of
  a shock is unknown, so wars, crises and disasters start in July.
* Policy responses are not in the inputs: every country gets the model's standard welfare state.
* Some of these events hit alongside others that the inputs leave out.

## Changes after the first look at the tuning half (held-back half still unseen by the model)

* **Second-year strength** of a war and of the pandemic became settings. The first look showed the model far too
  gloomy about year two of both.
* **Currency crashes.** Banking crises in poorer countries now make imports dearer (starting value 0, so only the
  tuning data can switch it on), because the model showed no inflation where real cases had a lot.
* **A blend is also marked**: the plain average of the tuned model and the straight line. If it beats the straight line,
  the model knows something the line does not.

## Settings frozen before the held-back half was opened

`history/tuned.json`. What the search changed: energy 0.6 to 0.45, exports 1 to 0.75, harvests 0.5 to 0.25, war 1 to
0.75, pandemic 1 to 0.75, travel 0.7 to 0.35, currency crashes 0 to 0.2, and firms close a capital gap over
`invest_months` = 12 months. Of 16 changes tried to behaviour and institutions, this was the only one that helped both
on the first seed and on two fresh ones. For harvest failures even the mildest fit was no better than "no effect" on
the tuning half.

**One bug fixed after that, before any mark was seen.** The first scoring run stopped with an error: in the deadliest
war of the set (over 500 deaths per 100,000) every firm in the model fails, and the average loan rate over zero firms
could not be computed. Such a collapse now counts as the largest possible fall. No setting was changed.

## Result

Scored once on 22 December 2026 with seeds 100 to 102 and 4,000 households: `results/history/marks.json`, summary in the
README. The held-back half is now used up. The rules above give 549 events in all, so a next round can tune on these
156 and be marked on the 393 that were left out by the limit of 24 a kind.

"Best possible" was added after scoring, to put the marks in context. It uses the ordinary swings of event-free years
(2.8 and 5.0 points).

---

# Round two: rules

Written on 22 December 2026, before the new model was tuned and before it was run on any unused event. Aim: fix what
round one showed to be wrong (wars, unemployment), mark the result on events that were never used, and test the part of
the model that matters most for AI, machines replacing work, on past automation.

## Which events

* **Tuning:** all 156 events of round one. Their outcomes are known by now, so they can no longer serve as a test.
* **Marking:** the 406 events that round one never used (`events_round2.csv`): the 393 that were left out by the limit
  of 24 a kind, and 13 wars. Round one used up every war that met the income limit, so for wars only the limit drops from
  $2,500 to $1,000 a head. All other rules are unchanged, and the script still returns the first 156 exactly.
* **Outcomes sealed.** They went from the browser into `outcomes_round2.csv` without being shown to anyone. SHA-256:
  `42e2c7de151765bd78ac1050a17b669f2a3bb2e6b101920b5b3d344ac1a01597`. Only `scripts/round_two.py mark` reads that file.

| Kind | War | Banking crisis | Disaster | Harvest | Energy | Export slump | Pandemic |
|---|---|---|---|---|---|---|---|
| Unused events | 13 | 41 | 39 | 23 | 200 | 31 | 59 |

## Headline mark

GDP, as in round one, with one change: a kind counts as 24 events at most, as it did in round one. Without that, 200
energy events, which are almost pure noise, would decide the mark.

Also reported: the plain mark over all 406, and a **strict** mark that leaves out every event whose worldwide shock also
hit an event used for tuning (all energy jumps, the 2007-08 banking crisis, the pandemic).

## Drift: a correction found on the used events

Round one compared growth with the median of the eight years before. On the used events the best single predictor of the
outcome turned out to be that median itself, for every kind of event: booming countries slow down and slumping ones
recover, event or not. That is not something a shock model should be blamed or praised for. So:

* the drift is measured **only on 2,187 country-years without any event** (`quiet_years.csv`), from growth, income,
  unemployment and inflation before;
* it is added to **every** predictor, the simple rules included, and "drift alone" becomes a rule to beat;
* the outcomes themselves stay as defined in round one.

"Best possible" is now based on what is left after the drift in event-free years: 2.5 points in the first year and 4.2
over two (measured on countries left out of the fit).

## What has to be beaten

1. the round-one model (tuned, with drift);
2. drift alone: otherwise the shock part of the model adds nothing;
3. drift + usual effect and drift + straight line, refitted on all 156 used events.

The two repairs count as successful if the marks for **wars** (GDP) and for **unemployment** (all events) are above 0 on
the unused events, meaning better than "nothing happens".

## What may change

* **War:** how fast damage grows with deaths, how much of the disruption is left when the fighting stops, how scarce
  imports get, and when in the year it starts. Reason: in round one a war with a few dozen deaths per 100,000 choked off
  imports almost like a big one, and never let go.
* **Unemployment:** firms may cut hours before jobs (`short_hours`), and in poorer countries part of those who lose their
  job get by on odd jobs and count as employed (`odd_jobs`). Reason: on the used events unemployment rose about 1.9
  points too much in richer countries, whatever the existing labour settings were.
* Strengths of all other shocks, and the start month of banking crises.

New settings are off by default in the model itself.

## Changes while working on the used events (unused events still sealed)

* **Odd jobs in poorer countries: dropped.** Once drift was allowed for, the model exaggerated the rise in unemployment about
  twofold in rich and poor countries alike. One setting for all countries replaced it: `unseen`, the share of a rise in
  joblessness that never reaches the unemployment figures (shorter hours, odd jobs, early retirement, giving up the search).
  This corrects how the model's answer is read, not how its labour market works.
* **Shorter hours before layoffs: tried and dropped.** It hardly changed unemployment, because in the model (as in most
  real downturns) unemployment rises when firms stop hiring, not when they lay people off.
* **Order of the search corrected.** The first run fitted the size of the shocks before the `unseen` correction, so the
  exaggerated unemployment pushed banking crises too low. It was stopped after its first step and started again with
  `unseen` at 0.5, about what the used events had shown, and refitted at the end.
* Of the behaviour settings, only the two that came closest to helping in round one were tried again.

## Settings frozen (before the unused events were opened)

`history/tuned2.json`, SHA-256 `65e00619a1ba33e0cc1c50c0474a151bd8ed33ea9df5c3d8ba168e3a39090d15`. Changes against round one:

* **War:** damage now grows in proportion to deaths (`war_power` 1.0 instead of 0.5), nothing is left of the disruption
  once the fighting stops (`war_scar` 0 instead of 0.25), it starts in January rather than in July, and its size is 0.5
  instead of 0.75.
* **Unemployment:** 40% of a rise in joblessness is taken never to reach the figures (`unseen` 0.4).
* **Banking crisis:** 0.75 instead of 1.0, without the lending boom before it. **Pandemic:** 1.0 instead of 0.75, fading
  faster (0.2 of it left in the second year instead of 0.35).
* Both behaviour settings made the fit worse and were dropped.

**What to expect.** Marks on the used events, drift included: GDP 26 with the new settings, 24 with those of round one, 9
for drift alone. That flatters both. With settings picked on one half and marked on the other: GDP 21, wars -2,
unemployment 5. So the honest guess is no clear gain for GDP, wars around 0 and unemployment slightly above 0.

## Result: marked once, 22 December 2026

3 seeds, 4,000 households, predictions saved before the outcomes were opened. GDP marks, 90% range in brackets:

| | All 406 | Strict (136) | Unemployment, all |
|---|---|---|---|
| Round-two model | 25 (18 to 32) | 20 (9 to 29) | 10 (4 to 16) |
| Round-one model + drift | 25 (18 to 31) | 18 (8 to 26) | 3 (-11 to 15) |
| Drift + usual effect | 22 (17 to 26) | 16 (10 to 22) | 13 (7 to 19) |
| Drift + straight line | 20 (14 to 26) | 14 (6 to 22) | 14 (7 to 20) |
| Drift alone | 3 (-1 to 7) | 4 (-1 to 9) | 2 (-4 to 7) |
| Best possible, about | 42 | 45 | |

Against the rules set above:

1. Round-one model: **not beaten.** The lead is between -3 and 4 points.
2. Drift alone: **beaten clearly**, by 15 to 29 points (strict: 6 to 26).
3. Usual effect: **not clearly beaten** (-4 to 11). Straight line: beaten narrowly (0 to 10; strict -1 to 12).

The two repairs: unemployment is above 0 with its whole range, but the simple rules do as well. Wars score 33, above 0
as asked, but 13 wars leave a range of -12 to 60. The round-one settings score 21 on the same wars, so most of the
difference from round one's -54 comes from which wars were drawn.

**Do not compare 25 with the 11 of round one.** The unchanged round-one model without drift scores 19 on these events.
About 9 of the 14 points come from the events, 5 from the drift and none from the new settings.

The held-back outcomes are now open. The next round needs new events or new countries.

## Past automation

**Waves** (`select_waves.js`, `waves.csv`). A ten-year stretch between 1991 and 2019 in which output per worker in farming
or in industry rose at least 25% (farms) or 20% (industry) faster than in services, in log points. Countries of at least 1
million people and $4,000 a head. Farm waves also need at least 10% more machinery per hectare. Oil exporters are left out
for industry, planned economies before 1996 altogether. That gives 21 farm and 34 factory waves in 38 countries.

**What really happened** is measured against at least eight similar countries over the same ten years in which the sector
did not race ahead: change in the sector's share of jobs (log points, headline), in unemployment and in the share of people with a
job (points).

**What the model is told:** the sector and how much faster output per worker rose. Machines take over that much of the
sector's work, step by step, through the same code that AI uses. The model works out prices, demand, jobs and pay.

**Halves:** 27 waves for tuning, 28 held back, whole countries together. Outcomes of the held-back half sealed:
`a4125551b43db0b54825df1b5a1e80e4682bf7717d5ceb10ffa32678441c158a`. What may be tuned: the price of machine work, and how
strongly foreign buyers respond when a sector gets cheaper. Rules to beat: nothing happens; every hour saved is a job
lost; the usual effect of the kind; proportional to the size.

**Search repeated with more runs (held-back half still sealed).** The first search used 2 random seeds per setting. Neighbouring
settings gave very different answers, so the best of nine was mostly luck. It was repeated with 6 fresh seeds.

**Settings frozen before the held-back half was opened** (`history/tuned_waves.json`, SHA-256
`380a253600d89ede47afb45f47f190c038da94104fd1e07095f3a105e6ce58e4`): machine work costs 0.3 of the work it replaces
instead of 0.5, and foreign buyers respond with an elasticity of 4 instead of 0. Both are at the edge of what was tried and
were not pushed further, because a stronger response would be hard to defend.

**What to expect.** On the tuning half the model marks 19 for the sector's jobs, against 25 for the usual effect and 29 for a
straight line. Farms are close to right even without tuning (47). For factories the model still says that jobs are lost,
while in reality these countries gained about 1%. So the honest guess: well above "every hour saved is a job lost" (-71),
not above the two fitted rules.

**Result: marked once, 22 December 2026** (28 held-back waves, 4 seeds, 90% range in brackets):

| | Sector's jobs | Farms | Factories | Unemployment | People with a job |
|---|---|---|---|---|---|
| Model, tuned | 20 (-2 to 36) | 30 | 10 | -1 | -11 |
| Model before tuning | 19 (-16 to 44) | 34 | 3 | 3 | 1 |
| Usual effect | 17 (-6 to 34) | 37 | -6 | -3 | 1 |
| Straight line | 13 (-7 to 29) | 32 | -7 | -2 | -4 |
| Every hour saved is a job lost | -39 (-99 to 4) | 12 | -92 | -133 | 0 |

Average change in the sector's jobs: farms -19% in reality and -19% in the model, factories -8% and -10% (-21, -21, -8 and
-11 log points). Unemployment did not
rise on average in either (real: -2.2 points after farm waves, -0.7 after factory waves; model: about 0). Nobody could say in
which country unemployment would move. The model is not clearly ahead of the fitted rules, and 28 waves are too few to
settle it. It is clearly ahead of the idea that every hour saved is a job lost. The held-back half is now open.

**Known limits.** Output per worker also rises for reasons other than machines, and it is itself output divided by jobs, so
size and outcome are not fully independent. Jobs by sector are modelled estimates of the International Labour Organization.
Farm and factory machines replace hands, AI also replaces thinking.
