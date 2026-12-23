# AI projections: the rules, written before the run, and what came out

Written on 22 December 2026, before any of the 330 futures was run. What I had seen by then: eight trial runs of the old
AI presets (used to find problems, listed below), and everything in `history/PROTOCOL.md`.

## The question

What could AI do to growth, jobs, pay and the poorest households by 2036 and 2046, given that nobody knows how AI will
develop and that the model is often wrong?

## The futures

* The model economy is a large advanced one with today's kind of welfare state. It starts in 2022, AI arrives in 2023, and
  the last year is 2046. No wars, crises or policy changes are put in; what such things usually do is in the error bands.
* Every future draws 17 inputs, each evenly over the range in `econsim/futures.py` (`INPUTS`): 11 about AI (how capable it
  gets, how soon, how far robots lag, price, adoption, computing capacity, supervision, work reserved for people ...), 2 about
  buyers and owners, and 4 about how the economy reacts (new kinds of work, retraining, pay, investment).
* The ranges are judgements. They are meant to run from "AI stalls" to "AI outdoes people at everything by about 2030".
* **They must fit today.** Users of AI at work say it saves them about 5% of their hours (2.2% of all hours). So in 2026 a
  user's gain must lie between 2% and 15%, and AI on its own may do at most 5% of all work. Other futures are thrown out.
* **Three groups** by the share of today's work AI could do in 2030, whether or not anybody uses it: slow (under 10%), moderate
  (10 to 50%), rapid (over 50%). 110 futures each.
* **Odds.** The groups are given the average odds of 69 economists for three similar descriptions of AI in 2030 (Forecasting
  Research Institute, 2026): slow 38.6%, moderate 47.4%, rapid 14.0%. The match between their descriptions and my groups is
  my judgement. Inside a group every future counts the same. The result is a range of possibilities, not a forecast with known odds.

## Measuring

* 120 runs without AI, with the four economy inputs drawn the same way. A straight-line fit through them says what each future
  would look like without AI. The effect of AI is the difference. Pairing single runs does not work: two runs of the same economy
  drift apart by several percent of GDP by luck alone.
* Results are three-year averages around 2036 and 2046, and count from 2026.
* Real amounts use price weights renewed every year. The model's own real GDP keeps the prices of 2022, which would exaggerate growth
  if AI made only some goods very cheap. Both are saved.
* 3,000 households a run, with room for 280 firms, 230 occupations and 48 kinds of product.

## Past errors

Two views are always shown: what the model says, and the same with past errors on top. The second one has two parts.

1. **Size of the effect.** For each of the seven kinds of past events: real effect divided by the model's effect. An average
   over kinds, and the spread between kinds, says what to expect for a kind the model has never seen (random-effects average). On
   GDP the average is 0.53 with a spread of 0.33, on unemployment 0.46 with a spread of 0.47. So the model exaggerates, and AI's
   effects are scaled down by a random draw around these averages, never below zero. One draw is used for both.
   The model's extra unemployment first counts for 60%, as in the history test.
2. **Ordinary ups and downs.** 422 times 21 rich countries were 1 to 20 years away from a simple forecast (growth from its trend,
   unemployment from its level). Whole paths are drawn, so growth and unemployment go together.

**Checked on the past before running:** the 80% band from this recipe, with each kind treated as never seen, held only 66% of the
406 past events for GDP and 73% for unemployment (kinds weighted equally). Both parts are therefore stretched by 1.4, the smallest step at which
both reach 80%. This was tuned on those same events, so it is a repair and not a proof.

What this cannot cover: past events were shocks of one or two years and mostly bad ones. AI is a gain in productivity that lasts.
Scaling its effects by what was found for wars and banking crises is an assumption. The closest test, 55 past waves of automation, found job
shifts of about the right size and no lasting rise in unemployment, but no wave took over more than one sector.

Pay, the poorest 40%, the share of income going to wages and "out of work" have no history test. They are shown as the model says, marked untested.

## What the trial runs showed

* Random booms and slumps of about 8% of GDP in single runs, hence the fit through 120 runs and the three-year averages.
* The preset "AGI" had AI doing 17% of all work in 2026. That does not fit today, hence the filter.
* With strong AI the model's GDP grew 40-fold in 20 years. I suspected the fixed price weights, but renewing them changes
  little (seven more trial runs). The boom is in the model itself: **it has no limits from land, raw materials, power plants or the
  time it takes to build things**, only from money, computing capacity and work reserved for people. Growth figures for strong AI are
  therefore an upper end, not a central guess.
* With the usual limit of 160 occupations, new work would have been cut off from about 2037 in the most inventive futures. Raised to 230.

## What I expect

* **2036, model as it is:** slow, growth hardly different from without AI (about 1.3% a person a year) and unemployment about normal. Moderate, growth
  of 3 to 5% a year and unemployment of 8 to 12%. Rapid, growth above 8% a year and unemployment above 25%.
* **With past errors:** effects about half as large, with bands so wide that slow and moderate overlap for the most part.
* **By 2046** the groups differ less in growth than in jobs, because AI also gets capable in many slow futures.
* **What matters most:** how soon and how capable AI gets for growth. For jobs also adoption, computing capacity and work reserved for people. I expect new
  kinds of work to matter less than people hope, because AI can learn those too.
* The economists' own median is far below the model: 2.5% GDP growth in 2050, and 3.5% if AI is rapid.

## Results

Added on 22 December 2026, after the run. Apart from the title, everything above this heading is unchanged since before it. All 330 futures and all
120 runs without AI finished and none was thrown out. The tables are in the README and in `results/projections/`.

| I expected | It came out as | |
|---|---|---|
| 2036, slow AI: growth hardly different from without AI | 3.9% a year against 1.1% | **wrong** |
| slow AI: unemployment about normal | 7.6% against 6.7% | right |
| Moderate AI: growth of 3 to 5% a year | 6.8% | **wrong**, too low |
| moderate AI: unemployment of 8 to 12% | 14.5% | **wrong**, too low |
| Rapid AI: growth above 8% a year | 12.3% | right |
| rapid AI: unemployment above 25% | 13.6% in 2036; the middle case peaks at 18% around 2033 | **wrong**, too high |
| With past errors: effects about half as large, slow and moderate mostly overlap | growth 2.5% (0.2 to 6.6) and 3.7% (0.5 to 10.0) | right |
| 2046: groups differ less in growth than in jobs | growth 6.2, 9.3 and 11.8%; unemployment 7.3, 6.5 and 4.5% | **wrong**, the other way round |
| Growth depends most on how soon and how capable AI gets | how capable comes first, computing capacity second, how soon third | partly |
| Jobs depend also on adoption, computing and work reserved for people | adoption comes first and reserved work third; computing hardly matters | partly |
| New kinds of work matter less than people hope | no link with joblessness in 2036, a weak one in 2046 | right |
| The model is far above the economists | not up to 2030 (2.0% a year a person with past errors, close to their 2.5% for the whole economy); later yes, 3.3% to 2036 and 4.4% to 2046 | partly |

**Joblessness rises and falls back.** I had not expected this, so I looked closer afterwards (`scripts/projection_pace.py`; this
describes the runs and tests nothing planned). With moderate and rapid AI the share of people out of work peaks about
three years after the year in which AI spreads fastest (in 9 of 10 futures not before it); with slow AI there is no clear order. Where AI already does over 60% of all work, 16% are out of work if its share rose by less than 5 points in three years,
and 36% if it rose by 30 points or more. So in the model the speed of the change does more harm than the amount of AI. Whether real labour markets
recover like that is not known: the model lets people retrain, and lets pay and prices adjust, without limits from place, age or politics.

**What the groups mean.** They are set by what AI can do in 2030. Many slow futures get capable AI later (the middle one can do 53% of
today's work by 2046), so "slow" means late, not never. That is probably also why slow AI beat my expectation.


**Shortages were added later the same day** and change the picture a good deal: see [`SHORTAGES.md`](SHORTAGES.md). The figures above are the runs without
them, now in `results/projections/no_shortages/`. While adding them I found a flaw in those runs: for some years firms could buy up to twice the AI work that
computers could do. It hardly changed the results.
