# AI projections with shortages: the rules, written before the run

Written on 22 December 2026, before any of the runs below was started. The first projections (`PLAN.md`) had no limits from land, raw
materials, power plants or building time. This adds them.

**What I had seen by then:** the results of the first projections, and trial runs used to build and test the shortages: six futures with and
without them, three futures with one kind of shortage at a time, and two checks on 55 futures each that looked only at whether use stays within
supply. In the trials strong AI raised GDP far less with shortages, and people stayed out of work much longer. So the expectations
below are not blind on direction, only on size.

## What can run short

Each of these has a supply that follows use with a delay and never grows faster than a set pace. When more is wanted than there is, the price
rises until use fits. If use is still more than 5% too high, output is lost. "Pace" means what the supply can serve, normal savings per product
included (the world gets about 1 to 2% more out of its energy every year).

| Shortage | Fastest growth a year | Years until new supply arrives | Why this range |
|---|---|---|---|
| Energy | 3 to 10% | 4 | World electricity use is expected to grow 3.6% a year to 2030. New US power projects took a median of 61 months from asking for a grid connection. The top is about what fast-growing China managed (judgement) |
| Raw materials | 2.5 to 8% | 8 | World mining and harvesting grew 2.3% a year for 50 years. New mines take about 16 years from discovery, expansions less |
| Usable land | 0.3 to 3% | 2 | Farmland grew 8% in 60 years; harvests per hectare and denser building add to that (judgement) |
| Building | 6 to 20% | 1.5 | US investment grew 6 to 7% a year in the 1990s, China's 12% a year in the 2000s. Orders beyond it wait |
| Building time | 6 to 30 months | | A US factory takes about two years from plan to finish, machines much less |
| Power for data centres | 0.2 to 2% of all energy a year | | They used 1.5% of the world's electricity in 2024 and may double by 2030; a fifth of planned ones risk grid delays |
| Power per unit of AI work | falls 10 to 35% a year, to a floor | | Chips get 26 to 40% more efficient a year, but bigger models use some of that up |

Everything is drawn evenly over its range (`SHORTAGE_INPUTS` in `econsim/futures.py`). Firms can use less of what is dear: energy at once and over
years, set so that losing 3.5% of all energy costs about 2.5% of GDP, as in the US after 1973; materials and land over four years.

**Who gets the money.** Extra rent for land goes to the owners of firms and property, dear energy and materials to their producers at home and
abroad. So a shortage takes from buyers and gives to owners.

**A hard limit on AI work.** In the first projections firms could for a while buy more AI work than the world's computers could do, because the
price reacted slowly: 44 to 100% more in 8 of the 12 rapid futures I checked, for up to 7 years. I found this while testing. Now AI work
that no computer can do or no power line can feed is not delivered. The first results are kept as they were; the runs "computing only" below show
how much this alone changes.

## The runs

* **Main set:** the same 330 futures with the same luck as before, each with its own draw of the seven inputs above, and 120 runs without AI with
  draws of the five that also matter there. Supply starts in 2026 with what was used at most in the two years before, plus 5%. Until
  then the runs are identical to the first ones. Weights, measures and past errors as in `PLAN.md`.
* **Sudden shortages on top:** the main set again, with energy crises, broken supply chains, wars abroad, crop failures and chip embargoes
  that hit at random from 2026 on, about as often as in the past. This is a separate set because ordinary crises are already in the error bands.
* **Which shortage matters most:** 36 futures of each group with computing limits only, and with one more shortage at a time (power, materials, land,
  building). Compared future by future with the main set and with the first projections.

**Past errors** were measured without these limits. Part of the model's habit of exaggerating may be that they were missing. Scaling
its effects down again may therefore count some of it twice, and the view "with past errors" could now be too low.

## What I expect

1. **Growth to 2036** (model as it is): slow about 3% a year (was 3.9), moderate about 4.5% (was 6.8), rapid about 6% (was 12.3).
2. **Growth to 2046**: all groups much closer together, between 3.5 and 6% a year (was 6.2, 9.3 and 11.8).
3. **With past errors, all groups together:** about 2.5% a year to 2036 (was 3.3) and about 2.8% to 2046 (was 4.4).
4. **Unemployment in 2036** is higher than without shortages: moderate about 17% (was 14.5), rapid about 20% (was 13.6).
5. **Joblessness no longer falls back by 2046:** with rapid and moderate AI more than 20% of people are still out of work (was 11 and 14%).
6. **The poorest 40%** can buy less than without AI in more than a third of all futures in 2036 (was 27%) and in more than a quarter in 2046 (was 4%).
7. **Wages' share of income** in 2046 is lower still than the 43% without shortages.
8. **Building** is the shortage that holds growth back most by 2036, land the one that matters most by 2046.
9. **Power for AI** delays AI by a few years in rapid futures but does not stop it: by 2046 AI does nearly as much work as before.
10. **Sudden shortages** lower GDP by about 1% on average and change unemployment by less than a point; the bands get hardly wider.
11. **Without AI** almost nothing changes (growth within 0.1 points of the 1.1% before).

## Sources

IEA: [energy use of AI](https://www.iea.org/reports/energy-and-ai/energy-demand-from-ai), [electricity to 2030](https://www.iea.org/reports/electricity-2026/executive-summary),
[energy efficiency](https://www.iea.org/reports/energy-efficiency-2025/executive-summary), [supply of minerals](https://www.iea.org/reports/the-role-of-critical-minerals-in-clean-energy-transitions/reliable-supply-of-minerals).
[Waiting time for US power projects](https://eta-publications.lbl.gov/sites/default/files/2026-06/queued_up_2026_edition.pdf) (Berkeley Lab).
[Grid delays for data centres](https://scientificamerican.com/article/ai-will-drive-doubling-of-data-center-energy-demand-by-2030) (Scientific American on the IEA).
[Material use](https://www.downtoearth.org.in/environment/unea-6-extraction-use-of-world-s-resources-has-grown-three-times-more-in-50-years-94766) (UN Environment Programme, reported by Down To Earth).
[Farmland](https://openknowledge.fao.org/server/api/core/bitstreams/889f7d6d-4d61-40eb-88f9-fddfc44bc817/content/state-of-the-worlds-land-and-water-resources-for-food-and-agriculture-2025-2025/dietary-risks-causing-diseases.html) (FAO).
[Investment in China](https://www.rba.gov.au/publications/rdp/2010/2010-08/sources-chinese-growth.html) (Reserve Bank of Australia), [in the US](https://fred.stlouisfed.org/data/FPICA) (own calculation from FRED).
[How long factories take to build](https://www.nber.org/papers/w19408) (NBER). [Chip efficiency](https://epoch.ai/data-insights/ml-hardware-energy-efficiency) (Epoch AI).
[The 1973 embargo](https://www.csis.org/analysis/arab-oil-embargo-40-years-later) (CSIS: 7% of oil, 2.5% of US GDP; that oil was about half of all energy is from memory).
The idea that scarce things AI cannot make hold growth back and lower wages: [Korinek and Suh](https://www.nber.org/papers/w32255).

## Results

Added on 22 December 2026, after the run. Everything above this heading is unchanged since before it. All 330 futures and 120 runs without AI
finished in both sets, none was thrown out, and until 2026 every run is identical to the first projections. Tables: `results/projections/`.

| I expected | It came out as | |
|---|---|---|
| 1. Growth to 2036 of about 3, 4.5 and 6% a year (slow, moderate, rapid) | 3.2, 4.3 and 6.2% | right |
| 2. Growth to 2046 between 3.5 and 6%, groups much closer | 4.6, 5.8 and 7.0% (without shortages 6.2, 9.3 and 11.8) | partly, rapid is higher |
| 3. With past errors about 2.5% to 2036 and 2.8% to 2046 | 2.4% (0.0 to 6.0) and 3.1% (0.6 to 7.0) | right |
| 4. Unemployment in 2036 of about 17% (moderate) and 20% (rapid) | 17.2% and 26.5% | partly, rapid is worse |
| 5. With rapid and moderate AI more than 20% still out of work in 2046 | 28% and 25% (without shortages 11 and 14%) | right |
| 6. Poorest 40% worse off than without AI in over a third of futures in 2036, over a quarter in 2046 | 44% and 51% | right, and worse than I thought |
| 7. Wages' share of income in 2046 below 43% | 33% | right |
| 8. Building matters most by 2036, land by 2046 | building most by 2036, clearly; in 2046 building, power and land cost about the same, too close to rank, and raw materials least | **half wrong** |
| 9. Power delays AI but by 2046 it does nearly as much work | with rapid AI 61% of all work instead of 70% in 2036, and 78% instead of 89% in 2046 | **wrong**, the gap stays |
| 10. Sudden shortages cost about 1% of GDP and less than a point of unemployment | 1.2% of GDP in 2036, 2.6% in 2046; unemployment +0.0 and +0.4 points | right, more by 2046 |
| 11. Without AI growth changes by less than 0.1 points | 0.93% instead of 1.08% a year | **wrong**, slightly more |

**Why joblessness stays.** Shortages slow the economy's growth much more than they slow AI. In 2046 AI still does 65% of all work instead of 79%, but
GDP is only half as high. So AI replaces nearly as many people, and there is less new production to hire them for.

**A finding of the first projections does not hold up.** There, the speed of the change did more harm than the amount of AI: where AI did over 60% of all
work, 16% were out of work if its share rose slowly and 36% if it rose fast. With shortages it is 40% and 48%. A slow change no longer protects people.

**Computers alone change little.** The hard limit on AI work moves GDP by 3% or less in either direction, within or near the margin of error. The flaw
in the first projections, where firms could buy more AI work than computers could do, did not drive their results.

**The model still fits real economies.** With the limits on, it is inside the real-world range on 27 of 29 checks (`scripts/validate.py --limits`), as many as
without, and misses the same two.

**What this cannot tell.** There is no history test for lasting shortages: the past events in `history/` lasted a year or two. The ranges are
judgements, and building, the shortage that matters most, rests on how fast China's and America's investment grew. No government
reacts: none builds faster, taxes land rent or shares it out. New kinds of energy, robots that build, and mining the sea or space are left out.
