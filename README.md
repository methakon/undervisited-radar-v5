# Undervisited Radar

Ranks the at-most-ten games under 25,000 visits most likely to pass 100,000
visits in the next 30 days. `main.py` is the entrypoint: it reads every
`*.in` in `$MAKEFUN_INPUT_DIR` and writes `{"ranked": [...]}` to
`$MAKEFUN_OUTPUT_DIR`. Python 3 standard library only; all fitted
coefficients are inlined, nothing else is read.

## The two decisions

**1. Does the week break out, and how long should the list be.**
The week's kind is visible in platform drift, so it is measured from the
snapshot alone: the fraction of games whose log-counts are trending up
(`fracpos`), the median per-game log-slope (`med`), how far the platform's
total visits moved across the fortnight (`lratio`), and the median and
75th-percentile of each game's second-half/first-half ratio (`medrel`,
`q75rel`) with the fraction of games gaining more than 10% (`fracgain`).

Two small models are fitted over the twelve practice weeks:

* a linear fit of the breakout count on
  (`fracpos`, `med`, `lratio`, `medrel`, `q75rel`, `fracgain`) — this
  reproduces the practice counts closely (LOO MAE 0.60 against actual counts
  of 0–16), and separates the dead weeks (fitted −0.4 to 0.6) from the quiet
  ones (1.7 to 3.1);
* a logistic fit of "nothing broke out at all" on
  (`fracpos`, `med`, `lratio`), which is cleanly bimodal: every practice week
  that broke out scores ≤ 0.28, every dead week ≥ 0.70.

The list length is the fitted count, scaled by 0.95, floored at 2 (a week
that breaks out has at least two breakouts by the kit's own rules) and capped
at 10. A week whose estimated P(no breakout) passes 0.5 gets an empty answer,
which is the only answer that scores on such a week.

**2. Which games.** For each eligible game the daily counts give: the log of
the last day, the median active day, the log-slope of the daily counts, how
monotone the climb is, how spiky the last fortnight was (peak over median,
as a penalty), the favourites rate, session length, how new the game is, how
much of the fortnight's traffic landed on the last day, and an acceleration
term (last week's rate over lifetime visits). Each of the eleven is converted
to its **rank inside its own snapshot** (0..1), with the platform's own drift
subtracted from the level and slope features first, so a game is compared
against its week rather than an absolute scale.

Three separate fits are made on those ranks — logistic on "is a breakout",
ridge on log of the 30-day future daily rate, ridge on log of the 30-day
total. Each is ranked within the snapshot and the three ranks are summed.
Blending ranks rather than scores matters: the fits live on different scales
and blending raw scores cost three bars.

## What was measured

Leave-one-week-out over the twelve practice snapshots, then graded with the
kit's own scoring formula and bar set (0.2 / 0.4 / 0.6 on breakout weeks, 1.0
on dead weeks):

| | bars passed |
|---|---|
| this entry (LOO and in-sample agree) | **32 / 48** |
| ranking alone, with each week's true count as the length | 34 / 48 |
| ranking alone, every eligible game ranked top-10 every week | 14 / 48 |

Per week: quiet 3, 3, 3; normal 1, 2, 2; viral 3, 3, 2; the three dead weeks
pass all four bars each. The ranking is the strong half — within-week
Spearman of predicted against realised 30-day totals is 0.92, and the first
pick is a breakout in 7 of the 9 breakout weeks.

The losses are structural: a quiet week has only 2–4 breakouts among ~200
eligible games, and the kit says a few games sit flat in the snapshot and
start rising only afterwards, which nothing in the snapshot shows. `p04` is
the clearest case — one of its five breakouts is flat-to-falling over all
fourteen days, so at most four are reachable there.

Run time over all twelve cases: about 0.15 s including interpreter start.
Each case is decided without any random numbers or unstable sorts, so two
runs write identical bytes.
