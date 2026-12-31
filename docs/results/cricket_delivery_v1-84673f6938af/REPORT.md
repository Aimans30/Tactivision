# Delivery-outcome model, corrected evaluation (men's T20)

Run `cricket_delivery_v1-84673f6938af`. It replaces the figures in the
[original report](../cricket_delivery_v1-8fd8c746e0bd/REPORT.md), which is kept unchanged.
Same data archive, configuration, splits and model settings; 283,912 test deliveries from
1,223 matches in 2026. Full numbers are in [metrics.json](metrics.json).

## What was wrong before

1. **Unfair baselines.** The frequency baselines stopped updating at the end of 2025, while the
   model's player, venue and league history kept updating through 2026.
2. **Date leak.** History was keyed on a match's start date, so a multi-day match counted as
   known to a match starting on its last day. Cricsheet has no start times, so even a match dated
   the previous day may still have been in progress.

Now a match counts only if it ended at least one full day before the predicted match's start
date. This changed at least one feature in 2,261,839 of 2,534,037 rows, mainly because the
previous day's matches are now excluded. Few of those changes come from the multi-day matches
themselves. Both the model and the new baselines use this cutoff.

## Result

The model has lower log loss than every baseline on both tasks, with 95% match-level bootstrap
intervals below zero. The margin is small, and smaller than first reported once a baseline knows
about the players.

| Log loss | Wicket | Runs |
|---|---|---|
| As-of frequency table (innings, over, wickets), best of its kind | 0.21481 | 1.31962 |
| Player-adjusted baseline, calibrated (strongest) | 0.21447 | 1.30858 |
| LightGBM, calibrated | **0.21275** | **1.29443** |
| Model minus strongest | −0.00171 [−0.00193, −0.00148] | −0.0142 [−0.0153, −0.0131] |
| Original report: model minus its strongest baseline | −0.00204 [−0.00227, −0.00181] | −0.0250 [−0.0263, −0.0236] |

| Other metrics | Model | Strongest baseline |
|---|---|---|
| Wicket Brier | 0.05291 | 0.05312 |
| Wicket ROC AUC / PR AUC (base rate 5.7%) | 0.619 / 0.095 | 0.596 / 0.087 |
| Runs ranked probability score | 0.7624 | 0.7734 |
| Runs RMSE | 1.610 | 1.627 |
| Runs MAE | 1.177 | 1.181 |

Runs MAE is **not** better than the plain as-of table by innings, over and wickets (1.164).

The model's own log loss hardly moved (wicket 0.21277 to 0.21275, runs 1.2947 to 1.2944). That
is a retrain on changed features and is not evidence of an accuracy gain. The speed-up changed no
values (see below).

The model is also ahead in every slice: first innings, chase, international and club.

## Calibration

| Expected calibration error | Model | Strongest baseline |
|---|---|---|
| Wicket | 0.0012 | 0.0014 |
| Runs, per class | 0.0001 to 0.0053 | 0.0008 to 0.0103 |

As before, the calibrator adds almost nothing to the model: runs log loss is very slightly worse
with it (1.29432 raw, 1.29443 calibrated), as is calibration for some run classes.

## Baselines

- **frozen_*:** the original four tables, never updated after 2025. Kept for comparison only.
- **asof_*:** the same tables updated match by match under the model's cutoff.
- **asof_player_adjusted:** the rolling table scaled by how the batter, bowler and (runs only)
  venue differed from the 365-day league rate, shrunk with the model's 120-ball prior.
- **asof_player_adjusted_calibrated:** the same, calibrated on the calibration split as the model is.

These were written before their results were seen and nothing was tuned on 2026. The model's
2026 results had already been seen, so this is not a fresh test.

## Verification

- History ball counts for batters and bowlers match an independent query from the deliveries
  table on all 2,534,037 rows ([verification.json](verification.json)). Venue and league history
  are covered by the synthetic cutoff tests, not by this audit.
- Single-delivery features equal the full-table features for 24 sampled deliveries.
- Speed-up, before the leak fix: 0 differences from the Milestone 2 code in all feature rows and
  in 192 predicted values ([parity](../cricket_parity_optimization.json)).

## Speed (RTX 4050 laptop, CPU only used)

| | Before | After |
|---|---|---|
| One prediction, database open | about 58 to 61s (two one-off measurements) | median 0.12 to 0.53s over three runs of 24 |
| One prediction from the command line, with Python startup | not re-measured | about 1.4s |
| All deliveries of a match at once | not available | 0.9 to 4.9s for 8 matches (1,917 deliveries) |

No precise speed ratio is given: timings on this machine varied a great deal, and a later repeat
of the old code gave 20s to over 500s for identical work. The full-table build used by training
is slower than before (about 50s against 39s, three runs each, before the leak fix).

## Limitations

- One test year and one configuration; no hyperparameter search.
- The one-day buffer also drops matches that had in fact finished the day before.
- Rain-affected and shortened matches are excluded from training and testing, which is only
  known after the match. They do count towards history.
- No information on pitch, field, delivery type or weather.
- The player-adjusted baseline is a simple one. A fitted regression on the same inputs would be
  a harder comparison and has not been tried.

Ball-by-ball data from [Cricsheet](https://cricsheet.org), ODC-By 1.0.
