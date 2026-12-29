# Delivery-outcome baseline, men's T20 (`cricket_delivery_v1-8fd8c746e0bd`)

Ball-by-ball data from [Cricsheet](https://cricsheet.org) (ODC-By). Full numbers, versions and
configuration are in `metrics.json`.

## Summary

Both LightGBM models had lower log loss than all four historical-frequency baselines on 1,223
later matches, with 95% match-level bootstrap intervals wholly below zero. **The gains are
small.** This supports "better than frequency tables", not "able to tell what happens next".

## Data

| Split | Match dates | Matches | Deliveries | Wicket rate | Runs per delivery | Used for |
|-------|-------------|--------:|-----------:|------------:|------------------:|----------|
| Train | 2005-02 to 2024-12 | 7,955 | 1,874,566 | 5.39% | 1.268 | fitting LightGBM |
| Tune | 2025-01 to 2025-06 | 531 | 124,814 | 5.60% | 1.351 | early stopping |
| Calibrate | 2025-07 to 2025-12 | 524 | 122,854 | 5.64% | 1.274 | probability calibration |
| Test | 2026-01 to 2026-12-21 | 1,223 | 283,912 | 5.68% | 1.315 | evaluation |

- Source archive SHA-256 `ac596097…8130b8`, schema version 2, feature version 1.
- 2,406,146 of 2,534,037 men's T20 deliveries are eligible. Excluded: D/L or VJD, awarded and
  no-result matches, shortened overs or chase, and super overs. They still count towards player,
  venue and league history.
- Runs classes are 0, 1, 2, 3, 4, 5 and 6+ (all runs off the delivery, extras included). On test:
  36.4%, 40.3%, 6.5%, 0.36%, 10.7%, 0.21%, 5.5%.
- Wicket: a dismissal on the delivery, including run outs; retirements and timed out excluded.
- No resampling or class weights, so probabilities stay on the true scale.

Baselines are frequency tables fitted on **all** matches before 2026 (more data than LightGBM was
fitted on): overall; by innings and over; also by wickets down; and the last over only on
2024–2025 data.

## Wicket probability (test)

| Model | Log loss | Brier | ROC AUC | PR AUC | ECE |
|-------|---------:|------:|--------:|-------:|----:|
| Global frequency | 0.21816 | 0.05359 | 0.500 | 0.057 | 0.0027 |
| Innings, over | 0.21495 | 0.05317 | 0.585 | 0.083 | 0.0031 |
| Innings, over, wickets | 0.21483 | 0.05315 | 0.587 | 0.085 | 0.0030 |
| Same, 2024–2025 only | 0.21481 | 0.05315 | 0.586 | 0.085 | 0.0012 |
| LightGBM, raw | 0.21279 | 0.05291 | 0.619 | 0.095 | 0.0009 |
| **LightGBM, calibrated** | **0.21277** | **0.05291** | **0.619** | **0.095** | **0.0012** |

Calibrated model minus the strongest baseline: log loss −0.00204 (95% interval −0.00227 to
−0.00181), about 1% lower. Brier skill against the wickets baseline is 0.45%. PR AUC 0.095
compares with a base rate of 0.057.

## Runs (test)

| Model | Log loss | Brier | Ranked prob. score | RMSE | MAE | Mean predicted (observed 1.315) |
|-------|---------:|------:|-------------------:|-----:|----:|------:|
| Global frequency | 1.3458 | 0.6867 | 0.7942 | 1.651 | 1.188 | 1.274 |
| Innings, over | 1.3289 | 0.6779 | 0.7873 | 1.647 | 1.179 | 1.271 |
| Innings, over, wickets | 1.3201 | 0.6737 | 0.7799 | 1.636 | **1.162** | 1.255 |
| Same, 2024–2025 only | 1.3197 | 0.6738 | 0.7797 | 1.635 | 1.176 | 1.286 |
| LightGBM, raw | 1.2947 | 0.6630 | 0.7623 | 1.610 | 1.179 | 1.307 |
| **LightGBM, calibrated** | **1.2947** | **0.6630** | **0.7624** | **1.611** | 1.176 | 1.303 |

Calibrated model minus the strongest baseline: log loss −0.0250 (−0.0263 to −0.0236), about 1.9%
lower. **On MAE the model is not better** than the wickets baseline. The models were not fitted to
minimise absolute error.

## Calibration

Fitted on the calibrate split only: Platt scaling for wickets; temperature plus per-class bias
for runs. See `reliability_*.png`.

**Calibration made little difference.** The raw models were already close to calibrated. On test
it changed wicket log loss from 0.21279 to 0.21277 and slightly raised wicket ECE; for runs it
slightly worsened log loss, mean predicted runs and the 2 and 4 class ECE. The calibrated output
is still the declared model, because that choice was made before seeing test results.

## Where it holds

The model beats the strongest baseline's mean log loss in first innings and chases, and in
international and club matches (no separate intervals were computed for these slices).

## Checks on the real data

- Features for 12 random test deliveries, rebuilt from data cut off at that delivery, were
  identical to the training features.
- A second training run from scratch gave identical metrics, calibrators, SHAP values and model
  files (same machine and library versions).

## Explanations

`shap_*.png` show mean absolute SHAP values (LightGBM's exact TreeSHAP) on 20,000 test
deliveries. Wicket: balls bowled, the batter's historical dismissal rate, required rate, the
batter's experience and balls faced. Runs: score, balls bowled, the batter's runs so far and
historical boundary rate. These describe the **uncalibrated model's** behaviour, not causes.

## Limitations

- Men's T20 only, uninterrupted 20-over matches. Exclusion uses whether a match was later
  interrupted, so performance in such matches is unknown.
- No information about delivery type, line, length, field, pitch or weather.
- A player's history covers only Cricsheet men's T20 matches; new players fall back to the
  league average.
- History features keep updating through the test year (using earlier days only) while the model
  and baselines are frozen at 2025. Some of the gain may come from that fresher information.
- One test period and one configuration. No hyperparameter search.
- Intervals reflect which matches were sampled, not training randomness or future drift.
- Single-delivery inference rebuilds history on every call: about 58 seconds per delivery on the
  development laptop, too slow for interactive use.
