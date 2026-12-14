# Freight Rate Prediction — Assessment Report

## Data
- Train: 48,000 loads, 2025-01-01 to 2025-10-31, 64 pickup / 64 delivery cities, target `posted_rate` (median $2,031, mean $2,374).
- Scoring set: 12,000 loads, 2025-11-01 to 2025-12-31, 72 cities — 8 cities (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) never appear in train, so the model must handle unseen cities gracefully.
- Equipment: Dry Van 27,202 / Reefer 12,045 / Flatbed 8,753 in train. Median rate-per-mile by equipment: Dry Van $2.05, Reefer $2.31, Flatbed $2.22.
- Distance dominates price (correlation with rate ≈ 0.91), but rate-per-mile falls with distance: median $2.75/mi under 250 mi vs $1.91/mi over 2,000 mi — short hauls carry fixed costs. This is why log-distance and a log target help.

## EDA findings
- Median rate-per-mile is fairly stable month to month ($2.03–$2.25), peaking mid-year; market_index follows a similar seasonal arc (monthly mean 0.89–1.30).
- Day-of-week effect is small (median $2.13–$2.17/mi).
- Weight, market_index and quote_signal each correlate weakly with rate-per-mile alone (r ≈ 0.05–0.08) but matter jointly in the model (quote_signal and market_index rank among top split features).
- Coordinates are reliable: every city has exactly one lat/lon pair across train+validation, and road distance / straight-line (haversine) distance is a tight 1.14–1.27 (5th–95th percentile), so lat/lon and haversine features are safe. December rows lack coordinates; they are filled from the train city→coordinate map (Lexington and Fort Wayne both appear in train).

## Data-quality issues and handling
| Issue | Count | Handling |
|---|---|---|
| Missing weight | 300 train / 165 validation | Kept as NaN + `weight_missing` flag; LightGBM routes NaN natively |
| Non-positive weight (down to −47,500 lb) | 292 train / 145 validation | Physically impossible; treated as missing + flag rather than guessing sign-flip |
| Missing market_index | 374 train / 249 validation | NaN + `market_missing` flag |
| Rate-per-mile outliers (median $2.15, p99 $3.18, max $14.13) | 583 train rows outside $0.80–$5.00/mi | Dropped from training only; scoring rows are never dropped, predictions are sanity-clipped to $0.90–$5.00/mi |
| Unseen cities in validation | 8 cities | Target encoding falls back to global mean; coordinates still available |
| December inputs missing market_index/quote_signal/coords | 31 rows | Coords filled from train map; market/quote left NaN (model handles) |

## Validation approach
The scoring period (Nov–Dec) is strictly after train (Jan–Oct), so validation mimics deployment: **train Jan–Sep 2025 (42,634 rows after outlier removal), validate Oct 2025 (4,783 rows)**. A random split would leak future market conditions and overstate accuracy. All encoders (city target encoding, frequencies, coordinate map) are fit on the training slice only; training rows use out-of-fold encodings so a row never sees its own target.

## Model reasoning
Gradient-boosted trees (LightGBM) suit tabular data with non-linear distance effects and native NaN handling. Features: distance + log-distance, weight, equipment one-hot, market_index, quote_signal, lat/lon + haversine + distance ratio, date features (days since start, month, day, day-of-week sin/cos, weekend, week), smoothed city target encodings (log rate-per-mile, smoothing 20), city/lane frequencies, missingness flags. Two target formulations were compared on October; log(rate) beat log(rate-per-mile), so it was chosen. Final model: 5-seed ensemble (variance reduction), retrained on all Jan–Oct data with iteration count from October early stopping (+10%).

## October 2025 results
| Model | MAE ($) | RMSE ($) | MAPE |
|---|---|---|---|
| Baseline: median rate-per-mile × distance | 197.94 | 294.50 | 9.28% |
| Baseline: Ridge on log(rate) | 56.32 | 110.47 | 3.00% |
| LightGBM log(rate-per-mile) | 54.37 | 116.61 | 2.42% |
| LightGBM log(rate) | 50.05 | 109.75 | 2.34% |
| **LightGBM log(rate), 5-seed ensemble (final)** | **49.99** | **109.70** | **2.33%** |

## Predictions
- Validation: 12,000 predictions, min $204.78, median $2,029.12, mean $2,355.16, max $6,649.47 — consistent with train rate distribution.
- December fixed lane (Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb): $861.04–$866.71 across the month (≈$2.40/mi, plausible for a short haul), with only small day-to-day variation since only the date changes and market/quote inputs are absent.

![December chart](scorer_results/candidate_december.png)

## Limitations
Tree models cannot extrapolate date/market trends beyond October, so Nov–Dec drift is captured only through market_index/quote_signal inputs. Unseen-city lanes rely on coordinates/distance rather than learned city effects.
