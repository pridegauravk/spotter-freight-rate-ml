# Learning Notes — Spotter Freight-Rate Project (simple English)

Read this before the Loom. Every concept below is used in `src/train.py`.

## 1. Regression
Predicting a **number** (freight rate in dollars), not a category.
Inputs (distance, weight, equipment…) are called **features**.
The answer we predict (`posted_rate`) is called the **target**.

## 2. Train / validation split — and why time-based
We hide some known answers, train on the rest, then check predictions on the
hidden part. That tells us real accuracy.
Here scoring data is Nov–Dec, train is Jan–Oct. So we validate the same way:
train Jan–Sep, test on Oct. A random split would mix future into training
and lie to us — in real life you never get future data.

## 3. Data leakage
Leakage = the model secretly sees the answer during training.
Example: encoding a city using the average rate *including the row itself*.
We avoid it with **out-of-fold encoding**: each row's city value is computed
from other rows only. Interviewers love asking this.

## 4. EDA + data cleaning
EDA = looking at data before modelling. We found:
- Missing weight (300 rows) and impossible negative weight (292 rows)
- Missing market_index (374 rows)
- Crazy rates: median $2.15/mile but max $14.13/mile → outliers, removed
  from training only (never delete scoring rows — you must predict all)
- 8 cities in validation never seen in train → model needs a fallback

## 5. Feature engineering
Making useful inputs from raw columns:
- `log(distance)` — rate-per-mile drops on long trips, log captures that curve
- Date → day-of-week, month, weekend flag
- Lat/lon → haversine (straight-line miles), distance ratio
- City target encoding — each city's typical rate-per-mile, smoothed so
  rare cities don't get extreme values

## 6. Gradient boosting (LightGBM)
Many small decision trees, each one fixing the previous trees' errors.
Best standard choice for tabular (spreadsheet-like) data.
We predict `log(rate)` because errors are percentage-like: being $100 off
on a $500 load is worse than $100 off on a $5,000 load. Log makes the model
care about relative error. We tested log(rate-per-mile) too — log(rate) won
on October, so we kept it. **Choosing by validation, not by guess.**
5-seed ensemble = train 5 copies with different randomness, average them.
More stable predictions.

## 7. Metrics
- **MAE** — average dollar error. Ours: ~$50 on October.
- **RMSE** — like MAE but punishes big errors extra. Ours: ~$110.
- **MAPE** — average percentage error. Ours: 2.33%.
Baseline (median $/mile × distance): MAE $198, MAPE 9.28%.
Our model is ~4x better than baseline. Always report a baseline — without
it, a metric number means nothing.

## 8. Overfitting (know this word)
Model memorises training data, fails on new data. Defences we used:
early stopping on October, limited tree depth/leaves, row/feature
subsampling, smoothing in target encoding, ensemble averaging.

---

## Loom script outline (2–3 minutes, camera on)
1. **(0:00) Problem** — "Predict freight rate for 12,000 loads, Nov–Dec 2025,
   trained on Jan–Oct. December chart is one fixed lane, only date changes."
2. **(0:25) EDA** — distance drives price; rate-per-mile falls on long trips;
   Reefer costs more than Dry Van; 8 unseen cities in validation.
3. **(0:55) Data quality** — missing/negative weight, missing market index,
   $14/mile outliers; how each was handled (flags + NaN, drop train outliers
   only, clip predictions to sane band).
4. **(1:25) Split** — time-based Jan–Sep → Oct, why random split leaks;
   out-of-fold city encoding, no leakage.
5. **(1:55) Model** — LightGBM on log(rate), chosen vs log(rate-per-mile)
   and baselines by October MAE; 5-seed ensemble retrained on all data.
   Numbers: MAE $50 vs baseline $198, MAPE 2.33%.
6. **(2:25) Code walkthrough** — show `src/train.py` structure: clean →
   encode → features → validate → final train → predict; show scorer passing
   and December chart (~$861–867, flat because only date changes).
7. **(2:50) Close** — one limitation: trees can't extrapolate market trend
   beyond October.
