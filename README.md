# Freight Rate Prediction — Spotter ML Assessment

Predicts `posted_rate` for freight loads from lane, distance, equipment,
weight, date, market index and quote signal.

## Approach in one paragraph

Time-based validation (train Jan–Sep 2025, validate Oct 2025, matching the
Nov–Dec scoring period being in the future). LightGBM gradient boosting on
`log(posted_rate)`, chosen over `log(rate-per-mile)` and two baselines by
October MAE. Final model is a 5-seed ensemble retrained on all Jan–Oct data.
City effects use smoothed target encoding computed out-of-fold / train-only
(no leakage); unseen validation cities fall back to the global mean.

October 2025 validation: **MAE $49.99, RMSE $109.70, MAPE 2.33%**
(median rate-per-mile baseline: MAE $197.94, MAPE 9.28%).

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Place the assessment files in data/ :
#   data/train_test.csv  data/validation.csv  data/december_chart_inputs.csv
python src/train.py
python score.py --predictions validation_predictions.csv \
                --december-predictions data/december_chart_inputs.csv
python src/make_report.py   # regenerates report.pdf
```

Outputs: `validation_predictions.csv` (12,000 rows), filled
`data/december_chart_inputs.csv`, `scorer_results/candidate_december.png`,
`outputs/metrics.json`, `outputs/feature_importance.csv`.

See `report.md` / `report.pdf` for EDA, data-quality handling and reasoning.
