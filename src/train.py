"""Spotter freight-rate ML assessment: train, validate (time-based), predict.

Reproducible (seeded). Run from project root:
    python src/train.py
Expects data/train_test.csv, data/validation.csv, data/december_chart_inputs.csv
Writes validation_predictions.csv, fills data/december_chart_inputs.csv,
and saves outputs/metrics.json + outputs/feature_importance.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]


# ---------------------------------------------------------------- cleaning
def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    for c in ["distance", "weight", "market_index", "quote_signal",
              "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Non-positive weight is physically impossible (292 train rows, values look
    # like sign-flipped real weights). Treat as missing, keep a flag, let the
    # model handle NaN rather than guessing the sign back.
    df["weight_missing"] = (df["weight"].isna() | (df["weight"] <= 0)).astype(int)
    df.loc[df["weight"] <= 0, "weight"] = np.nan
    df["market_missing"] = df["market_index"].isna().astype(int)
    return df


def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.8
    p = np.radians
    h = (np.sin(p(lat2 - lat1) / 2) ** 2
         + np.cos(p(lat1)) * np.cos(p(lat2)) * np.sin(p(lon2 - lon1) / 2) ** 2)
    return 2 * r * np.arcsin(np.sqrt(h.clip(0, 1)))


# ------------------------------------------------- leakage-safe city encoding
class CityEncoder:
    """Smoothed target encoding of log(rate-per-mile) per city + frequencies.

    Fit ONLY on the training slice it is given. For training rows themselves,
    out-of-fold encodings are used so a row never sees its own target.
    Unseen cities (8 appear first in validation) get the global mean.
    """

    def __init__(self, smoothing: float = 20.0):
        self.m = smoothing

    def fit(self, df: pd.DataFrame) -> "CityEncoder":
        log_rpm = np.log(df["posted_rate"] / df["distance"])
        self.global_mean_ = float(log_rpm.mean())
        self.maps_, self.freq_ = {}, {}
        for col in ["pickup", "delivery"]:
            g = log_rpm.groupby(df[col])
            stats = pd.DataFrame({"mean": g.mean(), "n": g.size()})
            smooth = (stats["n"] * stats["mean"] + self.m * self.global_mean_) / (stats["n"] + self.m)
            self.maps_[col] = smooth.to_dict()
            self.freq_[col] = np.log1p(stats["n"]).to_dict()
        lane = df.groupby(["pickup", "delivery"]).size()
        self.lane_freq_ = np.log1p(lane).to_dict()
        # City coordinates (one fixed pair per city in the data) so December
        # rows, which lack lat/lon, can be filled from train.
        self.coords_ = {}
        for col, la, lo in [("pickup", "pickup_lat", "pickup_lon"),
                            ("delivery", "delivery_lat", "delivery_lon")]:
            sub = df.dropna(subset=[la, lo]).groupby(col)[[la, lo]].first()
            for city, row in sub.iterrows():
                self.coords_.setdefault(city, (float(row[la]), float(row[lo])))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, la, lo in [("pickup", "pickup_lat", "pickup_lon"),
                            ("delivery", "delivery_lat", "delivery_lon")]:
            df[f"{col}_te"] = df[col].map(self.maps_[col]).fillna(self.global_mean_)
            df[f"{col}_freq"] = df[col].map(self.freq_[col]).fillna(0.0)
            fill = df[col].map(self.coords_)
            df[la] = df[la].fillna(fill.map(lambda t: t[0] if isinstance(t, tuple) else np.nan))
            df[lo] = df[lo].fillna(fill.map(lambda t: t[1] if isinstance(t, tuple) else np.nan))
        df["lane_freq"] = [self.lane_freq_.get((p, d), 0.0)
                           for p, d in zip(df["pickup"], df["delivery"])]
        return df

    def oof_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Out-of-fold encodings for training rows (no self-leakage)."""
        parts = []
        kf = KFold(5, shuffle=True, random_state=SEED)
        for tr_idx, te_idx in kf.split(df):
            enc = CityEncoder(self.m).fit(df.iloc[tr_idx])
            parts.append(enc.transform(df.iloc[te_idx]))
        return pd.concat(parts).sort_index()


# ---------------------------------------------------------------- features
FEATURES = [
    "distance", "log_distance", "weight", "weight_missing", "market_index",
    "market_missing", "quote_signal", "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon", "haversine", "dist_ratio",
    "lat_diff", "lon_diff", "days_since_start", "month", "day", "dow",
    "dow_sin", "dow_cos", "is_weekend", "weekofyear",
    "pickup_te", "delivery_te", "pickup_freq", "delivery_freq", "lane_freq",
] + [f"equip_{e}" for e in EQUIPMENT]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_distance"] = np.log(df["distance"])
    df["haversine"] = haversine_miles(df["pickup_lat"], df["pickup_lon"],
                                      df["delivery_lat"], df["delivery_lon"])
    df["dist_ratio"] = df["distance"] / df["haversine"].replace(0, np.nan)
    df["lat_diff"] = df["delivery_lat"] - df["pickup_lat"]
    df["lon_diff"] = df["delivery_lon"] - df["pickup_lon"]
    df["days_since_start"] = (df["date"] - pd.Timestamp("2025-01-01")).dt.days
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dow"] = df["date"].dt.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    for e in EQUIPMENT:
        df[f"equip_{e}"] = (df["equipment"] == e).astype(int)
    return df


def prepare(train_slice, *others):
    """OOF-encode train slice; encode others with encoder fit on train slice."""
    enc = CityEncoder().fit(train_slice)
    train_enc = add_features(enc.oof_transform(train_slice))
    rest = [add_features(enc.transform(o)) for o in others]
    return train_enc, rest


# ------------------------------------------------------------------ models
def metrics(y, pred) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return {
        "MAE": float(np.mean(np.abs(y - pred))),
        "RMSE": float(np.sqrt(np.mean((y - pred) ** 2))),
        "MAPE_%": float(np.mean(np.abs(y - pred) / y) * 100),
    }


def lgbm_model() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=2000, learning_rate=0.03, num_leaves=63,
        min_child_samples=40, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
        n_jobs=-1, verbose=-1,
    )


def clip_rate(pred, distance):
    """Sanity bounds: rate-per-mile within a wide plausible band."""
    return np.clip(pred, 0.9 * distance, 5.0 * distance)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train = clean(pd.read_csv(DATA / "train_test.csv"))
    valid = clean(pd.read_csv(DATA / "validation.csv"))
    december = clean(pd.read_csv(DATA / "december_chart_inputs.csv"))

    # Drop extreme rate-per-mile outliers from TRAINING only (likely data
    # errors: median $2.15/mi, max $14.13/mi). Never drop scoring rows.
    rpm = train["posted_rate"] / train["distance"]
    keep = rpm.between(0.8, 5.0)
    print(f"train rows {len(train)}, dropped rpm outliers {(~keep).sum()}")
    train = train[keep].reset_index(drop=True)

    # ---- time-based validation: train Jan-Sep, validate Oct 2025 ----
    tr = train[train["date"] < "2025-10-01"].reset_index(drop=True)
    oct_ = train[train["date"] >= "2025-10-01"].reset_index(drop=True)
    print(f"Jan-Sep {len(tr)} rows, Oct {len(oct_)} rows")
    tr_f, [oct_f] = prepare(tr, oct_)

    results = {}

    # Baseline 1: median rate-per-mile (Jan-Sep) x distance
    med_rpm = float((tr["posted_rate"] / tr["distance"]).median())
    results["baseline_median_rpm"] = metrics(oct_["posted_rate"], med_rpm * oct_["distance"])

    # Baseline 2: Ridge on numeric features + equipment one-hot
    ridge_feats = ["log_distance", "weight", "market_index", "quote_signal",
                   "days_since_start", "dow_sin", "dow_cos", "pickup_te", "delivery_te"]
    ridge = make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ridge_feats),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["equipment"]),
        ]),
        Ridge(alpha=1.0),
    )
    ridge.fit(tr_f, np.log(tr_f["posted_rate"]))
    results["baseline_ridge_log_rate"] = metrics(
        oct_["posted_rate"], np.exp(ridge.predict(oct_f)))

    # Candidate A: LightGBM on log(rate)
    model_a = lgbm_model()
    model_a.fit(tr_f[FEATURES], np.log(tr_f["posted_rate"]),
                eval_set=[(oct_f[FEATURES], np.log(oct_["posted_rate"]))],
                callbacks=[lgb.early_stopping(100, verbose=False)])
    pred_a = clip_rate(np.exp(model_a.predict(oct_f[FEATURES])), oct_["distance"].values)
    results["lgbm_log_rate"] = metrics(oct_["posted_rate"], pred_a)

    # Candidate B: LightGBM on log(rate-per-mile), rate = rpm x distance
    model_b = lgbm_model()
    model_b.fit(tr_f[FEATURES], np.log(tr_f["posted_rate"] / tr_f["distance"]),
                eval_set=[(oct_f[FEATURES], np.log(oct_["posted_rate"] / oct_["distance"]))],
                callbacks=[lgb.early_stopping(100, verbose=False)])
    pred_b = clip_rate(np.exp(model_b.predict(oct_f[FEATURES])) * oct_["distance"].values,
                       oct_["distance"].values)
    results["lgbm_log_rpm"] = metrics(oct_["posted_rate"], pred_b)

    for name, m in results.items():
        print(f"{name:28s} MAE {m['MAE']:8.2f}  RMSE {m['RMSE']:8.2f}  MAPE {m['MAPE_%']:6.2f}%")

    best_name = min(["lgbm_log_rate", "lgbm_log_rpm"], key=lambda k: results[k]["MAE"])
    best_iter = (model_a if best_name == "lgbm_log_rate" else model_b).best_iteration_
    print(f"chosen target: {best_name} (best_iter={best_iter})")

    # 5-seed ensemble of the chosen target: reduces variance from row/feature
    # subsampling. First measure it honestly on October, then refit on all data.
    seeds = [42, 7, 123, 2025, 99]

    def target_y(df_f):
        return (np.log(df_f["posted_rate"]) if best_name == "lgbm_log_rate"
                else np.log(df_f["posted_rate"] / df_f["distance"]))

    def to_rate(raw_log, df_f):
        raw = np.exp(raw_log)
        rate = raw if best_name == "lgbm_log_rate" else raw * df_f["distance"].values
        return clip_rate(rate, df_f["distance"].values)

    oct_preds = []
    for s in seeds:
        m = lgbm_model(); m.set_params(random_state=s)
        m.fit(tr_f[FEATURES], target_y(tr_f),
              eval_set=[(oct_f[FEATURES], target_y(oct_f.assign(posted_rate=oct_["posted_rate"])))],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        oct_preds.append(np.exp(m.predict(oct_f[FEATURES])))
    ens_raw = np.mean(oct_preds, axis=0)
    ens_rate = ens_raw if best_name == "lgbm_log_rate" else ens_raw * oct_["distance"].values
    results["lgbm_ensemble5_chosen"] = metrics(
        oct_["posted_rate"], clip_rate(ens_rate, oct_["distance"].values))
    m = results["lgbm_ensemble5_chosen"]
    print(f"{'lgbm_ensemble5_chosen':28s} MAE {m['MAE']:8.2f}  RMSE {m['RMSE']:8.2f}  MAPE {m['MAPE_%']:6.2f}%")

    # ---- final model: retrain ensemble on ALL train data (Jan-Oct) ----
    full_f, [valid_f, dec_f] = prepare(train, valid, december)
    finals = []
    for s in seeds:
        m = lgbm_model()
        m.set_params(random_state=s, n_estimators=int(best_iter * 1.1) + 10)
        m.fit(full_f[FEATURES], target_y(full_f))
        finals.append(m)

    def predict(df_f):
        raw = np.mean([np.exp(m.predict(df_f[FEATURES])) for m in finals], axis=0)
        rate = raw if best_name == "lgbm_log_rate" else raw * df_f["distance"].values
        return clip_rate(rate, df_f["distance"].values)

    valid_pred = predict(valid_f)
    out = pd.DataFrame({"load_id": valid["load_id"],
                        "predicted_rate": np.round(valid_pred, 2)})
    out = out.sort_values("load_id").reset_index(drop=True)
    assert len(out) == 12000 and out["predicted_rate"].gt(0).all()
    assert out["load_id"].iloc[0] == "TE-000001" and out["load_id"].iloc[-1] == "TE-012000"
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"validation_predictions.csv: {len(out)} rows, "
          f"rate min {out.predicted_rate.min():.2f} median {out.predicted_rate.median():.2f} "
          f"max {out.predicted_rate.max():.2f}")

    dec_pred = predict(dec_f)
    december_out = pd.read_csv(DATA / "december_chart_inputs.csv")
    december_out["predicted_rate"] = np.round(dec_pred, 2)
    december_out.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print(f"December predictions: min {dec_pred.min():.2f} max {dec_pred.max():.2f}")
    print(december_out.to_string(index=False))

    importance = (pd.DataFrame({"feature": FEATURES,
                                "importance": finals[0].feature_importances_})
                  .sort_values("importance", ascending=False))
    importance.to_csv(OUT / "feature_importance.csv", index=False)
    print(importance.head(15).to_string(index=False))

    summary = {
        "october_validation": results,
        "chosen_target": best_name,
        "best_iteration_oct": int(best_iter),
        "median_rpm_jan_sep": med_rpm,
        "validation_pred_stats": {
            "min": float(out.predicted_rate.min()),
            "median": float(out.predicted_rate.median()),
            "mean": float(out.predicted_rate.mean()),
            "max": float(out.predicted_rate.max()),
        },
        "december_pred_stats": {
            "min": float(dec_pred.min()), "max": float(dec_pred.max()),
            "mean": float(dec_pred.mean()),
        },
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
