#!/usr/bin/env python3
"""
Leak-free XGBoost retrain.

The original feature set (data/processed/feature_engineered.csv) contains
columns computed from the target, SALE PRICE:

  * PRICE_PER_SQFT, PRICE_PER_UNIT          -> SALE PRICE / size
  * PRICE_VS_NEIGHBORHOOD / BOROUGH / ZIP    -> (SALE PRICE - avg) / avg
  * IS_UNDERVALUED                           -> SALE PRICE < neighborhood avg
  * *_AVG_PRICE (4 columns)                  -> averages over ALL years,
                                                including the 2022/2023
                                                validation and test sales

With these, the model can reconstruct the price it is asked to predict, which
is why every model in the project reported R^2 of 0.99+.

This script:
  1. Reproduces the original setup (all 31 features) as a sanity check.
  2. Drops every price-derived column and replaces the four location/class
     averages with target encodings fitted on training years only
     (out-of-fold for training rows), then retrains.
  3. Compares against a naive baseline (training-period neighborhood median).

Split is unchanged: train <= 2021, validation 2022, test 2023.
Writes results/timings/xgboost_no_leakage.json.
"""

import json
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder

DATA = "data/processed/feature_engineered.csv"
OUT = "results/timings/xgboost_no_leakage.json"
SEED = 42

EXCLUDE = ["SALE DATE", "ADDRESS", "APARTMENT NUMBER", "SALE PRICE",
           "BUILDING CLASS AT PRESENT", "BUILDING CLASS AT TIME OF SALE",
           "TAX CLASS AT PRESENT", "TAX CLASS AT TIME OF SALE"]
CATS = ["BOROUGH", "NEIGHBORHOOD", "BUILDING CLASS CATEGORY",
        "ZIP CODE", "BLOCK", "LOT", "EASE-MENT"]
LEAKY = ["PRICE_PER_SQFT", "PRICE_PER_UNIT",
         "PRICE_VS_NEIGHBORHOOD", "PRICE_VS_BOROUGH", "PRICE_VS_ZIP",
         "IS_UNDERVALUED",
         "BOROUGH_AVG_PRICE", "NEIGHBORHOOD_AVG_PRICE",
         "ZIP_AVG_PRICE", "BUILDING_CLASS_AVG_PRICE"]
# Train-only replacements for the four *_AVG_PRICE columns
TE_COLS = {"BOROUGH": "BOROUGH_TE", "NEIGHBORHOOD": "NEIGHBORHOOD_TE",
           "ZIP CODE": "ZIP_TE", "BUILDING CLASS CATEGORY": "BUILDING_CLASS_TE"}

BASE_PARAMS = dict(objective="reg:squarederror", tree_method="hist",
                   max_depth=6, learning_rate=0.1, n_estimators=100,
                   subsample=0.8, colsample_bytree=0.8,
                   random_state=SEED, n_jobs=-1)
# Best parameters found by the project's GPU GridSearchCV (xgboost_hpo_gpu.json)
HPO_PARAMS = dict(BASE_PARAMS, max_depth=9, min_child_weight=5)


def metrics(y, p):
    ape = np.abs(p - y) / y
    return {"mae": float(mean_absolute_error(y, p)),
            "median_ae": float(np.median(np.abs(p - y))),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p)),
            "median_ape_pct": float(np.median(ape) * 100),
            "within_20pct": float(np.mean(ape <= 0.20) * 100)}


def label_encode(train, others, cols):
    for col in cols:
        le = LabelEncoder()
        train[col] = le.fit_transform(train[col].astype(str))
        cmap = {c: i for i, c in enumerate(le.classes_)}
        for df in others:
            df[col] = df[col].astype(str).map(lambda x: cmap.get(x, 0))


def target_encode(train, others, col, new_col, y_log, m=20):
    """Smoothed mean of log(price). Out-of-fold for train rows; full-train
    statistics for validation/test rows. Unseen categories get the global mean."""
    g = y_log.mean()

    def enc(keys, vals):
        s = pd.DataFrame({"k": keys, "y": vals}).groupby("k")["y"].agg(["sum", "count"])
        return (s["sum"] + m * g) / (s["count"] + m)

    oof = np.full(len(train), g)
    for tr_idx, va_idx in KFold(5, shuffle=True, random_state=SEED).split(train):
        e = enc(train[col].values[tr_idx], y_log[tr_idx])
        oof[va_idx] = pd.Series(train[col].values[va_idx]).map(e).fillna(g).values
    train[new_col] = oof
    e = enc(train[col].values, y_log)
    for df in others:
        df[new_col] = df[col].map(e).fillna(g).values


def fit_eval(name, params, Xtr, ytr, Xva, yva, Xte, yte, log_target=False):
    t0 = time.time()
    model = xgb.XGBRegressor(**params)
    model.fit(Xtr, np.log(ytr) if log_target else ytr, verbose=False)
    fit_s = time.time() - t0
    inv = np.exp if log_target else (lambda a: a)
    pva, pte = inv(model.predict(Xva)), inv(model.predict(Xte))
    res = {"name": name, "n_features": Xtr.shape[1], "log_target": log_target,
           "fit_seconds_local": round(fit_s, 2),
           "val": metrics(yva, pva), "test": metrics(yte, pte)}
    print(f"  {name:<44} test R2={res['test']['r2']:.4f}  "
          f"MAE=${res['test']['mae']:,.0f}  medAPE={res['test']['median_ape_pct']:.1f}%  "
          f"({fit_s:.1f}s)")
    return res, model, pte


def main():
    print("Loading", DATA)
    df = pd.read_csv(DATA, low_memory=False)
    df.columns = df.columns.str.strip()
    for c in ["NEIGHBORHOOD", "BUILDING CLASS CATEGORY"]:
        df[c] = df[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

    train = df[df["SALE_YEAR"] <= 2021].copy()
    val = df[df["SALE_YEAR"] == 2022].copy()
    test = df[df["SALE_YEAR"] == 2023].copy()
    print(f"Train {len(train):,} | Val {len(val):,} | Test {len(test):,}")
    ytr, yva, yte = (d["SALE PRICE"].values.astype(float) for d in (train, val, test))

    # Naive baseline: median training-period price of the neighborhood
    nb_med = train.groupby("NEIGHBORHOOD")["SALE PRICE"].median()
    base_te = test["NEIGHBORHOOD"].map(nb_med).fillna(np.median(ytr)).values
    base_va = val["NEIGHBORHOOD"].map(nb_med).fillna(np.median(ytr)).values
    results = [{"name": "Baseline: neighborhood median (train years)",
                "val": metrics(yva, base_va), "test": metrics(yte, base_te)}]
    print(f"  {'Baseline: neighborhood median':<44} test R2={results[0]['test']['r2']:.4f}  "
          f"MAE=${results[0]['test']['mae']:,.0f}")

    # Target encodings must be computed before label encoding replaces the strings
    y_log = np.log(ytr)
    for src, new in TE_COLS.items():
        target_encode(train, [val, test], src, new, y_log)

    label_encode(train, [val, test], CATS)

    orig_feats = [c for c in df.columns if c not in EXCLUDE]
    clean_feats = [c for c in orig_feats if c not in LEAKY] + list(TE_COLS.values())
    assert not set(LEAKY) & set(clean_feats)

    def X(d, cols):
        return d[cols].apply(pd.to_numeric, errors="coerce").astype("float32")

    runs = [
        ("Original features (with leakage)", BASE_PARAMS, orig_feats, False),
        ("Leak-free, original parameters", BASE_PARAMS, clean_feats, False),
        ("Leak-free, tuned parameters", HPO_PARAMS, clean_feats, False),
        ("Leak-free, tuned parameters, log-price target", HPO_PARAMS, clean_feats, True),
    ]
    best = None
    for name, params, cols, log_t in runs:
        res, model, pte = fit_eval(name, params, X(train, cols), ytr, X(val, cols), yva,
                                   X(test, cols), yte, log_target=log_t)
        results.append(res)
        if name.startswith("Leak-free") and (best is None or res["val"]["mae"] < best[0]["val"]["mae"]):
            best = (res, model, pte, cols)

    # Details for the best leak-free model (chosen on validation MAE, not test)
    res, model, pte, cols = best
    gain = model.get_booster().get_score(importance_type="gain")
    imp = sorted(((cols[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k, v)
                  for k, v in gain.items()), key=lambda t: -t[1])
    total = sum(v for _, v in imp)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(yte), size=1500, replace=False)
    boro_names = {1: "Manhattan", 2: "Bronx", 3: "Brooklyn", 4: "Queens", 5: "Staten Island"}
    raw_boro = df.loc[df["SALE_YEAR"] == 2023, "BOROUGH"].astype(int).values
    by_boro = []
    for b, nm in boro_names.items():
        mask = raw_boro == b
        by_boro.append({"borough": nm, "n": int(mask.sum()),
                        "median_ape_pct": float(np.median(np.abs(pte[mask] - yte[mask]) / yte[mask]) * 100),
                        "mae": float(mean_absolute_error(yte[mask], pte[mask]))})

    out = {
        "description": "XGBoost retrained without target leakage. Split: train <= 2021, "
                       "validation 2022, test 2023. Prices filtered to $100K-$20M in Phase 1.",
        "xgboost_version": xgb.__version__,
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "leaky_features_removed": LEAKY,
        "target_encodings_added": list(TE_COLS.values()),
        "clean_features": clean_feats,
        "results": results,
        "best_leak_free": res["name"],
        "best_feature_importance_gain_pct": [
            {"feature": f, "pct": round(100 * v / total, 2)} for f, v in imp[:12]],
        "best_error_by_borough": by_boro,
        "best_test_sample": {"actual": yte[idx].round(0).tolist(),
                             "predicted": pte[idx].round(0).tolist()},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print("Best leak-free model (by validation MAE):", res["name"])
    print("Saved", OUT)


if __name__ == "__main__":
    main()
