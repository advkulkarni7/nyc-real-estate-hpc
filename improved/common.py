"""Shared paths, splits, segments and metrics for the improved (leak-free) pipeline.

Pipeline (run in order from the project folder):
    python improved/download_valuations.py -> data/external/nyc_dof_valuation_fy2023/ (city valuations)
    python improved/clean.py      -> data/processed/sales_clean.parquet
    python improved/features.py   -> data/processed/features_v2.parquet
    python improved/train_gbm.py  -> results/improved/preds_gbm.parquet
    python improved/train_mlp.py  -> results/improved/preds_mlp.parquet
    python improved/evaluate.py   -> results/improved/final_results.json
    python improved/bootstrap.py  -> results/improved/bootstrap_2023.json (95% ranges)
    python improved/accuracy_text.py -> README accuracy section (shared wording)

Protocol: train on sales up to 2021, choose settings on 2022, refit on everything
up to 2022, then score 2023 once. Bulk deals (one price recorded against several
lots) are left out of training and reported separately.
"""
import json
import os

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def path(*parts):
    return os.path.join(ROOT, *parts)


SRC = path("data", "processed", "feature_engineered.csv")
CLEAN = path("data", "processed", "sales_clean.parquet")
FEATS = path("data", "processed", "features_v2.parquet")
VALUATION_DIR = path("data", "external", "nyc_dof_valuation_fy2023")
OUT = path("results", "improved")
MODELS = path("models", "improved")
os.makedirs(OUT, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

TRAIN_END, VAL_YEAR, TEST_YEAR = 2021, 2022, 2023
SEED = 42

# Columns built from SALE PRICE (or from averages that include the test years).
LEAKY = ["PRICE_PER_SQFT", "PRICE_PER_UNIT", "PRICE_VS_NEIGHBORHOOD", "PRICE_VS_BOROUGH",
         "PRICE_VS_ZIP", "IS_UNDERVALUED", "BOROUGH_AVG_PRICE", "NEIGHBORHOOD_AVG_PRICE",
         "ZIP_AVG_PRICE", "BUILDING_CLASS_AVG_PRICE"]

# Building-class category code (first two characters of BUILDING CLASS CATEGORY)
GROUPS = {"house": ["01", "02", "03"],
          "condo": ["04", "12", "13", "15", "16"],
          "coop": ["09", "10", "17"]}
SEGMENTS = {"One-family homes": ["01"], "Two-family homes": ["02"], "Three-family homes": ["03"],
            "Condo apartments": GROUPS["condo"], "Co-op apartments": GROUPS["coop"]}
BOROUGHS = {1: "Manhattan", 2: "Bronx", 3: "Brooklyn", 4: "Queens", 5: "Staten Island"}


def group_of(code):
    for g, codes in GROUPS.items():
        if code in codes:
            return g
    return "other"


def metrics(y, pred):
    """y and pred in dollars."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    ape = np.abs(pred - y) / y
    return {"n": int(len(y)),
            "r2": float(r2_score(y, pred)),
            "r2_log": float(r2_score(np.log(y), np.log(np.clip(pred, 1, None)))),
            "median_ape_pct": float(np.median(ape) * 100),
            "within10_pct": float(np.mean(ape <= 0.10) * 100),
            "within20_pct": float(np.mean(ape <= 0.20) * 100),
            "mae": float(mean_absolute_error(y, pred))}


def save_json(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=2)
    print("Saved", os.path.join("results", "improved", name))
