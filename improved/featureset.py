"""The model inputs shared by train_gbm.py and train_mlp.py (all leak-free)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from common import SEED

CAT = ["BOROUGH", "NEIGHBORHOOD", "ZIP CODE", "CLASS_CODE", "BUILDING CLASS AT TIME OF SALE",
       "TAX CLASS AT TIME OF SALE", "PROPERTY_GROUP"]
NUM = ["BLOCK", "LOT", "RESIDENTIAL UNITS", "COMMERCIAL UNITS", "TOTAL UNITS", "GSF_CLEAN", "LSF_CLEAN",
       "YEAR_BUILT_CLEAN", "PROPERTY_AGE_CLEAN", "SALE_YEAR", "SALE_MONTH", "SALE_DAY_OF_YEAR",
       "COMMERCIAL_RATIO", "IS_UNIT", "PREV_LOG_PRICE", "YEARS_SINCE_PREV", "PREV_SALE_YEAR", "N_PREV_SALES",
       "NBH_MED_12M", "NBH_MED_12M_N", "BORO_MED_3M", "BORO_MED_3M_N", "CITY_MED_3M"]
TE = {"NEIGHBORHOOD": "NBH_TE", "ZIP CODE": "ZIP_TE", "CLASS_CODE": "CLASS_TE",
      "BUILDING CLASS AT TIME OF SALE": "BCLASS_TE"}
COLS = CAT + NUM + list(TE.values())


def add_target_encodings(train, others, m=20):
    """Smoothed mean log price per category: out-of-fold for training rows, full-train for the rest."""
    g = train["LOG_PRICE"].mean()
    y = train["LOG_PRICE"].values
    for src, new in TE.items():
        keys = train[src].astype(str).values

        def enc(k, v):
            s = pd.DataFrame({"k": k, "y": v}).groupby("k")["y"].agg(["sum", "count"])
            return (s["sum"] + m * g) / (s["count"] + m)

        oof = np.full(len(train), g)
        for a, b in KFold(5, shuffle=True, random_state=SEED).split(train):
            oof[b] = pd.Series(keys[b]).map(enc(keys[a], y[a])).fillna(g).values
        train[new] = oof
        e = enc(keys, y)
        for o in others:
            o[new] = o[src].astype(str).map(e).fillna(g).values


def frames(train, others):
    """Model matrices with pandas categoricals (categories fixed by the training rows)."""
    train, others = train.copy(), [o.copy() for o in others]
    add_target_encodings(train, others)
    for c in CAT:
        cats = pd.Index(sorted(train[c].astype(str).unique()))
        for f in [train] + others:
            f[c] = pd.Categorical(f[c].astype(str), categories=cats)
    return train[COLS], [o[COLS] for o in others]


def to_cb(X):
    """CatBoost wants category columns as plain strings."""
    X = X.copy()
    for c in CAT:
        X[c] = X[c].astype(str)
    return X
