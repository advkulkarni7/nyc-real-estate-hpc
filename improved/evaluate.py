#!/usr/bin/env python3
"""Step 5: blend the models, add the city-valuation adjustment, score 2023 once.

All choices (blend weights, whether to use the valuation adjustment for each property
group) are made on 2022 data. 2023 is only used for the final scores.
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

from common import (BOROUGHS, FEATS, GROUPS, OUT, ROOT, SEED, SEGMENTS, TEST_YEAR, TRAIN_END, VAL_YEAR,
                    metrics, save_json)

sys.path.insert(0, ROOT)
from retrain_no_leakage import label_encode, target_encode  # noqa: E402

df = pd.read_parquet(FEATS)
df["ROW_ID"] = np.arange(len(df))
preds = pd.read_parquet(f"{OUT}/preds_gbm.parquet").merge(
    pd.read_parquet(f"{OUT}/preds_mlp.parquet"), on=["ROW_ID", "split"])
MODELS = ["xgb", "lgb", "cb", "mlp"]
NAMES = {"xgb": "XGBoost (laptop GPU)", "lgb": "LightGBM", "cb": "CatBoost", "mlp": "PyTorch network (laptop GPU)"}
d = preds.merge(df, on="ROW_ID", how="left")
val, test = d[d.split == "val"].copy(), d[d.split == "test"].copy()
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))

# ---------------- blend weights (2022 validation) ----------------
best = None
steps = np.arange(0, 1.0001, 0.05)
for w in itertools.product(steps, repeat=len(MODELS) - 1):
    if sum(w) > 1 + 1e-9:
        continue
    ws = np.array(list(w) + [1 - sum(w)])
    r = rmse(val["LOG_PRICE"].values, val[[f"p_{m}" for m in MODELS]].values @ ws)
    if best is None or r < best[0]:
        best = (r, ws)
W = dict(zip(MODELS, best[1].round(2).tolist()))
print("Blend weights (chosen on 2022):", W)
for f in (val, test):
    f["p_blend"] = f[[f"p_{m}" for m in MODELS]].values @ best[1]

# ---------------- city-valuation adjustment ----------------
S2_NUM = ["p_blend", "LOG_MV", "ROLL_LOG_GSF", "ROLL_LOG_LAND", "ROLL_UNITS", "ROLL_COOP_APTS",
          "ROLL_STORIES", "IS_UNIT", "SALE_MONTH", "GSF_CLEAN", "BOROUGH"]
S2_CAT = ["ROLL_TAXCLASS", "ROLL_BCLASS", "CLASS_CODE", "PROPERTY_GROUP"]


def s2_frame(f, cats=None):
    X = f[S2_NUM].astype(float).copy()
    X["MV_GAP"] = f["LOG_MV"] - f["p_blend"]
    cats = cats or {c: sorted(f[c].astype(str).unique()) for c in S2_CAT}
    for c in S2_CAT:
        X[c] = pd.Categorical(f[c].astype(str), categories=cats[c])
    return X, cats


P2 = dict(tree_method="hist", device="cuda", enable_categorical=True, max_cat_to_onehot=1, max_depth=6,
          min_child_weight=5, subsample=0.8, colsample_bytree=0.8, learning_rate=0.03, random_state=SEED)
mv_val = val[val.LOG_MV.notna()]
early, late = mv_val[mv_val.SALE_MONTH <= 9], mv_val[mv_val.SALE_MONTH >= 10]
rng = np.random.default_rng(SEED)
inner = rng.random(len(early)) < 0.15
Xe, cats = s2_frame(early)
m2 = xgb.XGBRegressor(**P2, n_estimators=4000, early_stopping_rounds=100)
m2.fit(Xe[~inner], early["LOG_PRICE"].values[~inner], eval_set=[(Xe[inner], early["LOG_PRICE"].values[inner])],
       verbose=False)
n2 = m2.best_iteration + 1
m2 = xgb.XGBRegressor(**P2, n_estimators=n2).fit(Xe, early["LOG_PRICE"].values, verbose=False)
late = late.assign(p_s2=m2.predict(s2_frame(late, cats)[0]))
use_s2, s2_check = [], {}
for g in list(GROUPS) + ["other"]:
    t = late[late.PROPERTY_GROUP == g]
    if len(t) < 100:
        continue
    a, b = rmse(t.LOG_PRICE, t.p_blend), rmse(t.LOG_PRICE, t.p_s2)
    s2_check[g] = {"n": len(t), "blend_rmse_log": a, "with_valuation_rmse_log": b}
    if b < a:
        use_s2.append(g)
print("Valuation adjustment helps on Oct-Dec 2022 for:", use_s2 or "none")
# refit on all of 2022, apply to 2023 rows that have a city valuation, in the chosen groups
Xv, cats = s2_frame(mv_val)
m2 = xgb.XGBRegressor(**P2, n_estimators=n2).fit(Xv, mv_val["LOG_PRICE"].values, verbose=False)
test["p_final"] = test["p_blend"]
mask = test.LOG_MV.notna() & test.PROPERTY_GROUP.isin(use_s2)
if mask.any():
    test.loc[mask, "p_final"] = m2.predict(s2_frame(test[mask], cats)[0])


# ---------------- baseline: the first leak-free model (original 21 columns, no cleaning) ----------------
def baseline():
    orig = ["BOROUGH", "NEIGHBORHOOD", "BUILDING CLASS CATEGORY", "BLOCK", "LOT", "EASE-MENT", "ZIP CODE",
            "RESIDENTIAL UNITS", "COMMERCIAL UNITS", "TOTAL UNITS", "LAND SQUARE FEET", "GROSS SQUARE FEET",
            "YEAR BUILT", "SALE_YEAR", "SALE_MONTH", "SALE_QUARTER", "SALE_DAY_OF_WEEK", "SALE_DAY_OF_YEAR",
            "PROPERTY_AGE", "LAND_TO_BUILDING_RATIO", "COMMERCIAL_RATIO"]
    tecols = {"BOROUGH": "BOROUGH_TE", "NEIGHBORHOOD": "NEIGHBORHOOD_TE", "ZIP CODE": "ZIP_TE",
              "BUILDING CLASS CATEGORY": "BUILDING_CLASS_TE"}
    tr = df[df.SALE_YEAR <= TRAIN_END].copy()
    te = df[df.SALE_YEAR == TEST_YEAR].copy()
    for s, n in tecols.items():
        target_encode(tr, [te], s, n, np.log(tr["SALE PRICE"].values))
    label_encode(tr, [te], ["BOROUGH", "NEIGHBORHOOD", "BUILDING CLASS CATEGORY", "ZIP CODE", "BLOCK", "LOT",
                            "EASE-MENT"])
    cols = orig + list(tecols.values())
    X = lambda z: z[cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    m = xgb.XGBRegressor(tree_method="hist", device="cuda", max_depth=9, min_child_weight=5, learning_rate=0.1,
                         n_estimators=100, subsample=0.8, colsample_bytree=0.8, random_state=SEED)
    m.fit(X(tr), np.log(tr["SALE PRICE"]), verbose=False)
    return pd.Series(m.predict(X(te)), index=te["ROW_ID"].values)


test["p_baseline"] = baseline().reindex(test["ROW_ID"].values).values

# ---------------- scores ----------------
y = test["SALE PRICE"].values
single = (test.BULK == 0).values
score = lambda col, msk: metrics(y[msk], np.exp(test[col].values[msk]))
res = {"protocol": "Trained on sales up to 2021, settings chosen on 2022, refit on sales up to 2022, "
                   "scored once on de-duplicated 2023 sales. Bulk deals excluded from training.",
       "blend_weights": W, "valuation_adjustment_groups": use_s2, "valuation_check_oct_dec_2022": s2_check,
       "valuation_adjustment_trees": int(n2), "test_rows": int(len(test)), "test_single_property": int(single.sum())}
res["progression"] = {
    "first_leak_free_model": {"all": score("p_baseline", np.ones(len(test), bool)), "single": score("p_baseline", single)},
    **{m: {"single": score(f"p_{m}", single)} for m in MODELS},
    "blend": {"single": score("p_blend", single)},
    "final": {"all": score("p_final", np.ones(len(test), bool)), "single": score("p_final", single),
              "bulk": score("p_final", ~single)},
}
with open(os.path.join(ROOT, "results", "timings", "xgboost_no_leakage.json")) as f:
    leaky = next(r for r in json.load(f)["results"] if r["name"].startswith("Original"))["test"]
res["leaky_reference_invalid"] = leaky
res["segments"] = {}
for name, codes in SEGMENTS.items():
    msk = single & test.CLASS_CODE.isin(codes).values
    res["segments"][name] = {"final": score("p_final", msk), "first_leak_free_model": score("p_baseline", msk),
                             "valuation_coverage_pct": float(test.LOG_MV.notna().values[msk].mean() * 100)}
res["boroughs"] = {BOROUGHS[b]: score("p_final", single & (test.BOROUGH == b).values) for b in BOROUGHS}
res["validation_2022"] = {m: metrics(np.exp(val.LOG_PRICE), np.exp(val[f"p_{m}"])) for m in MODELS + ["blend"]}
idx = np.random.default_rng(SEED).choice(np.flatnonzero(single), size=1500, replace=False)
res["sample"] = {"actual": y[idx].round(0).tolist(), "predicted": np.exp(test["p_final"].values[idx]).round(0).tolist(),
                 "group": test["PROPERTY_GROUP"].values[idx].tolist()}
save_json("final_results.json", res)
test[["ROW_ID", "SALE PRICE", "BULK", "CLASS_CODE", "PROPERTY_GROUP", "BOROUGH", "p_baseline", "p_blend",
      "p_final"] + [f"p_{m}" for m in MODELS]].to_parquet(f"{OUT}/preds_final.parquet", index=False)

# ---------------- print ----------------
fmt = lambda s: (f"R² {s['r2']:.3f} | log R² {s['r2_log']:.3f} | median error {s['median_ape_pct']:.1f}% | "
                 f"within 20% {s['within20_pct']:.0f}%")
print("\n2023 single-property sales:")
print("  first leak-free model:", fmt(res["progression"]["first_leak_free_model"]["single"]))
for m in MODELS + ["blend"]:
    print(f"  {m:<6}", fmt(res["progression"][m]["single"]))
print("  final :", fmt(res["progression"]["final"]["single"]))
print("All 2023 sales, final:", fmt(res["progression"]["final"]["all"]))
for k, v in res["segments"].items():
    print(f"  {k:<20} {fmt(v['final'])}   (was R² {v['first_leak_free_model']['r2']:.3f})")
