#!/usr/bin/env python3
"""Step 3: gradient-boosted trees - XGBoost (laptop GPU), LightGBM, CatBoost.

Phase A: train on <= 2021, early-stop and pick settings on 2022 (single-property sales).
Phase B: refit the chosen settings on <= 2022 and predict every 2023 sale.
Predictions are saved in log-price space for evaluate.py.
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from common import FEATS, MODELS, OUT, SEED, TEST_YEAR, TRAIN_END, VAL_YEAR, metrics, save_json
from featureset import CAT, frames, to_cb

df = pd.read_parquet(FEATS)
df["ROW_ID"] = np.arange(len(df))
single = df[df.BULK == 0]
tr, va = single[single.SALE_YEAR <= TRAIN_END], single[single.SALE_YEAR == VAL_YEAR]
full, te = single[single.SALE_YEAR <= VAL_YEAR], df[df.SALE_YEAR == TEST_YEAR]
print(f"Train {len(tr):,} | validation {len(va):,} | refit {len(full):,} | test {len(te):,} (all 2023 sales)")

Xtr, (Xva,) = frames(tr, [va])
Xfull, (Xte,) = frames(full, [te])
ytr, yva, yfull = tr["LOG_PRICE"].values, va["LOG_PRICE"].values, full["LOG_PRICE"].values
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
report, pv, pt = {}, {}, {}

# ---------------- XGBoost (GPU) ----------------
XGB_GRID = [dict(max_depth=8, learning_rate=0.05, min_child_weight=5),
            dict(max_depth=10, learning_rate=0.05, min_child_weight=10),
            dict(max_depth=6, learning_rate=0.08, min_child_weight=5)]
base = dict(tree_method="hist", device="cuda", enable_categorical=True, max_cat_to_onehot=1,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED)
best = None
for p in XGB_GRID:
    t0 = time.time()
    m = xgb.XGBRegressor(**base, **p, n_estimators=6000, early_stopping_rounds=200)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    pred = m.predict(Xva)
    r = rmse(yva, pred)
    print(f"  XGBoost {p}: val RMSE(log) {r:.4f}, {m.best_iteration + 1} trees, {time.time() - t0:.0f}s")
    if best is None or r < best[0]:
        best = (r, p, m.best_iteration + 1, pred)
r, p, n, pred = best
pv["xgb"] = pred
t0 = time.time()
m = xgb.XGBRegressor(**base, **p, n_estimators=n).fit(Xfull, yfull, verbose=False)
pt["xgb"] = m.predict(Xte)
m.save_model(f"{MODELS}/xgb_final.json")
gain = m.get_booster().get_score(importance_type="gain")
tot = sum(gain.values())
report["xgb"] = {"params": p, "trees": n, "val_rmse_log": r, "refit_seconds": round(time.time() - t0, 1),
                 "importance_gain_pct": {k: round(v / tot * 100, 2) for k, v in
                                         sorted(gain.items(), key=lambda t: -t[1])[:15]}}

# ---------------- LightGBM (CPU) ----------------
LGB = dict(objective="regression", learning_rate=0.05, num_leaves=255, min_child_samples=40,
           colsample_bytree=0.8, subsample=0.8, subsample_freq=1, cat_smooth=10, cat_l2=10,
           random_state=SEED, n_jobs=-1, verbose=-1)
t0 = time.time()
m = lgb.LGBMRegressor(**LGB, n_estimators=6000)
m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(200, verbose=False)])
n = m.best_iteration_
pv["lgb"] = m.predict(Xva, num_iteration=n)
print(f"  LightGBM: val RMSE(log) {rmse(yva, pv['lgb']):.4f}, {n} trees, {time.time() - t0:.0f}s")
m = lgb.LGBMRegressor(**LGB, n_estimators=n).fit(Xfull, yfull)
pt["lgb"] = m.predict(Xte)
m.booster_.save_model(f"{MODELS}/lgb_final.txt")
report["lgb"] = {"params": LGB, "trees": int(n), "val_rmse_log": rmse(yva, pv["lgb"])}

# ---------------- CatBoost (GPU, CPU fallback) ----------------
CB = dict(loss_function="RMSE", depth=8, learning_rate=0.08, l2_leaf_reg=3, random_seed=SEED, verbose=0,
          allow_writing_files=False)
t0 = time.time()
try:
    m = CatBoostRegressor(**CB, iterations=6000, task_type="GPU", od_type="Iter", od_wait=200)
    m.fit(to_cb(Xtr), ytr, cat_features=CAT, eval_set=(to_cb(Xva), yva), use_best_model=True)
    device = "GPU"
except Exception as e:  # noqa: BLE001
    print("  CatBoost GPU failed, using CPU:", str(e)[:120])
    m = CatBoostRegressor(**CB, iterations=6000, thread_count=-1, od_type="Iter", od_wait=200)
    m.fit(to_cb(Xtr), ytr, cat_features=CAT, eval_set=(to_cb(Xva), yva), use_best_model=True)
    device = "CPU"
n = m.get_best_iteration() + 1
pv["cb"] = m.predict(to_cb(Xva))
print(f"  CatBoost ({device}): val RMSE(log) {rmse(yva, pv['cb']):.4f}, {n} trees, {time.time() - t0:.0f}s")
m = CatBoostRegressor(**CB, iterations=n, task_type=device, **({"thread_count": -1} if device == "CPU" else {}))
m.fit(to_cb(Xfull), yfull, cat_features=CAT)
pt["cb"] = m.predict(to_cb(Xte))
m.save_model(f"{MODELS}/catboost_final.cbm")
report["cb"] = {"params": CB, "trees": int(n), "device": device, "val_rmse_log": rmse(yva, pv["cb"])}

# ---------------- save ----------------
for k in pv:
    report[k]["val_metrics"] = metrics(np.exp(yva), np.exp(pv[k]))
    print(f"  {k}: 2022 validation median error {report[k]['val_metrics']['median_ape_pct']:.1f}%, "
          f"R² {report[k]['val_metrics']['r2']:.3f}")
val = pd.DataFrame({"ROW_ID": va["ROW_ID"].values, "split": "val", **{f"p_{k}": v for k, v in pv.items()}})
tst = pd.DataFrame({"ROW_ID": te["ROW_ID"].values, "split": "test", **{f"p_{k}": v for k, v in pt.items()}})
pd.concat([val, tst]).to_parquet(f"{OUT}/preds_gbm.parquet", index=False)
save_json("gbm_report.json", report)
