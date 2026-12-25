#!/usr/bin/env python3
"""Step 6: 95% ranges for the 2023 scores, and the 2022-vs-2023 comparison.

Sales in the same neighborhood move together, so the main ranges resample whole
neighborhoods (1,000 resamples); ranges from resampling single sales are kept for reference.

The 2022-vs-2023 comparison uses the blend *before* the city-valuation adjustment: the
adjustment is trained on 2022 sales, so it has no untouched 2022 score.
"""
import json

import numpy as np
import pandas as pd

from common import FEATS, OUT, SEED, SEGMENTS, save_json

B = 1000
f = pd.read_parquet(FEATS, columns=["NEIGHBORHOOD"])
f["ROW_ID"] = np.arange(len(f))
t = pd.read_parquet(f"{OUT}/preds_final.parquet").merge(f, on="ROW_ID")


def scores(y, p):
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return r2, np.median(np.abs(p - y) / y) * 100


def ranges(d):
    rng = np.random.default_rng(SEED)
    y, p = d["SALE PRICE"].to_numpy(float), np.exp(d["p_final"].to_numpy())
    groups = d["NEIGHBORHOOD"].to_numpy()
    uniq = np.unique(groups)
    rows_of = {g: np.flatnonzero(groups == g) for g in uniq}
    by_nbh, by_row = [], []
    for _ in range(B):
        ii = np.concatenate([rows_of[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        by_nbh.append(scores(y[ii], p[ii]))
        jj = rng.integers(0, len(y), len(y))
        by_row.append(scores(y[jj], p[jj]))
    n_lo, n_hi = np.percentile(by_nbh, [2.5, 97.5], axis=0)
    r_lo, r_hi = np.percentile(by_row, [2.5, 97.5], axis=0)
    r2, med = scores(y, p)
    return {"n": int(len(d)), "r2": float(r2), "r2_lo": float(n_lo[0]), "r2_hi": float(n_hi[0]),
            "median_ape_pct": float(med), "median_ape_lo": float(n_lo[1]), "median_ape_hi": float(n_hi[1]),
            "by_sale": {"r2_lo": float(r_lo[0]), "r2_hi": float(r_hi[0]),
                        "median_ape_lo": float(r_lo[1]), "median_ape_hi": float(r_hi[1])}}


single = t[t.BULK == 0]
groups = {"All single-property sales": single,
          **{name: single[single.CLASS_CODE.isin(codes)] for name, codes in SEGMENTS.items()},
          "Bulk deals": t[t.BULK == 1],
          "All 2023 sales, bulk deals included": t}
res = {"method": f"95% ranges from {B:,} resamples of whole neighborhoods (main) and of single sales (by_sale)",
       "groups": {}}
for name, d in groups.items():
    res["groups"][name] = ranges(d)
    g = res["groups"][name]
    print(f"{name:<38} R² {g['r2']:.3f} ({g['r2_lo']:.2f}–{g['r2_hi']:.2f})   "
          f"typical error {g['median_ape_pct']:.1f}% ({g['median_ape_lo']:.1f}–{g['median_ape_hi']:.1f}%)")

fin = json.load(open(f"{OUT}/final_results.json"))
res["validation_vs_test"] = {
    "note": "Single-property sales. 2022 = validation year (models trained on sales up to 2021); "
            "2023 = test year (models refit on sales up to 2022). Blend is before the city-valuation adjustment.",
    "rows": {m: {"r2_2022": fin["validation_2022"][m]["r2"], "r2_2023": fin["progression"][m]["single"]["r2"],
                 "median_ape_2022": fin["validation_2022"][m]["median_ape_pct"],
                 "median_ape_2023": fin["progression"][m]["single"]["median_ape_pct"]}
             for m in ["xgb", "lgb", "cb", "mlp", "blend"]},
}
save_json("bootstrap_2023.json", res)
