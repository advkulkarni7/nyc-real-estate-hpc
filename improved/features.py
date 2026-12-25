#!/usr/bin/env python3
"""Step 2: leak-free features. Every feature uses only information available before the sale.

- previous sale of the same property (same lot and unit), strictly earlier, not a bulk deal
- recent market: median log price of single-property sales in the same neighborhood and
  property group over the previous 365 days, and in the same borough and group over the
  previous 90 days (sales on the same day are excluded)
- city valuation (NYC DOF final roll), published before the sale:
  2022 sales -> FY2022 value, 2023 sales -> FY2023 value; other years have none
"""
import glob

import numpy as np
import pandas as pd

from common import CLEAN, FEATS, VALUATION_DIR

df = pd.read_parquet(CLEAN)

# --- previous sale of the same property ---
df["PROP_KEY"] = (df["BOROUGH"].astype(str) + "|" + df["BLOCK"].astype(str) + "|"
                  + df["LOT"].astype(str) + "|" + df["UNIT"])
df = df.sort_values(["PROP_KEY", "SALE DATE"]).reset_index(drop=True)
g = df.groupby("PROP_KEY", sort=False)
prev_price, prev_date, prev_bulk = g["SALE PRICE"].shift(1), g["SALE DATE"].shift(1), g["BULK"].shift(1)
years = (df["SALE DATE"] - prev_date).dt.days / 365.25
ok = (years > 0) & (prev_bulk == 0)
df["PREV_LOG_PRICE"] = np.log(prev_price).where(ok)
df["YEARS_SINCE_PREV"] = years.where(ok)
df["PREV_SALE_YEAR"] = (df["SALE_YEAR"] - df["YEARS_SINCE_PREV"])
df["N_PREV_SALES"] = g.cumcount()


# --- recent market levels (past single-property sales only) ---
def rolling_level(frame, by, window, name):
    """Median and count of past single-property log prices in the group, over [date - window, date)."""
    v = frame["LOG_PRICE"].where(frame["BULK"] == 0).to_numpy()
    dates = frame["SALE DATE"].to_numpy()
    med, cnt = np.full(len(frame), np.nan), np.zeros(len(frame))
    for pos in frame.groupby(by, sort=False).indices.values():
        pos = pos[np.argsort(dates[pos], kind="stable")]
        r = pd.Series(v[pos], index=pd.DatetimeIndex(dates[pos])).rolling(window, closed="left")
        med[pos], cnt[pos] = r.median().to_numpy(), r.count().to_numpy()
    return pd.DataFrame({name: med, name + "_N": cnt}, index=frame.index)


df = df.sort_values("SALE DATE").reset_index(drop=True)
df = df.join(rolling_level(df, ["NEIGHBORHOOD", "PROPERTY_GROUP"], "365D", "NBH_MED_12M"))
df = df.join(rolling_level(df, ["BOROUGH", "PROPERTY_GROUP"], "90D", "BORO_MED_3M"))
df = df.join(rolling_level(df, ["PROPERTY_GROUP"], "90D", "CITY_MED_3M"))

# --- city valuation (only for 2022 and 2023 sales) ---
v = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(f"{VALUATION_DIR}/page*.csv"))])
v = (v.sort_values("rectype").drop_duplicates(["boro", "block", "lot"])
     .rename(columns={"boro": "BOROUGH", "block": "BLOCK", "lot": "LOT"}))
for c in ["BOROUGH", "BLOCK", "LOT"]:
    v[c] = pd.to_numeric(v[c], errors="coerce")
roll = v[["BOROUGH", "BLOCK", "LOT", "pymkttot", "finmkttot", "gross_sqft", "units", "coop_apts",
          "bld_story", "curtaxclass", "bldg_class", "land_area"]]
df = df.merge(roll, on=["BOROUGH", "BLOCK", "LOT"], how="left")
mv = np.where(df["SALE_YEAR"] == 2022, df["pymkttot"], np.where(df["SALE_YEAR"] == 2023, df["finmkttot"], np.nan))
mv = pd.to_numeric(pd.Series(mv), errors="coerce")
has = mv.notna() & (mv > 0)
df["LOG_MV"] = np.log(mv.where(has))
pos = lambda s: np.log(pd.to_numeric(s, errors="coerce").where(lambda x: x > 0))
df["ROLL_LOG_GSF"] = pos(df["gross_sqft"]).where(has)
df["ROLL_LOG_LAND"] = pos(df["land_area"]).where(has)
df["ROLL_UNITS"] = pd.to_numeric(df["units"], errors="coerce").where(has)
df["ROLL_COOP_APTS"] = pd.to_numeric(df["coop_apts"], errors="coerce").where(has)
df["ROLL_STORIES"] = pd.to_numeric(df["bld_story"], errors="coerce").where(has)
df["ROLL_TAXCLASS"] = df["curtaxclass"].astype(str).where(has, "")
df["ROLL_BCLASS"] = df["bldg_class"].astype(str).where(has, "")
df = df.drop(columns=["pymkttot", "finmkttot", "gross_sqft", "units", "coop_apts", "bld_story",
                      "curtaxclass", "bldg_class", "land_area"])

df.to_parquet(FEATS, index=False)
print(f"Saved {FEATS} ({len(df):,} rows, {df.shape[1]} columns)")
t = df[df.SALE_YEAR == 2023]
for c in ["PREV_LOG_PRICE", "NBH_MED_12M", "BORO_MED_3M", "LOG_MV"]:
    print(f"  2023 coverage {c:<16} {t[c].notna().mean()*100:5.1f}%")
