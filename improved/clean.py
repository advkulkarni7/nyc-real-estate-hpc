#!/usr/bin/env python3
"""Step 1: clean the Phase 1/2 dataset.

- drops the ten price-derived (leaky) columns
- removes duplicated sales (2022-2023 rows were repeated in the source file)
- normalises text, merges building-class labels that changed names between years
- fixes square footage for condo and co-op units (it describes the building, or is blank)
- fixes impossible build years (0 -> missing) and recomputes property age
- flags bulk deals: one price recorded on one date against several lots of a block
"""
import numpy as np
import pandas as pd

from common import CLEAN, GROUPS, LEAKY, SRC, group_of, save_json

df = pd.read_csv(SRC, low_memory=False)
df.columns = df.columns.str.strip()
n0 = len(df)
df = df.drop(columns=LEAKY)

TEXT = ["NEIGHBORHOOD", "BUILDING CLASS CATEGORY", "ADDRESS", "APARTMENT NUMBER", "EASE-MENT",
        "BUILDING CLASS AT TIME OF SALE", "TAX CLASS AT TIME OF SALE",
        "BUILDING CLASS AT PRESENT", "TAX CLASS AT PRESENT"]
for c in TEXT:
    df[c] = df[c].fillna("").astype(str).str.strip().str.replace(r"\s+", " ", regex=True).str.upper()
df["SALE DATE"] = pd.to_datetime(df["SALE DATE"])
for c in ["BOROUGH", "BLOCK", "LOT", "ZIP CODE", "YEAR BUILT", "GROSS SQUARE FEET", "LAND SQUARE FEET",
          "RESIDENTIAL UNITS", "COMMERCIAL UNITS", "TOTAL UNITS", "SALE PRICE"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# --- duplicates ---
KEY = ["BOROUGH", "NEIGHBORHOOD", "BUILDING CLASS CATEGORY", "BLOCK", "LOT", "ADDRESS",
       "APARTMENT NUMBER", "ZIP CODE", "GROSS SQUARE FEET", "SALE PRICE", "SALE DATE"]
dup = df.duplicated(subset=KEY)
dup_by_year = df.assign(dup=dup).groupby("SALE_YEAR")["dup"].sum()
df = df[~dup].reset_index(drop=True)

# --- building classes: the 2-digit code is stable, the label text changed over the years ---
df["CLASS_CODE"] = df["BUILDING CLASS CATEGORY"].str[:2]
latest = df.sort_values("SALE DATE").groupby("CLASS_CODE")["BUILDING CLASS CATEGORY"].last()
df["CLASS_NAME"] = df["CLASS_CODE"].map(latest)
df["PROPERTY_GROUP"] = df["CLASS_CODE"].map(group_of)
df["IS_UNIT"] = df["PROPERTY_GROUP"].isin(["condo", "coop"]).astype(int)

# --- unit identifier: apartment number, or the ", 3E" suffix newer records put in the address ---
suffix = df["ADDRESS"].str.extract(r",\s*([^,]+)$")[0].fillna("")
df["UNIT"] = np.where(df["APARTMENT NUMBER"] != "", df["APARTMENT NUMBER"], suffix)

# --- size and age ---
unit = df["IS_UNIT"] == 1
df["GSF_CLEAN"] = df["GROSS SQUARE FEET"].where(~unit & (df["GROSS SQUARE FEET"] > 0))
df["LSF_CLEAN"] = df["LAND SQUARE FEET"].where(~unit & (df["LAND SQUARE FEET"] > 0))
df["YEAR_BUILT_CLEAN"] = df["YEAR BUILT"].where(df["YEAR BUILT"].between(1800, 2023))
df["PROPERTY_AGE_CLEAN"] = (df["SALE_YEAR"] - df["YEAR_BUILT_CLEAN"]).clip(lower=0)

# --- bulk deals ---
size = df.groupby(["BOROUGH", "BLOCK", "SALE DATE", "SALE PRICE"])["LOT"].transform("size")
units_same_lot = df.groupby(["BOROUGH", "BLOCK", "LOT", "SALE DATE", "SALE PRICE"])["UNIT"].transform("size")
df["BULK"] = ((size > 1) | (units_same_lot > 1)).astype(int)
df["LOG_PRICE"] = np.log(df["SALE PRICE"])

df.to_parquet(CLEAN, index=False)
print(f"Rows: {n0:,} -> {len(df):,} after removing {int(dup.sum()):,} duplicates")
print("Bulk-deal share by year (%):", df.groupby("SALE_YEAR")["BULK"].mean().mul(100).round(1).tail(6).to_dict())
classes = (df.groupby(["CLASS_CODE", "CLASS_NAME", "PROPERTY_GROUP"]).size().rename("n").reset_index()
           .sort_values("n", ascending=False))
print(classes.head(20).to_string(index=False))

save_json("cleaning_report.json", {
    "rows_in": n0, "rows_out": len(df), "duplicates_removed": int(dup.sum()),
    "duplicates_by_year": {int(k): int(v) for k, v in dup_by_year.items() if v},
    "rows_by_year": {int(k): int(v) for k, v in df.groupby("SALE_YEAR").size().items()},
    "bulk_share_by_year_pct": {int(k): round(float(v) * 100, 2) for k, v in df.groupby("SALE_YEAR")["BULK"].mean().items()},
    "leaky_columns_dropped": LEAKY,
    "class_labels_before": int(df["BUILDING CLASS CATEGORY"].nunique()),
    "class_codes_after": int(df["CLASS_CODE"].nunique()),
    "groups": GROUPS,
    "classes": classes.to_dict(orient="records"),
    "unit_sqft_missing_pct_by_year": {int(k): round(float(v) * 100, 1) for k, v in
                                      df[unit].assign(m=df.loc[unit, "GROSS SQUARE FEET"].fillna(0) <= 0)
                                      .groupby("SALE_YEAR")["m"].mean().items()},
})
