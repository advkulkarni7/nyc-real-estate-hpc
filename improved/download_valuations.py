#!/usr/bin/env python3
"""Download the NYC Department of Finance valuation roll used by features.py.

Source: NYC Open Data, "Property Valuation and Assessment Data Tax Classes 1,2,3,4"
(dataset 8y4t-faws), fiscal year 2023, final roll (period 3). About 1.16 million records.
Saves three CSV pages to data/external/nyc_dof_valuation_fy2023/.
"""
import os
import urllib.parse
import urllib.request

from common import VALUATION_DIR

BASE = "https://data.cityofnewyork.us/resource/8y4t-faws.csv"
COLS = ("boro,block,lot,rectype,bldg_class,curtaxclass,pymkttot,finmkttot,gross_sqft,units,coop_apts,"
        "bld_story,yrbuilt,land_area")
PAGE = 500_000

os.makedirs(VALUATION_DIR, exist_ok=True)
for i in range(3):
    query = urllib.parse.urlencode({"$select": COLS, "$where": "year='2023' AND period='3'",
                                    "$order": "boro,block,lot,rectype", "$limit": PAGE, "$offset": i * PAGE})
    out = os.path.join(VALUATION_DIR, f"page{i}.csv")
    urllib.request.urlretrieve(f"{BASE}?{query}", out)
    print(f"Saved {out} ({os.path.getsize(out) / 1e6:.0f} MB)")
