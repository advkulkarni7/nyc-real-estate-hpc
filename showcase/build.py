#!/usr/bin/env python3
"""Build showcase/index.html from the project's saved results.

Every number on the page comes from results/timings/*.json (or the dataset
summary computed below), injected into template.html. Re-run after any new
experiment:  python showcase/build.py
"""
import csv
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "improved"))
import accuracy_text as AT  # noqa: E402  (shared accuracy wording and ranges)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TIMINGS = os.path.join(ROOT, "results", "timings")
EDA_CACHE = os.path.join(HERE, "eda_summary.json")
RAW_ROWS = 2018049  # rows in nyc-property-sales.csv, from the Phase 1A notebook output


def timing(name):
    with open(os.path.join(TIMINGS, name)) as f:
        return json.load(f)


def eda():
    """Dataset summary from the cleaned, de-duplicated sales (improved/clean.py)."""
    clean = os.path.join(ROOT, "data", "processed", "sales_clean.parquet")
    if os.path.exists(EDA_CACHE) and os.path.getmtime(EDA_CACHE) > os.path.getmtime(clean):
        with open(EDA_CACHE) as f:
            return json.load(f)
    df = pd.read_parquet(clean, columns=["BOROUGH", "SALE PRICE", "SALE_YEAR"])
    names = {1: "Manhattan", 2: "Bronx", 3: "Brooklyn", 4: "Queens", 5: "Staten Island"}
    yr = df.groupby("SALE_YEAR")["SALE PRICE"].agg(["count", "median"])
    bo = df.groupby("BOROUGH")["SALE PRICE"].agg(["count", "median"])
    out = {
        "rows": len(df),
        "years": [[int(y), int(r["count"]), float(r["median"])] for y, r in yr.iterrows()],
        "boroughs": [[names[int(b)], int(r["count"]), float(r["median"])] for b, r in bo.iterrows()],
    }
    with open(EDA_CACHE, "w") as f:
        json.dump(out, f)
    return out


def improved(name):
    with open(os.path.join(ROOT, "results", "improved", name)) as f:
        return json.load(f)


def main():
    with open(os.path.join(TIMINGS, "phase3_cpu_scaling_summary.csv")) as f:
        xgb_cpu = [[int(r["threads"]), float(r["training_time_s"])] for r in csv.DictReader(f)]
    p4, p4x = timing("phase4_comparison.json"), timing("phase4_cpu_additional.json")
    cleaning, final = improved("cleaning_report.json"), improved("final_results.json")
    data = {
        "rawRows": RAW_ROWS,
        "eda": eda(),
        "pre": {k: timing(f)["timings"] for k, f in
                [("serial", "phase1a_timings.json"), ("dask", "phase1b_timings.json"),
                 ("joblib", "phase1c_timings.json")]},
        "features": timing("phase2_timings.json")["dataset_info"],
        "xgbCpu": xgb_cpu,
        "xgbCpuR2": timing("phase3a_timings.json")["metrics"]["test_r2"],
        "xgbGpu": timing("phase3c_gpu_results.json"),
        "torchCpu": {
            "ddp": {4: p4["ddp"]["time_s"], **{n: p4x[f"ddp_{n}"]["time_s"] for n in (16, 32, 56)}},
            "fsdp2": {4: p4["fsdp2"]["time_s"], **{n: p4x[f"fsdp2_{n}"]["time_s"] for n in (16, 32, 56)}},
        },
        "torchGpu": {k: v["time_s"] for k, v in timing("phase5_gpu_complete.json").items()},
        "hpo": timing("xgboost_hpo_gpu.json"),
        "clean": {k: cleaning[k] for k in ("rows_in", "rows_out", "duplicates_removed", "duplicates_by_year",
                                            "bulk_share_by_year_pct", "class_labels_before", "class_codes_after")},
        "improved": {
            "progression": final["progression"],
            "segments": final["segments"],
            "boroughs": final["boroughs"],
            "leaky": final["leaky_reference_invalid"],
            "blend_weights": final["blend_weights"],
            "valuation_adjustment_groups": final["valuation_adjustment_groups"],
            "test_rows": final["test_rows"],
            "sample": {k: final["sample"][k] for k in ("actual", "predicted")},
        },
        "mlp": {k: improved("mlp_report.json")[k] for k in ("parameters", "device", "epochs")},
        "acc2": {"groups": AT.G, "vt": AT.VT,
                 "text": {"bulk": AT.BULK_RULE, "range": AT.RANGE_NOTE, "blend": AT.BLEND_VS_FINAL,
                          "exploration": AT.EXPLORATION}},
    }
    with open(os.path.join(HERE, "template.html"), encoding="utf-8") as f:
        html = f.read()
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    with open(os.path.join(HERE, "index.html"), "w", encoding="utf-8") as f:
        f.write(html.replace("__DATA__", blob))
    print("Wrote showcase/index.html", f"({len(html) + len(blob):,} bytes)")


if __name__ == "__main__":
    main()
