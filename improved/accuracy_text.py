"""Shared wording and numbers for the corrected accuracy results.

The README, the showcase page, report Section 4.10 and the Corrected Accuracy slide all take
their accuracy statements from here, so they always match.
"""
import json
import os

from common import OUT

FIN = json.load(open(os.path.join(OUT, "final_results.json")))
BOOT = json.load(open(os.path.join(OUT, "bootstrap_2023.json")))
G = BOOT["groups"]
VT = BOOT["validation_vs_test"]["rows"]
GROUP_LIST = ", ".join({"condo": "condo", "coop": "co-op", "other": "other", "house": "house"}[g]
                       for g in FIN["valuation_adjustment_groups"])
NAMES = {"xgb": "XGBoost", "lgb": "LightGBM", "cb": "CatBoost", "mlp": "PyTorch network", "blend": "Blend"}

BULK_RULE = ("A sale counts as a bulk deal when the same price on the same date is recorded for more than one "
             "lot, or for more than one unit of the same lot, in the same tax block.")
RANGE_NOTE = ("Ranges are 95% intervals from 1,000 resamples of whole neighborhoods, since sales in the same "
              "neighborhood move together.")
BLEND_VS_FINAL = (f"The blend (R² {FIN['progression']['blend']['single']['r2']:.3f} on 2023) is the average of the "
                  f"tree models before the city-valuation adjustment; the final model "
                  f"(R² {FIN['progression']['final']['single']['r2']:.3f}) adds that adjustment for "
                  f"{GROUP_LIST} properties. The 2022-vs-2023 comparison uses the "
                  f"blend because the adjustment is trained on 2022 sales and so has no untouched 2022 score.")
EXPLORATION = ("Before the final pipeline was fixed, 2023 results were looked at during exploration, and they "
               "influenced which features were built (previous sale, city valuations). The final pipeline then made "
               "every choice on 2022 sales and scored 2023 once. The blend scores R² "
               f"{VT['blend']['r2_2022']:.3f} on 2022 and {VT['blend']['r2_2023']:.3f} on 2023, so there is no sign "
               "that the 2023 score was tuned upward.")


def num(v, digits=2):
    return f"{v:.{digits}f}".replace("-", "−")


def rng(g, digits=2):
    sep = " to " if g["r2_lo"] < 0 else "–"
    return f"{num(g['r2'], digits)} ({num(g['r2_lo'])}{sep}{num(g['r2_hi'])})"


def err(g):
    return f"{g['median_ape_pct']:.1f}% ({g['median_ape_lo']:.1f}–{g['median_ape_hi']:.1f}%)"


def readme_section():
    P, M = FIN["progression"], json.load(open(os.path.join(OUT, "mlp_report.json")))
    leak = FIN["leaky_reference_invalid"]
    row = lambda name, v: (f"| {name} | {v['r2']:.2f} | {v['r2_log']:.2f} | {v['median_ape_pct']:.1f}% | "
                           f"{v['within20_pct']:.0f}% |")
    one, single = G["One-family homes"], G["All single-property sales"]
    out = [
        f"**Headline: one-family homes R² {rng(one)}, typical error {err(one)}; all single-property sales "
        f"R² {rng(single)}.**",
        "",
        "Scored on **2023 sales** (de-duplicated), after training on sales up to 2021, choosing settings on 2022 and "
        "retraining on sales up to 2022. \"Single-property\" means bulk deals are left out of training and of these "
        f"scores, and reported separately. {BULK_RULE} \"Typical error\" is the median absolute percentage error. "
        f"{RANGE_NOTE}",
        "",
        "| 2023 single-property sales | R² | R² (log price) | Typical error | Within 20% |",
        "|---|---|---|---|---|",
        f"| Original features (leaked, not valid; scored on the original duplicated 2023 rows) | {leak['r2']:.3f} | – | "
        f"{leak['median_ape_pct']:.1f}% | {leak['within_20pct']:.0f}% |",
        row("First leak-free model (original columns, no cleaning)", P["first_leak_free_model"]["single"]),
        row("XGBoost (laptop GPU)", P["xgb"]["single"]),
        row("LightGBM", P["lgb"]["single"]),
        row("CatBoost (laptop GPU)", P["cb"]["single"]),
        row(f"PyTorch network, {M['parameters']:,} parameters (laptop GPU)", P["mlp"]["single"]),
        row("Blend of the models, **before** the city-valuation adjustment", P["blend"]["single"]),
        row("**Final: blend + city-valuation adjustment**", P["final"]["single"]),
        "",
        "| Final model, 2023 | Sales | R² (95% range) | Typical error (95% range) |",
        "|---|---|---|---|",
    ]
    for name, g in G.items():
        out.append(f"| {name} | {g['n']:,} | {rng(g)} | {err(g)} |")
    w = ", ".join(f"{NAMES[k]} {v:.2f}" for k, v in FIN["blend_weights"].items())
    out += [
        "",
        f"**Blend vs final.** {BLEND_VS_FINAL} Blend weights, chosen on 2022: {w}.",
        "",
        "**2022 validation vs 2023 test** (single-property sales; the blend is **before** the city-valuation "
        "adjustment):",
        "",
        "| Model | 2022 R² | 2023 R² | 2022 typical error | 2023 typical error |",
        "|---|---|---|---|---|",
    ]
    for k, v in VT.items():
        out.append(f"| {NAMES[k]} | {v['r2_2022']:.3f} | {v['r2_2023']:.3f} | {v['median_ape_2022']:.1f}% | "
                   f"{v['median_ape_2023']:.1f}% |")
    out += ["", f"**How 2023 was used.** {EXPLORATION}", "",
            "Bulk deals have no unit-level price to predict, and co-op apartments have no unit size in public data; "
            "both stay hard. Full details: `results/improved/final_results.json` and `bootstrap_2023.json`."]
    return "\n".join(out)


if __name__ == "__main__":
    path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "README.md"))
    text = open(path, encoding="utf-8").read()
    a, b = "<!-- accuracy:start -->", "<!-- accuracy:end -->"
    assert text.count(a) == 1 and text.count(b) == 1, "README markers missing"
    i, j = text.index(a) + len(a), text.index(b)
    open(path, "w", encoding="utf-8").write(text[:i] + "\n" + readme_section() + "\n" + text[j:])
    print("README accuracy section updated")
