# Understanding the NYC Real Estate Market with Parallel Computing

Course project for **CSYE 7105** at Northeastern University.
Team 20: **Sandigaru Vikram Reddy** and **Kulkarni Advait**. Instructor: Prof. Handan Liu.

**Project page with interactive charts: https://advkulkarni7.github.io/nyc-real-estate-hpc/**

We took one machine-learning pipeline, predicting New York City property sale prices from 1.3 million sales
(2003–2023), and timed it from plain pandas up to a 56-core CPU node and four NVIDIA Tesla P100 GPUs. The
question: **when does parallelism actually pay off?**

After the course we reviewed the work, found target leakage and duplicated test data in the original model,
and rebuilt the model honestly. The speed results are unchanged; the accuracy results below are the corrected ones.

## Speed results (cluster: 56-core Xeon node, 4 × Tesla P100)

| Experiment | Result |
|---|---|
| Preprocessing, 1.3M rows | Serial pandas 25.1 s, joblib (16 processes) 23.4 s, Dask (16 workers × 4 threads) 107.5 s. The work is file-bound, so parallelism did not help. |
| XGBoost on CPU, 1 → 56 threads | 12.85 s → 2.84 s at 16 threads (4.5×); 2.81 s at 56 threads (4.6×, 8% efficiency) |
| Amdahl's law fit | About 80% of the work is parallel, which caps speedup near 5×. The measured plateau of 4.6× matches. |
| XGBoost on one P100 | 9.87 s: faster than 1 CPU thread (1.3×), slower than 16 threads (3.5×). Too little work for a GPU. |
| PyTorch on CPU (DDP, Gloo) | Fastest at 16 processes (40 s per epoch); 56 processes were 31% slower than 16 |
| PyTorch on GPU (DDP, NCCL) | 11.2 s per epoch on 1 GPU → 5.3 s on 4 GPUs (2.1×). 7.6× faster per epoch than the best CPU run. |
| DDP vs FSDP2 | DDP won at every scale except 4 CPU processes. FSDP2's parameter sharding is overhead for a small network. |
| GridSearchCV on one GPU | 405 fits (81 combinations × 5 folds) in 34.1 minutes |

## Accuracy results (corrected)

<!-- accuracy:start -->
**Headline: one-family homes R² 0.86 (0.79–0.89), typical error 11.0% (10.4–11.5%); all single-property sales R² 0.70 (0.65–0.74).**

Scored on **2023 sales** (de-duplicated), after training on sales up to 2021, choosing settings on 2022 and retraining on sales up to 2022. "Single-property" means bulk deals are left out of training and of these scores, and reported separately. A sale counts as a bulk deal when the same price on the same date is recorded for more than one lot, or for more than one unit of the same lot, in the same tax block. "Typical error" is the median absolute percentage error. Ranges are 95% intervals from 1,000 resamples of whole neighborhoods, since sales in the same neighborhood move together.

| 2023 single-property sales | R² | R² (log price) | Typical error | Within 20% |
|---|---|---|---|---|
| Original features (leaked, not valid; scored on the original duplicated 2023 rows) | 0.995 | – | 2.0% | 99% |
| First leak-free model (original columns, no cleaning) | 0.52 | 0.68 | 22.3% | 45% |
| XGBoost (laptop GPU) | 0.64 | 0.78 | 15.5% | 60% |
| LightGBM | 0.66 | 0.79 | 15.4% | 60% |
| CatBoost (laptop GPU) | 0.65 | 0.78 | 15.5% | 60% |
| PyTorch network, 94,959 parameters (laptop GPU) | 0.59 | 0.75 | 17.0% | 57% |
| Blend of the models, **before** the city-valuation adjustment | 0.66 | 0.79 | 15.0% | 61% |
| **Final: blend + city-valuation adjustment** | 0.70 | 0.80 | 14.5% | 63% |

| Final model, 2023 | Sales | R² (95% range) | Typical error (95% range) |
|---|---|---|---|
| All single-property sales | 39,163 | 0.70 (0.65–0.74) | 14.5% (13.9–15.2%) |
| One-family homes | 8,226 | 0.86 (0.79–0.89) | 11.0% (10.4–11.5%) |
| Two-family homes | 6,005 | 0.80 (0.74–0.84) | 13.7% (13.1–14.3%) |
| Three-family homes | 1,454 | 0.64 (0.46–0.77) | 15.3% (14.3–16.5%) |
| Condo apartments | 8,887 | 0.77 (0.69–0.84) | 13.6% (12.6–14.6%) |
| Co-op apartments | 11,518 | 0.59 (0.56–0.64) | 17.0% (15.8–18.3%) |
| Bulk deals | 4,334 | −0.14 (−0.32 to 0.10) | 56.5% (49.0–66.0%) |
| All 2023 sales, bulk deals included | 43,497 | 0.40 (0.26–0.56) | 15.9% (15.1–16.7%) |

**Blend vs final.** The blend (R² 0.665 on 2023) is the average of the tree models before the city-valuation adjustment; the final model (R² 0.701) adds that adjustment for condo, co-op, other properties. The 2022-vs-2023 comparison uses the blend because the adjustment is trained on 2022 sales and so has no untouched 2022 score. Blend weights, chosen on 2022: XGBoost 0.25, LightGBM 0.40, CatBoost 0.35, PyTorch network 0.00.

**2022 validation vs 2023 test** (single-property sales; the blend is **before** the city-valuation adjustment):

| Model | 2022 R² | 2023 R² | 2022 typical error | 2023 typical error |
|---|---|---|---|---|
| XGBoost | 0.654 | 0.637 | 15.7% | 15.5% |
| LightGBM | 0.666 | 0.663 | 15.4% | 15.4% |
| CatBoost | 0.668 | 0.650 | 15.4% | 15.5% |
| PyTorch network | 0.622 | 0.588 | 16.3% | 17.0% |
| Blend | 0.675 | 0.665 | 15.0% | 15.0% |

**How 2023 was used.** Before the final pipeline was fixed, 2023 results were looked at during exploration, and they influenced which features were built (previous sale, city valuations). The final pipeline then made every choice on 2022 sales and scored 2023 once. The blend scores R² 0.675 on 2022 and 0.665 on 2023, so there is no sign that the 2023 score was tuned upward.

Bulk deals have no unit-level price to predict, and co-op apartments have no unit size in public data; both stay hard. Full details: `results/improved/final_results.json` and `bootstrap_2023.json`.
<!-- accuracy:end -->

## What was corrected after the course

- **Target leakage.** Ten engineered features were computed from the sale price (`PRICE_PER_SQFT`,
  `PRICE_VS_BOROUGH`, `IS_UNDERVALUED`, …) or from averages over all years including the test year. For every
  row, `BOROUGH_AVG_PRICE × (1 + PRICE_VS_BOROUGH)` equals the sale price exactly, which is why every original
  model scored R² above 0.99. They are removed in `improved/`.
- **Duplicate records.** The processed data repeated most 2022–2023 sales; 2023 had 99,973 rows but 43,497
  unique sales. 77,265 duplicates are removed in `improved/clean.py`.
- **Amdahl's law.** The report's 93% parallel / 14× ceiling does not fit the measurements; the fitted value is
  about 80% / 5×.
- **"Multi-GPU" XGBoost.** The 2- and 4-GPU runs used one device (XGBoost needs Dask for multi-GPU training);
  their identical predictions confirm it.
- **Versions.** The runs used XGBoost 2.1.4 and PyTorch 2.5.1.

`Final Report (corrected).docx` and the corrected slide deck carry these fixes; the originals are unchanged.

## Project layout

```
phase1_cpu_baselines.ipynb    preprocessing (serial, Dask, joblib), feature engineering, XGBoost CPU scaling
xgboost_gpu.py                XGBoost on GPU
Xgboost_hpo_gpu.py            GridSearchCV tuning on one GPU
phase4_pytorch_cpu.py         PyTorch DDP / FSDP2 on 4 CPU processes
phase4_cpu_16_32_56.py        PyTorch DDP / FSDP2 on 16, 32, 56 CPU processes
pytorch_gpu.py                PyTorch DDP / FSDP2 on 1, 2, 4 GPUs
visualizations.py             the 30 original charts in results/plots/
retrain_no_leakage.py         first leak-free retrain, which exposed the leak
improved/                     cleaned data, leak-free features, improved models, final scores
showcase/                     the project page (index.html), built from the result files
results/timings/              cluster timing results (JSON/CSV)
results/improved/             corrected accuracy results
models/                       original models (trained with leaked features)
models/improved/              improved PyTorch network (the three tree models exceed GitHub's file limit;
                              rebuild them with improved/train_gbm.py)
```

## Reproducing the corrected accuracy results

Requires Python 3.10+ with pandas, pyarrow, scikit-learn, XGBoost, LightGBM, CatBoost and PyTorch.
XGBoost and PyTorch use a CUDA GPU when one is available. First recreate the data (see "Data" below), then run
from the project folder:

```
python improved/download_valuations.py
python improved/clean.py
python improved/features.py
python improved/train_gbm.py
python improved/train_mlp.py
python improved/evaluate.py
python improved/bootstrap.py
python improved/accuracy_text.py
python showcase/build.py
```

`improved/download_valuations.py` fetches the NYC Department of Finance property valuation roll for fiscal year
2023 (NYC Open Data dataset `8y4t-faws`, final roll) into `data/external/nyc_dof_valuation_fy2023/`, where
`improved/features.py` reads it.

## Data

NYC Department of Finance property sales, 2003–2023 (`nyc-property-sales.csv`, 2,018,049 records). Phase 1 keeps
sales between $100K and $20M with valid dates and prices: 1,310,946 rows, 1,233,681 unique sales.

The data files are not in this repository because they exceed GitHub's file-size limit. To recreate them, put
`nyc-property-sales.csv` in the project folder and run the Phase 1 and Phase 2 cells of
`phase1_cpu_baselines.ipynb`, which write `data/processed/` (including `feature_engineered.csv`).
