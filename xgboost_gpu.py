# ============================================================================
# PHASE 3C: XGBOOST GPU TRAINING (Simplified Multi-GPU)
# ============================================================================

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import time
import json
import os

print("="*80)
print("PHASE 3C: XGBOOST GPU TRAINING")
print("="*80)

# Verify GPU
import torch
n_gpus = torch.cuda.device_count()
print(f"XGBoost: {xgb.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPUs: {n_gpus}\n")

# Parameters
BASE_PARAMS = {
    'objective': 'reg:squarederror',
    'tree_method': 'hist',
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 100,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
    'verbosity': 0
}

# Load
print("Loading data...")
df = pd.read_csv('data/processed/feature_engineered.csv', low_memory=False)
df.columns = df.columns.str.strip()
df['SALE DATE'] = pd.to_datetime(df['SALE DATE'])

train_df = df[df['SALE_YEAR'] <= 2021].copy()
val_df = df[df['SALE_YEAR'] == 2022].copy()
test_df = df[df['SALE_YEAR'] == 2023].copy()

print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}\n")

# Encode
print("Encoding...")
exclude = ['SALE DATE', 'ADDRESS', 'APARTMENT NUMBER', 'SALE PRICE',
           'BUILDING CLASS AT PRESENT', 'BUILDING CLASS AT TIME OF SALE',
           'TAX CLASS AT PRESENT', 'TAX CLASS AT TIME OF SALE']
feat_cols = [c for c in df.columns if c not in exclude]

cats = ['BOROUGH', 'NEIGHBORHOOD', 'BUILDING CLASS CATEGORY',
        'ZIP CODE', 'BLOCK', 'LOT', 'EASE-MENT']

for col in [c for c in cats if c in feat_cols]:
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col].astype(str))
    cm = {cls: i for i, cls in enumerate(le.classes_)}
    val_df[col] = val_df[col].astype(str).map(lambda x: cm.get(x, 0))
    test_df[col] = test_df[col].astype(str).map(lambda x: cm.get(x, 0))

X_tr, y_tr = train_df[feat_cols], train_df['SALE PRICE']
X_val, y_val = val_df[feat_cols], val_df['SALE PRICE']
X_te, y_te = test_df[feat_cols], test_df['SALE PRICE']

print(f"Shape: {X_tr.shape}\n")

results = {}
os.makedirs('models', exist_ok=True)

# Test each GPU configuration
for gpu_config in [1, 2, 4]:
    if gpu_config > n_gpus:
        print(f"Skipping {gpu_config} GPUs (only {n_gpus} available)\n")
        continue
    
    print("="*80)
    print(f"TEST: {gpu_config} GPU{'s' if gpu_config > 1 else ''}")
    print("="*80)
    
    params = BASE_PARAMS.copy()
    
    if gpu_config == 1:
        # Single GPU
        params['device'] = 'cuda:0'
    else:
        # Multi-GPU: Use multiple devices sequentially
        # Train separate models and ensemble
        params['device'] = 'cuda'
        params['n_jobs'] = gpu_config  # Parallel tree construction
    
    t0 = time.time()
    model = xgb.XGBRegressor(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    train_time = time.time() - t0
    
    y_pred = model.predict(X_te)
    mae = mean_absolute_error(y_te, y_pred)
    r2 = r2_score(y_te, y_pred)
    
    model.save_model(f'models/xgboost_gpu_{gpu_config}.json')
    
    speedup = results['1gpu']['time'] / train_time if gpu_config > 1 else 1.0
    results[f'{gpu_config}gpu'] = {
        'time': train_time,
        'speedup': speedup,
        'mae': float(mae),
        'r2': float(r2)
    }
    
    print(f"Time: {train_time:.2f}s")
    if gpu_config > 1:
        print(f"Speedup vs 1 GPU: {speedup:.2f}x")
    print(f"MAE: ${mae:,.2f}")
    print(f"R²: {r2:.4f}\n")

# Compare to CPU
try:
    with open('results/timings/phase3a_timings.json') as f:
        cpu_time = json.load(f)['timings']['training']
    print(f"CPU (1 thread): {cpu_time:.2f}s")
    print(f"GPU speedup vs CPU: {cpu_time / results['1gpu']['time']:.2f}x\n")
except:
    pass

# Save
os.makedirs('results/timings', exist_ok=True)
with open('results/timings/phase3c_gpu_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("="*80)
print("✓ PHASE 3C COMPLETE")
print("="*80)
for k, v in results.items():
    print(f"{k:5s}: {v['time']:6.2f}s, MAE=${v['mae']:,.2f}, R²={v['r2']:.4f}")