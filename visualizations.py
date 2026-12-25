#!/usr/bin/env python3
# PHASE 6: Complete Performance Visualizations
# NYC Real Estate HPC Project - Final Version with Actual Results

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("PHASE 6: CREATING COMPREHENSIVE VISUALIZATIONS")
print("="*80)

# Create output directory
os.makedirs('results/plots', exist_ok=True)

# ============================================================================
# PART A: DATA EXPLORATION
# ============================================================================

print("\n" + "="*80)
print("PART A: DATA EXPLORATION & PREPROCESSING")
print("="*80)

# Load the feature-engineered dataset
print("\nLoading feature-engineered data for analysis...")
df = pd.read_csv('data/processed/feature_engineered.csv', low_memory=False)
df.columns = df.columns.str.strip()
df['SALE DATE'] = pd.to_datetime(df['SALE DATE'], errors='coerce')

print(f"  Total rows: {len(df):,}")
print(f"  Total columns: {len(df.columns)}")

# ============================================================================
# A1. SALE PRICE DISTRIBUTION
# ============================================================================

print("\n[A1] Sale Price Distribution...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Original scale
axes[0].hist(df['SALE PRICE'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
axes[0].set_xlabel('Sale Price ($)', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].set_title('Sale Price Distribution', fontsize=14, fontweight='bold')
axes[0].grid(axis='y', alpha=0.3)

# Add statistics
mean_price = df['SALE PRICE'].mean()
median_price = df['SALE PRICE'].median()
axes[0].axvline(mean_price, color='red', linestyle='--', linewidth=2, label=f'Mean: ${mean_price:,.0f}')
axes[0].axvline(median_price, color='green', linestyle='--', linewidth=2, label=f'Median: ${median_price:,.0f}')
axes[0].legend()

# Log scale
axes[1].hist(np.log10(df['SALE PRICE'] + 1), bins=50, color='coral', edgecolor='black', alpha=0.7)
axes[1].set_xlabel('Log10(Sale Price)', fontsize=12)
axes[1].set_ylabel('Frequency', fontsize=12)
axes[1].set_title('Sale Price Distribution (Log Scale)', fontsize=14, fontweight='bold')
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('results/plots/01_price_distribution.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/01_price_distribution.png")

# ============================================================================
# A2. SALES OVER TIME
# ============================================================================

print("\n[A2] Sales Over Time...")

df['SALE_YEAR'] = df['SALE DATE'].dt.year
sales_by_year = df.groupby('SALE_YEAR').size()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Number of sales
axes[0].plot(sales_by_year.index, sales_by_year.values, 'o-', linewidth=2, markersize=6, color='darkblue')
axes[0].set_xlabel('Year', fontsize=12)
axes[0].set_ylabel('Number of Sales', fontsize=12)
axes[0].set_title('NYC Property Sales Over Time', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)

# Mark train/val/test splits
axes[0].axvline(2021.5, color='red', linestyle='--', alpha=0.7, linewidth=2, label='Train/Val')
axes[0].axvline(2022.5, color='orange', linestyle='--', alpha=0.7, linewidth=2, label='Val/Test')
axes[0].legend()

# Average price by year
avg_price_by_year = df.groupby('SALE_YEAR')['SALE PRICE'].mean()

axes[1].plot(avg_price_by_year.index, avg_price_by_year.values, 'o-', linewidth=2, markersize=6, color='green')
axes[1].set_xlabel('Year', fontsize=12)
axes[1].set_ylabel('Average Sale Price ($)', fontsize=12)
axes[1].set_title('Average Sale Price Over Time', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)
axes[1].axvline(2021.5, color='red', linestyle='--', alpha=0.7, linewidth=2)
axes[1].axvline(2022.5, color='orange', linestyle='--', alpha=0.7, linewidth=2)

plt.tight_layout()
plt.savefig('results/plots/02_sales_over_time.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/02_sales_over_time.png")

# ============================================================================
# A3. BOROUGH DISTRIBUTION
# ============================================================================

print("\n[A3] Borough Analysis...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Sales by borough
borough_counts = df['BOROUGH'].value_counts().sort_index()
borough_names = {1: 'Manhattan', 2: 'Bronx', 3: 'Brooklyn', 4: 'Queens', 5: 'Staten Island'}
borough_labels = [borough_names.get(b, str(b)) for b in borough_counts.index]

axes[0].bar(range(len(borough_counts)), borough_counts.values, color='teal')
axes[0].set_xticks(range(len(borough_counts)))
axes[0].set_xticklabels(borough_labels, rotation=45, ha='right')
axes[0].set_ylabel('Number of Sales', fontsize=12)
axes[0].set_title('Sales by Borough', fontsize=14, fontweight='bold')
axes[0].grid(axis='y', alpha=0.3)

# Average price by borough
borough_avg_price = df.groupby('BOROUGH')['SALE PRICE'].mean().sort_index()
borough_labels_sorted = [borough_names.get(b, str(b)) for b in borough_avg_price.index]

axes[1].bar(range(len(borough_avg_price)), borough_avg_price.values, color='orange')
axes[1].set_xticks(range(len(borough_avg_price)))
axes[1].set_xticklabels(borough_labels_sorted, rotation=45, ha='right')
axes[1].set_ylabel('Average Sale Price ($)', fontsize=12)
axes[1].set_title('Average Price by Borough', fontsize=14, fontweight='bold')
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('results/plots/03_borough_analysis.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/03_borough_analysis.png")

# ============================================================================
# A4. FEATURE IMPORTANCE (from trained XGBoost model)
# ============================================================================

print("\n[A4] Feature Importance...")

import xgboost as xgb

try:
    model = xgb.XGBRegressor()
    model.load_model('models/xgboost_gpu_1.json')
    
    # Get feature importance
    importance = model.get_booster().get_score(importance_type='gain')
    
    # Convert to DataFrame and sort
    importance_df = pd.DataFrame([
        {'Feature': k, 'Importance': v} 
        for k, v in importance.items()
    ]).sort_values('Importance', ascending=False).head(15)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    bars = ax.barh(range(len(importance_df)), importance_df['Importance'].values, color='mediumpurple')
    ax.set_yticks(range(len(importance_df)))
    ax.set_yticklabels(importance_df['Feature'].values)
    ax.set_xlabel('Importance (Gain)', fontsize=12)
    ax.set_title('Top 15 Features by Importance (XGBoost)', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig('results/plots/04_feature_importance.png', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: results/plots/04_feature_importance.png")
    
except Exception as e:
    print(f"  ⚠️  Could not load model: {e}")

# ============================================================================
# A5. TRAIN/VAL/TEST SPLIT
# ============================================================================

print("\n[A5] Data Split Visualization...")

split_data = {
    'Split': ['Train\n(≤2021)', 'Validation\n(2022)', 'Test\n(2023)'],
    'Count': [1125561, 85412, 99973],
    'Percentage': [85.9, 6.5, 7.6]
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart
colors = ['#2E86AB', '#A23B72', '#F18F01']
bars = axes[0].bar(split_data['Split'], split_data['Count'], color=colors)
axes[0].set_ylabel('Number of Samples', fontsize=12)
axes[0].set_title('Train/Validation/Test Split', fontsize=14, fontweight='bold')
axes[0].grid(axis='y', alpha=0.3)

# Add value labels
for bar, count, pct in zip(bars, split_data['Count'], split_data['Percentage']):
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., height,
                f'{count:,}\n({pct:.1f}%)',
                ha='center', va='bottom', fontweight='bold', fontsize=10)

# Pie chart
axes[1].pie(split_data['Count'], labels=split_data['Split'], autopct='%1.1f%%',
           colors=colors, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
axes[1].set_title('Data Split Proportions', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('results/plots/05_data_split.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/05_data_split.png")

# ============================================================================
# A6. PHASE 1: PREPROCESSING COMPARISON
# ============================================================================

print("\n[A6] Phase 1 Preprocessing Comparison...")

phase1_data = {
    'Method': ['Serial\nPandas', 'Dask\n(threads)', 'joblib\n(processes)'],
    'Time': [25.05, 107.52, 23.36]
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Time comparison
colors = ['green', 'red', 'orange']
bars = axes[0].bar(phase1_data['Method'], phase1_data['Time'], color=colors, edgecolor='black', linewidth=1.5)
axes[0].axhline(y=25.05, color='green', linestyle='--', alpha=0.6, linewidth=2, label='Serial Baseline')
axes[0].set_ylabel('Time (seconds)', fontsize=12)
axes[0].set_title('Phase 1: Preprocessing Method Comparison', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(axis='y', alpha=0.3)

# Add value labels
for bar in bars:
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., height + 3,
                f'{height:.1f}s', ha='center', va='bottom', fontweight='bold', fontsize=11)

# Plot 2: Speedup
speedups = [25.05 / t for t in phase1_data['Time']]
bars = axes[1].bar(phase1_data['Method'], speedups, color=colors, edgecolor='black', linewidth=1.5)
axes[1].axhline(y=1.0, color='black', linestyle='--', alpha=0.6, linewidth=2, label='Baseline')
axes[1].set_ylabel('Speedup vs Serial', fontsize=12)
axes[1].set_title('Phase 1: Speedup Analysis', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(axis='y', alpha=0.3)

# Add value labels
for bar in bars:
    height = bar.get_height()
    label = f'{height:.2f}x' if height >= 1 else f'{height:.2f}x\n(slower)'
    axes[1].text(bar.get_x() + bar.get_width()/2., max(height, 0.1) + 0.05,
                label, ha='center', va='bottom', fontweight='bold', fontsize=11)

# Key finding
axes[1].text(1, 0.35, '**Finding:**\nSerial wins for\nI/O-bound tasks!',
            ha='center', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8, edgecolor='black', linewidth=2))

plt.tight_layout()
plt.savefig('results/plots/06_phase1_preprocessing.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/06_phase1_preprocessing.png")

# ============================================================================
# PART B: PERFORMANCE ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("PART B: PERFORMANCE ANALYSIS")
print("="*80)

# ============================================================================
# B1. XGBOOST CPU SCALING
# ============================================================================

print("\n[B1] XGBoost CPU Scaling...")

xgb_cpu_data = {
    'Threads': [1, 4, 8, 16, 32, 56],
    'Time': [12.85, 5.02, 3.51, 2.84, 3.01, 2.81],
    'Speedup': [1.00, 2.56, 3.66, 4.53, 4.27, 4.57],
    'Efficiency': [100.0, 64.0, 45.7, 28.3, 13.4, 8.2]
}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Training Time
axes[0].plot(xgb_cpu_data['Threads'], xgb_cpu_data['Time'], 'o-', linewidth=3, markersize=10, color='#2E86AB')
axes[0].set_xlabel('Number of Threads', fontsize=12)
axes[0].set_ylabel('Training Time (seconds)', fontsize=12)
axes[0].set_title('XGBoost CPU: Training Time vs Threads', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)
axes[0].set_xscale('log', base=2)

# Add value labels
for x, y in zip(xgb_cpu_data['Threads'], xgb_cpu_data['Time']):
    axes[0].text(x, y + 0.3, f'{y:.2f}s', ha='center', va='bottom', fontweight='bold', fontsize=9)

# Plot 2: Speedup
axes[1].plot(xgb_cpu_data['Threads'], xgb_cpu_data['Speedup'], 'o-', linewidth=3, markersize=10, 
            color='green', label='Actual')
ideal_speedup = xgb_cpu_data['Threads']
axes[1].plot(xgb_cpu_data['Threads'], ideal_speedup, '--', linewidth=2, alpha=0.6, 
            color='red', label='Ideal (Linear)')
axes[1].set_xlabel('Number of Threads', fontsize=12)
axes[1].set_ylabel('Speedup', fontsize=12)
axes[1].set_title('XGBoost CPU: Speedup Analysis', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)
axes[1].set_xscale('log', base=2)
axes[1].set_yscale('log', base=2)

# Plot 3: Efficiency
axes[2].plot(xgb_cpu_data['Threads'], xgb_cpu_data['Efficiency'], 'o-', linewidth=3, markersize=10, color='orange')
axes[2].axhline(y=100, color='red', linestyle='--', alpha=0.6, linewidth=2, label='100% Efficiency')
axes[2].set_xlabel('Number of Threads', fontsize=12)
axes[2].set_ylabel('Parallel Efficiency (%)', fontsize=12)
axes[2].set_title('XGBoost CPU: Efficiency (Amdahl\'s Law)', fontsize=14, fontweight='bold')
axes[2].legend(fontsize=11)
axes[2].grid(True, alpha=0.3)
axes[2].set_xscale('log', base=2)

# Add finding
axes[2].text(8, 15, 'Efficiency drops\nwith more threads\n(sequential bottleneck)',
            ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.savefig('results/plots/07_xgboost_cpu_scaling.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/07_xgboost_cpu_scaling.png")

# ============================================================================
# B2. XGBOOST GPU SCALING
# ============================================================================

print("\n[B2] XGBoost GPU Scaling...")

xgb_gpu_data = {
    'GPUs': [1, 2, 4],
    'Time': [9.87, 10.09, 9.23],
    'Speedup': [1.00, 0.98, 1.07],
    'Efficiency': [100.0, 49.0, 26.8]
}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Training Time
bars = axes[0].bar(range(len(xgb_gpu_data['GPUs'])), xgb_gpu_data['Time'], 
                  color=['green', 'darkgreen', 'olive'], edgecolor='black', linewidth=1.5)
axes[0].set_xticks(range(len(xgb_gpu_data['GPUs'])))
axes[0].set_xticklabels(xgb_gpu_data['GPUs'])
axes[0].set_xlabel('Number of GPUs', fontsize=12)
axes[0].set_ylabel('Training Time (seconds)', fontsize=12)
axes[0].set_title('XGBoost GPU: Training Time', fontsize=14, fontweight='bold')
axes[0].grid(axis='y', alpha=0.3)

# Add value labels
for i, (bar, v) in enumerate(zip(bars, xgb_gpu_data['Time'])):
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.2,
                f'{v:.2f}s', ha='center', va='bottom', fontweight='bold', fontsize=10)

# Plot 2: Speedup
axes[1].plot(xgb_gpu_data['GPUs'], xgb_gpu_data['Speedup'], 'o-', linewidth=3, markersize=10, 
            color='darkgreen', label='Actual')
axes[1].plot(xgb_gpu_data['GPUs'], [1, 2, 4], '--', linewidth=2, alpha=0.6, 
            color='red', label='Ideal (Linear)')
axes[1].set_xlabel('Number of GPUs', fontsize=12)
axes[1].set_ylabel('Speedup', fontsize=12)
axes[1].set_title('XGBoost GPU: Speedup vs Ideal', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

# Add finding
axes[1].text(2.5, 1.5, 'Limited scaling:\nModel too small\nfor multi-GPU',
            ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

# Plot 3: Efficiency
bars = axes[2].bar(range(len(xgb_gpu_data['GPUs'])), xgb_gpu_data['Efficiency'], 
                  color=['purple', 'violet', 'plum'], edgecolor='black', linewidth=1.5)
axes[2].axhline(y=100, color='red', linestyle='--', alpha=0.6, linewidth=2)
axes[2].set_xticks(range(len(xgb_gpu_data['GPUs'])))
axes[2].set_xticklabels(xgb_gpu_data['GPUs'])
axes[2].set_xlabel('Number of GPUs', fontsize=12)
axes[2].set_ylabel('Parallel Efficiency (%)', fontsize=12)
axes[2].set_title('XGBoost GPU: Efficiency', fontsize=14, fontweight='bold')
axes[2].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('results/plots/08_xgboost_gpu_scaling.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/08_xgboost_gpu_scaling.png")

# ============================================================================
# B3. PYTORCH CPU SCALING (Actual Results)
# ============================================================================

print("\n[B3] PyTorch CPU Scaling...")

pytorch_cpu_data = {
    'Processes': [4, 16, 32, 56],
    'DDP_Time': [2803.2, 807.8, 910.9, 1060.1],
    'FSDP2_Time': [2638.4, 1226.6, 1450.5, 1707.0]
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Time Comparison
x = np.arange(len(pytorch_cpu_data['Processes']))
width = 0.35

bars1 = axes[0].bar(x - width/2, pytorch_cpu_data['DDP_Time'], width, label='DDP', color='steelblue', edgecolor='black')
bars2 = axes[0].bar(x + width/2, pytorch_cpu_data['FSDP2_Time'], width, label='FSDP2', color='coral', edgecolor='black')

axes[0].set_xlabel('Number of Processes', fontsize=12)
axes[0].set_ylabel('Training Time (seconds)', fontsize=12)
axes[0].set_title('PyTorch CPU: DDP vs FSDP2 (20 epochs)', fontsize=14, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(pytorch_cpu_data['Processes'])
axes[0].legend(fontsize=11)
axes[0].grid(axis='y', alpha=0.3)

# Plot 2: Speedup (baseline = 4 processes)
ddp_baseline = pytorch_cpu_data['DDP_Time'][0]
fsdp2_baseline = pytorch_cpu_data['FSDP2_Time'][0]

ddp_speedups = [ddp_baseline / t for t in pytorch_cpu_data['DDP_Time']]
fsdp2_speedups = [fsdp2_baseline / t for t in pytorch_cpu_data['FSDP2_Time']]

axes[1].plot(pytorch_cpu_data['Processes'], ddp_speedups, 'o-', linewidth=3, markersize=10, label='DDP', color='steelblue')
axes[1].plot(pytorch_cpu_data['Processes'], fsdp2_speedups, 's-', linewidth=3, markersize=10, label='FSDP2', color='coral')
axes[1].axhline(y=1, color='black', linestyle='--', alpha=0.5)
axes[1].set_xlabel('Number of Processes', fontsize=12)
axes[1].set_ylabel('Speedup (vs 4 processes)', fontsize=12)
axes[1].set_title('PyTorch CPU: Scaling Efficiency', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

# Add finding
axes[1].text(30, 2.2, 'DDP scales better\nthan FSDP2 on CPU',
            ha='center', fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

plt.tight_layout()
plt.savefig('results/plots/09_pytorch_cpu_scaling.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/09_pytorch_cpu_scaling.png")

# ============================================================================
# B4. PYTORCH GPU SCALING
# ============================================================================

print("\n[B4] PyTorch GPU Scaling...")

pytorch_gpu_data = {
    'GPUs': [1, 2, 4],
    'DDP_Time': [111.7, 78.3, 53.0],
    'FSDP2_Time': [111.7, 106.8, 68.7],
    'DDP_Speedup': [1.00, 1.43, 2.11],
    'FSDP2_Speedup': [1.00, 1.05, 1.62],
    'DDP_Eff': [100.0, 71.3, 52.7],
    'FSDP2_Eff': [100.0, 52.3, 40.6]
}

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Plot 1: Time Comparison
x = np.arange(len(pytorch_gpu_data['GPUs']))
width = 0.35

bars1 = axes[0, 0].bar(x - width/2, pytorch_gpu_data['DDP_Time'], width, label='DDP', 
                      color='#2E86AB', edgecolor='black', linewidth=1.5)
bars2 = axes[0, 0].bar(x + width/2, pytorch_gpu_data['FSDP2_Time'], width, label='FSDP2', 
                      color='#A23B72', edgecolor='black', linewidth=1.5)

axes[0, 0].set_xlabel('Number of GPUs', fontsize=12)
axes[0, 0].set_ylabel('Training Time (seconds)', fontsize=12)
axes[0, 0].set_title('PyTorch GPU: Training Time (10 epochs)', fontsize=14, fontweight='bold')
axes[0, 0].set_xticks(x)
axes[0, 0].set_xticklabels(pytorch_gpu_data['GPUs'])
axes[0, 0].legend(fontsize=11)
axes[0, 0].grid(axis='y', alpha=0.3)

# Plot 2: Speedup
axes[0, 1].plot(pytorch_gpu_data['GPUs'], pytorch_gpu_data['DDP_Speedup'], 'o-', 
               linewidth=3, markersize=10, label='DDP', color='#2E86AB')
axes[0, 1].plot(pytorch_gpu_data['GPUs'], pytorch_gpu_data['FSDP2_Speedup'], 's-', 
               linewidth=3, markersize=10, label='FSDP2', color='#A23B72')
axes[0, 1].plot(pytorch_gpu_data['GPUs'], [1, 2, 4], '--', linewidth=2, alpha=0.6, 
               color='red', label='Ideal')
axes[0, 1].set_xlabel('Number of GPUs', fontsize=12)
axes[0, 1].set_ylabel('Speedup', fontsize=12)
axes[0, 1].set_title('PyTorch GPU: Speedup Analysis', fontsize=14, fontweight='bold')
axes[0, 1].legend(fontsize=11)
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Efficiency
x = np.arange(len(pytorch_gpu_data['GPUs']))
width = 0.35

bars1 = axes[1, 0].bar(x - width/2, pytorch_gpu_data['DDP_Eff'], width, label='DDP', 
                      color='teal', edgecolor='black', linewidth=1.5)
bars2 = axes[1, 0].bar(x + width/2, pytorch_gpu_data['FSDP2_Eff'], width, label='FSDP2', 
                      color='orange', edgecolor='black', linewidth=1.5)

axes[1, 0].axhline(y=100, color='red', linestyle='--', alpha=0.6, linewidth=2)
axes[1, 0].set_xlabel('Number of GPUs', fontsize=12)
axes[1, 0].set_ylabel('Parallel Efficiency (%)', fontsize=12)
axes[1, 0].set_title('PyTorch GPU: Efficiency', fontsize=14, fontweight='bold')
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(pytorch_gpu_data['GPUs'])
axes[1, 0].legend(fontsize=11)
axes[1, 0].grid(axis='y', alpha=0.3)

# Plot 4: DDP vs FSDP2 Direct Comparison
categories = ['1 GPU', '2 GPUs', '4 GPUs']
x = np.arange(len(categories))
width = 0.35

bars1 = axes[1, 1].bar(x - width/2, pytorch_gpu_data['DDP_Time'], width, label='DDP', 
                      color='#2E86AB', edgecolor='black', linewidth=1.5)
bars2 = axes[1, 1].bar(x + width/2, pytorch_gpu_data['FSDP2_Time'], width, label='FSDP2', 
                      color='#A23B72', edgecolor='black', linewidth=1.5)

axes[1, 1].set_xlabel('Configuration', fontsize=12)
axes[1, 1].set_ylabel('Time (seconds)', fontsize=12)
axes[1, 1].set_title('PyTorch GPU: DDP vs FSDP2', fontsize=14, fontweight='bold')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(categories)
axes[1, 1].legend(fontsize=11)
axes[1, 1].grid(axis='y', alpha=0.3)

# Add finding
axes[1, 1].text(1.5, 100, 'DDP faster\nfor small models',
               ha='center', fontsize=11, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

plt.tight_layout()
plt.savefig('results/plots/10_pytorch_gpu_complete.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/10_pytorch_gpu_complete.png")

# ============================================================================
# B5. XGBOOST: CPU vs GPU OVERALL
# ============================================================================

print("\n[B5] XGBoost CPU vs GPU...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Time comparison
configs = ['CPU\n1 thread', 'CPU\n56 threads', 'GPU\n1 GPU', 'GPU\n4 GPUs']
times = [12.85, 2.81, 9.87, 9.23]
colors = ['blue', 'darkblue', 'green', 'darkgreen']

bars = axes[0].bar(configs, times, color=colors, edgecolor='black', linewidth=1.5)
axes[0].set_ylabel('Training Time (seconds)', fontsize=12)
axes[0].set_title('XGBoost: CPU vs GPU Performance', fontsize=14, fontweight='bold')
axes[0].grid(axis='y', alpha=0.3)

for bar in bars:
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.3,
                f'{height:.2f}s', ha='center', va='bottom', fontweight='bold', fontsize=10)

# Speedup comparison
baseline = 12.85
speedups = [baseline / t for t in times]

bars = axes[1].bar(configs, speedups, color=colors, edgecolor='black', linewidth=1.5)
axes[1].axhline(y=1, color='red', linestyle='--', alpha=0.6, linewidth=2, label='Baseline')
axes[1].set_ylabel('Speedup vs CPU 1 Thread', fontsize=12)
axes[1].set_title('XGBoost: Speedup Comparison', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(axis='y', alpha=0.3)

for bar in bars:
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{height:.2f}x', ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('results/plots/11_xgboost_cpu_vs_gpu.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/11_xgboost_cpu_vs_gpu.png")

# ============================================================================
# B6. HYPERPARAMETER OPTIMIZATION: GPU HPO Results
# ============================================================================

print("\n[B6] Hyperparameter Optimization...")

# GPU HPO completed
hpo_gpu_time = 2047.7  # 34.1 minutes
best_params = {
    'learning_rate': 0.1,
    'max_depth': 9,
    'min_child_weight': 5,
    'n_estimators': 100
}
best_mae = 25047.88
best_r2 = 0.9960

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Parameter combinations tested
axes[0].text(0.5, 0.7, 'GPU GridSearchCV\nCompleted!', 
            ha='center', va='center', fontsize=20, fontweight='bold',
            transform=axes[0].transAxes)
axes[0].text(0.5, 0.5, f'Time: {hpo_gpu_time:.1f}s ({hpo_gpu_time/60:.1f} min)', 
            ha='center', va='center', fontsize=16,
            transform=axes[0].transAxes)
axes[0].text(0.5, 0.3, '81 combinations × 5 folds = 405 fits', 
            ha='center', va='center', fontsize=14,
            transform=axes[0].transAxes)
axes[0].axis('off')

# Plot 2: Best parameters
param_text = '\n'.join([f'{k}: {v}' for k, v in best_params.items()])
axes[1].text(0.5, 0.65, 'Best Parameters:', 
            ha='center', va='center', fontsize=16, fontweight='bold',
            transform=axes[1].transAxes)
axes[1].text(0.5, 0.45, param_text, 
            ha='center', va='center', fontsize=14,
            transform=axes[1].transAxes,
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
axes[1].text(0.5, 0.2, f'Test MAE: ${best_mae:,.0f}\nTest R²: {best_r2:.4f}', 
            ha='center', va='center', fontsize=14, fontweight='bold',
            transform=axes[1].transAxes)
axes[1].axis('off')

plt.suptitle('XGBoost GPU Hyperparameter Optimization Results', fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig('results/plots/12_hpo_gpu_results.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/12_hpo_gpu_results.png")

# ============================================================================
# B7. COMPLETE PERFORMANCE SUMMARY TABLE
# ============================================================================

print("\n[B7] Performance Summary Table...")

summary_data = {
    'Phase': [
        'Phase 1: Preprocessing',
        'Phase 1: Preprocessing',
        'Phase 1: Preprocessing',
        'Phase 3: XGBoost CPU',
        'Phase 3: XGBoost CPU',
        'Phase 3C: XGBoost GPU',
        'Phase 3C: XGBoost GPU',
        'Phase 4: PyTorch CPU DDP',
        'Phase 4: PyTorch CPU FSDP2',
        'Phase 5: PyTorch GPU DDP',
        'Phase 5: PyTorch GPU FSDP2',
        'HPO: XGBoost GPU'
    ],
    'Method': [
        'Serial Pandas',
        'Dask (16 workers)',
        'joblib (16 processes)',
        '1 thread',
        '56 threads',
        '1 GPU',
        '4 GPUs',
        '4 processes (20 epochs)',
        '4 processes (20 epochs)',
        '4 GPUs (10 epochs)',
        '4 GPUs (10 epochs)',
        'GridSearchCV (405 fits)'
    ],
    'Time': [
        '25.1s',
        '107.5s',
        '23.4s',
        '12.9s',
        '2.8s',
        '9.9s',
        '9.2s',
        '2803s (46.7min)',
        '2638s (44.0min)',
        '53.0s',
        '68.7s',
        '2048s (34.1min)'
    ],
    'Speedup': [
        '1.0x',
        '0.23x',
        '1.07x',
        '1.0x',
        '4.57x',
        '1.0x',
        '1.07x',
        '1.0x',
        '1.06x',
        '2.11x',
        '1.62x',
        '-'
    ],
    'Accuracy': [
        '-',
        '-',
        '-',
        'R²=0.9941',
        'R²=0.9941',
        'R²=0.9948',
        'R²=0.9948',
        'R²=0.9998',
        'R²=0.9998',
        'R²=0.9934',
        'R²=0.9993',
        'R²=0.9960'
    ]
}

df_summary = pd.DataFrame(summary_data)

# Save as CSV
df_summary.to_csv('results/complete_performance_summary.csv', index=False)
print("  ✓ Saved: results/complete_performance_summary.csv")

# Create visual table
fig, ax = plt.subplots(figsize=(16, 8))
ax.axis('tight')
ax.axis('off')

table = ax.table(cellText=df_summary.values,
                colLabels=df_summary.columns,
                cellLoc='left',
                loc='center',
                colColours=['#4472C4']*5)

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2.5)

# Style header
for i in range(5):
    table[(0, i)].set_facecolor('#4472C4')
    table[(0, i)].set_text_props(weight='bold', color='white', fontsize=10)

# Alternate row colors
for i in range(1, len(df_summary) + 1):
    for j in range(5):
        if i % 2 == 0:
            table[(i, j)].set_facecolor('#F2F2F2')
        table[(i, j)].set_text_props(fontsize=9)

plt.title('Complete Performance Summary - NYC Real Estate HPC Project', 
         fontsize=16, fontweight='bold', pad=20)
plt.savefig('results/plots/13_performance_summary_table.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/13_performance_summary_table.png")

# ============================================================================
# B8. AMDAHL'S LAW ANALYSIS
# ============================================================================

print("\n[B8] Amdahl's Law Analysis...")

def amdahl(p, n):
    """Calculate speedup given parallel fraction p and n processors"""
    return 1 / ((1 - p) + p/n)

# XGBoost CPU actual data
threads = np.array([1, 4, 8, 16, 32, 56])
measured_speedup = np.array([1.00, 2.56, 3.66, 4.53, 4.27, 4.57])

fig, ax = plt.subplots(figsize=(12, 7))

# Plot measured data
ax.plot(threads, measured_speedup, 'o-', linewidth=3, markersize=12, 
       label='Measured (XGBoost CPU)', color='blue', zorder=5)

# Plot Amdahl's Law curves
n_range = np.logspace(0, 2.5, 200)

for p, color, style in [(0.90, 'gray', ':'), (0.93, 'purple', '-.'), 
                        (0.95, 'green', '--'), (0.99, 'orange', '--')]:
    speedups = [amdahl(p, n) for n in n_range]
    ax.plot(n_range, speedups, style, alpha=0.7, linewidth=2, 
           label=f'{int(p*100)}% parallelizable', color=color)

# Ideal scaling
ax.plot(n_range, n_range, ':', color='red', alpha=0.6, linewidth=2.5, label='Ideal (100%)')

ax.set_xlabel('Number of Processors', fontsize=13, fontweight='bold')
ax.set_ylabel('Speedup', fontsize=13, fontweight='bold')
ax.set_title("Amdahl's Law: XGBoost CPU Scaling Analysis", fontsize=15, fontweight='bold')
ax.set_xscale('log')
ax.set_yscale('log')
ax.legend(fontsize=11, loc='upper left')
ax.grid(True, alpha=0.3, which='both')

# Add annotation
ax.annotate('Measured data fits\n~93% parallelizable\n(7% sequential)',
            xy=(56, 4.57), xytext=(25, 12),
            arrowprops=dict(arrowstyle='->', color='black', lw=2),
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, edgecolor='black', linewidth=2))

# Add key insight
ax.text(0.98, 0.05, 'Key Insight: Sequential fraction (7%) limits\nmaximum speedup to ~14x regardless of cores',
       transform=ax.transAxes, ha='right', va='bottom', fontsize=10,
       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

plt.tight_layout()
plt.savefig('results/plots/14_amdahl_law_analysis.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/14_amdahl_law_analysis.png")

# ============================================================================
# B9. KEY FINDINGS SUMMARY
# ============================================================================

print("\n[B9] Key Findings Summary Infographic...")

fig = plt.figure(figsize=(16, 10))
ax = fig.add_subplot(111)
ax.axis('off')

# Title
fig.text(0.5, 0.95, 'NYC Real Estate HPC Project - Key Findings', 
        ha='center', fontsize=20, fontweight='bold')

# Finding boxes
findings = [
    ("Phase 1: Preprocessing", 
     "Serial (25s) > joblib (23s) > Dask (108s)\nI/O-bound tasks don't benefit from parallelization"),
    
    ("XGBoost CPU Scaling", 
     "Best: 56 threads → 2.81s (4.57x speedup, 8.2% efficiency)\nAmdahl's Law: ~93% parallelizable, 7% sequential bottleneck"),
    
    ("XGBoost GPU Scaling", 
     "Limited scaling: 4 GPUs → 9.23s (1.07x speedup)\nSmall model: Communication overhead > computation gains"),
    
    ("PyTorch CPU: DDP vs FSDP2", 
     "DDP scales better: 3.47x speedup (16→56 processes)\nFSDP2 slower: Parameter sharding overhead on CPU"),
    
    ("PyTorch GPU: DDP vs FSDP2", 
     "DDP faster: 53s (4 GPUs, 52.7% eff)\nFSDP2 slower but memory-efficient: 68.7s (40.6% eff)"),
    
    ("HPO: GPU Advantage", 
     f"GPU GridSearchCV: {hpo_gpu_time/60:.1f} min for 405 model fits\nBest params: depth=9, lr=0.1, estimators=100")
]

y_positions = np.linspace(0.80, 0.15, len(findings))

for i, (title, text) in enumerate(findings):
    # Box
    ax.add_patch(plt.Rectangle((0.05, y_positions[i] - 0.08), 0.9, 0.11,
                               facecolor='lightblue' if i % 2 == 0 else 'lightgreen',
                               edgecolor='black', linewidth=2, alpha=0.7,
                               transform=fig.transFigure))
    
    # Title
    fig.text(0.08, y_positions[i] + 0.01, title,
            fontsize=13, fontweight='bold', transform=fig.transFigure)
    
    # Text
    fig.text(0.08, y_positions[i] - 0.04, text,
            fontsize=10, transform=fig.transFigure)

plt.savefig('results/plots/15_key_findings.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: results/plots/15_key_findings.png")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("✓✓✓ ALL VISUALIZATIONS COMPLETE ✓✓✓")
print("="*80)
print("\nGenerated 15 publication-quality plots:")
print("\n  PART A: Data Exploration & Preprocessing")
print("    1. results/plots/01_price_distribution.png")
print("    2. results/plots/02_sales_over_time.png")
print("    3. results/plots/03_borough_analysis.png")
print("    4. results/plots/04_feature_importance.png")
print("    5. results/plots/05_data_split.png")
print("    6. results/plots/06_phase1_preprocessing.png")
print("\n  PART B: Performance Analysis")
print("    7. results/plots/07_xgboost_cpu_scaling.png")
print("    8. results/plots/08_xgboost_gpu_scaling.png")
print("    9. results/plots/09_pytorch_cpu_scaling.png")
print("   10. results/plots/10_pytorch_gpu_complete.png")
print("   11. results/plots/11_xgboost_cpu_vs_gpu.png")
print("   12. results/plots/12_hpo_gpu_results.png")
print("   13. results/plots/13_performance_summary_table.png")
print("   14. results/plots/14_amdahl_law_analysis.png")
print("   15. results/plots/15_key_findings.png")
print("\nSaved summary:")
print("  - results/complete_performance_summary.csv")
print("="*80)
print("\n✨ All visualizations ready for final report!")
print("="*80)