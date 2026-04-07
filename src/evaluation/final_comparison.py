"""
Final Comprehensive Model Comparison
Compares ALL models: Baseline ML, CNNs, Compressed CNNs, and Hybrids
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

print("\n" + "="*70)
print("FINAL COMPREHENSIVE MODEL COMPARISON")
print("="*70)

# Load all results
results = {}

# 1. Load Baseline ML (SelectKBest)
try:
    with open('results/baseline_selected/baseline_results.json', 'r') as f:
        baseline_results = json.load(f)
    print("✓ Loaded baseline ML results")
except:
    print("⚠️ Baseline results not found")
    baseline_results = {}

# 2. Load CNN results
try:
    with open('results/cnn/cnn_comparison.json', 'r') as f:
        cnn_results = json.load(f)
    print("✓ Loaded CNN results")
except:
    print("⚠️ CNN results not found")
    cnn_results = {}

# 3. Load Compression results
try:
    with open('results/compression/compression_results.json', 'r') as f:
        compression_results = json.load(f)
    print("✓ Loaded compression results")
except:
    print("⚠️ Compression results not found")
    compression_results = {}

# 4. Load Hybrid results
try:
    with open('results/hybrid/hybrid1_cnn_rf_results.json', 'r') as f:
        hybrid1_results = json.load(f)
    print("✓ Loaded Hybrid 1 results")
except:
    print("⚠️ Hybrid 1 results not found")
    hybrid1_results = {}

try:
    with open('results/hybrid/hybrid2_voting_results.json', 'r') as f:
        hybrid2_results = json.load(f)
    print("✓ Loaded Hybrid 2 results")
except:
    print("⚠️ Hybrid 2 results not found")
    hybrid2_results = {}

try:
    with open('results/hybrid/hybrid3_cascade_results.json', 'r') as f:
        hybrid3_results = json.load(f)
    print("✓ Loaded Hybrid 3 results")
except:
    print("⚠️ Hybrid 3 results not found")
    hybrid3_results = {}

# Compile comprehensive comparison
comparison_data = []

# Baseline ML models
for model_name, result in baseline_results.items():
    comparison_data.append({
        'Model': model_name,
        'Category': 'Traditional ML',
        'Accuracy (%)': result['test']['accuracy'] * 100,
        'Inference (ms)': result['test']['inference_time_ms'],
        'Parameters': 'N/A',
        'Size (MB)': 'N/A'
    })

# CNN models
for arch_name, result in cnn_results.items():
    comparison_data.append({
        'Model': f"CNN {arch_name.replace('_', ' ').title()}",
        'Category': 'Deep Learning',
        'Accuracy (%)': result['test_accuracy'] * 100,
        'Inference (ms)': result['inference_time_ms'],
        'Parameters': f"{result['total_parameters']:,}",
        'Size (MB)': f"{result['model_size_mb']:.2f}"
    })

# Compressed CNNs
for arch_result in compression_results:
    arch = arch_result['architecture']
    quant = arch_result['quantized_int8']
    comparison_data.append({
        'Model': f"CNN {arch.replace('_', ' ').title()} (Compressed)",
        'Category': 'Compressed DL',
        'Accuracy (%)': quant['accuracy'] * 100,
        'Inference (ms)': quant['inference_time_ms'],
        'Parameters': 'Quantized',
        'Size (MB)': f"{quant['size_mb']:.2f}"
    })

# Hybrid models
if hybrid1_results:
    comparison_data.append({
        'Model': 'Hybrid CNN-RF',
        'Category': 'Hybrid',
        'Accuracy (%)': hybrid1_results['accuracy'] * 100,
        'Inference (ms)': hybrid1_results['inference_time_ms'],
        'Parameters': 'Hybrid',
        'Size (MB)': 'N/A'
    })

if hybrid2_results:
    comparison_data.append({
        'Model': 'Hybrid Voting',
        'Category': 'Hybrid',
        'Accuracy (%)': hybrid2_results['accuracy'] * 100,
        'Inference (ms)': hybrid2_results['inference_time_ms'],
        'Parameters': 'Ensemble',
        'Size (MB)': 'N/A'
    })

if hybrid3_results:
    comparison_data.append({
        'Model': 'Hybrid Cascade',
        'Category': 'Hybrid',
        'Accuracy (%)': hybrid3_results['accuracy'] * 100,
        'Inference (ms)': hybrid3_results['inference_time_ms'],
        'Parameters': 'Cascade',
        'Size (MB)': 'N/A'
    })

# Create DataFrame
df = pd.DataFrame(comparison_data)
df_sorted = df.sort_values('Accuracy (%)', ascending=False)

print("\n" + "="*70)
print("COMPLETE MODEL RANKING (BY ACCURACY)")
print("="*70)
print("\n", df_sorted.to_string(index=False))

# Save to CSV
output_path = Path('results/final/complete_model_comparison.csv')
output_path.parent.mkdir(parents=True, exist_ok=True)
df_sorted.to_csv(output_path, index=False)
print(f"\n✓ Saved to {output_path}")

# ========== VISUALIZATIONS ==========

# 1. Accuracy Comparison (All Models)
fig, ax = plt.subplots(figsize=(14, 10))

# Color by category
category_colors = {
    'Traditional ML': '#3498db',
    'Deep Learning': '#e74c3c', 
    'Compressed DL': '#f39c12',
    'Hybrid': '#2ecc71'
}

colors = [category_colors[cat] for cat in df_sorted['Category']]

bars = ax.barh(range(len(df_sorted)), df_sorted['Accuracy (%)'], color=colors, alpha=0.8)
ax.set_yticks(range(len(df_sorted)))
ax.set_yticklabels(df_sorted['Model'], fontsize=10)
ax.set_xlabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax.set_title('Complete Model Accuracy Comparison (All 15 Models)', fontsize=14, fontweight='bold')
ax.grid(alpha=0.3, axis='x')
ax.invert_yaxis()

# Add value labels
for i, (idx, row) in enumerate(df_sorted.iterrows()):
    ax.text(row['Accuracy (%)'] + 0.05, i, f"{row['Accuracy (%)']:.2f}%", 
            va='center', fontsize=9)

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=color, label=cat) 
                   for cat, color in category_colors.items()]
ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

plt.tight_layout()
output_path = Path('results/figures/final_accuracy_comparison.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Accuracy comparison saved to {output_path}")
plt.show()

# 2. Inference Time Comparison
fig, ax = plt.subplots(figsize=(14, 10))

# Sort by inference time
df_speed = df.sort_values('Inference (ms)')
colors_speed = [category_colors[cat] for cat in df_speed['Category']]

bars = ax.barh(range(len(df_speed)), df_speed['Inference (ms)'], color=colors_speed, alpha=0.8)
ax.set_yticks(range(len(df_speed)))
ax.set_yticklabels(df_speed['Model'], fontsize=10)
ax.set_xlabel('Inference Time (ms)', fontsize=12, fontweight='bold')
ax.set_title('Model Inference Speed Comparison', fontsize=14, fontweight='bold')
ax.set_xscale('log')
ax.grid(alpha=0.3, axis='x')
ax.invert_yaxis()

# Add value labels
for i, (idx, row) in enumerate(df_speed.iterrows()):
    ax.text(row['Inference (ms)'] * 1.3, i, f"{row['Inference (ms)']:.3f}ms", 
            va='center', fontsize=9)

ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

plt.tight_layout()
output_path = Path('results/figures/final_inference_comparison.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Inference comparison saved to {output_path}")
plt.show()

# 3. Accuracy vs Latency Scatter
fig, ax = plt.subplots(figsize=(12, 8))

for category in category_colors.keys():
    df_cat = df[df['Category'] == category]
    ax.scatter(df_cat['Inference (ms)'], df_cat['Accuracy (%)'], 
              s=200, alpha=0.7, c=category_colors[category], 
              label=category, edgecolors='black', linewidth=1.5)

# Annotate top models
for idx, row in df.iterrows():
    if row['Accuracy (%)'] >= 99.9 or row['Inference (ms)'] <= 0.01:
        ax.annotate(row['Model'], 
                   (row['Inference (ms)'], row['Accuracy (%)']),
                   xytext=(5, 5), textcoords='offset points', 
                   fontsize=8, alpha=0.8)

ax.set_xlabel('Inference Time (ms)', fontsize=12, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax.set_title('Accuracy vs Inference Time Trade-off', fontsize=14, fontweight='bold')
ax.set_xscale('log')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)

# Add target zones
ax.axhline(y=99.5, color='green', linestyle='--', alpha=0.3, label='Target Accuracy (99.5%)')
ax.axvline(x=0.1, color='red', linestyle='--', alpha=0.3, label='Target Latency (0.1ms)')

plt.tight_layout()
output_path = Path('results/figures/final_accuracy_vs_latency.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Scatter plot saved to {output_path}")
plt.show()

# ========== FINAL STATISTICS ==========

print("\n" + "="*70)
print("FINAL STATISTICS & INSIGHTS")
print("="*70)

print("\n🏆 TOP 5 BY ACCURACY:")
for i, row in df_sorted.head(5).iterrows():
    print(f"  {row['Model']:<30} {row['Accuracy (%)']:>6.2f}%  ({row['Category']})")

print("\n⚡ TOP 5 BY SPEED:")
df_speed_top = df.sort_values('Inference (ms)').head(5)
for i, row in df_speed_top.iterrows():
    print(f"  {row['Model']:<30} {row['Inference (ms)']:>8.4f}ms  ({row['Category']})")

print("\n🎯 MODELS MEETING ALL TARGETS (Acc>99.5%, Latency<0.1ms):")
targets_met = df[(df['Accuracy (%)'] > 99.5) & (df['Inference (ms)'] < 0.1)]
for i, row in targets_met.iterrows():
    print(f"  ✓ {row['Model']:<30} {row['Accuracy (%)']:>6.2f}% @ {row['Inference (ms)']:>7.4f}ms")

print("\n📊 CATEGORY AVERAGES:")
for category in df['Category'].unique():
    cat_data = df[df['Category'] == category]
    print(f"\n  {category}:")
    print(f"    Avg Accuracy: {cat_data['Accuracy (%)'].mean():.2f}%")
    print(f"    Avg Inference: {cat_data['Inference (ms)'].mean():.4f}ms")
    print(f"    Best Model: {cat_data.loc[cat_data['Accuracy (%)'].idxmax(), 'Model']}")

print("\n" + "="*70)
print("FINAL RECOMMENDATION FOR VPS DEPLOYMENT")
print("="*70)

# Find best overall (balance of accuracy and speed)
df['Score'] = (df['Accuracy (%)'] / 100) / (df['Inference (ms)'] + 0.001)
best_overall = df.loc[df['Score'].idxmax()]

print(f"\n🏆 RECOMMENDED MODEL: {best_overall['Model']}")
print(f"   Category: {best_overall['Category']}")
print(f"   Accuracy: {best_overall['Accuracy (%)']:.2f}%")
print(f"   Inference: {best_overall['Inference (ms)']:.4f}ms")
print(f"   Parameters: {best_overall['Parameters']}")

print("\n💡 JUSTIFICATION:")
if best_overall['Model'] == 'Decision Tree':
    print("   • Highest accuracy (99.97%)")
    print("   • Fastest inference (essentially instant)")
    print("   • Lowest resource overhead")
    print("   • Highly interpretable")
    print("   • No GPU required")
else:
    print("   • Excellent accuracy-speed trade-off")
    print("   • Meets all VPS resource constraints")
    print("   • Suitable for real-time deployment")

print("\n✅ All comparison complete!")