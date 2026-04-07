"""
Compare CNN Models with Baseline ML Models

This script loads the saved results from both the baseline ML training and the CNN training, 
Then produces side-by-side visualisations and a ranked summary.
It helps decide whether the CNN complexity is justified or whether a simpler ML model already meets the accuracy and latency requirements.
"""
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

print("\n" + "="*70)
print("CNN vs BASELINE COMPARISON")
print("="*70)

# Load previously saved results
with open('results/baseline_selected/baseline_results.json', 'r') as f:
    baseline_results = json.load(f)

try:
    with open('results/cnn/cnn_comparison.json', 'r') as f:
        cnn_results = json.load(f)
except FileNotFoundError:
    print("\nCNN results not found yet. Run lightweight_cnn.py first.")
    exit(1)

# Build a comparison table from both result sets
comparison_data = []

# Add baseline models
print("\nBaseline Models (SelectKBest features):")
for model_name, results in baseline_results.items():
    comparison_data.append({
        'Model': model_name,
        'Type': 'Baseline ML',
        'Accuracy (%)': results['test']['accuracy'] * 100,
        'Inference (ms)': results['test']['inference_time_ms'],
        'Parameters': 'N/A'
    })
    print(f"  {model_name:<20} Acc: {results['test']['accuracy']*100:.2f}%  "
          f"Inference: {results['test']['inference_time_ms']:.3f}ms")

# Add CNN models
print("\nCNN Models (SelectKBest features):")
for arch_name, results in cnn_results.items():
    comparison_data.append({
        'Model': f"CNN {arch_name.replace('_', ' ').title()}",
        'Type': 'Deep Learning',
        'Accuracy (%)': results['test_accuracy'] * 100,
        'Inference (ms)': results['inference_time_ms'],
        'Parameters': f"{results['total_parameters']:,}"
    })
    print(f"  CNN {arch_name:<15} Acc: {results['test_accuracy']*100:.2f}%  "
          f"Inference: {results['inference_time_ms']:.3f}ms  "
          f"Params: {results['total_parameters']:,}")

df_comparison = pd.DataFrame(comparison_data)

# Rank all models by accuracy
df_comparison_sorted = df_comparison.sort_values('Accuracy (%)', ascending=False)

print("\n" + "="*70)
print("COMPLETE RANKING")
print("="*70)
print("\n", df_comparison_sorted.to_string(index=False))

# Visualisation 1: Horizontal bar charts for accuracy and inference time
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

baseline_df = df_comparison[df_comparison['Type'] == 'Baseline ML']
cnn_df = df_comparison[df_comparison['Type'] == 'Deep Learning']

x_positions = np.arange(len(df_comparison_sorted))
colors = ['steelblue' if t == 'Baseline ML' else 'coral' 
          for t in df_comparison_sorted['Type']]

# Left panel: accuracy comparison
axes[0].barh(x_positions, df_comparison_sorted['Accuracy (%)'], 
            color=colors, alpha=0.8)
axes[0].set_yticks(x_positions)
axes[0].set_yticklabels(df_comparison_sorted['Model'])
axes[0].set_xlabel('Accuracy (%)', fontsize=12)
axes[0].set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
axes[0].grid(alpha=0.3, axis='x')
axes[0].invert_yaxis()

# Label each bar with its numeric value
for i, (idx, row) in enumerate(df_comparison_sorted.iterrows()):
    axes[0].text(row['Accuracy (%)'] + 0.3, i, 
                f"{row['Accuracy (%)']:.2f}%", 
                va='center', fontsize=9)

# Right panel: inference time comparison
inference_times = df_comparison_sorted['Inference (ms)'].values
axes[1].barh(x_positions, inference_times, color=colors, alpha=0.8)
axes[1].set_yticks(x_positions)
axes[1].set_yticklabels(df_comparison_sorted['Model'])
axes[1].set_xlabel('Inference Time (ms)', fontsize=12)
axes[1].set_title('Inference Time Comparison', fontsize=14, fontweight='bold')
axes[1].set_xscale('log')
axes[1].grid(alpha=0.3, axis='x')
axes[1].invert_yaxis()

for i, (idx, row) in enumerate(df_comparison_sorted.iterrows()):
    axes[1].text(row['Inference (ms)'] * 1.3, i, 
                f"{row['Inference (ms)']:.3f}ms", 
                va='center', fontsize=9)

# Add a legend to explain the colour coding
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='steelblue', alpha=0.8, label='Baseline ML'),
    Patch(facecolor='coral', alpha=0.8, label='Deep Learning (CNN)')
]
axes[0].legend(handles=legend_elements, loc='lower right')

plt.tight_layout()

output_path = Path('results/figures/cnn_vs_baseline_comparison.png')
output_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n✓ Comparison plot saved to {output_path}")

plt.show()

# Visualisation 2: Accuracy vs Inference Time plot
fig, ax = plt.subplots(figsize=(12, 8))

ax.scatter(baseline_df['Inference (ms)'].values, baseline_df['Accuracy (%)'].values,
          s=200, alpha=0.7, c='steelblue', marker='o', label='Baseline ML',
          edgecolors='black', linewidth=1.5)

ax.scatter(cnn_df['Inference (ms)'].values, cnn_df['Accuracy (%)'].values,
          s=200, alpha=0.7, c='coral', marker='s', label='CNN',
          edgecolors='black', linewidth=1.5)

# Annotate each point to identify individual models
for idx, row in df_comparison.iterrows():
    ax.annotate(row['Model'], 
               (row['Inference (ms)'], row['Accuracy (%)']),
               xytext=(5, 5), textcoords='offset points', 
               fontsize=9, alpha=0.8)

ax.set_xlabel('Inference Time (ms)', fontsize=12)
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Accuracy vs Inference Time Trade-off', fontsize=14, fontweight='bold')
ax.set_xscale('log')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)

# Draw target reference lines
ax.axhline(y=99.5, color='green', linestyle='--', alpha=0.3, label='Target Accuracy (99.5%)')
ax.axvline(x=0.1, color='red', linestyle='--', alpha=0.3, label='Target Latency (0.1ms)')

plt.tight_layout()

output_path = Path('results/figures/accuracy_vs_latency.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Scatter plot saved to {output_path}")

plt.show()

# Summary statistics
print("\n" + "="*70)
print("SUMMARY STATISTICS")
print("="*70)

print("\nBest Accuracy:")
best_acc = df_comparison_sorted.iloc[0]
print(f"  {best_acc['Model']}: {best_acc['Accuracy (%)']:.2f}%")

print("\nFastest Inference:")
fastest = df_comparison.loc[df_comparison['Inference (ms)'].idxmin()]
print(f"  {fastest['Model']}: {fastest['Inference (ms)']:.3f}ms")

print("\nBest Balance (Accuracy > 99.9% & Inference < 0.01ms):")
balanced = df_comparison[
    (df_comparison['Accuracy (%)'] > 99.9) & 
    (df_comparison['Inference (ms)'] < 0.01)
]
if not balanced.empty:
    for idx, row in balanced.iterrows():
        print(f"  {row['Model']}: {row['Accuracy (%)']:.2f}% @ {row['Inference (ms)']:.3f}ms")
else:
    print("  No models meet both criteria")

# Calculate a composite score that balances accuracy and speed to find the best model for VPS deployment
print("\n" + "="*70)
print("RECOMMENDATION FOR VPS DEPLOYMENT")
print("="*70)

df_comparison['Score'] = (df_comparison['Accuracy (%)'] / 100) * (1 / (df_comparison['Inference (ms)'] + 0.001))
best_overall = df_comparison.loc[df_comparison['Score'].idxmax()]

print(f"\nBest Overall Model: {best_overall['Model']}")
print(f"   Accuracy:  {best_overall['Accuracy (%)']:.2f}%")
print(f"   Inference: {best_overall['Inference (ms)']:.3f}ms")
print(f"   Type:      {best_overall['Type']}")

if best_overall['Type'] == 'Deep Learning':
    print(f"   Parameters: {best_overall['Parameters']}")
    print(f"\nCNN provides deep learning benefits with acceptable overhead")
else:
    print(f"\nTraditional ML sufficient - no need for deep learning complexity")

print("\nAnalysis complete!")
