"""
Compare PCA vs SelectKBest Feature Selection Methods

Both PCA and SelectKBest reduce the number of input features, but they work very differently:
  - PCA creates new artificial features (principal components) that maximize variance
  - SelectKBest keeps the original features that have the strongest class-separation signal (ANOVA F-test)

This script loads baseline model results from both approaches and visualizes which one gives better accuracy and inference speed for DDoS classification.
"""
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load results
with open('results/baseline_pca/baseline_results.json', 'r') as f:
    pca_results = json.load(f)

with open('results/baseline_selected/baseline_results.json', 'r') as f:
    selected_results = json.load(f)

# Build a side-by-side comparison table so we can see at a glance
# which method wins for each model and metric
comparison_data = []

for model_name in pca_results.keys():
    if model_name in selected_results:
        comparison_data.append({
            'Model': model_name,
            'PCA Accuracy (%)': pca_results[model_name]['test']['accuracy'] * 100,
            'SelectKBest Accuracy (%)': selected_results[model_name]['test']['accuracy'] * 100,
            'PCA Inference (ms)': pca_results[model_name]['test']['inference_time_ms'],
            'SelectKBest Inference (ms)': selected_results[model_name]['test']['inference_time_ms']
        })

df = pd.DataFrame(comparison_data)

print("\n" + "="*70)
print("PCA vs SELECTKBEST COMPARISON")
print("="*70)
print("\n", df.to_string(index=False))

# Visualize
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

models = df['Model']
x = range(len(models))
width = 0.35

# Left panel: accuracy side-by-side
axes[0].bar([i - width/2 for i in x], df['PCA Accuracy (%)'], 
           width, label='PCA', alpha=0.8, color='steelblue')
axes[0].bar([i + width/2 for i in x], df['SelectKBest Accuracy (%)'], 
           width, label='SelectKBest', alpha=0.8, color='coral')
axes[0].set_xlabel('Model', fontsize=12)
axes[0].set_ylabel('Test Accuracy (%)', fontsize=12)
axes[0].set_title('Accuracy: PCA vs SelectKBest', fontsize=14, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(models, rotation=45, ha='right')
axes[0].legend()
axes[0].grid(alpha=0.3, axis='y')

# Right panel: inference time side-by-side
axes[1].bar([i - width/2 for i in x], df['PCA Inference (ms)'], 
           width, label='PCA', alpha=0.8, color='steelblue')
axes[1].bar([i + width/2 for i in x], df['SelectKBest Inference (ms)'], 
           width, label='SelectKBest', alpha=0.8, color='coral')
axes[1].set_xlabel('Model', fontsize=12)
axes[1].set_ylabel('Inference Time (ms)', fontsize=12)
axes[1].set_title('Inference Time: PCA vs SelectKBest', fontsize=14, fontweight='bold')
axes[1].set_xticks(x)
axes[1].set_xticklabels(models, rotation=45, ha='right')
axes[1].legend()
axes[1].grid(alpha=0.3, axis='y')

plt.tight_layout()

output_path = Path('results/figures/pca_vs_selectkbest.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\nComparison saved to {output_path}")

plt.show()

# Pick the winner based on average accuracy across all baseline models.
# SelectKBest usually wins for interpretability (keeps real features),
# while PCA sometimes has a slight edge on accuracy.
print("\n" + "="*70)
print("RECOMMENDATION")
print("="*70)

pca_avg = df['PCA Accuracy (%)'].mean()
selected_avg = df['SelectKBest Accuracy (%)'].mean()

print(f"\nAverage Accuracy:")
print(f"  PCA:        {pca_avg:.2f}%")
print(f"  SelectKBest: {selected_avg:.2f}%")

if pca_avg > selected_avg:
    print(f"\nWinner: PCA (by {pca_avg - selected_avg:.2f}%)")
    print("   Use PCA features for CNN models")
else:
    print(f"\nWinner: SelectKBest (by {selected_avg - pca_avg:.2f}%)")
    print("   Use SelectKBest features for interpretability")