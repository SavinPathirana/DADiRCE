import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path

# Setup styling for industry-standard looks
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
sns.set_theme(style="whitegrid", palette="muted")

# Create output directory
output_dir = Path("evaluation_plots")
output_dir.mkdir(exist_ok=True)
print(f"Visualizations will be saved to: {output_dir.absolute()}")

# ---------------------------------------------------------
# 1. Confusion Matrix Heatmap
# ---------------------------------------------------------
def plot_confusion_matrix():
    print("Generating Confusion Matrix...")
    # True values from the test script output
    labels = ['APPLICATION', 'TCP_SYN', 'UDP']
    cm = np.array([
        [2997, 0, 3],
        [2, 2998, 0],
        [3, 0, 2997]
    ])

    plt.figure(figsize=(8, 6))
    
    # Custom color map - Blues
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                     xticklabels=labels, yticklabels=labels,
                     annot_kws={"size": 14, "weight": "bold"},
                     cbar_kws={'label': 'Number of Samples'})
    
    plt.title('Hybrid CNN+RF Confusion Matrix\n(Test Set: 9,000 Samples)', pad=20, fontsize=16, fontweight='bold')
    plt.ylabel('Actual Class', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted Class', fontsize=12, fontweight='bold')
    
    # Rotate x labels for better readability
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

# ---------------------------------------------------------
# 2. Performance Metrics Bar Chart
# ---------------------------------------------------------
def plot_performance_metrics():
    print("Generating Performance Metrics Chart...")
    # True values from the test script
    metrics = ['Precision', 'Recall', 'F1-Score']
    classes = ['APPLICATION', 'TCP_SYN', 'UDP']
    
    # Values as percentages
    app_scores = [99.83, 99.90, 99.87]
    tcp_scores = [100.00, 99.93, 99.97]
    udp_scores = [99.90, 99.90, 99.90]

    x = np.arange(len(metrics))
    width = 0.25  # width of the bars

    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Colors suitable for documentation
    colors = ['#2ecc71', '#3498db', '#e74c3c']

    rects1 = ax.bar(x - width, app_scores, width, label='APPLICATION', color=colors[0])
    rects2 = ax.bar(x, tcp_scores, width, label='TCP_SYN', color=colors[1])
    rects3 = ax.bar(x + width, udp_scores, width, label='UDP', color=colors[2])

    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title('Classification Metrics by Attack Type', fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=11)
    
    # Set Y-axis limits to zoom in on the top values since they are all 99%+
    ax.set_ylim([99.5, 100.1])
    
    # Add exact values on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, rotation=45)

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_dir / 'metrics_bar_chart.png', dpi=300, bbox_inches='tight')
    plt.close()

# ---------------------------------------------------------
# 3. Feature Importance Horizontal Bar Chart
# ---------------------------------------------------------
def plot_feature_importance():
    print("Generating Feature Importance Chart...")
    # Top 5 features from the output
    features = [
        'ACK Flag Count', 
        'Source Port', 
        'Fwd Packet Length Min', 
        'Init_Win_bytes_forward', 
        'Min Packet Length'
    ]
    # Reverse order for plotting top-down
    features.reverse()
    
    weights = [0.4581, 0.3472, 0.1314, 0.0572, 0.0024]
    weights.reverse()

    plt.figure(figsize=(10, 5))
    
    # Plot horizontal bar chart
    bars = plt.barh(features, weights, color='#34495e', alpha=0.8)
    
    plt.xlabel('Importance Weight', fontsize=12, fontweight='bold')
    plt.title('Top 5 Distinguishing Network Features', fontsize=16, fontweight='bold', pad=20)
    
    # Add values to the end of the bars
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                 f'{width:.4f}', 
                 ha='left', va='center', fontsize=11)

    # Set x-axis limit slightly higher to make room for text
    plt.xlim(0, 0.55)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()

# ---------------------------------------------------------
# Execute all plots
# ---------------------------------------------------------
if __name__ == "__main__":
    plot_confusion_matrix()
    plot_performance_metrics()
    plot_feature_importance()
    print("\n✅ All visualizations generated successfully!")
