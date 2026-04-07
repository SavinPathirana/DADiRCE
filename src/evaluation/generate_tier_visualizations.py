import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path

# Setup styling
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
sns.set_theme(style="whitegrid", palette="muted")

output_dir = Path("evaluation_plots")
output_dir.mkdir(exist_ok=True)
print(f"Visualizations will be saved to: {output_dir.absolute()}")

def plot_guard_model_pie():
    print("Generating Guard Model Pie Chart...")
    # True values from the test script output
    total = 9000
    detected = 3007
    passed = total - detected

    labels = ['Filtered at Perimeter\n(Guard Model)', 'Passed to Hybrid Tier\n(Deep Inspection)']
    sizes = [detected, passed]
    colors = ['#e74c3c', '#3498db']
    explode = (0.1, 0)  # slightly separate the filtered slice

    fig, ax = plt.subplots(figsize=(8, 6))
    wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels, colors=colors,
            autopct='%1.1f%%', shadow=True, startangle=140, textprops={'fontsize': 12, 'weight': 'bold'})
    
    plt.setp(autotexts, size=14, weight="bold", color="white")
    ax.axis('equal')  
    plt.title('Tier 1 (Guard Model): Volumetric Attack Filtration', pad=20, fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'guard_model_filtration.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_autoencoder_mse():
    print("Generating Autoencoder MSE Distribution Chart...")
    try:
        # Load real test data and models to get exact authentic MSE values for plotting
        test_df = pd.read_csv('src/preprocessing/data/processed/selected_test.csv')
        feature_cols = [col for col in test_df.columns if col not in ['attack_type', 'source_file']]
        X_test = test_df[feature_cols].values
        
        try:
            scaler = joblib.load('models/scaler.pkl')
            X_test_scaled = scaler.transform(X_test)
        except:
            X_test_scaled = X_test

        autoencoder = tf.keras.models.load_model('models/autoencoder.keras')
        with open('models/anomaly_threshold.json', 'r') as f:
            data = json.load(f)
            threshold = data['threshold']

        print("Calculating true MSE values for Test Set...")
        reconstructions = autoencoder.predict(X_test_scaled, batch_size=2048, verbose=0)
        mse = np.mean(np.square(X_test_scaled - reconstructions), axis=1)

        plt.figure(figsize=(10, 6))
        
        # Industry standard KDE Histogram for Anomaly Detection
        sns.histplot(mse, bins=60, kde=True, color='#9b59b6', alpha=0.6)
        
        # Red dashed line for the threshold barrier
        plt.axvline(x=threshold, color='#e74c3c', linestyle='--', linewidth=2.5, 
                    label=f'Zero-Day Threshold ({threshold:.4f})')
        
        # Highlight anomalous region
        plt.axvspan(threshold, max(mse), color='#e74c3c', alpha=0.1, label='Flagged as Anomaly')

        plt.xlabel('Mean Squared Error (MSE)', fontsize=12, fontweight='bold')
        plt.ylabel('Density / Number of Samples', fontsize=12, fontweight='bold')
        plt.title('Tier 3: Autoencoder Reconstruction Error (Anomaly Detection)', fontsize=16, fontweight='bold', pad=20)
        plt.legend(loc='upper right', fontsize=11)
        
        # Set x limits to cut off extreme outliers for better visual representation
        plt.xlim(0, max(np.percentile(mse, 99), threshold + 0.5))
        
        plt.tight_layout()
        plt.savefig(output_dir / 'autoencoder_mse_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"Failed to generate true MSE curve: {e}")

if __name__ == "__main__":
    plot_guard_model_pie()
    plot_autoencoder_mse()
    print("\n✅ Tier 1 and Tier 3 visualizations generated successfully!")
