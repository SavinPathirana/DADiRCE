import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
import os
print("="*60)
print("EVALUATING PRODUCTION HYBRID CNN+RF MODEL")
print("="*60)

# Load test data
print("\nLoading the full 300,000 sample dataset and performing an 80/20 train/test split...")
full_df = pd.read_csv('src/preprocessing/data/processed/selected_dataset.csv')
feature_cols = [col for col in full_df.columns if col not in ['attack_type', 'source_file']]

X_full = full_df[feature_cols].values
y_full = full_df['attack_type'].values

# Split exactly 20% for testing (60,000 samples out of 300,000)
_, X_test, _, y_test = train_test_split(X_full, y_full, test_size=0.20, random_state=42, stratify=y_full)

print(f"Loaded {len(X_test)} test samples.")

# 1. Load CNN Model (used for feature extraction in production)
print("\nLoading CNN Model...")
cnn_model = tf.keras.models.load_model('models/cnn_standard/cnn_standard.keras')
print("CNN Loaded.")

# Try to create feature extractor similar to model_service.py
print("Creating feature extractor from CNN...")
try:
    inputs = cnn_model.inputs if cnn_model.inputs else cnn_model.input
    output = cnn_model.get_layer("dense_3").output
    feature_extractor = tf.keras.Model(inputs=inputs, outputs=output)
    print("Feature extractor created via Functional API.")
except Exception as e:
    print(f"Functional API failed: {e}. Trying Sequential...")
    layers_to_keep = []
    for layer in cnn_model.layers:
        layers_to_keep.append(layer)
        if layer.name == "dense_3": break
    feature_extractor = tf.keras.Sequential(layers_to_keep)
    feature_extractor.build((None, 30))
    print("Feature extractor created via Sequential.")

# 2. Extract features using the CNN
print("\nExtracting intermediate features using CNN for the entire test set...")
# Predict in batches to save memory
cnn_features = feature_extractor.predict(X_test, batch_size=2048, verbose=1)
print(f"Shape of extracted features: {cnn_features.shape}")

# 3. Load Random Forest
print("\nLoading Random Forest Classifier...")
with open('models/hybrid/hybrid_cnn_rf_classifier.pkl', 'rb') as f:
    rf_model = joblib.load(f)
print("Random Forest Loaded.")

# 4. Predict
print("\nMaking predictions using Random Forest...")
y_pred = rf_model.predict(cnn_features)
y_pred_proba = rf_model.predict_proba(cnn_features)

# Reverse mapping might be needed if RF outputs numeric classes
# But if it outputs strings, we can just compare
print(f"Sample RF predictions: {y_pred[:5]}")
print(f"Sample Actuals: {y_test[:5]}")

# If y_pred is numeric, map to strings
mapping = {0: "APPLICATION", 1: "TCP_SYN", 2: "UDP"}
if isinstance(y_pred[0], (int, np.integer)):
    y_pred_str = np.array([mapping[pred] for pred in y_pred])
else:
    y_pred_str = y_pred

# Calculate Metrics
target_names = ["APPLICATION", "TCP_SYN", "UDP"]

acc = accuracy_score(y_test, y_pred_str)
precision = precision_score(y_test, y_pred_str, average=None, labels=target_names)
recall = recall_score(y_test, y_pred_str, average=None, labels=target_names)
f1 = f1_score(y_test, y_pred_str, average=None, labels=target_names)

print("\n" + "="*60)
print(f"OVERALL HYBRID ACCURACY: {acc*100:.2f}%")
print("="*60)

for i, class_name in enumerate(target_names):
    print(f"\nClass: {class_name}")
    print(f"  Precision: {precision[i]*100:.2f}%")
    print(f"  Recall:    {recall[i]*100:.2f}%")
    print(f"  F1-Score:  {f1[i]*100:.2f}%")

print("\n📈 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred_str, labels=target_names)
print("           Predicted:")
print("Actual     APP    TCP    UDP")
for i, actual in enumerate(target_names):
    print(f"{actual:>15}: {cm[i][0]:>5} {cm[i][1]:>5} {cm[i][2]:>5}")

# Generate AUC/ROC Curve (One-vs-Rest)
print("\nGenerating AUC/ROC Curve...")
os.makedirs('evaluation_plots', exist_ok=True)

# Binarize the output for multi-class ROC calculation
y_test_bin = label_binarize(y_test, classes=target_names)
n_classes = y_test_bin.shape[1]

fpr = dict()
tpr = dict()
roc_auc = dict()

# Calculate ROC for each class
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Plot all ROC curves
plt.figure(figsize=(10, 8))
colors = ['aqua', 'darkorange', 'cornflowerblue']

for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label=f'ROC curve of class {target_names[i]} (area = {roc_auc[i]:0.4f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([-0.01, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('Receiver Operating Characteristic (ROC) for Multi-Class', fontsize=14, pad=15)
plt.legend(loc="lower right", fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()

roc_path = 'evaluation_plots/roc_curve.png'
plt.savefig(roc_path, dpi=300)
plt.close()

# Macro average ROC AUC score
macro_roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class="ovr", average="macro")
print(f"✅ Macro-average ROC AUC Score: {macro_roc_auc:.4f}")
print(f"✅ Saved multi-class ROC curve to {roc_path}")

