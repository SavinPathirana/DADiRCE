"""
Generate All Evaluation Plots from Fixed (Leak-Free) Models
=============================================================
These are the core plots needed for the thesis evaluation chapter.
Each one visualizes a different aspect of model performance:
  1. ROC Curve       — how well each class is separated (area under curve)
  2. Precision-Recall — especially important for imbalanced classes
  3. Training curves  — shows convergence and whether we're overfitting
  4. Confusion matrix — where the model gets confused between attack types

All plots are saved as high-resolution PNGs for direct inclusion in the thesis.
"""
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib, json, os
import matplotlib
matplotlib.use('Agg')          # Non-interactive backend
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.metrics import (roc_curve, auc, precision_recall_curve,
                             average_precision_score, accuracy_score,
                             classification_report, confusion_matrix)

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR   = 'final_analysis/data'
MODEL_DIR  = 'final_analysis/models'
PLOT_DIR   = 'final_analysis/plots'
TARGET_COL = 'attack_type'

os.makedirs(PLOT_DIR, exist_ok=True)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  Load data & models                                                       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def load_test_data():
    test = pd.read_csv(os.path.join(DATA_DIR, 'test_fixed.csv'))
    feat = [c for c in test.columns if c != TARGET_COL]
    X_test = test[feat].values.astype('float32')
    y_test = test[TARGET_COL].values
    return X_test, y_test, feat


def load_models():
    """Load CNN + RF hybrid for evaluation.
    
    The Hybrid model is a two-part system: the CNN extracts features,
    and the Random Forest makes the final classification decision.
    We need both pieces plus the label encoder to decode predictions.
    """
    cnn_path = os.path.join(MODEL_DIR, 'cnn_fixed', 'cnn_standard_fixed.keras')
    cnn = tf.keras.models.load_model(cnn_path)

    feat_extractor = tf.keras.Model(
        inputs=cnn.inputs,
        outputs=cnn.get_layer('dense_3').output
    )

    rf_path = os.path.join(MODEL_DIR, 'hybrid_fixed', 'hybrid_cnn_rf_classifier_fixed.pkl')
    rf = joblib.load(rf_path)

    le_path = os.path.join(MODEL_DIR, 'hybrid_fixed', 'label_encoder_fixed.pkl')
    le = joblib.load(le_path)

    return cnn, feat_extractor, rf, le


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PLOT 1 — ROC Curve (Multi-Class)                                         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def plot_roc(X_test, y_test, feat_extractor, rf, le):
    print("\n📊 Generating ROC Curve...")
    target_names = list(le.classes_)

    # Get predictions
    cnn_features = feat_extractor.predict(X_test, batch_size=2048, verbose=0)
    y_pred_proba = rf.predict_proba(cnn_features)

    # Binarize labels for one-vs-rest ROC computation.
    # Each class gets its own ROC curve showing how well the model
    # separates that class from all others.
    y_test_bin = label_binarize(le.transform(y_test), classes=range(len(target_names)))
    n_classes = len(target_names)

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Plot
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
    plt.title('Receiver Operating Characteristic (ROC) for Multi-Class\n',
              fontsize=14, pad=15)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, 'roc_curve_fixed.png')
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

    for i in range(n_classes):
        print(f"{target_names[i]:>12}: AUC = {roc_auc[i]:.4f}")

    return roc_auc


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PLOT 2 — Precision-Recall Curve (Multi-Class)                            ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def plot_pr(X_test, y_test, feat_extractor, rf, le):
    print("\nGenerating Precision-Recall Curve...")
    target_names = list(le.classes_)

    cnn_features = feat_extractor.predict(X_test, batch_size=2048, verbose=0)
    y_pred_proba = rf.predict_proba(cnn_features)

    y_test_bin = label_binarize(le.transform(y_test), classes=range(len(target_names)))
    n_classes = len(target_names)

    precision_dict, recall_dict, ap = {}, {}, {}
    for i in range(n_classes):
        precision_dict[i], recall_dict[i], _ = precision_recall_curve(
            y_test_bin[:, i], y_pred_proba[:, i])
        ap[i] = average_precision_score(y_test_bin[:, i], y_pred_proba[:, i])

    plt.figure(figsize=(10, 8))
    colors = ['blue', 'darkorange', 'green']
    for i, color in zip(range(n_classes), colors):
        plt.plot(recall_dict[i], precision_dict[i], color=color, lw=2,
                 label=f'{target_names[i]} (AP = {ap[i]:0.4f})')

    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve (Multi-Class Imbalance Evaluation)\n',
              fontsize=14, pad=15)
    plt.legend(loc='lower left', fontsize=11)
    plt.ylim([0.0, 1.05])
    plt.xlim([0.0, 1.0])
    plt.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, 'pr_curve_fixed.png')
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

    for i in range(n_classes):
        print(f"{target_names[i]:>12}: AP = {ap[i]:.4f}")

    return ap


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PLOT 3 — Training vs Validation Curves                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def plot_training_curves():
    print("\nGenerating Training Curves...")

    hist_path = os.path.join(MODEL_DIR, 'training_history.json')
    if not os.path.exists(hist_path):
        print("training_history.json not found — skipping")
        return

    with open(hist_path) as f:
        hist = json.load(f)

    epochs = range(1, len(hist['loss']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Loss subplot: training loss should decrease and converge with validation loss.
    # A big gap between them = overfitting. Diverging val_loss = time to stop.
    axes[0].plot(epochs, hist['loss'], 'b-', linewidth=2, label='Training Loss')
    axes[0].plot(epochs, hist['val_loss'], 'r--', linewidth=2, label='Validation Loss')
    axes[0].set_xlabel('Epochs', fontsize=12)
    axes[0].set_ylabel('Loss (Categorical Cross-Entropy)', fontsize=12)
    axes[0].set_title('Training vs Validation Loss Curve\n',
                       fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(alpha=0.3)

    # ── Accuracy ──
    axes[1].plot(epochs, hist['accuracy'], 'g-', linewidth=2, label='Training Accuracy')
    axes[1].plot(epochs, hist['val_accuracy'], color='orange', linestyle='--',
                 linewidth=2, label='Validation Accuracy')
    axes[1].set_xlabel('Epochs', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Training vs Validation Accuracy Curve\n',
                       fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, 'training_curves_fixed.png')
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  BONUS — Confusion Matrix Heatmap                                         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def plot_confusion_matrix(X_test, y_test, feat_extractor, rf, le):
    print("\nGenerating Confusion Matrix...")
    import seaborn as sns

    target_names = list(le.classes_)

    cnn_features = feat_extractor.predict(X_test, batch_size=2048, verbose=0)
    y_pred = rf.predict(cnn_features)
    y_pred_labels = le.inverse_transform(y_pred)

    cm = confusion_matrix(y_test, y_pred_labels, labels=target_names)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.title('Confusion Matrix — Hybrid CNN+RF\n',
              fontsize=13, fontweight='bold')
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, 'confusion_matrix_fixed.png')
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

    acc = accuracy_score(y_test, y_pred_labels)
    print(f"\nOverall Accuracy: {acc*100:.2f}%")
    print(f"\n{classification_report(y_test, y_pred_labels, target_names=target_names, zero_division=0)}")

    return acc


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  Main                                                                     ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def main():
    print("=" * 70)
    print("GENERATING ALL EVALUATION PLOTS — LEAK-FREE MODELS")
    print("=" * 70)

    X_test, y_test, feat = load_test_data()
    cnn, feat_extractor, rf, le = load_models()

    print(f"Test samples : {len(X_test):,}")
    print(f"Features     : {len(feat)}")
    print(f"Classes      : {list(le.classes_)}")

    roc_auc = plot_roc(X_test, y_test, feat_extractor, rf, le)
    ap      = plot_pr(X_test, y_test, feat_extractor, rf, le)
    plot_training_curves()
    acc     = plot_confusion_matrix(X_test, y_test, feat_extractor, rf, le)

    # ── Summary ──
    print("\n" + "=" * 70)
    print("ALL PLOTS GENERATED")
    print("=" * 70)
    print(f"\nOutput directory: {PLOT_DIR}/")
    print(f"      • roc_curve_fixed.png")
    print(f"      • pr_curve_fixed.png")
    print(f"      • training_curves_fixed.png")
    print(f"      • confusion_matrix_fixed.png")
    print(f"\nResults Summary (Leak-Free):")
    print(f"      Accuracy: {acc*100:.2f}%")
    for name, a_val in zip(le.classes_, [roc_auc[i] for i in range(len(le.classes_))]):
        print(f"      {name:>12} ROC-AUC: {a_val:.4f}")

if __name__ == '__main__':
    main()
