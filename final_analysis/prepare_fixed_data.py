"""
FIXED Data Preparation Pipeline — No Data Leakage
===================================================
The original pipeline had a critical flaw: it was fitting the scaler and feature selector on the ENTIRE dataset before splitting, 
Which leaks validation/test statistics into the training process. 
On top of that, the 'Unnamed: 0' column (a CSV row index) was perfectly correlated with class labels
Making the model cheat instead of learn.

This script rebuilds the pipeline properly:
  1. Drop the 'Unnamed: 0' column
  2. Split into train/val/test FIRST
  3. Fit scaler and selector on train only, then transform the rest
  4. Apply SMOTE only to the training set
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE
import joblib
import json
import os

# ── Configuration ────────────────────────────────────────────────────────────
DATA_PATH      = 'data/processed/cleaned_dataset.csv'
OUTPUT_DIR     = 'final_analysis/data'
MODELS_DIR     = 'final_analysis/models'
RANDOM_STATE   = 42
TARGET_COL     = 'attack_type'
DROP_COLS      = ['attack_type', 'source_file', 'Label', 'Unnamed: 0']
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    # ╔═══════════════════════════════════════════════════════════════════════╗
    # ║  STEP 1 — Load & drop leaked feature                                  ║
    # ╚═══════════════════════════════════════════════════════════════════════╝
    print("=" * 70)
    print("STEP 1: Load cleaned dataset and drop Unnamed: 0")
    print("=" * 70)
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    # 'Unnamed: 0' is just the CSV row index, but it's monotonically increasing within each class
    # So the model can easily memorize labels from it.
    # Removing it forces the model to learn from actual network features.
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
        print("Dropped 'Unnamed: 0' (data‑leak column)")
    else:
        print("ℹ'Unnamed: 0' not present — skipping drop")

    # Find the label column
    if TARGET_COL not in df.columns and 'Label' in df.columns:
        df = df.rename(columns={'Label': TARGET_COL})

    # Keep only numeric feature columns
    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    feature_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    print(f"   Samples : {len(df):,}")
    print(f"   Features: {len(feature_cols)}")
    print(f"   Classes : {df[TARGET_COL].value_counts().to_dict()}")

    # ╔═══════════════════════════════════════════════════════════════════════╗
    # ║  STEP 2 — Split FIRST (70 / 15 / 15)                                  ║
    # ╚═══════════════════════════════════════════════════════════════════════╝
    print("\n" + "=" * 70)
    print("STEP 2: Stratified split BEFORE any fitting")
    print("=" * 70)

    # Split BEFORE any preprocessing. This is the key fix.
    # If the scaler is fitted on the whole dataset first, 
    # The model "knows" the test set's distribution before it ever sees it.
    X = df[feature_cols].values.astype('float32')
    y = df[TARGET_COL].values

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )
    val_ratio = 0.15 / (0.70 + 0.15)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_ratio,
        random_state=RANDOM_STATE, stratify=y_train_val
    )
    print(f"   Train : {X_train.shape[0]:,}")
    print(f"   Val   : {X_val.shape[0]:,}")
    print(f"   Test  : {X_test.shape[0]:,}")

    # ╔═══════════════════════════════════════════════════════════════════════╗
    # ║  STEP 3 — Fit scaler on TRAIN only, transform all                     ║
    # ╚═══════════════════════════════════════════════════════════════════════╝
    print("\n" + "=" * 70)
    print("STEP 3: StandardScaler — fit on TRAIN only")
    print("=" * 70)

    # Only learn the mean/std from training data. 
    # Val and test are transformed using those same statistics — no data leak.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    scaler_path = os.path.join(MODELS_DIR, 'scaler_fixed.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"Scaler fitted on train ({X_train.shape[0]:,} samples) and saved")

    # ╔═══════════════════════════════════════════════════════════════════════╗
    # ║  STEP 4 — SelectKBest on TRAIN only                                   ║
    # ╚═══════════════════════════════════════════════════════════════════════╝
    print("\n" + "=" * 70)
    print("STEP 4: SelectKBest — fit on TRAIN only")
    print("=" * 70)

    from sklearn.preprocessing import LabelEncoder
    le_temp = LabelEncoder()
    y_train_enc = le_temp.fit_transform(y_train)

    n_features_available = X_train.shape[1]
    k = min(29, n_features_available)

    selector = SelectKBest(score_func=f_classif, k=k)
    X_train = selector.fit_transform(X_train, y_train_enc)
    X_val   = selector.transform(X_val)
    X_test  = selector.transform(X_test)

    selector_path = os.path.join(MODELS_DIR, 'selector_fixed.pkl')
    joblib.dump(selector, selector_path)

    # Save selected feature names
    mask = selector.get_support()
    selected_names = [feature_cols[i] for i in range(len(feature_cols)) if mask[i]]
    print(f"Selected {len(selected_names)} features (from {n_features_available})")
    print(f"Top 5 by F-score: {selected_names[:5]}")

    # ╔═══════════════════════════════════════════════════════════════════════╗
    # ║  STEP 5 — SMOTE on TRAIN only                                         ║
    # ╚═══════════════════════════════════════════════════════════════════════╝
    print("\n" + "=" * 70)
    print("STEP 5: SMOTE — balance TRAIN only")
    print("=" * 70)

    # SMOTE generates synthetic minority samples to balance the class distribution.
    # If this is done BEFORE splitting, synthetic copies of test samples could end up in the training set.
    # That's another form of data leak.
    before = len(X_train)
    smote = SMOTE(sampling_strategy='auto', k_neighbors=5, random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    print(f"Before SMOTE: {before:,}")
    print(f"After  SMOTE: {len(X_train_bal):,}  (+{len(X_train_bal) - before:,} synthetic)")

    # ╔═══════════════════════════════════════════════════════════════════════╗
    # ║  STEP 6 — Save everything                                             ║
    # ╚═══════════════════════════════════════════════════════════════════════╝
    print("\n" + "=" * 70)
    print("STEP 6: Save splits to CSV")
    print("=" * 70)

    def save_split(X, y, name, cols):
        df_out = pd.DataFrame(X, columns=cols)
        df_out[TARGET_COL] = y
        path = os.path.join(OUTPUT_DIR, f'{name}.csv')
        df_out.to_csv(path, index=False)
        print(f"{path}  ({len(df_out):,} × {len(cols)} features)")

    save_split(X_train_bal, y_train_bal, 'train_fixed', selected_names)
    save_split(X_val, y_val, 'val_fixed', selected_names)
    save_split(X_test, y_test, 'test_fixed', selected_names)

    # Also save un-balanced train for autoencoder (in case needed)
    save_split(X_train, y_train, 'train_fixed_unbalanced', selected_names)

    # Save metadata
    meta = {
        'features': selected_names,
        'n_features': len(selected_names),
        'train_samples': len(X_train_bal),
        'val_samples': len(X_val),
        'test_samples': len(X_test),
        'leakage_fixes': [
            'Removed Unnamed: 0 (CSV index leaking class labels)',
            'StandardScaler fitted on train only',
            'SelectKBest fitted on train only',
            'SMOTE applied to train only'
        ]
    }
    meta_path = os.path.join(OUTPUT_DIR, 'pipeline_metadata.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\n{'=' * 70}")
    print("DATA PREPARATION COMPLETE — NO LEAKAGE")
    print(f"{'=' * 70}")
    print(f"   Features used    : {len(selected_names)}")
    print(f"   Unnamed: 0       : REMOVED ✓")
    print(f"   Scaler fit       : TRAIN ONLY ✓")
    print(f"   SelectKBest fit  : TRAIN ONLY ✓")
    print(f"   SMOTE            : TRAIN ONLY ✓")

if __name__ == '__main__':
    main()
