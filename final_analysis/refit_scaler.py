"""
Fix Production Pipeline — Recreate 69-feature scaler + deploy selector
========================================================================
The training pipeline does: scale(69 raw features) → select(29) → train models.
But the live system (model_service.py) receives raw 69-feature vectors from
the traffic simulator. If the deployed scaler only knows 29 features, it
will crash on the 69-feature input.

This script re-fits the scaler on the original 69 raw features (before
selection) and deploys it alongside the selector, so production can
replicate the exact same preprocessing chain.
"""
import pandas as pd
import numpy as np
import joblib
import os
import json
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

DATA_PATH    = 'data/processed/cleaned_dataset.csv'
MODELS_DIR   = 'final_analysis/models'
PROD_DIR     = 'models'
TARGET_COL   = 'attack_type'
DROP_COLS    = ['attack_type', 'source_file', 'Label', 'Unnamed: 0']
RANDOM_STATE = 42

def main():
    print("=" * 60)
    print("FIXING PRODUCTION SCALER + SELECTOR PIPELINE")
    print("=" * 60)

    # 1. Load raw data and replicate the EXACT same split as prepare_fixed_data.py
    #    We need to use the same random_state and same split ratios so we get
    #    the same training rows — otherwise the scaler's statistics won't match.
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    feature_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    X = df[feature_cols].values.astype('float32')
    y = df[TARGET_COL].values

    # Same split as 01_prepare_fixed_data.py
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )
    val_ratio = 0.15 / (0.70 + 0.15)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_ratio,
        random_state=RANDOM_STATE, stratify=y_train_val
    )

    print(f"  Raw features: {len(feature_cols)}")
    print(f"  Train samples: {len(X_train):,}")

    # 2. Fit scaler on the RAW 69-feature train data (before selection).
    #    This is the version model_service.py will use at runtime.
    scaler_69 = StandardScaler()
    scaler_69.fit(X_train)
    print(f"  Scaler fitted: n_features_in_ = {scaler_69.n_features_in_}")

    # 3. Save to both final_analysis and production
    scaler_69_path = os.path.join(MODELS_DIR, 'scaler_69_fixed.pkl')
    joblib.dump(scaler_69, scaler_69_path)
    print(f"Saved: {scaler_69_path}")

    prod_scaler = os.path.join(PROD_DIR, 'scaler.pkl')
    joblib.dump(scaler_69, prod_scaler)
    print(f"Deployed: {prod_scaler}")

    # 4. Copy selector to production
    selector_src = os.path.join(MODELS_DIR, 'selector_fixed.pkl')
    prod_selector = os.path.join(PROD_DIR, 'selector.pkl')
    if os.path.exists(selector_src):
        import shutil
        shutil.copy2(selector_src, prod_selector)
        print(f"Deployed: {prod_selector}")
    else:
        print(f"Selector not found at {selector_src}")

    # 5. Save the raw feature column names for traffic_simulator
    meta = {
        'raw_feature_columns': feature_cols,
        'n_raw_features': len(feature_cols),
        'n_selected_features': 29
    }
    meta_path = os.path.join(PROD_DIR, 'feature_pipeline.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"Saved: {meta_path}")

    print(f"\nPipeline: raw({len(feature_cols)}) → scale({scaler_69.n_features_in_}) → select(29) → predict")
    print(f"Done!")

if __name__ == '__main__':
    main()
