"""
Deploy Fixed Models to Production
==================================
Once the leak-free models are trained and verified, this script copies them
from final_analysis/models/ into models/ (where the live system reads from).
It backs up the old (leaky) models first so we can roll back if needed.
"""
import shutil
import os
import json
from datetime import datetime

FINAL_DIR  = 'final_analysis/models'
PROD_DIR   = 'models'
BACKUP_DIR = 'models/backup_pre_leakfix'

def main():
    print("=" * 70)
    print("DEPLOYING LEAK-FREE MODELS TO PRODUCTION")
    print("=" * 70)

    # Back up the old models before overwriting — just in case
    # the new ones have issues and we need to revert quickly
    print("\nStep 1: Backing up old models...")
    os.makedirs(BACKUP_DIR, exist_ok=True)

    old_files = [
        ('cnn_standard/cnn_standard.keras', 'cnn_standard.keras'),
        ('hybrid/hybrid_cnn_rf_classifier.pkl', 'hybrid_cnn_rf_classifier.pkl'),
        ('scaler.pkl', 'scaler.pkl'),
        ('guard.pkl', 'guard.pkl'),
        ('guard_label_encoder.pkl', 'guard_label_encoder.pkl'),
        ('autoencoder.keras', 'autoencoder.keras'),
        ('anomaly_threshold.json', 'anomaly_threshold.json'),
    ]
    for src_rel, bak_name in old_files:
        src = os.path.join(PROD_DIR, src_rel)
        dst = os.path.join(BACKUP_DIR, bak_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"Backed up: {src_rel}")
        else:
            print(f"Not found: {src_rel}")

    # Copy the retrained models into the production directory.
    # The filenames are different (e.g., cnn_standard_fixed.keras vs cnn_standard.keras)
    # because final_analysis uses '_fixed' suffixes to avoid confusion during development.
    print("\nStep 2: Deploying fixed models...")

    deploys = [
        # (source in final_analysis, destination in models/)
        ('cnn_fixed/cnn_standard_fixed.keras', 'cnn_standard/cnn_standard.keras'),
        ('hybrid_fixed/hybrid_cnn_rf_classifier_fixed.pkl', 'hybrid/hybrid_cnn_rf_classifier.pkl'),
        ('hybrid_fixed/label_encoder_fixed.pkl', 'hybrid/hybrid_cnn_rf_label_encoder.pkl'),
        ('scaler_fixed.pkl', 'scaler.pkl'),
        ('selector_fixed.pkl', 'selector.pkl'),
        ('guard_fixed.pkl', 'guard.pkl'),
        ('guard_label_encoder_fixed.pkl', 'guard_label_encoder.pkl'),
        ('autoencoder_fixed.keras', 'autoencoder.keras'),
        ('anomaly_threshold_fixed.json', 'anomaly_threshold.json'),
    ]

    for src_rel, dst_rel in deploys:
        src = os.path.join(FINAL_DIR, src_rel)
        dst = os.path.join(PROD_DIR, dst_rel)
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            print(f"{src_rel} → {dst_rel}")
        else:
            print(f"Source not found: {src}")

    # ── Step 3: Save deployment metadata ──
    meta = {
        'deployed_at': datetime.now().isoformat(),
        'source': FINAL_DIR,
        'destination': PROD_DIR,
        'leakage_fixes': [
            'Unnamed: 0 removed from features',
            'Scaler fitted on train split only',
            'SelectKBest fitted on train split only',
            'SMOTE applied to train only'
        ],
        'feature_count': 29,
        'note': 'Models retrained without data leakage'
    }
    meta_path = os.path.join(PROD_DIR, 'deployment_info.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\n{'=' * 70}")
    print("DEPLOYMENT COMPLETE")
    print(f"{'=' * 70}")
    print(f"   Old models backed up to: {BACKUP_DIR}/")
    print(f"   New models deployed to:  {PROD_DIR}/")
    print(f"   Deployment log:          {meta_path}")
    print(f"\n   The system will now use leak-free models.")
    print(f"   Feature count: 29 (Unnamed: 0 removed)")

if __name__ == '__main__':
    main()
