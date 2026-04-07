"""
Train the 'Guard' Model (Tier 1 Defense)

This is the fastest component of the 3-tiered detection system. 
A Decision Tree (max_depth=5) acts as a rapid first pass filter over all incoming traffic.
If the Guard confidently identifies something as safe, 
The request never reaches the heavier CNN-RF hybrid model, saving significant CPU time.
"""
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path
from loguru import logger
import sys
import time

logger.remove()
logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")

def train_guard():
    print("\n" + "="*70)
    print("TRAINING GUARD MODEL (TIER 1 - Decision Tree)")
    print("="*70)

    try:
        # --- Load the feature-selected datasets ---
        # We use the SelectKBest reduced data so the Guard operates on the same feature space as the rest of the detection pipeline.
        train_path = Path('src/preprocessing/data/processed/selected_train.csv')
        test_path = Path('src/preprocessing/data/processed/selected_test.csv')

        if not train_path.exists():
            raise FileNotFoundError(f"Dataset not found at {train_path}")

        logger.info("Loading training data...")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        # --- Prepare features and labels ---
        # Exclude metadata columns that aren't actual network features
        drop_cols = ['attack_type', 'source_file', 'Label']
        feature_cols = [col for col in train_df.columns if col not in drop_cols]
        
        X_train = train_df[feature_cols].values
        y_train = train_df['attack_type'].values
        
        X_test = test_df[feature_cols].values
        y_test = test_df['attack_type'].values

        # Encode string labels to integers for sklearn
        le = LabelEncoder()
        y_train_enc = le.fit_transform(y_train)
        y_test_enc = le.transform(y_test)

        logger.info(f"Features: {len(feature_cols)}")
        logger.info(f"Classes: {list(le.classes_)}")

        # --- Train a Decision Tree ---
        # max_depth=5 keeps the tree small and fast. 
        # We want the Guard to make rapid decisions, not to be the most accurate classifier. 
        # Speed is the priority here — accuracy is the job of the Tier 2 hybrid model.
        logger.info("Training DecisionTreeClassifier (max_depth=5)...")
        guard = DecisionTreeClassifier(max_depth=5, random_state=42)
        
        start_time = time.time()
        guard.fit(X_train, y_train_enc)
        train_time = time.time() - start_time
        logger.info(f"✓ Trained in {train_time:.4f}s")

        # --- Evaluate the test set ---
        logger.info("Evaluating...")
        start_time = time.time()
        y_pred = guard.predict(X_test)
        inference_time_ms = (time.time() - start_time) * 1000 / len(X_test)
        
        acc = accuracy_score(y_test_enc, y_pred)
        logger.info(f"✓ Accuracy: {acc*100:.2f}%")
        logger.info(f"✓ Inference Time: {inference_time_ms:.5f} ms/sample (Ultra-fast)")

        print("\nClassification Report:")
        print(classification_report(y_test_enc, y_pred, target_names=le.classes_, zero_division=0))

        # --- Save the model and its label encoder ---
        output_dir = Path('models')
        output_dir.mkdir(exist_ok=True)
        
        model_path = output_dir / 'guard.pkl'
        joblib.dump(guard, model_path)
        
        le_path = output_dir / 'guard_label_encoder.pkl'
        joblib.dump(le, le_path)

        logger.info(f"✓ Guard model saved to {model_path}")

    except Exception as e:
        logger.error(f"Failed to train guard: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    train_guard()
