import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import json

print("="*60)
print("EVALUATING PRODUCTION GUARD & AUTOENCODER MODELS")
print("="*60)

# Load test data
print("\nLoading test dataset...")
test_df = pd.read_csv('src/preprocessing/data/processed/selected_test.csv')
feature_cols = [col for col in test_df.columns if col not in ['attack_type', 'source_file']]

X_test = test_df[feature_cols].values
y_test = test_df['attack_type'].values

# Load guard model
try:
    print("\n[TIER 1] Loading Guard Model (Decision Tree)...")
    guard_model = joblib.load('models/guard.pkl')
    guard_le = joblib.load('models/guard_label_encoder.pkl')
    print("Guard Model Loaded.")
    
    print("\nEvaluating Guard Model on test set...")
    # Map benign vs attack for Guard Model
    # Guard Model classifies as 0 (Benign) or 1 (Attack) typically. Let's assume binary detection.
    # In test_df, we have TCP_SYN, UDP, APPLICATION, all are attacks in this context.
    # If the test set only has attacks, we will only evaluate its true positive rate.
    
    y_pred_guard = guard_model.predict(X_test)
    
    if len(np.unique(y_test)) == 3:
        # All samples are attacks
        attack_detected = np.sum(y_pred_guard == 1) if 1 in y_pred_guard or 'attack' in guard_le.inverse_transform([1])[0].lower() else 0
        total = len(y_test)
        # Handle label encoder classes safely
        classes = list(guard_le.classes_)
        attack_idx = None
        for i, c in enumerate(classes):
            if c.lower() != 'benign':
                attack_idx = i
                break
                
        if attack_idx is not None:
            detected = np.sum(y_pred_guard == attack_idx)
            print(f"Guard Model True Positive Rate (Detection Rate on Attacks): {detected/total * 100:.2f}% ({detected}/{total})")
        else:
             print("Could not analyze Guard Model accurately due to unexpected class format.")

except Exception as e:
    print(f"Could not evaluate Guard Model: {e}")


# Load Autoencoder model
try:
    print("\n[TIER 3] Loading Zero-Day Autoencoder...")
    autoencoder = tf.keras.models.load_model('models/autoencoder.keras')
    with open('models/anomaly_threshold.json', 'r') as f:
        data = json.load(f)
        threshold = data['threshold']
    print(f"Autoencoder Loaded (Threshold: {threshold:.4f}).")
    
    print("\nEvaluating Autoencoder on test set...")
    
    # Preprocess with scaler if needed, model_service loads scaler.pkl
    try:
        scaler = joblib.load('models/scaler.pkl')
        X_test_scaled = scaler.transform(X_test)
        print("Test data scaled.")
    except:
        X_test_scaled = X_test
        print("No scaler applied.")

    reconstructions = autoencoder.predict(X_test_scaled, batch_size=2048, verbose=1)
    mse = np.mean(np.square(X_test_scaled - reconstructions), axis=1)
    
    anomalies = mse > threshold
    total = len(y_test)
    detected = np.sum(anomalies)
    
    print(f"\nAutoencoder Anomaly Detection Rate on Known Attacks:")
    print(f"Detected {detected} out of {total} samples as anomalous ({detected/total * 100:.2f}%)")
    print(f"Mean MSE: {np.mean(mse):.4f}")
    
except Exception as e:
    print(f"Could not evaluate Autoencoder: {e}")

print("\n" + "="*60)
print("EVALUATION COMPLETE")
print("="*60)
