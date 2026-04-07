"""
Train Zero-Day Anomaly Detector (Autoencoder)

This script trains a dense autoencoder on BENIGN traffic only from the cleaned dataset. 
The autoencoder learns to reconstruct "normal" network behaviour. When a novel (zero-day) attack comes in, 
the reconstruction error will spike above a threshold, flagging it as suspicious.
"""
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import json
import os

# ---------------------------------------------------------------------------
# File paths for data, model output, and the anomaly threshold
# ---------------------------------------------------------------------------
DATA_PATH = 'data/processed/cleaned_dataset.csv'
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'autoencoder.keras')
THRESHOLD_PATH = os.path.join(MODEL_DIR, 'anomaly_threshold.json')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')

def train_autoencoder():
    print("Starting Zero-Day Detector Training...")
    
    # --- Step 1: Load the dataset ---
    if not os.path.exists(DATA_PATH):
        print(f"Data file not found: {DATA_PATH}")
        return

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    # Strip whitespace from column headers to avoid mismatches
    df.columns = df.columns.str.strip()
    
    # --- Step 2: Keep BENIGN rows only ---
    # The autoencoder must only see normal traffic during training so it can learn what "normal" looks like. 
    # Anything else will look like an anomaly.
    label_col = 'Label' if 'Label' in df.columns else 'attack_type'
    benign_df = df[df[label_col].astype(str).str.upper() == 'BENIGN'].copy()
    
    if len(benign_df) == 0:
        print("No BENIGN data found! Cannot train Autoencoder.")
        return

    print(f"Filtered {len(benign_df)} benign samples")
    
    # --- Step 3: Select the 29 features the pipeline expects ---
    EXPECTED_FEATURES = [
        'Source Port', 'Protocol', 'Flow Duration', 'Total Length of Fwd Packets',
        'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Flow Bytes/s',
        'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Fwd IAT Total', 'Fwd IAT Mean',
        'Fwd IAT Std', 'Fwd IAT Max', 'Min Packet Length', 'Max Packet Length', 'Packet Length Mean',
        'ACK Flag Count', 'Average Packet Size', 'Avg Fwd Segment Size', 'Subflow Fwd Bytes',
        'Init_Win_bytes_forward', 'act_data_pkt_fwd', 'Idle Mean', 'Idle Std', 'Idle Max',
        'Idle Min', 'Inbound'
    ]
    
    # Fill any missing columns with zeros so the feature vector stays the right size
    for col in EXPECTED_FEATURES:
        if col not in benign_df.columns:
            print(f"Warning: Feature {col} missing from dataset. Filling with 0.")
            benign_df[col] = 0
            
    # Lock the column order to guarantee consistency with inference
    features = benign_df[EXPECTED_FEATURES]
    X = features.values
    
    # --- Step 4: Scale the features ---
    # Autoencoders are sensitive to input range, 
    # So standardising helps the model learn meaningful reconstruction boundaries rather than just memorising scale.
    if os.path.exists(SCALER_PATH):
        print("Loading existing scaler...")
        scaler = joblib.load(SCALER_PATH)
    else:
        print("No existing scaler found. Creating new specific scaler for Autoencoder.")
        scaler = StandardScaler()
        scaler.fit(X)
        
    X_scaled = scaler.transform(X)

    # Hold out 20% for validation it will be used to calculate the anomaly threshold after training
    X_train, X_test = train_test_split(X_scaled, test_size=0.2, random_state=42)
    
    # --- Step 5: Define the autoencoder architecture ---
    # The 8 neurons forces the model to compress the input down to its essential patterns. 
    # The decoder then attempts to recreate the original input from that compressed representation.
    input_dim = X_train.shape[1]
    
    input_layer = Input(shape=(input_dim,))
    encoder = Dense(16, activation='relu')(input_layer)
    encoder = Dense(8, activation='relu')(encoder)      # Bottleneck layer
    decoder = Dense(16, activation='relu')(encoder)
    output_layer = Dense(input_dim, activation='linear')(decoder)  # Linear for reconstruction
    
    autoencoder = Model(inputs=input_layer, outputs=output_layer)
    autoencoder.compile(optimizer='adam', loss='mse')
    
    # --- Step 6: Train the model ---
    # Autoencoder is trained to reconstruct its own input (X_train -> X_train).
    # Early stopping prevents overfitting; 
    # Patience of 5 epochs gives the model room to explore without wasting compute.
    print("Training Autoencoder...")
    autoencoder.fit(
        X_train, X_train,
        epochs=50,
        batch_size=64,
        shuffle=True,
        validation_data=(X_test, X_test),
        callbacks=[EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)],
        verbose=1
    )
    
    # --- Step 7: Calculate the anomaly threshold ---
    # Measures how well the autoencoder reconstructs the held out benign data.
    # The 99th percentile of reconstruction error becomes the threshold, 
    # Meaning anything above this is likely anomalous (allowing ~1% false positive rate).
    print("Calculating Anomaly Threshold...")
    reconstructions = autoencoder.predict(X_test)
    mse = np.mean(np.power(X_test - reconstructions, 2), axis=1)
    
    threshold = float(np.percentile(mse, 99))
    print(f"Threshold set to: {threshold:.6f} (99th percentile)")
    
    # --- Step 8: Save everything ---
    autoencoder.save(MODEL_PATH)
    with open(THRESHOLD_PATH, 'w') as f:
        json.dump({'threshold': threshold, 'input_dim': input_dim}, f)
        
    print(f"Model saved to {MODEL_PATH}")
    print(f"Threshold saved to {THRESHOLD_PATH}")

if __name__ == "__main__":
    train_autoencoder()
