"""
Train All Models on Fixed Data
===========================================
This is the main training script for the DADiRCE detection pipeline.
It trains all four models in the multi-tier architecture:
  - CNN:         Standard 1D-CNN that learns spatial patterns in network flow features
  - Hybrid CNN+RF: CNN extracts 32-dim embeddings, Random Forest classifies on those
  - Guard (DT):  Lightweight decision tree for fast Tier 1 volumetric filtering
  - Autoencoder: Trained on BENIGN traffic only to detect zero-day anomalies

All models are saved to final_analysis/models/ with training history for plot generation.
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib, json, os, time

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR   = 'final_analysis/data'
MODEL_DIR  = 'final_analysis/models'
TARGET_COL = 'attack_type'

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.join(MODEL_DIR, 'cnn_fixed'), exist_ok=True)
os.makedirs(os.path.join(MODEL_DIR, 'hybrid_fixed'), exist_ok=True)

# ── Helpers ──────────────────────────────────────────────────────────────────
def load_splits():
    train = pd.read_csv(os.path.join(DATA_DIR, 'train_fixed.csv'))
    val   = pd.read_csv(os.path.join(DATA_DIR, 'val_fixed.csv'))
    test  = pd.read_csv(os.path.join(DATA_DIR, 'test_fixed.csv'))

    feat = [c for c in train.columns if c != TARGET_COL]

    X_train = train[feat].values.astype('float32')
    X_val   = val[feat].values.astype('float32')
    X_test  = test[feat].values.astype('float32')

    le = LabelEncoder()
    y_train = le.fit_transform(train[TARGET_COL])
    y_val   = le.transform(val[TARGET_COL])
    y_test  = le.transform(test[TARGET_COL])

    return X_train, X_val, X_test, y_train, y_val, y_test, le, feat


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  1.  CNN (standard architecture)                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def train_cnn(X_train, X_val, X_test, y_train, y_val, y_test, le):
    print("\n" + "=" * 70)
    print("TRAINING: Standard CNN (Leak-Free)")
    print("=" * 70)

    n_features = X_train.shape[1]
    n_classes  = len(le.classes_)

    model = models.Sequential([
        layers.Input(shape=(n_features,)),
        layers.Reshape((n_features, 1)),

        # Block 1: Learn low-level patterns (packet size distributions, flag counts)
        layers.Conv1D(64, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.25),

        # Block 2: Learn higher-level combinations of those patterns
        layers.Conv1D(128, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.25),

        # Block 3: Compress into a global feature vector
        layers.Conv1D(64, 3, activation='relu', padding='same'),
        layers.GlobalAveragePooling1D(),

        # Dense head — 'dense_3' (32 units) is the layer that'll be tapped to the Hybrid model
        layers.Dense(64, activation='relu', name='dense_2'),
        layers.Dropout(0.4),
        layers.Dense(32, activation='relu', name='dense_3'),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation='softmax', name='output'),
    ], name='standard_cnn_fixed')

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1),
        ModelCheckpoint(
            os.path.join(MODEL_DIR, 'cnn_fixed', 'cnn_best.keras'),
            monitor='val_accuracy', save_best_only=True, verbose=1
        )
    ]

    t0 = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50, batch_size=128,
        callbacks=callbacks, verbose=1
    )
    train_time = time.time() - t0

    # Save model
    cnn_path = os.path.join(MODEL_DIR, 'cnn_fixed', 'cnn_standard_fixed.keras')
    model.save(cnn_path)

    # Save training history
    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    hist_dict['training_time_seconds'] = train_time
    hist_path = os.path.join(MODEL_DIR, 'training_history.json')
    with open(hist_path, 'w') as f:
        json.dump(hist_dict, f, indent=2)

    # Evaluate
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nCNN Accuracy (leak-free): {acc*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

    return model, history


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  2.  Hybrid CNN + Random Forest                                           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def train_hybrid(cnn_model, X_train, X_test, y_train, y_test, le):
    print("\n" + "=" * 70)
    print("TRAINING: Hybrid CNN+RF")
    print("=" * 70)

    # The idea behind the Hybrid model: the CNN learns rich 32-dimensional embeddings of network traffic, 
    # And a Random Forest classifies on those embeddings.
    # This often outperforms the CNN's own softmax layer because RFs handle the decision boundary differently.
    feat_extractor = tf.keras.Model(
        inputs=cnn_model.inputs,
        outputs=cnn_model.get_layer('dense_3').output
    )

    X_train_feat = feat_extractor.predict(X_train, batch_size=2048, verbose=0)
    X_test_feat  = feat_extractor.predict(X_test, batch_size=2048, verbose=0)
    print(f"   CNN feature dim: {X_train_feat.shape[1]}")

    rf = RandomForestClassifier(
        n_estimators=100, max_depth=20,
        min_samples_split=5, random_state=42, n_jobs=-1
    )
    t0 = time.time()
    rf.fit(X_train_feat, y_train)
    print(f"RF trained in {time.time()-t0:.2f}s")

    y_pred = rf.predict(X_test_feat)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nHybrid CNN+RF Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

    # Save
    rf_path = os.path.join(MODEL_DIR, 'hybrid_fixed', 'hybrid_cnn_rf_classifier_fixed.pkl')
    joblib.dump(rf, rf_path)
    le_path = os.path.join(MODEL_DIR, 'hybrid_fixed', 'label_encoder_fixed.pkl')
    joblib.dump(le, le_path)

    return rf, feat_extractor


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  3.  Guard (Decision Tree)                                                ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def train_guard(X_train, X_test, y_train, y_test, le):
    print("\n" + "=" * 70)
    print("TRAINING: Guard Decision Tree (Leak-Free)")
    print("=" * 70)

    guard = DecisionTreeClassifier(max_depth=5, random_state=42)
    t0 = time.time()
    guard.fit(X_train, y_train)
    print(f"Guard trained in {time.time()-t0:.4f}s")

    y_pred = guard.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Guard Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

    guard_path = os.path.join(MODEL_DIR, 'guard_fixed.pkl')
    joblib.dump(guard, guard_path)
    le_path = os.path.join(MODEL_DIR, 'guard_label_encoder_fixed.pkl')
    joblib.dump(le, le_path)

    return guard


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  4.  Autoencoder (Zero‑Day Detector)                                      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def train_autoencoder(le):
    print("\n" + "=" * 70)
    print("TRAINING: Autoencoder — Zero-Day Detector (Leak-Free)")
    print("=" * 70)

    # Load unbalanced train (need BENIGN-only)
    train = pd.read_csv(os.path.join(DATA_DIR, 'train_fixed_unbalanced.csv'))
    feat = [c for c in train.columns if c != TARGET_COL]

    # The autoencoder ONLY sees normal (BENIGN) traffic during training.
    # If it can't reconstruct a sample well (high MSE), 
    # That sample looks nothing like normal traffic — potential zero-day attack.
    if 'BENIGN' in train[TARGET_COL].values:
        benign = train[train[TARGET_COL] == 'BENIGN']
    else:
        # If no clear BENIGN label, use APPLICATION as the "benign" baseline
        print("No BENIGN label found — using APPLICATION as baseline for autoencoder")
        benign = train[train[TARGET_COL] == 'APPLICATION']

    X_benign = benign[feat].values.astype('float32')
    print(f"Benign / baseline samples: {len(X_benign):,}")

    from sklearn.model_selection import train_test_split
    X_ae_train, X_ae_val = train_test_split(X_benign, test_size=0.2, random_state=42)

    input_dim = X_ae_train.shape[1]
    inp = layers.Input(shape=(input_dim,))
    enc = layers.Dense(16, activation='relu')(inp)
    enc = layers.Dense(8,  activation='relu')(enc)    # bottleneck
    dec = layers.Dense(16, activation='relu')(enc)
    out = layers.Dense(input_dim, activation='linear')(dec)

    autoencoder = tf.keras.Model(inputs=inp, outputs=out)
    autoencoder.compile(optimizer='adam', loss='mse')

    autoencoder.fit(
        X_ae_train, X_ae_train,
        epochs=50, batch_size=64, shuffle=True,
        validation_data=(X_ae_val, X_ae_val),
        callbacks=[EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)],
        verbose=1
    )

    # The threshold is set at the 99th percentile of BENIGN reconstruction errors.
    # Anything above this in production is "too weird to be normal traffic".
    reconstructions = autoencoder.predict(X_ae_val, verbose=0)
    mse = np.mean(np.power(X_ae_val - reconstructions, 2), axis=1)
    threshold = float(np.percentile(mse, 99))
    print(f"Anomaly threshold: {threshold:.6f}")

    ae_path = os.path.join(MODEL_DIR, 'autoencoder_fixed.keras')
    autoencoder.save(ae_path)

    thresh_path = os.path.join(MODEL_DIR, 'anomaly_threshold_fixed.json')
    with open(thresh_path, 'w') as f:
        json.dump({'threshold': threshold, 'input_dim': input_dim}, f)

    print(f"Autoencoder saved")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  Main                                                                     ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
def main():
    X_train, X_val, X_test, y_train, y_val, y_test, le, feat = load_splits()
    print(f"Loaded fixed data: {X_train.shape[1]} features, {len(le.classes_)} classes")
    print(f"Classes: {list(le.classes_)}")

    # 1. CNN
    cnn_model, history = train_cnn(X_train, X_val, X_test, y_train, y_val, y_test, le)

    # 2. Hybrid
    rf, feat_extractor = train_hybrid(cnn_model, X_train, X_test, y_train, y_test, le)

    # 3. Guard
    train_guard(X_train, X_test, y_train, y_test, le)

    # 4. Autoencoder
    train_autoencoder(le)

    print("\n" + "=" * 70)
    print("ALL MODELS TRAINED SUCCESSFULLY ON LEAK-FREE DATA")
    print("=" * 70)
    print(f"   Models saved in: {MODEL_DIR}/")
    print(f"   History saved to: {MODEL_DIR}/training_history.json")
    print(f"\n   Next step: python final_analysis/03_generate_all_plots.py")

if __name__ == '__main__':
    main()
