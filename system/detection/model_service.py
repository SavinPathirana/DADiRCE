"""
Model Service for Real-time DDoS Detection

This is the inference engine that sits behind the Flask API. It loads the full multi-tiered detection pipeline into memory:
  - Tier 1: Guard (Decision Tree) for fast filtering
  - Tier 2: Hybrid CNN-RF for accurate classification
  - Tier 3: Autoencoder for zero-day anomaly detection

Once loaded, it exposes a single .predict() method that routes each request through the appropriate tiers based on confidence thresholds.
"""

import numpy as np
import pandas as pd
import pickle
import json
import joblib
from pathlib import Path
from datetime import datetime
import tensorflow as tf
from typing import Dict, List, Tuple, Optional

class ModelService:
    """Manages model loading and real-time predictions across all three defence tiers."""
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.cnn_model = None
        self.rf_model = None
        self.scaler = None
        self.selector = None
        self.feature_names = None
        self.is_loaded = False
        
        # Maps integer class indices to human-readable attack type names.
        # The alphabetical order matches scikit-learn's LabelEncoder convention.
        self.attack_types = {
            0: "APPLICATION",
            1: "TCP_SYN", 
            2: "UDP"
        }
        
        # Confidence thresholds that determine how to categorise severity
        self.severity_thresholds = {
            'high': 0.95,
            'medium': 0.85,
            'low': 0.0
        }
        
    def load_models(self) -> bool:
        """Load all models and preprocessing artefacts from disk.
        
        This includes the CNN, the Random Forest, the scaler, the feature
        selector, the Guard model, and the Autoencoder. After loading, it
        compiles fast inference functions using @tf.function to avoid the
        overhead of TF's dataset pipeline on single-sample predictions.
        """
        try:
            print("Loading Hybrid CNN-RF model...")
            
            # --- CNN Model ---
            cnn_path = self.models_dir / "cnn_standard" / "cnn_standard.keras"
            if not cnn_path.exists():
                raise FileNotFoundError(f"CNN model not found at {cnn_path}")
            self.cnn_model = tf.keras.models.load_model(str(cnn_path))
            print(f"CNN loaded from {cnn_path}")
            
            # Print layer names for debugging model architecture
            print("Model Layers:")
            for i, layer in enumerate(self.cnn_model.layers):
                print(f"  {i}: {layer.name} ({layer.__class__.__name__})")

            # --- Feature Extractor ---
            # Needs to extract intermediate features from the CNN's penultimate dense layer to feed into the Random Forest classifier. 
            # This creates a truncated version of the CNN that outputs those 32-dimensional features.
            try:
                # Try the Functional API approach first (works for most Keras models)
                inputs = self.cnn_model.inputs
                if not inputs:
                     inputs = self.cnn_model.input
                
                output = self.cnn_model.get_layer("dense_3").output
                self.feature_extractor = tf.keras.Model(inputs=inputs, outputs=output)
                print("Feature extractor created from 'dense_3' layer (Functional API)")
                
            except Exception as e:
                print(f"Functional API extraction failed: {e}")
                
                # Fallback: manually slice the Sequential model up to the target layer
                try:
                    layers_to_keep = []
                    found_target = False
                    for layer in self.cnn_model.layers:
                        layers_to_keep.append(layer)
                        if layer.name == "dense_3":
                            found_target = True
                            break
                    
                    if found_target:
                        print("Attempting to build Sequential extractor...")
                        self.feature_extractor = tf.keras.Sequential(layers_to_keep)
                        self.feature_extractor.build((None, 29))
                        print("Feature extractor created via Sequential slicing")
                    else:
                        raise ValueError("Layer 'dense_3' not found in layer list")
                        
                except Exception as e2:
                    print(f"Feature extractor creation failed completely: {e2}")
                    # Use the full model as a last resort (predictions may be wrong)
                    self.feature_extractor = self.cnn_model
            
            # --- Random Forest Classifier ---
            rf_path = self.models_dir / "hybrid" / "hybrid_cnn_rf_classifier.pkl"
            if not rf_path.exists():
                raise FileNotFoundError(f"RF model not found at {rf_path}")
            with open(rf_path, 'rb') as f:
                self.rf_model = joblib.load(f)
            print(f"Random Forest loaded from {rf_path}")
            
            # --- Feature Scaler (69-feature, fitted on raw training data) ---
            scaler_path = self.models_dir / "scaler.pkl"
            if scaler_path.exists():
                self.scaler = joblib.load(scaler_path)
                print(f"Scaler loaded from {scaler_path} (n_features={getattr(self.scaler, 'n_features_in_', '?')})")
            else:
                print("No scaler found - using raw features")
            
            # --- Feature Selector (SelectKBest: 69 → 29 features) ---
            selector_path = self.models_dir / "selector.pkl"
            if selector_path.exists():
                self.selector = joblib.load(selector_path)
                print(f"Selector loaded from {selector_path}")
            else:
                print("No selector found - using all features")
            
            # --- Feature Column Names ---
            # Load from the pipeline metadata file, or fall back to reading the CSV header directly
            pipeline_path = self.models_dir / "feature_pipeline.json"
            if pipeline_path.exists():
                with open(pipeline_path, 'r') as f:
                    pipe_meta = json.load(f)
                self.feature_names = pipe_meta.get('raw_feature_columns', [])
                print(f"Loaded {len(self.feature_names)} raw feature column names")
            else:
                feature_path = Path("data/processed/cleaned_dataset.csv")
                if feature_path.exists():
                    import numpy as _np
                    df = pd.read_csv(feature_path, nrows=1)
                    df.columns = df.columns.str.strip()
                    drop = ['attack_type', 'source_file', 'Label', 'Unnamed: 0']
                    self.feature_names = [c for c in df.columns if c not in drop]
                    self.feature_names = df[self.feature_names].select_dtypes(include=[_np.number]).columns.tolist()
                    print(f"Loaded {len(self.feature_names)} features from dataset header")
            
            # --- Guard Model (Tier 1 Decision Tree) ---
            guard_path = self.models_dir / "guard.pkl"
            guard_le_path = self.models_dir / "guard_label_encoder.pkl"
            
            if guard_path.exists() and guard_le_path.exists():
                with open(guard_path, 'rb') as f:
                    self.guard_model = joblib.load(f)
                with open(guard_le_path, 'rb') as f:
                    self.guard_le = joblib.load(f)
                print(f"Guard Model loaded (Tier 1 Defense)")
            else:
                self.guard_model = None
                print("Guard Model not found - Tier 1 Defense Disabled")
            
            # --- Autoencoder (Tier 3 Zero-Day Detector) ---
            autoencoder_path = self.models_dir / "autoencoder.keras"
            threshold_path = self.models_dir / "anomaly_threshold.json"
            
            if autoencoder_path.exists() and threshold_path.exists():
                self.autoencoder = tf.keras.models.load_model(str(autoencoder_path))
                with open(threshold_path, 'r') as f:
                    data = json.load(f)
                    self.anomaly_threshold = data['threshold']
                print(f"Zero-Day Detector loaded (Threshold: {self.anomaly_threshold:.4f})")
            else:
                self.autoencoder = None
                self.anomaly_threshold = None
                print("Zero-Day Detector not found - Audit Layer Disabled")
            
            # Compile fast inference functions to cut per-sample latency
            self._build_fast_inference()
            
            self.is_loaded = True
            print("Model service initialized successfully!")
            return True
            
        except Exception as e:
            print(f"Error loading models: {e}")
            self.is_loaded = False
            return False
    
    def _build_fast_inference(self):
        """Create compiled @tf.function inference wrappers for low-latency prediction.
        
        Using model(x, training=False) instead of model.predict(x) avoids TensorFlow's dataset pipeline overhead (~100ms per call), 
        Reducing single-sample latency to ~3-5ms. 
        The first call triggers graph tracing;
        subsequent calls execute the compiled graph directly.
        """
        @tf.function(reduce_retracing=True)
        def _fast_cnn(x):
            return self.cnn_model(x, training=False)
        
        @tf.function(reduce_retracing=True)
        def _fast_feature_extract(x):
            return self.feature_extractor(x, training=False)
        
        self._fast_cnn = _fast_cnn
        self._fast_feature_extract = _fast_feature_extract
        
        if self.autoencoder:
            @tf.function(reduce_retracing=True)
            def _fast_autoencoder(x):
                return self.autoencoder(x, training=False)
            self._fast_autoencoder = _fast_autoencoder
        else:
            self._fast_autoencoder = None
        
        # Warm up with a dummy input to trigger graph compilation now rather than on the first real request
        dummy = tf.zeros((1, 29), dtype=tf.float32)
        _ = self._fast_feature_extract(dummy)
        if self._fast_autoencoder:
            _ = self._fast_autoencoder(dummy)
        print("Fast inference compiled (tf.function + direct call)")
    
    def preprocess_features(self, features: np.ndarray) -> np.ndarray:
        """Apply the training-time preprocessing pipeline: scale (69 features)
        then select (down to 29 features) to match what the models expect.
        """
        if self.scaler is not None:
            features = self.scaler.transform(features)
        if self.selector is not None:
            features = self.selector.transform(features)
        return features
    
    def predict(self, features: np.ndarray, audit_probability: float = 0.01) -> Dict:
        """Run a sample through the full multi-tiered detection pipeline.
        
        The flow is:
          1. Preprocess the raw features (scale + select)
          2. Tier 3 (Autoencoder): randomly sampled based on audit_probability
          3. Tier 1 (Guard): if it says safe AND no anomaly, return early
          4. Tier 2 (Hybrid CNN-RF): full classification for uncertain samples
          5. Override logic: if the Autoencoder flagged it but the classifier said benign, trust the Autoencoder and label it ZERO_DAY_SUSPECT
        """
        if not self.is_loaded:
            raise RuntimeError("Models not loaded. Call load_models() first.")
        
        try:
            # Ensure the input is a 2D array with float32 dtype
            if features.ndim == 1:
                features = features.reshape(1, -1)
            features = np.asarray(features).astype('float32')
            
            # Run through the preprocessing pipeline
            features_scaled = self.preprocess_features(features)
            
            # Initialise anomaly tracking variables
            is_anomaly = False
            reconstruction_error = 0.0
            audit_run = False
            
            # --- TIER 3: ZERO-DAY AUDIT (Autoencoder) ---
            # Only runs on a random subset of requests (default 1%) to keep CPU usage low. 
            # When triggered, it reconstructs the input and checks if the reconstruction error exceeds the learned threshold.
            if self.autoencoder and (np.random.rand() < audit_probability):
                audit_run = True
                x_tensor = tf.constant(features_scaled, dtype=tf.float32)
                reconstructed = self._fast_autoencoder(x_tensor).numpy()
                mse = np.mean(np.power(features_scaled - reconstructed, 2))
                reconstruction_error = float(mse)
                
                if mse > self.anomaly_threshold:
                    is_anomaly = True
            
            # --- TIER 1: GUARD (Decision Tree) ---
            # The Guard makes a fast, lightweight classification. If it says the traffic is safe and the Autoencoder didn't flag it, 
            # return immediately — no need to invoke the expensive Tier 2 models.
            if self.guard_model:
                guard_pred_idx = self.guard_model.predict(features_scaled)[0]
                guard_label = self.guard_le.inverse_transform([guard_pred_idx])[0]
                
                if guard_label in ['BENIGN', 'APPLICATION'] and not is_anomaly:
                    return {
                        'attack_type': guard_label,
                        'confidence': 1.0, 
                        'severity': 'low',
                        'probabilities': {guard_label: 1.0},
                        'timestamp': datetime.now().isoformat(),
                        'model': 'Guard (DT)',
                        'tier': 1
                    }
                elif guard_label in ['BENIGN', 'APPLICATION'] and is_anomaly:
                    # The Guard missed it, but the Autoencoder caught something unusual — flag it as a potential zero-day attack
                    return {
                        'attack_type': 'ZERO_DAY_SUSPECT',
                        'confidence': 0.8,
                        'severity': 'high',
                        'probabilities': {'ZERO_DAY': 1.0},
                        'timestamp': datetime.now().isoformat(),
                        'model': 'Zero-Day Detector (Autoencoder)',
                        'tier': 3,
                        'reconstruction_error': reconstruction_error
                    }
            
            # --- TIER 2: HYBRID (CNN-RF) ---
            # If the Guard flagged it as suspicious, passes it to the Hybrid model.
            # The CNN classifies first; if it's very confident (>99%), skips the RF entirely to save time.
            CNN_CONFIDENCE_THRESHOLD = 0.99
            
            # Step 1: Get the CNN's softmax predictions
            x_tensor = tf.constant(features_scaled, dtype=tf.float32)
            cnn_proba = self._fast_cnn(x_tensor).numpy()[0]
            cnn_pred_idx = int(np.argmax(cnn_proba))
            cnn_confidence = float(cnn_proba[cnn_pred_idx])
            
            if cnn_confidence >= CNN_CONFIDENCE_THRESHOLD:
                # CNN is highly confident — skip the Random Forest
                attack_type = self.attack_types[cnn_pred_idx]
                confidence = cnn_confidence
                rf_proba = cnn_proba
                model_name = 'Hybrid CNN-RF (CNN fast-path)'
                tier = 2
            else:
                # CNN is uncertain — extract its features and pass to the RF
                cnn_features = self._fast_feature_extract(x_tensor).numpy()
                rf_pred = self.rf_model.predict(cnn_features)[0]
                rf_proba = self.rf_model.predict_proba(cnn_features)[0]
                attack_type = self.attack_types[rf_pred]
                confidence = float(rf_proba[rf_pred])
            
            # --- Anomaly override logic ---
            # If the Autoencoder flagged this sample but the classifier thinks it's benign, the Autoencoder takes precedence (potential zero-day).
            # If both agree it's an attack, alert the anomaly but keep theclassifier's label since it's a known attack variant.
            if  is_anomaly:
                if attack_type == 'BENIGN' or confidence < 0.6:
                     attack_type = 'ZERO_DAY_SUSPECT'
                     severity = 'high'
                     model_name = 'Zero-Day Detector (Autoencoder)'
                     tier = 3
                else:
                     model_name = 'Hybrid + Audit'
                     tier = 2
            else:
                 model_name = 'Hybrid CNN-RF'
                 tier = 2
            
            # Determine severity from confidence level
            severity = self._get_severity(confidence)
            if is_anomaly: severity = 'high'
            
            # Build the full probability distribution for all attack classes
            probabilities = {
                self.attack_types[i]: float(prob) 
                for i, prob in enumerate(rf_proba)
            }
            
            result = {
                'attack_type': attack_type,
                'confidence': confidence,
                'severity': severity,
                'probabilities': probabilities,
                'timestamp': datetime.now().isoformat(),
                'model': model_name,
                'tier': tier,
                'audit_run': audit_run,
                'reconstruction_error': reconstruction_error
            }
            
            return result
            
        except Exception as e:
            raise RuntimeError(f"Prediction error: {e}")
    
    def batch_predict(self, features_batch: np.ndarray) -> List[Dict]:
        """Run predictions for a batch of samples (convenience wrapper)."""
        if not self.is_loaded:
            raise RuntimeError("Models not loaded.")
        
        results = []
        for features in features_batch:
            result = self.predict(features)
            results.append(result)
        
        return results
    
    def _get_severity(self, confidence: float) -> str:
        """Map a confidence score to a severity level."""
        if confidence >= self.severity_thresholds['high']:
            return 'high'
        elif confidence >= self.severity_thresholds['medium']:
            return 'medium'
        else:
            return 'low'
    
    def get_model_info(self) -> Dict:
        """Return metadata about the currently loaded models."""
        if not self.is_loaded:
            return {'status': 'not_loaded'}
        
        return {
            'status': 'loaded',
            'model_type': 'Adaptive Hybrid (Guard + CNN-RF)',
            'cnn_layers': len(self.cnn_model.layers) if self.cnn_model else 0,
            'rf_estimators': self.rf_model.n_estimators if self.rf_model else 0,
            'features': len(self.feature_names) if self.feature_names else 0,
            'guard_active': self.guard_model is not None,
            'attack_types': list(self.attack_types.values()),
            'scaler_available': self.scaler is not None
        }


# Global singleton — imported by the Flask app and other modules
model_service = ModelService()