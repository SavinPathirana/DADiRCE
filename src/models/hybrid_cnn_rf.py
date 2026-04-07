"""
Hybrid Model 1: CNN Feature Extractor + Random Forest Classifier
Combines deep feature learning with interpretable classification
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path
from loguru import logger
import json
import time

class HybridCNNRandomForest:
    """CNN for feature extraction + Random Forest for classification"""
    
    def __init__(self, cnn_model_path, n_estimators=100):
        """
        Initialize hybrid model
        
        Args:
            cnn_model_path: Path to trained CNN model
            n_estimators: Number of trees in Random Forest
        """
        # Load CNN (compile=False to avoid issues)
        self.cnn_full = keras.models.load_model(cnn_model_path, compile=False)
        
        # Create feature extractor by removing last layer
        # Build a functional model from input to second-to-last layer
        input_layer = self.cnn_full.layers[0].input if hasattr(self.cnn_full.layers[0], 'input') else keras.Input(shape=(29,))
        
        # Get output from second-to-last layer (before final classification)
        x = input_layer
        for layer in self.cnn_full.layers[:-1]:  # All layers except last
            x = layer(x)
        
        self.feature_extractor = keras.Model(inputs=input_layer, outputs=x)
        
        # Initialize Random Forest
        self.rf_classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=20,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        
        self.label_encoder = LabelEncoder()
        
        feature_dim = self.feature_extractor.output.shape[-1]
        logger.info(f"Initialized Hybrid CNN-RF")
        logger.info(f"  CNN feature dim: {feature_dim}")
        logger.info(f"  Random Forest: {n_estimators} trees")
    
    def extract_features(self, X):
        """Extract deep features using CNN"""
        return self.feature_extractor.predict(X, verbose=0)
    
    def fit(self, X_train, y_train):
        """Train Random Forest on CNN features"""
        logger.info("Extracting CNN features from training data...")
        
        # Encode labels
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        
        # Extract features
        start_time = time.time()
        X_train_features = self.extract_features(X_train)
        feature_time = time.time() - start_time
        logger.info(f"✓ Features extracted in {feature_time:.2f}s")
        logger.info(f"  Feature shape: {X_train_features.shape}")
        
        # Train Random Forest
        logger.info("Training Random Forest on deep features...")
        start_time = time.time()
        self.rf_classifier.fit(X_train_features, y_train_encoded)
        training_time = time.time() - start_time
        logger.info(f"✓ Random Forest trained in {training_time:.2f}s")
        
        return self
    
    def predict(self, X):
        """Predict using hybrid model"""
        # Extract features
        X_features = self.extract_features(X)
        
        # Classify with Random Forest
        y_pred_encoded = self.rf_classifier.predict(X_features)
        
        # Decode labels
        y_pred = self.label_encoder.inverse_transform(y_pred_encoded)
        
        return y_pred
    
    def evaluate(self, X_test, y_test):
        """Evaluate hybrid model"""
        logger.info("Evaluating Hybrid CNN-RF model...")
        
        # Measure inference time
        start_time = time.time()
        y_pred = self.predict(X_test)
        inference_time = (time.time() - start_time) / len(X_test) * 1000  # ms
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        results = {
            'accuracy': float(accuracy),
            'inference_time_ms': float(inference_time),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(
                y_test, y_pred,
                output_dict=True,
                zero_division=0
            )
        }
        
        logger.info(f"✓ Accuracy: {accuracy*100:.2f}%")
        logger.info(f"✓ Inference: {inference_time:.3f}ms per sample")
        
        return results
    
    def save(self, output_dir='models/hybrid'):
        """Save hybrid model"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save Random Forest
        rf_path = output_dir / 'hybrid_cnn_rf_classifier.pkl'
        joblib.dump(self.rf_classifier, rf_path)
        
        # Save label encoder
        encoder_path = output_dir / 'hybrid_cnn_rf_label_encoder.pkl'
        joblib.dump(self.label_encoder, encoder_path)
        
        logger.info(f"✓ Hybrid model saved to {output_dir}")


# Main training script
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    
    print("\n" + "="*70)
    print("HYBRID MODEL 1: CNN FEATURE EXTRACTOR + RANDOM FOREST")
    print("="*70)
    
    try:
        # Load data
        print("\nLoading data...")
        train_df = pd.read_csv('src/preprocessing/data/processed/selected_train.csv')
        test_df = pd.read_csv('src/preprocessing/data/processed/selected_test.csv')
        
        feature_cols = [col for col in train_df.columns 
                       if col not in ['attack_type', 'source_file']]
        
        X_train = train_df[feature_cols].values.astype('float32')
        y_train = train_df['attack_type'].values
        
        X_test = test_df[feature_cols].values.astype('float32')
        y_test = test_df['attack_type'].values
        
        print(f"✓ Training: {X_train.shape}")
        print(f"✓ Testing: {X_test.shape}")
        
        # Initialize hybrid model (using best CNN: standard)
        hybrid = HybridCNNRandomForest(
            cnn_model_path='models/cnn_standard/cnn_standard.keras',
            n_estimators=100
        )
        
        # Train
        print("\n" + "="*70)
        print("TRAINING HYBRID MODEL")
        print("="*70)
        hybrid.fit(X_train, y_train)
        
        # Evaluate
        print("\n" + "="*70)
        print("EVALUATION")
        print("="*70)
        results = hybrid.evaluate(X_test, y_test)
        
        # Print classification report
        print("\nClassification Report:")
        print(classification_report(y_test, hybrid.predict(X_test), zero_division=0))
        
        # Save
        hybrid.save()
        
        # Save results
        results_path = Path('results/hybrid/hybrid1_cnn_rf_results.json')
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        print(f"Model:          Hybrid CNN-RF")
        print(f"Accuracy:       {results['accuracy']*100:.2f}%")
        print(f"Inference Time: {results['inference_time_ms']:.3f}ms")
        print(f"\n✅ Hybrid 1 complete!")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()