"""
Hybrid Model 2: Voting Ensemble (CNN + Decision Tree + Random Forest)
Combines predictions from multiple models through weighted voting
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path
from loguru import logger
import json
import time

class VotingEnsemble:
    """Weighted voting ensemble of multiple models"""
    
    def __init__(self, cnn_path, dt_path, rf_path, weights=None):
        """
        Initialize voting ensemble
        
        Args:
            cnn_path: Path to CNN model
            dt_path: Path to Decision Tree model
            rf_path: Path to Random Forest model
            weights: Voting weights [cnn_weight, dt_weight, rf_weight]
        """
        # Load models
        self.cnn = keras.models.load_model(cnn_path, compile=False)
        self.decision_tree = joblib.load(dt_path)
        self.random_forest = joblib.load(rf_path)
        
        # Set weights (default: equal voting)
        self.weights = weights if weights else [0.33, 0.33, 0.34]
        
        self.label_encoder = LabelEncoder()
        
        logger.info("Initialized Voting Ensemble")
        logger.info(f"  Weights: CNN={self.weights[0]:.2f}, "
                   f"DT={self.weights[1]:.2f}, RF={self.weights[2]:.2f}")
    
    def fit(self, y_train):
        """Fit label encoder"""
        self.label_encoder.fit(y_train)
        self.classes_ = self.label_encoder.classes_
        return self
    
    def predict_proba(self, X):
        """Get probability predictions from all models"""
        # CNN predictions
        cnn_proba = self.cnn.predict(X, verbose=0)
        
        # Decision Tree predictions
        dt_proba = self.decision_tree.predict_proba(X)
        
        # Random Forest predictions
        rf_proba = self.random_forest.predict_proba(X)
        
        # Weighted average
        ensemble_proba = (
            self.weights[0] * cnn_proba +
            self.weights[1] * dt_proba +
            self.weights[2] * rf_proba
        )
        
        return ensemble_proba
    
    def predict(self, X):
        """Predict using weighted voting"""
        proba = self.predict_proba(X)
        y_pred_encoded = np.argmax(proba, axis=1)
        y_pred = self.label_encoder.inverse_transform(y_pred_encoded)
        return y_pred
    
    def evaluate(self, X_test, y_test):
        """Evaluate ensemble"""
        logger.info("Evaluating Voting Ensemble...")
        
        # Measure inference time
        start_time = time.time()
        y_pred = self.predict(X_test)
        inference_time = (time.time() - start_time) / len(X_test) * 1000
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        results = {
            'accuracy': float(accuracy),
            'inference_time_ms': float(inference_time),
            'weights': self.weights,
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


# Main script
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    
    print("\n" + "="*70)
    print("HYBRID MODEL 2: VOTING ENSEMBLE")
    print("="*70)
    
    try:
        # Load data
        print("\nLoading data...")
        train_df = pd.read_csv('src/preprocessing/data/processed/selected_train.csv')
        test_df = pd.read_csv('src/preprocessing/data/processed/selected_test.csv')
        
        feature_cols = [col for col in train_df.columns 
                       if col not in ['attack_type', 'source_file']]
        
        X_test = test_df[feature_cols].values.astype('float32')
        y_test = test_df['attack_type'].values
        y_train = train_df['attack_type'].values
        
        print(f"✓ Data loaded")
        
        # Initialize ensemble
        ensemble = VotingEnsemble(
            cnn_path='models/cnn_standard/cnn_standard.keras',
            dt_path='results/baseline_selected/models/decision_tree.pkl',
            rf_path='results/baseline_selected/models/random_forest.pkl',
            weights=[0.30, 0.35, 0.35]  # Slightly favor traditional ML
        )
        
        # Fit label encoder
        ensemble.fit(y_train)
        
        # Evaluate
        print("\n" + "="*70)
        print("EVALUATION")
        print("="*70)
        results = ensemble.evaluate(X_test, y_test)
        
        # Print report
        print("\nClassification Report:")
        print(classification_report(y_test, ensemble.predict(X_test), zero_division=0))
        
        # Save results
        results_path = Path('results/hybrid/hybrid2_voting_results.json')
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        print(f"Accuracy:       {results['accuracy']*100:.2f}%")
        print(f"Inference Time: {results['inference_time_ms']:.3f}ms")
        print(f"\n✅ Hybrid 2 complete!")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
