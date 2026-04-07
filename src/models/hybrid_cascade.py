"""
Hybrid Model 3: Two-Stage Cascade (Fast Filter + Deep Classifier)
Stage 1: Decision Tree for fast binary filtering (benign vs attack)
Stage 2: CNN for multi-class attack classification
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path
from loguru import logger
import json
import time

class TwoStageCascade:
    """Two-stage cascade classifier"""
    
    def __init__(self, stage1_model_path, stage2_model_path, confidence_threshold=0.99):
        """
        Initialize cascade
        
        Args:
            stage1_model_path: Path to fast binary classifier (Decision Tree)
            stage2_model_path: Path to deep multi-class classifier (CNN)
            confidence_threshold: Confidence for stage 1 pass-through
        """
        # Stage 1: Fast binary filter
        self.stage1 = joblib.load(stage1_model_path)
        
        # Stage 2: Deep multi-class classifier
        self.stage2 = keras.models.load_model(stage2_model_path, compile=False)
        
        self.confidence_threshold = confidence_threshold
        self.label_encoder = LabelEncoder()
        
        logger.info("Initialized Two-Stage Cascade")
        logger.info(f"  Stage 1: Fast binary filter")
        logger.info(f"  Stage 2: Deep multi-class classifier")
        logger.info(f"  Confidence threshold: {confidence_threshold}")
    
    def fit(self, y_train):
        """Fit label encoder"""
        # Add 'BENIGN' class for stage 1
        all_classes = np.unique(np.concatenate([y_train, ['BENIGN']]))
        self.label_encoder.fit(all_classes)
        return self
    
    def predict(self, X):
        """Predict using cascade"""
        predictions = []
        stage1_count = 0
        stage2_count = 0
        
        # Process each sample
        for sample in X:
            sample_2d = sample.reshape(1, -1)
            
            # Stage 1: Check if benign with high confidence
            stage1_proba = self.stage1.predict_proba(sample_2d)[0]
            
            # Find benign class probability
            # Assuming class order from training
            # For simplicity, assume highest probability class
            max_confidence = np.max(stage1_proba)
            
            if max_confidence >= self.confidence_threshold:
                # High confidence - use Stage 1 prediction
                stage1_pred = self.stage1.predict(sample_2d)[0]
                predictions.append(stage1_pred)
                stage1_count += 1
            else:
                # Low confidence - use Stage 2 (CNN) for detailed classification
                stage2_proba = self.stage2.predict(sample_2d, verbose=0)[0]
                stage2_pred_idx = np.argmax(stage2_proba)
                stage2_pred = self.label_encoder.classes_[stage2_pred_idx]
                predictions.append(stage2_pred)
                stage2_count += 1
        
        logger.info(f"  Stage 1 decisions: {stage1_count} ({stage1_count/len(X)*100:.1f}%)")
        logger.info(f"  Stage 2 decisions: {stage2_count} ({stage2_count/len(X)*100:.1f}%)")
        
        return np.array(predictions)
    
    def evaluate(self, X_test, y_test):
        """Evaluate cascade"""
        logger.info("Evaluating Two-Stage Cascade...")
        
        # Measure inference time
        start_time = time.time()
        y_pred = self.predict(X_test)
        total_time = time.time() - start_time
        inference_time = total_time / len(X_test) * 1000
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        results = {
            'accuracy': float(accuracy),
            'inference_time_ms': float(inference_time),
            'total_inference_time_s': float(total_time),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(
                y_test, y_pred,
                output_dict=True,
                zero_division=0
            )
        }
        
        logger.info(f"✓ Accuracy: {accuracy*100:.2f}%")
        logger.info(f"✓ Avg Inference: {inference_time:.3f}ms per sample")
        
        return results


# Main script
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    
    print("\n" + "="*70)
    print("HYBRID MODEL 3: TWO-STAGE CASCADE")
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
        
        # Initialize cascade
        cascade = TwoStageCascade(
            stage1_model_path='results/baseline_selected/models/decision_tree.pkl',
            stage2_model_path='models/cnn_standard/cnn_standard.keras',
            confidence_threshold=0.95
        )
        
        # Fit
        cascade.fit(y_train)
        
        # Evaluate
        print("\n" + "="*70)
        print("EVALUATION")
        print("="*70)
        results = cascade.evaluate(X_test, y_test)
        
        # Print report
        print("\nClassification Report:")
        print(classification_report(y_test, cascade.predict(X_test), zero_division=0))
        
        # Save results
        results_path = Path('results/hybrid/hybrid3_cascade_results.json')
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        print(f"Accuracy:       {results['accuracy']*100:.2f}%")
        print(f"Inference Time: {results['inference_time_ms']:.3f}ms")
        print(f"\n✅ Hybrid 3 complete!")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
