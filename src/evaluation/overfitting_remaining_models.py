"""
Overfitting Analysis for Remaining 7 Models
Analyzes Gradient Boosting, Compressed CNNs, and Hybrids
"""

from unicodedata import name
import pandas as pd
import numpy as np
import json
import joblib
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

class RemainingModelsOverfittingAnalyzer:
    """Analyze overfitting for the 7 remaining models"""
    
    def __init__(self):
        self.results = {}
        
    def load_datasets(self):
        """Load all three datasets"""
        print("\n" + "="*70)
        print("LOADING DATASETS")
        print("="*70)
        
        # SelectKBest datasets (for ML and Hybrids)
        self.train_df = pd.read_csv('src/preprocessing/data/processed/selected_train.csv')
        self.val_df = pd.read_csv('src/preprocessing/data/processed/selected_val.csv')
        self.test_df = pd.read_csv('src/preprocessing/data/processed/selected_test.csv')
        
        # PCA datasets (for Compressed CNNs)
        self.train_pca_df = pd.read_csv('src/preprocessing/data/processed/pca_train.csv')
        self.val_pca_df = pd.read_csv('src/preprocessing/data/processed/pca_val.csv')
        self.test_pca_df = pd.read_csv('src/preprocessing/data/processed/pca_test.csv')
        
        # Extract features and labels - SelectKBest
        self.feature_cols = [col for col in self.train_df.columns 
                            if col not in ['attack_type', 'source_file']]
        
        self.X_train = self.train_df[self.feature_cols].values
        self.y_train = self.train_df['attack_type'].values
        self.X_val = self.val_df[self.feature_cols].values
        self.y_val = self.val_df['attack_type'].values
        self.X_test = self.test_df[self.feature_cols].values
        self.y_test = self.test_df['attack_type'].values
        
        # Extract features and labels - PCA
        self.pca_feature_cols = [col for col in self.train_pca_df.columns 
                                if col not in ['attack_type', 'source_file']]
        
        self.X_train_pca = self.train_pca_df[self.pca_feature_cols].values.astype('float32')
        self.y_train_pca = self.train_pca_df['attack_type'].values
        self.X_val_pca = self.val_pca_df[self.pca_feature_cols].values.astype('float32')
        self.y_val_pca = self.val_pca_df['attack_type'].values
        self.X_test_pca = self.test_pca_df[self.pca_feature_cols].values.astype('float32')
        self.y_test_pca = self.test_pca_df['attack_type'].values
        
        print(f"\n✓ SelectKBest Data Loaded:")
        print(f"  Train: {self.X_train.shape} | {len(self.y_train):,} samples")
        print(f"  Val:   {self.X_val.shape} | {len(self.y_val):,} samples")
        print(f"  Test:  {self.X_test.shape} | {len(self.y_test):,} samples")
        
        print(f"\n✓ PCA Data Loaded:")
        print(f"  Train: {self.X_train_pca.shape} | {len(self.y_train_pca):,} samples")
        print(f"  Val:   {self.X_val_pca.shape} | {len(self.y_val_pca):,} samples")
        print(f"  Test:  {self.X_test_pca.shape} | {len(self.y_test_pca):,} samples")
    
    def diagnose_overfitting(self, train_acc, val_acc, test_acc):
        """Diagnose overfitting based on accuracy gaps"""
        train_val_gap = (train_acc - val_acc) * 100
        train_test_gap = (train_acc - test_acc) * 100
        
        if train_val_gap > 5 or train_test_gap > 5:
            status = "⚠️ OVERFITTING DETECTED"
            severity = "HIGH" if train_val_gap > 10 else "MODERATE"
        elif train_val_gap > 2 or train_test_gap > 2:
            status = "⚠️ SLIGHT OVERFITTING"
            severity = "LOW"
        else:
            status = "✅ NO OVERFITTING"
            severity = "NONE"
            
        return status, severity, train_val_gap, train_test_gap
    
    def analyze_gradient_boosting(self):
        """Analyze Gradient Boosting"""
        print("\n" + "="*70)
        print("MODEL 1: GRADIENT BOOSTING")
        print("="*70)
        
        try:
            model = joblib.load('results/baseline_selected/models/gradient_boosting.pkl')
            
            # Predict on all three sets
            y_train_pred = model.predict(self.X_train)
            y_val_pred = model.predict(self.X_val)
            y_test_pred = model.predict(self.X_test)
            
            # Calculate accuracies
            train_acc = accuracy_score(self.y_train, y_train_pred)
            val_acc = accuracy_score(self.y_val, y_val_pred)
            test_acc = accuracy_score(self.y_test, y_test_pred)
            
            # Calculate F1 scores
            train_f1 = f1_score(self.y_train, y_train_pred, average='weighted', zero_division=0)
            val_f1 = f1_score(self.y_val, y_val_pred, average='weighted', zero_division=0)
            test_f1 = f1_score(self.y_test, y_test_pred, average='weighted', zero_division=0)
            
            # Diagnose
            status, severity, train_val_gap, train_test_gap = self.diagnose_overfitting(
                train_acc, val_acc, test_acc
            )
            
            self.results['Gradient Boosting'] = {
                'category': 'Traditional ML',
                'train_accuracy': train_acc,
                'val_accuracy': val_acc,
                'test_accuracy': test_acc,
                'train_f1': train_f1,
                'val_f1': val_f1,
                'test_f1': test_f1,
                'train_val_gap': train_val_gap,
                'train_test_gap': train_test_gap,
                'status': status,
                'severity': severity
            }
            
            print(f"\n📊 Performance:")
            print(f"  Train Accuracy: {train_acc*100:.2f}%")
            print(f"  Val Accuracy:   {val_acc*100:.2f}%")
            print(f"  Test Accuracy:  {test_acc*100:.2f}%")
            print(f"\n📈 Gaps:")
            print(f"  Train-Val Gap:  {train_val_gap:+.2f}%")
            print(f"  Train-Test Gap: {train_test_gap:+.2f}%")
            print(f"\n{status} (Severity: {severity})")
            
        except Exception as e:
            print(f"❌ Error: {e}")
    
    def analyze_compressed_cnn(self, arch_name):
        """Analyze Compressed CNN using TFLite model"""
        print(f"\n" + "="*70)
        print(f"COMPRESSED CNN: {arch_name.upper()}")
        print("="*70)
        
        try:
            # Load TFLite model
            model_path = f'models/compressed/cnn_{arch_name}_quantized_int8.tflite'
            interpreter = tf.lite.Interpreter(model_path=model_path)
            interpreter.allocate_tensors()
            
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            # Load label encoder
            encoder = joblib.load(f'models/cnn_{arch_name}/cnn_{arch_name}_label_encoder.pkl')
            
            # Helper function to predict with TFLite
            def predict_tflite(X_data):
                predictions = []
                for sample in X_data:
                    interpreter.set_tensor(input_details[0]['index'], 
                                         sample.reshape(1, -1).astype(np.float32))
                    interpreter.invoke()
                    output = interpreter.get_tensor(output_details[0]['index'])
                    predictions.append(np.argmax(output))
                return encoder.inverse_transform(predictions)
            
            # Predict on all three sets (using PCA data)
            print("  Predicting on train set...")
            y_train_pred = predict_tflite(self.X_train_pca)
            print("  Predicting on val set...")
            y_val_pred = predict_tflite(self.X_val_pca)
            print("  Predicting on test set...")
            y_test_pred = predict_tflite(self.X_test_pca)
            
            # Calculate accuracies
            train_acc = accuracy_score(self.y_train_pca, y_train_pred)
            val_acc = accuracy_score(self.y_val_pca, y_val_pred)
            test_acc = accuracy_score(self.y_test_pca, y_test_pred)
            
            # Calculate F1 scores
            train_f1 = f1_score(self.y_train_pca, y_train_pred, average='weighted', zero_division=0)
            val_f1 = f1_score(self.y_val_pca, y_val_pred, average='weighted', zero_division=0)
            test_f1 = f1_score(self.y_test_pca, y_test_pred, average='weighted', zero_division=0)
            
            # Diagnose
            status, severity, train_val_gap, train_test_gap = self.diagnose_overfitting(
                train_acc, val_acc, test_acc
            )
            
            model_name = f"CNN {arch_name.replace('_', ' ').title()} (Compressed)"
            self.results[model_name] = {
                'category': 'Compressed DL',
                'train_accuracy': train_acc,
                'val_accuracy': val_acc,
                'test_accuracy': test_acc,
                'train_f1': train_f1,
                'val_f1': val_f1,
                'test_f1': test_f1,
                'train_val_gap': train_val_gap,
                'train_test_gap': train_test_gap,
                'status': status,
                'severity': severity
            }
            
            print(f"\n📊 Performance:")
            print(f"  Train Accuracy: {train_acc*100:.2f}%")
            print(f"  Val Accuracy:   {val_acc*100:.2f}%")
            print(f"  Test Accuracy:  {test_acc*100:.2f}%")
            print(f"\n📈 Gaps:")
            print(f"  Train-Val Gap:  {train_val_gap:+.2f}%")
            print(f"  Train-Test Gap: {train_test_gap:+.2f}%")
            print(f"\n{status} (Severity: {severity})")
            
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    def analyze_hybrid_cnn_rf(self):
        """Analyze Hybrid CNN-RF"""
        print("\n" + "="*70)
        print("HYBRID MODEL 1: CNN FEATURE EXTRACTOR + RANDOM FOREST")
        print("="*70)
        
        try:
            # Load CNN feature extractor
            cnn = tf.keras.models.load_model('models/cnn_standard/cnn_standard.keras', compile=False)
            
            # Build feature extractor (all layers except last)
            input_layer = tf.keras.Input(shape=(29,))
            x = input_layer
            for layer in cnn.layers[:-1]:
                x = layer(x)
            feature_extractor = tf.keras.Model(inputs=input_layer, outputs=x)
            
            # Load Random Forest
            rf = joblib.load('models/hybrid/hybrid_cnn_rf_classifier.pkl')
            encoder = joblib.load('models/hybrid/hybrid_cnn_rf_label_encoder.pkl')
            
            # Extract features and predict
            print("  Extracting features from train set...")
            X_train_features = feature_extractor.predict(self.X_train.astype('float32'), verbose=0)
            print("  Extracting features from val set...")
            X_val_features = feature_extractor.predict(self.X_val.astype('float32'), verbose=0)
            print("  Extracting features from test set...")
            X_test_features = feature_extractor.predict(self.X_test.astype('float32'), verbose=0)
            
            # Predict with Random Forest
            y_train_pred_encoded = rf.predict(X_train_features)
            y_val_pred_encoded = rf.predict(X_val_features)
            y_test_pred_encoded = rf.predict(X_test_features)
            
            # Decode predictions
            y_train_pred = encoder.inverse_transform(y_train_pred_encoded)
            y_val_pred = encoder.inverse_transform(y_val_pred_encoded)
            y_test_pred = encoder.inverse_transform(y_test_pred_encoded)
            
            # Calculate accuracies
            train_acc = accuracy_score(self.y_train, y_train_pred)
            val_acc = accuracy_score(self.y_val, y_val_pred)
            test_acc = accuracy_score(self.y_test, y_test_pred)
            
            # Calculate F1 scores
            train_f1 = f1_score(self.y_train, y_train_pred, average='weighted', zero_division=0)
            val_f1 = f1_score(self.y_val, y_val_pred, average='weighted', zero_division=0)
            test_f1 = f1_score(self.y_test, y_test_pred, average='weighted', zero_division=0)
            
            # Diagnose
            status, severity, train_val_gap, train_test_gap = self.diagnose_overfitting(
                train_acc, val_acc, test_acc
            )
            
            self.results['Hybrid CNN-RF'] = {
                'category': 'Hybrid',
                'train_accuracy': train_acc,
                'val_accuracy': val_acc,
                'test_accuracy': test_acc,
                'train_f1': train_f1,
                'val_f1': val_f1,
                'test_f1': test_f1,
                'train_val_gap': train_val_gap,
                'train_test_gap': train_test_gap,
                'status': status,
                'severity': severity
            }
            
            print(f"\n📊 Performance:")
            print(f"  Train Accuracy: {train_acc*100:.2f}%")
            print(f"  Val Accuracy:   {val_acc*100:.2f}%")
            print(f"  Test Accuracy:  {test_acc*100:.2f}%")
            print(f"\n📈 Gaps:")
            print(f"  Train-Val Gap:  {train_val_gap:+.2f}%")
            print(f"  Train-Test Gap: {train_test_gap:+.2f}%")
            print(f"\n{status} (Severity: {severity})")
            
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    def analyze_hybrid_voting(self):
        """Analyze Hybrid Voting Ensemble"""
        print("\n" + "="*70)
        print("HYBRID MODEL 2: VOTING ENSEMBLE")
        print("="*70)
        
        try:
            # Load models
            cnn = tf.keras.models.load_model('models/cnn_standard/cnn_standard.keras', compile=False)
            cnn_encoder = joblib.load('models/cnn_standard/cnn_standard_label_encoder.pkl')
            dt = joblib.load('results/baseline_selected/models/decision_tree.pkl')
            rf = joblib.load('results/baseline_selected/models/random_forest.pkl')
            
            # Voting weights (from hybrid_voting.py)
            weights = [0.30, 0.35, 0.35]  # CNN, DT, RF
            
            # Helper function for voting
            def predict_voting(X_data):
                # CNN predictions
                cnn_proba = cnn.predict(X_data.astype('float32'), verbose=0)
                
                # DT predictions
                dt_proba = dt.predict_proba(X_data)
                
                # RF predictions
                rf_proba = rf.predict_proba(X_data)
                
                # Weighted voting
                ensemble_proba = (weights[0] * cnn_proba + 
                                weights[1] * dt_proba + 
                                weights[2] * rf_proba)
                
                # Get predictions
                pred_encoded = np.argmax(ensemble_proba, axis=1)
                return cnn_encoder.inverse_transform(pred_encoded)
            
            # Predict on all sets
            print("  Predicting on train set...")
            y_train_pred = predict_voting(self.X_train)
            print("  Predicting on val set...")
            y_val_pred = predict_voting(self.X_val)
            print("  Predicting on test set...")
            y_test_pred = predict_voting(self.X_test)
            
            # Calculate accuracies
            train_acc = accuracy_score(self.y_train, y_train_pred)
            val_acc = accuracy_score(self.y_val, y_val_pred)
            test_acc = accuracy_score(self.y_test, y_test_pred)
            
            # Calculate F1 scores
            train_f1 = f1_score(self.y_train, y_train_pred, average='weighted', zero_division=0)
            val_f1 = f1_score(self.y_val, y_val_pred, average='weighted', zero_division=0)
            test_f1 = f1_score(self.y_test, y_test_pred, average='weighted', zero_division=0)
            
            # Diagnose
            status, severity, train_val_gap, train_test_gap = self.diagnose_overfitting(
                train_acc, val_acc, test_acc
            )
            
            self.results['Hybrid Voting'] = {
                'category': 'Hybrid',
                'train_accuracy': train_acc,
                'val_accuracy': val_acc,
                'test_accuracy': test_acc,
                'train_f1': train_f1,
                'val_f1': val_f1,
                'test_f1': test_f1,
                'train_val_gap': train_val_gap,
                'train_test_gap': train_test_gap,
                'status': status,
                'severity': severity
            }
            
            print(f"\n📊 Performance:")
            print(f"  Train Accuracy: {train_acc*100:.2f}%")
            print(f"  Val Accuracy:   {val_acc*100:.2f}%")
            print(f"  Test Accuracy:  {test_acc*100:.2f}%")
            print(f"\n📈 Gaps:")
            print(f"  Train-Val Gap:  {train_val_gap:+.2f}%")
            print(f"  Train-Test Gap: {train_test_gap:+.2f}%")
            print(f"\n{status} (Severity: {severity})")
            
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    def analyze_hybrid_cascade(self):
        """Analyze Hybrid Cascade"""
        print("\n" + "="*70)
        print("HYBRID MODEL 3: TWO-STAGE CASCADE")
        print("="*70)
        
        try:
            # Load models
            stage1 = joblib.load('results/baseline_selected/models/decision_tree.pkl')
            stage2 = tf.keras.models.load_model('models/cnn_standard/cnn_standard.keras', compile=False)
            encoder = joblib.load('models/cnn_standard/cnn_standard_label_encoder.pkl')
            
            confidence_threshold = 0.95
            
            # Helper function for cascade prediction
            def predict_cascade(X_data):
                predictions = []
                stage1_count = 0
                stage2_count = 0
                
                for sample in X_data:
                    sample_2d = sample.reshape(1, -1)
                    
                    # Stage 1: Decision Tree
                    stage1_proba = stage1.predict_proba(sample_2d)[0]
                    max_confidence = np.max(stage1_proba)
                    
                    if max_confidence >= confidence_threshold:
                        # High confidence - use Stage 1
                        pred = stage1.predict(sample_2d)[0]
                        stage1_count += 1
                    else:
                        # Low confidence - use Stage 2 (CNN)
                        stage2_proba = stage2.predict(sample_2d.astype('float32'), verbose=0)[0]
                        pred_idx = np.argmax(stage2_proba)
                        pred = encoder.classes_[pred_idx]
                        stage2_count += 1
                    
                    predictions.append(pred)
                
                return np.array(predictions), stage1_count, stage2_count
            
            # Predict on all sets
            print("  Predicting on train set...")
            y_train_pred, train_s1, train_s2 = predict_cascade(self.X_train)
            print(f"    Stage 1: {train_s1:,} ({train_s1/len(self.X_train)*100:.1f}%)")
            print(f"    Stage 2: {train_s2:,} ({train_s2/len(self.X_train)*100:.1f}%)")
            
            print("  Predicting on val set...")
            y_val_pred, val_s1, val_s2 = predict_cascade(self.X_val)
            print(f"    Stage 1: {val_s1:,} ({val_s1/len(self.X_val)*100:.1f}%)")
            print(f"    Stage 2: {val_s2:,} ({val_s2/len(self.X_val)*100:.1f}%)")
            
            print("  Predicting on test set...")
            y_test_pred, test_s1, test_s2 = predict_cascade(self.X_test)
            print(f"    Stage 1: {test_s1:,} ({test_s1/len(self.X_test)*100:.1f}%)")
            print(f"    Stage 2: {test_s2:,} ({test_s2/len(self.X_test)*100:.1f}%)")
            
            # Calculate accuracies
            train_acc = accuracy_score(self.y_train, y_train_pred)
            val_acc = accuracy_score(self.y_val, y_val_pred)
            test_acc = accuracy_score(self.y_test, y_test_pred)
            
            # Calculate F1 scores
            train_f1 = f1_score(self.y_train, y_train_pred, average='weighted', zero_division=0)
            val_f1 = f1_score(self.y_val, y_val_pred, average='weighted', zero_division=0)
            test_f1 = f1_score(self.y_test, y_test_pred, average='weighted', zero_division=0)
            
            # Diagnose
            status, severity, train_val_gap, train_test_gap = self.diagnose_overfitting(
                train_acc, val_acc, test_acc
            )
            
            self.results['Hybrid Cascade'] = {
                'category': 'Hybrid',
                'train_accuracy': train_acc,
                'val_accuracy': val_acc,
                'test_accuracy': test_acc,
                'train_f1': train_f1,
                'val_f1': val_f1,
                'test_f1': test_f1,
                'train_val_gap': train_val_gap,
                'train_test_gap': train_test_gap,
                'status': status,
                'severity': severity,
                'cascade_stats': {
                    'train_stage1_pct': train_s1/len(self.X_train)*100,
                    'val_stage1_pct': val_s1/len(self.X_val)*100,
                    'test_stage1_pct': test_s1/len(self.X_test)*100
                }
            }
            
            print(f"\n📊 Performance:")
            print(f"  Train Accuracy: {train_acc*100:.2f}%")
            print(f"  Val Accuracy:   {val_acc*100:.2f}%")
            print(f"  Test Accuracy:  {test_acc*100:.2f}%")
            print(f"\n📈 Gaps:")
            print(f"  Train-Val Gap:  {train_val_gap:+.2f}%")
            print(f"  Train-Test Gap: {train_test_gap:+.2f}%")
            print(f"\n{status} (Severity: {severity})")
            
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    def run_all_analyses(self):
        """Run overfitting analysis on all 7 remaining models"""
        print("\n" + "="*70)
        print("OVERFITTING ANALYSIS - REMAINING 7 MODELS")
        print("="*70)
        
        # 1. Gradient Boosting
        self.analyze_gradient_boosting()
        
        # 2-4. Compressed CNNs
        for arch in ['ultra_light', 'standard', 'enhanced']:
            self.analyze_compressed_cnn(arch)
        
        # 5-7. Hybrid Models
        self.analyze_hybrid_cnn_rf()
        self.analyze_hybrid_voting()
        self.analyze_hybrid_cascade()
        
        print(f"\n✅ Analyzed {len(self.results)} models")
    
    def generate_report(self):
        """Generate comprehensive report"""
        print("\n" + "="*70)
        print("OVERFITTING ANALYSIS SUMMARY - REMAINING 7 MODELS")
        print("="*70)
        
        # Create summary table
        summary_data = []
        for model_name, results in self.results.items():
            summary_data.append({
                'Model': model_name,
                'Category': results['category'],
                'Train Acc (%)': f"{results['train_accuracy']*100:.2f}",
                'Val Acc (%)': f"{results['val_accuracy']*100:.2f}",
                'Test Acc (%)': f"{results['test_accuracy']*100:.2f}",
                'Train-Val Gap': f"{results['train_val_gap']:+.2f}%",
                'Train-Test Gap': f"{results['train_test_gap']:+.2f}%",
                'Status': results['status'],
                'Severity': results['severity']
            })
        
        df = pd.DataFrame(summary_data)
        df_sorted = df.sort_values('Train-Val Gap', ascending=False)
        
        print("\n", df_sorted.to_string(index=False))
        
        # Save results
        output_dir = Path('results/overfitting_remaining')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        df_sorted.to_csv(output_dir / 'remaining_models_overfitting.csv', index=False)
        
        with open(output_dir / 'remaining_models_details.json', 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        print(f"\n✓ Results saved to {output_dir}")
        
        # Severity breakdown
        severity_counts = df['Severity'].value_counts()
        print("\n" + "="*70)
        print("SEVERITY BREAKDOWN")
        print("="*70)
        for severity, count in severity_counts.items():
            print(f"  {severity}: {count} models")
        
        # Overall assessment
        print("\n" + "="*70)
        print("OVERALL ASSESSMENT - REMAINING MODELS")
        print("="*70)
        
        if 'HIGH' in severity_counts:
            print("⚠️ ALERT: Some models show significant overfitting")
        elif 'MODERATE' in severity_counts:
            print("⚠️ WARNING: Some models show moderate overfitting")
        elif 'LOW' in severity_counts:
            print("✓ GOOD: Only slight overfitting detected")
        else:
            print("✅ EXCELLENT: No significant overfitting detected")
        
        return df_sorted
    
    def visualize_results(self):
        """Create visualizations"""
        print("\n📈 Generating visualizations...")
        
        models = list(self.results.keys())
        train_accs = [self.results[m]['train_accuracy']*100 for m in models]
        val_accs = [self.results[m]['val_accuracy']*100 for m in models]
        test_accs = [self.results[m]['test_accuracy']*100 for m in models]
        train_val_gaps = [self.results[m]['train_val_gap'] for m in models]
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Train vs Val vs Test
        x = np.arange(len(models))
        width = 0.25
        
        axes[0, 0].bar(x - width, train_accs, width, label='Train', alpha=0.8, color='#3498db')
        axes[0, 0].bar(x, val_accs, width, label='Validation', alpha=0.8, color='#2ecc71')
        axes[0, 0].bar(x + width, test_accs, width, label='Test', alpha=0.8, color='#e74c3c')
        axes[0, 0].set_xlabel('Model', fontweight='bold')
        axes[0, 0].set_ylabel('Accuracy (%)', fontweight='bold')
        axes[0, 0].set_title('Train vs Val vs Test Accuracy', fontsize=14, fontweight='bold')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(models, rotation=45, ha='right')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3, axis='y')

        # Plot 2: Performance Gaps
        colors = ['red' if g > 5 else 'orange' if g > 2 else 'green' for g in train_val_gaps]
        axes[0, 1].barh(range(len(models)), train_val_gaps, alpha=0.8, color=colors)
        axes[0, 1].set_yticks(range(len(models)))
        axes[0, 1].set_yticklabels(models)
        axes[0, 1].set_xlabel('Gap (%)', fontweight='bold')
        axes[0, 1].set_title('Train-Val Accuracy Gap', fontsize=14, fontweight='bold')
        axes[0, 1].axvline(x=2, color='orange', linestyle='--', alpha=0.5, label='2% threshold')
        axes[0, 1].axvline(x=5, color='red', linestyle='--', alpha=0.5, label='5% threshold')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3, axis='x')
        axes[0, 1].invert_yaxis()

        # Add value labels
        for i, gap in enumerate(train_val_gaps):
            axes[0, 1].text(gap + 0.1, i, f'{gap:.2f}%', va='center', fontsize=9)

        # Plot 3: F1 Score Comparison
        train_f1s = [self.results[m]['train_f1']*100 for m in models]
        val_f1s = [self.results[m]['val_f1']*100 for m in models]
        test_f1s = [self.results[m]['test_f1']*100 for m in models]
    
        axes[1, 0].plot(range(len(models)), train_f1s, 'o-', label='Train', linewidth=2, markersize=8)
        axes[1, 0].plot(range(len(models)), val_f1s, 's-', label='Validation', linewidth=2, markersize=8)
        axes[1, 0].plot(range(len(models)), test_f1s, '^-', label='Test', linewidth=2, markersize=8)
        axes[1, 0].set_xlabel('Model', fontweight='bold')
        axes[1, 0].set_ylabel('F1-Score (%)', fontweight='bold')
        axes[1, 0].set_title('F1-Score Consistency', fontsize=14, fontweight='bold')
        axes[1, 0].set_xticks(range(len(models)))
        axes[1, 0].set_xticklabels(models, rotation=45, ha='right')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)

        # Plot 4: Overfitting Severity
        severity_map = {'NONE': 0, 'LOW': 1, 'MODERATE': 2, 'HIGH': 3}
        severities = [severity_map[self.results[m]['severity']] for m in models]
        severity_colors = {0: 'green', 1: 'yellow', 2: 'orange', 3: 'red'}
        colors = [severity_colors[s] for s in severities]

        axes[1, 1].barh(range(len(models)), severities, alpha=0.8, color=colors)
        axes[1, 1].set_yticks(range(len(models)))
        axes[1, 1].set_yticklabels(models)
        axes[1, 1].set_xlabel('Overfitting Severity', fontweight='bold')
        axes[1, 1].set_title('Overfitting Severity Classification', fontsize=14, fontweight='bold')
        axes[1, 1].set_xticks([0, 1, 2, 3])
        axes[1, 1].set_xticklabels(['NONE', 'LOW', 'MODERATE', 'HIGH'])
        axes[1, 1].grid(alpha=0.3, axis='x')
        axes[1, 1].invert_yaxis()

        plt.tight_layout()

        output_path = Path('results/overfitting_remaining/remaining_models_visualization.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualization saved to {output_path}")
        plt.show()

# Main execution
if __name__ == "__main__":
    print("\n" + "="*70)
    print("COMPREHENSIVE OVERFITTING ANALYSIS")
    print("Remaining 7 Models (Gradient Boosting, Compressed CNNs, Hybrids)")
    print("="*70)

    analyzer = RemainingModelsOverfittingAnalyzer()

    # Load datasets
    analyzer.load_datasets()

    # Run all analyses
    analyzer.run_all_analyses()

    # Generate report
    df_summary = analyzer.generate_report()

    # Visualize
    analyzer.visualize_results()

print("\n" + "="*70)
print("✅ OVERFITTING ANALYSIS COMPLETE")
print("="*70)
print("\n📁 Results saved to:")
print("  • results/overfitting_remaining/remaining_models_overfitting.csv")
print("  • results/overfitting_remaining/remaining_models_details.json")
print("  • results/overfitting_remaining/remaining_models_visualization.png")