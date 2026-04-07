"""
Overfitting Analysis for Compressed CNNs ONLY
Tests quantized TFLite models on train/val/test sets
Generates overfitting metrics and learning curves
"""

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder
import json
import time

class CompressedCNNOverfittingAnalyzer:
    """Analyze overfitting for compressed CNN models"""
    
    def __init__(self):
        self.results = {}
        self.label_encoder = LabelEncoder()
        
    def load_datasets(self):
        """Load train, validation, and test sets"""
        print("\n" + "="*70)
        print("LOADING DATASETS FOR COMPRESSED CNN ANALYSIS")
        print("="*70)
        
        # Load all three splits (using SelectKBest features)
        train_df = pd.read_csv('src/preprocessing/data/processed/selected_train.csv')
        val_df = pd.read_csv('src/preprocessing/data/processed/selected_val.csv')
        test_df = pd.read_csv('src/preprocessing/data/processed/selected_test.csv')
        
        # Separate features and labels
        feature_cols = [col for col in train_df.columns 
                       if col not in ['attack_type', 'source_file']]
        
        self.X_train = train_df[feature_cols].values.astype('float32')
        self.y_train = train_df['attack_type'].values
        
        self.X_val = val_df[feature_cols].values.astype('float32')
        self.y_val = val_df['attack_type'].values
        
        self.X_test = test_df[feature_cols].values.astype('float32')
        self.y_test = test_df['attack_type'].values
        
        # Fit label encoder
        all_labels = np.concatenate([self.y_train, self.y_val, self.y_test])
        self.label_encoder.fit(all_labels)
        
        print(f"\n✓ Data loaded:")
        print(f"  Train: {self.X_train.shape} samples")
        print(f"  Val:   {self.X_val.shape} samples")
        print(f"  Test:  {self.X_test.shape} samples")
        print(f"\n  Classes: {list(self.label_encoder.classes_)}")
        
    def load_compressed_cnn(self, model_path):
        """Load a TFLite compressed model"""
        try:
            with open(model_path, 'rb') as f:
                model_content = f.read()
            
            interpreter = tf.lite.Interpreter(model_content=model_content)
            interpreter.allocate_tensors()
            
            return interpreter
        except Exception as e:
            print(f"❌ Error loading {model_path}: {e}")
            return None
    
    def predict_with_tflite(self, interpreter, X):
        """Make predictions with TFLite model"""
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        predictions = []
        
        for sample in X:
            # Set input tensor
            interpreter.set_tensor(
                input_details[0]['index'],
                sample.reshape(1, -1).astype(np.float32)
            )
            
            # Run inference
            interpreter.invoke()
            
            # Get output
            output = interpreter.get_tensor(output_details[0]['index'])
            predictions.append(np.argmax(output))
        
        return np.array(predictions)
    
    def analyze_compressed_model(self, model_name, model_path):
        """Analyze single compressed CNN for overfitting"""
        print(f"\n{'='*70}")
        print(f"Analyzing: {model_name}")
        print(f"{'='*70}")
        
        # Load model
        interpreter = self.load_compressed_cnn(model_path)
        if interpreter is None:
            return None
        
        # Predict on all three sets
        print("  🔄 Running inference on train set...")
        y_train_pred = self.predict_with_tflite(interpreter, self.X_train)
        y_train_pred_labels = self.label_encoder.inverse_transform(y_train_pred)
        
        print("  🔄 Running inference on validation set...")
        y_val_pred = self.predict_with_tflite(interpreter, self.X_val)
        y_val_pred_labels = self.label_encoder.inverse_transform(y_val_pred)
        
        print("  🔄 Running inference on test set...")
        y_test_pred = self.predict_with_tflite(interpreter, self.X_test)
        y_test_pred_labels = self.label_encoder.inverse_transform(y_test_pred)
        
        # Calculate metrics
        train_acc = accuracy_score(self.y_train, y_train_pred_labels)
        val_acc = accuracy_score(self.y_val, y_val_pred_labels)
        test_acc = accuracy_score(self.y_test, y_test_pred_labels)
        
        train_precision = precision_score(self.y_train, y_train_pred_labels, 
                                         average='weighted', zero_division=0)
        val_precision = precision_score(self.y_val, y_val_pred_labels, 
                                       average='weighted', zero_division=0)
        test_precision = precision_score(self.y_test, y_test_pred_labels, 
                                        average='weighted', zero_division=0)
        
        train_recall = recall_score(self.y_train, y_train_pred_labels, 
                                   average='weighted', zero_division=0)
        val_recall = recall_score(self.y_val, y_val_pred_labels, 
                                 average='weighted', zero_division=0)
        test_recall = recall_score(self.y_test, y_test_pred_labels, 
                                  average='weighted', zero_division=0)
        
        train_f1 = f1_score(self.y_train, y_train_pred_labels, 
                          average='weighted', zero_division=0)
        val_f1 = f1_score(self.y_val, y_val_pred_labels, 
                        average='weighted', zero_division=0)
        test_f1 = f1_score(self.y_test, y_test_pred_labels, 
                         average='weighted', zero_division=0)
        
        # Calculate gaps (overfitting indicators)
        train_val_gap = (train_acc - val_acc) * 100
        train_test_gap = (train_acc - test_acc) * 100
        val_test_gap = (val_acc - test_acc) * 100
        
        # Diagnose overfitting
        if train_val_gap > 5 or train_test_gap > 5:
            status = "⚠️ OVERFITTING DETECTED"
            severity = "HIGH" if train_val_gap > 10 else "MODERATE"
        elif train_val_gap > 2 or train_test_gap > 2:
            status = "⚠️ SLIGHT OVERFITTING"
            severity = "LOW"
        else:
            status = "✅ NO OVERFITTING"
            severity = "NONE"
        
        results = {
            'model': model_name,
            'train_accuracy': train_acc,
            'val_accuracy': val_acc,
            'test_accuracy': test_acc,
            'train_precision': train_precision,
            'val_precision': val_precision,
            'test_precision': test_precision,
            'train_recall': train_recall,
            'val_recall': val_recall,
            'test_recall': test_recall,
            'train_f1': train_f1,
            'val_f1': val_f1,
            'test_f1': test_f1,
            'train_val_gap': train_val_gap,
            'train_test_gap': train_test_gap,
            'val_test_gap': val_test_gap,
            'status': status,
            'severity': severity
        }
        
        self.results[model_name] = results
        
        # Print summary
        print(f"\n  📊 Performance Metrics:")
        print(f"     Train Accuracy:     {train_acc*100:>6.2f}%")
        print(f"     Val Accuracy:       {val_acc*100:>6.2f}%")
        print(f"     Test Accuracy:      {test_acc*100:>6.2f}%")
        
        print(f"\n  📈 Performance Gaps (Overfitting Indicators):")
        print(f"     Train-Val Gap:      {train_val_gap:>+6.2f}%")
        print(f"     Train-Test Gap:     {train_test_gap:>+6.2f}%")
        print(f"     Val-Test Gap:       {val_test_gap:>+6.2f}%")
        
        print(f"\n  {status} (Severity: {severity})")
        
        return results
    
    def analyze_all_compressed_cnns(self):
        """Analyze all 3 compressed CNN models"""
        print("\n" + "="*70)
        print("COMPRESSED CNN OVERFITTING ANALYSIS")
        print("="*70)
        
        compressed_models = [
            ('CNN Ultra-Light (Compressed)', 
             'models/compressed/cnn_ultra_light_quantized_int8.tflite'),
            ('CNN Standard (Compressed)', 
             'models/compressed/cnn_standard_quantized_int8.tflite'),
            ('CNN Enhanced (Compressed)', 
             'models/compressed/cnn_enhanced_quantized_int8.tflite'),
        ]
        
        for name, path in compressed_models:
            self.analyze_compressed_model(name, path)
    
    def generate_overfitting_report(self):
        """Generate comprehensive overfitting report"""
        print("\n" + "="*70)
        print("COMPRESSED CNN OVERFITTING SUMMARY")
        print("="*70)
        
        if not self.results:
            print("\n⚠️ No results available")
            return None
        
        # Create summary table
        summary_data = []
        for model_name, results in self.results.items():
            summary_data.append({
                'Model': model_name,
                'Train Acc (%)': f"{results['train_accuracy']*100:.2f}",
                'Val Acc (%)': f"{results['val_accuracy']*100:.2f}",
                'Test Acc (%)': f"{results['test_accuracy']*100:.2f}",
                'Train-Val Gap': f"{results['train_val_gap']:+.2f}%",
                'Train-Test Gap': f"{results['train_test_gap']:+.2f}%",
                'Status': results['status'],
                'Severity': results['severity']
            })
        
        df = pd.DataFrame(summary_data)
        print("\n")
        print(df.to_string(index=False))
        
        # Save results
        output_dir = Path('results/compressed_cnn_overfitting')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(output_dir / 'compressed_cnn_overfitting.csv', index=False)
        
        with open(output_dir / 'compressed_cnn_overfitting_detailed.json', 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n✓ Results saved to {output_dir}")
        
        # Overall assessment
        severities = [r['severity'] for r in self.results.values()]
        print("\n" + "="*70)
        print("OVERALL ASSESSMENT")
        print("="*70)
        
        if 'HIGH' in severities:
            print("⚠️ ALERT: Significant overfitting detected in compressed models")
        elif 'MODERATE' in severities:
            print("⚠️ WARNING: Moderate overfitting detected")
        elif 'LOW' in severities:
            print("✓ GOOD: Only slight overfitting detected")
        else:
            print("✅ EXCELLENT: No overfitting detected - models generalize well")
        
        return df
    
    def plot_overfitting_curves(self):
        """Generate overfitting visualization curves"""
        if not self.results:
            print("\n⚠️ No results to plot")
            return
        
        print("\n📈 Generating overfitting curves...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        models = list(self.results.keys())
        
        # Extract metrics
        train_accs = [self.results[m]['train_accuracy']*100 for m in models]
        val_accs = [self.results[m]['val_accuracy']*100 for m in models]
        test_accs = [self.results[m]['test_accuracy']*100 for m in models]
        
        train_f1s = [self.results[m]['train_f1']*100 for m in models]
        val_f1s = [self.results[m]['val_f1']*100 for m in models]
        test_f1s = [self.results[m]['test_f1']*100 for m in models]
        
        gaps = [self.results[m]['train_val_gap'] for m in models]
        
        # Plot 1: Accuracy across splits
        x = np.arange(len(models))
        width = 0.25
        
        axes[0, 0].bar(x - width, train_accs, width, label='Train', 
                      alpha=0.8, color='#3498db')
        axes[0, 0].bar(x, val_accs, width, label='Validation', 
                      alpha=0.8, color='#2ecc71')
        axes[0, 0].bar(x + width, test_accs, width, label='Test', 
                      alpha=0.8, color='#e74c3c')
        
        axes[0, 0].set_xlabel('Model', fontweight='bold', fontsize=12)
        axes[0, 0].set_ylabel('Accuracy (%)', fontweight='bold', fontsize=12)
        axes[0, 0].set_title('Accuracy: Train vs Val vs Test', 
                            fontsize=14, fontweight='bold')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels([m.replace('CNN ', '').replace(' (Compressed)', '') 
                                    for m in models], rotation=0)
        axes[0, 0].legend(fontsize=11)
        axes[0, 0].grid(alpha=0.3, axis='y')
        axes[0, 0].set_ylim([min(min(train_accs), min(val_accs), min(test_accs)) - 1, 100.5])
        
        # Plot 2: Overfitting gaps
        colors = ['red' if g > 5 else 'orange' if g > 2 else 'green' for g in gaps]
        axes[0, 1].barh(range(len(models)), gaps, alpha=0.8, color=colors)
        axes[0, 1].set_yticks(range(len(models)))
        axes[0, 1].set_yticklabels([m.replace('CNN ', '').replace(' (Compressed)', '') 
                                    for m in models])
        axes[0, 1].set_xlabel('Gap (%)', fontweight='bold', fontsize=12)
        axes[0, 1].set_title('Train-Val Gap (Overfitting Indicator)', 
                            fontsize=14, fontweight='bold')
        axes[0, 1].axvline(x=2, color='orange', linestyle='--', alpha=0.5, 
                          label='2% threshold')
        axes[0, 1].axvline(x=5, color='red', linestyle='--', alpha=0.5, 
                          label='5% threshold')
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(alpha=0.3, axis='x')
        axes[0, 1].invert_yaxis()
        
        # Add value labels
        for i, gap in enumerate(gaps):
            axes[0, 1].text(gap + 0.1, i, f'{gap:.2f}%', va='center', fontsize=10)
        
        # Plot 3: F1-Score consistency
        x_pos = range(len(models))
        axes[1, 0].plot(x_pos, train_f1s, 'o-', label='Train', 
                       linewidth=2, markersize=10, color='#3498db')
        axes[1, 0].plot(x_pos, val_f1s, 's-', label='Validation', 
                       linewidth=2, markersize=10, color='#2ecc71')
        axes[1, 0].plot(x_pos, test_f1s, '^-', label='Test', 
                       linewidth=2, markersize=10, color='#e74c3c')
        
        axes[1, 0].set_xlabel('Model', fontweight='bold', fontsize=12)
        axes[1, 0].set_ylabel('F1-Score (%)', fontweight='bold', fontsize=12)
        axes[1, 0].set_title('F1-Score Consistency Across Splits', 
                            fontsize=14, fontweight='bold')
        axes[1, 0].set_xticks(x_pos)
        axes[1, 0].set_xticklabels([m.replace('CNN ', '').replace(' (Compressed)', '') 
                                    for m in models], rotation=0)
        axes[1, 0].legend(fontsize=11)
        axes[1, 0].grid(alpha=0.3)
        
        # Plot 4: Metric breakdown per model
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        model_idx = 1  # Use Standard model for detailed view
        
        if len(models) > model_idx:
            model_name = models[model_idx]
            train_metrics = [
                self.results[model_name]['train_accuracy']*100,
                self.results[model_name]['train_precision']*100,
                self.results[model_name]['train_recall']*100,
                self.results[model_name]['train_f1']*100
            ]
            val_metrics = [
                self.results[model_name]['val_accuracy']*100,
                self.results[model_name]['val_precision']*100,
                self.results[model_name]['val_recall']*100,
                self.results[model_name]['val_f1']*100
            ]
            test_metrics = [
                self.results[model_name]['test_accuracy']*100,
                self.results[model_name]['test_precision']*100,
                self.results[model_name]['test_recall']*100,
                self.results[model_name]['test_f1']*100
            ]
            
            x_metrics = np.arange(len(metric_names))
            width = 0.25
            
            axes[1, 1].bar(x_metrics - width, train_metrics, width, 
                          label='Train', alpha=0.8, color='#3498db')
            axes[1, 1].bar(x_metrics, val_metrics, width, 
                          label='Validation', alpha=0.8, color='#2ecc71')
            axes[1, 1].bar(x_metrics + width, test_metrics, width, 
                          label='Test', alpha=0.8, color='#e74c3c')
            
            axes[1, 1].set_xlabel('Metric', fontweight='bold', fontsize=12)
            axes[1, 1].set_ylabel('Score (%)', fontweight='bold', fontsize=12)
            axes[1, 1].set_title(f'Detailed Metrics: {model_name.replace("CNN ", "").replace(" (Compressed)", "")}',
                                fontsize=14, fontweight='bold')
            axes[1, 1].set_xticks(x_metrics)
            axes[1, 1].set_xticklabels(metric_names, rotation=0)
            axes[1, 1].legend(fontsize=11)
            axes[1, 1].grid(alpha=0.3, axis='y')
            axes[1, 1].set_ylim([95, 100.5])
        
        plt.tight_layout()
        
        # Save
        output_path = Path('results/compressed_cnn_overfitting/overfitting_curves.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Overfitting curves saved to {output_path}")
        
        plt.show()

# Main execution
if __name__ == "__main__":
    print("\n" + "="*70)
    print("COMPRESSED CNN OVERFITTING ANALYSIS")
    print("Analyzing only the 3 compressed/quantized CNN models")
    print("="*70)
    
    analyzer = CompressedCNNOverfittingAnalyzer()
    
    # Load datasets
    analyzer.load_datasets()
    
    # Analyze all compressed CNNs
    analyzer.analyze_all_compressed_cnns()
    
    # Generate report
    df_summary = analyzer.generate_overfitting_report()
    
    # Plot curves
    analyzer.plot_overfitting_curves()
    
    print("\n" + "="*70)
    print("✅ COMPRESSED CNN OVERFITTING ANALYSIS COMPLETE")
    print("="*70)
    
    print("\n📁 Results saved to:")
    print("  • results/compressed_cnn_overfitting/compressed_cnn_overfitting.csv")
    print("  • results/compressed_cnn_overfitting/compressed_cnn_overfitting_detailed.json")
    print("  • results/compressed_cnn_overfitting/overfitting_curves.png")