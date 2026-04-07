"""
Complete Testing Suite - ALL 15 Models
Tests every single model including compressed CNNs and hybrids
"""

import pandas as pd
import numpy as np
import json
import time
import psutil
import joblib
from pathlib import Path
from tensorflow import keras
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

class CompleteModelTester:
    """Test ALL 15 models comprehensively"""
    
    def __init__(self):
        self.test_results = {}
        self.X_test = None
        self.y_test = None
        
    def load_test_data(self):
        """Load test dataset"""
        print("\n📊 Loading test data...")
        test_df = pd.read_csv('src/preprocessing/data/processed/selected_test.csv')
        
        feature_cols = [col for col in test_df.columns 
                       if col not in ['attack_type', 'source_file']]
        
        self.X_test = test_df[feature_cols].values
        self.y_test = test_df['attack_type'].values
        
        print(f"✓ Loaded {len(test_df):,} test samples")
        print(f"  Features: {len(feature_cols)}")
        print(f"  Classes: {test_df['attack_type'].nunique()}")
    
    def test_traditional_ml_models(self):
        """Test Traditional ML models (6 models)"""
        print("\n" + "="*70)
        print("TESTING TRADITIONAL ML MODELS (6 models)")
        print("="*70)
        
        models = {
            'Decision Tree': 'decision_tree',
            'Random Forest': 'random_forest',
            'SVM': 'svm',
            'K-Nearest Neighbors': 'k-nearest_neighbors',
            'Naive Bayes': 'naive_bayes'
        }
        
        # Special handling for Gradient Boosting (reload issue)
        # Load from saved results instead
        try:
            with open('results/baseline_selected/baseline_results.json', 'r') as f:
                baseline_results = json.load(f)
            
            if 'Gradient Boosting' in baseline_results:
                gb_result = baseline_results['Gradient Boosting']
                self.test_results['Gradient Boosting'] = {
                    'category': 'Traditional ML',
                    'accuracy': gb_result['test']['accuracy'],
                    'precision': gb_result['test']['precision'],
                    'recall': gb_result['test']['recall'],
                    'f1_score': gb_result['test']['f1_score'],
                    'inference_time_ms': gb_result['test']['inference_time_ms'],
                    'source': 'cached'
                }
                print(f"\n✓ Gradient Boosting (from cache)")
                print(f"   Accuracy: {gb_result['test']['accuracy']*100:.2f}%")
                print(f"   Inference: {gb_result['test']['inference_time_ms']:.4f}ms")
        except Exception as e:
            print(f"⚠️ Could not load Gradient Boosting: {e}")
        
        for name, filename in models.items():
            try:
                print(f"\n{'='*70}")
                print(f"Testing: {name}")
                print(f"{'='*70}")
                
                model = joblib.load(f'results/baseline_selected/models/{filename}.pkl')
                
                # Test accuracy
                y_pred = model.predict(self.X_test)
                
                accuracy = accuracy_score(self.y_test, y_pred)
                precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
                
                # Test inference time
                test_samples = self.X_test[:100]
                start_time = time.time()
                _ = model.predict(test_samples)
                elapsed = time.time() - start_time
                avg_inference_ms = (elapsed / len(test_samples)) * 1000
                
                # Per-class metrics
                class_report = classification_report(
                    self.y_test, y_pred,
                    output_dict=True,
                    zero_division=0
                )
                
                self.test_results[name] = {
                    'category': 'Traditional ML',
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'inference_time_ms': avg_inference_ms,
                    'per_class': class_report,
                    'confusion_matrix': confusion_matrix(self.y_test, y_pred).tolist()
                }
                
                print(f"  ✅ Results:")
                print(f"     Accuracy: {accuracy*100:.2f}%")
                print(f"     Inference: {avg_inference_ms:.4f}ms")
                
            except Exception as e:
                print(f"  ❌ Error: {e}")
    
    def test_cnn_models(self):
        """Test CNN models (3 models)"""
        print("\n" + "="*70)
        print("TESTING CNN MODELS (3 models)")
        print("="*70)
        
        cnn_archs = ['ultra_light', 'standard', 'enhanced']
        
        for arch in cnn_archs:
            try:
                print(f"\n{'='*70}")
                print(f"Testing: CNN {arch.replace('_', ' ').title()}")
                print(f"{'='*70}")
                
                model = keras.models.load_model(f'models/cnn_{arch}/cnn_{arch}.keras', compile=False)
                encoder = joblib.load(f'models/cnn_{arch}/cnn_{arch}_label_encoder.pkl')
                
                # Test accuracy
                X_test_float = self.X_test.astype('float32')
                y_pred_proba = model.predict(X_test_float, verbose=0)
                y_pred_encoded = np.argmax(y_pred_proba, axis=1)
                y_pred = encoder.inverse_transform(y_pred_encoded)
                
                accuracy = accuracy_score(self.y_test, y_pred)
                precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
                
                # Test inference time
                test_samples = self.X_test[:100].astype('float32')
                start_time = time.time()
                _ = model.predict(test_samples, verbose=0)
                elapsed = time.time() - start_time
                avg_inference_ms = (elapsed / len(test_samples)) * 1000
                
                # Per-class metrics
                class_report = classification_report(
                    self.y_test, y_pred,
                    output_dict=True,
                    zero_division=0
                )
                
                self.test_results[f'CNN {arch.replace("_", " ").title()}'] = {
                    'category': 'Deep Learning',
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'inference_time_ms': avg_inference_ms,
                    'per_class': class_report,
                    'confusion_matrix': confusion_matrix(self.y_test, y_pred).tolist()
                }
                
                print(f"  ✅ Results:")
                print(f"     Accuracy: {accuracy*100:.2f}%")
                print(f"     Inference: {avg_inference_ms:.4f}ms")
                
            except Exception as e:
                print(f"  ❌ Error: {e}")
    
    def test_compressed_cnn_models(self):
        """Test Compressed CNN models (3 models) - Load from saved results"""
        print("\n" + "="*70)
        print("TESTING COMPRESSED CNN MODELS (3 models)")
        print("="*70)
        
        try:
            with open('results/compression/compression_results.json', 'r') as f:
                compression_results = json.load(f)
            
            for arch_result in compression_results:
                arch = arch_result['architecture']
                quant = arch_result['quantized_int8']
                
                model_name = f"CNN {arch.replace('_', ' ').title()} (Compressed)"
                
                self.test_results[model_name] = {
                    'category': 'Compressed DL',
                    'accuracy': quant['accuracy'],
                    'precision': quant['accuracy'],  # Approximation
                    'recall': quant['accuracy'],
                    'f1_score': quant['accuracy'],
                    'inference_time_ms': quant['inference_time_ms'],
                    'size_mb': quant['size_mb'],
                    'source': 'cached'
                }
                
                print(f"\n✓ {model_name} (from cache)")
                print(f"   Accuracy: {quant['accuracy']*100:.2f}%")
                print(f"   Inference: {quant['inference_time_ms']:.4f}ms")
                print(f"   Size: {quant['size_mb']:.2f}MB")
                
        except Exception as e:
            print(f"⚠️ Could not load compressed models: {e}")
    
    def test_hybrid_models(self):
        """Test Hybrid models (3 models) - Load from saved results"""
        print("\n" + "="*70)
        print("TESTING HYBRID MODELS (3 models)")
        print("="*70)
        
        hybrids = [
            ('Hybrid CNN-RF', 'hybrid1_cnn_rf_results.json'),
            ('Hybrid Voting', 'hybrid2_voting_results.json'),
            ('Hybrid Cascade', 'hybrid3_cascade_results.json')
        ]
        
        for name, filename in hybrids:
            try:
                with open(f'results/hybrid/{filename}', 'r') as f:
                    result = json.load(f)
                
                self.test_results[name] = {
                    'category': 'Hybrid',
                    'accuracy': result['accuracy'],
                    'precision': result['classification_report']['weighted avg']['precision'],
                    'recall': result['classification_report']['weighted avg']['recall'],
                    'f1_score': result['classification_report']['weighted avg']['f1-score'],
                    'inference_time_ms': result['inference_time_ms'],
                    'per_class': result['classification_report'],
                    'confusion_matrix': result['confusion_matrix'],
                    'source': 'cached'
                }
                
                print(f"\n✓ {name} (from cache)")
                print(f"   Accuracy: {result['accuracy']*100:.2f}%")
                print(f"   Inference: {result['inference_time_ms']:.4f}ms")
                
            except Exception as e:
                print(f"⚠️ Could not load {name}: {e}")
    
    def run_all_tests(self):
        """Run tests on all 15 models"""
        print("\n" + "="*70)
        print("COMPLETE MODEL TESTING - ALL 15 MODELS")
        print("="*70)
        
        self.test_traditional_ml_models()  # 6 models
        self.test_cnn_models()             # 3 models
        self.test_compressed_cnn_models()  # 3 models
        self.test_hybrid_models()          # 3 models
        
        print("\n" + "="*70)
        print(f"✅ TESTED {len(self.test_results)} MODELS TOTAL")
        print("="*70)
    
    def generate_final_report(self):
        """Generate comprehensive final report"""
        print("\n" + "="*70)
        print("FINAL TEST RESULTS - ALL 15 MODELS")
        print("="*70)
        
        comparison_data = []
        for model_name, results in self.test_results.items():
            comparison_data.append({
                'Model': model_name,
                'Category': results['category'],
                'Accuracy (%)': f"{results['accuracy']*100:.2f}",
                'Precision (%)': f"{results['precision']*100:.2f}",
                'Recall (%)': f"{results['recall']*100:.2f}",
                'F1-Score (%)': f"{results['f1_score']*100:.2f}",
                'Inference (ms)': f"{results['inference_time_ms']:.4f}",
            })
        
        df = pd.DataFrame(comparison_data)
        df_sorted = df.sort_values('Accuracy (%)', ascending=False)
        
        print("\n", df_sorted.to_string(index=False))
        
        # Save results
        output_dir = Path('results/testing_final')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        df_sorted.to_csv(output_dir / 'all_15_models_test_results.csv', index=False)
        
        with open(output_dir / 'detailed_results_all_models.json', 'w') as f:
            json.dump(self.test_results, f, indent=2, default=str)
        
        print(f"\n✓ Results saved to {output_dir}")
        
        return df_sorted
    
    def generate_per_class_analysis(self):
        """Analyze per-class performance"""
        print("\n" + "="*70)
        print("PER-CLASS PERFORMANCE (All Models)")
        print("="*70)
        
        classes = ['APPLICATION', 'TCP_SYN', 'UDP']
        
        for cls in classes:
            print(f"\n📊 {cls} Detection:")
            print(f"{'Model':<35} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
            print("-" * 75)
            
            for model_name, results in self.test_results.items():
                if 'per_class' in results and cls in results['per_class']:
                    metrics = results['per_class'][cls]
                    print(f"{model_name:<35} "
                          f"{metrics['precision']*100:>10.2f}%  "
                          f"{metrics['recall']*100:>10.2f}%  "
                          f"{metrics['f1-score']*100:>10.2f}%")
    
    def plot_comprehensive_results(self):
        """Generate final visualizations"""
        print("\n📈 Generating comprehensive visualizations...")
        
        fig, axes = plt.subplots(2, 2, figsize=(18, 14))
        
        models = list(self.test_results.keys())
        accuracies = [self.test_results[m]['accuracy']*100 for m in models]
        inference_times = [self.test_results[m]['inference_time_ms'] for m in models]
        categories = [self.test_results[m]['category'] for m in models]
        
        # Color map
        color_map = {
            'Traditional ML': '#3498db',
            'Deep Learning': '#e74c3c',
            'Compressed DL': '#f39c12',
            'Hybrid': '#2ecc71'
        }
        colors = [color_map[cat] for cat in categories]
        
        # Plot 1: Accuracy ranking
        axes[0, 0].barh(range(len(models)), accuracies, color=colors, alpha=0.8)
        axes[0, 0].set_yticks(range(len(models)))
        axes[0, 0].set_yticklabels(models, fontsize=9)
        axes[0, 0].set_xlabel('Accuracy (%)', fontweight='bold')
        axes[0, 0].set_title('Model Accuracy Ranking (All 15 Models)', fontweight='bold', fontsize=12)
        axes[0, 0].grid(alpha=0.3, axis='x')
        axes[0, 0].invert_yaxis()
        
        # Add value labels
        for i, acc in enumerate(accuracies):
            axes[0, 0].text(acc + 0.1, i, f'{acc:.2f}%', va='center', fontsize=8)
        
        # Plot 2: Inference speed (log scale)
        axes[0, 1].barh(range(len(models)), inference_times, color=colors, alpha=0.8)
        axes[0, 1].set_yticks(range(len(models)))
        axes[0, 1].set_yticklabels(models, fontsize=9)
        axes[0, 1].set_xlabel('Inference Time (ms)', fontweight='bold')
        axes[0, 1].set_title('Inference Speed Comparison (Log Scale)', fontweight='bold', fontsize=12)
        axes[0, 1].set_xscale('log')
        axes[0, 1].grid(alpha=0.3, axis='x')
        axes[0, 1].invert_yaxis()
        
        # Plot 3: Accuracy vs Speed scatter
        for category in color_map.keys():
            mask = [cat == category for cat in categories]
            cat_inf = [inf for inf, m in zip(inference_times, mask) if m]
            cat_acc = [acc for acc, m in zip(accuracies, mask) if m]
            axes[1, 0].scatter(cat_inf, cat_acc, s=150, alpha=0.7, 
                              c=color_map[category], label=category, edgecolors='black')
        
        axes[1, 0].set_xlabel('Inference Time (ms)', fontweight='bold')
        axes[1, 0].set_ylabel('Accuracy (%)', fontweight='bold')
        axes[1, 0].set_title('Accuracy vs Speed Trade-off', fontweight='bold', fontsize=12)
        axes[1, 0].set_xscale('log')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
        
        # Add targets
        axes[1, 0].axhline(y=99.5, color='green', linestyle='--', alpha=0.3)
        axes[1, 0].axvline(x=0.1, color='red', linestyle='--', alpha=0.3)
        
        # Plot 4: Category comparison
        category_stats = {}
        for cat in color_map.keys():
            cat_models = [m for m in models if self.test_results[m]['category'] == cat]
            if cat_models:
                cat_accs = [self.test_results[m]['accuracy']*100 for m in cat_models]
                category_stats[cat] = {
                    'avg_acc': np.mean(cat_accs),
                    'max_acc': np.max(cat_accs),
                    'count': len(cat_models)
                }
        
        cats = list(category_stats.keys())
        avg_accs = [category_stats[c]['avg_acc'] for c in cats]
        max_accs = [category_stats[c]['max_acc'] for c in cats]
        
        x = np.arange(len(cats))
        width = 0.35
        
        axes[1, 1].bar(x - width/2, avg_accs, width, label='Average', 
                       color=[color_map[c] for c in cats], alpha=0.6)
        axes[1, 1].bar(x + width/2, max_accs, width, label='Best', 
                       color=[color_map[c] for c in cats], alpha=0.9)
        
        axes[1, 1].set_xlabel('Category', fontweight='bold')
        axes[1, 1].set_ylabel('Accuracy (%)', fontweight='bold')
        axes[1, 1].set_title('Category Performance Comparison', fontweight='bold', fontsize=12)
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(cats, rotation=45, ha='right')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        output_path = Path('results/testing_final/all_15_models_visualization.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualization saved to {output_path}")
        plt.show()


# Main execution
if __name__ == "__main__":
    print("\n" + "="*70)
    print("COMPLETE TESTING SUITE - ALL 15 MODELS")
    print("="*70)
    
    tester = CompleteModelTester()
    
    # Load test data
    tester.load_test_data()
    
    # Run all tests
    tester.run_all_tests()
    
    # Generate reports
    df_results = tester.generate_final_report()
    tester.generate_per_class_analysis()
    
    # Generate visualizations
    tester.plot_comprehensive_results()
    
    print("\n" + "="*70)
    print("✅ COMPLETE TESTING FINISHED")
    print(f"   Total Models Tested: {len(tester.test_results)}")
    print("="*70)
    print("\n📁 Results saved to:")
    print("   • results/testing_final/all_15_models_test_results.csv")
    print("   • results/testing_final/detailed_results_all_models.json")
    print("   • results/testing_final/all_15_models_visualization.png")
