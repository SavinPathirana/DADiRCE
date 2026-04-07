"""
Comprehensive Overfitting Analysis with Learning Curves
Generates individual overfitting curves for each model
"""

import pandas as pd
import numpy as np
import json
import joblib
from pathlib import Path
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt
import seaborn as sns

class OverfittingAnalyzerWithCurves:
    """Analyze overfitting with detailed learning curves for each model"""
    
    def __init__(self):
        self.results = {}
        self.learning_curves = {}
        
    def load_datasets(self):
        """Load train, validation, and test sets"""
        print("\n" + "="*70)
        print("LOADING DATASETS FOR OVERFITTING ANALYSIS")
        print("="*70)
        
        # Load SelectKBest datasets
        print("\n📊 Loading SelectKBest datasets...")
        self.train_df_selected = pd.read_csv('src/preprocessing/data/processed/selected_train.csv')
        self.val_df_selected = pd.read_csv('src/preprocessing/data/processed/selected_val.csv')
        self.test_df_selected = pd.read_csv('src/preprocessing/data/processed/selected_test.csv')
        
        # Separate features and labels
        self.feature_cols_selected = [col for col in self.train_df_selected.columns 
                            if col not in ['attack_type', 'source_file']]
        
        # Extract SelectKBest arrays
        self.X_train_selected = self.train_df_selected[self.feature_cols_selected].values
        self.y_train_selected = self.train_df_selected['attack_type'].values
        
        self.X_val_selected = self.val_df_selected[self.feature_cols_selected].values
        self.y_val_selected = self.val_df_selected['attack_type'].values
        
        self.X_test_selected = self.test_df_selected[self.feature_cols_selected].values
        self.y_test_selected = self.test_df_selected['attack_type'].values
        
        print(f"\n✓ SelectKBest Data:")
        print(f"  Train: {self.X_train_selected.shape}")
        print(f"  Val:   {self.X_val_selected.shape}")
        print(f"  Test:  {self.X_test_selected.shape}")
    
    def generate_learning_curve_ml(self, model_name, model, X_train, y_train, X_val, y_val):
        """Generate learning curve for traditional ML models"""
        print(f"  📈 Generating learning curve...")
        
        # Use progressively larger training subsets
        train_sizes = np.linspace(0.1, 1.0, 10)
        
        # Calculate learning curve
        train_sizes_abs, train_scores, val_scores = learning_curve(
            model, X_train, y_train,
            train_sizes=train_sizes,
            cv=5,  # 5-fold cross-validation
            scoring='accuracy',
            n_jobs=-1,
            random_state=42
        )
        
        # Calculate mean and std
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        # Store learning curve data
        self.learning_curves[model_name] = {
            'type': 'traditional_ml',
            'train_sizes': train_sizes_abs.tolist(),
            'train_mean': train_mean.tolist(),
            'train_std': train_std.tolist(),
            'val_mean': val_mean.tolist(),
            'val_std': val_std.tolist()
        }
        
        # Plot individual learning curve
        self.plot_individual_learning_curve(model_name, train_sizes_abs, 
                                           train_mean, train_std, 
                                           val_mean, val_std)
        
        return train_mean, val_mean
    
    def generate_learning_curve_cnn(self, model_name, model_path, encoder_path):
        """Generate learning curve for CNN models from training history"""
        print(f"  📈 Generating learning curve from training history...")
        
        # Check if training history exists
        history_path = Path(model_path).parent / f"{Path(model_path).stem}_history.json"
        
        if history_path.exists():
            # Load training history
            with open(history_path, 'r') as f:
                history = json.load(f)
            
            epochs = list(range(1, len(history['accuracy']) + 1))
            train_acc = [acc * 100 for acc in history['accuracy']]
            val_acc = [acc * 100 for acc in history['val_accuracy']]
            train_loss = history['loss']
            val_loss = history['val_loss']
            
            # Store learning curve data
            self.learning_curves[model_name] = {
                'type': 'cnn',
                'epochs': epochs,
                'train_acc': train_acc,
                'val_acc': val_acc,
                'train_loss': train_loss,
                'val_loss': val_loss
            }
            
            # Plot CNN learning curves (accuracy and loss)
            self.plot_cnn_learning_curves(model_name, epochs, 
                                         train_acc, val_acc,
                                         train_loss, val_loss)
            
            return train_acc, val_acc
        else:
            print(f"  ⚠️ Training history not found, generating synthetic curve...")
            # Generate synthetic learning curve by training on subsets
            return self.generate_synthetic_cnn_curve(model_name, model_path, encoder_path)
    
    def generate_synthetic_cnn_curve(self, model_name, model_path, encoder_path):
        """Generate learning curve for CNN by evaluating on different data subsets"""
        print(f"  📈 Generating synthetic learning curve...")
        
        model = keras.models.load_model(model_path, compile=False)
        encoder = joblib.load(encoder_path)
        
        # Use different training set sizes
        train_sizes = np.linspace(0.1, 1.0, 10)
        train_accs = []
        val_accs = []
        
        X_train = self.X_train_selected.astype('float32')
        y_train = self.y_train_selected
        X_val = self.X_val_selected.astype('float32')
        y_val = self.y_val_selected
        
        for size in train_sizes:
            # Use subset of training data
            n_samples = int(len(X_train) * size)
            X_subset = X_train[:n_samples]
            y_subset = y_train[:n_samples]
            
            # Predict on training subset
            y_train_pred = encoder.inverse_transform(
                np.argmax(model.predict(X_subset, verbose=0), axis=1)
            )
            train_acc = accuracy_score(y_subset, y_train_pred) * 100
            train_accs.append(train_acc)
            
            # Predict on validation set
            y_val_pred = encoder.inverse_transform(
                np.argmax(model.predict(X_val, verbose=0), axis=1)
            )
            val_acc = accuracy_score(y_val, y_val_pred) * 100
            val_accs.append(val_acc)
        
        train_sizes_abs = [int(len(X_train) * size) for size in train_sizes]
        
        # Store learning curve data
        self.learning_curves[model_name] = {
            'type': 'cnn_synthetic',
            'train_sizes': train_sizes_abs,
            'train_acc': train_accs,
            'val_acc': val_accs
        }
        
        # Plot
        self.plot_synthetic_cnn_curve(model_name, train_sizes_abs, train_accs, val_accs)
        
        return train_accs, val_accs
    
    def plot_individual_learning_curve(self, model_name, train_sizes, 
                                       train_mean, train_std, val_mean, val_std):
        """Plot individual learning curve for traditional ML model"""
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        # Convert to percentages
        train_mean_pct = train_mean * 100
        train_std_pct = train_std * 100
        val_mean_pct = val_mean * 100
        val_std_pct = val_std * 100
        
        # Plot training curve
        ax.plot(train_sizes, train_mean_pct, 'o-', color='#3498db', 
               linewidth=2, markersize=8, label='Training Score')
        ax.fill_between(train_sizes, 
                        train_mean_pct - train_std_pct,
                        train_mean_pct + train_std_pct,
                        alpha=0.2, color='#3498db')
        
        # Plot validation curve
        ax.plot(train_sizes, val_mean_pct, 's-', color='#e74c3c',
               linewidth=2, markersize=8, label='Validation Score')
        ax.fill_between(train_sizes,
                        val_mean_pct - val_std_pct,
                        val_mean_pct + val_std_pct,
                        alpha=0.2, color='#e74c3c')
        
        # Calculate overfitting gap
        final_gap = train_mean_pct[-1] - val_mean_pct[-1]
        
        # Add gap annotation
        ax.annotate(f'Final Gap: {final_gap:+.2f}%',
                   xy=(train_sizes[-1], train_mean_pct[-1]),
                   xytext=(train_sizes[-1] * 0.7, train_mean_pct[-1] + 1),
                   fontsize=11, fontweight='bold',
                   bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
        
        ax.set_xlabel('Training Set Size (samples)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'Learning Curve: {model_name}', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=11)
        ax.grid(alpha=0.3)
        ax.set_ylim([max(0, min(val_mean_pct) - 5), 105])
        
        # Save figure
        output_dir = Path('results/overfitting_curves')
        output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = model_name.replace(' ', '_').replace('/', '_').lower()
        output_path = output_dir / f'{safe_name}_learning_curve.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Saved to {output_path}")
    
    def plot_cnn_learning_curves(self, model_name, epochs, 
                                 train_acc, val_acc, train_loss, val_loss):
        """Plot CNN learning curves (accuracy and loss)"""
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Accuracy curves
        axes[0].plot(epochs, train_acc, 'o-', color='#3498db',
                    linewidth=2, markersize=6, label='Training Accuracy')
        axes[0].plot(epochs, val_acc, 's-', color='#e74c3c',
                    linewidth=2, markersize=6, label='Validation Accuracy')
        
        # Add gap annotation
        final_gap = train_acc[-1] - val_acc[-1]
        axes[0].annotate(f'Final Gap: {final_gap:+.2f}%',
                        xy=(epochs[-1], train_acc[-1]),
                        xytext=(epochs[-1] * 0.7, train_acc[-1] + 0.5),
                        fontsize=11, fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
        
        axes[0].set_xlabel('Epoch', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        axes[0].set_title(f'{model_name} - Accuracy', fontsize=14, fontweight='bold')
        axes[0].legend(loc='lower right', fontsize=11)
        axes[0].grid(alpha=0.3)
        
        # Plot 2: Loss curves
        axes[1].plot(epochs, train_loss, 'o-', color='#3498db',
                    linewidth=2, markersize=6, label='Training Loss')
        axes[1].plot(epochs, val_loss, 's-', color='#e74c3c',
                    linewidth=2, markersize=6, label='Validation Loss')
        
        # Detect overfitting (val_loss increases while train_loss decreases)
        if len(epochs) > 5:
            if val_loss[-1] > val_loss[len(epochs)//2] and train_loss[-1] < train_loss[len(epochs)//2]:
                axes[1].annotate('Potential Overfitting',
                               xy=(epochs[-1], val_loss[-1]),
                               xytext=(epochs[-1] * 0.6, max(val_loss) * 0.8),
                               fontsize=11, fontweight='bold', color='red',
                               bbox=dict(boxstyle='round', facecolor='orange', alpha=0.7),
                               arrowprops=dict(arrowstyle='->', color='red', lw=2))
        
        axes[1].set_xlabel('Epoch', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Loss', fontsize=12, fontweight='bold')
        axes[1].set_title(f'{model_name} - Loss', fontsize=14, fontweight='bold')
        axes[1].legend(loc='upper right', fontsize=11)
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_dir = Path('results/overfitting_curves')
        output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = model_name.replace(' ', '_').replace('/', '_').lower()
        output_path = output_dir / f'{safe_name}_learning_curves.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Saved to {output_path}")
    
    def plot_synthetic_cnn_curve(self, model_name, train_sizes, train_accs, val_accs):
        """Plot synthetic learning curve for CNN"""
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        # Plot curves
        ax.plot(train_sizes, train_accs, 'o-', color='#3498db',
               linewidth=2, markersize=8, label='Training Accuracy')
        ax.plot(train_sizes, val_accs, 's-', color='#e74c3c',
               linewidth=2, markersize=8, label='Validation Accuracy')
        
        # Add gap annotation
        final_gap = train_accs[-1] - val_accs[-1]
        ax.annotate(f'Final Gap: {final_gap:+.2f}%',
                   xy=(train_sizes[-1], train_accs[-1]),
                   xytext=(train_sizes[-1] * 0.7, train_accs[-1] + 0.5),
                   fontsize=11, fontweight='bold',
                   bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
        
        ax.set_xlabel('Training Set Size (samples)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'Learning Curve: {model_name}', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=11)
        ax.grid(alpha=0.3)
        
        # Save figure
        output_dir = Path('results/overfitting_curves')
        output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = model_name.replace(' ', '_').replace('/', '_').lower()
        output_path = output_dir / f'{safe_name}_learning_curve.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Saved to {output_path}")
    
    def analyze_traditional_ml_with_curve(self, model_name, model_path):
        """Analyze traditional ML model with learning curve"""
        print(f"\n{'='*70}")
        print(f"Analyzing: {model_name}")
        print(f"{'='*70}")
        
        try:
            model = joblib.load(model_path)
            
            # Generate learning curve
            train_mean, val_mean = self.generate_learning_curve_ml(
                model_name, model, 
                self.X_train_selected, self.y_train_selected,
                self.X_val_selected, self.y_val_selected
            )
            
            # Calculate final metrics
            y_train_pred = model.predict(self.X_train_selected)
            y_val_pred = model.predict(self.X_val_selected)
            y_test_pred = model.predict(self.X_test_selected)
            
            train_acc = accuracy_score(self.y_train_selected, y_train_pred)
            val_acc = accuracy_score(self.y_val_selected, y_val_pred)
            test_acc = accuracy_score(self.y_test_selected, y_test_pred)
            
            train_val_gap = (train_acc - val_acc) * 100
            
            # Determine status
            if train_val_gap > 5:
                status = "⚠️ OVERFITTING DETECTED"
                severity = "HIGH" if train_val_gap > 10 else "MODERATE"
            elif train_val_gap > 2:
                status = "⚠️ SLIGHT OVERFITTING"
                severity = "LOW"
            else:
                status = "✅ NO OVERFITTING"
                severity = "NONE"
            
            self.results[model_name] = {
                'train_accuracy': train_acc,
                'val_accuracy': val_acc,
                'test_accuracy': test_acc,
                'train_val_gap': train_val_gap,
                'status': status,
                'severity': severity
            }
            
            print(f"\n  Final Metrics:")
            print(f"    Train: {train_acc*100:.2f}%")
            print(f"    Val:   {val_acc*100:.2f}%")
            print(f"    Test:  {test_acc*100:.2f}%")
            print(f"    Gap:   {train_val_gap:+.2f}%")
            print(f"  {status}")
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    def analyze_cnn_with_curve(self, model_name, model_path, encoder_path):
        """Analyze CNN model with learning curve"""
        print(f"\n{'='*70}")
        print(f"Analyzing: {model_name}")
        print(f"{'='*70}")
        
        try:
            model = keras.models.load_model(model_path, compile=False)
            encoder = joblib.load(encoder_path)
            
            # Generate learning curve
            self.generate_learning_curve_cnn(model_name, model_path, encoder_path)
            
            # Calculate final metrics
            X_train = self.X_train_selected.astype('float32')
            X_val = self.X_val_selected.astype('float32')
            X_test = self.X_test_selected.astype('float32')
            
            y_train_pred = encoder.inverse_transform(
                np.argmax(model.predict(X_train, verbose=0), axis=1)
            )
            y_val_pred = encoder.inverse_transform(
                np.argmax(model.predict(X_val, verbose=0), axis=1)
            )
            y_test_pred = encoder.inverse_transform(
                np.argmax(model.predict(X_test, verbose=0), axis=1)
            )
            
            train_acc = accuracy_score(self.y_train_selected, y_train_pred)
            val_acc = accuracy_score(self.y_val_selected, y_val_pred)
            test_acc = accuracy_score(self.y_test_selected, y_test_pred)
            
            train_val_gap = (train_acc - val_acc) * 100
            
            # Determine status
            if train_val_gap > 5:
                status = "⚠️ OVERFITTING DETECTED"
                severity = "HIGH" if train_val_gap > 10 else "MODERATE"
            elif train_val_gap > 2:
                status = "⚠️ SLIGHT OVERFITTING"
                severity = "LOW"
            else:
                status = "✅ NO OVERFITTING"
                severity = "NONE"
            
            self.results[model_name] = {
                'train_accuracy': train_acc,
                'val_accuracy': val_acc,
                'test_accuracy': test_acc,
                'train_val_gap': train_val_gap,
                'status': status,
                'severity': severity
            }
            
            print(f"\n  Final Metrics:")
            print(f"    Train: {train_acc*100:.2f}%")
            print(f"    Val:   {val_acc*100:.2f}%")
            print(f"    Test:  {test_acc*100:.2f}%")
            print(f"    Gap:   {train_val_gap:+.2f}%")
            print(f"  {status}")
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    def analyze_all_models(self):
        """Analyze all models with learning curves"""
        print("\n" + "="*70)
        print("COMPREHENSIVE OVERFITTING ANALYSIS WITH LEARNING CURVES")
        print("="*70)
        
        # Traditional ML models
        ml_models = {
            'Decision Tree': 'results/baseline_selected/models/decision_tree.pkl',
            'Random Forest': 'results/baseline_selected/models/random_forest.pkl',
            'SVM': 'results/baseline_selected/models/svm.pkl',
            'K-Nearest Neighbors': 'results/baseline_selected/models/k-nearest_neighbors.pkl',
            'Naive Bayes': 'results/baseline_selected/models/naive_bayes.pkl',
        }
        
        print("\n" + "="*70)
        print("TRADITIONAL ML MODELS (5 models)")
        print("="*70)
        
        for name, path in ml_models.items():
            self.analyze_traditional_ml_with_curve(name, path)
        
        # CNN models
        cnn_models = [
            ('CNN Ultra-Light', 'models/cnn_ultra_light/cnn_ultra_light.keras',
             'models/cnn_ultra_light/cnn_ultra_light_label_encoder.pkl'),
            ('CNN Standard', 'models/cnn_standard/cnn_standard.keras',
             'models/cnn_standard/cnn_standard_label_encoder.pkl'),
            ('CNN Enhanced', 'models/cnn_enhanced/cnn_enhanced.keras',
             'models/cnn_enhanced/cnn_enhanced_label_encoder.pkl'),
        ]
        
        print("\n" + "="*70)
        print("CNN MODELS (3 models)")
        print("="*70)
        
        for name, model_path, encoder_path in cnn_models:
            self.analyze_cnn_with_curve(name, model_path, encoder_path)
    
    def generate_summary_report(self):
        """Generate summary report"""
        print("\n" + "="*70)
        print("SUMMARY REPORT")
        print("="*70)
        
        summary_data = []
        for model, results in self.results.items():
            summary_data.append({
                'Model': model,
                'Train Acc (%)': f"{results['train_accuracy']*100:.2f}",
                'Val Acc (%)': f"{results['val_accuracy']*100:.2f}",
                'Test Acc (%)': f"{results['test_accuracy']*100:.2f}",
                'Train-Val Gap': f"{results['train_val_gap']:+.2f}%",
                'Status': results['status'],
                'Severity': results['severity']
            })
        
        df = pd.DataFrame(summary_data)
        df_sorted = df.sort_values('Train-Val Gap', ascending=False)
        
        print("\n", df_sorted.to_string(index=False))
        
        # Save results
        output_dir = Path('results/overfitting_curves')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        df_sorted.to_csv(output_dir / 'overfitting_summary.csv', index=False)
        
        # Save learning curves data
        with open(output_dir / 'learning_curves_data.json', 'w') as f:
            json.dump(self.learning_curves, f, indent=2)
        
        print(f"\n✓ Results saved to {output_dir}")
        
        # Count by severity
        severity_counts = df['Severity'].value_counts()
        print("\n" + "="*70)
        print("SEVERITY BREAKDOWN")
        print("="*70)
        for severity, count in severity_counts.items():
            print(f"  {severity}: {count} models")
        
        return df_sorted

# Main execution
if __name__ == "__main__":
    print("\n" + "="*70)
    print("OVERFITTING ANALYSIS WITH LEARNING CURVES")
    print("="*70)
    print("\n📈 This analysis will generate:")
    print("  • Individual learning curves for each model")
    print("  • Train vs Validation performance visualization")
    print("  • Overfitting detection and severity assessment")
    
    analyzer = OverfittingAnalyzerWithCurves()
    
    # Load datasets
    analyzer.load_datasets()
    
    # Analyze all models
    analyzer.analyze_all_models()
    
    # Generate summary
    df_summary = analyzer.generate_summary_report()
    
    print("\n" + "="*70)
    print("✅ ANALYSIS COMPLETE")
    print("="*70)
    print("\n📁 Individual learning curves saved to:")
    print("  results/overfitting_curves/")
    print("\n📊 Files generated:")
    print("  • [model_name]_learning_curve.png (for each model)")
    print("  • overfitting_summary.csv")
    print("  • learning_curves_data.json")