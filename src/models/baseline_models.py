"""
Baseline machine learning models for DDoS detection
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from pathlib import Path
from loguru import logger
import joblib
import json
import time
import matplotlib.pyplot as plt
import seaborn as sns

class BaselineModelTrainer:
    """Train and evaluate baseline ML models"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.trained_models = {}
        
    def initialize_models(self):
        """Initialize baseline models with default parameters"""
        self.models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=20,
                min_samples_split=5,
                random_state=42
            ),
            'SVM': SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                random_state=42
            ),
            'K-Nearest Neighbors': KNeighborsClassifier(
                n_neighbors=5,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            ),
            'Naive Bayes': GaussianNB()
        }
        
        logger.info(f"Initialized {len(self.models)} baseline models")
        
    def load_data(self, train_path, val_path, test_path, target_col='attack_type'):
        """
        Load training, validation, and test data
        
        Args:
            train_path: Path to training CSV
            val_path: Path to validation CSV
            test_path: Path to test CSV
            target_col: Name of target column
        """
        logger.info("Loading datasets...")
        
        # Load data
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
        
        # Separate features and target
        feature_cols = [col for col in train_df.columns 
                       if col not in [target_col, 'source_file']]
        
        self.X_train = train_df[feature_cols].values
        self.y_train = train_df[target_col].values
        
        self.X_val = val_df[feature_cols].values
        self.y_val = val_df[target_col].values
        
        self.X_test = test_df[feature_cols].values
        self.y_test = test_df[target_col].values
        
        self.feature_names = feature_cols
        self.class_names = sorted(train_df[target_col].unique())
        
        logger.info(f"✓ Data loaded:")
        logger.info(f"  Training:   {self.X_train.shape}")
        logger.info(f"  Validation: {self.X_val.shape}")
        logger.info(f"  Testing:    {self.X_test.shape}")
        logger.info(f"  Features:   {len(feature_cols)}")
        logger.info(f"  Classes:    {self.class_names}")
        
    def train_model(self, name, model):
        """Train a single model"""
        logger.info(f"Training {name}...")
        
        start_time = time.time()
        model.fit(self.X_train, self.y_train)
        training_time = time.time() - start_time
        
        logger.info(f"{name} trained in {training_time:.2f}s")
        
        return model, training_time
    
    def evaluate_model(self, name, model):
        """Evaluate model on validation and test sets"""
        logger.info(f"Evaluating {name}...")
        
        results = {
            'model_name': name,
            'validation': {},
            'test': {}
        }
        
        # Validation set evaluation
        start_time = time.time()
        y_val_pred = model.predict(self.X_val)
        val_inference_time = (time.time() - start_time) / len(self.X_val) * 1000  # ms per sample
        
        results['validation'] = {
            'accuracy': accuracy_score(self.y_val, y_val_pred),
            'precision': precision_score(self.y_val, y_val_pred, average='weighted', zero_division=0),
            'recall': recall_score(self.y_val, y_val_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(self.y_val, y_val_pred, average='weighted', zero_division=0),
            'inference_time_ms': val_inference_time
        }
        
        # Test set evaluation
        start_time = time.time()
        y_test_pred = model.predict(self.X_test)
        test_inference_time = (time.time() - start_time) / len(self.X_test) * 1000  # ms per sample
        
        results['test'] = {
            'accuracy': accuracy_score(self.y_test, y_test_pred),
            'precision': precision_score(self.y_test, y_test_pred, average='weighted', zero_division=0),
            'recall': recall_score(self.y_test, y_test_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(self.y_test, y_test_pred, average='weighted', zero_division=0),
            'inference_time_ms': test_inference_time,
            'predictions': y_test_pred,
            'confusion_matrix': confusion_matrix(self.y_test, y_test_pred).tolist()
        }
        
        # Per-class metrics
        class_report = classification_report(
            self.y_test, y_test_pred,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )
        results['test']['per_class_metrics'] = class_report
        
        logger.info(f"{name} - Test Accuracy: {results['test']['accuracy']*100:.2f}%")
        
        return results
    
    def train_all(self):
        """Train and evaluate all baseline models"""
        if not self.models:
            self.initialize_models()
        
        print("\n" + "="*70)
        print("TRAINING BASELINE MODELS")
        print("="*70)
        
        for name, model in self.models.items():
            print(f"\n{'='*70}")
            print(f"Model: {name}")
            print(f"{'='*70}")
            
            try:
                # Train
                trained_model, training_time = self.train_model(name, model)
                
                # Evaluate
                results = self.evaluate_model(name, trained_model)
                results['training_time'] = training_time
                
                # Store
                self.trained_models[name] = trained_model
                self.results[name] = results
                
                # Display results
                print(f"\nResults:")
                print(f"  Training time:  {training_time:.2f}s")
                print(f"  Val Accuracy:   {results['validation']['accuracy']*100:.2f}%")
                print(f"  Test Accuracy:  {results['test']['accuracy']*100:.2f}%")
                print(f"  Test F1-Score:  {results['test']['f1_score']*100:.2f}%")
                print(f"  Inference time: {results['test']['inference_time_ms']:.3f}ms per sample")
                
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                continue
        
        print("\n" + "="*70)
        print("BASELINE TRAINING COMPLETE")
        print("="*70)
    
    def compare_models(self):
        """Compare all trained models"""
        if not self.results:
            logger.error("No results to compare. Train models first.")
            return
        
        print("\n" + "="*70)
        print("MODEL COMPARISON")
        print("="*70)
        
        # Create comparison table
        comparison_data = []
        for name, results in self.results.items():
            comparison_data.append({
                'Model': name,
                'Train Time (s)': f"{results['training_time']:.2f}",
                'Test Acc (%)': f"{results['test']['accuracy']*100:.2f}",
                'Test F1 (%)': f"{results['test']['f1_score']*100:.2f}",
                'Inference (ms)': f"{results['test']['inference_time_ms']:.3f}"
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('Test Acc (%)', ascending=False)
        
        print("\n")
        print(df_comparison.to_string(index=False))
        
        # Find best model
        best_model = max(self.results.items(), 
                        key=lambda x: x[1]['test']['accuracy'])
        
        print(f"\n🏆 Best Model: {best_model[0]}")
        print(f"   Test Accuracy: {best_model[1]['test']['accuracy']*100:.2f}%")
        
        return df_comparison
    
    def plot_comparison(self):
        """Visualize model comparison"""
        if not self.results:
            return
        
        models = list(self.results.keys())
        accuracies = [self.results[m]['test']['accuracy']*100 for m in models]
        f1_scores = [self.results[m]['test']['f1_score']*100 for m in models]
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Accuracy comparison
        colors = plt.cm.viridis(np.linspace(0, 1, len(models)))
        axes[0].barh(models, accuracies, color=colors, alpha=0.8)
        axes[0].set_xlabel('Accuracy (%)', fontsize=12)
        axes[0].set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
        axes[0].grid(alpha=0.3, axis='x')
        
        # Add value labels
        for i, acc in enumerate(accuracies):
            axes[0].text(acc + 0.5, i, f'{acc:.2f}%', va='center', fontsize=10)
        
        # F1-Score comparison
        axes[1].barh(models, f1_scores, color=colors, alpha=0.8)
        axes[1].set_xlabel('F1-Score (%)', fontsize=12)
        axes[1].set_title('Test F1-Score Comparison', fontsize=14, fontweight='bold')
        axes[1].grid(alpha=0.3, axis='x')
        
        # Add value labels
        for i, f1 in enumerate(f1_scores):
            axes[1].text(f1 + 0.5, i, f'{f1:.2f}%', va='center', fontsize=10)
        
        plt.tight_layout()
        
        output_path = Path('results/figures/baseline_comparison.png')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Comparison plot saved to {output_path}")
        
        plt.show()
    
    def plot_confusion_matrix(self, model_name):
        """Plot confusion matrix for a specific model"""
        if model_name not in self.results:
            logger.error(f"Model {model_name} not found")
            return
        
        cm = np.array(self.results[model_name]['test']['confusion_matrix'])
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   cbar_kws={'label': 'Count'})
        
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = Path(f'results/figures/confusion_matrix_{model_name.replace(" ", "_").lower()}.png')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {output_path}")
        
        plt.show()
    
    def save_results(self, output_dir='results/baseline'):
        """Save all results and models"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save results JSON
        results_path = output_dir / 'baseline_results.json'
        
        # Convert numpy arrays to lists for JSON serialization
        results_clean = {}
        for model_name, result in self.results.items():
            results_clean[model_name] = {
                'model_name': result['model_name'],
                'training_time': result['training_time'],
                'validation': result['validation'],
                'test': {
                    k: v for k, v in result['test'].items() 
                    if k not in ['predictions', 'confusion_matrix']
                }
            }
        
        with open(results_path, 'w') as f:
            json.dump(results_clean, f, indent=2)
        
        logger.info(f"Results saved to {results_path}")
        
        # Save trained models
        models_dir = output_dir / 'models'
        models_dir.mkdir(exist_ok=True)
        
        for name, model in self.trained_models.items():
            model_path = models_dir / f"{name.replace(' ', '_').lower()}.pkl"
            joblib.dump(model, model_path)
        
        logger.info(f"Models saved to {models_dir}")


# Main execution script
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    # Setup logging
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    logger.add("logs/baseline_training.log", rotation="10 MB")
    
    print("\n" + "="*70)
    print("BASELINE MODEL TRAINING - PCA DATASET")
    print("="*70)
    
    try:
        # Initialize trainer
        trainer = BaselineModelTrainer()
        
        # Load PCA dataset
        trainer.load_data(
            train_path='src/preprocessing/data/processed/pca_train.csv',
            val_path='src/preprocessing/data/processed/pca_val.csv',
            test_path='src/preprocessing/data/processed/pca_test.csv'
        )
        
        # Initialize models
        trainer.initialize_models()
        
        # Train all models
        trainer.train_all()
        
        # Compare models
        df_comparison = trainer.compare_models()
        
        # Visualize
        trainer.plot_comparison()
        
        # Plot confusion matrix for best model
        best_model_name = max(trainer.results.items(), 
                             key=lambda x: x[1]['test']['accuracy'])[0]
        trainer.plot_confusion_matrix(best_model_name)
        
        # Save everything
        trainer.save_results(output_dir='results/baseline_pca')
        
        print("\nBaseline training complete!")
        print("\nOutput files:")
        print(" • results/baseline_pca/baseline_results.json")
        print(" • results/baseline_pca/models/*.pkl")
        print(" • results/figures/baseline_comparison.png")
        print(" • results/figures/confusion_matrix_*.png")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
