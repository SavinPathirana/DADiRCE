"""
Feature selection and dimensionality reduction for DDoS detection
"""
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
from loguru import logger
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

class FeatureSelector:
    """Select most important features for classification"""
    
    def __init__(self, method='pca', n_components=30):
        """
        Initialize feature selector
        
        Args:
            method: 'pca' or 'selectkbest'
            n_components: Number of components/features to keep
        """
        self.method = method
        self.n_components = n_components
        self.selector = None
        self.selected_features = None
        self.feature_importance = {}
        self.label_encoder = LabelEncoder()
        
        logger.info(f"Initialized {method} feature selector (keeping {n_components} features)")
    
    def fit(self, df, target_col='attack_type'):
        """
        Fit feature selector on data
        
        Args:
            df: DataFrame with features and target
            target_col: Name of target column (default: 'attack_type')
        """
        logger.info(f"Fitting {self.method} feature selector...")
        
        # Identify feature columns (exclude target and metadata)
        feature_cols = [col for col in df.columns 
                       if col not in [target_col, 'source_file', 'Label']]

        # === FIX: keep only numeric columns ===
        numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_cols) < len(feature_cols):
            dropped = set(feature_cols) - set(numeric_cols)
            logger.warning(f"Dropping {len(dropped)} non-numeric features (PCA/SelectKBest only): {list(dropped)}")

        feature_cols = numeric_cols
        self.original_features = feature_cols
        logger.info(f"Found {len(feature_cols)} numeric features to process")
        # === END FIX ===

        # Extract features (X) and target (y)
        X = df[feature_cols].values
        y = df[target_col].values
        
        # Encode target labels to numbers
        y_encoded = self.label_encoder.fit_transform(y)
        logger.info(f"Target classes: {list(self.label_encoder.classes_)}")
        
        # Fit based on method
        if self.method == 'pca':
            self._fit_pca(X, feature_cols)
        elif self.method == 'selectkbest':
            self._fit_selectkbest(X, y_encoded, feature_cols)
        else:
            raise ValueError(f"Unknown method: {self.method}. Use 'pca' or 'selectkbest'")
        
        logger.info("Feature selection fitted successfully!")
        return self
    
    def _fit_pca(self, X, feature_cols):
        """Fit PCA dimensionality reduction"""
        logger.info(f"Fitting PCA to reduce {X.shape[1]} features to {self.n_components} components...")
        
        # Create and fit PCA
        self.selector = PCA(n_components=self.n_components, random_state=42)
        self.selector.fit(X)
        
        # Store component names
        self.selected_features = [f'PC{i+1}' for i in range(self.n_components)]
        
        # Calculate explained variance
        explained_var = self.selector.explained_variance_ratio_
        cumulative_var = np.cumsum(explained_var)
        
        self.feature_importance = {
            'explained_variance': explained_var.tolist(),
            'cumulative_variance': cumulative_var.tolist(),
            'total_variance_explained': float(cumulative_var[-1])
        }
        
        logger.info(f"✓ PCA fitted: {self.n_components} components explain "
                   f"{cumulative_var[-1]*100:.2f}% of variance")
    
    def _fit_selectkbest(self, X, y, feature_cols):
        """Fit SelectKBest feature selection"""
        logger.info(f"Selecting top {self.n_components} features from {X.shape[1]}...")
        
        # Create and fit SelectKBest
        k = min(self.n_components, len(feature_cols))
        self.selector = SelectKBest(score_func=f_classif, k=k)
        self.selector.fit(X, y)
        
        # Get selected feature names
        mask = self.selector.get_support()
        self.selected_features = [feat for feat, selected in zip(feature_cols, mask) 
                                 if selected]
        
        # Store feature scores
        scores = self.selector.scores_
        self.feature_importance = {
            feat: float(score) 
            for feat, score in zip(feature_cols, scores)
        }
        
        # Log top features
        sorted_features = sorted(self.feature_importance.items(), 
                               key=lambda x: x[1], reverse=True)
        
        logger.info(f"✓ Selected {len(self.selected_features)} features")
        logger.info("Top 5 most important features:")
        for feat, score in sorted_features[:5]:
            logger.info(f"  • {feat}: {score:.2f}")
    
    def transform(self, df, target_col='attack_type'):
        """
        Transform data using fitted selector
        
        Args:
            df: DataFrame to transform
            target_col: Name of target column
        """
        if self.selector is None:
            raise ValueError("Selector not fitted yet. Call fit() first.")
        
        logger.info("Transforming data...")
        
        # Get feature columns
        feature_cols = [col for col in df.columns 
                       if col not in [target_col, 'source_file', 'Label']]

        # numeric only
        feature_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        
        X = df[feature_cols].values
        
        # Transform features
        X_transformed = self.selector.transform(X)
        
        # Create new DataFrame with transformed features
        df_transformed = pd.DataFrame(
            X_transformed,
            columns=self.selected_features,
            index=df.index
        )
        
        # Add back target column
        if target_col in df.columns:
            df_transformed[target_col] = df[target_col].values
        
        # Add back source_file if it exists
        if 'source_file' in df.columns:
            df_transformed['source_file'] = df['source_file'].values
        
        logger.info(f"✓ Transformed to {len(self.selected_features)} features")
        
        return df_transformed
    
    def fit_transform(self, df, target_col='attack_type'):
        """Fit and transform in one step"""
        self.fit(df, target_col)
        return self.transform(df, target_col)
    
    def visualize_importance(self, top_n=20):
        """
        Visualize feature importance/variance
        
        Args:
            top_n: Number of top features to show (for SelectKBest)
        """
        logger.info("Creating visualization...")
        
        if self.method == 'pca':
            self._plot_pca_variance()
        elif self.method == 'selectkbest':
            self._plot_feature_scores(top_n)
    
    def _plot_pca_variance(self):
        """Plot PCA explained variance"""
        explained_var = self.feature_importance['explained_variance']
        cumulative_var = self.feature_importance['cumulative_variance']
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot 1: Individual variance per component
        axes[0].bar(range(1, len(explained_var)+1), 
                   [v*100 for v in explained_var], 
                   alpha=0.7, color='steelblue')
        axes[0].set_xlabel('Principal Component', fontsize=12)
        axes[0].set_ylabel('Explained Variance (%)', fontsize=12)
        axes[0].set_title('Variance Explained by Each Component', fontsize=14, fontweight='bold')
        axes[0].grid(alpha=0.3, linestyle='--')
        
        # Plot 2: Cumulative variance
        axes[1].plot(range(1, len(cumulative_var)+1), 
                    [v*100 for v in cumulative_var], 
                    marker='o', linewidth=2, markersize=6, color='steelblue')
        axes[1].axhline(y=95, color='red', linestyle='--', linewidth=2, label='95% threshold')
        axes[1].axhline(y=90, color='orange', linestyle='--', linewidth=2, label='90% threshold')
        axes[1].set_xlabel('Number of Components', fontsize=12)
        axes[1].set_ylabel('Cumulative Explained Variance (%)', fontsize=12)
        axes[1].set_title('Cumulative Variance Explained', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(alpha=0.3, linestyle='--')
        axes[1].set_ylim([0, 105])
        
        plt.tight_layout()
        
        # Save figure
        output_path = Path('results/figures/pca_variance.png')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ PCA variance plot saved to {output_path}")
        
        plt.show()
    
    def _plot_feature_scores(self, top_n=20):
        """Plot top feature importance scores"""
        # Sort features by score
        sorted_features = sorted(self.feature_importance.items(), 
                               key=lambda x: x[1], reverse=True)
        
        # Take top N
        top_features = sorted_features[:top_n]
        features, scores = zip(*top_features)
        
        # Create plot
        plt.figure(figsize=(12, 8))
        colors = plt.cm.viridis(np.linspace(0, 1, len(features)))
        
        plt.barh(range(len(features)), scores, color=colors, alpha=0.8)
        plt.yticks(range(len(features)), features, fontsize=10)
        plt.xlabel('F-Score (ANOVA)', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(alpha=0.3, axis='x', linestyle='--')
        plt.tight_layout()
        
        # Save figure
        output_path = Path('results/figures/feature_importance.png')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Feature importance plot saved to {output_path}")
        
        plt.show()
    
    def save(self, filepath='models/feature_selector.pkl'):
        """Save fitted selector to disk"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save the selector object
        joblib.dump(self.selector, filepath)
        
        # Save metadata
        meta_path = filepath.parent / f"{filepath.stem}_metadata.json"
        metadata = {
            'method': self.method,
            'n_components': self.n_components,
            'selected_features': self.selected_features,
            'original_features': self.original_features,
            'n_original_features': len(self.original_features),
            'n_selected_features': len(self.selected_features),
            'feature_importance': self.feature_importance
        }
        
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save label encoder
        encoder_path = filepath.parent / 'label_encoder.pkl'
        joblib.dump(self.label_encoder, encoder_path)
        
        logger.info(f"✓ Feature selector saved to {filepath}")
        logger.info(f"✓ Metadata saved to {meta_path}")
        logger.info(f"✓ Label encoder saved to {encoder_path}")
    
    def load(self, filepath='models/feature_selector.pkl'):
        """Load saved selector from disk"""
        filepath = Path(filepath)
        
        # Load selector
        self.selector = joblib.load(filepath)
        
        # Load metadata
        meta_path = filepath.parent / f"{filepath.stem}_metadata.json"
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
            self.method = metadata['method']
            self.n_components = metadata['n_components']
            self.selected_features = metadata['selected_features']
            self.original_features = metadata['original_features']
            self.feature_importance = metadata['feature_importance']
        
        # Load label encoder
        encoder_path = filepath.parent / 'label_encoder.pkl'
        self.label_encoder = joblib.load(encoder_path)
        
        logger.info(f"✓ Feature selector loaded from {filepath}")
        
        return self
    
    def get_summary(self):
        """Get summary of feature selection"""
        summary = {
            'method': self.method,
            'n_original_features': len(self.original_features),
            'n_selected_features': len(self.selected_features),
            'selected_features': self.selected_features
        }
        
        if self.method == 'pca':
            summary['variance_explained'] = self.feature_importance['total_variance_explained']
        
        return summary


# Testing and demonstration script
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    # Setup logging
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    logger.add("logs/feature_selection.log", rotation="10 MB")
    
    print("\n" + "="*70)
    print("FEATURE SELECTION FOR DDoS DETECTION")
    print("="*70)
    
    try:
        # Load scaled dataset
        logger.info("Loading scaled dataset...")
        df = pd.read_csv('data/processed/scaled_dataset.csv')
        logger.info(f"✓ Loaded {len(df):,} samples with {len(df.columns)} columns")
        
        # Show current data info
        print(f"\n📊 Current Dataset:")
        print(f"   Samples: {len(df):,}")
        print(f"   Features: {len([c for c in df.columns if c not in ['attack_type', 'source_file']])}")
        print(f"   Classes: {df['attack_type'].nunique()}")
        print(f"\n   Class distribution:")
        print(df['attack_type'].value_counts().to_string())
        
        # ===== TEST 1: PCA =====
        print("\n" + "="*70)
        print("METHOD 1: PCA (Principal Component Analysis)")
        print("="*70)
        
        selector_pca = FeatureSelector(method='pca', n_components=30)
        df_pca = selector_pca.fit_transform(df)
        
        print(f"\n✓ Dimensionality reduction complete!")
        print(f"   Original features: {len(df.columns)-1}")
        print(f"   PCA components: {len(df_pca.columns)-1}")
        print(f"   Variance explained: {selector_pca.feature_importance['total_variance_explained']*100:.2f}%")
        
        # Visualize PCA
        selector_pca.visualize_importance()
        
        # Save PCA selector and data
        selector_pca.save('models/feature_selector_pca.pkl')
        
        output_path_pca = Path('data/processed/pca_dataset.csv')
        df_pca.to_csv(output_path_pca, index=False)
        logger.info(f"✓ PCA dataset saved to {output_path_pca}")
        
        # ===== TEST 2: SelectKBest =====
        print("\n" + "="*70)
        print("METHOD 2: SelectKBest (Statistical Feature Selection)")
        print("="*70)
        
        selector_kbest = FeatureSelector(method='selectkbest', n_components=30)
        df_kbest = selector_kbest.fit_transform(df)
        
        print(f"\n✓ Feature selection complete!")
        print(f"   Original features: {len(df.columns)-1}")
        print(f"   Selected features: {len(df_kbest.columns)-1}")
        print(f"\n   Top 10 selected features:")
        
        sorted_features = sorted(selector_kbest.feature_importance.items(), 
                               key=lambda x: x[1], reverse=True)
        for i, (feat, score) in enumerate(sorted_features[:10], 1):
            print(f"   {i:2d}. {feat:<40} (score: {score:.2f})")
        
        # Visualize SelectKBest
        selector_kbest.visualize_importance(top_n=20)
        
        # Save SelectKBest selector and data
        selector_kbest.save('models/feature_selector_kbest.pkl')
        
        output_path_kbest = Path('data/processed/selected_dataset.csv')
        df_kbest.to_csv(output_path_kbest, index=False)
        logger.info(f"✓ SelectKBest dataset saved to {output_path_kbest}")
        
        # ===== SUMMARY =====
        print("\n" + "="*70)
        print("FEATURE SELECTION SUMMARY")
        print("="*70)
        
        print(f"\n📁 Output Files Created:")
        print(f"   • data/processed/pca_dataset.csv ({len(df_pca):,} rows, {len(df_pca.columns)} cols)")
        print(f"   • data/processed/selected_dataset.csv ({len(df_kbest):,} rows, {len(df_kbest.columns)} cols)")
        print(f"   • models/feature_selector_pca.pkl")
        print(f"   • models/feature_selector_kbest.pkl")
        print(f"   • results/figures/pca_variance.png")
        print(f"   • results/figures/feature_importance.png")
        
        print(f"\n✅ Feature selection completed successfully!")
        
        print("\n💡 Recommendation:")
        print("   Use PCA for maximum variance capture (better for deep learning)")
        print("   Use SelectKBest for interpretability (know which features matter)")
        
    except FileNotFoundError:
        logger.error("❌ scaled_dataset.csv not found!")
        print("\nPlease run feature scaling first:")
        print("   python src/preprocessing/feature_scaler.py")
    
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
