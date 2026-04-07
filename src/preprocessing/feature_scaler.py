"""
Feature scaling and normalization for DDoS detection
Handles numeric-only scaling, excludes non-numeric columns automatically
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from pathlib import Path
from loguru import logger
import joblib
import json

class FeatureScaler:
    """Scale numeric features for machine learning"""
    
    def __init__(self, method='standard'):
        """
        Initialize scaler
        Args:
            method: 'standard', 'minmax', or 'robust'
        """
        self.method = method
        self.scaler = None
        self.feature_columns = None
        self.scaling_stats = {}
        
        # Choose scaler
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        elif method == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")
        
        logger.info(f"Initialized {method} scaler")
    
    def fit(self, df, exclude_cols=['attack_type', 'source_file', 'Label']):
        """
        Fit scaler on training data
        Args:
            df: DataFrame to fit on
            exclude_cols: Columns to exclude from scaling
        """
        logger.info("Fitting scaler...")

        # Exclude specified columns
        df_numeric = df.drop(columns=exclude_cols, errors='ignore')

        # Automatically keep only numeric columns
        self.feature_columns = df_numeric.select_dtypes(include=[np.number]).columns.tolist()
        if not self.feature_columns:
            raise ValueError("No numeric columns found for scaling!")

        # Store pre-scaling statistics
        self.scaling_stats['n_features'] = len(self.feature_columns)
        self.scaling_stats['features'] = self.feature_columns

        # Fit scaler
        X = df[self.feature_columns].values
        self.scaler.fit(X)

        # Store scaling parameters
        if self.method == 'standard':
            self.scaling_stats['mean'] = self.scaler.mean_.tolist()
            self.scaling_stats['std'] = self.scaler.scale_.tolist()
        elif self.method == 'minmax':
            self.scaling_stats['min'] = self.scaler.data_min_.tolist()
            self.scaling_stats['max'] = self.scaler.data_max_.tolist()

        logger.info(f"Scaler fitted on {len(self.feature_columns)} numeric features")
        return self
    
    def transform(self, df):
        """
        Transform data using fitted scaler
        Args:
            df: DataFrame to transform
        """
        if self.scaler is None:
            raise ValueError("Scaler not fitted yet.")

        df_scaled = df.copy()
        X = df[self.feature_columns].values
        X_scaled = self.scaler.transform(X)
        df_scaled[self.feature_columns] = X_scaled

        logger.info(f"Scaled {len(self.feature_columns)} numeric features")
        return df_scaled
    
    def fit_transform(self, df, exclude_cols=['attack_type', 'source_file', 'Label']):
        """Fit and transform in one step"""
        self.fit(df, exclude_cols)
        return self.transform(df)
    
    def inverse_transform(self, df):
        """Convert scaled features back to original scale"""
        if self.scaler is None:
            raise ValueError("Scaler not fitted yet.")

        df_original = df.copy()
        X_scaled = df[self.feature_columns].values
        X_original = self.scaler.inverse_transform(X_scaled)
        df_original[self.feature_columns] = X_original

        return df_original
    
    def save(self, filepath='models/scaler.pkl'):
        """Save fitted scaler"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.scaler, filepath)

        # Save metadata
        meta_path = filepath.parent / f"{filepath.stem}_metadata.json"
        with open(meta_path, 'w') as f:
            json.dump({
                'method': self.method,
                'feature_columns': self.feature_columns,
                'n_features': len(self.feature_columns)
            }, f, indent=2)

        logger.info(f"Scaler saved to {filepath}")
    
    def load(self, filepath='models/scaler.pkl'):
        """Load saved scaler"""
        filepath = Path(filepath)
        self.scaler = joblib.load(filepath)

        # Load metadata
        meta_path = filepath.parent / f"{filepath.stem}_metadata.json"
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
            self.method = metadata['method']
            self.feature_columns = metadata['feature_columns']

        logger.info(f"Scaler loaded from {filepath}")
        return self
    
    def get_stats(self):
        """Get scaling statistics"""
        return self.scaling_stats
    
    def visualize_scaling(self, df_before, df_after, n_features=6):
        """
        Visualize effect of scaling on features
        Args:
            df_before: DataFrame before scaling
            df_after: DataFrame after scaling
            n_features: Number of features to plot
        """
        import matplotlib.pyplot as plt

        sample_features = self.feature_columns[:n_features]

        fig, axes = plt.subplots(n_features, 2, figsize=(15, 3*n_features))

        for idx, feature in enumerate(sample_features):
            axes[idx, 0].hist(df_before[feature], bins=50, alpha=0.7, color='blue')
            axes[idx, 0].set_title(f'Before Scaling: {feature}')
            axes[idx, 0].set_xlabel('Value')
            axes[idx, 0].set_ylabel('Frequency')

            axes[idx, 1].hist(df_after[feature], bins=50, alpha=0.7, color='green')
            axes[idx, 1].set_title(f'After Scaling: {feature}')
            axes[idx, 1].set_xlabel('Value')
            axes[idx, 1].set_ylabel('Frequency')

        plt.tight_layout()
        output_path = Path('results/figures/feature_scaling_comparison.png')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Scaling visualization saved to {output_path}")
        plt.show()


# Test script
if __name__ == "__main__":
    from loguru import logger
    import sys

    # Setup logging
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")

    try:
        # Load cleaned dataset
        logger.info("Loading cleaned dataset...")
        input_path = Path(r'C:\Users\savin\OneDrive\Documents\FYP\DADiRCE\data\processed\cleaned_dataset.csv')
        df = pd.read_csv(input_path)
        logger.info(f"Loaded {len(df):,} samples")

        # Test scaling methods
        methods = ['standard', 'minmax', 'robust']

        for method in methods:
            print("\n" + "="*70)
            print(f"Testing {method.upper()} scaling")
            print("="*70)

            scaler = FeatureScaler(method=method)
            df_scaled = scaler.fit_transform(df)

            print(f"\n📊 Scaled Features Statistics ({method}):")
            feature_cols = scaler.feature_columns[:5]
            print(df_scaled[feature_cols].describe())

            scaler.save(f'models/scaler_{method}.pkl')

            if method == 'standard':
                print("\n📈 Generating visualization...")
                scaler.visualize_scaling(df, df_scaled, n_features=6)

        # Save scaled dataset (standard scaler)
        scaler_final = FeatureScaler(method='standard')
        df_scaled_final = scaler_final.fit_transform(df)
        output_path = Path('data/processed/scaled_dataset.csv')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_scaled_final.to_csv(output_path, index=False)
        logger.info(f"Scaled dataset saved to {output_path}")

        scaler_final.save('models/scaler.pkl')

        print("\n✅ Feature scaling complete!")
        print(f"   Scaled dataset: {output_path}")
        print(f"   Scaler saved: models/scaler.pkl")

    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
