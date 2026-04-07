"""
SMOTE (Synthetic Minority Over-sampling Technique) for class balancing
"""
import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from pathlib import Path
from loguru import logger
import matplotlib.pyplot as plt
import json

class SMOTEBalancer:
    """Balance dataset using SMOTE"""
    
    def __init__(self, sampling_strategy='auto', k_neighbors=5, random_state=42):
        """
        Initialize SMOTE balancer
        
        Args:
            sampling_strategy: 'auto', 'all', or dict specifying target counts
            k_neighbors: Number of nearest neighbors for SMOTE
            random_state: Random seed
        """
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.random_state = random_state
        self.smote = None
        self.balance_info = {}
        
        logger.info(f"Initialized SMOTE balancer (k_neighbors={k_neighbors})")
    
    def fit_resample(self, df, target_col='attack_type'):
        """
        Balance dataset using SMOTE
        
        Args:
            df: DataFrame to balance
            target_col: Target column name
        
        Returns:
            Balanced DataFrame
        """
        logger.info("Applying SMOTE for class balancing...")
        
        # Separate features and target
        feature_cols = [col for col in df.columns if col not in [target_col, 'source_file']]
        X = df[feature_cols].values
        y = df[target_col].values
        
        # Store original distribution
        original_counts = df[target_col].value_counts().to_dict()
        logger.info("Original class distribution:")
        for attack_type, count in original_counts.items():
            logger.info(f"  {attack_type}: {count:,}")
        
        # Apply SMOTE
        self.smote = SMOTE(
            sampling_strategy=self.sampling_strategy,
            k_neighbors=self.k_neighbors,
            random_state=self.random_state
        )
        
        X_resampled, y_resampled = self.smote.fit_resample(X, y)
        
        # Create balanced DataFrame
        df_balanced = pd.DataFrame(X_resampled, columns=feature_cols)
        df_balanced[target_col] = y_resampled
        
        # Store new distribution
        balanced_counts = df_balanced[target_col].value_counts().to_dict()
        logger.info("Balanced class distribution:")
        for attack_type, count in balanced_counts.items():
            logger.info(f"  {attack_type}: {count:,}")
        
        # Store balance info
        self.balance_info = {
            'original_total': len(df),
            'balanced_total': len(df_balanced),
            'original_distribution': original_counts,
            'balanced_distribution': balanced_counts,
            'samples_added': len(df_balanced) - len(df)
        }
        
        logger.info(f"✓ SMOTE complete: {len(df):,} → {len(df_balanced):,} samples "
                   f"(+{len(df_balanced) - len(df):,})")
        
        return df_balanced
    
    def visualize_balance(self, df_before, df_after, target_col='attack_type'):
        """
        Visualize class distribution before and after SMOTE
        
        Args:
            df_before: Original DataFrame
            df_after: Balanced DataFrame
            target_col: Target column name
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Before SMOTE
        counts_before = df_before[target_col].value_counts()
        axes[0].bar(counts_before.index, counts_before.values, 
                   color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.8)
        axes[0].set_xlabel('Attack Type', fontsize=12)
        axes[0].set_ylabel('Sample Count', fontsize=12)
        axes[0].set_title('Before SMOTE', fontsize=14, fontweight='bold')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(alpha=0.3, axis='y')
        
        # Add count labels
        for i, (attack, count) in enumerate(counts_before.items()):
            axes[0].text(i, count + max(counts_before.values)*0.01, 
                        f'{count:,}', ha='center', fontsize=10)
        
        # After SMOTE
        counts_after = df_after[target_col].value_counts()
        axes[1].bar(counts_after.index, counts_after.values, 
                   color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.8)
        axes[1].set_xlabel('Attack Type', fontsize=12)
        axes[1].set_ylabel('Sample Count', fontsize=12)
        axes[1].set_title('After SMOTE', fontsize=14, fontweight='bold')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].grid(alpha=0.3, axis='y')
        
        # Add count labels
        for i, (attack, count) in enumerate(counts_after.items()):
            axes[1].text(i, count + max(counts_after.values)*0.01, 
                        f'{count:,}', ha='center', fontsize=10)
        
        plt.tight_layout()
        
        output_path = Path('results/figures/smote_balance.png')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Visualization saved to {output_path}")
        
        plt.show()
    
    def save_balance_info(self, filepath='results/reports/smote_info.json'):
        """Save balancing information"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(self.balance_info, f, indent=2)
        
        logger.info(f"✓ Balance info saved to {filepath}")


# Test script
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    # Setup logging
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    
    print("\n" + "="*70)
    print("SMOTE CLASS BALANCING")
    print("="*70)
    
    try:
        # Initialize balancer
        balancer = SMOTEBalancer(sampling_strategy='auto', k_neighbors=5)
        
        # ===== Balance PCA training set =====
        print("\n" + "="*70)
        print("Balancing PCA Training Set")
        print("="*70)
        
        train_pca = pd.read_csv('data/processed/pca_train.csv')
        train_pca_balanced = balancer.fit_resample(train_pca)
        
        # Visualize
        balancer.visualize_balance(train_pca, train_pca_balanced)
        
        # Save balanced training set
        output_path = Path('data/processed/pca_train_balanced.csv')
        train_pca_balanced.to_csv(output_path, index=False)
        logger.info(f"✓ Balanced PCA training set saved to {output_path}")
        
        balancer.save_balance_info('results/reports/smote_pca_info.json')
        
        # ===== Balance SelectKBest training set =====
        print("\n" + "="*70)
        print("Balancing SelectKBest Training Set")
        print("="*70)
        
        balancer_kbest = SMOTEBalancer(sampling_strategy='auto', k_neighbors=5)
        
        train_kbest = pd.read_csv('data/processed/selected_train.csv')
        train_kbest_balanced = balancer_kbest.fit_resample(train_kbest)
        
        # Save balanced training set
        output_path = Path('data/processed/selected_train_balanced.csv')
        train_kbest_balanced.to_csv(output_path, index=False)
        logger.info(f"✓ Balanced SelectKBest training set saved to {output_path}")
        
        balancer_kbest.save_balance_info('results/reports/smote_selected_info.json')
        
        # ===== Summary =====
        print("\n" + "="*70)
        print("SMOTE SUMMARY")
        print("="*70)
        
        print(f"\n📊 PCA Dataset:")
        print(f"   Before: {len(train_pca):,} samples")
        print(f"   After:  {len(train_pca_balanced):,} samples")
        print(f"   Added:  {len(train_pca_balanced) - len(train_pca):,} synthetic samples")
        
        print(f"\n📊 SelectKBest Dataset:")
        print(f"   Before: {len(train_kbest):,} samples")
        print(f"   After:  {len(train_kbest_balanced):,} samples")
        print(f"   Added:  {len(train_kbest_balanced) - len(train_kbest):,} synthetic samples")
        
        print(f"\n📁 Output Files:")
        print(f"   • data/processed/pca_train_balanced.csv")
        print(f"   • data/processed/selected_train_balanced.csv")
        print(f"   • results/reports/smote_pca_info.json")
        print(f"   • results/reports/smote_selected_info.json")
        print(f"   • results/figures/smote_balance.png")
        
        print(f"\n✅ SMOTE balancing complete!")
        
        print(f"\n💡 Note:")
        print(f"   Validation and test sets are NOT balanced (kept original)")
        print(f"   Only training set is balanced with SMOTE")
        
    except FileNotFoundError as e:
        logger.error(f"❌ Error: Required file not found")
        print("\nPlease run data splitting first:")
        print("  python src/preprocessing/data_splitter.py")
    
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
