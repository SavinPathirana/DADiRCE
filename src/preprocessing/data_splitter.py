"""
Split dataset into train, validation, and test sets
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path
from loguru import logger
import json

class DataSplitter:
    """Split data with stratification"""
    
    def __init__(self, train_size=0.7, val_size=0.15, test_size=0.15, random_state=42):
        """
        Initialize splitter
        
        Args:
            train_size: Proportion for training (default: 0.7)
            val_size: Proportion for validation (default: 0.15)
            test_size: Proportion for testing (default: 0.15)
            random_state: Random seed for reproducibility
        """
        if not np.isclose(train_size + val_size + test_size, 1.0):
            raise ValueError("Split sizes must sum to 1.0")
        
        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size
        self.random_state = random_state
        
        logger.info(f"Initialized splitter: {train_size*100:.0f}% train, "
                   f"{val_size*100:.0f}% val, {test_size*100:.0f}% test")
    
    def split(self, df, target_col='attack_type', stratify=True):
        """
        Split dataset with stratification
        
        Args:
            df: DataFrame to split
            target_col: Target column name
            stratify: Whether to stratify by target
        
        Returns:
            train_df, val_df, test_df
        """
        logger.info(f"Splitting dataset of {len(df):,} samples...")
        
        # First split: train + val vs test
        if stratify:
            train_val_df, test_df = train_test_split(
                df,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=df[target_col]
            )
        else:
            train_val_df, test_df = train_test_split(
                df,
                test_size=self.test_size,
                random_state=self.random_state
            )
        
        # Second split: train vs val
        val_proportion = self.val_size / (self.train_size + self.val_size)
        
        if stratify:
            train_df, val_df = train_test_split(
                train_val_df,
                test_size=val_proportion,
                random_state=self.random_state,
                stratify=train_val_df[target_col]
            )
        else:
            train_df, val_df = train_test_split(
                train_val_df,
                test_size=val_proportion,
                random_state=self.random_state
            )
        
        # Log results
        logger.info(f"✓ Split complete:")
        logger.info(f"  Training:   {len(train_df):,} samples ({len(train_df)/len(df)*100:.1f}%)")
        logger.info(f"  Validation: {len(val_df):,} samples ({len(val_df)/len(df)*100:.1f}%)")
        logger.info(f"  Testing:    {len(test_df):,} samples ({len(test_df)/len(df)*100:.1f}%)")
        
        # Check stratification
        self._check_stratification(df, train_df, val_df, test_df, target_col)
        
        return train_df, val_df, test_df
    
    def _check_stratification(self, original_df, train_df, val_df, test_df, target_col):
        """Verify stratification worked correctly"""
        print(f"\n{'='*70}")
        print("STRATIFICATION CHECK")
        print(f"{'='*70}")
        
        for attack_type in original_df[target_col].unique():
            original_pct = (original_df[target_col] == attack_type).mean() * 100
            train_pct = (train_df[target_col] == attack_type).mean() * 100
            val_pct = (val_df[target_col] == attack_type).mean() * 100
            test_pct = (test_df[target_col] == attack_type).mean() * 100
            
            print(f"\n{attack_type}:")
            print(f"  Original:   {original_pct:5.2f}%")
            print(f"  Train:      {train_pct:5.2f}%")
            print(f"  Validation: {val_pct:5.2f}%")
            print(f"  Test:       {test_pct:5.2f}%")
    
    def save_splits(self, train_df, val_df, test_df, output_dir='data/processed', prefix=''):
        """
        Save split datasets to files
        
        Args:
            train_df, val_df, test_df: DataFrames to save
            output_dir: Directory to save to
            prefix: Prefix for filenames (e.g., 'pca_', 'selected_')
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save each split
        train_path = output_dir / f'{prefix}train.csv'
        val_path = output_dir / f'{prefix}val.csv'
        test_path = output_dir / f'{prefix}test.csv'
        
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        logger.info(f"✓ Saved splits to {output_dir}:")
        logger.info(f"  • {train_path.name}")
        logger.info(f"  • {val_path.name}")
        logger.info(f"  • {test_path.name}")
        
        # Save metadata
        metadata = {
            'train_size': self.train_size,
            'val_size': self.val_size,
            'test_size': self.test_size,
            'random_state': self.random_state,
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'test_samples': len(test_df),
            'total_samples': len(train_df) + len(val_df) + len(test_df),
            'train_distribution': train_df['attack_type'].value_counts().to_dict(),
            'val_distribution': val_df['attack_type'].value_counts().to_dict(),
            'test_distribution': test_df['attack_type'].value_counts().to_dict()
        }
        
        meta_path = output_dir / f'{prefix}split_info.json'
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"  • {meta_path.name}")
        
        return train_path, val_path, test_path


# Test script
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    # Setup logging
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    
    print("\n" + "="*70)
    print("DATA SPLITTING")
    print("="*70)
    
    try:
        # Initialize splitter
        splitter = DataSplitter(train_size=0.7, val_size=0.15, test_size=0.15)
        
        # ===== Split PCA dataset =====
        print("\n" + "="*70)
        print("Splitting PCA Dataset")
        print("="*70)
        
        df_pca = pd.read_csv('data/processed/pca_dataset.csv')
        train_pca, val_pca, test_pca = splitter.split(df_pca)
        
        splitter.save_splits(train_pca, val_pca, test_pca, 
                           output_dir='data/processed', prefix='pca_')
        
        # ===== Split SelectKBest dataset =====
        print("\n" + "="*70)
        print("Splitting SelectKBest Dataset")
        print("="*70)
        
        df_kbest = pd.read_csv('data/processed/selected_dataset.csv')
        train_kbest, val_kbest, test_kbest = splitter.split(df_kbest)
        
        splitter.save_splits(train_kbest, val_kbest, test_kbest, 
                           output_dir='data/processed', prefix='selected_')
        
        # ===== Summary =====
        print("\n" + "="*70)
        print("SPLIT SUMMARY")
        print("="*70)
        
        print(f"\n📁 Output Files:")
        print(f"   PCA Dataset:")
        print(f"     • data/processed/pca_train.csv ({len(train_pca):,} samples)")
        print(f"     • data/processed/pca_val.csv ({len(val_pca):,} samples)")
        print(f"     • data/processed/pca_test.csv ({len(test_pca):,} samples)")
        
        print(f"\n   SelectKBest Dataset:")
        print(f"     • data/processed/selected_train.csv ({len(train_kbest):,} samples)")
        print(f"     • data/processed/selected_val.csv ({len(val_kbest):,} samples)")
        print(f"     • data/processed/selected_test.csv ({len(test_kbest):,} samples)")
        
        print(f"\n✅ Data splitting complete!")
        
    except FileNotFoundError as e:
        logger.error(f"❌ Error: Required dataset not found")
        print("\nPlease run feature selection first:")
        print("  python src/preprocessing/feature_selector.py")
    
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
