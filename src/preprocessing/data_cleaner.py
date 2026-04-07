"""
Data cleaning module for CIC-DDoS2019 dataset
Handles missing values, infinities, duplicates, and data quality issues
"""
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger
import json

class DataCleaner:
    """Clean and validate DDoS dataset"""
    
    def __init__(self):
        self.cleaning_report = {
            'initial_shape': None,
            'final_shape': None,
            'duplicates_removed': 0,
            'missing_values_handled': {},
            'infinite_values_handled': {},
            'columns_dropped': [],
            'outliers_handled': 0
        }
    
    def fit(self, df):
        """Analyze data and prepare cleaning strategy"""
        logger.info("Analyzing dataset for cleaning...")
        
        self.cleaning_report['initial_shape'] = df.shape
        self.feature_columns = [col for col in df.columns 
                               if col not in ['attack_type', 'source_file', 'Label']]
        
        # Identify problematic columns
        self._analyze_missing(df)
        self._analyze_infinite(df)
        self._analyze_duplicates(df)
        
        return self
    
    def _analyze_missing(self, df):
        """Analyze missing values"""
        missing = df[self.feature_columns].isnull().sum()
        missing_pct = (missing / len(df)) * 100
        
        self.columns_with_missing = missing[missing > 0].index.tolist()
        
        logger.info(f"Columns with missing values: {len(self.columns_with_missing)}")
        for col in self.columns_with_missing[:10]:  # Show first 10
            logger.info(f"  {col}: {missing_pct[col]:.2f}%")
    
    def _analyze_infinite(self, df):
        """Analyze infinite values"""
        self.columns_with_inf = []
        
        for col in self.feature_columns:
            if df[col].dtype in ['float64', 'int64']:
                inf_count = np.isinf(df[col]).sum()
                if inf_count > 0:
                    self.columns_with_inf.append(col)
        
        logger.info(f"Columns with infinite values: {len(self.columns_with_inf)}")
    
    def _analyze_duplicates(self, df):
        """Analyze duplicate rows"""
        self.duplicate_count = df.duplicated().sum()
        logger.info(f"Duplicate rows found: {self.duplicate_count}")
    
    def transform(self, df):
        """Apply cleaning transformations"""
        logger.info("Starting data cleaning...")
        
        df_clean = df.copy()
        
        # Step 1: Remove duplicates
        df_clean = self._remove_duplicates(df_clean)
        
        # Step 2: Handle infinite values
        df_clean = self._handle_infinite(df_clean)
        
        # Step 3: Handle missing values
        df_clean = self._handle_missing(df_clean)
        
        # Step 4: Remove constant columns
        df_clean = self._remove_constant_columns(df_clean)
        
        # Step 5: Handle outliers (optional, conservative)
        df_clean = self._handle_outliers(df_clean)
        
        self.cleaning_report['final_shape'] = df_clean.shape
        
        logger.info("Data cleaning complete!")
        self._print_summary()
        
        return df_clean
    
    def _remove_duplicates(self, df):
        """Remove duplicate rows"""
        initial_len = len(df)
        df = df.drop_duplicates()
        removed = initial_len - len(df)
        
        self.cleaning_report['duplicates_removed'] = removed
        logger.info(f"Removed {removed:,} duplicate rows")
        
        return df
    
    def _handle_infinite(self, df):
        """Replace infinite values with NaN (will be handled later)"""
        inf_counts = {}
        
        for col in self.columns_with_inf:
            inf_mask = np.isinf(df[col])
            inf_count = inf_mask.sum()
            
            if inf_count > 0:
                df[col] = df[col].replace([np.inf, -np.inf], np.nan)
                inf_counts[col] = inf_count
        
        self.cleaning_report['infinite_values_handled'] = inf_counts
        total_inf = sum(inf_counts.values())
        logger.info(f"Replaced {total_inf:,} infinite values with NaN")
        
        return df
    
    def _handle_missing(self, df):
        """Handle missing values intelligently"""
        missing_counts = {}
        
        for col in self.feature_columns:
            missing_count = df[col].isnull().sum()
            
            if missing_count > 0:
                missing_pct = (missing_count / len(df)) * 100
                
                # Strategy based on percentage missing
                if missing_pct > 50:
                    # Drop column if >50% missing
                    df = df.drop(columns=[col])
                    self.cleaning_report['columns_dropped'].append(col)
                    logger.warning(f"Dropped column {col} ({missing_pct:.1f}% missing)")
                
                elif missing_pct > 10:
                    # Use median for 10-50% missing
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    missing_counts[col] = missing_count
                    logger.info(f"Filled {col} with median ({missing_count:,} values)")
                
                else:
                    # Use mean for <10% missing
                    mean_val = df[col].mean()
                    df[col] = df[col].fillna(mean_val)
                    missing_counts[col] = missing_count
                    logger.info(f"Filled {col} with mean ({missing_count:,} values)")
        
        self.cleaning_report['missing_values_handled'] = missing_counts
        
        return df
    
    def _remove_constant_columns(self, df):
        """Remove columns with zero variance (constant values)"""
        constant_cols = []
        
        for col in [c for c in df.columns if c not in ['attack_type', 'source_file', 'Label']]:
            if df[col].nunique() <= 1:
                constant_cols.append(col)
        
        if constant_cols:
            df = df.drop(columns=constant_cols)
            self.cleaning_report['columns_dropped'].extend(constant_cols)
            logger.info(f"Removed {len(constant_cols)} constant columns")
        
        return df
    
    def _handle_outliers(self, df, method='clip', threshold=5):
        """
        Handle extreme outliers conservatively
        
        Args:
            method: 'clip' or 'remove'
            threshold: Number of standard deviations
        """
        outlier_count = 0
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols 
                       if col not in ['attack_type', 'source_file', 'Label']]
        
        for col in numeric_cols:
            mean = df[col].mean()
            std = df[col].std()
            
            if std == 0:  # Skip if no variance
                continue
            
            # Define outlier bounds (conservative: ±5 std)
            lower_bound = mean - threshold * std
            upper_bound = mean + threshold * std
            
            # Count outliers
            outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            
            if outliers > 0:
                if method == 'clip':
                    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
                    outlier_count += outliers
        
        self.cleaning_report['outliers_handled'] = outlier_count
        
        if outlier_count > 0:
            logger.info(f"Clipped {outlier_count:,} outlier values")
        
        return df
    
    def _print_summary(self):
        """Print cleaning summary"""
        print("\n" + "="*70)
        print("DATA CLEANING SUMMARY")
        print("="*70)
        
        report = self.cleaning_report
        
        print(f"\n📊 Shape Changes:")
        print(f"   Initial: {report['initial_shape']}")
        print(f"   Final:   {report['final_shape']}")
        print(f"   Rows removed: {report['initial_shape'][0] - report['final_shape'][0]:,}")
        print(f"   Columns removed: {report['initial_shape'][1] - report['final_shape'][1]}")
        
        print(f"\n🔧 Cleaning Actions:")
        print(f"   Duplicates removed: {report['duplicates_removed']:,}")
        print(f"   Infinite values handled: {sum(report['infinite_values_handled'].values()):,}")
        print(f"   Missing values filled: {sum(report['missing_values_handled'].values()):,}")
        print(f"   Outliers clipped: {report['outliers_handled']:,}")
        print(f"   Columns dropped: {len(report['columns_dropped'])}")
        
        if report['columns_dropped']:
            print(f"\n📋 Dropped Columns ({len(report['columns_dropped'])}):")
            for col in report['columns_dropped'][:10]:
                print(f"   • {col}")
            if len(report['columns_dropped']) > 10:
                print(f"   ... and {len(report['columns_dropped']) - 10} more")
        
        print("\n" + "="*70)
    
    def save_report(self, filepath='results/reports/cleaning_report.json'):
        """Save cleaning report to file"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(self.cleaning_report, f, indent=2, default=str)
        
        logger.info(f"Cleaning report saved to {filepath}")
    
    def fit_transform(self, df):
        """Convenience method: fit and transform in one step"""
        self.fit(df)
        return self.transform(df)


# Test script
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    # Setup logging
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")
    logger.add("logs/data_cleaning.log", rotation="10 MB")
    
    try:
        # Load sample dataset
        logger.info("Loading sample dataset...")
        df = pd.read_csv(r'C:\Users\savin\OneDrive\Documents\FYP\DADiRCE\src\utils\data\processed\sample_dataset.csv')
        logger.info(f"Loaded {len(df):,} samples with {len(df.columns)} columns")
        
        # Initialize cleaner
        cleaner = DataCleaner()
        
        # Clean data
        df_clean = cleaner.fit_transform(df)
        
        # Save cleaned data
        output_path = Path(r'C:\Users\savin\OneDrive\Documents\FYP\DADiRCE\data\processed\cleaned_dataset.csv')
        df_clean.to_csv(output_path, index=False)
        logger.info(f"Cleaned dataset saved to {output_path}")
        
        # Save report
        cleaner.save_report()
        
        # Show sample
        print("\n" + "="*70)
        print("CLEANED DATA PREVIEW")
        print("="*70)
        print(df_clean.head())
        
        print(f"\n✅ Data cleaning complete!")
        print(f"   Clean dataset: {output_path}")
        print(f"   Cleaning report: results/reports/cleaning_report.json")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
