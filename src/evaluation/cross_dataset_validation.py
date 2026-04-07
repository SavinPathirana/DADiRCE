"""
DADiRCE: Cross-Dataset Validation System
Tests all 15 models on CICIDS2017 and NSL-KDD datasets
Implements both multi-class mapping and binary classification strategies
"""

import joblib
import pandas as pd
import numpy as np
import pickle
import json
import os
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import tensorflow as tf

# Timing
import time

class CrossDatasetValidator:
    """Validates DADiRCE models across multiple datasets"""
    
    def __init__(self, base_path='DADiRCE'):
        self.base_path = Path(base_path)
        self.results_path = self.base_path / 'results' / 'cross_dataset_validation'
        self.results_path.mkdir(parents=True, exist_ok=True)
        
        # Model paths
        self.models_path = self.base_path / 'src' / 'preprocessing' / 'models'
        self.scaler = None
        self.label_encoder = None
        
        # Feature names from SelectKBest (30 features)
        self.selected_features = None
        
        # Results storage
        self.validation_results = []
        
    def load_preprocessing_artifacts(self):
        """Load scaler and label encoder from training"""
        print("\n" + "="*80)
        print("LOADING PREPROCESSING ARTIFACTS")
        print("="*80)
        
        # Load scaler
        scaler_path = self.models_path / 'scaler.pkl'
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
            print(f"✓ Loaded scaler from {scaler_path}")
        else:
            print(f"✗ Scaler not found at {scaler_path}")
            return False
        
        # Load label encoder (auto-detect)
        encoder_candidates = list(self.models_path.glob('*label*encoder*.pkl'))

        # Also search fallback locations
        encoder_candidates += list((self.base_path / 'results').rglob('*label*encoder*.pkl'))
        if not encoder_candidates:
            print("✗ No label encoder file found")
            return False
        
        encoder_path = encoder_candidates[0]
        self.label_encoder = joblib.load(encoder_path)

        print(f"✓ Loaded label encoder from {encoder_path}")
        print(f"  Classes: {self.label_encoder.classes_}")
        
        # Load selected feature names
        selected_train_path = self.base_path / 'src' / 'preprocessing' / 'data' / 'processed' / 'selected_train.csv'
        if selected_train_path.exists():
            df = pd.read_csv(selected_train_path, nrows=1)
            self.selected_features = [col for col in df.columns if col != 'Label']
            print(f"✓ Loaded {len(self.selected_features)} selected features")
        else:
            print(f"✗ Selected features not found at {selected_train_path}")
            return False
        
        return True
    
    def analyze_cicids2017(self):
        """Analyze CICIDS2017 dataset structure and attack types"""
        print("\n" + "="*80)
        print("ANALYZING CICIDS2017 DATASET")
        print("="*80)
        
        cicids_path = self.base_path / 'data' / 'raw' / 'CICIDS2017'
        
        if not cicids_path.exists():
            print(f"✗ CICIDS2017 directory not found: {cicids_path}")
            return None
        
        # Find CSV files
        csv_files = list(cicids_path.glob('**/*.csv'))
        print(f"Found {len(csv_files)} CSV files")
        
        if not csv_files:
            print("✗ No CSV files found in CICIDS2017 directory")
            return None
        
        # Load and analyze first file to understand structure
        print(f"\nAnalyzing: {csv_files[0].name}")
        df_sample = pd.read_csv(csv_files[0], nrows=1000)
        
        print(f"\nDataset shape: {df_sample.shape}")
        print(f"Columns: {list(df_sample.columns)}")
        
        # Find label column (usually 'Label' or ' Label')
        label_cols = [col for col in df_sample.columns if 'label' in col.lower()]
        if label_cols:
            label_col = label_cols[0]
            print(f"\nLabel column: '{label_col}'")
            print(f"Unique labels: {df_sample[label_col].unique()}")
        
        return {
            'path': cicids_path,
            'files': csv_files,
            'sample_df': df_sample,
            'label_column': label_col if label_cols else None
        }
    
    def analyze_nslkdd(self):
        """Analyze NSL-KDD dataset structure"""
        print("\n" + "="*80)
        print("ANALYZING NSL-KDD DATASET")
        print("="*80)
        
        nslkdd_path = self.base_path / 'data' / 'raw' / 'NSL-KDD'
        
        if not nslkdd_path.exists():
            print(f"✗ NSL-KDD directory not found: {nslkdd_path}")
            return None
        
        # NSL-KDD typically has train and test files
        train_files = list(nslkdd_path.glob('*train*.txt')) + list(nslkdd_path.glob('*train*.csv'))
        test_files = list(nslkdd_path.glob('*test*.txt')) + list(nslkdd_path.glob('*test*.csv'))
        
        print(f"Found {len(train_files)} training files")
        print(f"Found {len(test_files)} test files")
        
        if not train_files:
            print("✗ No training files found in NSL-KDD directory")
            return None
        
        # NSL-KDD column names (standard)
        nslkdd_columns = [
            'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
            'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
            'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
            'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
            'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
            'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
            'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
            'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
            'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
            'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
        ]
        
        # Load sample
        df_sample = pd.read_csv(train_files[0], names=nslkdd_columns, nrows=1000)
        
        print(f"\nDataset shape: {df_sample.shape}")
        print(f"Unique labels: {df_sample['label'].unique()}")
        
        return {
            'path': nslkdd_path,
            'train_files': train_files,
            'test_files': test_files,
            'sample_df': df_sample,
            'columns': nslkdd_columns
        }
    
    def create_attack_mapping_cicids2017(self):
        """Create mapping from CICIDS2017 attacks to 3-class system"""
        print("\n" + "="*80)
        print("CREATING CICIDS2017 ATTACK MAPPING")
        print("="*80)
        
        # Mapping based on attack characteristics
        mapping = {
            # TCP-based attacks
            'DDoS': 'TCP_SYN',  # Most DDoS in CICIDS2017 are TCP-based
            'DoS Hulk': 'TCP_SYN',
            'DoS GoldenEye': 'TCP_SYN',
            
            # Application layer attacks
            'DoS Slowloris': 'APPLICATION',
            'DoS slowhttptest': 'APPLICATION',
            'Heartbleed': 'APPLICATION',
            
            # UDP/ICMP attacks (if present)
            'PortScan': 'UDP',  # Often uses UDP
            'Bot': 'APPLICATION',
            
            # Benign
            'BENIGN': 'BENIGN'
        }
        
        print("Attack Type Mapping:")
        for original, mapped in mapping.items():
            print(f"  {original:25s} → {mapped}")
        
        return mapping
    
    def create_attack_mapping_nslkdd(self):
        """Create mapping from NSL-KDD attacks to binary classification"""
        print("\n" + "="*80)
        print("CREATING NSL-KDD ATTACK MAPPING")
        print("="*80)
        
        # NSL-KDD DoS attacks
        dos_attacks = ['neptune', 'smurf', 'pod', 'teardrop', 'land', 'back']
        
        mapping = {
            'normal': 'BENIGN',
        }
        
        # Map all DoS attacks to ATTACK
        for attack in dos_attacks:
            mapping[attack] = 'ATTACK'
        
        print("Attack Type Mapping (Binary):")
        for original, mapped in mapping.items():
            print(f"  {original:25s} → {mapped}")
        
        return mapping
    
    def map_features(self, df, dataset_name):
        """Map dataset features to selected 30 features"""
        print(f"\n{'='*80}")
        print(f"FEATURE MAPPING FOR {dataset_name}")
        print(f"{'='*80}")
        
        # Normalize column names (remove spaces, lowercase)
        df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
        
        # Create feature mapping dictionary
        feature_map = {}
        missing_features = []
        
        for selected_feature in self.selected_features:
            norm_feature = selected_feature.lower().strip().replace(' ', '_')
            
            # Try exact match first
            if norm_feature in df.columns:
                feature_map[selected_feature] = norm_feature
            else:
                # Try partial match
                matches = [col for col in df.columns if norm_feature in col or col in norm_feature]
                if matches:
                    feature_map[selected_feature] = matches[0]
                else:
                    missing_features.append(selected_feature)
        
        print(f"✓ Mapped {len(feature_map)}/{len(self.selected_features)} features")
        
        if missing_features:
            print(f"✗ Missing {len(missing_features)} features:")
            for feat in missing_features[:10]:
                print(f"    - {feat}")
            if len(missing_features) > 10:
                print(f"    ... and {len(missing_features) - 10} more")
        
        return feature_map, missing_features
    
    def load_all_models(self):
        """Load all trained models with correct paths"""
        print("\n" + "="*80)
        print("LOADING ALL MODELS")
        print("="*80)
        
        models = {}
        
        # ==== Traditional ML models (6) ====
        # Located in: results/baseline_selected/models/
        baseline_path = self.base_path / 'results' / 'baseline_selected' / 'models'
        
        # Model name mappings (file name -> display name)
        traditional_models = {
            'decision_tree.pkl': 'decision_tree',
            'gradient_boosting.pkl': 'gradient_boosting', 
            'random_forest.pkl': 'random_forest',
            'k-nearest_neighbors.pkl': 'knn',
            'svm.pkl': 'svm',
            'naive_bayes.pkl': 'naive_bayes'
        }
        
        for file_name, model_name in traditional_models.items():
            model_file = baseline_path / file_name
            if model_file.exists():
                try:
                    models[model_name] = joblib.load(model_file)
                    print(f"[OK] Loaded {model_name} from {file_name}")
                except Exception as e:
                    print(f"[!!] Error loading {model_name}: {e}")
            else:
                print(f"[--] Not found: {model_file}")
        
        # ==== CNN models (3) ====
        # Located in: models/cnn_*/cnn_*.keras
        cnn_variants = ['ultra_light', 'standard', 'enhanced']
        cnn_base_path = self.base_path / 'models'
        
        for variant in cnn_variants:
            model_file = cnn_base_path / f'cnn_{variant}' / f'cnn_{variant}.keras'
            if model_file.exists():
                models[f'cnn_{variant}'] = tf.keras.models.load_model(model_file)
                print(f"[OK] Loaded cnn_{variant}")
            else:
                # Try alternative location
                alt_file = self.models_path / f'cnn_{variant}.keras'
                if alt_file.exists():
                    models[f'cnn_{variant}'] = tf.keras.models.load_model(alt_file)
                    print(f"[OK] Loaded cnn_{variant} (alt location)")
                else:
                    print(f"[--] Not found: cnn_{variant}")
        
        # ==== Compressed CNN models (3) - TFLite ====
        # Located in: models/compressed/
        compressed_path = cnn_base_path / 'compressed'
        for variant in cnn_variants:
            model_file = compressed_path / f'cnn_{variant}_quantized_int8.tflite'
            if model_file.exists():
                interpreter = tf.lite.Interpreter(model_path=str(model_file))
                interpreter.allocate_tensors()
                models[f'cnn_{variant}_compressed'] = interpreter
                print(f"[OK] Loaded cnn_{variant}_compressed (TFLite)")
            else:
                print(f"[--] Not found: cnn_{variant}_compressed")
        
        # ==== Hybrid models (3) ====
        # These may be combinations of already-loaded models
        # Check for saved hybrid model files
        hybrid_path = cnn_base_path / 'hybrid'
        if not hybrid_path.exists():
            hybrid_path = self.base_path / 'results' / 'hybrid'
        
        hybrid_models_config = {
            'hybrid_cnn_rf': ['cnn_rf', 'cnn_rf_model.pkl', 'hybrid_cnn_rf.pkl'],
            'hybrid_voting': ['voting', 'voting_model.pkl', 'hybrid_voting.pkl'],
            'hybrid_cascade': ['cascade', 'cascade_model.pkl', 'hybrid_cascade.pkl']
        }
        
        for model_name, file_variants in hybrid_models_config.items():
            loaded = False
            for file_name in file_variants:
                model_file = hybrid_path / file_name
                if model_file.exists():
                    with open(model_file, 'rb') as f:
                        models[model_name] = pickle.load(f)
                    print(f"[OK] Loaded {model_name}")
                    loaded = True
                    break
            if not loaded:
                # Create hybrid from components if available
                if model_name == 'hybrid_cnn_rf' and 'random_forest' in models and 'cnn_standard' in models:
                    print(f"[**] {model_name} will use RF + CNN components")
                    models[model_name] = {'rf': models['random_forest'], 'cnn': models['cnn_standard']}
                elif model_name == 'hybrid_cascade' and 'decision_tree' in models and 'cnn_standard' in models:
                    print(f"[**] {model_name} will use DT + CNN components")
                    models[model_name] = {'dt': models['decision_tree'], 'cnn': models['cnn_standard']}
                elif model_name == 'hybrid_voting' and 'random_forest' in models and 'decision_tree' in models:
                    print(f"[**] {model_name} will use RF + DT + CNN components")
                    models[model_name] = {
                        'rf': models['random_forest'], 
                        'dt': models['decision_tree'],
                        'cnn': models.get('cnn_standard')
                    }
                else:
                    print(f"[--] Not found: {model_name}")
        
        total = len([m for m in models.values() if m is not None])
        print(f"\n[OK] Successfully loaded {total} models")
        return models
    
    def predict_with_model(self, model, model_name, X):
        """Make predictions with any model type"""
        
        if 'compressed' in model_name:
            # TFLite inference
            input_details = model.get_input_details()
            output_details = model.get_output_details()
            
            predictions = []
            for sample in X:
                model.set_tensor(input_details[0]['index'], 
                               np.array([sample], dtype=np.float32))
                model.invoke()
                output = model.get_tensor(output_details[0]['index'])
                predictions.append(np.argmax(output[0]))
            
            return np.array(predictions)
        
        elif 'cnn_' in model_name and 'compressed' not in model_name and 'hybrid' not in model_name:
            # Keras CNN
            predictions = model.predict(X, verbose=0)
            return np.argmax(predictions, axis=1)
        
        elif isinstance(model, dict):
            # Hybrid model stored as dict of components
            predictions_list = []
            
            # Get predictions from each component
            for comp_name, comp_model in model.items():
                if comp_model is None:
                    continue
                if hasattr(comp_model, 'predict'):
                    if 'cnn' in comp_name:
                        # CNN needs special handling
                        pred = comp_model.predict(X, verbose=0)
                        predictions_list.append(np.argmax(pred, axis=1))
                    else:
                        predictions_list.append(comp_model.predict(X))
            
            if not predictions_list:
                raise ValueError(f"No valid predictions from hybrid model components")
            
            # Majority voting
            predictions_array = np.array(predictions_list)
            final_predictions = []
            for i in range(predictions_array.shape[1]):
                votes = predictions_array[:, i]
                final_predictions.append(np.bincount(votes.astype(int)).argmax())
            
            return np.array(final_predictions)
        
        else:
            # Traditional ML models
            return model.predict(X)
    
    def evaluate_model_on_dataset(self, model, model_name, X, y_true, class_names):
        """Evaluate single model on dataset"""
        
        start_time = time.time()
        
        try:
            # Make predictions
            y_pred = self.predict_with_model(model, model_name, X)
            
            inference_time = (time.time() - start_time) / len(X) * 1000  # ms per sample
            
            # Calculate metrics
            accuracy = accuracy_score(y_true, y_pred)
            
            # Handle binary vs multi-class
            average = 'binary' if len(class_names) == 2 else 'weighted'
            
            precision = precision_score(y_true, y_pred, average=average, zero_division=0)
            recall = recall_score(y_true, y_pred, average=average, zero_division=0)
            f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
            
            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            
            return {
                'model': model_name,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'inference_time_ms': inference_time,
                'confusion_matrix': cm.tolist(),
                'predictions': y_pred.tolist()[:100],  # Save first 100 predictions
                'status': 'success'
            }
        
        except Exception as e:
            print(f"✗ Error with {model_name}: {str(e)}")
            return {
                'model': model_name,
                'status': 'failed',
                'error': str(e)
            }
    
    def run_validation(self):
        """Main validation pipeline"""
        print("\n" + "="*80)
        print("CROSS-DATASET VALIDATION - ALL 15 MODELS")
        print("="*80)
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Step 1: Load preprocessing artifacts
        if not self.load_preprocessing_artifacts():
            print("\n✗ Failed to load preprocessing artifacts. Cannot continue.")
            return
        
        # Step 2: Analyze datasets
        cicids_info = self.analyze_cicids2017()
        nslkdd_info = self.analyze_nslkdd()
        
        # Step 3: Load all models
        models = self.load_all_models()
        
        if not models:
            print("\n✗ No models loaded. Cannot continue.")
            return
        
        # Step 4: Create attack mappings
        cicids_mapping = self.create_attack_mapping_cicids2017()
        nslkdd_mapping = self.create_attack_mapping_nslkdd()
        
        print("\n" + "="*80)
        print("VALIDATION COMPLETE - FRAMEWORK READY")
        print("="*80)
        print(f"✓ Loaded {len(models)} models")
        print(f"✓ CICIDS2017 ready: {len(cicids_info['files']) if cicids_info else 0} files")
        print(f"✓ NSL-KDD ready: {len(nslkdd_info['train_files']) if nslkdd_info else 0} files")
        print("\nNext steps:")
        print("1. Process CICIDS2017 with multi-class mapping")
        print("2. Process NSL-KDD with binary classification")
        print("3. Test all 15 models on both datasets")
        print("4. Generate comparison reports")
        
        return {
            'models': models,
            'cicids_info': cicids_info,
            'nslkdd_info': nslkdd_info,
            'cicids_mapping': cicids_mapping,
            'nslkdd_mapping': nslkdd_mapping
        }

def main():
    """Main execution"""
    print("="*80)
    print("DADiRCE: CROSS-DATASET VALIDATION SYSTEM")
    print("Testing all 15 models on CICIDS2017 and NSL-KDD")
    print("="*80)
    
    # Initialize validator
    validator = CrossDatasetValidator(base_path='.')
    
    # Run validation framework
    results = validator.run_validation()
    
    if results:
        print("\n✓ Validation framework initialized successfully!")
        print("\nTo continue, run the dataset processing and evaluation scripts.")
    else:
        print("\n✗ Validation framework initialization failed.")
        print("Please check:")
        print("  1. CICIDS2017 dataset is in: DADiRCE/data/raw/CICIDS2017/")
        print("  2. NSL-KDD dataset is in: DADiRCE/data/raw/NSL-KDD/")
        print("  3. Trained models exist in: DADiRCE/models/")
        print("  4. Preprocessing artifacts exist: scaler.pkl, label_encoder.pkl")

if __name__ == "__main__":
    main()
