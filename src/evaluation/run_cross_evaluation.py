"""
DADiRCE: Complete Cross-Dataset Evaluation
Processes CICIDS2017 and NSL-KDD datasets and evaluates all models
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

import time


class DatasetProcessor:
    """Processes external datasets for cross-validation"""
    
    def __init__(self, base_path='.'):
        self.base_path = Path(base_path)
        self.preprocessing_path = self.base_path / 'src' / 'preprocessing'
        
        # Load label encoder only (scaler won't work due to feature count mismatch)
        self.label_encoder = joblib.load(self.preprocessing_path / 'models' / 'label_encoder.pkl')
        
        # Load selected features - models expect exactly 30 features
        selected_train_path = self.preprocessing_path / 'data' / 'processed' / 'selected_train.csv'
        df = pd.read_csv(selected_train_path, nrows=1)
        
        # Get feature columns (exclude Label and any index columns)
        all_cols = [col for col in df.columns if col not in ['Label', 'label', 'Unnamed: 0']]
        
        # Models were trained on 30 features - use only first 30
        self.selected_features = all_cols[:30]
        self.num_features = 30  # Fixed based on model architecture
        
        print(f"[OK] Loaded label encoder")
        print(f"[OK] Training classes: {list(self.label_encoder.classes_)}")
        print(f"[OK] Using {len(self.selected_features)} features (models expect {self.num_features})")
    
    def normalize_column_names(self, df):
        """Normalize column names for matching"""
        df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
        return df
    
    def process_cicids2017(self, sample_size=5000):
        """Process CICIDS2017 dataset"""
        print("\n" + "="*70)
        print("PROCESSING CICIDS2017 DATASET")
        print("="*70)
        
        cicids_path = self.base_path / 'data' / 'raw' / 'CICIDS2017'
        
        if not cicids_path.exists():
            print(f"[!!] CICIDS2017 not found at {cicids_path}")
            return None, None
        
        # Attack type mapping to our 3 classes + BENIGN
        attack_mapping = {
            'benign': 'BENIGN',
            'ddos': 'TCP_SYN',
            'dos hulk': 'TCP_SYN',
            'dos goldeneye': 'TCP_SYN',
            'dos slowloris': 'APPLICATION',
            'dos slowhttptest': 'APPLICATION',
            'heartbleed': 'APPLICATION',
            'portscan': 'UDP',
            'bot': 'APPLICATION',
            'infiltration': 'APPLICATION',
            'web attack': 'APPLICATION',
            'web attack – brute force': 'APPLICATION',
            'web attack – xss': 'APPLICATION',
            'web attack – sql injection': 'APPLICATION',
            'ftp-patator': 'APPLICATION',
            'ssh-patator': 'APPLICATION',
        }
        
        # Load all CSV files
        csv_files = list(cicids_path.glob('**/*.csv'))
        print(f"[OK] Found {len(csv_files)} CSV files")
        
        all_data = []
        for csv_file in csv_files:
            print(f"  Processing: {csv_file.name}...")
            df = pd.read_csv(csv_file, low_memory=False)
            
            # Only take a sample from each file
            if len(df) > sample_size // len(csv_files):
                df = df.sample(n=sample_size // len(csv_files), random_state=42)
            
            all_data.append(df)
        
        df = pd.concat(all_data, ignore_index=True)
        print(f"[OK] Combined dataset: {df.shape}")
        
        # Normalize column names
        df = self.normalize_column_names(df)
        
        # Find label column
        label_col = None
        for col in df.columns:
            if 'label' in col:
                label_col = col
                break
        
        if label_col is None:
            print("[!!] No label column found")
            return None, None
        
        print(f"[OK] Label column: {label_col}")
        print(f"[OK] Unique labels: {df[label_col].unique()[:10]}...")
        
        # Map labels
        df['mapped_label'] = df[label_col].str.lower().str.strip().map(
            lambda x: next((v for k, v in attack_mapping.items() if k in x.lower()), 'APPLICATION')
        )
        
        # Filter to only labels our model knows (exclude BENIGN which we don't train on, or include if present)
        valid_labels = list(self.label_encoder.classes_)
        print(f"[OK] Valid labels from training: {valid_labels}")
        
        # Keep samples with valid labels or map to closest
        df = df[df['mapped_label'].isin(valid_labels)]
        print(f"[OK] Filtered to valid labels: {df.shape}")
        
        if len(df) == 0:
            print("[!!] No valid samples after filtering")
            return None, None
        
        # Feature matching
        X, y = self._extract_features(df, 'mapped_label')
        
        return X, y
    
    def process_nslkdd(self, sample_size=5000):
        """Process NSL-KDD dataset"""
        print("\n" + "="*70)
        print("PROCESSING NSL-KDD DATASET")
        print("="*70)
        
        nslkdd_path = self.base_path / 'data' / 'raw' / 'NSL-KDD'
        
        if not nslkdd_path.exists():
            print(f"[!!] NSL-KDD not found at {nslkdd_path}")
            return None, None
        
        # NSL-KDD column names
        columns = [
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
        
        # DoS attack mapping
        dos_attacks = ['neptune', 'smurf', 'pod', 'teardrop', 'land', 'back', 'apache2', 'udpstorm', 'processtable', 'mailbomb']
        
        attack_mapping = {'normal': 'UDP'}  # Map normal to one class for testing
        for attack in dos_attacks:
            attack_mapping[attack] = 'TCP_SYN'  # Map DoS to TCP_SYN
        
        # Load test file
        test_files = list(nslkdd_path.glob('*test*.txt')) + list(nslkdd_path.glob('*test*.csv'))
        if not test_files:
            test_files = list(nslkdd_path.glob('*Test*.txt')) + list(nslkdd_path.glob('*Test*.csv'))
        
        if not test_files:
            print("[!!] No test files found")
            return None, None
        
        print(f"[OK] Loading: {test_files[0].name}")
        
        # Try to load with column names
        try:
            df = pd.read_csv(test_files[0], names=columns, header=None)
        except:
            df = pd.read_csv(test_files[0])
        
        print(f"[OK] Dataset shape: {df.shape}")
        
        # Sample if needed
        if len(df) > sample_size:
            df = df.sample(n=sample_size, random_state=42)
        
        # Find label column
        label_col = 'label' if 'label' in df.columns else df.columns[-2]
        
        print(f"[OK] Unique labels: {df[label_col].unique()[:10]}...")
        
        # Map labels
        df['mapped_label'] = df[label_col].str.lower().str.strip().map(
            lambda x: attack_mapping.get(x, 'APPLICATION')
        )
        
        # Filter to valid labels
        valid_labels = list(self.label_encoder.classes_)
        df = df[df['mapped_label'].isin(valid_labels)]
        print(f"[OK] Filtered to valid labels: {df.shape}")
        
        if len(df) == 0:
            print("[!!] No valid samples after filtering")
            return None, None
        
        # Feature extraction (NSL-KDD has different features, use what we can)
        X, y = self._extract_features_nslkdd(df, 'mapped_label')
        
        return X, y
    
    def _extract_features(self, df, label_col):
        """Extract and align features - ensures exactly 30 features for model compatibility"""
        feature_data = []
        matched_count = 0
        
        for feat in self.selected_features[:self.num_features]:  # Use exactly num_features
            norm_feat = feat.lower().strip().replace(' ', '_')
            
            # Try exact match
            if norm_feat in df.columns:
                matched_count += 1
                feature_data.append(df[norm_feat].values)
            else:
                # Try partial match
                matches = [col for col in df.columns if norm_feat in col or col in norm_feat]
                if matches:
                    matched_count += 1
                    feature_data.append(df[matches[0]].values)
                else:
                    # Use zeros for missing features
                    feature_data.append(np.zeros(len(df)))
        
        # Ensure we have exactly num_features columns
        while len(feature_data) < self.num_features:
            feature_data.append(np.zeros(len(df)))
        
        print(f"[OK] Matched {matched_count}/{self.num_features} features")
        
        X = np.column_stack(feature_data[:self.num_features])  # Take exactly num_features
        
        # Handle non-numeric values
        X = pd.DataFrame(X).apply(pd.to_numeric, errors='coerce').fillna(0).values
        
        # Handle inf values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Scale features with a fresh scaler
        fresh_scaler = StandardScaler()
        X = fresh_scaler.fit_transform(X)
        
        # Encode labels
        y = self.label_encoder.transform(df[label_col].values)
        
        print(f"[OK] Final X shape: {X.shape}, y shape: {y.shape}")
        print(f"[OK] Label distribution: {np.bincount(y)}")
        
        return X, y
    
    def _extract_features_nslkdd(self, df, label_col):
        """Extract features from NSL-KDD (different feature set)"""
        # NSL-KDD has mostly different features, so we'll use a subset
        # and pad with zeros for missing ones
        
        # Try to use numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if label_col in numeric_cols:
            numeric_cols.remove(label_col)
        if 'difficulty' in numeric_cols:
            numeric_cols.remove('difficulty')
        
        print(f"[OK] Using {len(numeric_cols)} numeric features from NSL-KDD")
        
        # Pad or truncate to match expected feature count (30)
        X = df[numeric_cols].values
        
        if X.shape[1] < self.num_features:
            # Pad with zeros
            padding = np.zeros((X.shape[0], self.num_features - X.shape[1]))
            X = np.hstack([X, padding])
        elif X.shape[1] > self.num_features:
            # Truncate
            X = X[:, :self.num_features]
        
        # Handle non-numeric and inf values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Scale with fresh scaler
        fresh_scaler = StandardScaler()
        X = fresh_scaler.fit_transform(X)
        
        # Encode labels
        y = self.label_encoder.transform(df[label_col].values)
        
        print(f"[OK] Final X shape: {X.shape}, y shape: {y.shape}")
        print(f"[OK] Label distribution: {np.bincount(y)}")
        
        return X, y


class ModelEvaluator:
    """Evaluates all models on processed datasets"""
    
    def __init__(self, base_path='.'):
        self.base_path = Path(base_path)
        self.results = {}
        self.label_encoder = joblib.load(
            self.base_path / 'src' / 'preprocessing' / 'models' / 'label_encoder.pkl'
        )
    
    def load_models(self):
        """Load all available models"""
        print("\n" + "="*70)
        print("LOADING MODELS")
        print("="*70)
        
        models = {}
        
        # Baseline models
        baseline_path = self.base_path / 'results' / 'baseline_selected' / 'models'
        baseline_files = {
            'decision_tree.pkl': 'Decision Tree',
            'random_forest.pkl': 'Random Forest',
            'k-nearest_neighbors.pkl': 'KNN',
            'svm.pkl': 'SVM',
            'naive_bayes.pkl': 'Naive Bayes',
            'gradient_boosting.pkl': 'Gradient Boosting'
        }
        
        for file, name in baseline_files.items():
            path = baseline_path / file
            if path.exists():
                try:
                    models[name] = {'model': joblib.load(path), 'type': 'sklearn'}
                    print(f"[OK] {name}")
                except Exception as e:
                    print(f"[!!] {name}: {e}")
        
        # CNN models
        cnn_path = self.base_path / 'models'
        for variant in ['ultra_light', 'standard', 'enhanced']:
            path = cnn_path / f'cnn_{variant}' / f'cnn_{variant}.keras'
            if path.exists():
                models[f'CNN {variant.title()}'] = {
                    'model': tf.keras.models.load_model(path),
                    'type': 'keras'
                }
                print(f"[OK] CNN {variant.title()}")
        
        # TFLite models
        compressed_path = cnn_path / 'compressed'
        for variant in ['ultra_light', 'standard', 'enhanced']:
            path = compressed_path / f'cnn_{variant}_quantized_int8.tflite'
            if path.exists():
                interpreter = tf.lite.Interpreter(model_path=str(path))
                interpreter.allocate_tensors()
                models[f'CNN {variant.title()} (TFLite)'] = {
                    'model': interpreter,
                    'type': 'tflite'
                }
                print(f"[OK] CNN {variant.title()} (TFLite)")
        
        print(f"\n[OK] Loaded {len(models)} models")
        return models
    
    def predict(self, model_info, X):
        """Make predictions with any model type"""
        model = model_info['model']
        model_type = model_info['type']
        
        if model_type == 'sklearn':
            preds = model.predict(X)
            # Convert string predictions to numeric if needed
            if isinstance(preds[0], str):
                preds = self.label_encoder.transform(preds)
            return preds
        
        elif model_type == 'keras':
            preds = model.predict(X, verbose=0)
            return np.argmax(preds, axis=1)
        
        elif model_type == 'tflite':
            input_details = model.get_input_details()
            output_details = model.get_output_details()
            
            predictions = []
            for sample in X:
                model.set_tensor(
                    input_details[0]['index'],
                    np.array([sample], dtype=np.float32)
                )
                model.invoke()
                output = model.get_tensor(output_details[0]['index'])
                predictions.append(np.argmax(output[0]))
            
            return np.array(predictions)
    
    def evaluate(self, models, X, y, dataset_name):
        """Evaluate all models on a dataset"""
        print(f"\n" + "="*70)
        print(f"EVALUATING ON {dataset_name.upper()}")
        print("="*70)
        
        results = []
        
        for model_name, model_info in models.items():
            print(f"\n[>>] Testing: {model_name}")
            
            try:
                start_time = time.time()
                y_pred = self.predict(model_info, X)
                elapsed = time.time() - start_time
                
                accuracy = accuracy_score(y, y_pred)
                precision = precision_score(y, y_pred, average='weighted', zero_division=0)
                recall = recall_score(y, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(y, y_pred, average='weighted', zero_division=0)
                
                result = {
                    'model': model_name,
                    'dataset': dataset_name,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'inference_time': elapsed,
                    'samples': len(y)
                }
                results.append(result)
                
                print(f"    Accuracy:  {accuracy:.4f}")
                print(f"    Precision: {precision:.4f}")
                print(f"    Recall:    {recall:.4f}")
                print(f"    F1-Score:  {f1:.4f}")
                print(f"    Time:      {elapsed:.2f}s")
                
            except Exception as e:
                print(f"    [!!] Error: {e}")
                results.append({
                    'model': model_name,
                    'dataset': dataset_name,
                    'error': str(e)
                })
        
        return results
    
    def generate_report(self, all_results, output_path):
        """Generate evaluation report"""
        print("\n" + "="*70)
        print("GENERATING REPORT")
        print("="*70)
        
        # Filter successful results
        valid_results = [r for r in all_results if 'error' not in r]
        
        if not valid_results:
            print("[!!] No successful evaluations")
            return
        
        # Create DataFrame
        df = pd.DataFrame(valid_results)
        
        # Save to CSV
        csv_path = output_path / 'cross_dataset_results.csv'
        df.to_csv(csv_path, index=False)
        print(f"[OK] Saved: {csv_path}")
        
        # Print summary table
        print("\n" + "="*70)
        print("RESULTS SUMMARY")
        print("="*70)
        
        # Group by dataset
        for dataset in df['dataset'].unique():
            print(f"\n>>> {dataset}")
            print("-"*60)
            dataset_df = df[df['dataset'] == dataset]
            
            # Sort by accuracy
            dataset_df = dataset_df.sort_values('accuracy', ascending=False)
            
            print(f"{'Model':<30} {'Accuracy':>10} {'F1':>10}")
            print("-"*60)
            for _, row in dataset_df.iterrows():
                print(f"{row['model']:<30} {row['accuracy']:>10.4f} {row['f1']:>10.4f}")
        
        # Save JSON
        json_path = output_path / 'cross_dataset_results.json'
        with open(json_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\n[OK] Saved: {json_path}")


def main():
    print("="*70)
    print("DADiRCE: CROSS-DATASET EVALUATION")
    print("="*70)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    base_path = Path('.')
    output_path = base_path / 'results' / 'cross_dataset_evaluation'
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Process datasets
    processor = DatasetProcessor(base_path)
    
    X_cicids, y_cicids = processor.process_cicids2017(sample_size=5000)
    X_nslkdd, y_nslkdd = processor.process_nslkdd(sample_size=5000)
    
    # Step 2: Load models
    evaluator = ModelEvaluator(base_path)
    models = evaluator.load_models()
    
    # Step 3: Evaluate
    all_results = []
    
    if X_cicids is not None:
        results = evaluator.evaluate(models, X_cicids, y_cicids, 'CICIDS2017')
        all_results.extend(results)
    
    if X_nslkdd is not None:
        results = evaluator.evaluate(models, X_nslkdd, y_nslkdd, 'NSL-KDD')
        all_results.extend(results)
    
    # Step 4: Generate report
    if all_results:
        evaluator.generate_report(all_results, output_path)
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()
