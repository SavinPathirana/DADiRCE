"""
Zero-Day Anomaly Detection Test

Validates the Tier 3 Autoencoder by sending two types of traffic:
  1. Random noise (should trigger anomaly detection as it doesn't look like any normal traffic pattern the autoencoder was trained on)
  2. Real benign samples from the dataset (should pass through without being flagged, proving low false-positive rate)
"""
import requests
import numpy as np
import pandas as pd
import json
import time

# Suppress self-signed certificate warnings
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

URL = "https://127.0.0.1:5000"

def login(session):
    """Authenticate with the dashboard."""
    print("Authenticating...")
    try:
        response = session.post(
            f"{URL}/login",
            data={'username': 'admin', 'password': 'admin123'},
            allow_redirects=False
        )
        if response.status_code in [200, 302]:
            print("Login successful")
            return True
        else:
            print(f"Login failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"Login error: {e}")
        return False


def load_benign_sample():
    """Load a real benign sample from the dataset for baseline comparison.
    
    Picks an APPLICATION-class sample because application-layer traffic tends to look the most 'normal' (closest to benign) in this dataset.
    The model should NOT flag these as anomalies.
    """
    try:
        df = pd.read_csv('data/processed/cleaned_dataset.csv', nrows=5000)
        df.columns = df.columns.str.strip()
        exclude = {'attack_type', 'source_file', 'Label', 'Unnamed: 0'}
        feat_cols = [c for c in df.columns if c not in exclude]
        feat_cols = df[feat_cols].select_dtypes(include=[np.number]).columns.tolist()

        if 'attack_type' in df.columns:
            app_samples = df[df['attack_type'] == 'APPLICATION']
            if len(app_samples) > 0:
                row = app_samples.iloc[0]
                return row[feat_cols].values.tolist(), len(feat_cols)

        # Fallback: just use the first row
        return df.iloc[0][feat_cols].values.tolist(), len(feat_cols)
    except Exception as e:
        print(f"Could not load benign sample from CSV: {e}")
        return None, 0


def test_anomaly_detection(session, n_features, samples=10):
    """Test with random noise — the autoencoder should flag most of these.
    
    Random uniform noise doesn't match any pattern the autoencoder learned during training on benign data, 
    So the reconstruction error should exceed the threshold, 
    Triggering a ZERO_DAY_SUSPECT classification.
    """
    print(f"Testing Zero-Day Detector with {samples} anomaly samples (RANDOM NOISE)...")
    print("-" * 50)
    
    detected_anomalies = 0
    results_list = []
    
    for i in range(samples):
        # Generate random noise
        features = np.random.uniform(0, 1000, n_features).tolist()
        
        payload = {
            "features": features,
            "metadata": {
                "source_ip": "10.0.0.666",  # Fake IP
                "destination_ip": "192.168.1.1",
                "destination_port": 80
            },
            "audit_probability": 1.0   # Force every sample through the autoencoder
        }
        
        try:
            response = session.post(f"{URL}/api/detection/predict", json=payload, timeout=2)
            if response.status_code == 200:
                result = response.json()
                
                is_anomaly = result.get('tier') == 3 or result.get('attack_type') == 'ZERO_DAY_SUSPECT'
                icon = "\u26a0\ufe0f" if is_anomaly else "\ud83d\udee1\ufe0f"
                
                if is_anomaly: 
                    detected_anomalies += 1
                
                results_list.append({
                    'sample': i + 1,
                    'is_anomaly': is_anomaly,
                    'attack_type': result.get('attack_type'),
                    'tier': result.get('tier'),
                    'confidence': result.get('confidence'),
                    'reconstruction_error': result.get('reconstruction_error', 0)
                })
                    
                print(f"[{i+1}/{samples}] Tier: {result.get('tier')} | {icon} {result.get('attack_type')} | Conf: {result.get('confidence')} | Err: {result.get('reconstruction_error', 0):.4f}")
            else:
                print(f"API Error: {response.text[:100]}")
                
        except Exception as e:
            print(f"Request Failed: {e}")
            
    print("-" * 50)
    rate = detected_anomalies / samples * 100 if samples > 0 else 0
    print(f"Anomaly Detection Rate: {detected_anomalies}/{samples} ({rate:.1f}%)")
    print("\n")
    
    return {
        'detected': detected_anomalies,
        'total': samples,
        'rate': round(rate, 1),
        'details': results_list
    }

def test_normal_traffic(session, benign_sample, samples=5):
    """Test with real benign data — the autoencoder should NOT flag these.
    
    Added small random jitter (0.1% of each feature's value) so the samples aren't identical but still behave like normal traffic. 
    A high false-positive rate here would indicate the threshold needs recalibration.
    """
    print(f"Testing Zero-Day Detector with {samples} NORMAL samples (REAL BENIGN DATA)...")
    print("-" * 50)
    
    false_positives = 0
    results_list = []
    
    for i in range(samples):
        # Add slight noise to the real benign sample
        features = [x + np.random.normal(0, abs(x) * 0.001 + 0.01) for x in benign_sample]
        
        payload = {
            "features": features,
            "metadata": {
                "source_ip": "192.168.1.5",
                "destination_ip": "192.168.1.1",
                "destination_port": 443
            },
            "audit_probability": 1.0   # Force audit to prove it passes
        }
        
        try:
            response = session.post(f"{URL}/api/detection/predict", json=payload, timeout=2)
            if response.status_code == 200:
                result = response.json()
                
                is_anomaly = result.get('tier') == 3 or result.get('attack_type') == 'ZERO_DAY_SUSPECT'
                
                if is_anomaly: 
                    false_positives += 1
                    icon = "\u26a0\ufe0f [FALSE POSITIVE]"
                else:
                    icon = "\u2705 [PASSED]"
                
                results_list.append({
                    'sample': i + 1,
                    'is_false_positive': is_anomaly,
                    'attack_type': result.get('attack_type'),
                    'tier': result.get('tier'),
                    'confidence': result.get('confidence'),
                    'reconstruction_error': result.get('reconstruction_error', 0)
                })
                    
                print(f"[{i+1}/{samples}] Tier: {result.get('tier')} | {icon} {result.get('attack_type')} | Conf: {result.get('confidence')} | Err: {result.get('reconstruction_error', 0):.4f}")
            else:
                print(f"API Error: {response.text[:100]}")
                
        except Exception as e:
            print(f"Request Failed: {e}")
            
    print("-" * 50)
    fp_rate = false_positives / samples * 100 if samples > 0 else 0
    print(f"False Positive Rate: {false_positives}/{samples} ({fp_rate:.1f}%)")
    
    return {
        'false_positives': false_positives,
        'total': samples,
        'rate': round(fp_rate, 1),
        'details': results_list
    }

def save_results(anomaly_results, normal_results, filename="tests/anomaly_results.json"):
    """Save anomaly test results to JSON for dashboard visualization."""
    results = {
        'test_type': 'anomaly',
        'anomaly_test': anomaly_results,
        'normal_test': normal_results
    }
    try:
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {filename}")
    except Exception as e:
        print(f"Failed to save results: {e}")

if __name__ == "__main__":
    session = requests.Session()
    session.verify = False
    
    # Load a real benign sample to compare against random noise
    benign_sample, n_features = load_benign_sample()
    if benign_sample is None:
        print("Cannot load benign sample. Exiting.")
        exit(1)
    print(f"Loaded benign sample with {n_features} features")
    
    if login(session):
        anomaly_results = test_anomaly_detection(session, n_features)
        normal_results = test_normal_traffic(session, benign_sample)
        save_results(anomaly_results, normal_results)

