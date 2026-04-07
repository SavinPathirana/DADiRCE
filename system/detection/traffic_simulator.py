"""
Traffic Simulator for Testing Real-time Detection

Generates realistic DDoS attack patterns by sampling from the actual cleaned training dataset. 
This is used by the testing endpoints and attack demo scripts to evaluate the detection pipeline without needing real network traffic.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional
import random

class TrafficSimulator:
    """Simulates network traffic by sampling real data from the cleaned dataset."""
    
    def __init__(self, data_path: str = "data/processed/cleaned_dataset.csv"):
        self.data_path = Path(data_path)
        self.test_data = None
        self.feature_columns = None
        
    def load_test_data(self) -> bool:
        """Load the cleaned dataset and identify numeric feature columns.
        
        Keeps the 'attack_type' column for original labels but excludes it (along with other metadata) from the feature set that gets fed to the model.
        """
        try:
            if not self.data_path.exists():
                print(f"Test data not found at {self.data_path}")
                return False
            
            self.test_data = pd.read_csv(self.data_path)
            # Strip whitespace from headers to prevent mismatches
            self.test_data.columns = self.test_data.columns.str.strip()
            
            # Identify all numeric columns, excluding metadata
            exclude = {'attack_type', 'source_file', 'Label', 'Unnamed: 0'}
            all_cols = [c for c in self.test_data.columns if c not in exclude]
            numeric_cols = self.test_data[all_cols].select_dtypes(include=[np.number]).columns.tolist()
            self.feature_columns = numeric_cols
            
            # Keep only feature columns and the label columns we need
            keep = self.feature_columns.copy()
            if 'attack_type' in self.test_data.columns:
                keep.append('attack_type')
            if 'Label' in self.test_data.columns:
                keep.append('Label')
            self.test_data = self.test_data[keep]
                
            print(f"Loaded {len(self.test_data)} test samples with {len(self.feature_columns)} features")
            return True
            
        except Exception as e:
            print(f"Error loading test data: {e}")
            return False
    
    def generate_random_traffic(self) -> Dict:
        """Pick a random sample from the dataset and wrap it with fake metadata.
        
        Returns a dictionary containing the raw feature vector, 
        the true attack type (for comparison), 
        and generated source/destination info to make it look like a real network event.
        """
        if self.test_data is None:
            raise RuntimeError("Test data not loaded. Call load_test_data() first.")
        
        idx = random.randint(0, len(self.test_data) - 1)
        sample = self.test_data.iloc[idx]
        
        # Extract features and label
        features = sample[self.feature_columns].values
        
        # Get the original label for accuracy checking
        if 'attack_type' in sample:
            true_attack_type = sample['attack_type']
        else:
            try:
                true_label = int(sample['Label'])
                attack_types = {0: "TCP_SYN", 1: "UDP", 2: "APPLICATION"}
                true_attack_type = attack_types.get(true_label, "UNKNOWN")
            except:
                true_attack_type = str(sample['Label'])

        return {
            'features': features,
            'true_attack_type': true_attack_type,
            'source_ip': self._generate_ip(),
            'destination_ip': self._generate_ip(),
            'destination_port': random.choice([80, 443, 8080, 53, 22, 21, 25]),
            'packet_size': random.randint(64, 1500),
            'timestamp': pd.Timestamp.now().isoformat()
        }
    
    def generate_attack_burst(self, attack_type: str = "TCP_SYN", count: int = 10) -> list:
        """Generate a burst of samples filtered to a specific attack type.
        
        This simulates a concentrated flood of a single attack category,
        useful for stress testing the alerting and forensics pipelines.
        """
        if self.test_data is None:
            raise RuntimeError("Test data not loaded.")
        
        # Filter the dataset to only include the requested attack type
        if 'attack_type' in self.test_data.columns:
            attack_samples = self.test_data[self.test_data['attack_type'] == attack_type]
        else:
            print("'attack_type' column missing, falling back to Label map (might fail)")
            attack_map = {"TCP_SYN": 0, "UDP": 1, "APPLICATION": 2}
            target_label = attack_map.get(attack_type, 0)
            attack_samples = self.test_data[self.test_data['Label'] == target_label]
        
        if len(attack_samples) == 0:
            print(f"No samples found for {attack_type}")
            return []
        
        # Pull random samples from the filtered set
        burst = []
        for _ in range(count):
            idx = random.randint(0, len(attack_samples) - 1)
            sample = attack_samples.iloc[idx]
            
            burst.append({
                'features': sample[self.feature_columns].values,
                'true_attack_type': attack_type,
                'source_ip': self._generate_ip(),
                'destination_ip': self._generate_ip(),
                'destination_port': random.choice([80, 443, 8080, 53]),
                'packet_size': random.randint(64, 1500),
                'timestamp': pd.Timestamp.now().isoformat()
            })
        
        return burst
    
    def _generate_ip(self) -> str:
        """Generate random IP address"""
        return f"{random.randint(1, 254)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"


# Global simulator instance
traffic_simulator = TrafficSimulator()