"""
Comprehensive Endpoint Testing Script

Tests all API endpoints by authenticating, hitting each route, and running a configurable number of traffic prediction simulations. 
Produces a confusion matrix and per class accuracy breakdown, 
Then saves the full results as a JSON.
"""

import requests
import json
import time
from datetime import datetime
from collections import defaultdict
import sys
import io

if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)

class EndpointTester:
    """Tests API endpoints and collects accuracy metrics."""
    
    def __init__(self, base_url="https://127.0.0.1:5000"):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.verify = False
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        self.results = {
            'total_tests': 0,
            'passed': 0,
            'failed': 0,
            'predictions': {
                'total': 0,
                'correct': 0,
                'incorrect': 0,
                'by_type': defaultdict(lambda: {'correct': 0, 'total': 0}),
                'confusion': defaultdict(lambda: defaultdict(int))
            },
            'endpoint_tests': []
        }
        
    def print_header(self, text):
        print(f"\n{'='*70}", flush=True)
        print(f">> {text}", flush=True)
        print(f"{'='*70}", flush=True)
        
    def print_success(self, text):
        print(f"[PASS] {text}")
        
    def print_error(self, text):
        print(f"[FAIL] {text}")
        
    def print_info(self, text):
        print(f"[INFO] {text}")
        
    def login(self, username="admin", password="admin123"):
        """Authenticate with the dashboard to get a session cookie."""
        self.print_header("AUTHENTICATION TEST")
        self.results['total_tests'] += 1
        try:
            response = self.session.post(
                f"{self.base_url}/login",
                data={'username': username, 'password': password},
                allow_redirects=False
            )
            
            if response.status_code in [200, 302]:
                self.print_success(f"Login successful - {username}")
                self.results['passed'] += 1
                return True
            else:
                self.print_error(f"Login failed - Status: {response.status_code}")
                self.results['failed'] += 1
                return False
                
        except Exception as e:
            self.print_error(f"Login error: {e}")
            self.results['failed'] += 1
            return False
    
    def test_endpoint(self, name, method, endpoint, expected_status=200, data=None):
        """Test a single API endpoint and record the result."""
        try:
            url = f"{self.base_url}{endpoint}"
            
            if method == "GET":
                response = self.session.get(url)
            elif method == "POST":
                response = self.session.post(url, json=data)
            else:
                response = self.session.request(method, url, json=data)
            
            success = response.status_code == expected_status
            
            result = {
                'name': name,
                'endpoint': endpoint,
                'method': method,
                'status': response.status_code,
                'expected': expected_status,
                'success': success,
                'response_time': response.elapsed.total_seconds()
            }
            
            self.results['endpoint_tests'].append(result)
            self.results['total_tests'] += 1
            
            if success:
                self.results['passed'] += 1
                self.print_success(f"{name}: {response.status_code} ({result['response_time']:.3f}s)")
            else:
                self.results['failed'] += 1
                self.print_error(f"{name}: Expected {expected_status}, got {response.status_code}")
            
            return response if success else None
            
        except Exception as e:
            self.print_error(f"{name}: {e}")
            self.results['failed'] += 1
            self.results['total_tests'] += 1
            return None
    
    def test_basic_endpoints(self):
        """Verify that all core API endpoints return expected status codes."""
        self.print_header("BASIC ENDPOINT TESTS")
        
        self.test_endpoint("System Status", "GET", "/api/status")
        self.test_endpoint("Model Info", "GET", "/api/model/info")
        self.test_endpoint("Alert Stats", "GET", "/api/alerts/stats")
        self.test_endpoint("Recent Alerts", "GET", "/api/alerts/recent?limit=10")
        self.test_endpoint("Forensics Stats", "GET", "/api/forensics/stats")
    
    def test_predictions(self, num_tests=100):
        """Run prediction simulations and track accuracy per class.
        
        Each simulation pulls a random sample from the test dataset, runs it through the full detection pipeline, 
        Then compares the model's prediction against the original label.
        """
        self.print_header(f"PREDICTION TESTS ({num_tests} samples)")
        
        correct_predictions = []
        incorrect_predictions = []
        
        print(f"\nRunning {num_tests} prediction tests...\n")
        
        for i in range(num_tests):
            try:
                response = self.session.post(f"{self.base_url}/api/detection/simulate", json={'log': False})
                
                if response.status_code == 200:
                    data = response.json()
                    
                    predicted = data['attack_type']
                    true_label = data['metadata']['true_attack_type']
                    confidence = data['confidence']
                    correct = data.get('correct', False)
                    
                    # Track per-class and overall statistics
                    self.results['predictions']['total'] += 1
                    self.results['predictions']['by_type'][true_label]['total'] += 1
                    self.results['predictions']['confusion'][true_label][predicted] += 1
                    
                    if correct:
                        self.results['predictions']['correct'] += 1
                        self.results['predictions']['by_type'][true_label]['correct'] += 1
                        correct_predictions.append({
                            'test_num': i + 1,
                            'predicted': predicted,
                            'true': true_label,
                            'confidence': confidence
                        })
                        print(f"  Test {i+1:3d}: [PASS] Input: {true_label:15s} | Predicted: {predicted:15s} | Conf: {confidence:.2%}", flush=True)
                    else:
                        self.results['predictions']['incorrect'] += 1
                        incorrect_predictions.append({
                            'test_num': i + 1,
                            'predicted': predicted,
                            'true': true_label,
                            'confidence': confidence
                        })
                        print(f"  Test {i+1:3d}: [FAIL] Input: {true_label:15s} | Predicted: {predicted:15s} | Conf: {confidence:.2%}", flush=True)
                    
                    self.results['total_tests'] += 1
                    self.results['passed'] += 1
                    
                    # Brief pause every 10 tests to avoid overwhelming the server
                    if (i + 1) % 10 == 0:
                        time.sleep(0.1)
                        
                else:
                    self.results['total_tests'] += 1
                    self.results['failed'] += 1
                    print(f"  Test {i+1:3d}: [FAIL] Request failed - Status {response.status_code}")
                    if response.status_code == 500:
                         print(f"        Server Error: {response.text[:200]}...")
                    
            except Exception as e:
                self.results['total_tests'] += 1
                self.results['failed'] += 1
                print(f"  Test {i+1:3d}: [FAIL] Error: {e}")
        
        return correct_predictions, incorrect_predictions
    
    def test_burst_detection(self):
        """Send burst attacks of each type and verify the server processes them."""
        self.print_header("BURST DETECTION TEST")
        
        attack_types = ["TCP_SYN", "UDP", "APPLICATION"]
        
        for attack_type in attack_types:
            response = self.test_endpoint(
                f"Burst - {attack_type}",
                "POST",
                "/api/detection/burst",
                data={'attack_type': attack_type, 'count': 5, 'log': False}
            )
            
            if response:
                data = response.json()
                self.print_info(f"  Detected {data['total']} attacks in burst")
    
    def print_summary(self):
        """Print a comprehensive test summary with accuracy and confusion matrix."""
        self.print_header("TEST SUMMARY")
        
        total = self.results['total_tests']
        passed = self.results['passed']
        failed = self.results['failed']
        pass_rate = (passed / total * 100) if total > 0 else 0
        
        print(f"\n OVERALL RESULTS:")
        print(f"   Total Tests: {total}")
        print(f"   Passed:      {passed} ({pass_rate:.1f}%)")
        print(f"   Failed:      {failed}")
        
        pred = self.results['predictions']
        if pred['total'] > 0:
            accuracy = (pred['correct'] / pred['total'] * 100)
            
            print(f"\n PREDICTION ACCURACY:")
            print(f"   Total Predictions: {pred['total']}")
            print(f"   Correct:           {pred['correct']} ({accuracy:.2f}%)")
            print(f"   Incorrect:         {pred['incorrect']} ({100-accuracy:.2f}%)")
            
            print(f"\n PER-CLASS PERFORMANCE:")
            for attack_type, stats in pred['by_type'].items():
                class_acc = (stats['correct'] / stats['total'] * 100) if stats['total'] > 0 else 0
                print(f"   {attack_type:15s}: {stats['correct']:3d}/{stats['total']:3d} ({class_acc:.1f}%)")
            
            # Confusion matrix
            print(f"\n CONFUSION MATRIX:")
            print(f"   {'True \\ Pred':15s} {'TCP_SYN':>10s} {'UDP':>10s} {'APPLICATION':>10s}")
            print(f"   {'-'*50}")
            for true_label in ["TCP_SYN", "UDP", "APPLICATION"]:
                row = f"   {true_label:15s}"
                for pred_label in ["TCP_SYN", "UDP", "APPLICATION"]:
                    count = pred['confusion'][true_label][pred_label]
                    row += f" {count:10d}"
                print(row)
        
        if self.results['endpoint_tests']:
            print(f"\n ENDPOINT PERFORMANCE:")
            for test in self.results['endpoint_tests']:
                status_icon = "[PASS]" if test['success'] else "[FAIL]"
                print(f"   {status_icon} {test['name']:25s} {test['response_time']*1000:6.1f}ms")
    
    def save_results(self, filename="tests/test_results.json"):
        """Save results to JSON file"""
        try:
            results_copy = self.results.copy()
            results_copy['predictions']['by_type'] = dict(results_copy['predictions']['by_type'])
            results_copy['predictions']['confusion'] = {
                k: dict(v) for k, v in results_copy['predictions']['confusion'].items()
            }
            
            with open(filename, 'w') as f:
                json.dump(results_copy, f, indent=2)
            
            self.print_success(f"Results saved to {filename}")
            
        except Exception as e:
            self.print_error(f"Failed to save results: {e}")
    
    def run_all_tests(self, num_predictions=100):
        """Execute the full test suite in order."""
        start_time = time.time()
        
        print("\n" + "="*70)
        print(">> DADiRCE COMPREHENSIVE ENDPOINT TESTING")
        print(f"   Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*70)
        
        if not self.login():
            self.print_error("Cannot proceed without authentication")
            return False
        
        self.test_basic_endpoints()
        self.test_predictions(num_predictions)
        self.test_burst_detection()
        
        elapsed = time.time() - start_time
        self.print_summary()
        
        print(f"\n Total Time: {elapsed:.2f}s")
        print("="*70 + "\n")
        
        self.save_results()
        
        return True


def main():
    """Entry point — accepts command-line argument for test count."""
    num_tests = 100
    if len(sys.argv) > 1:
        try:
            num_tests = int(sys.argv[1])
        except ValueError:
            print("Usage: python test_endpoints.py [num_tests]")
            sys.exit(1)
    
    tester = EndpointTester()
    success = tester.run_all_tests(num_predictions=num_tests)
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
