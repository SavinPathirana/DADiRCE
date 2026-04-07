"""
Demo: HTTP Application Layer Flood Simulation

Simulates a Layer 7 (application-layer) HTTP GET/POST flood.
These attacks are harder to detect than volumetric floods because each individual request looks legitimate.
It's the aggregate pattern that reveals the attack.
"""
import requests
import time
import urllib3
import sys

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_URL = "https://127.0.0.1:5000"

def print_header():
    print("--- DADiRCE HTTP Application Flood Demo ---")

def main():
    print_header()
    session = requests.Session()
    session.verify = False

    print("\n[1] Authenticating with Dashboard...")
    try:
        login_res = session.post(f"{BASE_URL}/login", data={"username": "admin", "password": "admin123"})
        if login_res.status_code not in [200, 302]:
            print("Login failed! Is the server running?")
            sys.exit(1)
        print("Authenticated successfully.")
    except Exception as e:
        print(f"Connection Error: {e}")
        sys.exit(1)

    print("\n[2] Sending Normal Background Traffic (10 seconds)...")
    for _ in range(10):
        try:
            session.post(f"{BASE_URL}/api/detection/simulate", json={'log': False})
            sys.stdout.write(".")
            sys.stdout.flush()
            time.sleep(1)
        except:
            pass

    print("\n\n[3] LAUNCHING LAYER 7 HTTP FLOOD")
    print("Check your DADiRCE Dashboard immediately!\n")
    
    for i in range(15):
        try:
            res = session.post(f"{BASE_URL}/api/detection/burst", json={"attack_type": "APPLICATION", "count": 20})
            if res.status_code == 200:
                print(f"[+] HTTP GET Burst Sent! ({res.json().get('total', 0)} malicious flows injected)")
            time.sleep(1)
        except Exception as e:
            print(f"Error sending burst: {e}")

    print("\nDemo COMPLETE. Please review the Dashboard Forensics Log.")

if __name__ == "__main__":
    main()
