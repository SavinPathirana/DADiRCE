"""
Demo: SYN Flood Attack Simulation

Authenticates with the running dashboard. 
Sends 10 seconds of normal background traffic to establish a baseline. 
Then launches 15 seconds of concentrated TCP SYN burst traffic. 
The dashboard should show real-time detection and alerting during the attack phase.
"""
import requests
import time
import urllib3
import sys

# Suppress self-signed certificate warnings for local testing
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_URL = "https://127.0.0.1:5000"

def print_header():
    print("--- DADiRCE SYN Flood Demo Generator ---")

def main():
    print_header()
    session = requests.Session()
    session.verify = False

    # Step 1: Log in to the dashboard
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

    # Step 2: Establish a baseline of normal traffic
    print("\n[2] Sending Normal Background Traffic (10 seconds)...")
    for _ in range(10):
        try:
            session.post(f"{BASE_URL}/api/detection/simulate", json={'log': False})
            sys.stdout.write(".")
            sys.stdout.flush()
            time.sleep(1)
        except:
            pass

    # Step 3: Launch the SYN flood burst
    print("\n\n[3] LAUNCHING VOLUMETRIC SYN FLOOD")
    print("Check your DADiRCE Dashboard immediately!\n")
    
    for i in range(15):
        try:
            res = session.post(f"{BASE_URL}/api/detection/burst", json={"attack_type": "TCP_SYN", "count": 20})
            if res.status_code == 200:
                print(f"[+] SYN Burst Sent! ({res.json().get('total', 0)} malicious flows injected)")
            time.sleep(1)
        except Exception as e:
            print(f"Error sending burst: {e}")

    print("\nDemo COMPLETE. Please review the Dashboard Forensics Log.")

if __name__ == "__main__":
    main()
