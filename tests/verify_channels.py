"""
Multi-Channel Alert Verification Script

Tests that all alert dispatch channels are correctly configured and functional. 
Sends a test alert through the AlertManager and reports which channels succeeded, failed, or were disabled.
"""
import sys
import time
import json
from pathlib import Path
import os
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

try:
    from system.alerts.alert_manager import AlertManager
except ImportError:
    sys.path.append(str(Path(__file__).parent.parent / 'system'))
    from alerts.alert_manager import AlertManager

def verify_channels():
    print("Starting Multi-Channel Alert Verification...")
    print("="*60)
    
    alert_mgr = AlertManager()
    
    # Show which channels are currently enabled in the config
    print(f"Configuration Loaded: {alert_mgr.config_path}")
    print(f"Email Enabled: {alert_mgr.config['email']['enabled']}")
    print(f"SMS Enabled:   {alert_mgr.config['sms']['enabled']}")
    print(f"Webhook:       {alert_mgr.config['webhook']['enabled']}")
    print("-" * 60)
    
    # Create a test alert payload
    test_alert = {
        'attack_type': 'TEST_ATTACK',
        'source_ip': '1.2.3.4',
        'confidence': 0.99,
        'severity': 'high',
        'timestamp': datetime.now().isoformat(),
        'features': {'test_feature': 123},
        'mitigation_applied': True
    }
    
    print(f"Sending Test Alert: {test_alert['attack_type']}")
    
    # Send the alert and collect results from each channel
    results = alert_mgr.send_alert(test_alert)
    alert_id = results.get('alert_id', 'UNKNOWN')
    
    print(f"Alert Processed: {alert_id}")
    print("\nVerification Results by Channel:")
    
    channels = results.get('channels', {})
    
    # Check dashboard
    recent = alert_mgr.get_recent_alerts(limit=1)
    if recent and recent[0]['alert_id'] == alert_id:
        print(f"DASHBOARD: Success (Alert found in recent list)")
    else:
        print(f"DASHBOARD: Failed (Alert not found in recent list)")

    # Check each external channel
    for channel in ['email', 'sms', 'webhook']:
        if channel in channels:
            res = channels[channel]
            status = res.get('status', 'unknown')
            
            if status == 'success':
                details = f"Details: {res.get('details') or res.get('recipients')}"
            elif status == 'skipped':
                details = f"Reason: {res.get('message')}"
            elif status == 'not_implemented':
                 details = "Not Implemented"
            else:
                details = f"Error: {res.get('error')}"
            
            print(f"{channel.upper()}: {status} - {details}")
        else:
            is_enabled = alert_mgr.config.get(channel, {}).get('enabled', False)
            if is_enabled:
                 print(f"{channel.upper()}: Failed (No result returned)")
            else:
                 print(f"{channel.upper()}: Disabled in config")

    print("\n" + "="*60)
    print("Manual Verification Steps:")
    print("1. Dashboard: Open /alerts page and check for TEST_ATTACK.")
    print("2. Email: Check inbox for admin@dadirce.local (if configured).")
    print("3. SMS: Check mobile for message (if Twilio configured).")
    print("4. Webhook: Check listener logs (if configured).")
    print("5. Security: Check system/forensics/forensics.key exists.")
    print("="*60)

if __name__ == "__main__":
    verify_channels()
