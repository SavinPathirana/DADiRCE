"""
Alert Manager for DDoS Detection System

Dispatches attack notifications through multiple channels: email (SMTP),SMS (Twilio), webhooks, and the in-app dashboard. 
Each channel can be independently enabled/disabled via the alert_config.json file. 
Includes rate limiting to prevent alert fatigue during high-volume attacks and severity classification based on model confidence scores.
"""

import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from loguru import logger
import requests
try:
    from twilio.rest import Client
except ImportError:
    Client = None
from collections import deque
import sys
import threading
import time
from pathlib import Path

# Add the parent directory to sys.path so we can import the forensics module
sys.path.append(str(Path(__file__).parent.parent))
from forensics.forensics_logger import ForensicsLogger

class AlertManager:
    """Orchestrates multi-channel alert dispatch with rate limiting."""
    
    def __init__(self, config_path='system/config/alert_config.json'):
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
        # Ring buffer of recent alerts for the dashboard (keeps the last 100)
        self.recent_alerts = deque(maxlen=100)
        
        # Running statistics for the alerts overview tile
        self.stats = {
            'total_alerts': 0,
            'alerts_by_type': {},
            'alerts_today': 0,
            'last_alert_time': None
        }
        
        # Thread safety — alerts can come from the sniffer thread and Flask simultaneously
        self.lock = threading.Lock()
        self.forensics_logger = ForensicsLogger()
        
        logger.info("Alert Manager initialized")
    
    def _load_config(self) -> Dict:
        """Load alert configuration from disk, creating defaults if missing."""
        if not self.config_path.exists():
            self._create_default_config()
        
        with open(self.config_path, 'r') as f:
            return json.load(f)
    
    def _create_default_config(self):
        """Generate a sensible default configuration with all channels disabled.
        
        The admin enables specific channels by editing the JSON file and providing their SMTP/Twilio/webhook credentials.
        """
        default_config = {
            "email": {
                "enabled": False,
                "smtp_server": "smtp.gmail.com",
                "smtp_port": 587,
                "sender_email": "alerts@dadirce.local",
                "sender_password": "",
                "recipients": ["admin@dadirce.local"],
                "use_tls": True
            },
            "dashboard": {
                "enabled": True,
                "max_alerts": 100
            },
            "webhook": {
                "enabled": False,
                "urls": ["https://hooks.example.com/dadirce"],
                "timeout": 5
            },
            "sms": {
                "enabled": False,
                "provider": "twilio",
                "account_sid": "",
                "auth_token": "",
                "from_number": "",
                "to_numbers": []
            },
            "alert_rules": {
                "rate_limit": {
                    "enabled": True,
                    "max_alerts_per_minute": 10,
                    "cooldown_seconds": 60
                },
                "severity_thresholds": {
                    "high": 0.95,
                    "medium": 0.85,
                    "low": 0.70
                }
            }
        }
        
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config_path, 'w') as f:
            json.dump(default_config, f, indent=2)
        
        logger.info(f"Default alert config created at {self.config_path}")
        return default_config
        
    def _save_config(self):
        """Persist the current configuration to disk (thread-safe)."""
        with self.lock:
            with open(self.config_path, 'w') as f:
                json.dump(self.config, f, indent=2)
            logger.info("Alert configuration saved")
            
    def sync_user_alerts(self, old_email: str, old_phone: str, old_webhook: str, 
                         new_email: str, new_phone: str, new_webhook: str, enabled: bool = True):
        """Synchronise a user's contact details with the global alert config.
        
        When an admin updates a user's email/phone/webhook through the Users page, this method removes the old values and inserts the new ones into the appropriate recipient lists.
        """
        with self.lock:
            changed = False
            
            def update_list(lst, old_val, new_val):
                """Helper: swap an old value for a new one in a list."""
                if old_val and old_val in lst:
                    lst.remove(old_val)
                    nonlocal changed
                    changed = True
                if new_val and enabled and new_val not in lst:
                    lst.append(new_val)
                    changed = True
            
            # Update each channel's recipient list
            if 'email' in self.config and 'recipients' in self.config['email']:
                update_list(self.config['email']['recipients'], old_email, new_email)
                
            if 'sms' in self.config and 'to_numbers' in self.config['sms']:
                update_list(self.config['sms']['to_numbers'], old_phone, new_phone)
                
            if 'webhook' in self.config and 'urls' in self.config['webhook']:
                update_list(self.config['webhook']['urls'], old_webhook, new_webhook)
                
            if changed:
                with open(self.config_path, 'w') as f:
                    json.dump(self.config, f, indent=2)
                logger.info("User alert endpoints synced")
        return True
    
    def send_alert(self, attack_data: Dict) -> Dict:
        """Dispatch an alert through all enabled channels.
        
        The alert is always stored in the dashboard buffer and forensics log.
        The rate limiter only gates external channels (email, SMS, webhook)
        to prevent notification spam without losing visibility on the dashboard.
        """
        with self.lock:
            # Add metadata and formatting
            alert = self._enrich_alert(attack_data)
            
            # Always store for the dashboard and persist to forensics
            self.recent_alerts.append(alert)
            self.forensics_logger.log_attack(alert)
            self._update_stats(alert)
            
            results = {
                'alert_id': alert['alert_id'],
                'timestamp': alert['timestamp'],
                'channels': {}
            }
            
            # Only send to external channels if we haven't hit the rate limit
            if not self._check_rate_limit():
                logger.warning("Alert rate limit exceeded — external dispatch throttled")
                results['status'] = 'rate_limited'
                return results
            
            if self.config['email']['enabled']:
                results['channels']['email'] = self._send_email(alert)
            
            if self.config['dashboard']['enabled']:
                results['channels']['dashboard'] = self._send_dashboard(alert)
            
            if self.config['webhook']['enabled']:
                results['channels']['webhook'] = self._send_webhook(alert)
            
            if self.config['sms']['enabled']:
                results['channels']['sms'] = self._send_sms(alert)
            
            logger.info(f"Alert sent: {alert['alert_id']} - {alert['attack_type']}")
            
            return results
    
    def _enrich_alert(self, attack_data: Dict) -> Dict:
        """Add a unique ID, computed severity, and mitigation suggestion."""
        alert_id = f"ALERT-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        # Assign severity based on confidence if not already provided
        severity = attack_data.get('severity')
        if not severity:
            confidence = attack_data.get('confidence', 0.5)
            thresholds = self.config['alert_rules']['severity_thresholds']
            if confidence >= thresholds['high']:
                severity = 'high'
            elif confidence >= thresholds['medium']:
                severity = 'medium'
            else:
                severity = 'low'
        
        mitigation = self._get_mitigation_suggestion(attack_data['attack_type'])
        
        # Extract reconstruction_error from either the direct field or nested details dict
        recon_err = attack_data.get('reconstruction_error',
                      attack_data.get('details', {}).get('reconstruction_error', 0.0))
        
        # Cast all values to native Python types — numpy int32/float32 break Flask's jsonify()
        enriched = {
            'alert_id': alert_id,
            'timestamp': attack_data.get('timestamp', datetime.now().isoformat()),
            'attack_type': str(attack_data['attack_type']),
            'source_ip': str(attack_data.get('source_ip', 'unknown')),
            'target_ip': str(attack_data.get('target_ip', 'unknown')),
            'destination_ip': str(attack_data.get('target_ip', attack_data.get('destination_ip', 'unknown'))),
            'destination_port': int(attack_data.get('destination_port', attack_data.get('dst_port', 0))),
            'confidence': float(attack_data.get('confidence', 0.0)),
            'severity': severity,
            'tier': int(attack_data['tier']) if attack_data.get('tier') is not None else None,
            'reconstruction_error': float(recon_err) if recon_err else 0.0,
            'mitigation_suggestion': mitigation,
            'features': attack_data.get('features', {}),
            'model_used': str(attack_data.get('model_used', 'Decision Tree'))
        }
        
        return enriched
    
    def _get_mitigation_suggestion(self, attack_type: str) -> str:
        """Return a human-readable mitigation recommendation for the attack type."""
        suggestions = {
            'TCP_SYN': 'Enable SYN cookies, increase SYN backlog queue, rate limit SYN packets',
            'UDP': 'Block source IPs, enable UDP flood protection, rate limit UDP traffic',
            'APPLICATION': 'Apply WAF rules, rate limit HTTP requests, enable CAPTCHA challenges'
        }
        return suggestions.get(attack_type, 'Review traffic patterns and apply appropriate filtering')
    
    def _check_rate_limit(self) -> bool:
        """Ensure the configured alerts-per-minute cap isn't exceeded."""
        if not self.config['alert_rules']['rate_limit']['enabled']:
            return True
        
        max_per_min = self.config['alert_rules']['rate_limit']['max_alerts_per_minute']
        
        # Count how many alerts were sent in the last 60 seconds
        now = datetime.now()
        recent_count = sum(1 for alert in self.recent_alerts 
                          if (now - datetime.fromisoformat(alert['timestamp'])).seconds < 60)
        
        return recent_count < max_per_min
    
    def _update_stats(self, alert: Dict):
        """Update the running alert statistics (total counts, per-type breakdown)."""
        self.stats['total_alerts'] += 1
        self.stats['last_alert_time'] = alert['timestamp']
        
        attack_type = alert['attack_type']
        if attack_type not in self.stats['alerts_by_type']:
            self.stats['alerts_by_type'][attack_type] = 0
        self.stats['alerts_by_type'][attack_type] += 1
        
        today = datetime.now().date().isoformat()
        if alert['timestamp'].startswith(today):
            self.stats['alerts_today'] += 1
    
    def _send_email(self, alert: Dict) -> Dict:
        """Send an HTML-formatted email alert to all configured recipients."""
        try:
            config = self.config['email']
            
            msg = MIMEMultipart('alternative')
            msg['Subject'] = f"🚨 DDoS Alert: {alert['attack_type']} Attack Detected"
            msg['From'] = config['sender_email']
            msg['To'] = ', '.join(config['recipients'])
            
            html_body = self._create_email_html(alert)
            msg.attach(MIMEText(html_body, 'html'))
            
            with smtplib.SMTP(config['smtp_server'], config['smtp_port']) as server:
                if config['use_tls']:
                    server.starttls()
                server.login(config['sender_email'], config['sender_password'])
                server.send_message(msg)
            
            logger.info(f"Email alert sent: {alert['alert_id']}")
            return {'status': 'success', 'recipients': len(config['recipients'])}
            
        except Exception as e:
            logger.error(f"Email send failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def _create_email_html(self, alert: Dict) -> str:
        """Build a styled HTML email body with attack details and mitigation advice."""
        severity_colors = {
            'high': '#ef4444',
            'medium': '#f59e0b',
            'low': '#3b82f6'
        }
        color = severity_colors.get(alert['severity'], '#6b7280')
        
        html = f"""
        <html>
        <body style="font-family: Arial, sans-serif; max-width: 600px; margin: 0 auto;">
            <div style="background: {color}; color: white; padding: 20px; border-radius: 8px 8px 0 0;">
                <h2 style="margin: 0;">🚨 DDoS Attack Detected</h2>
            </div>
            <div style="border: 2px solid {color}; border-top: none; padding: 20px; border-radius: 0 0 8px 8px;">
                <table style="width: 100%; border-collapse: collapse;">
                    <tr>
                        <td style="padding: 10px; font-weight: bold;">Alert ID:</td>
                        <td style="padding: 10px;">{alert['alert_id']}</td>
                    </tr>
                    <tr style="background: #f3f4f6;">
                        <td style="padding: 10px; font-weight: bold;">Attack Type:</td>
                        <td style="padding: 10px; color: {color}; font-weight: bold;">{alert['attack_type']}</td>
                    </tr>
                    <tr>
                        <td style="padding: 10px; font-weight: bold;">Severity:</td>
                        <td style="padding: 10px; text-transform: uppercase;">{alert['severity']}</td>
                    </tr>
                    <tr style="background: #f3f4f6;">
                        <td style="padding: 10px; font-weight: bold;">Confidence:</td>
                        <td style="padding: 10px;">{alert['confidence']*100:.2f}%</td>
                    </tr>
                    <tr>
                        <td style="padding: 10px; font-weight: bold;">Source IP:</td>
                        <td style="padding: 10px;">{alert['source_ip']}</td>
                    </tr>
                    <tr style="background: #f3f4f6;">
                        <td style="padding: 10px; font-weight: bold;">Timestamp:</td>
                        <td style="padding: 10px;">{alert['timestamp']}</td>
                    </tr>
                </table>
                
                <div style="margin-top: 20px; padding: 15px; background: #fef3c7; border-left: 4px solid #f59e0b; border-radius: 4px;">
                    <strong>💡 Mitigation Suggestion:</strong><br>
                    {alert['mitigation_suggestion']}
                </div>
                
                <div style="margin-top: 20px; text-align: center; color: #6b7280; font-size: 12px;">
                    <p>DADiRCE - DDoS Detection System | {alert['model_used']}</p>
                </div>
            </div>
        </body>
        </html>
        """
        return html
    
    def _send_dashboard(self, alert: Dict) -> Dict:
        """Store the alert for dashboard display (already done via recent_alerts)."""
        return {'status': 'success', 'stored': True}
    
    def _send_webhook(self, alert: Dict) -> Dict:
        """POST the alert to all configured webhook URLs.
        
        Automatically detects Discord webhook URLs and formats them as
        rich embeds with color-coded severity. Non-Discord URLs receive 
        the raw alert JSON as before.
        """
        try:
            config = self.config['webhook']
            results = []
            
            for url in config['urls']:
                try:
                    # Discord webhooks need a specific embed format
                    if 'discord.com/api/webhooks' in url:
                        payload = self._build_discord_payload(alert)
                    else:
                        payload = alert
                    
                    response = requests.post(
                        url,
                        json=payload,
                        timeout=config['timeout'],
                        headers={'Content-Type': 'application/json'}
                    )
                    
                    # Discord returns 204 No Content on success, not 200
                    success = response.status_code in (200, 204)
                    results.append({
                        'url': url[:60] + '...',
                        'status': response.status_code,
                        'success': success
                    })
                    
                    if not success:
                        logger.warning(f"Webhook returned {response.status_code}: {response.text[:200]}")
                        
                except Exception as e:
                    results.append({
                        'url': url[:60] + '...',
                        'error': str(e),
                        'success': False
                    })
            
            logger.info(f"Webhook alerts sent: {len(results)}")
            return {'status': 'success', 'webhooks': results}
            
        except Exception as e:
            logger.error(f"Webhook send failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def _build_discord_payload(self, alert: Dict) -> Dict:
        """Build a Discord-formatted embed payload from an alert.
        
        Uses color-coded sidebar (red/orange/blue) based on severity,
        and lays out attack details as inline fields for a clean look.
        """
        # Severity → embed color (Discord uses decimal color values)
        severity_colors = {
            'high': 0xEF4444,    # Red
            'medium': 0xF59E0B,  # Orange  
            'low': 0x3B82F6      # Blue
        }
        severity_icons = {
            'high': '🔴',
            'medium': '🟡', 
            'low': '🔵'
        }
        
        severity = alert.get('severity', 'low')
        color = severity_colors.get(severity, 0x6B7280)
        icon = severity_icons.get(severity, '⚪')
        
        # Build the tier label for display
        tier = alert.get('tier')
        if tier == 1:
            tier_label = "Tier 1 — Guard (Decision Tree)"
        elif tier == 2:
            tier_label = "Tier 2 — Hybrid (CNN + Random Forest)"
        elif tier == 3:
            tier_label = "Tier 3 — Zero-Day Detector (Autoencoder)"
        else:
            tier_label = alert.get('model_used', 'Unknown')
        
        confidence = alert.get('confidence', 0)
        
        embed = {
            "title": f"🚨 {alert['attack_type']} Attack Detected",
            "description": f"{icon} **Severity: {severity.upper()}** — Confidence: **{confidence*100:.1f}%**",
            "color": color,
            "fields": [
                {
                    "name": "🌐 Source IP",
                    "value": f"`{alert.get('source_ip', 'N/A')}`",
                    "inline": True
                },
                {
                    "name": "🎯 Target",
                    "value": f"`{alert.get('target_ip', 'N/A')}:{alert.get('destination_port', 'N/A')}`",
                    "inline": True
                },
                {
                    "name": "🤖 Model",
                    "value": tier_label,
                    "inline": False
                },
                {
                    "name": "💡 Mitigation",
                    "value": alert.get('mitigation_suggestion', 'Review traffic patterns'),
                    "inline": False
                }
            ],
            "footer": {
                "text": f"DADiRCE Alert System • {alert.get('alert_id', 'N/A')}"
            },
            "timestamp": alert.get('timestamp', datetime.now().isoformat())
        }
        
        # Add reconstruction error field for zero-day detections
        recon_err = alert.get('reconstruction_error', 0)
        if alert['attack_type'] == 'ZERO_DAY_SUSPECT' and recon_err:
            embed['fields'].insert(2, {
                "name": "📊 Reconstruction Error",
                "value": f"`{recon_err:.4f}` (Threshold exceeded)",
                "inline": True
            })
            embed['color'] = 0xBF00FF  # Neon purple for zero-days
        
        return {
            "username": "DADiRCE Alert Bot",
            "embeds": [embed]
        }
    
    def _send_sms(self, alert: Dict) -> Dict:
        """Send SMS notifications via Twilio to all configured phone numbers."""
        if Client is None:
            logger.warning("Twilio library not installed. SMS disabled.")
            return {'status': 'failed', 'error': 'twilio library not installed'}

        try:
            config = self.config['sms']
            
            if not config['account_sid'] or not config['auth_token']:
                return {'status': 'skipped', 'message': 'Twilio credentials missing'}
            
            client = Client(config['account_sid'], config['auth_token'])
            results = []
            
            # Build a concise message that fits within SMS limits
            severity_icon = "🔴" if alert['severity'] == 'high' else "🟡" if alert['severity'] == 'medium' else "🔵"
            message_body = f"{severity_icon} DADiRCE Alert: {alert['attack_type']} attack detected from {alert['source_ip']}. Confidence: {int(alert['confidence']*100)}%. Check dashboard."
            
            for to_number in config['to_numbers']:
                try:
                    message = client.messages.create(
                        body=message_body,
                        from_=config['from_number'],
                        to=to_number
                    )
                    results.append({'to': to_number, 'sid': message.sid, 'status': message.status})
                except Exception as e:
                    logger.error(f"Failed to send SMS to {to_number}: {e}")
                    results.append({'to': to_number, 'error': str(e)})
            
            logger.info(f"SMS alerts processed: {len(results)}")
            return {'status': 'success', 'details': results}
            
        except Exception as e:
            logger.error(f"SMS system error: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def get_recent_alerts(self, limit: int = 50) -> List[Dict]:
        """Return the most recent alerts for the dashboard (thread-safe)."""
        with self.lock:
            return list(self.recent_alerts)[-limit:]
    
    def get_statistics(self) -> Dict:
        """Return a copy of the running alert statistics."""
        with self.lock:
            return self.stats.copy()
    
    def clear_alerts(self):
        """Clear the in-memory alert history (admin function)."""
        with self.lock:
            self.recent_alerts.clear()
            logger.info("Alert history cleared")


# ---------------------------------------------------------------------------
# Self-test — validates all alert channels when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    
    print("\n" + "="*70)
    print("ALERT SYSTEM TEST")
    print("="*70)
    
    alert_mgr = AlertManager()
    
    print("\n1. Testing TCP SYN flood alert...")
    result1 = alert_mgr.send_alert({
        'attack_type': 'TCP_SYN',
        'source_ip': '192.168.1.100',
        'confidence': 0.98,
        'timestamp': datetime.now().isoformat()
    })
    print(f"Alert sent: {result1['alert_id']}")
    print(f"Channels: {list(result1['channels'].keys())}")
    
    print("\n2. Testing UDP flood alert...")
    result2 = alert_mgr.send_alert({
        'attack_type': 'UDP',
        'source_ip': '10.0.0.50',
        'confidence': 0.95,
        'severity': 'high'
    })
    print(f"Alert sent: {result2['alert_id']}")
    
    print("\n3. Testing APPLICATION attack alert...")
    result3 = alert_mgr.send_alert({
        'attack_type': 'APPLICATION',
        'source_ip': '172.16.0.25',
        'confidence': 0.89,
        'severity': 'medium'
    })
    print(f"Alert sent: {result3['alert_id']}")
    
    print("\n4. Alert Statistics:")
    stats = alert_mgr.get_statistics()
    print(f"   Total alerts: {stats['total_alerts']}")
    print(f"   Alerts by type: {stats['alerts_by_type']}")
    print(f"   Alerts today: {stats['alerts_today']}")
    
    print("\n5. Recent Alerts (last 5):")
    recent = alert_mgr.get_recent_alerts(limit=5)
    for alert in recent:
        print(f"   • {alert['alert_id']}: {alert['attack_type']} from {alert['source_ip']} ({alert['severity']})")
    
    print("\n" + "="*70)
    print("ALERT SYSTEM TEST COMPLETE")
    print("="*70)
    print("\nConfiguration file created at: system/config/alert_config.json")
    print("\nTo enable email alerts:")
    print("  1. Edit system/config/alert_config.json")
    print("  2. Set 'enabled': true in email section")
    print("  3. Add your SMTP credentials")