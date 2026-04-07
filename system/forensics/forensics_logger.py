"""
Forensics Logger for DDoS Detection System

Provides encrypted, structured logging of all detected attacks with automatic log rotation, compression, and retention policies. 
Logs are written in JSONL format, encrypted at rest with Fernet (AES-128). 
Supports filtered searching, CSV export for incident response, and top-attacker analysis.
"""

import json
import gzip
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from loguru import logger
import pandas as pd
from collections import defaultdict
try:
    from cryptography.fernet import Fernet
except ImportError:
    Fernet = None
import base64
import os

class ForensicsLogger:
    """Handles encrypted forensic logging, search, and export of attack detections."""
    
    def __init__(self, log_dir='logs/forensics', retention_days=3):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.retention_days = retention_days
        self.current_log_file = None
        self.stats = defaultdict(int)
        
        # Load or generate the encryption key
        self.key_file = Path('system/config/forensics.key')
        self.cipher = self._load_cipher()
        
        # Set up today's log file and clean up old ones
        self._rotate_logs()
        
        logger.info(f"Forensics Logger initialized (retention: {retention_days} days)")

    def _load_cipher(self):
        """Load the Fernet encryption key from disk, or generate a new one.
        
        If the cryptography library isn't installed, encryption is silently disabled and logs are written in plaintext (with a warning).
        """
        if Fernet is None:
            logger.warning("Cryptography library not installed. Encryption disabled.")
            return None
            
        try:
            if not self.key_file.exists():
                self.key_file.parent.mkdir(parents=True, exist_ok=True)
                key = Fernet.generate_key()
                with open(self.key_file, 'wb') as f:
                    f.write(key)
                logger.info(f"Generated new forensics encryption key at {self.key_file}")
            else:
                with open(self.key_file, 'rb') as f:
                    key = f.read()
            return Fernet(key)
        except Exception as e:
            logger.error(f"Failed to initialize encryption: {e}")
            return None

    def _encrypt(self, data: str) -> str:
        """Encrypt a string before writing it to the log file."""
        if self.cipher:
            return self.cipher.encrypt(data.encode()).decode()
        return data

    def _decrypt(self, data: str) -> str:
        """Decrypt a line read from the log file.
        
        Falls back gracefully to returning the raw string if decryption fails
        """
        if self.cipher:
            try:
                return self.cipher.decrypt(data.encode()).decode()
            except Exception:
                return data
        return data
    
    def _rotate_logs(self):
        """Create a new log file for today and clean up expired logs."""
        today = datetime.now().strftime('%Y-%m-%d')
        self.current_log_file = self.log_dir / f'attacks_{today}.jsonl'
        self._cleanup_old_logs()
    
    def _cleanup_old_logs(self):
        """Remove logs older than the retention period.
        
        Logs are first compressed (gzip) to save disk space, then deleted once they exceed the retention window.
        """
        cutoff_date = datetime.now() - timedelta(days=self.retention_days)
        
        for log_file in self.log_dir.glob('attacks_*.jsonl*'):
            try:
                date_str = log_file.stem.replace('attacks_', '').replace('.jsonl', '')
                file_date = datetime.strptime(date_str, '%Y-%m-%d')
                
                if file_date < cutoff_date:
                    # Compress uncompressed logs before deletion
                    if not log_file.suffix == '.gz':
                        self._compress_log(log_file)
                    
                    # Delete compressed logs past retention
                    compressed_file = log_file.with_suffix('.jsonl.gz')
                    if compressed_file.exists():
                        file_age = (datetime.now() - file_date).days
                        if file_age > self.retention_days:
                            compressed_file.unlink()
                            logger.info(f"Deleted old log: {compressed_file.name}")
            
            except Exception as e:
                logger.error(f"Error processing log file {log_file}: {e}")
    
    def _compress_log(self, log_file: Path):
        """Gzip-compress a log file and remove the original."""
        try:
            compressed_file = log_file.with_suffix('.jsonl.gz')
            
            with open(log_file, 'rb') as f_in:
                with gzip.open(compressed_file, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            
            log_file.unlink()
            logger.info(f"Compressed log: {compressed_file.name}")
            
        except Exception as e:
            logger.error(f"Compression failed for {log_file}: {e}")
    
    def log_attack(self, detection_data: Dict) -> str:
        """Write a single attack detection to the current day's log file.
        
        Each entry is serialised as JSON, encrypted, and appended as a single line (JSONL format). 
        Returns the unique log entry ID.
        """
        # Rotate to a new file if it's the next day
        today = datetime.now().strftime('%Y-%m-%d')
        if not str(self.current_log_file).endswith(f'{today}.jsonl'):
            self._rotate_logs()
        
        log_entry = self._create_log_entry(detection_data)
        
        try:
            serialized = json.dumps(log_entry)
            encrypted = self._encrypt(serialized)
            with open(self.current_log_file, 'a') as f:
                f.write(encrypted + '\n')
            
            # Update in-memory statistics
            self.stats['total_logs'] += 1
            self.stats[f'attacks_{detection_data["attack_type"]}'] += 1
            
            logger.debug(f"Attack logged: {log_entry['log_id']}")
            return log_entry['log_id']
            
        except Exception as e:
            logger.error(f"Failed to write log entry: {e}")
            return None
    
    def _create_log_entry(self, detection_data: Dict) -> Dict:
        """Build a structured log entry with all forensic fields.
        
        Includes network details, model metadata, traffic statistics, and calculated metrics like packets-per-second.
        """
        timestamp = detection_data.get('timestamp', datetime.now().isoformat())
        log_id = f"LOG-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        
        log_entry = {
            'log_id': log_id,
            'timestamp': timestamp,
            'date': timestamp.split('T')[0],
            'time': timestamp.split('T')[1] if 'T' in timestamp else '',
            
            # Attack classification
            'attack_type': detection_data.get('attack_type', 'UNKNOWN'),
            'severity': detection_data.get('severity', 'medium'),
            'confidence': detection_data.get('confidence', 0.0),
            'model_used': detection_data.get('model_used', 'Unknown'),
            
            # Network details
            'source_ip': detection_data.get('source_ip', 'unknown'),
            'destination_ip': detection_data.get('destination_ip', 'unknown'),
            'source_port': detection_data.get('source_port', 0),
            'destination_port': detection_data.get('destination_port', 0),
            'protocol': detection_data.get('protocol', 'unknown'),
            
            # Traffic volume
            'packet_count': detection_data.get('packet_count', 0),
            'byte_count': detection_data.get('byte_count', 0),
            'duration': detection_data.get('duration', 0.0),
            'packets_per_second': detection_data.get('packet_count', 0) / max(detection_data.get('duration', 1), 0.001),
            
            # Raw feature snapshot for post-hoc analysis
            'features': detection_data.get('features', {}),
            
            # Analyst workflow fields
            'mitigation_applied': detection_data.get('mitigation_applied', False),
            'false_positive': detection_data.get('false_positive', False),
            'analyst_notes': detection_data.get('analyst_notes', '')
        }
        
        return log_entry
    
    def search_logs(self, 
                    start_date: Optional[str] = None,
                    end_date: Optional[str] = None,
                    attack_type: Optional[str] = None,
                    source_ip: Optional[str] = None,
                    min_confidence: float = 0.0,
                    limit: int = 100) -> List[Dict]:
        """Search forensic logs with optional filters.
        
        Reads through all log files in the specified date range (or all files if no range is given), 
        Decrypting each line and applying the filters.
        Stops early once the result limit is reached.
        """
        results = []
        
        log_files = self._get_log_files_in_range(start_date, end_date)
        
        for log_file in log_files:
            try:
                # Handle both compressed (.gz) and uncompressed files
                if log_file.suffix == '.gz':
                    with gzip.open(log_file, 'rt') as f:
                        lines = f.readlines()
                else:
                    with open(log_file, 'r') as f:
                        lines = f.readlines()
                
                for line in lines:
                    try:
                        decrypted_line = self._decrypt(line.strip())
                        entry = json.loads(decrypted_line)
                        
                        # Skip entries without a meaningful source IP
                        if not entry.get('source_ip') or entry['source_ip'] == 'unknown':
                            continue
                            
                        # Apply each filter
                        if attack_type and entry['attack_type'] != attack_type:
                            continue
                                                
                        if source_ip and source_ip not in entry['source_ip']:
                            continue
                        
                        if entry['confidence'] < min_confidence:
                            continue
                        
                        results.append(entry)
                        
                        if len(results) >= limit:
                            return results
                    
                    except json.JSONDecodeError:
                        continue
            
            except Exception as e:
                logger.error(f"Error reading log file {log_file}: {e}")
                continue
        
        return results
    
    def _get_log_files_in_range(self, start_date: Optional[str], end_date: Optional[str]) -> List[Path]:
        """Identify which log files fall within the requested date range."""
        all_logs = sorted(self.log_dir.glob('attacks_*.jsonl*'))
        
        if not start_date and not end_date:
            return all_logs
        
        filtered_logs = []
        
        for log_file in all_logs:
            try:
                date_str = log_file.stem.replace('attacks_', '').replace('.jsonl', '')
                file_date = datetime.strptime(date_str, '%Y-%m-%d')
                
                if start_date:
                    start_dt = datetime.strptime(start_date, '%Y-%m-%d')
                    if file_date < start_dt:
                        continue
                
                if end_date:
                    end_dt = datetime.strptime(end_date, '%Y-%m-%d')
                    if file_date > end_dt:
                        continue
                
                filtered_logs.append(log_file)
            
            except Exception:
                continue
        
        return filtered_logs
    
    def get_statistics(self, date: Optional[str] = None) -> Dict:
        """Calculate aggregate attack statistics from the log files.
        
        Returns counts by type, severity, and hour, plus unique IP counts and average confidence. 
        Optionally scoped to a specific date.
        """
        if date:
            logs = self.search_logs(start_date=date, end_date=date, limit=100000)
        else:
            logs = self.search_logs(limit=100000)
        
        stats = {
            'total_attacks': len(logs),
            'attacks_today': 0,
            'by_type': defaultdict(int),
            'by_severity': defaultdict(int),
            'by_hour': defaultdict(int),
            'unique_source_ips': set(),
            'avg_confidence': 0.0,
            'total_packets': 0,
            'total_bytes': 0
        }
        
        total_confidence = 0.0
        today_str = datetime.now().strftime('%Y-%m-%d')
        
        for log in logs:
            stats['by_type'][log['attack_type']] += 1
            stats['by_severity'][log['severity']] += 1
            
            if log.get('date') == today_str or log.get('timestamp', '').startswith(today_str):
                stats['attacks_today'] += 1
            
            # Extract the hour from the timestamp for the hourly distribution chart
            hour = log['timestamp'].split('T')[1][:2] if 'T' in log['timestamp'] else '00'
            stats['by_hour'][hour] += 1
            
            stats['unique_source_ips'].add(log['source_ip'])
            total_confidence += log['confidence']
            stats['total_packets'] += log.get('packet_count', 0)
            stats['total_bytes'] += log.get('byte_count', 0)
        
        if logs:
            stats['avg_confidence'] = total_confidence / len(logs)
        
        # Convert set and defaultdicts to JSON-serialisable types
        stats['unique_source_ips'] = len(stats['unique_source_ips'])
        stats['by_type'] = dict(stats['by_type'])
        stats['by_severity'] = dict(stats['by_severity'])
        stats['by_hour'] = dict(stats['by_hour'])
        
        return stats
    
    def export_to_csv(self, output_file: str, **search_filters) -> bool:
        """Export filtered logs to a CSV file for offline incident response analysis."""
        try:
            logs = self.search_logs(**search_filters)
            
            if not logs:
                logger.warning("No logs found matching criteria")
                return False
            
            df = pd.DataFrame(logs)
            
            # Drop the nested features dict since it doesn't flatten well into CSV
            if 'features' in df.columns:
                df = df.drop(columns=['features'])
            
            df.to_csv(output_file, index=False)
            logger.info(f"Exported {len(logs)} log entries to {output_file}")
            
            return True
        
        except Exception as e:
            logger.error(f"CSV export failed: {e}")
            return False
    
    def get_top_attackers(self, limit: int = 10, days: int = 1) -> List[Dict]:
        """Identify the most prolific attacking IP addresses over a time window."""
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        logs = self.search_logs(start_date=start_date, limit=100000)
        
        ip_counts = defaultdict(int)
        ip_details = {}
        
        for log in logs:
            ip = log['source_ip']
            ip_counts[ip] += 1
            
            if ip not in ip_details:
                ip_details[ip] = {
                    'source_ip': ip,
                    'attack_count': 0,
                    'attack_types': set(),
                    'first_seen': log['timestamp'],
                    'last_seen': log['timestamp']
                }
            
            ip_details[ip]['attack_count'] += 1
            ip_details[ip]['attack_types'].add(log['attack_type'])
            ip_details[ip]['last_seen'] = log['timestamp']
        
        # Convert sets to lists for JSON serialisation
        for ip in ip_details:
            ip_details[ip]['attack_types'] = list(ip_details[ip]['attack_types'])
        
        # Return the top N by attack count
        top_ips = sorted(ip_details.values(), key=lambda x: x['attack_count'], reverse=True)[:limit]
        
        return top_ips


# ---------------------------------------------------------------------------
# Self-test — exercises all forensics operations when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    
    print("\n" + "="*70)
    print("FORENSICS LOGGING SYSTEM TEST")
    print("="*70)
    
    forensics = ForensicsLogger(retention_days=3)
    
    print("\n1. Logging attack detections...")
    
    attacks = [
        {
            'attack_type': 'TCP_SYN',
            'source_ip': '192.168.1.100',
            'destination_ip': '10.0.0.1',
            'source_port': 54321,
            'destination_port': 80,
            'protocol': 'TCP',
            'confidence': 0.98,
            'model_used': 'Decision Tree',
            'packet_count': 5000,
            'byte_count': 250000,
            'duration': 15.5,
            'severity': 'high'
        },
        {
            'attack_type': 'UDP',
            'source_ip': '10.0.0.50',
            'destination_ip': '10.0.0.1',
            'source_port': 12345,
            'destination_port': 53,
            'protocol': 'UDP',
            'confidence': 0.95,
            'model_used': 'Random Forest',
            'packet_count': 8000,
            'byte_count': 400000,
            'duration': 20.0,
            'severity': 'high'
        },
        {
            'attack_type': 'APPLICATION',
            'source_ip': '172.16.0.25',
            'destination_ip': '10.0.0.1',
            'source_port': 45678,
            'destination_port': 443,
            'protocol': 'HTTP',
            'confidence': 0.89,
            'model_used': 'Hybrid Voting',
            'packet_count': 3000,
            'byte_count': 150000,
            'duration': 10.0,
            'severity': 'medium'
        }
    ]
    
    for attack in attacks:
        log_id = forensics.log_attack(attack)
        print(f"Logged: {log_id} - {attack['attack_type']}")
    
    print("\n2. Searching logs...")
    results = forensics.search_logs(attack_type='TCP_SYN', limit=10)
    print(f"   Found {len(results)} TCP_SYN attacks")
    
    print("\n3. Attack Statistics:")
    stats = forensics.get_statistics()
    print(f"   Total attacks: {stats['total_attacks']}")
    print(f"   By type: {stats['by_type']}")
    print(f"   By severity: {stats['by_severity']}")
    print(f"   Avg confidence: {stats['avg_confidence']:.2%}")
    print(f"   Unique IPs: {stats['unique_source_ips']}")
    
    print("\n4. Top Attackers:")
    top_attackers = forensics.get_top_attackers(limit=5)
    for i, attacker in enumerate(top_attackers, 1):
        print(f"   {i}. {attacker['source_ip']}: {attacker['attack_count']} attacks")
        print(f"      Types: {', '.join(attacker['attack_types'])}")
    
    print("\n5. Exporting to CSV...")
    if forensics.export_to_csv('logs/attack_report.csv'):
        print("CSV export successful: logs/attack_report.csv")
    
    print("\n" + "="*70)
    print("FORENSICS LOGGING TEST COMPLETE")
    print("="*70)
    print(f"\nLog files location: {forensics.log_dir}")
    print(f"Current log file: {forensics.current_log_file.name}")
