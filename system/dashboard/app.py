"""
DDoS Detection System - Web Dashboard

This is the main Flask application that ties together authentication, real-time detection, alerting, forensics logging, and the chatbot into a single web interface.
All routes are protected by session-based authentication with role-based access control (admin, analyst).
"""

from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash, send_file
from functools import wraps
import sys
import os
import psutil
from datetime import datetime
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).parent.parent))
from alerts.alert_manager import AlertManager
from forensics.forensics_logger import ForensicsLogger
from detection.model_service import model_service
from detection.traffic_simulator import TrafficSimulator
from detection.packet_sniffer import PacketSniffer
import subprocess
import threading
import json

# ---------------------------------------------------------------------------
# Initialise core services
# ---------------------------------------------------------------------------
traffic_simulator = TrafficSimulator('data/processed/cleaned_dataset.csv')

sys.path.append(str(Path(__file__).parent.parent))
from auth.auth_manager import AuthenticationManager

app = Flask(__name__, 
            template_folder='../templates',
            static_folder='../static')
# Secret key used for Flask session cookies
app.secret_key = 'fyp-secure-key-2026'

# Register the chatbot's routes under the main app
from chatbot import chatbot_bp
app.register_blueprint(chatbot_bp)

# Spin up authentication, alerting, forensics, and packet sniffing managers
auth_manager = AuthenticationManager()
alert_manager = AlertManager()
forensics_logger = ForensicsLogger()
packet_sniffer = PacketSniffer(model_service, alert_manager, forensics_logger, traffic_simulator)


# ---------------------------------------------------------------------------
# Authentication decorator — ensures a user is logged in before accessing any protected route.
# If their session has expired, they get redirected back to the login page.
# ---------------------------------------------------------------------------
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'session_token' not in session:
            flash('Please login to access this page', 'warning')
            return redirect(url_for('login'))
        
        # Double-check the session token is still valid (not expired or revoked)
        session_data = auth_manager.validate_session(session['session_token'])
        if not session_data:
            session.clear()
            flash('Session expired. Please login again', 'warning')
            return redirect(url_for('login'))
        
        return f(*args, **kwargs)
    return decorated_function

# ===========================================================================
# Page Routes
# ===========================================================================

@app.route('/')
def index():
    """Home page — redirect to dashboard if logged in, otherwise show login."""
    if 'session_token' in session:
        session_data = auth_manager.validate_session(session['session_token'])
        if session_data:
            return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Handle the login form: validate credentials and create a session."""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        ip_address = request.remote_addr
        
        # Authenticate against the user store
        session_token = auth_manager.authenticate(username, password, ip_address)
        
        if session_token:
            # Stash session info in the Flask session cookie
            session['session_token'] = session_token
            session_data = auth_manager.validate_session(session_token)
            session['username'] = session_data['username']
            session['role'] = session_data['role']
            
            flash(f'Welcome back, {username}!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    """Destroy the user's session and redirect to login."""
    if 'session_token' in session:
        auth_manager.logout(session['session_token'])
    session.clear()
    flash('Logged out successfully', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    """Main dashboard showing system status, traffic metrics, and alerts."""
    username = session.get('username')
    role = session.get('role')
    return render_template('dashboard_enhanced.html', username=username, role=role)

# ===========================================================================
# System Health & Status APIs
# ===========================================================================

@app.route('/api/status')
@login_required
def api_status():
    """Return basic system status information as JSON."""
    return jsonify({
        "status": "operational",
        "active_sessions": auth_manager.get_active_sessions(),
        "user": session.get('username'),
        "role": session.get('role')
    })

@app.route('/api/system/health')
@login_required
def api_system_health():
    """Collect real-time CPU, RAM, and process-level metrics.
    
    Uses psutil to read both system-wide and per-process resource usage.
    The process CPU is normalised by core count for a more meaningful percentage.
    """
    try:
        # System-wide readings 
        sys_cpu = psutil.cpu_percent(interval=0.5)
        sys_ram = psutil.virtual_memory()
        
        # Process's resource footprint
        process = psutil.Process(os.getpid())
        proc_cpu = process.cpu_percent(interval=None) / psutil.cpu_count()
        proc_mem = process.memory_info()
        
        return jsonify({
            'cpu': {
                'system': sys_cpu,
                'process': round(proc_cpu, 2)
            },
            'ram': {
                'system_percent': sys_ram.percent,
                'system_total_gb': round(sys_ram.total / (1024**3), 1),
                'process_mb': round(proc_mem.rss / (1024**2), 1),
                'process_percent': round(process.memory_percent(), 2)
            },
            'model_active': packet_sniffer.running
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ===========================================================================
# Alert Routes & APIs
# ===========================================================================

@app.route('/alerts')
@login_required
def alerts_page():
    """Alerts page showing recent detections and aggregate statistics."""
    recent_alerts = alert_manager.get_recent_alerts(limit=50)
    stats = alert_manager.get_statistics()
    return render_template('alerts.html', 
                         alerts=recent_alerts,
                         stats=stats,
                         username=session.get('username'),
                         role=session.get('role'))

@app.route('/api/alerts/recent')
@login_required
def api_recent_alerts():
    """Return the most recent alerts as JSON."""
    limit = request.args.get('limit', 20, type=int)
    alerts = alert_manager.get_recent_alerts(limit=limit)
    return jsonify({'alerts': alerts})

@app.route('/api/alerts/stats')
@login_required
def api_alert_stats():
    """Return aggregate alert statistics (counts by type, severity, etc.)."""
    stats = alert_manager.get_statistics()
    return jsonify(stats)

@app.route('/api/alerts/test', methods=['POST'])
@login_required
def api_test_alert():
    """Fire a test alert to verify all notification channels. Admin only."""
    if session.get('role') != 'admin':
        return jsonify({'error': 'Unauthorized'}), 403
    
    from datetime import datetime
    result = alert_manager.send_alert({
        'attack_type': 'TCP_SYN',
        'source_ip': '192.168.1.100',
        'confidence': 0.98,
        'timestamp': datetime.now().isoformat(),
        'model_used': 'Test Mode'
    })
    
    return jsonify(result)

# ===========================================================================
# Forensics Routes & APIs
# ===========================================================================

@app.route('/forensics')
@login_required
def forensics_page():
    """Forensics page for historical attack analysis and incident investigation."""
    logs = forensics_logger.search_logs(limit=50)
    stats = forensics_logger.get_statistics()
    top_attackers = forensics_logger.get_top_attackers(limit=10, days=7)
    
    return render_template('forensics.html',
                         logs=logs,
                         stats=stats,
                         top_attackers=top_attackers,
                         username=session.get('username'),
                         role=session.get('role'))

@app.route('/api/forensics/search', methods=['GET', 'POST'])
@login_required
def api_forensics_search():
    """Search forensic logs with optional filters (date range, IP, attack type)."""
    if request.method == 'POST':
        data = request.get_json() or {}
    else:
        data = {
            'start_date': request.args.get('start_date'),
            'end_date': request.args.get('end_date'),
            'attack_type': request.args.get('attack_type'),
            'source_ip': request.args.get('source_ip'),
            'min_confidence': request.args.get('min_confidence', 0.0),
            'limit': request.args.get('limit', 100)
        }
    
    limit = int(data.get('limit') or 100)
    min_conf = float(data.get('min_confidence') or 0.0)
    
    results = forensics_logger.search_logs(
        start_date=data.get('start_date'),
        end_date=data.get('end_date'),
        attack_type=data.get('attack_type'),
        source_ip=data.get('source_ip'),
        min_confidence=min_conf,
        limit=limit
    )
    
    return jsonify({'results': results, 'count': len(results)})

@app.route('/api/forensics/export', methods=['GET'])
@login_required
def api_forensics_export():
    """Export filtered forensic logs to a downloadable CSV file."""
    filename = f'export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    output_path = os.path.join(os.getcwd(), 'logs', filename)
    
    print(f"📂 Exporting forensics data to: {output_path}")
    
    limit = request.args.get('limit', 100000)
    try:
        limit = int(limit)
    except (ValueError, TypeError):
        limit = 100000

    success = forensics_logger.export_to_csv(
        output_path,
        start_date=request.args.get('start_date'),
        end_date=request.args.get('end_date'),
        attack_type=request.args.get('attack_type'),
        source_ip=request.args.get('source_ip'),
        limit=limit
    )
    
    if success:
        return send_file(output_path, as_attachment=True, download_name=filename)
    else:
        print("Export failed in forensics_logger")
        return jsonify({'status': 'failed'}), 500

@app.route('/api/forensics/stats')
@login_required
def api_forensics_stats():
    """Return forensic statistics, optionally filtered by date."""
    date = request.args.get('date')
    stats = forensics_logger.get_statistics(date=date)
    return jsonify(stats)

@app.route('/api/forensics/top-attackers')
@login_required
def api_top_attackers():
    """Return the top attacking IP addresses over a given time window."""
    days = request.args.get('days', 7, type=int)
    limit = request.args.get('limit', 10, type=int)
    
    attackers = forensics_logger.get_top_attackers(limit=limit, days=days)
    return jsonify({'attackers': attackers})

# ===========================================================================
# Admin-Only Pages
# ===========================================================================

@app.route('/testing')
@login_required
def testing_page():
    """System testing and validation page. Admin only."""
    if session.get('role') != 'admin':
        flash('Unauthorized Access. Administrator rights are required.', 'danger')
        return redirect(url_for('dashboard'))
        
    return render_template('testing.html',
                         username=session.get('username'),
                         role=session.get('role'))

@app.route('/users')
@login_required
def users_page():
    """User management page for creating/deleting analyst accounts. Admin only."""
    if session.get('role') != 'admin':
        flash('Unauthorized Access. Administrator rights are required.', 'danger')
        return redirect(url_for('dashboard'))
        
    return render_template('users.html',
                         username=session.get('username'),
                         role=session.get('role'))

# ===========================================================================
# User Management APIs (Admin Only)
# ===========================================================================

@app.route('/api/users', methods=['GET'])
@login_required
def api_get_users():
    """List all users (passwords excluded). Admin only."""
    if session.get('role') != 'admin':
        return jsonify({'error': 'Unauthorized'}), 403
    return jsonify(auth_manager.get_all_users())

@app.route('/api/users/create', methods=['POST'])
@login_required
def api_create_user():
    """Create a new user account. Admin only."""
    if session.get('role') != 'admin':
        return jsonify({'error': 'Unauthorized'}), 403
        
    data = request.json
    success = auth_manager.register_user(
        username=data.get('username'),
        password=data.get('password'),
        email=data.get('email', ''),
        role=data.get('role', 'analyst')
    )
    
    if success:
        return jsonify({'status': 'success'})
    return jsonify({'error': 'User already exists or creation failed'}), 400

@app.route('/api/users/<username>', methods=['DELETE'])
@login_required
def api_delete_user(username):
    """Delete a user account (cannot delete the last admin). Admin only."""
    if session.get('role') != 'admin':
        return jsonify({'error': 'Unauthorized'}), 403
        
    success = auth_manager.delete_user(username)
    if success:
        return jsonify({'status': 'success'})
    return jsonify({'error': 'Deletion failed (cannot delete last admin)'}), 400

@app.route('/api/users/<username>/alerts', methods=['POST'])
@login_required
def api_update_user_alerts(username):
    """Update a user's alert contact details and sync with the global alert config."""
    if session.get('role') != 'admin':
        return jsonify({'error': 'Unauthorized'}), 403
        
    data = request.json
    
    users = auth_manager._load_users()
    if username not in users:
        return jsonify({'error': 'User not found'}), 404
        
    user = users[username]
    old_email = user.get('email', '')
    old_phone = user.get('phone', '')
    old_webhook = user.get('webhook_url', '')
    
    new_email = data.get('email', '')
    new_phone = data.get('phone', '')
    new_webhook = data.get('webhook_url', '')
    
    # Persist the updated contact info on the user record
    users[username]['email'] = new_email
    users[username]['phone'] = new_phone
    users[username]['webhook_url'] = new_webhook
    auth_manager._save_users(users)
    
    # Mirror the changes into the global alert configuration so notifications go to the right places
    alert_manager.sync_user_alerts(
        old_email=old_email, old_phone=old_phone, old_webhook=old_webhook,
        new_email=new_email, new_phone=new_phone, new_webhook=new_webhook,
        enabled=True
    )
    
    return jsonify({'status': 'success'})

# ===========================================================================
# Model Detection Endpoints
# ===========================================================================

@app.route('/api/model/info')
@login_required
def model_info():
    """Return metadata about the loaded detection models."""
    return jsonify(model_service.get_model_info())

@app.route('/api/detection/predict', methods=['POST'])
@login_required
def predict_traffic():
    """Accept raw feature data and return the model's prediction.
    
    High-confidence detections are automatically logged to the forensics
    system and trigger alerts if severity is high.
    """
    try:
        data = request.json
        features = np.array(data.get('features', []))
        
        if features.size == 0:
            return jsonify({'error': 'No features provided'}), 400
        
        audit_prob = data.get('audit_probability', 0.01)
        result = model_service.predict(features, audit_probability=audit_prob)
        
        # Log high-confidence detections for forensic analysis
        if result['confidence'] > 0.90:
            metadata = data.get('metadata', {})
            forensics_logger.log_attack({
                'attack_type': result['attack_type'],
                'source_ip': metadata.get('source_ip', 'unknown'),
                'destination_ip': metadata.get('destination_ip', 'unknown'),
                'destination_port': metadata.get('destination_port', 0),
                'confidence': result['confidence'],
                'model': 'Hybrid CNN-RF'
            })
            
            # Fire an alert if this qualifies as a high-severity event
            if result['severity'] == 'high':
                alert_manager.send_alert({
                    'attack_type': result['attack_type'],
                    'source_ip': metadata.get('source_ip', 'unknown'),
                    'confidence': result['confidence'],
                    'severity': result['severity']
                })
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/detection/simulate', methods=['POST'])
@login_required
def simulate_traffic():
    """Pull a random sample from the test dataset, run it through the model, and return both the prediction and the original label for comparison.
    """
    try:
        traffic = traffic_simulator.generate_random_traffic()
        
        audit_prob = request.json.get('audit_probability', 0.01) if request.json else 0.01
        result = model_service.predict(traffic['features'], audit_probability=audit_prob)
        
        # Attach metadata so the caller can see the true label and source info
        result['metadata'] = {
            'source_ip': traffic['source_ip'],
            'destination_ip': traffic['destination_ip'],
            'destination_port': traffic['destination_port'],
            'packet_size': traffic['packet_size'],
            'true_attack_type': traffic['true_attack_type']
        }
        
        # Let the caller know if the model got it right
        result['correct'] = (result['attack_type'] == traffic['true_attack_type'])
        
        # Optionally log and alert
        log_enabled = request.json.get('log', True) if request.json else True
        
        if log_enabled and result['confidence'] > 0.90:
            forensics_logger.log_attack({
                'attack_type': result['attack_type'],
                'source_ip': traffic['source_ip'],
                'destination_ip': traffic['destination_ip'],
                'destination_port': traffic['destination_port'],
                'confidence': result['confidence'],
                'model': 'Hybrid CNN-RF'
            })
            
            if result['severity'] == 'high':
                alert_manager.send_alert({
                    'attack_type': result['attack_type'],
                    'source_ip': traffic['source_ip'],
                    'confidence': result['confidence'],
                    'severity': result['severity']
                })
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/detection/burst', methods=['POST'])
@login_required
def simulate_burst():
    """Simulate a burst of attacks of a specific type (e.g. TCP_SYN) and run each one through the detection pipeline. 
    Useful for stress testing the alerting and forensics subsystems.
    """
    try:
        data = request.json
        attack_type = data.get('attack_type', 'TCP_SYN')
        count = min(int(data.get('count', 5)), 20)  # Cap at 20 to prevent overload
        
        burst = traffic_simulator.generate_attack_burst(attack_type, count)
        
        results = []
        for traffic in burst:
            result = model_service.predict(traffic['features'])
            result['metadata'] = {
                'source_ip': traffic['source_ip'],
                'destination_port': traffic['destination_port']
            }
            results.append(result)
            
            # Log and alert for each detection individually
            log_enabled = data.get('log', True)
            if log_enabled and result['confidence'] > 0.90:
                forensics_logger.log_attack({
                    'attack_type': result['attack_type'],
                    'source_ip': traffic['source_ip'],
                    'destination_port': traffic['destination_port'],
                    'confidence': result['confidence'],
                    'model': 'Hybrid CNN-RF'
                })
                
                # Send alerts for high-severity or very confident detections
                if result.get('severity') == 'high' or result['confidence'] > 0.95:
                    alert_manager.send_alert({
                        'attack_type': result['attack_type'],
                        'source_ip': traffic['source_ip'],
                        'confidence': result['confidence'],
                        'severity': result.get('severity', 'high')
                    })
        
        return jsonify({
            'total': len(results),
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ====================================================================================================
# Test Runner — runs automated test scripts in a background thread and displays their output to the UI
# ====================================================================================================

test_output = []
test_running = False

def run_test_script(num_tests=100, script_name='test_endpoints.py'):
    """Execute a test script as a subprocess and capture its stdout line by line."""
    global test_output, test_running
    
    test_running = True
    
    if script_name in ['test_escalation.py', 'test_anomaly.py']:
        test_output = [f"Starting {script_name}...\n"]
    else:
        test_output = [f"Starting {script_name} with {num_tests} predictions...\n"]
    
    try:
        # Force UTF-8 encoding so emojis and special characters render correctly
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        
        process = subprocess.Popen(
            [sys.executable, script_name, str(num_tests)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            encoding='utf-8',
            errors='replace',
            bufsize=1,
            env=env
        )
        
        for line in process.stdout:
            test_output.append(line)
        
        process.wait()
        test_output.append(f"\nTest completed with exit code {process.returncode}\n")
        
    except Exception as e:
        test_output.append(f"\nError running tests: {e}\n")
    
    finally:
        test_running = False

@app.route('/api/test/run', methods=['POST'])
@login_required
def run_tests():
    """Kick off a test script in a background thread. Returns immediately."""
    global test_running
    
    if test_running:
        return jsonify({'error': 'Tests already running'}), 400
    
    data = request.json or {}
    num_tests = min(int(data.get('num_tests', 100)), 500)
    test_type = data.get('test_type', 'standard')
    
    # Map test type names to their script paths
    script_map = {
        'standard': 'tests/test_endpoints.py',
        'escalation': 'tests/test_escalation.py',
        'anomaly': 'tests/test_anomaly.py'
    }
    
    script_name = script_map.get(test_type, 'test_endpoints.py')
    
    thread = threading.Thread(target=run_test_script, args=(num_tests, script_name))
    thread.daemon = True
    thread.start()
    
    return jsonify({'message': 'Tests started', 'num_tests': num_tests, 'script': script_name})


# ===========================================================================
# Test Status & Results Endpoints
# ===========================================================================

@app.route('/api/test/status')
@login_required
def test_status():
    """Poll the current test output and running state."""
    global test_output, test_running
    
    return jsonify({
        'running': test_running,
        'output': ''.join(test_output),
        'lines': len(test_output)
    })

@app.route('/api/test/results')
@login_required
def test_results():
    """Return the saved JSON results from the most recent test run.
    
    Serves the correct results file based on the test_type query parameter.
    """
    test_type = request.args.get('test_type', 'standard')
    
    results_map = {
        'standard': 'tests/test_results.json',
        'escalation': 'tests/escalation_results.json',
        'anomaly': 'tests/anomaly_results.json'
    }
    
    results_file = results_map.get(test_type, 'tests/test_results.json')
    
    try:
        with open(results_file, 'r') as f:
            results = json.load(f)
        return jsonify(results)
    except FileNotFoundError:
        return jsonify({'error': 'No test results available'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ===========================================================================
# Live Monitor — controls the real-time packet sniffer
# ===========================================================================

@app.route('/live_monitor')
def live_monitor_page():
    """Live network monitor page with start/stop controls."""
    return render_template('live_monitor.html', username=session.get('username'), role=session.get('role'))

@app.route('/api/live/start', methods=['POST'])
def start_sniffer():
    """Start capturing and analysing live network packets."""
    try:
        packet_sniffer.start()
        return jsonify({'status': 'success', 'message': 'Sniffer started'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/live/stop', methods=['POST'])
def stop_sniffer():
    """Stop the packet sniffer."""
    packet_sniffer.stop()
    return jsonify({'status': 'success', 'message': 'Sniffer stopped'})

@app.route('/api/live/stats')
def live_stats():
    """Return current sniffer statistics (packets captured, active flows, etc.)."""
    return jsonify({
        'running': packet_sniffer.running,
        'packets_captured': packet_sniffer.packets_captured,
        'active_flows': len(packet_sniffer.active_flows),
        'detected_attacks': packet_sniffer.detected_attacks
    })

# ===========================================================================
# Application Entry Point
# ===========================================================================

if __name__ == '__main__':
    print("\nStarting DADiRCE Web Application...")
    print("="*50)
    
    # Load the ML models into memory so it's ready to make predictions
    if model_service.load_models():
        print("Model service ready")
    else:
        print("Model service failed to load - predictions disabled")
    
    # Load the test dataset for the traffic simulator
    if traffic_simulator.load_test_data():
        print("Traffic simulator ready")
    else:
        print("Traffic simulator failed - using fallback mode")
    
    # Attempt to load or generate SSL certificates for HTTPS
    ssl_context = None
    try:
        import sys
        from pathlib import Path
        sys.path.append(str(Path(__file__).parent.parent))
        from utils.cert_manager import CertManager
        
        cert_mgr = CertManager()
        cert_file, key_file = cert_mgr.ensure_certs()
        ssl_context = (cert_file, key_file)
        print(f"SSL Certificates loaded")
    except Exception as e:
        print(f"SSL Configuration failed: {e}")
        print("Falling back to HTTP")

    print("="*50)
    protocol = "https" if ssl_context else "http"
    print(f"\nServer starting on {protocol}://127.0.0.1:5000")
    print("Default login: admin / admin123\n")
    
    # Ensure child processes inherit UTF-8 encoding
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    # Debug mode is enabled for demonstration purposes
    app.run(debug=True, host='0.0.0.0', port=5000, ssl_context=ssl_context)