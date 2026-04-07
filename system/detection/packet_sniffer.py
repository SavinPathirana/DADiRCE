"""
Real-Time Packet Sniffer and Flow Analyser

Uses Scapy to capture live network packets, 
Groups them into flows by 5-tuple (src_ip, src_port, dst_ip, dst_port, protocol), 
Extracts the same CICFlowMeter style features the models were trained on, 
and runs each completed flow through the detection pipeline. 
If Scapy isn't available (e.g. on Windows without admin rights), 
It falls back to a mock mode that simulates realistic packet capture for demonstration purposes.
"""
import threading
import time
import pandas as pd
import numpy as np
import collections
from datetime import datetime
import logging

try:
    from scapy.all import sniff, IP, TCP, UDP, conf
except ImportError:
    print("Warning: Scapy not installed. Real-time sniffing will function in mock mode.")
    sniff = None

class TrafficFlow:
    """Represents a single network flow and accumulates per-packet statistics.
    
    Each flow is identified by a 5-tuple (src_ip, src_port, dst_ip, dst_port, protocol). 
    As packets arrive, this class tracks timing, lengths, flags, and inter-arrival times — the same features CICFlowMeter extracts.
    """
    def __init__(self, start_time, flow_id):
        self.flow_id = flow_id
        self.start_time = start_time
        self.last_seen = start_time
        
        # Packet counters and length tracking
        self.count = 0
        self.fwd_packets = 0
        self.total_fwd_len = 0
        self.pkt_lengths = []
        self.fwd_pkt_lengths = []
        self.iats = []          # Inter-arrival times between consecutive packets
        self.fwd_iats = []
        self.ack_flags = 0
        self.init_win_bytes = 0
        self.act_data_pkt_fwd = 0
        
        # Periods where the flow goes quiet (gap > 1 second)
        self.idle_times = []
    
    def update(self, packet, timestamp):
        """Incorporate a new packet into this flow's running statistics."""
        # Calculate how long it's been since the last packet in this flow
        iat = timestamp - self.last_seen
        if self.count > 0:
            self.iats.append(iat)
            # A gap longer than 1 second counts as an idle period
            if iat > 1.0:
                self.idle_times.append(iat)
        
        self.last_seen = timestamp
        self.count += 1
        
        # Track packet length (includes headers)
        length = len(packet)
        self.pkt_lengths.append(length)
        
        # For simplicity in this demo, treats all captured packets as the "forward" direction since listening is done on the victim's interface
        self.fwd_packets += 1
        self.total_fwd_len += length
        self.fwd_pkt_lengths.append(length)
        if self.count > 1:
            self.fwd_iats.append(iat)
            
        # Track TCP-specific metadata
        if TCP in packet:
            flags = packet[TCP].flags
            if 'A' in flags:
                self.ack_flags += 1
            # Capture the initial TCP window size (first packet only)
            if self.count == 1:
                self.init_win_bytes = packet[TCP].window
                
        # Count packets that carry actual payload data (beyond just headers)
        header_len = 0
        if IP in packet: header_len += 20
        if TCP in packet: header_len += 20
        elif UDP in packet: header_len += 8
        
        if length > header_len:
            self.act_data_pkt_fwd += 1

    def to_features(self):
        """Convert accumulated flow statistics into the model's expected feature vector.
        
        Returns a dictionary with exactly the same feature names and ordering that the model was trained on.
        """
        duration = self.last_seen - self.start_time
        if duration == 0: duration = 1e-6  # Prevent division by zero
        
        # Compute aggregate statistics from the raw lists
        pkt_len_mean = np.mean(self.pkt_lengths) if self.pkt_lengths else 0
        fwd_pkt_len_mean = np.mean(self.fwd_pkt_lengths) if self.fwd_pkt_lengths else 0
        
        flow_bytes_s = sum(self.pkt_lengths) / duration
        
        iat_mean = np.mean(self.iats) if self.iats else 0
        iat_std = np.std(self.iats) if self.iats else 0
        iat_max = np.max(self.iats) if self.iats else 0
        
        fwd_iat_total = sum(self.fwd_iats)
        fwd_iat_mean = np.mean(self.fwd_iats) if self.fwd_iats else 0
        fwd_iat_std = np.std(self.fwd_iats) if self.fwd_iats else 0
        fwd_iat_max = np.max(self.fwd_iats) if self.fwd_iats else 0
        
        idle_mean = np.mean(self.idle_times) if self.idle_times else 0
        idle_std = np.std(self.idle_times) if self.idle_times else 0
        idle_max = np.max(self.idle_times) if self.idle_times else 0
        idle_min = np.min(self.idle_times) if self.idle_times else 0
        
        # Build the feature dictionary, converting seconds to microseconds to match the CICFlowMeter convention used in training data
        features = {
            'Source Port': self.flow_id[1],
            'Protocol': self.flow_id[4],
            'Flow Duration': duration * 1e6,
            'Total Length of Fwd Packets': self.total_fwd_len,
            'Fwd Packet Length Max': np.max(self.fwd_pkt_lengths) if self.fwd_pkt_lengths else 0,
            'Fwd Packet Length Min': np.min(self.fwd_pkt_lengths) if self.fwd_pkt_lengths else 0,
            'Fwd Packet Length Mean': fwd_pkt_len_mean,
            'Flow Bytes/s': flow_bytes_s,
            'Flow IAT Mean': iat_mean * 1e6,
            'Flow IAT Std': iat_std * 1e6,
            'Flow IAT Max': iat_max * 1e6,
            'Fwd IAT Total': fwd_iat_total * 1e6,
            'Fwd IAT Mean': fwd_iat_mean * 1e6,
            'Fwd IAT Std': fwd_iat_std * 1e6,
            'Fwd IAT Max': fwd_iat_max * 1e6,
            'Min Packet Length': np.min(self.pkt_lengths) if self.pkt_lengths else 0,
            'Max Packet Length': np.max(self.pkt_lengths) if self.pkt_lengths else 0,
            'Packet Length Mean': pkt_len_mean,
            'ACK Flag Count': self.ack_flags,
            'Average Packet Size': pkt_len_mean,
            'Avg Fwd Segment Size': fwd_pkt_len_mean,
            'Subflow Fwd Bytes': self.total_fwd_len,
            'Init_Win_bytes_forward': self.init_win_bytes,
            'act_data_pkt_fwd': self.act_data_pkt_fwd,
            'Idle Mean': idle_mean * 1e6,
            'Idle Std': idle_std * 1e6,
            'Idle Max': idle_max * 1e6,
            'Idle Min': idle_min * 1e6,
            'Inbound': 1  # Assuming inbound traffic is being monitored
        }
        return features

class PacketSniffer:
    """Captures live packets, groups them into flows, and runs detection.
    
    Operates in a background daemon thread so it doesn't block the Flask server. 
    Integrates with the AlertManager and ForensicsLogger to automatically dispatch notifications and log incidents.
    When Scapy is unavailable, falls back to sampling real dataset entries and running them through the full model pipeline for genuine predictions.
    """
    def __init__(self, model_service, alert_manager=None, forensics_logger=None, traffic_simulator=None):
        self.model_service = model_service
        self.alert_manager = alert_manager
        self.forensics_logger = forensics_logger
        self.traffic_simulator = traffic_simulator
        self.running = False
        self.thread = None
        self.active_flows = {}     # Maps flow 5-tuples to TrafficFlow objects
        self.detected_attacks = []
        self.packets_captured = 0
        
    def start(self, interface=None):
        """Start the background sniffing thread."""
        if self.running:
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._sniff_loop, args=(interface,), daemon=True)
        self.thread.start()
        print(f"Live Sniffer Started on {interface or 'default interface'}")

    def stop(self):
        """Gracefully stop the sniffing thread."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        print("🛑 Live Sniffer Stopped")

    def _sniff_loop(self, interface):
        """Main capture loop — runs in a daemon thread.
        
        If Scapy isn't available (common on Windows without admin privileges),
        Automatically fall back to mock sniffing that simulates realistic packet capture for dashboard demonstration.
        """
        if not sniff:
            self._mock_sniffing()
            return

        def process_packet(pkt):
            """Callback invoked by Scapy for each captured packet."""
            if not self.running:
                return True  # Returning True tells Scapy to stop
                
            if IP in pkt:
                self.packets_captured += 1
                timestamp = time.time()
                
                # Identify which flow this packet belongs to
                proto = 6 if TCP in pkt else (17 if UDP in pkt else 0)
                src_ip = pkt[IP].src
                dst_ip = pkt[IP].dst
                src_port = pkt.sport if TCP in pkt or UDP in pkt else 0
                dst_port = pkt.dport if TCP in pkt or UDP in pkt else 0
                
                flow_id = (src_ip, src_port, dst_ip, dst_port, proto)
                
                # Create a new flow record if this is the first packet
                if flow_id not in self.active_flows:
                    self.active_flows[flow_id] = TrafficFlow(timestamp, flow_id)
                
                self.active_flows[flow_id].update(pkt, timestamp)
                
                # Analyse accumulated flows every 20 packets
                if self.packets_captured % 20 == 0:
                    self._analyze_flows()

        try:
            sniff(prn=process_packet, store=False, iface=interface, stop_filter=lambda x: not self.running)
        except Exception as e:
            print(f"Sniffing Error: {e}")
            self.running = False

    def _analyze_flows(self):
        """Extract features from mature flows and run them through the model.
        
        A flow is considered "mature" (ready for analysis) if it's been active for more than 5 seconds or has been idle for more than 3 seconds.
        After analysis, the flow is removed from the active set.
        """
        current_time = time.time()
        flows_to_remove = []
        
        for flow_id, flow in self.active_flows.items():
            if (current_time - flow.start_time > 5) or (current_time - flow.last_seen > 3):
                
                # Convert the flow's accumulated stats into a feature vector
                features_dict = flow.to_features()
                
                try:
                    # Build a DataFrame and pad any missing columns with zeros so the feature vector matches the model's expected shape
                    df = pd.DataFrame([features_dict])
                    if self.model_service.feature_names:
                        for col in self.model_service.feature_names:
                            if col not in df.columns:
                                df[col] = 0.0
                        df = df[self.model_service.feature_names]
                    
                    # Run the prediction
                    result = self.model_service.predict(df.values[0])
                    
                    # If it's an attack with reasonable confidence, record it
                    if result['attack_type'] != 'BENIGN' and result['confidence'] > 0.6:
                         attack_data = {
                             'src_ip': flow_id[0],
                             'dst_port': flow_id[3],
                             'proto': 'HTTP' if result['attack_type'] == 'APPLICATION' else ('TCP' if flow_id[4]==6 else 'UDP'),
                             'attack_type': result['attack_type'],
                             'confidence': result['confidence'],
                             'timestamp': datetime.now().isoformat(),
                             'tier': result.get('tier', 'Unknown'),
                             'model': result.get('model', 'Unknown')
                         }
                         self.detected_attacks.insert(0, attack_data)
                         
                         # Dispatch alert — forensics logging is handled inside send_alert
                         if self.alert_manager:
                            alert_payload = {
                                'attack_type': result['attack_type'],
                                'source_ip': flow_id[0],
                                'target_ip': flow_id[2],
                                'destination_port': flow_id[3],
                                'confidence': result['confidence'],
                                'features': features_dict,
                                'details': result,
                                'tier': result.get('tier'),
                                'model_used': result.get('model')
                            }
                            self.alert_manager.send_alert(alert_payload)

                         # Keep memory bounded by only storing the 50 most recent attacks
                         self.detected_attacks = self.detected_attacks[:50]
                         
                except Exception as e:
                    print(f"Analysis Error: {e}")
                
                flows_to_remove.append(flow_id)
                
        # Clean up analysed flows
        for fid in flows_to_remove:
            del self.active_flows[fid]

    def _mock_sniffing(self):
        """Simulation mode for when Scapy is unavailable.
        
        Pulls real samples from the training dataset via the TrafficSimulator and runs each one
        through the full 3-tier model pipeline (Guard -> CNN-RF -> Autoencoder).
        Periodically injects random noise vectors with forced autoencoder audit to
        trigger genuine zero-day anomaly detections on the dashboard.
        """
        print("Running Mock Sniffer (Scapy Missing or Windows Permission Issue)")
        print("Using REAL model predictions on dataset samples")
        
        # Load the traffic simulator's dataset if not already loaded
        simulator_ready = False
        if self.traffic_simulator is not None:
            if self.traffic_simulator.test_data is not None:
                simulator_ready = True
            else:
                simulator_ready = self.traffic_simulator.load_test_data()
        
        if not simulator_ready:
            print("Traffic simulator not available, cannot run model-backed mock sniffer")
            return
        
        proto_map = {"TCP_SYN": "TCP", "UDP": "UDP", "APPLICATION": "HTTP", "ZERO_DAY_SUSPECT": "UNKNOWN"}
        n_features = len(self.traffic_simulator.feature_columns)
        cycle_count = 0
        
        while self.running:
            time.sleep(2)
            self.packets_captured += np.random.randint(3, 10)
            cycle_count += 1
            
            try:
                # Every ~5th cycle (~10 seconds), inject random noise to trigger zero-day detection
                if cycle_count % 5 == 0:
                    self._inject_anomaly(n_features, proto_map)
                else:
                    # Normal cycle: pull a real sample and run it through the models
                    self._process_real_sample(proto_map)
                    
            except Exception as e:
                print(f"Mock sniffer prediction error: {e}")
            
            # Simulate fluctuating active flow counts for the dashboard tile
            current_flows = len(self.active_flows)
            target_flows = np.random.randint(5, 15)
            
            if current_flows < target_flows:
                fid = (f'192.168.1.{np.random.randint(100,200)}', np.random.randint(1024, 65535), '10.0.0.1', 80, 6)
                self.active_flows[fid] = TrafficFlow(time.time(), fid)
            
            elif current_flows > target_flows:
                if self.active_flows:
                    key_to_remove = list(self.active_flows.keys())[0]
                    del self.active_flows[key_to_remove]
    
    def _process_real_sample(self, proto_map):
        """Pull a real dataset sample and run through the detection pipeline."""
        traffic = self.traffic_simulator.generate_random_traffic()
        features = traffic['features']
        true_label = traffic['true_attack_type']
        src_ip = traffic['source_ip']
        dst_ip = traffic['destination_ip']
        dst_port = traffic['destination_port']
        
        # Run through the full 3-tier detection pipeline
        result = self.model_service.predict(features)
        
        predicted_type = result['attack_type']
        confidence = result['confidence']
        tier = result.get('tier', 2)
        model_used = result.get('model', 'Hybrid CNN-RF')
        
        # Only record it as a detected attack if the model flagged it
        if predicted_type not in ['BENIGN'] and confidence > 0.6:
            self._record_detection(
                predicted_type, confidence, tier, model_used,
                src_ip, dst_ip, dst_port, true_label, result, proto_map
            )
    
    def _inject_anomaly(self, n_features, proto_map):
        """Generate random noise and force it through the autoencoder to trigger zero-day detection.
        
        Random uniform noise doesn't match any traffic pattern the autoencoder was trained on,
        so the reconstruction error should exceed the threshold and produce a ZERO_DAY_SUSPECT flag.
        """
        # Generate random noise that looks nothing like real traffic
        noise_features = np.random.uniform(0, 1000, n_features).astype('float32')
        src_ip = f"10.0.0.{np.random.randint(2, 255)}"
        dst_ip = f"192.168.1.{np.random.randint(1, 254)}"
        dst_port = int(np.random.choice([80, 443, 8080, 53, 22]))
        
        # Force audit_probability=1.0 so the autoencoder always runs on this sample
        result = self.model_service.predict(noise_features, audit_probability=1.0)
        
        predicted_type = result['attack_type']
        confidence = result['confidence']
        tier = result.get('tier', 2)
        model_used = result.get('model', 'Hybrid CNN-RF')
        
        # Record it regardless — even if the autoencoder somehow doesn't flag it,
        # the classifier's prediction on random noise is still interesting
        if predicted_type not in ['BENIGN']:
            self._record_detection(
                predicted_type, confidence, tier, model_used,
                src_ip, dst_ip, dst_port, 'ANOMALY_NOISE', result, proto_map
            )
            print(f"Zero-day anomaly injected: {predicted_type} (tier {tier}, conf {confidence:.3f})")
    
    def _record_detection(self, predicted_type, confidence, tier, model_used,
                          src_ip, dst_ip, dst_port, true_label, result, proto_map):
        """Record a detection and dispatch alerts.
        
        Forensic logging is handled inside alert_manager.send_alert() so we 
        don't duplicate it here.
        """
        # Cast numpy types to native Python types so Flask's jsonify() doesn't choke
        attack_data = {
            'src_ip': src_ip,
            'dst_port': int(dst_port),
            'proto': proto_map.get(predicted_type, "TCP"),
            'attack_type': str(predicted_type),
            'confidence': float(confidence),
            'timestamp': datetime.now().isoformat(),
            'tier': int(tier) if tier is not None else 2,
            'model': str(model_used),
            'true_label': str(true_label)
        }
        self.detected_attacks.insert(0, attack_data)
        
        # Dispatch alert — this also logs to forensics internally
        if self.alert_manager:
            self.alert_manager.send_alert({
                'attack_type': str(predicted_type),
                'source_ip': src_ip,
                'target_ip': dst_ip,
                'destination_port': int(dst_port),
                'confidence': float(confidence),
                'details': result,
                'tier': int(tier) if tier is not None else 2,
                'model_used': str(model_used)
            })
        
        # Keep memory bounded
        self.detected_attacks = self.detected_attacks[:50]

