# DADiRCE — DDoS Attack Detection in Resource-Constrained Environments

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.19](https://img.shields.io/badge/tensorflow-2.19-orange.svg)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/flask-3.x-lightgrey.svg)](https://flask.palletsprojects.com/)
[![Status: Functional](https://img.shields.io/badge/status-active-green.svg)]()

**DADiRCE** is an Edge-AI Intrusion Detection System engineered specifically for resource-constrained Virtual Private Servers (VPS). It provides real-time DDoS attack detection using a novel **3-Tier Adaptive Defense Architecture** that minimises CPU and RAM overhead while maintaining 99.83% detection accuracy.

> **Final Year Project** — BEng (Hons) Software Engineering

---

## System Architecture

DADiRCE uses a 3-tier adaptive pipeline that progressively escalates traffic analysis only when needed:

```
┌──────────────────────────────────────────────────────────────────┐
│                      INCOMING TRAFFIC                            │
└──────────────┬───────────────────────────────────────────────────┘
               ▼
┌──────────────────────────┐
│  TIER 1: DT Guard Model  │  ◄── Lightweight Decision Tree (<2ms)
│  Filters obvious benign  │      Handles ~90% of traffic
└──────────┬───────────────┘
           │ Suspicious?
           ▼
┌──────────────────────────┐
│  TIER 2: Hybrid CNN-RF   │  ◄── 1D-CNN Feature Extractor
│  Multi-class detection   │      + Random Forest Classifier
│  (TCP_SYN / UDP / HTTP)  │      Early-exit at ≥0.99 confidence
└──────────┬───────────────┘
           │ Benign?
           ▼
┌──────────────────────────┐
│  TIER 3: Autoencoder     │  ◄── Zero-Day Detection
│  Anomaly audit via MSE   │      Flags unknown attack patterns
└──────────────────────────┘
```

### Key Metrics
| Metric | Value |
|:-------|:------|
| Detection Accuracy | 99.83% |
| Inference Latency | ~1.5ms (with early-exit) |
| Features Used | 29 (from 69 raw, via SelectKBest) |
| Training Samples | 42,000 (SMOTE-balanced, 14k/class) |
| Attack Classes | TCP SYN Flood, UDP Flood, HTTP Application |

---

## Quick Start

### Prerequisites
- Python 3.9 or higher
- pip package manager

### 1. Clone & Setup
```bash
git clone <repository-url>
cd DADiRCE

# Create virtual environment
py -3.13 -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Dashboard
```bash
cd system
python dashboard/app.py
```

You should see:
```
Starting DADiRCE Web Application...
==================================================
CNN loaded from models/cnn_standard/cnn_standard.keras
Random Forest loaded
Guard Model loaded (Tier 1 Defense)
Zero-Day Detector loaded
Fast inference compiled (tf.function + direct call)
Model service initialized successfully!
==================================================
Server starting on https://127.0.0.1:5000
Default login: admin / admin123
```

### 3. Log In
Open your browser to `https://127.0.0.1:5000`
- **Username:** `admin`
- **Password:** `admin123`

> **Note:** The system uses a self-signed SSL certificate. Your browser will show a security warning — this is expected. Click "Advanced" → "Proceed" to continue.

---

## Using the System

### Dashboard
The main SOC dashboard displays real-time system health (CPU/RAM), active detection status, attack counts, and an alert timeline.

### Testing Tab (Admin Only)
Since you may not have real attack traffic, use the built-in test runner:
1. Navigate to the **Testing** tab
2. Select a test type:
   - **Standard Test** — Runs N predictions against the detection API and measures accuracy
   - **Escalation Test** — Verifies the Guard → Hybrid tier routing
   - **Anomaly Test** — Validates the Zero-Day Autoencoder with random noise
3. Click **Run Tests** and monitor the live output

### Live Monitor
Controls the real-time packet sniffer (requires Npcap/root privileges for live capture). Falls back to simulated mode automatically if drivers are unavailable.

### Forensics
Browse AES-256 encrypted forensic logs, filter by IP/attack type, and export to CSV.

### AI SOC Assistant
An AI-powered chatbot (requires `GEMINI_API_KEY` environment variable) that answers questions about the system. Features a Regex-based DLP firewall that strips IP addresses and MAC addresses before external transmission.

---

## Project Structure

```
DADiRCE/
├── system/                          # Production Runtime
│   ├── dashboard/
│   │   ├── app.py                   # Flask application (entry point)
│   │   └── chatbot.py               # AI SOC Assistant (Gemini API)
│   ├── detection/
│   │   ├── model_service.py         # 3-Tier ML detection engine
│   │   ├── packet_sniffer.py        # Real-time packet capture (Scapy)
│   │   └── traffic_simulator.py     # Test traffic generator
│   ├── alerts/
│   │   └── alert_manager.py         # Multi-channel alerting (SMS/Email/Webhook)
│   ├── auth/
│   │   └── auth_manager.py          # RBAC authentication system
│   ├── forensics/
│   │   └── forensics_logger.py      # AES-256 encrypted forensic logging
│   ├── config/                      # Configuration files
│   ├── templates/                   # Jinja2 HTML templates
│   ├── static/                      # Static assets (logo)
│   ├── utils/                       # Utilities (cert_manager)
│   └── attacks/                     # Demo attack scripts
│
├── models/                          # Trained ML model weights
│   ├── scaler.pkl                   # StandardScaler (69 features)
│   ├── selector.pkl                 # SelectKBest (69→29 features)
│   ├── guard.pkl                    # Tier 1 Decision Tree
│   ├── autoencoder.keras            # Tier 3 Zero-Day Detector
│   ├── anomaly_threshold.json       # Autoencoder anomaly cutoff
│   ├── cnn_standard/                # Tier 2 CNN model
│   └── hybrid/                      # Tier 2 Random Forest
│
├── src/                             # Training & Research Pipeline
│   ├── preprocessing/               # Data cleaning, SMOTE, feature selection
│   ├── models/                      # Model architecture & training scripts
│   ├── evaluation/                  # Evaluation & visualisation generators
│   └── utils/                       # Data loading utilities
│
├── data/processed/                  # Cleaned CICIDS2019 dataset
├── results/                         # Training results, figures, tables
├── final_analysis/                  # Data leak fix & verification pipeline
├── test_endpoints.py                # Production test: API validation
├── test_escalation.py               # Production test: Tier escalation
├── test_anomaly.py                  # Production test: Zero-day detection
└── requirements.txt                 # Python dependencies
```

---

## Environment Variables (Optional)

| Variable | Purpose | Required? |
|:---------|:--------|:---------:|
| `GEMINI_API_KEY` | Enables the AI SOC Assistant chatbot | Optional |
| `TWILIO_ACCOUNT_SID` | Enables SMS alerting via Twilio | Optional |
| `TWILIO_AUTH_TOKEN` | Twilio authentication token | Optional |

---

## Technology Stack

| Layer | Technology |
|:------|:-----------|
| ML Framework | TensorFlow 2.19, Scikit-learn 1.7 |
| Web Framework | Flask 3.x |
| Packet Capture | Scapy 2.5+ |
| Encryption | Cryptography (Fernet/AES-256) |
| SMS Alerts | Twilio |
| AI Assistant | Google Generative AI (Gemini) |
| Logging | Loguru |
| Process Monitoring | psutil |

---

## Academic Note

This is a **Proof of Concept** for academic submission.
- **Debug Mode:** The app runs with `debug=True` for demonstration purposes.
- **Mock Sniffer Mode:** If Npcap/libpcap is unavailable (no admin privileges), the packet sniffer gracefully degrades to simulated mode.
- **Self-Signed Cert:** The SSL certificate is self-signed for local development. Production deployments should use Let's Encrypt.
