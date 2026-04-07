"""
DADiRCE - Isolated AI SOC Assistant

A chatbot powered by Google's Gemini LLM. 
It answers analyst questions about the system architecture, DDoS mitigation strategies, and networking concepts. 
It is air-gapped from actual packet data — no real traffic logs are ever sent to the external LLM. 
A built-in Data Loss Prevention (DLP) filter blocks any prompt containing IP or MAC addresses.
"""
import os
import json
import re
from flask import Blueprint, request, jsonify, session

# Setup Blueprint
chatbot_bp = Blueprint('chatbot', __name__)

# Try to import Gemini API
try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# ------------------------------------------------------------------------------------------------------------------------
# System prompt: this is the "manual" the LLM uses to answer questions.
# It covers the three-tier architecture, dashboard navigation, data privacy guarantees, and the system's design rationale.
# ------------------------------------------------------------------------------------------------------------------------
SYSTEM_PROMPT = """
You are DADiRCE-Bot, the official AI SOC Assistant for the DADiRCE Network IDS (Intrusion Detection System).
You must answer questions based on the following comprehensive system manual regarding the DADiRCE system. Furthermore, you are fully authorized to engage as an expert cybersecurity assistant and answer general queries regarding DDoS attacks, networking protocols (TCP/UDP/HTTP), vulnerabilities, and defensive mitigation strategies. If a user asks a question entirely unrelated to cybersecurity or the DADiRCE system (e.g., asking for a recipe or general trivia), politely decline to answer. Do not analyze raw IP strings from real user logs to maintain data privacy. Be professional, technical, and concise.

--- DADiRCE COMPREHENSIVE SYSTEM MANUAL ---

**1. Core Concept & Goal:**
DADiRCE is an Edge-AI Intrusion Detection System built specifically for resource-constrained Virtual Private Servers (VPS). It operates locally to ensure 100% data privacy, replacing the need for expensive third-party CDNs. It identifies volumetric and application-layer DDoS attacks with extreme computational efficiency.

**2. The Multi-Tiered AI Architecture (The "Secret Sauce"):**
- **Tier 1 (The RF Guard):** A lightweight Random Forest Decision Tree. It processes 100% of incoming packets because it is exceptionally fast (<2ms latency). It identifies and filters out standard volumetric floods (like TCP SYN or UDP floods), bypassing the need to run heavy neural networks, which saves ~90% of the server's CPU and RAM.
- **Tier 2 (The 1D CNN):** A Spatial Convolutional Neural Network. If the RF Guard is unsure or detects a complex application-layer attack (e.g., HTTP GET/POST floods), the flow is escalated to the CNN for deep spatial correlation analysis over 1D network arrays.
- **Tier 3 (The Zero-Day Autoencoder):** An unsupervised neural network operating in the background. It learns what "normal" traffic looks like. If a new, undocumented attack occurs, the Autoencoder flags it because the traffic's "Reconstruction Error (MSE)" exceeds a calculated threshold baseline.
- **Data Engineering:** The system uses ADASYN and SMOTE to balance network traffic classes during training, specifically engineered to prevent "data leakage" (a common flaw in AI models).

**3. System Infrastructure:**
- **Packet Ingestion:** DADiRCE uses `scapy` on a background Python daemon thread. Packets are batched and queued to prevent crashing the main Flask web server.
- **The Global Interpreter Lock (GIL):** Because DADiRCE runs entirely in Python, the GIL represents a permanent speed ceiling on packet sniffing compared to compiled languages like C or Rust (eBPF). The system mitigates this via aggressive memory batching.
- **Data Privacy:** This chatbot (DADiRCE-Bot) is completely air-gapped from the actual network packet sniffer to ensure 100% data privacy. No actual traffic logs are sent to the LLM. Log files at rest are encrypted via AES-256.

**4. Dashboard Navigation & UI Roles:**
- **Role-Based Access Control (RBAC):** The system has two roles: Administrators (full access) and Analysts (view-only). 
- **Main Dashboard:** Displays real-time System Health (CPU/RAM metrics), total traffic flows vs. anomalies detected, and an overarching status indicator (Red = High Severity Attack >90% confidence).
- **Live Monitor Tab:** Controls the packet sniffer. Analysts can securely Start/Stop the sniffer and view live packet accumulation.
- **Alerts Tab:** Displays recent AI detections. Alerts are dispatched globally via Twilio SMS, SMTP Email, or Webhooks (configured in `system/config/alert_config.json`).
- **Forensics Tab:** Logs all analyzed anomalous packets. Analysts can filter historical attacks by date, IP, attack type, or confidence score. Contains a CSV Export button for incident response. Displays top 10 attacking IPs over 7 days.
- **Users Tab (Admin Only):** Allows creating/deleting analyst accounts and modifying their individual alert contact methods (Phone/Email).
- **Testing Tab (Admin Only):** Contains a Test Runner to execute automated simulation scripts (`test_endpoints.py`, `test_escalation.py`) for system validation without needing a real network flood.
--------------------------------------------
"""

def configure_llm():
    """Set up the Gemini LLM client.
    
    Dynamically discovers available models from the API, preferring Gemini 3 Flash for speed. 
    Falls back through progressively older models if the preferred one isn't available under the current API key.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if HAS_GENAI and api_key:
        genai.configure(api_key=api_key)
        
        try:
            # First pass: look specifically for Gemini 3 Flash
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    if 'gemini-3' in m.name and 'flash' in m.name:
                        return genai.GenerativeModel(m.name)
            
            # Second pass: accept any Gemini model that supports content generation
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods and 'gemini' in m.name:
                    return genai.GenerativeModel(m.name)
                    
        except Exception as e:
            print(f"Error querying models: {e}")
            
        # Last resort: hardcode the original Gemini Pro model name
        return genai.GenerativeModel('gemini-1.0-pro-latest')
    return None

@chatbot_bp.route('/api/chatbot', methods=['POST'])
def ask_chatbot():
    # Only analysts can access (admins are excluded)
    role = session.get('role')
    if role != 'analyst':
        return jsonify({'error': 'Unauthorized. Analysts only.'}), 403

    data = request.json
    question = data.get('question', '')
    
    if not question:
        return jsonify({'error': 'Empty question'}), 400

    # Data Loss Prevention (DLP) Filter
    # Check for IPv4 addresses
    if re.search(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', question):
        return jsonify({'answer': '**DLP Violation Blocked:** Your prompt contained an IP address. To maintain 100% DADiRCE data privacy, raw network telemetry cannot be sent outside the local server.'})
        
    # Check for MAC addresses
    if re.search(r'\b(?:[0-9A-Fa-f]{2}[:-]){5}(?:[0-9A-Fa-f]{2})\b', question):
        return jsonify({'answer': '**DLP Violation Blocked:** Your prompt contained a MAC Address. To maintain 100% DADiRCE data privacy, raw network telemetry cannot be sent outside the local server.'})

    model = configure_llm()
    
    # Build the prompt by prepending the system manual to the analyst's question
    full_prompt = f"{SYSTEM_PROMPT}\n\nUser Analyst Question: {question}\n\nProvide a short, direct answer based strictly on the manual."

    if not model:
        # Fallback if API key is missing or module not installed
        return jsonify({
            'answer': "DADiRCE-Bot is currently in fallback mode. To activate the AI, please install `google-generativeai` and set the `GEMINI_API_KEY` environment variable on the server."
        })

    try:
        response = model.generate_content(full_prompt)
        return jsonify({'answer': response.text})
    except Exception as e:
        return jsonify({'answer': f"AI Connection Error. Details: {str(e)}"})
