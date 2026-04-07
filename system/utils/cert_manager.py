"""
Certificate Manager for SSL/TLS

Generates and manages self-signed certificates so the Flask dashboard can serve over HTTPS without requiring an external certificate authority. 
The certificates are stored under system/config/certs/ and are valid for one year.
"""

from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
from pathlib import Path
import datetime
from loguru import logger

class CertManager:
    """Handles self-signed SSL certificate generation and storage."""
    
    def __init__(self, cert_dir='system/config/certs'):
        self.cert_dir = Path(cert_dir)
        self.cert_file = self.cert_dir / 'cert.pem'
        self.key_file = self.cert_dir / 'key.pem'
    
    def ensure_certs(self):
        """Check for existing certificates; generate new ones if missing.
        
        Returns a tuple of (cert_path, key_path) to use as Flask's ssl_context.
        """
        if not self.cert_file.exists() or not self.key_file.exists():
            self._generate_self_signed_cert()
        return str(self.cert_file), str(self.key_file)
    
    def _generate_self_signed_cert(self):
        """Generate a 2048-bit RSA key and a self-signed X.509 certificate.
        
        The certificate is issued to 'localhost' with a Subject Alternative Name extension so browsers accept it for local development. 
        It's valid for 365 days from the moment of generation.
        """
        try:
            self.cert_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Generating self-signed SSL certificates...")
            
            # Generate the private key
            key = rsa.generate_private_key(
                public_exponent=65537,
                key_size=2048,
            )
            
            # Build the certificate with localhost as the common name
            subject = issuer = x509.Name([
                x509.NameAttribute(NameOID.COUNTRY_NAME, u"US"),
                x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, u"State"),
                x509.NameAttribute(NameOID.LOCALITY_NAME, u"City"),
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, u"DADiRCE"),
                x509.NameAttribute(NameOID.COMMON_NAME, u"localhost"),
            ])
            
            cert = x509.CertificateBuilder().subject_name(
                subject
            ).issuer_name(
                issuer
            ).public_key(
                key.public_key()
            ).serial_number(
                x509.random_serial_number()
            ).not_valid_before(
                datetime.datetime.utcnow()
            ).not_valid_after(
                datetime.datetime.utcnow() + datetime.timedelta(days=365)
            ).add_extension(
                x509.SubjectAlternativeName([x509.DNSName(u"localhost")]),
                critical=False,
            ).sign(key, hashes.SHA256())
            
            # Write the private key to disk
            with open(self.key_file, "wb") as f:
                f.write(key.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.TraditionalOpenSSL,
                    encryption_algorithm=serialization.NoEncryption(),
                ))
            
            # Write the certificate to disk
            with open(self.cert_file, "wb") as f:
                f.write(cert.public_bytes(serialization.Encoding.PEM))
                
            logger.info(f"Certificates generated at {self.cert_dir}")
            
        except Exception as e:
            logger.error(f"Failed to generate certificates: {e}")
            raise
