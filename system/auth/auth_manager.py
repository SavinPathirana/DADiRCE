"""
Authentication Manager for DDoS Detection System

Handles user registration, password hashing, session-based login, and role-based access control. 
Sessions are stored in memory (acceptable for a single-server academic PoC) with a configurable 24-hour timeout. 
Failed login attempts are logged to a separate intrusion attempts file for audit.
"""

import hashlib
import secrets
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict
from loguru import logger

class AuthenticationManager:
    """Manages user authentication, sessions, and role-based access."""
    
    def __init__(self, config_path='system/config/users.json'):
        self.config_path = Path(config_path)
        self.sessions = {}               # Token -> session data (in-memory)
        self.session_timeout = timedelta(hours=24)
        
        # Ensure the config directory exists
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create a default admin account if the user file doesn't exist yet
        if not self.config_path.exists():
            self._create_default_users()
        
        logger.info("Authentication Manager initialized")
    
    def _create_default_users(self):
        """Seed the user file with a default admin account.
        
        This runs on first launch so the system is immediately usable.
        The password should be changed in a production deployment.
        """
        default_users = {
            "admin": {
                "password_hash": self._hash_password("admin123"),
                "role": "admin",
                "email": "admin@dadirce.local",
                "created_at": datetime.now().isoformat()
            }
        }
        
        with open(self.config_path, 'w') as f:
            json.dump(default_users, f, indent=2)
        
        logger.info("Default admin user created (username: admin, password: admin123)")
    
    def _hash_password(self, password: str) -> str:
        """Hash a plaintext password using SHA-256."""
        return hashlib.sha256(password.encode()).hexdigest()
    
    def _load_users(self) -> Dict:
        """Read the user database from the JSON file."""
        if not self.config_path.exists():
            return {}
        
        with open(self.config_path, 'r') as f:
            return json.load(f)
    
    def _save_users(self, users: Dict):
        """Write the user database back to disk."""
        with open(self.config_path, 'w') as f:
            json.dump(users, f, indent=2)
    
    def register_user(self, username: str, password: str, email: str, role: str = "analyst") -> bool:
        """Register a new user account.
        
        Passwords are hashed before storage.
        Returns False if the username is already taken.
        """
        users = self._load_users()
        
        if username in users:
            logger.warning(f"Registration failed: User {username} already exists")
            return False
        
        users[username] = {
            "password_hash": self._hash_password(password),
            "role": role,
            "email": email,
            "created_at": datetime.now().isoformat(),
            "last_login": None
        }
        
        self._save_users(users)
        logger.info(f"User registered: {username} ({role})")
        return True
    
    def authenticate(self, username: str, password: str, ip_address: str = "unknown") -> Optional[str]:
        """Verify credentials and create a session token.
        
        On success, returns a cryptographically random session token.
        On failure, logs the attempt for intrusion auditing and returns None.
        """
        users = self._load_users()
        
        if username not in users:
            logger.warning(f"Login failed: User {username} not found (IP: {ip_address})")
            self._log_intrusion_attempt(username, ip_address, "user_not_found")
            return None
        
        # Compare the hash of the provided password against the stored hash
        password_hash = self._hash_password(password)
        if users[username]["password_hash"] != password_hash:
            logger.warning(f"Login failed: Invalid password for {username} (IP: {ip_address})")
            self._log_intrusion_attempt(username, ip_address, "invalid_password")
            return None
        
        # Generate a unique, unguessable session token
        session_token = secrets.token_urlsafe(32)
        self.sessions[session_token] = {
            "username": username,
            "role": users[username]["role"],
            "email": users[username]["email"],
            "login_time": datetime.now(),
            "ip_address": ip_address
        }
        
        # Record the login timestamp
        users[username]["last_login"] = datetime.now().isoformat()
        self._save_users(users)
        
        logger.info(f"User logged in: {username} (IP: {ip_address})")
        return session_token
    
    def validate_session(self, session_token: str) -> Optional[Dict]:
        """Check whether a session token is still valid (exists and not expired)."""
        if session_token not in self.sessions:
            return None
        
        session = self.sessions[session_token]
        
        # Expire sessions that have been active longer than the timeout
        if datetime.now() - session["login_time"] > self.session_timeout:
            logger.info(f"Session expired for {session['username']}")
            self.logout(session_token)
            return None
        
        return session
    
    def logout(self, session_token: str) -> bool:
        """Destroy a session (invalidates the token)."""
        if session_token in self.sessions:
            username = self.sessions[session_token]["username"]
            del self.sessions[session_token]
            logger.info(f"User logged out: {username}")
            return True
        return False
    
    def change_password(self, username: str, old_password: str, new_password: str) -> bool:
        """Change a user's password after verifying the current one."""
        users = self._load_users()
        
        if username not in users:
            return False
        
        # Verify the user knows their current password
        old_hash = self._hash_password(old_password)
        if users[username]["password_hash"] != old_hash:
            logger.warning(f"Password change failed: Invalid old password for {username}")
            return False
        
        users[username]["password_hash"] = self._hash_password(new_password)
        users[username]["password_changed_at"] = datetime.now().isoformat()
        self._save_users(users)
        
        logger.info(f"Password changed for user: {username}")
        return True
    
    def _log_intrusion_attempt(self, username: str, ip_address: str, reason: str):
        """Append failed login attempts to a dedicated log file for auditing."""
        log_path = Path('logs/intrusion_attempts.log')
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(log_path, 'a') as f:
            f.write(f"{datetime.now().isoformat()} | {username} | {ip_address} | {reason}\n")
    
    def get_active_sessions(self) -> int:
        """Return the count of currently active sessions."""
        return len(self.sessions)
    
    def get_user_info(self, username: str) -> Optional[Dict]:
        """Return user metadata (excluding the password hash)."""
        users = self._load_users()
        if username not in users:
            return None
        
        user_info = users[username].copy()
        del user_info["password_hash"]
        return user_info

    def get_all_users(self) -> Dict:
        """Return all users with their metadata (passwords stripped for safety)."""
        users = self._load_users()
        safe_users = {}
        for username, data in users.items():
            safe_users[username] = data.copy()
            if "password_hash" in safe_users[username]:
                del safe_users[username]["password_hash"]
        return safe_users

    def delete_user(self, username: str) -> bool:
        """Remove a user account. Refuses to delete the last admin to prevent lockout."""
        users = self._load_users()
        if username not in users:
            return False
            
        # Safety check: don't delete the last admin
        if users[username].get('role') == 'admin':
            admin_count = sum(1 for u in users.values() if u.get('role') == 'admin')
            if admin_count <= 1:
                logger.warning(f"Cannot delete the last admin user: {username}")
                return False
                
        del users[username]
        self._save_users(users)
        
        # Invalidate any active sessions belonging to the deleted user
        sessions_to_delete = []
        for token, session_data in self.sessions.items():
            if session_data['username'] == username:
                sessions_to_delete.append(token)
                
        for token in sessions_to_delete:
            del self.sessions[token]
            
        logger.info(f"User deleted: {username}")
        return True


# ---------------------------------------------------------------------------
# Self-test — validates core auth flows when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from loguru import logger
    import sys
    
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
    
    print("\n" + "="*70)
    print("AUTHENTICATION SYSTEM TEST")
    print("="*70)
    
    auth = AuthenticationManager()
    
    print("\n1. Testing default admin login...")
    session_token = auth.authenticate("admin", "admin123", "127.0.0.1")
    if session_token:
        print(f"Login successful! Session token: {session_token[:20]}...")
    else:
        print("Login failed!")
    
    print("\n2. Testing session validation...")
    session = auth.validate_session(session_token)
    if session:
        print(f"Session valid! User: {session['username']}, Role: {session['role']}")
    else:
        print("Session invalid!")
    
    print("\n3. Testing user registration...")
    if auth.register_user("analyst1", "password123", "analyst@dadirce.local", "analyst"):
        print("User registered successfully!")
    else:
        print("Registration failed!")
    
    print("\n4. Testing new user login...")
    analyst_token = auth.authenticate("analyst1", "password123", "192.168.1.100")
    if analyst_token:
        print(f"Analyst login successful!")
    else:
        print("Analyst login failed!")
    
    print("\n5. Testing failed login...")
    failed_token = auth.authenticate("admin", "wrongpassword", "10.0.0.50")
    if not failed_token:
        print("Failed login correctly rejected!")
    else:
        print("Security breach - wrong password accepted!")
    
    print(f"\n6. Active sessions: {auth.get_active_sessions()}")
    
    print("\n7. Testing logout...")
    if auth.logout(session_token):
        print("Logout successful!")
    else:
        print("Logout failed!")
    
    print(f"\n8. Active sessions after logout: {auth.get_active_sessions()}")
    
    print("\n9. Testing password change...")
    if auth.change_password("analyst1", "password123", "newpassword456"):
        print("Password changed successfully!")
        test_token = auth.authenticate("analyst1", "newpassword456", "127.0.0.1")
        if test_token:
            print("New password verified!")
        else:
            print("New password doesn't work!")
    else:
        print("Password change failed!")
    
    print("\n" + "="*70)
    print("AUTHENTICATION SYSTEM TEST COMPLETE")
    print("="*70)
    print("\nDefault credentials:")
    print("  Username: admin")
    print("  Password: admin123")
    print("\nCreated files:")
    print("  • system/config/users.json")
    print("  • logs/intrusion_attempts.log")
