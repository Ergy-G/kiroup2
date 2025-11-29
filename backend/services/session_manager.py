"""
Session Manager for KidPot RAG System
Manages isolated document sessions for better context control
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path


class SessionManager:
    """Manages RAG sessions with JSON persistence"""
    
    def __init__(self, sessions_file: str = "./sessions.json"):
        """
        Initialize session manager with JSON file storage
        
        Args:
            sessions_file: Path to JSON file for session storage
        """
        self.sessions_file = sessions_file
        self.sessions: Dict[str, Dict] = {}
        self._load_sessions()
        self._ensure_default_session()
    
    def _load_sessions(self):
        """Load sessions from JSON file"""
        if os.path.exists(self.sessions_file):
            try:
                with open(self.sessions_file, 'r', encoding='utf-8') as f:
                    self.sessions = json.load(f)
                print(f"[INFO] Loaded {len(self.sessions)} sessions from {self.sessions_file}")
            except Exception as e:
                print(f"[WARNING] Could not load sessions: {e}")
                self.sessions = {}
        else:
            print(f"[INFO] No existing sessions file found, starting fresh")
            self.sessions = {}
    
    def _save_sessions(self):
        """Save sessions to JSON file"""
        try:
            with open(self.sessions_file, 'w', encoding='utf-8') as f:
                json.dump(self.sessions, f, indent=2, ensure_ascii=False)
            print(f"[INFO] Saved {len(self.sessions)} sessions to {self.sessions_file}")
        except Exception as e:
            print(f"[ERROR] Could not save sessions: {e}")
    
    def _ensure_default_session(self):
        """Create default session if no sessions exist"""
        if not self.sessions:
            self.create_session("default", "Default Session")
            print("[INFO] Created default session")
    
    def create_session(self, session_id: str, name: str) -> Dict:
        """
        Create a new session
        
        Args:
            session_id: Unique identifier for the session
            name: Human-readable name for the session
            
        Returns:
            Session dictionary
        """
        if session_id in self.sessions:
            raise ValueError(f"Session '{session_id}' already exists")
        
        session = {
            "id": session_id,
            "name": name,
            "created_at": datetime.now().isoformat(),
            "document_count": 0
        }
        
        self.sessions[session_id] = session
        self._save_sessions()
        
        print(f"[INFO] Created session: {session_id} ({name})")
        return session
    
    def get_session(self, session_id: str) -> Optional[Dict]:
        """Get session by ID"""
        return self.sessions.get(session_id)
    
    def list_sessions(self) -> List[Dict]:
        """List all sessions"""
        return list(self.sessions.values())
    
    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session
        
        Args:
            session_id: ID of session to delete
            
        Returns:
            True if deleted, False if not found
        """
        if session_id == "default":
            raise ValueError("Cannot delete default session")
        
        if session_id in self.sessions:
            del self.sessions[session_id]
            self._save_sessions()
            print(f"[INFO] Deleted session: {session_id}")
            return True
        
        return False
    
    def update_document_count(self, session_id: str, count: int):
        """Update the document count for a session"""
        if session_id in self.sessions:
            self.sessions[session_id]["document_count"] = count
            self._save_sessions()
    
    def increment_document_count(self, session_id: str, amount: int = 1):
        """Increment document count for a session"""
        if session_id in self.sessions:
            self.sessions[session_id]["document_count"] += amount
            self._save_sessions()
    
    def get_default_session_id(self) -> str:
        """Get the default session ID"""
        return "default"
