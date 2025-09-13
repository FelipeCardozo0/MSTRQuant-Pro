"""
Secure file operations for MSTR derivatives pricing system
"""

import os
import hashlib
import pickle
import joblib
from pathlib import Path
from typing import Any, Optional
import json

class SecurityError(Exception):
    """Security-related errors"""
    pass

class SecureFileHandler:
    """Secure file operations with validation"""
    
    ALLOWED_EXTENSIONS = {'.pkl', '.json', '.csv', '.h5'}
    ALLOWED_DIRECTORIES = {'models', 'results', 'plots', 'production_models'}
    
    @classmethod
    def safe_save_model(cls, model: Any, filepath: str, metadata: Optional[dict] = None) -> str:
        """Safely save model with integrity verification"""
        # Validate file path
        safe_path = cls._validate_file_path(filepath)
        
        # Create directory if needed
        os.makedirs(os.path.dirname(safe_path), exist_ok=True)
        
        # Save model
        try:
            joblib.dump(model, safe_path)
        except Exception as e:
            raise SecurityError(f"Failed to save model: {e}")
        
        # Save metadata with hash
        if metadata:
            metadata_path = safe_path + '.meta'
            metadata['file_hash'] = cls._calculate_file_hash(safe_path)
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
        
        return safe_path
    
    @classmethod
    def safe_load_model(cls, filepath: str) -> Any:
        """Safely load model with integrity verification"""
        # Validate file path
        safe_path = cls._validate_file_path(filepath)
        
        # Check if file exists
        if not os.path.exists(safe_path):
            raise SecurityError(f"Model file not found: {safe_path}")
        
        # Verify file integrity if metadata exists
        metadata_path = safe_path + '.meta'
        if os.path.exists(metadata_path):
            cls._verify_file_integrity(safe_path, metadata_path)
        
        # Load model
        try:
            model = joblib.load(safe_path)
            return model
        except Exception as e:
            raise SecurityError(f"Failed to load model: {e}")
    
    @classmethod
    def _validate_file_path(cls, filepath: str) -> str:
        """Validate and sanitize file path"""
        # Convert to Path object
        path = Path(filepath)
        
        # Check extension
        if path.suffix not in cls.ALLOWED_EXTENSIONS:
            raise SecurityError(f"File extension not allowed: {path.suffix}")
        
        # Check directory
        if path.parts[0] not in cls.ALLOWED_DIRECTORIES:
            raise SecurityError(f"Directory not allowed: {path.parts[0]}")
        
        # Resolve path to prevent directory traversal
        resolved_path = path.resolve()
        
        # Ensure it's within allowed directories
        for allowed_dir in cls.ALLOWED_DIRECTORIES:
            allowed_path = Path(allowed_dir).resolve()
            if resolved_path.is_relative_to(allowed_path):
                return str(resolved_path)
        
        raise SecurityError("Path traversal attempt detected")
    
    @classmethod
    def _calculate_file_hash(cls, filepath: str) -> str:
        """Calculate SHA-256 hash of file"""
        sha256_hash = hashlib.sha256()
        with open(filepath, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    
    @classmethod
    def _verify_file_integrity(cls, filepath: str, metadata_path: str) -> None:
        """Verify file integrity using stored hash"""
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        stored_hash = metadata.get('file_hash')
        if not stored_hash:
            raise SecurityError("No hash found in metadata")
        
        current_hash = cls._calculate_file_hash(filepath)
        if current_hash != stored_hash:
            raise SecurityError("File integrity check failed - file may be corrupted")
    
    @classmethod
    def safe_save_json(cls, data: dict, filepath: str) -> str:
        """Safely save JSON data"""
        safe_path = cls._validate_file_path(filepath)
        
        # Create directory if needed
        os.makedirs(os.path.dirname(safe_path), exist_ok=True)
        
        try:
            with open(safe_path, 'w') as f:
                json.dump(data, f, indent=2, default=str)
            return safe_path
        except Exception as e:
            raise SecurityError(f"Failed to save JSON: {e}")
    
    @classmethod
    def safe_load_json(cls, filepath: str) -> dict:
        """Safely load JSON data"""
        safe_path = cls._validate_file_path(filepath)
        
        if not os.path.exists(safe_path):
            raise SecurityError(f"JSON file not found: {safe_path}")
        
        try:
            with open(safe_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            raise SecurityError(f"Failed to load JSON: {e}")
