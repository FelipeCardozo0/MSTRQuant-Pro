"""
Secure error handling for MSTR derivatives pricing system
"""

import logging
import traceback
from typing import Dict, Any
from flask import jsonify

logger = logging.getLogger(__name__)

class SecureErrorHandler:
    """Secure error handling that doesn't leak information"""
    
    # Define safe error messages for different error types
    SAFE_ERROR_MESSAGES = {
        'ValidationError': 'Invalid input parameters',
        'SecurityError': 'Security validation failed',
        'ModelError': 'Model prediction failed',
        'DataError': 'Data processing error',
        'SystemError': 'System temporarily unavailable'
    }
    
    @classmethod
    def handle_api_error(cls, error: Exception, context: str = "") -> tuple:
        """Handle API errors securely"""
        error_type = type(error).__name__
        
        # Log detailed error internally
        logger.error(f"API Error in {context}: {error_type} - {str(error)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        
        # Return safe error message to client
        safe_message = cls.SAFE_ERROR_MESSAGES.get(error_type, 'Internal server error')
        
        # Determine appropriate HTTP status code
        status_code = cls._get_status_code(error_type)
        
        return jsonify({'error': safe_message}), status_code
    
    @classmethod
    def _get_status_code(cls, error_type: str) -> int:
        """Get appropriate HTTP status code for error type"""
        status_codes = {
            'ValidationError': 400,
            'SecurityError': 403,
            'ModelError': 500,
            'DataError': 500,
            'SystemError': 503
        }
        return status_codes.get(error_type, 500)
    
    @classmethod
    def log_security_event(cls, event_type: str, details: Dict[str, Any]) -> None:
        """Log security events for monitoring"""
        logger.warning(f"Security Event: {event_type} - {details}")
        
        # In production, this would send to security monitoring system
        # Example: send_to_security_monitoring(event_type, details)
    
    @classmethod
    def validate_request_size(cls, request_data: Any, max_size: int = 1024 * 1024) -> None:
        """Validate request size to prevent DoS attacks"""
        if hasattr(request_data, 'content_length') and request_data.content_length:
            if request_data.content_length > max_size:
                raise SecurityError("Request size exceeds maximum allowed")
        
        # For JSON data
        if isinstance(request_data, dict):
            import json
            json_size = len(json.dumps(request_data))
            if json_size > max_size:
                raise SecurityError("Request size exceeds maximum allowed")
    
    @classmethod
    def sanitize_log_data(cls, data: Any) -> Any:
        """Sanitize data before logging to prevent information disclosure"""
        if isinstance(data, dict):
            sanitized = {}
            for key, value in data.items():
                # Don't log sensitive fields
                if key.lower() in ['password', 'token', 'key', 'secret']:
                    sanitized[key] = '***REDACTED***'
                else:
                    sanitized[key] = cls.sanitize_log_data(value)
            return sanitized
        elif isinstance(data, list):
            return [cls.sanitize_log_data(item) for item in data]
        else:
            return data
