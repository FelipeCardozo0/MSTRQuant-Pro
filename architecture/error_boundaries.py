"""
Error boundaries and circuit breaker implementation for MSTR derivatives pricing system
Provides fault tolerance and graceful degradation
"""

import time
import logging
import functools
from typing import Dict, List, Optional, Callable, Any, Tuple
from enum import Enum
from dataclasses import dataclass
import threading
from contextlib import contextmanager

class CircuitState(Enum):
    """Circuit breaker states"""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Circuit is open, failing fast
    HALF_OPEN = "half_open"  # Testing if service recovered

@dataclass
class CircuitBreakerConfig:
    """Circuit breaker configuration"""
    failure_threshold: int = 5
    timeout: int = 60
    success_threshold: int = 3
    max_failures_per_minute: int = 10

class CircuitBreaker:
    """Circuit breaker implementation with configurable thresholds"""
    
    def __init__(self, name: str, config: CircuitBreakerConfig = None):
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = None
        self.last_success_time = None
        self.failure_times: List[float] = []
        self._lock = threading.RLock()
        self.logger = logging.getLogger(f"CircuitBreaker.{name}")
    
    def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute function with circuit breaker protection"""
        with self._lock:
            if self.state == CircuitState.OPEN:
                if self._should_attempt_reset():
                    self.state = CircuitState.HALF_OPEN
                    self.logger.info(f"Circuit breaker {self.name} entering half-open state")
                else:
                    raise CircuitBreakerOpenError(f"Circuit breaker {self.name} is open")
            
            try:
                result = func(*args, **kwargs)
                self._on_success()
                return result
                
            except Exception as e:
                self._on_failure()
                raise
    
    def _should_attempt_reset(self) -> bool:
        """Check if circuit breaker should attempt reset"""
        if self.last_failure_time is None:
            return True
        
        return time.time() - self.last_failure_time > self.config.timeout
    
    def _on_success(self):
        """Handle successful operation"""
        current_time = time.time()
        self.last_success_time = current_time
        
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= self.config.success_threshold:
                self.state = CircuitState.CLOSED
                self.failure_count = 0
                self.success_count = 0
                self.logger.info(f"Circuit breaker {self.name} closed after successful recovery")
        else:
            # Reset failure count on success
            self.failure_count = 0
    
    def _on_failure(self):
        """Handle failed operation"""
        current_time = time.time()
        self.last_failure_time = current_time
        self.failure_count += 1
        self.failure_times.append(current_time)
        
        # Clean old failure times (keep only last minute)
        cutoff_time = current_time - 60
        self.failure_times = [t for t in self.failure_times if t > cutoff_time]
        
        # Check if we should open the circuit
        if (self.failure_count >= self.config.failure_threshold or 
            len(self.failure_times) >= self.config.max_failures_per_minute):
            
            if self.state != CircuitState.OPEN:
                self.state = CircuitState.OPEN
                self.logger.warning(f"Circuit breaker {self.name} opened due to failures")
    
    def get_state(self) -> Dict[str, Any]:
        """Get current circuit breaker state"""
        with self._lock:
            return {
                'name': self.name,
                'state': self.state.value,
                'failure_count': self.failure_count,
                'success_count': self.success_count,
                'last_failure_time': self.last_failure_time,
                'last_success_time': self.last_success_time,
                'failures_per_minute': len(self.failure_times)
            }

class CircuitBreakerOpenError(Exception):
    """Exception raised when circuit breaker is open"""
    pass

class ErrorBoundary:
    """Error boundary for catching and handling errors gracefully"""
    
    def __init__(self, name: str, fallback_func: Optional[Callable] = None):
        self.name = name
        self.fallback_func = fallback_func
        self.error_count = 0
        self.last_error = None
        self.logger = logging.getLogger(f"ErrorBoundary.{name}")
    
    def execute(self, func: Callable, *args, **kwargs) -> Tuple[Any, bool]:
        """
        Execute function with error boundary protection
        Returns (result, success) tuple
        """
        try:
            result = func(*args, **kwargs)
            return result, True
            
        except Exception as e:
            self.error_count += 1
            self.last_error = e
            self.logger.error(f"Error in {self.name}: {e}")
            
            if self.fallback_func:
                try:
                    fallback_result = self.fallback_func(*args, **kwargs)
                    self.logger.info(f"Fallback function executed successfully for {self.name}")
                    return fallback_result, False  # Success but used fallback
                except Exception as fallback_error:
                    self.logger.error(f"Fallback function also failed for {self.name}: {fallback_error}")
                    return None, False
            
            return None, False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get error boundary statistics"""
        return {
            'name': self.name,
            'error_count': self.error_count,
            'last_error': str(self.last_error) if self.last_error else None
        }

class RetryPolicy:
    """Retry policy for handling transient failures"""
    
    def __init__(self, max_retries: int = 3, backoff_factor: float = 2.0, 
                 initial_delay: float = 1.0, max_delay: float = 60.0):
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.logger = logging.getLogger("RetryPolicy")
    
    def execute(self, func: Callable, *args, **kwargs) -> Any:
        """Execute function with retry policy"""
        last_exception = None
        delay = self.initial_delay
        
        for attempt in range(self.max_retries + 1):
            try:
                return func(*args, **kwargs)
                
            except Exception as e:
                last_exception = e
                
                if attempt == self.max_retries:
                    self.logger.error(f"Max retries ({self.max_retries}) exceeded for {func.__name__}")
                    raise
                
                self.logger.warning(f"Attempt {attempt + 1} failed for {func.__name__}: {e}")
                time.sleep(delay)
                delay = min(delay * self.backoff_factor, self.max_delay)
        
        raise last_exception

class FaultToleranceManager:
    """Central manager for fault tolerance patterns"""
    
    def __init__(self):
        self.circuit_breakers: Dict[str, CircuitBreaker] = {}
        self.error_boundaries: Dict[str, ErrorBoundary] = {}
        self.retry_policies: Dict[str, RetryPolicy] = {}
        self._lock = threading.RLock()
        self.logger = logging.getLogger("FaultToleranceManager")
    
    def create_circuit_breaker(self, name: str, config: CircuitBreakerConfig = None) -> CircuitBreaker:
        """Create a new circuit breaker"""
        with self._lock:
            if name in self.circuit_breakers:
                return self.circuit_breakers[name]
            
            cb = CircuitBreaker(name, config)
            self.circuit_breakers[name] = cb
            self.logger.info(f"Created circuit breaker: {name}")
            return cb
    
    def create_error_boundary(self, name: str, fallback_func: Optional[Callable] = None) -> ErrorBoundary:
        """Create a new error boundary"""
        with self._lock:
            if name in self.error_boundaries:
                return self.error_boundaries[name]
            
            eb = ErrorBoundary(name, fallback_func)
            self.error_boundaries[name] = eb
            self.logger.info(f"Created error boundary: {name}")
            return eb
    
    def create_retry_policy(self, name: str, **kwargs) -> RetryPolicy:
        """Create a new retry policy"""
        with self._lock:
            if name in self.retry_policies:
                return self.retry_policies[name]
            
            rp = RetryPolicy(**kwargs)
            self.retry_policies[name] = rp
            self.logger.info(f"Created retry policy: {name}")
            return rp
    
    def get_circuit_breaker(self, name: str) -> Optional[CircuitBreaker]:
        """Get existing circuit breaker"""
        return self.circuit_breakers.get(name)
    
    def get_error_boundary(self, name: str) -> Optional[ErrorBoundary]:
        """Get existing error boundary"""
        return self.error_boundaries.get(name)
    
    def get_retry_policy(self, name: str) -> Optional[RetryPolicy]:
        """Get existing retry policy"""
        return self.retry_policies.get(name)
    
    def get_system_health(self) -> Dict[str, Any]:
        """Get system health including all fault tolerance components"""
        with self._lock:
            health = {
                'circuit_breakers': {},
                'error_boundaries': {},
                'timestamp': time.time()
            }
            
            for name, cb in self.circuit_breakers.items():
                health['circuit_breakers'][name] = cb.get_state()
            
            for name, eb in self.error_boundaries.items():
                health['error_boundaries'][name] = eb.get_stats()
            
            return health

# Decorators for easy application of fault tolerance patterns

def circuit_breaker(name: str, config: CircuitBreakerConfig = None):
    """Decorator to apply circuit breaker to a function"""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Get or create circuit breaker
            manager = FaultToleranceManager()
            cb = manager.get_circuit_breaker(name) or manager.create_circuit_breaker(name, config)
            return cb.call(func, *args, **kwargs)
        return wrapper
    return decorator

def error_boundary(name: str, fallback_func: Optional[Callable] = None):
    """Decorator to apply error boundary to a function"""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Get or create error boundary
            manager = FaultToleranceManager()
            eb = manager.get_error_boundary(name) or manager.create_error_boundary(name, fallback_func)
            result, success = eb.execute(func, *args, **kwargs)
            if not success:
                raise Exception(f"Error boundary {name} caught error and fallback failed")
            return result
        return wrapper
    return decorator

def retry(max_retries: int = 3, backoff_factor: float = 2.0, 
          initial_delay: float = 1.0, max_delay: float = 60.0):
    """Decorator to apply retry policy to a function"""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            policy = RetryPolicy(max_retries, backoff_factor, initial_delay, max_delay)
            return policy.execute(func, *args, **kwargs)
        return wrapper
    return decorator

# Global fault tolerance manager instance
fault_tolerance_manager = FaultToleranceManager()
