"""
Service implementations for MSTR derivatives pricing system
Concrete implementations of all service interfaces
"""

import logging
import time
import json
import os
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import threading
from collections import defaultdict

from .interfaces import (
    IDataCollector, IFeatureEngineer, IModelTrainer, IModelPredictor,
    IDataValidator, IConfigurationService, ILogger, ICacheService,
    IMonitoringService, IErrorHandler
)

class ConfigurationService(IConfigurationService):
    """Configuration management service"""
    
    def __init__(self, config_dict: Optional[Dict] = None):
        self._config = config_dict or {}
        self._lock = threading.RLock()
    
    def get_config(self, key: str, default: Any = None) -> Any:
        """Get configuration value"""
        with self._lock:
            return self._config.get(key, default)
    
    def set_config(self, key: str, value: Any) -> None:
        """Set configuration value"""
        with self._lock:
            self._config[key] = value
    
    def load_config(self, config_path: str) -> bool:
        """Load configuration from file"""
        try:
            with open(config_path, 'r') as f:
                self._config = json.load(f)
            return True
        except Exception as e:
            logging.error(f"Failed to load config from {config_path}: {e}")
            return False
    
    def save_config(self, config_path: str) -> bool:
        """Save configuration to file"""
        try:
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            with open(config_path, 'w') as f:
                json.dump(self._config, f, indent=2)
            return True
        except Exception as e:
            logging.error(f"Failed to save config to {config_path}: {e}")
            return False

class EnhancedLogger(ILogger):
    """Enhanced logging service with structured logging"""
    
    def __init__(self, name: str = "MSTRSystem", level: int = logging.INFO):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
    
    def info(self, message: str, **kwargs) -> None:
        """Log info message"""
        self.logger.info(self._format_message(message, **kwargs))
    
    def warning(self, message: str, **kwargs) -> None:
        """Log warning message"""
        self.logger.warning(self._format_message(message, **kwargs))
    
    def error(self, message: str, **kwargs) -> None:
        """Log error message"""
        self.logger.error(self._format_message(message, **kwargs))
    
    def debug(self, message: str, **kwargs) -> None:
        """Log debug message"""
        self.logger.debug(self._format_message(message, **kwargs))
    
    def _format_message(self, message: str, **kwargs) -> str:
        """Format message with additional context"""
        if kwargs:
            context = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
            return f"{message} | {context}"
        return message

class InMemoryCacheService(ICacheService):
    """In-memory cache service with TTL support"""
    
    def __init__(self, max_size: int = 1000):
        self._cache: Dict[str, Tuple[Any, float]] = {}
        self._max_size = max_size
        self._lock = threading.RLock()
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        with self._lock:
            if key not in self._cache:
                return None
            
            value, expiry = self._cache[key]
            if expiry > 0 and time.time() > expiry:
                del self._cache[key]
                return None
            
            return value
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value in cache"""
        with self._lock:
            # Evict oldest entries if cache is full
            if len(self._cache) >= self._max_size:
                oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
                del self._cache[oldest_key]
            
            expiry = time.time() + ttl if ttl else 0
            self._cache[key] = (value, expiry)
            return True
    
    def delete(self, key: str) -> bool:
        """Delete value from cache"""
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False
    
    def clear(self) -> bool:
        """Clear all cache entries"""
        with self._lock:
            self._cache.clear()
            return True

class MonitoringService(IMonitoringService):
    """Monitoring and metrics service"""
    
    def __init__(self):
        self._metrics: Dict[str, List[float]] = defaultdict(list)
        self._counters: Dict[str, int] = defaultdict(int)
        self._timings: Dict[str, List[float]] = defaultdict(list)
        self._lock = threading.RLock()
    
    def record_metric(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Record a metric value"""
        with self._lock:
            key = self._format_key(name, tags)
            self._metrics[key].append(value)
    
    def increment_counter(self, name: str, value: int = 1, tags: Optional[Dict[str, str]] = None) -> None:
        """Increment a counter metric"""
        with self._lock:
            key = self._format_key(name, tags)
            self._counters[key] += value
    
    def record_timing(self, name: str, duration_ms: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Record a timing metric"""
        with self._lock:
            key = self._format_key(name, tags)
            self._timings[key].append(duration_ms)
    
    def health_check(self) -> Dict[str, Any]:
        """Perform system health check"""
        with self._lock:
            return {
                'status': 'healthy',
                'timestamp': datetime.now().isoformat(),
                'metrics_count': len(self._metrics),
                'counters_count': len(self._counters),
                'timings_count': len(self._timings)
            }
    
    def _format_key(self, name: str, tags: Optional[Dict[str, str]]) -> str:
        """Format metric key with tags"""
        if not tags:
            return name
        tag_str = ",".join([f"{k}={v}" for k, v in sorted(tags.items())])
        return f"{name}[{tag_str}]"
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of all metrics"""
        with self._lock:
            summary = {}
            
            # Metrics summary
            for key, values in self._metrics.items():
                if values:
                    summary[f"metric_{key}"] = {
                        'count': len(values),
                        'mean': np.mean(values),
                        'min': np.min(values),
                        'max': np.max(values),
                        'std': np.std(values)
                    }
            
            # Counters summary
            for key, value in self._counters.items():
                summary[f"counter_{key}"] = value
            
            # Timings summary
            for key, values in self._timings.items():
                if values:
                    summary[f"timing_{key}"] = {
                        'count': len(values),
                        'mean_ms': np.mean(values),
                        'p95_ms': np.percentile(values, 95),
                        'p99_ms': np.percentile(values, 99)
                    }
            
            return summary

class CircuitBreakerErrorHandler(IErrorHandler):
    """Error handler with circuit breaker pattern"""
    
    def __init__(self, failure_threshold: int = 5, timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self._failures: Dict[str, List[float]] = defaultdict(list)
        self._circuit_states: Dict[str, str] = defaultdict(lambda: 'closed')
        self._lock = threading.RLock()
    
    def handle_error(self, error: Exception, context: str) -> None:
        """Handle and log error"""
        logging.error(f"Error in {context}: {error}")
    
    def handle_critical_error(self, error: Exception, context: str) -> None:
        """Handle critical error with alerting"""
        logging.critical(f"CRITICAL ERROR in {context}: {error}")
        # In production, this would send alerts to monitoring systems
    
    def is_circuit_breaker_open(self, service_name: str) -> bool:
        """Check if circuit breaker is open for service"""
        with self._lock:
            state = self._circuit_states[service_name]
            if state == 'open':
                # Check if timeout has passed
                failures = self._failures[service_name]
                if failures and time.time() - failures[-1] > self.timeout:
                    self._circuit_states[service_name] = 'half-open'
                    return False
                return True
            return False
    
    def record_failure(self, service_name: str) -> None:
        """Record service failure for circuit breaker"""
        with self._lock:
            current_time = time.time()
            self._failures[service_name].append(current_time)
            
            # Keep only recent failures
            cutoff_time = current_time - self.timeout
            self._failures[service_name] = [
                f for f in self._failures[service_name] if f > cutoff_time
            ]
            
            # Check if circuit should open
            if len(self._failures[service_name]) >= self.failure_threshold:
                self._circuit_states[service_name] = 'open'
                logging.warning(f"Circuit breaker opened for {service_name}")
    
    def record_success(self, service_name: str) -> None:
        """Record service success to close circuit breaker"""
        with self._lock:
            if self._circuit_states[service_name] == 'half-open':
                self._circuit_states[service_name] = 'closed'
                self._failures[service_name].clear()
                logging.info(f"Circuit breaker closed for {service_name}")

class DataValidator(IDataValidator):
    """Data validation service"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def validate_stock_data(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate stock data quality"""
        errors = []
        
        # Check required columns
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_columns = [col for col in required_columns if col not in data.columns]
        if missing_columns:
            errors.append(f"Missing required columns: {missing_columns}")
        
        # Check for null values in core price columns only (ignore calculated columns)
        core_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        core_data = data[core_columns] if all(col in data.columns for col in core_columns) else data
        
        if core_data.isnull().any().any():
            null_columns = core_data.columns[core_data.isnull().any()].tolist()
            errors.append(f"Null values found in core columns: {null_columns}")
        
        # Check for negative prices
        price_columns = ['Open', 'High', 'Low', 'Close']
        for col in price_columns:
            if col in data.columns and (data[col] <= 0).any():
                errors.append(f"Negative or zero prices found in {col}")
        
        # Check for negative volume
        if 'Volume' in data.columns and (data['Volume'] < 0).any():
            errors.append("Negative volume found")
        
        # Check OHLC relationships
        if all(col in data.columns for col in ['Open', 'High', 'Low', 'Close']):
            if not ((data['High'] >= data['Low']) & 
                   (data['High'] >= data['Open']) & 
                   (data['High'] >= data['Close']) &
                   (data['Low'] <= data['Open']) & 
                   (data['Low'] <= data['Close'])).all():
                errors.append("Invalid OHLC relationships found")
        
        is_valid = len(errors) == 0
        if not is_valid:
            self.logger.warning(f"Stock data validation failed: {errors}")
        
        return is_valid, errors
    
    def validate_options_data(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate options data quality"""
        errors = []
        
        # Check required columns
        required_columns = ['Strike', 'Time_to_Expiration', 'Type', 'Option_Price']
        missing_columns = [col for col in required_columns if col not in data.columns]
        if missing_columns:
            errors.append(f"Missing required columns: {missing_columns}")
        
        # Check for null values
        if data.isnull().any().any():
            null_columns = data.columns[data.isnull().any()].tolist()
            errors.append(f"Null values found in columns: {null_columns}")
        
        # Check for negative strikes
        if 'Strike' in data.columns and (data['Strike'] <= 0).any():
            errors.append("Negative or zero strikes found")
        
        # Check for negative time to expiration
        if 'Time_to_Expiration' in data.columns and (data['Time_to_Expiration'] < 0).any():
            errors.append("Negative time to expiration found")
        
        # Check for negative option prices
        if 'Option_Price' in data.columns and (data['Option_Price'] < 0).any():
            errors.append("Negative option prices found")
        
        # Check option types
        if 'Type' in data.columns:
            valid_types = ['call', 'put']
            invalid_types = data[~data['Type'].isin(valid_types)]['Type'].unique()
            if len(invalid_types) > 0:
                errors.append(f"Invalid option types found: {invalid_types}")
        
        is_valid = len(errors) == 0
        if not is_valid:
            self.logger.warning(f"Options data validation failed: {errors}")
        
        return is_valid, errors
    
    def validate_features(self, features: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate feature data quality"""
        errors = []
        
        # Check for null values
        if features.isnull().any().any():
            null_columns = features.columns[features.isnull().any()].tolist()
            errors.append(f"Null values found in feature columns: {null_columns}")
        
        # Check for infinite values
        if np.isinf(features.select_dtypes(include=[np.number])).any().any():
            inf_columns = features.columns[np.isinf(features.select_dtypes(include=[np.number])).any()].tolist()
            errors.append(f"Infinite values found in feature columns: {inf_columns}")
        
        # Check for constant features (no variance) - but allow some constant features
        constant_features = []
        for col in features.select_dtypes(include=[np.number]).columns:
            if features[col].nunique() <= 1:
                constant_features.append(col)
        
        # Only warn if more than 20% of features are constant
        if len(constant_features) > len(features.columns) * 0.2:
            errors.append(f"Too many constant features found: {constant_features}")
        elif constant_features:
            # Log warning but don't fail validation
            self.logger.warning(f"Some constant features found (acceptable): {constant_features}")
        
        is_valid = len(errors) == 0
        if not is_valid:
            self.logger.warning(f"Feature validation failed: {errors}")
        
        return is_valid, errors
