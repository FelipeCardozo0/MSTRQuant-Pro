"""
Service interfaces for MSTR derivatives pricing system
Defines contracts for all major system components
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np

class IDataCollector(ABC):
    """Interface for data collection services"""
    
    @abstractmethod
    def fetch_stock_data(self) -> pd.DataFrame:
        """Fetch stock market data"""
        pass
    
    @abstractmethod
    def generate_realistic_options_data(self) -> pd.DataFrame:
        """Generate realistic synthetic options data"""
        pass
    
    @abstractmethod
    def get_market_data(self) -> pd.DataFrame:
        """Get market indicators (VIX, SPY, etc.)"""
        pass
    
    @abstractmethod
    def save_data(self) -> bool:
        """Save collected data to storage"""
        pass
    
    @abstractmethod
    def load_data(self) -> bool:
        """Load data from storage"""
        pass

class IFeatureEngineer(ABC):
    """Interface for feature engineering services"""
    
    @abstractmethod
    def create_market_features(self, stock_data: pd.DataFrame) -> pd.DataFrame:
        """Create market-derived features"""
        pass
    
    @abstractmethod
    def create_options_features(self, options_data: pd.DataFrame, 
                              stock_features: pd.DataFrame) -> pd.DataFrame:
        """Create options-specific features"""
        pass
    
    @abstractmethod
    def prepare_ml_features(self, features_df: pd.DataFrame, 
                           target_column: str = 'Option_Price') -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features for ML training"""
        pass
    
    @abstractmethod
    def scale_features(self, X_train: pd.DataFrame, 
                      X_test: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """Scale features for ML models"""
        pass

class IModelTrainer(ABC):
    """Interface for model training services"""
    
    @abstractmethod
    def train_neural_network(self, X_train: pd.DataFrame, y_train: pd.Series,
                           X_val: pd.DataFrame, y_val: pd.Series) -> Any:
        """Train neural network model"""
        pass
    
    @abstractmethod
    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """Train random forest model"""
        pass
    
    @abstractmethod
    def train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """Train XGBoost model"""
        pass
    
    @abstractmethod
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Evaluate model performance"""
        pass

class IModelPredictor(ABC):
    """Interface for model prediction services"""
    
    @abstractmethod
    def predict_single(self, features: np.ndarray) -> float:
        """Predict single option price"""
        pass
    
    @abstractmethod
    def predict_batch(self, features_df: pd.DataFrame) -> np.ndarray:
        """Predict batch of option prices"""
        pass
    
    @abstractmethod
    def get_prediction_confidence(self, features: np.ndarray) -> float:
        """Get prediction confidence score"""
        pass

class IDataValidator(ABC):
    """Interface for data validation services"""
    
    @abstractmethod
    def validate_stock_data(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate stock data quality"""
        pass
    
    @abstractmethod
    def validate_options_data(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate options data quality"""
        pass
    
    @abstractmethod
    def validate_features(self, features: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate feature data quality"""
        pass

class IConfigurationService(ABC):
    """Interface for configuration management"""
    
    @abstractmethod
    def get_config(self, key: str, default: Any = None) -> Any:
        """Get configuration value"""
        pass
    
    @abstractmethod
    def set_config(self, key: str, value: Any) -> None:
        """Set configuration value"""
        pass
    
    @abstractmethod
    def load_config(self, config_path: str) -> bool:
        """Load configuration from file"""
        pass
    
    @abstractmethod
    def save_config(self, config_path: str) -> bool:
        """Save configuration to file"""
        pass

class ILogger(ABC):
    """Interface for logging services"""
    
    @abstractmethod
    def info(self, message: str, **kwargs) -> None:
        """Log info message"""
        pass
    
    @abstractmethod
    def warning(self, message: str, **kwargs) -> None:
        """Log warning message"""
        pass
    
    @abstractmethod
    def error(self, message: str, **kwargs) -> None:
        """Log error message"""
        pass
    
    @abstractmethod
    def debug(self, message: str, **kwargs) -> None:
        """Log debug message"""
        pass

class ICacheService(ABC):
    """Interface for caching services"""
    
    @abstractmethod
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        pass
    
    @abstractmethod
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value in cache"""
        pass
    
    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete value from cache"""
        pass
    
    @abstractmethod
    def clear(self) -> bool:
        """Clear all cache entries"""
        pass

class IMonitoringService(ABC):
    """Interface for monitoring and metrics services"""
    
    @abstractmethod
    def record_metric(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Record a metric value"""
        pass
    
    @abstractmethod
    def increment_counter(self, name: str, value: int = 1, tags: Optional[Dict[str, str]] = None) -> None:
        """Increment a counter metric"""
        pass
    
    @abstractmethod
    def record_timing(self, name: str, duration_ms: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Record a timing metric"""
        pass
    
    @abstractmethod
    def health_check(self) -> Dict[str, Any]:
        """Perform system health check"""
        pass

class IErrorHandler(ABC):
    """Interface for error handling services"""
    
    @abstractmethod
    def handle_error(self, error: Exception, context: str) -> None:
        """Handle and log error"""
        pass
    
    @abstractmethod
    def handle_critical_error(self, error: Exception, context: str) -> None:
        """Handle critical error with alerting"""
        pass
    
    @abstractmethod
    def is_circuit_breaker_open(self, service_name: str) -> bool:
        """Check if circuit breaker is open for service"""
        pass
    
    @abstractmethod
    def record_failure(self, service_name: str) -> None:
        """Record service failure for circuit breaker"""
        pass
