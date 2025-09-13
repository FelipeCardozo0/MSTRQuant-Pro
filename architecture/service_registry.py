"""
Service registration and application bootstrap for MSTR derivatives pricing system
"""

import logging
import sys
import os
from typing import Dict, Any
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .service_container import container, register_service
from .services import (
    ConfigurationService, EnhancedLogger, InMemoryCacheService,
    MonitoringService, CircuitBreakerErrorHandler, DataValidator
)
from .interfaces import (
    IDataCollector, IFeatureEngineer, IModelTrainer, IModelPredictor,
    IDataValidator, IConfigurationService, ILogger, ICacheService,
    IMonitoringService, IErrorHandler
)

# Import existing modules to wrap as services
from data_collector import MSTRDataCollector
from feature_engineering_secure import SecureFeatureEngineer
from ml_models import DerivativesPricingModels
from security.input_validator import MSTRInputValidator
from security.file_handler import SecureFileHandler
from utils.memory_manager import MemoryManager

class ServiceRegistry:
    """Service registry and application bootstrap"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._initialized = False
    
    def register_all_services(self, config: Dict[str, Any] = None):
        """Register all application services"""
        if self._initialized:
            return
        
        self.logger.info("Registering application services...")
        
        # Core infrastructure services
        register_service(IConfigurationService, ConfigurationService, 'singleton', config or {})
        register_service(ILogger, EnhancedLogger, 'singleton')
        register_service(ICacheService, InMemoryCacheService, 'singleton')
        register_service(IMonitoringService, MonitoringService, 'singleton')
        register_service(IErrorHandler, CircuitBreakerErrorHandler, 'singleton')
        register_service(IDataValidator, DataValidator, 'singleton')
        
        # Business services
        register_service(IDataCollector, MSTRDataCollector, 'transient')
        register_service(IFeatureEngineer, SecureFeatureEngineer, 'transient')
        register_service(IModelTrainer, DerivativesPricingModels, 'transient')
        
        # Security services
        register_service(MSTRInputValidator, MSTRInputValidator, 'singleton')
        register_service(SecureFileHandler, SecureFileHandler, 'singleton')
        register_service(MemoryManager, MemoryManager, 'singleton')
        
        self._initialized = True
        self.logger.info("All services registered successfully")
    
    def get_service(self, service_type):
        """Get service instance"""
        return container.get(service_type)
    
    def health_check(self) -> Dict[str, Any]:
        """Perform system health check"""
        try:
            monitoring = self.get_service(IMonitoringService)
            return monitoring.health_check()
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

# Global service registry instance
service_registry = ServiceRegistry()

def bootstrap_application(config: Dict[str, Any] = None) -> ServiceRegistry:
    """Bootstrap the application with all services"""
    service_registry.register_all_services(config)
    return service_registry

def get_service(service_type):
    """Convenience function to get service"""
    return service_registry.get_service(service_type)

# Interfaces are already imported above
