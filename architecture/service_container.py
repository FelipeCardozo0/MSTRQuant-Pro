"""
Dependency Injection Container for MSTR Derivatives Pricing System
Implements service locator pattern with proper lifecycle management
"""

import logging
from typing import Dict, Any, Type, TypeVar, Callable, Optional
from abc import ABC, abstractmethod
import threading
from contextlib import contextmanager

T = TypeVar('T')

class ServiceContainer:
    """Dependency injection container with singleton and transient lifecycle support"""
    
    def __init__(self):
        self._services: Dict[str, Any] = {}
        self._factories: Dict[str, Callable] = {}
        self._singletons: Dict[str, Any] = {}
        self._lock = threading.RLock()
        self._logger = logging.getLogger(__name__)
    
    def register_singleton(self, interface: Type[T], implementation: Type[T], *args, **kwargs):
        """Register a singleton service"""
        key = interface.__name__
        self._factories[key] = lambda: implementation(*args, **kwargs)
        self._logger.info(f"Registered singleton: {key}")
    
    def register_transient(self, interface: Type[T], implementation: Type[T], *args, **kwargs):
        """Register a transient service (new instance each time)"""
        key = interface.__name__
        self._factories[key] = lambda: implementation(*args, **kwargs)
        self._services[key] = 'transient'
        self._logger.info(f"Registered transient: {key}")
    
    def register_instance(self, interface: Type[T], instance: T):
        """Register a pre-created instance"""
        key = interface.__name__
        self._singletons[key] = instance
        self._logger.info(f"Registered instance: {key}")
    
    def register_factory(self, interface: Type[T], factory: Callable[[], T]):
        """Register a custom factory function"""
        key = interface.__name__
        self._factories[key] = factory
        self._logger.info(f"Registered factory: {key}")
    
    def get(self, interface: Type[T]) -> T:
        """Get service instance"""
        key = interface.__name__
        
        with self._lock:
            # Check if already instantiated singleton
            if key in self._singletons:
                return self._singletons[key]
            
            # Check if we have a factory
            if key not in self._factories:
                raise ValueError(f"Service not registered: {key}")
            
            # Create instance
            instance = self._factories[key]()
            
            # Store as singleton if not marked as transient
            if key not in self._services or self._services[key] != 'transient':
                self._singletons[key] = instance
            
            return instance
    
    def is_registered(self, interface: Type[T]) -> bool:
        """Check if service is registered"""
        key = interface.__name__
        return key in self._factories or key in self._singletons
    
    def clear(self):
        """Clear all registered services"""
        with self._lock:
            self._services.clear()
            self._factories.clear()
            self._singletons.clear()
            self._logger.info("Service container cleared")
    
    @contextmanager
    def scope(self):
        """Create a scoped container for testing"""
        original_services = self._services.copy()
        original_factories = self._factories.copy()
        original_singletons = self._singletons.copy()
        
        try:
            yield self
        finally:
            self._services = original_services
            self._factories = original_factories
            self._singletons = original_singletons

# Global service container
container = ServiceContainer()

def register_service(interface: Type[T], implementation: Type[T], lifecycle: str = 'singleton', *args, **kwargs):
    """Convenience function for service registration"""
    if lifecycle == 'singleton':
        container.register_singleton(interface, implementation, *args, **kwargs)
    elif lifecycle == 'transient':
        container.register_transient(interface, implementation, *args, **kwargs)
    else:
        raise ValueError(f"Invalid lifecycle: {lifecycle}")

def get_service(interface: Type[T]) -> T:
    """Convenience function for service resolution"""
    return container.get(interface)

def inject(interface: Type[T]):
    """Decorator for dependency injection"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            service = get_service(interface)
            return func(service, *args, **kwargs)
        return wrapper
    return decorator
