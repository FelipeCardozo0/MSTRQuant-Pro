"""
Memory management utilities for MSTR derivatives pricing system
"""

import gc
import logging
from typing import Any, Optional
import functools
import os

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

logger = logging.getLogger(__name__)

class MemoryManager:
    """Memory management and cleanup utilities"""
    
    @staticmethod
    def cleanup_tensorflow_memory():
        """Clean up TensorFlow GPU memory"""
        if not TF_AVAILABLE:
            return
            
        try:
            # Clear TensorFlow session
            tf.keras.backend.clear_session()
            
            # If GPU is available, clear GPU memory
            gpus = tf.config.experimental.list_physical_devices('GPU')
            if gpus:
                for gpu in gpus:
                    tf.config.experimental.reset_memory_growth(gpu)
            
            # Force garbage collection
            gc.collect()
            
            logger.info("TensorFlow memory cleaned up")
        except Exception as e:
            logger.error(f"Error cleaning TensorFlow memory: {e}")
    
    @staticmethod
    def cleanup_python_memory():
        """Clean up Python memory"""
        try:
            # Force garbage collection multiple times
            for _ in range(3):
                gc.collect()
            
            logger.info("Python memory cleaned up")
        except Exception as e:
            logger.error(f"Error cleaning Python memory: {e}")
    
    @staticmethod
    def get_memory_usage() -> dict:
        """Get current memory usage"""
        try:
            if PSUTIL_AVAILABLE:
                process = psutil.Process()
                memory_info = process.memory_info()
                
                return {
                    'rss': memory_info.rss / 1024 / 1024,  # MB
                    'vms': memory_info.vms / 1024 / 1024,  # MB
                    'percent': process.memory_percent()
                }
            else:
                # Fallback method using os
                import resource
                usage = resource.getrusage(resource.RUSAGE_SELF)
                return {
                    'rss': usage.ru_maxrss / 1024,  # Convert to MB (on macOS ru_maxrss is in bytes)
                    'vms': 0,  # Not available without psutil
                    'percent': 0  # Not available without psutil
                }
        except Exception as e:
            logger.error(f"Error getting memory usage: {e}")
            return {'rss': 0, 'vms': 0, 'percent': 0}
    
    @staticmethod
    def monitor_memory_usage(func):
        """Decorator to monitor memory usage of functions"""
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            memory_before = MemoryManager.get_memory_usage()
            logger.info(f"Memory before {func.__name__}: {memory_before['rss']:.1f} MB")
            
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                memory_after = MemoryManager.get_memory_usage()
                logger.info(f"Memory after {func.__name__}: {memory_after['rss']:.1f} MB")
                
                # Clean up if memory usage increased significantly
                memory_increase = memory_after['rss'] - memory_before['rss']
                if memory_increase > 1000:  # 1GB increase
                    logger.warning(f"Large memory increase detected: {memory_increase:.1f} MB, cleaning up...")
                    MemoryManager.cleanup_python_memory()
                    if TF_AVAILABLE:
                        MemoryManager.cleanup_tensorflow_memory()
        
        return wrapper
    
    @staticmethod
    def force_cleanup():
        """Force comprehensive memory cleanup"""
        logger.info("Forcing comprehensive memory cleanup...")
        
        # Python cleanup
        MemoryManager.cleanup_python_memory()
        
        # TensorFlow cleanup
        if TF_AVAILABLE:
            MemoryManager.cleanup_tensorflow_memory()
        
        # Final garbage collection
        gc.collect()
        
        # Log final memory state
        final_memory = MemoryManager.get_memory_usage()
        logger.info(f"Memory after cleanup: {final_memory['rss']:.1f} MB")
    
    @staticmethod
    def check_memory_threshold(threshold_mb: float = 8192) -> bool:
        """Check if memory usage exceeds threshold"""
        memory_usage = MemoryManager.get_memory_usage()
        return memory_usage['rss'] > threshold_mb
    
    @staticmethod
    def safe_del(obj, obj_name: str = "object"):
        """Safely delete object and clean up memory"""
        try:
            del obj
            logger.debug(f"Deleted {obj_name}")
        except Exception as e:
            logger.error(f"Error deleting {obj_name}: {e}")
        
        # Force garbage collection after deletion
        gc.collect()
