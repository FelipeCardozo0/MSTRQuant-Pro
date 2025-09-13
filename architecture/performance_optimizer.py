"""
Performance optimization utilities for MSTR derivatives pricing system
Implements vectorization, caching, and performance monitoring
"""

import time
import functools
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Callable, Any, Tuple
import threading
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
from dataclasses import dataclass
import hashlib
import pickle

@dataclass
class PerformanceMetrics:
    """Performance metrics data class"""
    function_name: str
    execution_time: float
    memory_usage: float
    cache_hit: bool = False
    vectorized: bool = False
    parallel: bool = False

class PerformanceMonitor:
    """Performance monitoring and profiling"""
    
    def __init__(self):
        self.metrics: List[PerformanceMetrics] = []
        self._lock = threading.RLock()
        self.logger = logging.getLogger("PerformanceMonitor")
    
    def record_execution(self, metrics: PerformanceMetrics):
        """Record performance metrics"""
        with self._lock:
            self.metrics.append(metrics)
    
    def get_function_stats(self, function_name: str) -> Dict[str, Any]:
        """Get statistics for a specific function"""
        with self._lock:
            function_metrics = [m for m in self.metrics if m.function_name == function_name]
            
            if not function_metrics:
                return {}
            
            execution_times = [m.execution_time for m in function_metrics]
            memory_usage = [m.memory_usage for m in function_metrics]
            cache_hits = sum(1 for m in function_metrics if m.cache_hit)
            
            return {
                'function_name': function_name,
                'call_count': len(function_metrics),
                'avg_execution_time': np.mean(execution_times),
                'min_execution_time': np.min(execution_times),
                'max_execution_time': np.max(execution_times),
                'std_execution_time': np.std(execution_times),
                'avg_memory_usage': np.mean(memory_usage),
                'cache_hit_rate': cache_hits / len(function_metrics),
                'vectorized_calls': sum(1 for m in function_metrics if m.vectorized),
                'parallel_calls': sum(1 for m in function_metrics if m.parallel)
            }
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get overall system performance statistics"""
        with self._lock:
            if not self.metrics:
                return {}
            
            all_times = [m.execution_time for m in self.metrics]
            all_memory = [m.memory_usage for m in self.metrics]
            
            return {
                'total_calls': len(self.metrics),
                'avg_execution_time': np.mean(all_times),
                'total_execution_time': np.sum(all_times),
                'avg_memory_usage': np.mean(all_memory),
                'cache_hit_rate': sum(1 for m in self.metrics if m.cache_hit) / len(self.metrics),
                'vectorization_rate': sum(1 for m in self.metrics if m.vectorized) / len(self.metrics),
                'parallelization_rate': sum(1 for m in self.metrics if m.parallel) / len(self.metrics)
            }

class VectorizationOptimizer:
    """Vectorization optimization utilities"""
    
    @staticmethod
    def vectorize_calculations(data: pd.DataFrame, operations: List[str]) -> pd.DataFrame:
        """Apply vectorized operations to DataFrame"""
        result = data.copy()
        
        for operation in operations:
            if operation == 'rolling_mean':
                for window in [5, 10, 20]:
                    result[f'rolling_mean_{window}'] = result['Close'].rolling(window=window).mean()
            
            elif operation == 'rolling_std':
                for window in [5, 10, 20]:
                    result[f'rolling_std_{window}'] = result['Close'].rolling(window=window).std()
            
            elif operation == 'returns':
                result['returns'] = result['Close'].pct_change()
                result['log_returns'] = np.log(result['Close'] / result['Close'].shift(1))
            
            elif operation == 'volatility':
                returns = result['Close'].pct_change()
                for window in [5, 10, 20]:
                    result[f'volatility_{window}'] = returns.rolling(window=window).std() * np.sqrt(252)
            
            elif operation == 'technical_indicators':
                # RSI
                delta = result['Close'].diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
                rs = gain / loss
                result['rsi'] = 100 - (100 / (1 + rs))
                
                # MACD
                ema_12 = result['Close'].ewm(span=12).mean()
                ema_26 = result['Close'].ewm(span=26).mean()
                result['macd'] = ema_12 - ema_26
                result['macd_signal'] = result['macd'].ewm(span=9).mean()
                
                # Bollinger Bands
                sma_20 = result['Close'].rolling(window=20).mean()
                std_20 = result['Close'].rolling(window=20).std()
                result['bb_upper'] = sma_20 + (std_20 * 2)
                result['bb_lower'] = sma_20 - (std_20 * 2)
                result['bb_position'] = (result['Close'] - result['bb_lower']) / (result['bb_upper'] - result['bb_lower'])
        
        return result
    
    @staticmethod
    def batch_process_options(options_data: pd.DataFrame, batch_size: int = 1000) -> pd.DataFrame:
        """Process options data in batches for better performance"""
        results = []
        
        for i in range(0, len(options_data), batch_size):
            batch = options_data.iloc[i:i+batch_size].copy()
            
            # Vectorized calculations for the batch
            batch['time_to_exp_sqrt'] = np.sqrt(batch['Time_to_Expiration'])
            batch['vol_sqrt_t'] = batch['Historical_Vol'] * batch['time_to_exp_sqrt']
            batch['moneyness'] = batch['Stock_Price'] / batch['Strike']
            batch['log_moneyness'] = np.log(batch['moneyness'])
            
            # Black-Scholes components (vectorized)
            d1 = (batch['log_moneyness'] + 
                  (batch['Risk_Free_Rate'] + 0.5 * batch['Historical_Vol']**2) * batch['Time_to_Expiration']) / batch['vol_sqrt_t']
            d2 = d1 - batch['vol_sqrt_t']
            
            # Normal CDF approximation (vectorized)
            from scipy.stats import norm
            batch['d1_cdf'] = norm.cdf(d1)
            batch['d2_cdf'] = norm.cdf(d2)
            
            # Option prices (vectorized)
            call_prices = (batch['Stock_Price'] * batch['d1_cdf'] - 
                          batch['Strike'] * np.exp(-batch['Risk_Free_Rate'] * batch['Time_to_Expiration']) * batch['d2_cdf'])
            
            batch['calculated_price'] = np.where(batch['Type'] == 'call', call_prices, 
                                                call_prices - batch['Stock_Price'] + batch['Strike'])
            
            results.append(batch)
        
        return pd.concat(results, ignore_index=True)

class AdvancedCache:
    """Advanced caching with TTL, size limits, and performance tracking"""
    
    def __init__(self, max_size: int = 10000, default_ttl: int = 3600):
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._cache: Dict[str, Tuple[Any, float, float]] = {}  # key -> (value, expiry, access_time)
        self._access_order: List[str] = []
        self._lock = threading.RLock()
        self.hit_count = 0
        self.miss_count = 0
        self.logger = logging.getLogger("AdvancedCache")
    
    def _generate_key(self, func_name: str, args: tuple, kwargs: dict) -> str:
        """Generate cache key from function name and arguments"""
        key_data = {
            'func': func_name,
            'args': args,
            'kwargs': sorted(kwargs.items()) if kwargs else {}
        }
        key_str = pickle.dumps(key_data, protocol=pickle.HIGHEST_PROTOCOL)
        return hashlib.md5(key_str).hexdigest()
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        with self._lock:
            if key not in self._cache:
                self.miss_count += 1
                return None
            
            value, expiry, access_time = self._cache[key]
            current_time = time.time()
            
            # Check expiry
            if expiry > 0 and current_time > expiry:
                del self._cache[key]
                self._access_order.remove(key)
                self.miss_count += 1
                return None
            
            # Update access time and order
            self._cache[key] = (value, expiry, current_time)
            if key in self._access_order:
                self._access_order.remove(key)
            self._access_order.append(key)
            
            self.hit_count += 1
            return value
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value in cache"""
        with self._lock:
            current_time = time.time()
            expiry = current_time + (ttl or self.default_ttl)
            
            # Evict if cache is full
            if len(self._cache) >= self.max_size:
                self._evict_oldest()
            
            self._cache[key] = (value, expiry, current_time)
            if key in self._access_order:
                self._access_order.remove(key)
            self._access_order.append(key)
            
            return True
    
    def _evict_oldest(self):
        """Evict oldest accessed item"""
        if self._access_order:
            oldest_key = self._access_order.pop(0)
            if oldest_key in self._cache:
                del self._cache[oldest_key]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self._lock:
            total_requests = self.hit_count + self.miss_count
            hit_rate = self.hit_count / total_requests if total_requests > 0 else 0
            
            return {
                'size': len(self._cache),
                'max_size': self.max_size,
                'hit_count': self.hit_count,
                'miss_count': self.miss_count,
                'hit_rate': hit_rate,
                'total_requests': total_requests
            }
    
    def clear(self):
        """Clear all cache entries"""
        with self._lock:
            self._cache.clear()
            self._access_order.clear()
            self.hit_count = 0
            self.miss_count = 0

class ParallelProcessor:
    """Parallel processing utilities"""
    
    def __init__(self, max_workers: Optional[int] = None):
        self.max_workers = max_workers or min(32, (mp.cpu_count() or 1) + 4)
        self.logger = logging.getLogger("ParallelProcessor")
    
    def parallel_map(self, func: Callable, data: List[Any], use_threads: bool = True) -> List[Any]:
        """Apply function to data in parallel"""
        executor_class = ThreadPoolExecutor if use_threads else ProcessPoolExecutor
        
        with executor_class(max_workers=self.max_workers) as executor:
            results = list(executor.map(func, data))
        
        return results
    
    def parallel_apply(self, func: Callable, data: pd.DataFrame, 
                      axis: int = 0, use_threads: bool = True) -> pd.DataFrame:
        """Apply function to DataFrame in parallel"""
        if axis == 0:  # Apply to columns
            columns = data.columns.tolist()
            results = self.parallel_map(lambda col: func(data[col]), columns, use_threads)
            return pd.DataFrame(dict(zip(columns, results)))
        else:  # Apply to rows
            rows = [data.iloc[i] for i in range(len(data))]
            results = self.parallel_map(func, rows, use_threads)
            return pd.DataFrame(results)

# Performance decorators

def performance_monitor(func: Callable) -> Callable:
    """Decorator to monitor function performance"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        start_memory = 0  # Would use psutil in production
        
        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            
            # Record metrics
            metrics = PerformanceMetrics(
                function_name=func.__name__,
                execution_time=execution_time,
                memory_usage=start_memory
            )
            
            # Get global monitor (would be injected in real implementation)
            monitor = PerformanceMonitor()
            monitor.record_execution(metrics)
            
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            logging.error(f"Error in {func.__name__}: {e} (took {execution_time:.3f}s)")
            raise
    
    return wrapper

def cached(ttl: int = 3600, cache_instance: Optional[AdvancedCache] = None):
    """Decorator for function result caching"""
    cache = cache_instance or AdvancedCache()
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key = cache._generate_key(func.__name__, args, kwargs)
            
            # Try to get from cache
            result = cache.get(key)
            if result is not None:
                return result
            
            # Execute function and cache result
            result = func(*args, **kwargs)
            cache.set(key, result, ttl)
            
            return result
        
        return wrapper
    return decorator

def vectorized(func: Callable) -> Callable:
    """Decorator to mark function as vectorized"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        
        result = func(*args, **kwargs)
        
        execution_time = time.time() - start_time
        
        # Record vectorized execution
        metrics = PerformanceMetrics(
            function_name=func.__name__,
            execution_time=execution_time,
            memory_usage=0,
            vectorized=True
        )
        
        monitor = PerformanceMonitor()
        monitor.record_execution(metrics)
        
        return result
    
    return wrapper

def parallel(use_threads: bool = True, max_workers: Optional[int] = None):
    """Decorator for parallel execution"""
    processor = ParallelProcessor(max_workers)
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            
            # Check if first argument is iterable for parallel processing
            if args and hasattr(args[0], '__iter__') and not isinstance(args[0], str):
                data = args[0]
                remaining_args = args[1:]
                
                def process_item(item):
                    return func(item, *remaining_args, **kwargs)
                
                result = processor.parallel_map(process_item, data, use_threads)
            else:
                result = func(*args, **kwargs)
            
            execution_time = time.time() - start_time
            
            # Record parallel execution
            metrics = PerformanceMetrics(
                function_name=func.__name__,
                execution_time=execution_time,
                memory_usage=0,
                parallel=True
            )
            
            monitor = PerformanceMonitor()
            monitor.record_execution(metrics)
            
            return result
        
        return wrapper
    return decorator

# Global instances
performance_monitor_instance = PerformanceMonitor()
advanced_cache_instance = AdvancedCache()
parallel_processor_instance = ParallelProcessor()
