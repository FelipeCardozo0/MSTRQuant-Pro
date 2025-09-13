"""
Test suite for Phase 2 architecture improvements
Tests service architecture, dependency injection, error boundaries, and performance optimization
"""

import sys
import os
import unittest
import time
import pandas as pd
import numpy as np
from datetime import datetime

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from architecture.service_container import ServiceContainer, register_service
from architecture.interfaces import ILogger, IConfigurationService, ICacheService
from architecture.services import ConfigurationService, EnhancedLogger, InMemoryCacheService
from architecture.error_boundaries import (
    CircuitBreaker, CircuitBreakerOpenError, ErrorBoundary, 
    RetryPolicy, FaultToleranceManager, circuit_breaker, error_boundary, retry,
    CircuitBreakerConfig
)
from architecture.performance_optimizer import (
    PerformanceMonitor, VectorizationOptimizer, AdvancedCache, 
    ParallelProcessor, performance_monitor, cached, vectorized, parallel
)

class TestServiceArchitecture(unittest.TestCase):
    """Test service architecture and dependency injection"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.container = ServiceContainer()
    
    def test_service_registration_and_resolution(self):
        """Test service registration and resolution"""
        # Register services
        self.container.register_singleton(ILogger, EnhancedLogger)
        self.container.register_transient(IConfigurationService, ConfigurationService)
        
        # Resolve services
        logger1 = self.container.get(ILogger)
        logger2 = self.container.get(ILogger)
        config1 = self.container.get(IConfigurationService)
        config2 = self.container.get(IConfigurationService)
        
        # Test singleton behavior
        self.assertIs(logger1, logger2)
        
        # Test transient behavior
        self.assertIsNot(config1, config2)
        
        # Test service functionality
        self.assertIsInstance(logger1, EnhancedLogger)
        self.assertIsInstance(config1, ConfigurationService)
    
    def test_service_factory_registration(self):
        """Test custom factory registration"""
        def create_cache():
            return InMemoryCacheService(max_size=100)
        
        self.container.register_factory(ICacheService, create_cache)
        cache = self.container.get(ICacheService)
        
        self.assertIsInstance(cache, InMemoryCacheService)
        self.assertEqual(cache._max_size, 100)
    
    def test_service_not_found(self):
        """Test error handling for unregistered services"""
        with self.assertRaises(ValueError):
            self.container.get(IConfigurationService)
    
    def test_service_scope(self):
        """Test scoped service container"""
        self.container.register_singleton(ILogger, EnhancedLogger)
        
        with self.container.scope():
            # Register different service in scope
            self.container.register_singleton(ILogger, InMemoryCacheService)
            scoped_service = self.container.get(ILogger)
            self.assertIsInstance(scoped_service, InMemoryCacheService)
        
        # Original service should be restored
        original_service = self.container.get(ILogger)
        self.assertIsInstance(original_service, EnhancedLogger)

class TestErrorBoundaries(unittest.TestCase):
    """Test error boundaries and circuit breaker patterns"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.manager = FaultToleranceManager()
    
    def test_circuit_breaker_functionality(self):
        """Test circuit breaker pattern"""
        cb = self.manager.create_circuit_breaker("test_service")
        
        # Test successful calls
        def success_func():
            return "success"
        
        result = cb.call(success_func)
        self.assertEqual(result, "success")
        self.assertEqual(cb.state.value, "closed")
        
        # Test failure threshold
        def failure_func():
            raise Exception("Service failure")
        
        # Trigger circuit breaker
        for _ in range(6):  # More than threshold
            try:
                cb.call(failure_func)
            except Exception:
                pass
        
        # Circuit should be open
        self.assertEqual(cb.state.value, "open")
        
        # Should fail fast
        with self.assertRaises(CircuitBreakerOpenError):
            cb.call(success_func)
    
    def test_circuit_breaker_recovery(self):
        """Test circuit breaker recovery"""
        cb = self.manager.create_circuit_breaker("recovery_test", 
                                                CircuitBreakerConfig(failure_threshold=2, timeout=1))
        
        # Trigger circuit breaker
        def failure_func():
            raise Exception("Service failure")
        
        for _ in range(3):
            try:
                cb.call(failure_func)
            except Exception:
                pass
        
        self.assertEqual(cb.state.value, "open")
        
        # Wait for timeout
        time.sleep(1.1)
        
        # Should enter half-open state
        def success_func():
            return "success"
        
        result = cb.call(success_func)
        self.assertEqual(result, "success")
        self.assertEqual(cb.state.value, "half_open")
    
    def test_error_boundary(self):
        """Test error boundary pattern"""
        fallback_called = False
        
        def fallback_func(*args, **kwargs):
            nonlocal fallback_called
            fallback_called = True
            return "fallback_result"
        
        eb = self.manager.create_error_boundary("test_boundary", fallback_func)
        
        # Test successful execution
        def success_func():
            return "success"
        
        result, success = eb.execute(success_func)
        self.assertEqual(result, "success")
        self.assertTrue(success)
        self.assertFalse(fallback_called)
        
        # Test error handling with fallback
        def error_func():
            raise Exception("Test error")
        
        result, success = eb.execute(error_func)
        self.assertEqual(result, "fallback_result")
        self.assertFalse(success)  # Used fallback
        self.assertTrue(fallback_called)
    
    def test_retry_policy(self):
        """Test retry policy"""
        call_count = 0
        
        def flaky_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise Exception("Temporary failure")
            return "success"
        
        policy = RetryPolicy(max_retries=3, initial_delay=0.01)
        result = policy.execute(flaky_func)
        
        self.assertEqual(result, "success")
        self.assertEqual(call_count, 3)
    
    def test_decorators(self):
        """Test fault tolerance decorators"""
        call_count = 0
        
        @circuit_breaker("decorator_test", CircuitBreakerConfig(failure_threshold=2))
        def test_func():
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise Exception("Test failure")
            return "success"
        
        # First two calls should fail
        for _ in range(2):
            try:
                test_func()
            except Exception:
                pass
        
        # Third call should succeed
        result = test_func()
        self.assertEqual(result, "success")
        self.assertEqual(call_count, 3)

class TestPerformanceOptimization(unittest.TestCase):
    """Test performance optimization features"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.monitor = PerformanceMonitor()
        self.cache = AdvancedCache(max_size=100)
        self.vectorizer = VectorizationOptimizer()
        self.parallel_processor = ParallelProcessor()
    
    def test_performance_monitoring(self):
        """Test performance monitoring"""
        # Use global monitor instance
        from architecture.performance_optimizer import performance_monitor_instance
        
        # Clear any existing metrics
        performance_monitor_instance.metrics.clear()
        
        @performance_monitor
        def test_func():
            time.sleep(0.01)  # Simulate work
            return "result"
        
        result = test_func()
        self.assertEqual(result, "result")
        
        # Check that metrics were recorded
        self.assertGreater(len(performance_monitor_instance.metrics), 0)
        
        stats = performance_monitor_instance.get_function_stats("test_func")
        self.assertIn("test_func", stats)
        self.assertGreater(stats["avg_execution_time"], 0)
    
    def test_caching(self):
        """Test advanced caching"""
        call_count = 0
        
        @cached(ttl=60, cache_instance=self.cache)
        def expensive_func(x):
            nonlocal call_count
            call_count += 1
            return x * 2
        
        # First call
        result1 = expensive_func(5)
        self.assertEqual(result1, 10)
        self.assertEqual(call_count, 1)
        
        # Second call should use cache
        result2 = expensive_func(5)
        self.assertEqual(result2, 10)
        self.assertEqual(call_count, 1)  # Should not increment
        
        # Different argument should call function
        result3 = expensive_func(10)
        self.assertEqual(result3, 20)
        self.assertEqual(call_count, 2)
        
        # Check cache stats
        stats = self.cache.get_stats()
        self.assertGreater(stats["hit_count"], 0)
    
    def test_vectorization(self):
        """Test vectorization optimization"""
        # Create test data
        dates = pd.date_range('2024-01-01', periods=100, freq='D')
        data = pd.DataFrame({
            'Open': np.random.uniform(100, 200, 100),
            'High': np.random.uniform(200, 220, 100),
            'Low': np.random.uniform(80, 100, 100),
            'Close': np.random.uniform(150, 180, 100),
            'Volume': np.random.randint(1000000, 5000000, 100)
        }, index=dates)
        
        # Test vectorized operations
        operations = ['rolling_mean', 'returns', 'volatility', 'technical_indicators']
        result = self.vectorizer.vectorize_calculations(data, operations)
        
        # Check that new columns were created
        expected_columns = ['rolling_mean_5', 'rolling_mean_10', 'rolling_mean_20',
                          'returns', 'log_returns', 'volatility_5', 'volatility_10', 'volatility_20',
                          'rsi', 'macd', 'macd_signal', 'bb_upper', 'bb_lower', 'bb_position']
        
        for col in expected_columns:
            self.assertIn(col, result.columns)
    
    def test_parallel_processing(self):
        """Test parallel processing"""
        def square_func(x):
            return x ** 2
        
        data = list(range(10))
        result = self.parallel_processor.parallel_map(square_func, data)
        
        expected = [x ** 2 for x in data]
        self.assertEqual(result, expected)
    
    def test_vectorized_decorator(self):
        """Test vectorized decorator"""
        @vectorized
        def test_vectorized_func(data):
            return data * 2
        
        data = np.array([1, 2, 3, 4, 5])
        result = test_vectorized_func(data)
        
        expected = np.array([2, 4, 6, 8, 10])
        np.testing.assert_array_equal(result, expected)

class TestIntegration(unittest.TestCase):
    """Integration tests for the complete architecture"""
    
    def test_complete_workflow(self):
        """Test complete workflow with all architecture components"""
        # Set up services
        container = ServiceContainer()
        container.register_singleton(ILogger, EnhancedLogger)
        container.register_singleton(IConfigurationService, ConfigurationService)
        container.register_singleton(ICacheService, InMemoryCacheService)
        
        # Get services
        logger = container.get(ILogger)
        config = container.get(IConfigurationService)
        cache = container.get(ICacheService)
        
        # Set up fault tolerance
        manager = FaultToleranceManager()
        cb = manager.create_circuit_breaker("integration_test")
        eb = manager.create_error_boundary("integration_test")
        
        # Set up performance monitoring
        monitor = PerformanceMonitor()
        
        # Test workflow
        def workflow_step():
            logger.info("Executing workflow step")
            config.set_config("test_key", "test_value")
            cache.set("test_cache", "cached_value")
            return "workflow_complete"
        
        # Execute with error boundary
        result, success = eb.execute(workflow_step)
        self.assertEqual(result, "workflow_complete")
        self.assertTrue(success)
        
        # Verify services worked
        self.assertEqual(config.get_config("test_key"), "test_value")
        self.assertEqual(cache.get("test_cache"), "cached_value")
        
        # Test circuit breaker
        result = cb.call(workflow_step)
        self.assertEqual(result, "workflow_complete")
        
        # Check system health
        health = manager.get_system_health()
        self.assertIn("circuit_breakers", health)
        self.assertIn("error_boundaries", health)

def run_architecture_tests():
    """Run all architecture tests"""
    print("🏗️  RUNNING PHASE 2 ARCHITECTURE TESTS")
    print("="*60)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestServiceArchitecture))
    suite.addTests(loader.loadTestsFromTestCase(TestErrorBoundaries))
    suite.addTests(loader.loadTestsFromTestCase(TestPerformanceOptimization))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print(f"\n📊 Architecture Test Results:")
    print(f"   Tests run: {result.testsRun}")
    print(f"   Failures: {len(result.failures)}")
    print(f"   Errors: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("✅ All architecture tests passed!")
        print("🏗️  Phase 2 architecture improvements are working correctly")
        return True
    else:
        print("❌ Some architecture tests failed")
        if result.failures:
            print("\nFailures:")
            for test, traceback in result.failures:
                print(f"  - {test}: {traceback}")
        if result.errors:
            print("\nErrors:")
            for test, traceback in result.errors:
                print(f"  - {test}: {traceback}")
        return False

if __name__ == "__main__":
    success = run_architecture_tests()
    sys.exit(0 if success else 1)
