"""
Comprehensive test suite for security fixes
"""

import unittest
import pytest
import numpy as np
import pandas as pd
import tempfile
import os
import json
from decimal import Decimal

# Import modules to test
from security.input_validator import MSTRInputValidator, ValidationError
from security.file_handler import SecureFileHandler, SecurityError
from security.error_handler import SecureErrorHandler
from utils.safe_math import SafeMath
from utils.memory_manager import MemoryManager

class TestSecurityFixes(unittest.TestCase):
    """Test security fixes implementation"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.valid_option_params = {
            'stock_price': 200.0,
            'strike': 210.0,
            'days_to_expiration': 30,
            'volatility': 0.8,
            'option_type': 'call'
        }
    
    def test_input_validation_valid_params(self):
        """Test input validation with valid parameters"""
        result = MSTRInputValidator.validate_option_params(self.valid_option_params)
        
        self.assertEqual(result['stock_price'], 200.0)
        self.assertEqual(result['strike'], 210.0)
        self.assertEqual(result['days_to_expiration'], 30)
        self.assertEqual(result['volatility'], 0.8)
        self.assertEqual(result['option_type'], 'call')
    
    def test_input_validation_invalid_stock_price(self):
        """Test input validation with invalid stock price"""
        invalid_params = self.valid_option_params.copy()
        invalid_params['stock_price'] = -100.0  # Negative price
        
        with self.assertRaises(ValidationError):
            MSTRInputValidator.validate_option_params(invalid_params)
    
    def test_input_validation_invalid_strike(self):
        """Test input validation with invalid strike"""
        invalid_params = self.valid_option_params.copy()
        invalid_params['strike'] = 20000.0  # Too high
        
        with self.assertRaises(ValidationError):
            MSTRInputValidator.validate_option_params(invalid_params)
    
    def test_input_validation_invalid_days(self):
        """Test input validation with invalid days to expiration"""
        invalid_params = self.valid_option_params.copy()
        invalid_params['days_to_expiration'] = -30  # Negative days
        
        with self.assertRaises(ValidationError):
            MSTRInputValidator.validate_option_params(invalid_params)
    
    def test_input_validation_invalid_volatility(self):
        """Test input validation with invalid volatility"""
        invalid_params = self.valid_option_params.copy()
        invalid_params['volatility'] = 10.0  # Too high
        
        with self.assertRaises(ValidationError):
            MSTRInputValidator.validate_option_params(invalid_params)
    
    def test_input_validation_invalid_option_type(self):
        """Test input validation with invalid option type"""
        invalid_params = self.valid_option_params.copy()
        invalid_params['option_type'] = 'invalid'
        
        with self.assertRaises(ValidationError):
            MSTRInputValidator.validate_option_params(invalid_params)
    
    def test_batch_validation_valid(self):
        """Test batch validation with valid options"""
        options_list = [self.valid_option_params, self.valid_option_params.copy()]
        result = MSTRInputValidator.validate_batch_params(options_list)
        
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]['stock_price'], 200.0)
    
    def test_batch_validation_size_limit(self):
        """Test batch validation size limit"""
        # Create oversized batch
        options_list = [self.valid_option_params] * 1001  # Over limit
        
        with self.assertRaises(ValidationError):
            MSTRInputValidator.validate_batch_params(options_list)
    
    def test_safe_math_division_by_zero(self):
        """Test safe division by zero"""
        result = SafeMath.safe_divide(10, 0)
        self.assertEqual(result, 0.0)
        
        result = SafeMath.safe_divide(10, 2)
        self.assertEqual(result, 5.0)
    
    def test_safe_math_sqrt_negative(self):
        """Test safe square root of negative number"""
        result = SafeMath.safe_sqrt(-4)
        self.assertEqual(result, 0.0)
        
        result = SafeMath.safe_sqrt(4)
        self.assertEqual(result, 2.0)
    
    def test_safe_math_log_nonpositive(self):
        """Test safe logarithm of non-positive number"""
        result = SafeMath.safe_log(0)
        self.assertEqual(result, 0.0)
        
        result = SafeMath.safe_log(-5)
        self.assertEqual(result, 0.0)
        
        result = SafeMath.safe_log(np.e)
        self.assertAlmostEqual(result, 1.0)
    
    def test_safe_math_exp_overflow(self):
        """Test safe exponential with overflow protection"""
        result = SafeMath.safe_exp(1000)  # Would normally overflow
        self.assertLess(result, float('inf'))
        
        result = SafeMath.safe_exp(1)
        self.assertAlmostEqual(result, np.e)
    
    def test_safe_math_is_near_zero(self):
        """Test near zero detection"""
        self.assertTrue(SafeMath.is_near_zero(1e-12))
        self.assertFalse(SafeMath.is_near_zero(0.1))
    
    def test_safe_math_valid_financial_value(self):
        """Test financial value validation"""
        self.assertTrue(SafeMath.is_valid_financial_value(100.0))
        self.assertFalse(SafeMath.is_valid_financial_value(-100.0))
        self.assertFalse(SafeMath.is_valid_financial_value(np.nan))
        self.assertFalse(SafeMath.is_valid_financial_value(np.inf))
    
    def test_file_security_valid_path(self):
        """Test file security with valid path"""
        valid_path = "models/test_model.pkl"
        try:
            result = SecureFileHandler._validate_file_path(valid_path)
            # Should not raise exception
        except SecurityError:
            self.fail("Valid path raised SecurityError")
    
    def test_file_security_invalid_extension(self):
        """Test file security with invalid extension"""
        invalid_path = "models/test_model.exe"
        
        with self.assertRaises(SecurityError):
            SecureFileHandler._validate_file_path(invalid_path)
    
    def test_file_security_invalid_directory(self):
        """Test file security with invalid directory"""
        invalid_path = "etc/passwd"
        
        with self.assertRaises(SecurityError):
            SecureFileHandler._validate_file_path(invalid_path)
    
    def test_file_security_path_traversal(self):
        """Test file security against path traversal"""
        traversal_path = "../../../etc/passwd"
        
        with self.assertRaises(SecurityError):
            SecureFileHandler._validate_file_path(traversal_path)
    
    def test_memory_manager_cleanup(self):
        """Test memory manager cleanup functions"""
        # These should not raise exceptions
        try:
            MemoryManager.cleanup_python_memory()
            MemoryManager.get_memory_usage()
            MemoryManager.force_cleanup()
        except Exception as e:
            self.fail(f"Memory manager functions raised exception: {e}")
    
    def test_error_handler_safe_messages(self):
        """Test error handler returns safe messages"""
        test_error = ValidationError("Sensitive information here")
        
        response, status_code = SecureErrorHandler.handle_api_error(test_error, "test")
        
        # Should return generic message, not sensitive details
        response_data = response.get_json()
        self.assertEqual(response_data['error'], 'Invalid input parameters')
        self.assertEqual(status_code, 400)
    
    def test_error_handler_status_codes(self):
        """Test error handler returns correct status codes"""
        test_cases = [
            (ValidationError("test"), 400),
            (SecurityError("test"), 403),
            (Exception("test"), 500)
        ]
        
        for error, expected_status in test_cases:
            response, status_code = SecureErrorHandler.handle_api_error(error, "test")
            self.assertEqual(status_code, expected_status)

class TestEdgeCases(unittest.TestCase):
    """Test edge cases and extreme scenarios"""
    
    def test_extreme_values_validation(self):
        """Test validation with extreme values"""
        extreme_cases = [
            {'stock_price': 0.01, 'strike': 0.01, 'days_to_expiration': 0, 'volatility': 0.001, 'option_type': 'call'},
            {'stock_price': 9999.99, 'strike': 9999.99, 'days_to_expiration': 365, 'volatility': 4.999, 'option_type': 'put'},
        ]
        
        for case in extreme_cases:
            try:
                result = MSTRInputValidator.validate_option_params(case)
                # Should not raise exception for boundary values
            except ValidationError:
                self.fail(f"Valid boundary case raised ValidationError: {case}")
    
    def test_floating_point_precision(self):
        """Test floating point precision handling"""
        # Test with very small numbers
        result = SafeMath.safe_divide(1e-10, 1e-10)
        self.assertAlmostEqual(result, 1.0)
        
        # Test with very large numbers
        result = SafeMath.safe_divide(1e10, 1e5)
        self.assertAlmostEqual(result, 1e5)
    
    def test_unicode_and_special_characters(self):
        """Test handling of unicode and special characters"""
        invalid_cases = [
            {'stock_price': '200.0€', 'strike': 210.0, 'days_to_expiration': 30, 'volatility': 0.8, 'option_type': 'call'},
            {'stock_price': 200.0, 'strike': 210.0, 'days_to_expiration': 30, 'volatility': 0.8, 'option_type': 'cαll'},
        ]
        
        for case in invalid_cases:
            with self.assertRaises(ValidationError):
                MSTRInputValidator.validate_option_params(case)

class TestSecurityVulnerabilities(unittest.TestCase):
    """Test specific security vulnerabilities"""
    
    def test_sql_injection_attempts(self):
        """Test SQL injection attempts in parameters"""
        injection_attempts = [
            "'; DROP TABLE options; --",
            "200.0; DELETE FROM models;",
            "UNION SELECT * FROM sensitive_data"
        ]
        
        for injection in injection_attempts:
            invalid_params = {
                'stock_price': injection,
                'strike': 210.0,
                'days_to_expiration': 30,
                'volatility': 0.8,
                'option_type': 'call'
            }
            
            with self.assertRaises(ValidationError):
                MSTRInputValidator.validate_option_params(invalid_params)
    
    def test_buffer_overflow_attempts(self):
        """Test buffer overflow attempts"""
        long_string = "A" * 10000
        
        invalid_params = {
            'stock_price': 200.0,
            'strike': 210.0,
            'days_to_expiration': 30,
            'volatility': 0.8,
            'option_type': long_string
        }
        
        with self.assertRaises(ValidationError):
            MSTRInputValidator.validate_option_params(invalid_params)
    
    def test_path_traversal_attempts(self):
        """Test various path traversal attempts"""
        traversal_attempts = [
            "../../../etc/passwd",
            "..\\..\\..\\windows\\system32\\config\\sam",
            "/etc/shadow",
            "models/../../../etc/passwd",
            "models\\..\\..\\..\\windows\\system32"
        ]
        
        for attempt in traversal_attempts:
            with self.assertRaises(SecurityError):
                SecureFileHandler._validate_file_path(attempt)

if __name__ == "__main__":
    # Run the test suite
    print("🧪 Running comprehensive security test suite...")
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestSecurityFixes))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestSecurityVulnerabilities))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print(f"\n📊 Test Results:")
    print(f"   Tests run: {result.testsRun}")
    print(f"   Failures: {len(result.failures)}")
    print(f"   Errors: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("✅ All security tests passed!")
    else:
        print("❌ Some tests failed - security fixes need attention")
        
        if result.failures:
            print("\nFailures:")
            for test, traceback in result.failures:
                print(f"  - {test}: {traceback}")
        
        if result.errors:
            print("\nErrors:")
            for test, traceback in result.errors:
                print(f"  - {test}: {traceback}")
