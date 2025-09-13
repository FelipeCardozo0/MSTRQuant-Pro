"""
Simple security validation test without external dependencies
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_input_validation():
    """Test input validation module"""
    print("🧪 Testing input validation...")
    
    try:
        from security.input_validator import MSTRInputValidator, ValidationError
        
        # Test valid input
        valid_params = {
            'stock_price': 200.0,
            'strike': 210.0,
            'days_to_expiration': 30,
            'volatility': 0.8,
            'option_type': 'call'
        }
        
        result = MSTRInputValidator.validate_option_params(valid_params)
        assert result['stock_price'] == 200.0
        print("   ✅ Valid input test passed")
        
        # Test invalid input
        invalid_params = valid_params.copy()
        invalid_params['stock_price'] = -100.0
        
        try:
            MSTRInputValidator.validate_option_params(invalid_params)
            assert False, "Should have raised ValidationError"
        except ValidationError:
            print("   ✅ Invalid input rejection test passed")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Input validation test failed: {e}")
        return False

def test_safe_math():
    """Test safe math operations"""
    print("🧪 Testing safe math operations...")
    
    try:
        from utils.safe_math import SafeMath
        
        # Test division by zero
        result = SafeMath.safe_divide(10, 0)
        assert result == 0.0
        print("   ✅ Division by zero protection passed")
        
        # Test sqrt of negative
        result = SafeMath.safe_sqrt(-4)
        assert result == 0.0
        print("   ✅ Negative square root protection passed")
        
        # Test valid operations
        result = SafeMath.safe_divide(10, 2)
        assert result == 5.0
        print("   ✅ Valid operations test passed")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Safe math test failed: {e}")
        return False

def test_file_security():
    """Test file security"""
    print("🧪 Testing file security...")
    
    try:
        from security.file_handler import SecureFileHandler, SecurityError
        
        # Test valid path
        valid_path = "models/test_model.pkl"
        try:
            SecureFileHandler._validate_file_path(valid_path)
            print("   ✅ Valid path test passed")
        except SecurityError:
            print("   ❌ Valid path incorrectly rejected")
            return False
        
        # Test invalid path (directory traversal)
        invalid_path = "../../../etc/passwd"
        try:
            SecureFileHandler._validate_file_path(invalid_path)
            print("   ❌ Path traversal not blocked")
            return False
        except SecurityError:
            print("   ✅ Path traversal protection passed")
        
        return True
        
    except Exception as e:
        print(f"   ❌ File security test failed: {e}")
        return False

def test_memory_manager():
    """Test memory manager (simplified)"""
    print("🧪 Testing memory manager...")
    
    try:
        from utils.memory_manager import MemoryManager
        
        # Test basic functions
        MemoryManager.cleanup_python_memory()
        memory_info = MemoryManager.get_memory_usage()
        
        assert isinstance(memory_info, dict)
        assert 'rss' in memory_info
        print(f"   ✅ Memory manager working (Current: {memory_info['rss']:.1f} MB)")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Memory manager test failed: {e}")
        return False

def test_secure_feature_engineering():
    """Test secure feature engineering"""
    print("🧪 Testing secure feature engineering...")
    
    try:
        from feature_engineering_secure import SecureFeatureEngineer
        import pandas as pd
        import numpy as np
        
        # Create test data
        dates = pd.date_range('2024-01-01', periods=100, freq='D')
        stock_data = pd.DataFrame({
            'Open': np.random.uniform(100, 200, 100),
            'High': np.random.uniform(200, 220, 100),
            'Low': np.random.uniform(80, 100, 100),
            'Close': np.random.uniform(150, 180, 100),
            'Volume': np.random.randint(1000000, 5000000, 100)
        }, index=dates)
        
        engineer = SecureFeatureEngineer()
        features = engineer.create_market_features(stock_data)
        
        assert not features.empty
        print(f"   ✅ Secure feature engineering working ({len(features.columns)} features)")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Secure feature engineering test failed: {e}")
        return False

def main():
    """Run all security tests"""
    print("🛡️  RUNNING SIMPLIFIED SECURITY VALIDATION")
    print("="*60)
    
    tests = [
        ("Input Validation", test_input_validation),
        ("Safe Math Operations", test_safe_math),
        ("File Security", test_file_security),
        ("Memory Manager", test_memory_manager),
        ("Secure Feature Engineering", test_secure_feature_engineering)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n📋 {test_name}")
        if test_func():
            passed += 1
            print(f"   ✅ {test_name} PASSED")
        else:
            print(f"   ❌ {test_name} FAILED")
    
    print(f"\n📊 RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL SECURITY VALIDATIONS PASSED!")
        print("✅ Phase 1 security fixes are working correctly")
        return True
    else:
        print("⚠️  Some security validations failed")
        print("🔧 Review and fix the failing components")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
