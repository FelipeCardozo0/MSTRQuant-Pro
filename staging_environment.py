"""
Staging Environment for MSTR Derivatives Pricing System
Provides isolated testing environment with production-like configuration
"""

import os
import sys
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional
import tempfile
import shutil

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from architecture.service_registry import bootstrap_application, get_service
from architecture.interfaces import IConfigurationService, ILogger, IMonitoringService
from main_enhanced import MSTRDerivativesPricingSystemEnhanced

class StagingEnvironment:
    """Staging environment for testing and validation"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or self._get_default_config()
        self.temp_dir = None
        self.system = None
        self.logger = None
        
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default staging configuration"""
        return {
            'environment': 'staging',
            'ticker': 'MSTR',
            'start_date': '2023-01-01',
            'end_date': '2024-12-31',
            'iterations': 2,  # Reduced for staging
            'cache_enabled': True,
            'monitoring_enabled': True,
            'log_level': 'INFO',
            'data_validation': True,
            'performance_monitoring': True
        }
    
    def setup(self) -> bool:
        """Set up staging environment"""
        try:
            print("🏗️  Setting up staging environment...")
            
            # Create temporary directory for staging
            self.temp_dir = tempfile.mkdtemp(prefix='mstr_staging_')
            print(f"   📁 Staging directory: {self.temp_dir}")
            
            # Set up logging
            self._setup_logging()
            
            # Bootstrap services with staging config
            self.system = MSTRDerivativesPricingSystemEnhanced(self.config)
            
            print("✅ Staging environment setup complete")
            return True
            
        except Exception as e:
            print(f"❌ Staging environment setup failed: {e}")
            return False
    
    def _setup_logging(self):
        """Set up staging-specific logging"""
        log_file = os.path.join(self.temp_dir, 'staging.log')
        
        logging.basicConfig(
            level=getattr(logging, self.config.get('log_level', 'INFO')),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger('StagingEnvironment')
        self.logger.info("Staging environment logging initialized")
    
    def run_staging_tests(self) -> Dict[str, Any]:
        """Run comprehensive staging tests"""
        if not self.system:
            return {'success': False, 'error': 'Staging environment not set up'}
        
        print("\n🧪 Running staging tests...")
        test_results = {
            'timestamp': datetime.now().isoformat(),
            'environment': 'staging',
            'tests': {}
        }
        
        try:
            # Test 1: System Health Check
            print("   📊 Test 1: System Health Check")
            health = self.system.get_system_health()
            test_results['tests']['health_check'] = {
                'status': 'passed' if health['status'] == 'healthy' else 'failed',
                'details': health
            }
            print(f"      Status: {health['status']}")
            
            # Test 2: Data Collection
            print("   📈 Test 2: Data Collection")
            data_success = self.system.collect_data(use_cached=True)
            test_results['tests']['data_collection'] = {
                'status': 'passed' if data_success else 'failed',
                'details': {
                    'stock_data_rows': len(self.system.stock_data) if self.system.stock_data is not None else 0,
                    'options_data_rows': len(self.system.options_data) if self.system.options_data is not None else 0
                }
            }
            print(f"      Status: {'✅ Passed' if data_success else '❌ Failed'}")
            
            # Test 3: Feature Engineering
            print("   🔧 Test 3: Feature Engineering")
            feature_success = self.system.engineer_features()
            test_results['tests']['feature_engineering'] = {
                'status': 'passed' if feature_success else 'failed',
                'details': {
                    'feature_count': len(self.system.features.columns) if self.system.features is not None else 0,
                    'sample_count': len(self.system.features) if self.system.features is not None else 0
                }
            }
            print(f"      Status: {'✅ Passed' if feature_success else '❌ Failed'}")
            
            # Test 4: Model Training
            print("   🌳 Test 4: Model Training")
            training_success = self.system.train_models(iterations=1)  # Reduced for staging
            test_results['tests']['model_training'] = {
                'status': 'passed' if training_success else 'failed',
                'details': self.system.results if self.system.results else {}
            }
            print(f"      Status: {'✅ Passed' if training_success else '❌ Failed'}")
            
            # Test 5: Performance Validation
            print("   ⚡ Test 5: Performance Validation")
            performance_results = self._validate_performance()
            test_results['tests']['performance'] = performance_results
            print(f"      Status: {'✅ Passed' if performance_results['status'] == 'passed' else '❌ Failed'}")
            
            # Overall result
            all_passed = all(test['status'] == 'passed' for test in test_results['tests'].values())
            test_results['overall_status'] = 'passed' if all_passed else 'failed'
            
            print(f"\n🎯 Staging Test Results: {'✅ ALL PASSED' if all_passed else '❌ SOME FAILED'}")
            
            return test_results
            
        except Exception as e:
            test_results['overall_status'] = 'failed'
            test_results['error'] = str(e)
            print(f"❌ Staging tests failed: {e}")
            return test_results
    
    def _validate_performance(self) -> Dict[str, Any]:
        """Validate system performance meets staging requirements"""
        try:
            # Get system metrics
            health = self.system.get_system_health()
            metrics = health.get('metrics', {})
            
            # Performance thresholds for staging
            thresholds = {
                'data_collection_time': 5.0,  # seconds
                'feature_engineering_time': 15.0,  # seconds
                'model_training_time': 10.0,  # seconds
                'min_r2_score': 0.4,  # minimum R² score
                'max_rmse': 500.0  # maximum RMSE
            }
            
            performance_checks = {}
            
            # Check timing metrics
            for metric_name, threshold in thresholds.items():
                if metric_name in metrics:
                    value = metrics[metric_name]
                    if isinstance(value, dict) and 'mean' in value:
                        value = value['mean']
                    
                    if metric_name.endswith('_time'):
                        passed = value <= threshold
                    else:
                        if metric_name == 'min_r2_score':
                            passed = value >= threshold
                        else:  # max_rmse
                            passed = value <= threshold
                    
                    performance_checks[metric_name] = {
                        'value': value,
                        'threshold': threshold,
                        'passed': passed
                    }
            
            # Overall performance status
            all_passed = all(check['passed'] for check in performance_checks.values())
            
            return {
                'status': 'passed' if all_passed else 'failed',
                'checks': performance_checks,
                'thresholds': thresholds
            }
            
        except Exception as e:
            return {
                'status': 'failed',
                'error': str(e)
            }
    
    def generate_staging_report(self, test_results: Dict[str, Any]) -> str:
        """Generate comprehensive staging report"""
        report_path = os.path.join(self.temp_dir, 'staging_report.json')
        
        # Add environment details
        test_results['environment'] = {
            'config': self.config,
            'temp_directory': self.temp_dir,
            'python_version': sys.version,
            'timestamp': datetime.now().isoformat()
        }
        
        # Save report
        with open(report_path, 'w') as f:
            json.dump(test_results, f, indent=2, default=str)
        
        return report_path
    
    def cleanup(self):
        """Clean up staging environment"""
        if self.temp_dir and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
            print(f"🧹 Cleaned up staging directory: {self.temp_dir}")

def main():
    """Main staging environment execution"""
    print("🚀 MSTR DERIVATIVES PRICING - STAGING ENVIRONMENT")
    print("="*60)
    print("🏗️  Phase 3: Staging Environment & Load Testing")
    print("📅 Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("="*60)
    
    # Create staging environment
    staging = StagingEnvironment()
    
    try:
        # Set up environment
        if not staging.setup():
            print("❌ Failed to set up staging environment")
            return False
        
        # Run staging tests
        test_results = staging.run_staging_tests()
        
        # Generate report
        report_path = staging.generate_staging_report(test_results)
        print(f"\n📋 Staging report saved: {report_path}")
        
        # Print summary
        print(f"\n📊 STAGING SUMMARY:")
        print(f"   Overall Status: {test_results['overall_status'].upper()}")
        print(f"   Tests Run: {len(test_results['tests'])}")
        print(f"   Tests Passed: {sum(1 for t in test_results['tests'].values() if t['status'] == 'passed')}")
        print(f"   Tests Failed: {sum(1 for t in test_results['tests'].values() if t['status'] == 'failed')}")
        
        if test_results['overall_status'] == 'passed':
            print("\n🎉 STAGING ENVIRONMENT READY FOR PRODUCTION!")
            print("✅ All tests passed - system ready for deployment")
        else:
            print("\n⚠️  STAGING ISSUES DETECTED")
            print("❌ Some tests failed - review issues before production")
        
        return test_results['overall_status'] == 'passed'
        
    except Exception as e:
        print(f"\n💥 STAGING ENVIRONMENT ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # Clean up
        staging.cleanup()

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
